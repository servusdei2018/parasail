package infer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

// writeTestBody writes payload to a test response writer.
func writeTestBody(t *testing.T, w http.ResponseWriter, payload string) {
	t.Helper()
	if _, err := io.WriteString(w, payload); err != nil {
		t.Errorf("write response body: %v", err)
	}
}

// completionJSON wraps content in a planner completion body.
func completionJSON(content string) string {
	return fmt.Sprintf(
		`{"id":"x","object":"chat.completion","created":0,"model":"m",`+
			`"choices":[{"index":0,"message":{"role":"assistant","content":%q},"finish_reason":"stop"}],`+
			`"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}`, content)
}

// scriptedPlanner is a recording planner endpoint. respond returns
// the HTTP status and body for each 1-based call.
type scriptedPlanner struct {
	mu      sync.Mutex
	bodies  [][]byte
	paths   []string
	methods []string
	respond func(call int, body []byte) (int, string)
	server  *httptest.Server
}

func newScriptedPlanner(t *testing.T, respond func(call int, body []byte) (int, string)) *scriptedPlanner {
	t.Helper()
	sp := &scriptedPlanner{respond: respond}
	sp.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read request body: %v", err)
		}
		sp.mu.Lock()
		sp.bodies = append(sp.bodies, body)
		sp.paths = append(sp.paths, r.URL.Path)
		sp.methods = append(sp.methods, r.Method)
		call := len(sp.bodies)
		respondFn := sp.respond
		sp.mu.Unlock()
		status, payload := respondFn(call, body)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		writeTestBody(t, w, payload)
	}))
	t.Cleanup(sp.server.Close)
	return sp
}

func (sp *scriptedPlanner) calls() int {
	sp.mu.Lock()
	defer sp.mu.Unlock()
	return len(sp.bodies)
}

func (sp *scriptedPlanner) body(call int) []byte {
	sp.mu.Lock()
	defer sp.mu.Unlock()
	return sp.bodies[call-1]
}

func (sp *scriptedPlanner) client(t *testing.T) *PlannerClient {
	t.Helper()
	client, err := NewPlannerClient(sp.server.URL)
	if err != nil {
		t.Fatalf("NewPlannerClient: %v", err)
	}
	return client
}

// fixedPlanner returns a planner server replying with content.
func fixedPlanner(t *testing.T, content string) *scriptedPlanner {
	t.Helper()
	return newScriptedPlanner(t, func(int, []byte) (int, string) {
		return http.StatusOK, completionJSON(content)
	})
}

func strPtr(value string) *string { return &value }

func TestPlannerRequestShape(t *testing.T) {
	sp := fixedPlanner(t, `{"action":"click","target":"Export"}`)
	client := sp.client(t)
	img := Image{MediaType: "image/png", Data: "QUJD"}
	messages := []Message{
		TextMessage("system", "be terse"),
		ImageMessage("user", "click export", img),
	}
	result, err := client.Plan(context.Background(), messages, 0.2)
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	if result.Action == nil || result.Action.Action != ActionClick {
		t.Fatalf("action = %+v, want click", result.Action)
	}
	if sp.methods[0] != http.MethodPost || sp.paths[0] != "/v1/chat/completions" {
		t.Fatalf("request = %s %s, want POST /v1/chat/completions", sp.methods[0], sp.paths[0])
	}
	var req map[string]any
	if err := json.Unmarshal(sp.body(1), &req); err != nil {
		t.Fatalf("decode captured request: %v", err)
	}
	if _, present := req["stream"]; present {
		t.Fatal("request carries a stream field")
	}
	if got := req["temperature"]; got != 0.2 {
		t.Fatalf("temperature = %v, want 0.2 forwarded", got)
	}
	format, ok := req["response_format"].(map[string]any)
	if !ok {
		t.Fatalf("response_format missing: %v", req)
	}
	schema, ok := format["json_schema"].(map[string]any)
	if !ok {
		t.Fatalf("json_schema missing: %v", format)
	}
	if schema["name"] != "parasail_action" || schema["strict"] != true {
		t.Fatalf("json_schema name/strict = %v/%v", schema["name"], schema["strict"])
	}
	actionSchema, ok := schema["schema"].(map[string]any)
	if !ok {
		t.Fatalf("schema missing: %v", schema)
	}
	if _, hasOneOf := actionSchema["oneOf"]; hasOneOf {
		t.Fatalf("schema must stay flat for llguidance: %v", actionSchema)
	}
	props, ok := actionSchema["properties"].(map[string]any)
	if !ok {
		t.Fatalf("schema properties missing: %v", actionSchema)
	}
	actionProp, ok := props["action"].(map[string]any)
	if !ok {
		t.Fatalf("schema action property missing: %v", props)
	}
	enum, ok := actionProp["enum"].([]any)
	if !ok {
		t.Fatalf("schema action enum missing: %v", actionProp)
	}
	foundClick := false
	for _, value := range enum {
		if value == "click" {
			foundClick = true
		}
	}
	if !foundClick {
		t.Fatalf("action enum missing click: %v", actionSchema)
	}
	msgs, ok := req["messages"].([]any)
	if !ok || len(msgs) != 2 {
		t.Fatalf("messages = %v, want 2 entries", req["messages"])
	}
	second, ok := msgs[1].(map[string]any)
	if !ok {
		t.Fatalf("second message = %v", msgs[1])
	}
	parts, ok := second["content"].([]any)
	if !ok || len(parts) != 2 {
		t.Fatalf("image message content = %v, want text+image parts", second["content"])
	}
	imagePart, ok := parts[1].(map[string]any)
	if !ok {
		t.Fatalf("image part = %v", parts[1])
	}
	imageObj, ok := imagePart["image_url"].(map[string]any)
	if !ok {
		t.Fatalf("image part has no image_url: %v", imagePart)
	}
	if imageObj["url"] != "data:image/png;base64,QUJD" {
		t.Fatalf("image url = %v, want data URL form", imageObj["url"])
	}
	if result.Usage.TotalTokens != 5 {
		t.Fatalf("usage = %+v, want total 5", result.Usage)
	}
}

func TestPlannerActionKindsAndDefaults(t *testing.T) {
	cases := []struct {
		name    string
		content string
		check   func(t *testing.T, action *Action)
	}{
		{
			name:    "click defaults",
			content: `{"action":"click","target":"Export button"}`,
			check: func(t *testing.T, action *Action) {
				t.Helper()
				if action.EffectiveButton() != "left" || action.EffectiveDouble() {
					t.Fatalf("button/double = %v/%v, want left/false", action.EffectiveButton(), action.EffectiveDouble())
				}
				if !action.HasTarget() || *action.Target != "Export button" {
					t.Fatalf("target = %v", action.Target)
				}
			},
		},
		{
			name:    "click right double",
			content: `{"action":"click","target":"X","button":"right","double":true}`,
			check: func(t *testing.T, action *Action) {
				t.Helper()
				if action.EffectiveButton() != "right" || !action.EffectiveDouble() {
					t.Fatalf("button/double = %v/%v, want right/true", action.EffectiveButton(), action.EffectiveDouble())
				}
			},
		},
		{
			name:    "type empty text at focus",
			content: `{"action":"type","text":""}`,
			check: func(t *testing.T, action *Action) {
				t.Helper()
				if action.Text == nil || *action.Text != "" {
					t.Fatalf("text = %v, want present empty", action.Text)
				}
				if action.HasTarget() || action.EffectiveSubmit() {
					t.Fatalf("target/submit = %v/%v, want absent/false", action.Target, action.EffectiveSubmit())
				}
			},
		},
		{
			name:    "type with target and submit",
			content: `{"action":"type","text":"hi","target":"Name field","submit":true}`,
			check: func(t *testing.T, action *Action) {
				t.Helper()
				if !action.EffectiveSubmit() || *action.Text != "hi" {
					t.Fatalf("action = %+v", action)
				}
			},
		},
		{
			name:    "hotkey",
			content: `{"action":"hotkey","keys":["ctrl","a"]}`,
			check: func(t *testing.T, action *Action) {
				t.Helper()
				if len(action.Keys) != 2 || action.Keys[0] != "ctrl" {
					t.Fatalf("keys = %v", action.Keys)
				}
			},
		},
		{
			name:    "scroll dy only",
			content: `{"action":"scroll","dx":0,"dy":3}`,
			check: func(t *testing.T, action *Action) {
				t.Helper()
				if *action.DX != 0 || *action.DY != 3 {
					t.Fatalf("dx/dy = %d/%d", *action.DX, *action.DY)
				}
			},
		},
		{
			name:    "wait",
			content: `{"action":"wait","seconds":1.5}`,
			check: func(t *testing.T, action *Action) {
				t.Helper()
				if *action.Seconds != 1.5 {
					t.Fatalf("seconds = %v", *action.Seconds)
				}
			},
		},
		{
			name:    "done bare",
			content: `{"action":"done"}`,
			check: func(t *testing.T, action *Action) {
				t.Helper()
				if action.Summary != nil {
					t.Fatalf("summary = %v, want nil", *action.Summary)
				}
			},
		},
		{
			name:    "done summary",
			content: `{"action":"done","summary":"exported"}`,
			check: func(t *testing.T, action *Action) {
				t.Helper()
				if *action.Summary != "exported" {
					t.Fatalf("summary = %v", *action.Summary)
				}
			},
		},
		{
			name:    "ask user",
			content: `{"action":"ask_user","question":"Which file?"}`,
			check: func(t *testing.T, action *Action) {
				t.Helper()
				if *action.Question != "Which file?" {
					t.Fatalf("question = %v", *action.Question)
				}
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sp := fixedPlanner(t, tc.content)
			result, err := sp.client(t).Plan(context.Background(), []Message{TextMessage("user", "go")}, 0)
			if err != nil {
				t.Fatalf("Plan(%s): %v", tc.content, err)
			}
			if result.Action == nil {
				t.Fatal("nil action")
			}
			if result.RawContent != tc.content {
				t.Fatalf("raw content = %q, want %q", result.RawContent, tc.content)
			}
			tc.check(t, result.Action)
		})
	}
}

func TestPlannerValidationFailures(t *testing.T) {
	cases := map[string]string{
		"extra coordinate field":   `{"action":"click","target":"X","x":0.5}`,
		"extra per-action field":   `{"action":"click","target":"X","keys":["a"]}`,
		"missing target":           `{"action":"click"}`,
		"empty target":             `{"action":"click","target":""}`,
		"present empty type tgt":   `{"action":"type","text":"hi","target":""}`,
		"missing text":             `{"action":"type"}`,
		"empty keys":               `{"action":"hotkey","keys":[]}`,
		"empty key entry":          `{"action":"hotkey","keys":[""]}`,
		"scroll both zero":         `{"action":"scroll","dx":0,"dy":0}`,
		"scroll missing dy":        `{"action":"scroll","dx":1}`,
		"scroll fractional dx":     `{"action":"scroll","dx":1.5,"dy":0}`,
		"wait zero":                `{"action":"wait","seconds":0}`,
		"wait too large":           `{"action":"wait","seconds":61}`,
		"wait negative":            `{"action":"wait","seconds":-1}`,
		"wait wrong type":          `{"action":"wait","seconds":"3"}`,
		"invalid button":           `{"action":"click","target":"X","button":"up"}`,
		"unknown action":           `{"action":"teleport","target":"X"}`,
		"missing action":           `{"target":"X"}`,
		"done with target":         `{"action":"done","target":"X"}`,
		"ask user empty question":  `{"action":"ask_user","question":""}`,
		"trailing object":          `{"action":"done"} {}`,
		"trailing garbage":         `{"action":"done"} xyz`,
		"not json":                 `hello`,
		"present empty scroll tgt": `{"action":"scroll","dx":0,"dy":1,"target":""}`,
	}
	for name, content := range cases {
		t.Run(name, func(t *testing.T) {
			sp := fixedPlanner(t, content)
			result, err := sp.client(t).Plan(context.Background(), []Message{TextMessage("user", "go")}, 0)
			if !errors.Is(err, ErrInvalidAction) {
				t.Fatalf("Plan(%q) error = %v, want ErrInvalidAction", content, err)
			}
			if result.Action != nil {
				t.Fatalf("action = %+v, want nil", result.Action)
			}
			if result.RawContent != content {
				t.Fatalf("raw content = %q, want preserved %q", result.RawContent, content)
			}
		})
	}
}

func TestPlannerRejectsClientSideBadInput(t *testing.T) {
	sp := fixedPlanner(t, `{"action":"done"}`)
	client := sp.client(t)
	if _, err := client.Plan(context.Background(), nil, 0); !errors.Is(err, ErrInvalidRequest) {
		t.Fatalf("no messages error = %v, want ErrInvalidRequest", err)
	}
	if _, err := client.Plan(context.Background(), []Message{TextMessage("bogus", "x")}, 0); !errors.Is(err, ErrInvalidRequest) {
		t.Fatalf("bad role error = %v, want ErrInvalidRequest", err)
	}
	if sp.calls() != 0 {
		t.Fatalf("server called %d times for invalid client input", sp.calls())
	}
}

func TestPlanValidatedReasksThenSucceeds(t *testing.T) {
	sp := newScriptedPlanner(t, func(call int, _ []byte) (int, string) {
		if call == 1 {
			return http.StatusOK, completionJSON(`{"action":"click"}`)
		}
		return http.StatusOK, completionJSON(`{"action":"click","target":"Export"}`)
	})
	result, err := sp.client(t).PlanValidated(
		context.Background(), []Message{TextMessage("user", "go")}, 2)
	if err != nil {
		t.Fatalf("PlanValidated: %v", err)
	}
	if result.Action == nil || *result.Action.Target != "Export" {
		t.Fatalf("action = %+v, want Export click", result.Action)
	}
	if sp.calls() != 2 {
		t.Fatalf("calls = %d, want 2", sp.calls())
	}
	var second map[string]any
	if err := json.Unmarshal(sp.body(2), &second); err != nil {
		t.Fatalf("decode second request: %v", err)
	}
	msgs, ok := second["messages"].([]any)
	if !ok || len(msgs) != 3 {
		t.Fatalf("second request messages = %v, want original + assistant + user", second["messages"])
	}
	assistant, isObject := msgs[1].(map[string]any)
	if !isObject {
		t.Fatalf("appended assistant message = %v, want object", msgs[1])
	}
	if assistant["content"] != `{"action":"click"}` {
		t.Fatalf("appended assistant content = %v, want raw invalid reply", assistant["content"])
	}
	user, isObject := msgs[2].(map[string]any)
	if !isObject {
		t.Fatalf("appended user message = %v, want object", msgs[2])
	}
	note, isText := user["content"].(string)
	if !isText {
		t.Fatalf("appended user content = %v, want text", user["content"])
	}
	if !strings.Contains(note, "validation") {
		t.Fatalf("appended user note %q does not mention validation", note)
	}
	if user["role"] != "user" {
		t.Fatalf("appended note role = %v, want user", user["role"])
	}
}

func TestPlanValidatedExhaustsReasks(t *testing.T) {
	sp := fixedPlanner(t, `{"action":"click"}`)
	result, err := sp.client(t).PlanValidated(context.Background(), []Message{TextMessage("user", "go")}, 2)
	if !errors.Is(err, ErrInvalidAction) {
		t.Fatalf("error = %v, want ErrInvalidAction", err)
	}
	if result.Action != nil || result.RawContent != `{"action":"click"}` {
		t.Fatalf("result = %+v, want raw preserved and no action", result)
	}
	if sp.calls() != 3 {
		t.Fatalf("calls = %d, want 3 (initial + 2 reasks)", sp.calls())
	}

	// Negative maxReasks behaves as zero.
	sp2 := fixedPlanner(t, `{"action":"click"}`)
	_, err = sp2.client(t).PlanValidated(context.Background(), []Message{TextMessage("user", "go")}, -5)
	if !errors.Is(err, ErrInvalidAction) {
		t.Fatalf("negative reasks error = %v, want ErrInvalidAction", err)
	}
	if sp2.calls() != 1 {
		t.Fatalf("negative reasks calls = %d, want 1", sp2.calls())
	}
}

func TestPlannerErrorEnvelopes(t *testing.T) {
	cases := []struct {
		name     string
		status   int
		code     string
		sentinel error
	}{
		{"model not found", http.StatusNotFound, "model_not_found", ErrModelNotFound},
		{"not ready", http.StatusServiceUnavailable, "not_ready", ErrNotReady},
		{"planner error", http.StatusBadGateway, "planner_error", ErrInferenceError},
		{"unsupported stream", http.StatusBadRequest, "unsupported_parameter", ErrUnsupportedParameter},
		{"invalid request", http.StatusBadRequest, "invalid_request", ErrInvalidRequest},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			payload := fmt.Sprintf(`{"error":{"message":"nope","type":"server_error","code":%q}}`, tc.code)
			sp := newScriptedPlanner(t, func(int, []byte) (int, string) { return tc.status, payload })
			_, err := sp.client(t).Plan(context.Background(), []Message{TextMessage("user", "go")}, 0)
			if !errors.Is(err, tc.sentinel) {
				t.Fatalf("error = %v (status %d code %s), want sentinel %v", err, tc.status, tc.code, tc.sentinel)
			}
			var apiErr *APIError
			if !errors.As(err, &apiErr) {
				t.Fatalf("error %T does not unwrap to APIError", err)
			}
			if apiErr.StatusCode != tc.status || apiErr.Code != tc.code || apiErr.Message != "nope" {
				t.Fatalf("APIError = %+v, want status %d code %s message nope", apiErr, tc.status, tc.code)
			}
		})
	}
}

func TestPlannerMalformedSuccess(t *testing.T) {
	sp := newScriptedPlanner(t, func(int, []byte) (int, string) { return http.StatusOK, `{` })
	_, err := sp.client(t).Plan(context.Background(), []Message{TextMessage("user", "go")}, 0)
	if !errors.Is(err, ErrInvalidResponse) {
		t.Fatalf("malformed JSON error = %v, want ErrInvalidResponse", err)
	}

	sp2 := newScriptedPlanner(t, func(int, []byte) (int, string) {
		return http.StatusOK, `{"id":"x","choices":[],"usage":{}}`
	})
	_, err = sp2.client(t).Plan(context.Background(), []Message{TextMessage("user", "go")}, 0)
	if !errors.Is(err, ErrInvalidResponse) {
		t.Fatalf("no choices error = %v, want ErrInvalidResponse", err)
	}
}

func TestPlannerClientRejectsBadBaseURL(t *testing.T) {
	for _, bad := range []string{"", "   ", "://nope", "ftp://host", "/relative"} {
		if _, err := NewPlannerClient(bad); !errors.Is(err, ErrInvalidOption) {
			t.Errorf("NewPlannerClient(%q) error = %v, want ErrInvalidOption", bad, err)
		}
	}
	if _, err := NewPlannerClient("http://127.0.0.1:8081/"); err != nil {
		t.Fatalf("trailing slash base URL rejected: %v", err)
	}
}

func TestActionValidateDirect(t *testing.T) {
	action := &Action{Action: ActionClick, Target: strPtr("X"), Button: strPtr("middle")}
	if err := action.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	action.Button = strPtr("sideways")
	if err := action.Validate(); !errors.Is(err, ErrInvalidAction) {
		t.Fatalf("bad button error = %v, want ErrInvalidAction", err)
	}
	var nilAction *Action
	if err := nilAction.Validate(); !errors.Is(err, ErrInvalidAction) {
		t.Fatalf("nil action error = %v, want ErrInvalidAction", err)
	}
}
