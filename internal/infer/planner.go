package infer

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/servusdei2018/parasail/internal/input"
)

// maxResponseBytes bounds sidecar response body reads.
const maxResponseBytes = 1 << 20

// defaultHTTPTimeout is the default timeout for sidecar HTTP clients
// built without a custom client.
const defaultHTTPTimeout = 60 * time.Second

const (
	// chatCompletionsPath is the planner endpoint path.
	chatCompletionsPath = "/v1/chat/completions"
	// plannerSchemaName is the name of the action JSON schema sent in
	// response_format requests.
	plannerSchemaName = "parasail_action"
	// contentTypeJSON is the JSON request content type.
	contentTypeJSON = "application/json"
)

// Action names emitted by the planner.
const (
	// ActionClick moves to a grounded target and clicks it.
	ActionClick = "click"
	// ActionType types text, optionally at a grounded target.
	ActionType = "type"
	// ActionHotkey presses keys together.
	ActionHotkey = "hotkey"
	// ActionScroll scrolls by detents, optionally at a target.
	ActionScroll = "scroll"
	// ActionWait pauses for a bounded duration.
	ActionWait = "wait"
	// ActionDone finishes the task with an optional summary.
	ActionDone = "done"
	// ActionAskUser asks the user a question.
	ActionAskUser = "ask_user"
)

// Message is one chat message sent to the planner. Content is the
// text part. Image, when non-nil, adds an image part after the text.
type Message struct {
	// Role is "system", "user", or "assistant".
	Role string
	// Content is the message text.
	Content string
	// Image is the optional image part, rendered as a data URL.
	Image *Image
}

// TextMessage returns a text-only Message.
func TextMessage(role, content string) Message {
	return Message{Role: role, Content: content}
}

// ImageMessage returns a Message with text and an image part.
func ImageMessage(role, content string, img Image) Message {
	return Message{Role: role, Content: content, Image: &img}
}

type messageWireText struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type messageWireImagePart struct {
	Role    string           `json:"role"`
	Content []messagePartRef `json:"content"`
}

type messagePartRef struct {
	Type     string          `json:"type"`
	Text     string          `json:"text,omitempty"`
	ImageURL *imageURLObject `json:"image_url,omitempty"`
}

type imageURLObject struct {
	URL string `json:"url"`
}

// MarshalJSON renders a text-only message with a string content, or an
// image message with text and image_url parts where the image URL is
// data:<media_type>;base64,<data>.
func (m Message) MarshalJSON() ([]byte, error) {
	if m.Image == nil {
		return json.Marshal(messageWireText{Role: m.Role, Content: m.Content})
	}
	dataURL := "data:" + m.Image.MediaType + ";base64," + m.Image.Data
	wire := messageWireImagePart{
		Role: m.Role,
		Content: []messagePartRef{
			{Type: "text", Text: m.Content},
			{Type: "image_url", ImageURL: &imageURLObject{URL: dataURL}},
		},
	}
	return json.Marshal(wire)
}

// Action is a validated planner action. Optional fields are pointers
// so presence can be distinguished from absence: a nil pointer means
// the field was omitted (or sent as null).
type Action struct {
	// Action is the action name, one of the Action* constants.
	Action string `json:"action"`
	// Target is the click target (click), the focus target (type),
	// or the scroll target (scroll), when present.
	Target *string `json:"target,omitempty"`
	// Button is the click button when present.
	Button *string `json:"button,omitempty"`
	// Double requests a double click when present and true.
	Double *bool `json:"double,omitempty"`
	// Text is the text to type for a type action.
	Text *string `json:"text,omitempty"`
	// Submit requests an Enter keypress after typing.
	Submit *bool `json:"submit,omitempty"`
	// Keys lists the keys for a hotkey action.
	Keys []string `json:"keys,omitempty"`
	// DX is the horizontal scroll detents for a scroll action.
	DX *int `json:"dx,omitempty"`
	// DY is the vertical scroll detents for a scroll action.
	DY *int `json:"dy,omitempty"`
	// Seconds is the pause duration for a wait action.
	Seconds *float64 `json:"seconds,omitempty"`
	// Summary is the optional completion summary for a done action.
	Summary *string `json:"summary,omitempty"`
	// Question is the question for an ask_user action.
	Question *string `json:"question,omitempty"`
}

// EffectiveButton returns the click button, defaulting to left when
// the action omits it.
func (a *Action) EffectiveButton() input.Button {
	if a == nil || a.Button == nil {
		return input.ButtonLeft
	}
	return input.Button(*a.Button)
}

// EffectiveDouble returns whether a double click was requested.
func (a *Action) EffectiveDouble() bool {
	return a != nil && a.Double != nil && *a.Double
}

// EffectiveSubmit returns whether Enter should follow typing.
func (a *Action) EffectiveSubmit() bool {
	return a != nil && a.Submit != nil && *a.Submit
}

// HasTarget reports whether the action carries a target.
func (a *Action) HasTarget() bool {
	return a != nil && a.Target != nil
}

// actionWire is the decode union for planner output: every grammar
// field, decoded with unknown fields rejected.
type actionWire struct {
	Action   string   `json:"action"`
	Target   *string  `json:"target"`
	Button   *string  `json:"button"`
	Double   *bool    `json:"double"`
	Text     *string  `json:"text"`
	Submit   *bool    `json:"submit"`
	Keys     []string `json:"keys"`
	DX       *int     `json:"dx"`
	DY       *int     `json:"dy"`
	Seconds  *float64 `json:"seconds"`
	Summary  *string  `json:"summary"`
	Question *string  `json:"question"`
}

// parseAction decodes exactly one JSON action object from content,
// rejecting unknown fields, wrong types, and trailing data, then
// validates the result against the grammar.
func parseAction(content string) (*Action, error) {
	decoder := json.NewDecoder(strings.NewReader(content))
	decoder.DisallowUnknownFields()
	var wire actionWire
	if err := decoder.Decode(&wire); err != nil {
		return nil, fmt.Errorf("%w: decode: %w", ErrInvalidAction, err)
	}
	var extra any
	if err := decoder.Decode(&extra); !errors.Is(err, io.EOF) {
		if err == nil {
			return nil, fmt.Errorf("%w: trailing data after action object", ErrInvalidAction)
		}
		return nil, fmt.Errorf("%w: trailing data: %w", ErrInvalidAction, err)
	}
	action := &Action{
		Action:   wire.Action,
		Target:   wire.Target,
		Button:   wire.Button,
		Double:   wire.Double,
		Text:     wire.Text,
		Submit:   wire.Submit,
		Keys:     wire.Keys,
		DX:       wire.DX,
		DY:       wire.DY,
		Seconds:  wire.Seconds,
		Summary:  wire.Summary,
		Question: wire.Question,
	}
	if err := action.Validate(); err != nil {
		return nil, err
	}
	return action, nil
}

// Validate reports whether the action matches the grammar for its
// kind: required fields present with the right shapes, no fields
// belonging to other kinds, and enum and range constraints met.
func (a *Action) Validate() error {
	if a == nil {
		return fmt.Errorf("%w: nil action", ErrInvalidAction)
	}
	switch a.Action {
	case ActionClick:
		return a.validateClick()
	case ActionType:
		return a.validateType()
	case ActionHotkey:
		return a.validateHotkey()
	case ActionScroll:
		return a.validateScroll()
	case ActionWait:
		return a.validateWait()
	case ActionDone:
		return a.checkAllowed("action", "summary")
	case ActionAskUser:
		if err := a.checkAllowed("action", "question"); err != nil {
			return err
		}
		return requireNonEmpty(a.Question, "question")
	default:
		return fmt.Errorf("%w: unknown action %q", ErrInvalidAction, a.Action)
	}
}

// presentFieldNames returns the grammar fields present on the action,
// in a fixed order, for extra-field detection.
func (a *Action) presentFieldNames() []string {
	type fieldPresence struct {
		name    string
		present bool
	}
	fields := []fieldPresence{
		{"target", a.Target != nil},
		{"button", a.Button != nil},
		{"double", a.Double != nil},
		{"text", a.Text != nil},
		{"submit", a.Submit != nil},
		{"keys", a.Keys != nil},
		{"dx", a.DX != nil},
		{"dy", a.DY != nil},
		{"seconds", a.Seconds != nil},
		{"summary", a.Summary != nil},
		{"question", a.Question != nil},
	}
	names := make([]string, 0, len(fields))
	for _, field := range fields {
		if field.present {
			names = append(names, field.name)
		}
	}
	return names
}

// checkAllowed rejects fields outside the allowed set for this kind.
func (a *Action) checkAllowed(allowed ...string) error {
	allowedSet := make(map[string]bool, len(allowed)+1)
	allowedSet["action"] = true
	for _, name := range allowed {
		allowedSet[name] = true
	}
	for _, name := range a.presentFieldNames() {
		if !allowedSet[name] {
			return fmt.Errorf("%w: field %q is not valid for action %q", ErrInvalidAction, name, a.Action)
		}
	}
	return nil
}

// requireNonEmpty rejects a nil or empty string field.
func requireNonEmpty(value *string, name string) error {
	if value == nil {
		return fmt.Errorf("%w: missing required field %q", ErrInvalidAction, name)
	}
	if *value == "" {
		return fmt.Errorf("%w: field %q must be non-empty", ErrInvalidAction, name)
	}
	return nil
}

// optionalNonEmpty rejects a present-but-empty optional string field.
func optionalNonEmpty(value *string, name string) error {
	if value != nil && *value == "" {
		return fmt.Errorf("%w: field %q must be non-empty when present", ErrInvalidAction, name)
	}
	return nil
}

func (a *Action) validateClick() error {
	if err := a.checkAllowed("target", "button", "double"); err != nil {
		return err
	}
	if err := requireNonEmpty(a.Target, "target"); err != nil {
		return err
	}
	if a.Button != nil {
		switch input.Button(*a.Button) {
		case input.ButtonLeft, input.ButtonRight, input.ButtonMiddle:
		default:
			return fmt.Errorf("%w: invalid button %q", ErrInvalidAction, *a.Button)
		}
	}
	return nil
}

func (a *Action) validateType() error {
	if err := a.checkAllowed("target", "text", "submit"); err != nil {
		return err
	}
	if a.Text == nil {
		return fmt.Errorf("%w: missing required field %q", ErrInvalidAction, "text")
	}
	return optionalNonEmpty(a.Target, "target")
}

func (a *Action) validateHotkey() error {
	if err := a.checkAllowed("keys"); err != nil {
		return err
	}
	if len(a.Keys) == 0 {
		return fmt.Errorf("%w: field %q requires at least one key", ErrInvalidAction, "keys")
	}
	for _, key := range a.Keys {
		if key == "" {
			return fmt.Errorf("%w: field %q contains an empty key", ErrInvalidAction, "keys")
		}
	}
	return nil
}

func (a *Action) validateScroll() error {
	if err := a.checkAllowed("target", "dx", "dy"); err != nil {
		return err
	}
	if a.DX == nil {
		return fmt.Errorf("%w: missing required field %q", ErrInvalidAction, "dx")
	}
	if a.DY == nil {
		return fmt.Errorf("%w: missing required field %q", ErrInvalidAction, "dy")
	}
	if *a.DX == 0 && *a.DY == 0 {
		return fmt.Errorf("%w: scroll requires a non-zero dx or dy", ErrInvalidAction)
	}
	return optionalNonEmpty(a.Target, "target")
}

func (a *Action) validateWait() error {
	if err := a.checkAllowed("seconds"); err != nil {
		return err
	}
	if a.Seconds == nil {
		return fmt.Errorf("%w: missing required field %q", ErrInvalidAction, "seconds")
	}
	if !isFinite(*a.Seconds) || *a.Seconds <= 0 || *a.Seconds > 60 {
		return fmt.Errorf("%w: seconds %v outside (0,60]", ErrInvalidAction, *a.Seconds)
	}
	return nil
}

// actionJSONSchema is the guided-decoding schema for planner output:
// one object per action kind with additionalProperties disabled.
// Optional fields are nullable so guided decoders may emit them as
// null; the Go validator remains authoritative.
const actionJSONSchema = `{
  "type": "object",
  "additionalProperties": false,
  "required": ["action"],
  "properties": {"action": {"type": "string"}},
  "oneOf": [
    {"type": "object", "additionalProperties": false,
     "required": ["action", "target", "button", "double"],
     "properties": {
       "action": {"const": "click"},
       "target": {"type": "string", "minLength": 1},
       "button": {"type": ["string", "null"], "enum": ["left", "right", "middle", null]},
       "double": {"type": ["boolean", "null"]}}},
    {"type": "object", "additionalProperties": false,
     "required": ["action", "target", "text", "submit"],
     "properties": {
       "action": {"const": "type"},
       "target": {"type": ["string", "null"], "minLength": 1},
       "text": {"type": "string"},
       "submit": {"type": ["boolean", "null"]}}},
    {"type": "object", "additionalProperties": false,
     "required": ["action", "keys"],
     "properties": {
       "action": {"const": "hotkey"},
       "keys": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}}}},
    {"type": "object", "additionalProperties": false,
     "required": ["action", "target", "dx", "dy"],
     "properties": {
       "action": {"const": "scroll"},
       "target": {"type": ["string", "null"], "minLength": 1},
       "dx": {"type": "integer"},
       "dy": {"type": "integer"}}},
    {"type": "object", "additionalProperties": false,
     "required": ["action", "seconds"],
     "properties": {
       "action": {"const": "wait"},
       "seconds": {"type": "number", "exclusiveMinimum": 0, "maximum": 60}}},
    {"type": "object", "additionalProperties": false,
     "required": ["action", "summary"],
     "properties": {
       "action": {"const": "done"},
       "summary": {"type": ["string", "null"]}}},
    {"type": "object", "additionalProperties": false,
     "required": ["action", "question"],
     "properties": {
       "action": {"const": "ask_user"},
       "question": {"type": "string", "minLength": 1}}}
  ]
}`

// Usage reports token counts from a planner completion.
type Usage struct {
	// PromptTokens is the prompt token count.
	PromptTokens int `json:"prompt_tokens"`
	// CompletionTokens is the completion token count.
	CompletionTokens int `json:"completion_tokens"`
	// TotalTokens is the total token count.
	TotalTokens int `json:"total_tokens"`
}

// PlanResult is the outcome of a planner request. On a validation
// failure Action is nil and RawContent preserves the model output for
// inspection and re-asking.
type PlanResult struct {
	// Action is the validated action, or nil on failure.
	Action *Action
	// RawContent is the raw assistant content string.
	RawContent string
	// Usage reports the completion token usage.
	Usage Usage
}

// PlannerClient talks to the planner chat endpoint of a sidecar.
type PlannerClient struct {
	baseURL    string
	httpClient *http.Client
	timeout    time.Duration
}

// PlannerOption configures a PlannerClient.
type PlannerOption func(*PlannerClient)

// WithPlannerHTTPClient uses client for planner requests. When set,
// the timeout option does not apply; the client's own Timeout
// governs.
func WithPlannerHTTPClient(client *http.Client) PlannerOption {
	return func(c *PlannerClient) {
		if client != nil {
			c.httpClient = client
		}
	}
}

// WithPlannerTimeout sets the timeout used when no custom HTTP client
// is supplied. Non-positive values are ignored.
func WithPlannerTimeout(timeout time.Duration) PlannerOption {
	return func(c *PlannerClient) {
		if timeout > 0 {
			c.timeout = timeout
		}
	}
}

// NewPlannerClient returns a PlannerClient for baseURL, which may or
// may not have a trailing slash. The default HTTP client timeout is
// 60s unless overridden with WithPlannerTimeout.
func NewPlannerClient(baseURL string, opts ...PlannerOption) (*PlannerClient, error) {
	trimmed := strings.TrimSpace(baseURL)
	parsed, err := url.Parse(trimmed)
	if err != nil || parsed.Host == "" || (parsed.Scheme != "http" && parsed.Scheme != "https") {
		return nil, fmt.Errorf("%w: invalid base URL %q", ErrInvalidOption, baseURL)
	}
	client := &PlannerClient{
		baseURL: strings.TrimRight(trimmed, "/"),
		timeout: defaultHTTPTimeout,
	}
	for _, opt := range opts {
		opt(client)
	}
	return client, nil
}

// client returns the HTTP client to use for requests.
func (c *PlannerClient) client() *http.Client {
	if c.httpClient != nil {
		return c.httpClient
	}
	return &http.Client{Timeout: c.timeout}
}

type plannerRequest struct {
	Messages       []Message          `json:"messages"`
	Temperature    float64            `json:"temperature"`
	ResponseFormat plannerResponseFmt `json:"response_format"`
}

type plannerResponseFmt struct {
	Type       string             `json:"type"`
	JSONSchema plannerSchemaParam `json:"json_schema"`
}

type plannerSchemaParam struct {
	Name   string          `json:"name"`
	Strict bool            `json:"strict"`
	Schema json.RawMessage `json:"schema"`
}

type plannerCompletion struct {
	Choices []struct {
		Message struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Usage Usage `json:"usage"`
}

type openAIErrorEnvelope struct {
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
		Code    string `json:"code"`
	} `json:"error"`
}

// Plan sends messages to the planner with the given temperature and
// returns the validated action. On a grammar validation failure the
// result carries the raw content and the error wraps ErrInvalidAction.
func (c *PlannerClient) Plan(ctx context.Context, messages []Message, temperature float64) (PlanResult, error) {
	if c == nil {
		return PlanResult{}, fmt.Errorf("%w: planner client", ErrNilClient)
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return PlanResult{}, err
	}
	if err := validateMessages(messages, temperature); err != nil {
		return PlanResult{}, err
	}
	payload, err := json.Marshal(plannerRequest{
		Messages:    messages,
		Temperature: temperature,
		ResponseFormat: plannerResponseFmt{
			Type: "json_schema",
			JSONSchema: plannerSchemaParam{
				Name:   plannerSchemaName,
				Strict: true,
				Schema: json.RawMessage(actionJSONSchema),
			},
		},
	})
	if err != nil {
		return PlanResult{}, fmt.Errorf("%w: marshal planner request: %w", ErrInvalidRequest, err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+chatCompletionsPath, bytes.NewReader(payload))
	if err != nil {
		return PlanResult{}, fmt.Errorf("%w: build planner request: %w", ErrInvalidRequest, err)
	}
	req.Header.Set("Content-Type", contentTypeJSON)
	resp, err := c.client().Do(req)
	if err != nil {
		return PlanResult{}, fmt.Errorf("planner request: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	if err != nil {
		return PlanResult{}, fmt.Errorf("planner response read: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return PlanResult{}, decodeOpenAIError(resp.StatusCode, body)
	}
	var completion plannerCompletion
	if decodeErr := json.Unmarshal(body, &completion); decodeErr != nil {
		return PlanResult{}, fmt.Errorf("%w: decode planner response: %w", ErrInvalidResponse, decodeErr)
	}
	if len(completion.Choices) == 0 {
		return PlanResult{}, fmt.Errorf("%w: planner response has no choices", ErrInvalidResponse)
	}
	raw := completion.Choices[0].Message.Content
	action, err := parseAction(raw)
	if err != nil {
		return PlanResult{RawContent: raw, Usage: completion.Usage}, err
	}
	return PlanResult{Action: action, RawContent: raw, Usage: completion.Usage}, nil
}

// PlanValidated calls Plan at temperature 0 and, when the returned
// action fails validation, re-asks with the raw assistant reply and a
// user message describing the validation error, up to maxReasks extra
// attempts. A negative maxReasks is treated as 0. Non-validation
// errors (transport, API, malformed responses) are returned at once.
func (c *PlannerClient) PlanValidated(ctx context.Context, messages []Message, maxReasks int) (PlanResult, error) {
	if maxReasks < 0 {
		maxReasks = 0
	}
	current := messages
	for attempt := 0; ; attempt++ {
		result, err := c.Plan(ctx, current, 0)
		if err == nil {
			return result, nil
		}
		if !errors.Is(err, ErrInvalidAction) || attempt >= maxReasks {
			return result, err
		}
		next := make([]Message, 0, len(current)+2)
		next = append(next, current...)
		next = append(next, TextMessage("assistant", result.RawContent))
		note := fmt.Sprintf(
			"The previous response failed validation: %v. Reply with exactly one JSON action object matching the grammar and no other text.",
			err,
		)
		next = append(next, TextMessage("user", note))
		current = next
	}
}

// validateMessages checks planner inputs before sending.
func validateMessages(messages []Message, temperature float64) error {
	if !isFinite(temperature) {
		return fmt.Errorf("%w: temperature must be finite", ErrInvalidRequest)
	}
	if len(messages) == 0 {
		return fmt.Errorf("%w: at least one message is required", ErrInvalidRequest)
	}
	for i := range messages {
		message := &messages[i]
		switch message.Role {
		case "system", "user", "assistant":
		default:
			return fmt.Errorf("%w: invalid message role %q", ErrInvalidRequest, message.Role)
		}
		if message.Image != nil {
			if message.Image.MediaType == "" || message.Image.Data == "" {
				return fmt.Errorf("%w: message image requires media type and data", ErrInvalidRequest)
			}
		}
	}
	return nil
}

// decodeOpenAIError parses the OpenAI error envelope into an APIError.
func decodeOpenAIError(statusCode int, body []byte) error {
	var envelope openAIErrorEnvelope
	if err := json.Unmarshal(body, &envelope); err == nil && envelope.Error != nil {
		return &APIError{
			StatusCode: statusCode,
			Code:       envelope.Error.Code,
			Message:    envelope.Error.Message,
		}
	}
	return &APIError{
		StatusCode: statusCode,
		Message:    strings.TrimSpace(string(body)),
	}
}
