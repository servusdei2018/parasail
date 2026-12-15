package infer

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

// testImagePNG returns an encoded solid test image of the given size.
func testImagePNG(t *testing.T, width, height int) Image {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	for y := range height {
		for x := range width {
			img.SetRGBA(x, y, color.RGBA{R: uint8(x), G: uint8(y), B: uint8(x + y), A: 255})
		}
	}
	encoded, err := EncodeImage(img)
	if err != nil {
		t.Fatalf("EncodeImage: %v", err)
	}
	return encoded
}

// scriptedSystemOne is a recording systemone endpoint. respond
// returns the HTTP status and body for each 1-based call.
type scriptedSystemOne struct {
	mu      sync.Mutex
	bodies  [][]byte
	paths   []string
	respond func(call int, body []byte) (int, string)
	server  *httptest.Server
}

func newScriptedSystemOne(t *testing.T, respond func(call int, body []byte) (int, string)) *scriptedSystemOne {
	t.Helper()
	so := &scriptedSystemOne{respond: respond}
	so.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read request body: %v", err)
		}
		so.mu.Lock()
		so.bodies = append(so.bodies, body)
		so.paths = append(so.paths, r.URL.Path)
		call := len(so.bodies)
		respondFn := so.respond
		so.mu.Unlock()
		status, payload := respondFn(call, body)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		writeTestBody(t, w, payload)
	}))
	t.Cleanup(so.server.Close)
	return so
}

func (so *scriptedSystemOne) calls() int {
	so.mu.Lock()
	defer so.mu.Unlock()
	return len(so.bodies)
}

func (so *scriptedSystemOne) body(call int) []byte {
	so.mu.Lock()
	defer so.mu.Unlock()
	return so.bodies[call-1]
}

func (so *scriptedSystemOne) client(t *testing.T) *SystemOneClient {
	t.Helper()
	client, err := NewSystemOneClient(so.server.URL)
	if err != nil {
		t.Fatalf("NewSystemOneClient: %v", err)
	}
	return client
}

// fixedSystemOne returns a server always replying with body.
func fixedSystemOne(t *testing.T, status int, body string) *scriptedSystemOne {
	t.Helper()
	return newScriptedSystemOne(t, func(int, []byte) (int, string) { return status, body })
}

// batchResponseBody builds a systemone response with all four kinds.
func batchResponseBody() string {
	return `{"supports_box":true,"latency_ms":12.5,"results":{` +
		`"n1":{"id":"n1","kind":"noul","prob":0.7},` +
		`"c1":{"id":"c1","kind":"choice","choice_index":1,"choice_label":"B",` +
		`"choice_probs":[0.2,0.8],"confidence":0.8},` +
		`"s1":{"id":"s1","kind":"score","score":2,"confidence":0.7,"score_probs":[0.1,0.2,0.7]},` +
		`"b1":{"id":"b1","kind":"box","found":true,"found_prob":0.9,"confidence":0.8,` +
		`"box":{"left":0.1,"top":0.2,"right":0.3,"bottom":0.4}}}}`
}

func batchQueries() []Query {
	desc := "the B option"
	return []Query{
		NoulQuery("n1", "visible?", "", ""),
		ChoiceQuery("c1", "which?", []ChoiceOption{{Label: "A"}, {Label: "B", Description: &desc}}),
		ScoreQuery("s1", "how clear?", []string{"hidden", "dim", "clear"}),
		BoxQuery("b1", "where?"),
	}
}

func TestQueryMarshalCriteriaShapes(t *testing.T) {
	desc := "bee"
	cases := []struct {
		name     string
		query    Query
		contains []string
		excludes []string
	}{
		{
			name:     "noul both empty omits criteria",
			query:    NoulQuery("q", "visible?", "", ""),
			excludes: []string{"criteria"},
		},
		{
			name:     "noul partial criteria",
			query:    NoulQuery("q", "visible?", "it is there", ""),
			contains: []string{`"criteria":{"true":"it is there"}`},
			excludes: []string{`"false"`},
		},
		{
			name:     "noul full criteria",
			query:    NoulQuery("q", "visible?", "yes means there", "no means gone"),
			contains: []string{`"criteria":{"true":"yes means there","false":"no means gone"}`},
		},
		{
			name:     "choice array order and optional description",
			query:    ChoiceQuery("q", "pick", []ChoiceOption{{Label: "A"}, {Label: "B", Description: &desc}}),
			contains: []string{`"criteria":[{"label":"A"},{"label":"B","description":"bee"}]`},
		},
		{
			name:     "score array of strings",
			query:    ScoreQuery("q", "rate", []string{"low", "high"}),
			contains: []string{`"criteria":["low","high"]`},
		},
		{
			name:     "box omits criteria",
			query:    BoxQuery("q", "where?"),
			excludes: []string{"criteria"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			raw, err := json.Marshal(tc.query)
			if err != nil {
				t.Fatalf("Marshal: %v", err)
			}
			for _, want := range tc.contains {
				if !strings.Contains(string(raw), want) {
					t.Fatalf("wire %s does not contain %s", raw, want)
				}
			}
			for _, unwanted := range tc.excludes {
				if strings.Contains(string(raw), unwanted) {
					t.Fatalf("wire %s unexpectedly contains %s", raw, unwanted)
				}
			}
		})
	}
}

func TestSystemOneBatchRequestAndResponse(t *testing.T) {
	so := fixedSystemOne(t, http.StatusOK, batchResponseBody())
	img := testImagePNG(t, 8, 6)
	resp, err := so.client(t).Query(context.Background(), img, batchQueries())
	if err != nil {
		t.Fatalf("Query: %v", err)
	}
	if !resp.SupportsBox || resp.LatencyMS != 12.5 {
		t.Fatalf("response header = %+v, want supports_box true latency 12.5", resp)
	}
	if *resp.Results["n1"].Prob != 0.7 {
		t.Fatalf("noul prob = %v, want 0.7", resp.Results["n1"].Prob)
	}
	if *resp.Results["c1"].ChoiceIndex != 1 || *resp.Results["c1"].ChoiceLabel != "B" {
		t.Fatalf("choice = %+v, want index 1 label B", resp.Results["c1"])
	}
	if *resp.Results["s1"].Score != 2 {
		t.Fatalf("score = %v, want level index 2", resp.Results["s1"].Score)
	}
	box := resp.Results["b1"].Box
	if box == nil || *box != (Box{Left: 0.1, Top: 0.2, Right: 0.3, Bottom: 0.4}) {
		t.Fatalf("box = %+v", box)
	}
	if so.paths[0] != "/v1/systemone" {
		t.Fatalf("path = %s, want /v1/systemone", so.paths[0])
	}

	// The captured request image is raw base64 PNG with no prefix.
	var req struct {
		Image struct {
			MediaType string `json:"media_type"`
			Data      string `json:"data"`
		} `json:"image"`
		Queries []struct {
			ID       string `json:"id"`
			Kind     string `json:"kind"`
			Criteria any    `json:"criteria"`
		} `json:"queries"`
	}
	if decodeErr := json.Unmarshal(so.body(1), &req); decodeErr != nil {
		t.Fatalf("decode captured request: %v", decodeErr)
	}
	if strings.HasPrefix(req.Image.Data, "data:") {
		t.Fatal("image data carries a data: prefix")
	}
	if req.Image.MediaType != "image/png" {
		t.Fatalf("media_type = %q, want image/png", req.Image.MediaType)
	}
	pngBytes, err := base64.StdEncoding.DecodeString(req.Image.Data)
	if err != nil {
		t.Fatalf("image data is not standard base64: %v", err)
	}
	decoded, err := png.Decode(bytes.NewReader(pngBytes))
	if err != nil {
		t.Fatalf("image data does not decode as PNG: %v", err)
	}
	if decoded.Bounds().Dx() != 8 || decoded.Bounds().Dy() != 6 {
		t.Fatalf("decoded PNG = %v, want 8x6", decoded.Bounds())
	}
	if len(req.Queries) != 4 || req.Queries[3].Kind != "box" {
		t.Fatalf("captured queries = %+v, want 4 ending in box", req.Queries)
	}

	// Raw body must not carry criteria for the plain noul or the box.
	if strings.Contains(string(so.body(1)), `"id":"n1","kind":"noul","instructions":"visible?"}`) != true {
		t.Fatalf("plain noul wire shape wrong: %s", so.body(1))
	}
}

func TestSystemOneClientSideValidation(t *testing.T) {
	so := fixedSystemOne(t, http.StatusOK, batchResponseBody())
	client := so.client(t)
	img := testImagePNG(t, 4, 4)
	eleven := make([]string, 0, 11)
	for i := range 11 {
		eleven = append(eleven, fmt.Sprintf("level %d", i))
	}
	cases := []struct {
		name    string
		img     Image
		queries []Query
		want    []error
	}{
		{name: "no queries", img: img, queries: nil, want: []error{ErrInvalidQuery}},
		{name: "duplicate ids", img: img, queries: []Query{
			NoulQuery("dup", "a?", "", ""), NoulQuery("dup", "b?", "", ""),
		}, want: []error{ErrInvalidQuery}},
		{name: "empty id", img: img, queries: []Query{NoulQuery("", "a?", "", "")}, want: []error{ErrInvalidQuery}},
		{name: "empty instructions", img: img, queries: []Query{NoulQuery("q", "", "", "")}, want: []error{ErrInvalidQuery}},
		{name: "unknown kind", img: img, want: []error{ErrInvalidQuery, ErrUnknownQueryKind},
			queries: []Query{{ID: "q", Kind: "bogus", Instructions: "a?"}}},
		{name: "choice one option", img: img, queries: []Query{
			ChoiceQuery("q", "pick", []ChoiceOption{{Label: "A"}}),
		}, want: []error{ErrInvalidQuery, ErrInvalidOptionCount}},
		{name: "choice duplicate labels", img: img, queries: []Query{
			ChoiceQuery("q", "pick", []ChoiceOption{{Label: "A"}, {Label: "A"}}),
		}, want: []error{ErrInvalidQuery, ErrInvalidOptionCount}},
		{name: "score one level", img: img, queries: []Query{
			ScoreQuery("q", "rate", []string{"only"}),
		}, want: []error{ErrInvalidQuery, ErrInvalidOptionCount}},
		{name: "score eleven levels", img: img, queries: []Query{
			ScoreQuery("q", "rate", eleven),
		}, want: []error{ErrInvalidQuery, ErrInvalidOptionCount}},
		{name: "bad image prefix", img: Image{MediaType: "image/png", Data: "data:image/png;base64,QUJD"},
			queries: batchQueries(), want: []error{ErrBadImage}},
		{name: "bad image media", img: Image{MediaType: "image/gif", Data: "QUJD"},
			queries: batchQueries(), want: []error{ErrBadImage}},
		{name: "empty image data", img: Image{MediaType: "image/png"},
			queries: batchQueries(), want: []error{ErrBadImage}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := client.Query(context.Background(), tc.img, tc.queries)
			if err == nil {
				t.Fatalf("Query(%s) succeeded, want validation error", tc.name)
			}
			for _, sentinel := range tc.want {
				if !errors.Is(err, sentinel) {
					t.Fatalf("Query(%s) error = %v, want errors.Is %v", tc.name, err, sentinel)
				}
			}
		})
	}
	if so.calls() != 0 {
		t.Fatalf("server called %d times for client-invalid input", so.calls())
	}
}

func TestSystemOneConvenienceMethods(t *testing.T) {
	ctx := context.Background()
	img := testImagePNG(t, 4, 4)

	so := fixedSystemOne(t, http.StatusOK,
		`{"supports_box":true,"latency_ms":1,"results":{"noul":{"id":"noul","kind":"noul","prob":0.25}}}`)
	prob, err := so.client(t).Noul(ctx, img, "visible?")
	if err != nil || prob != 0.25 {
		t.Fatalf("Noul = %v, %v; want 0.25, nil", prob, err)
	}

	so = fixedSystemOne(t, http.StatusOK,
		`{"supports_box":true,"latency_ms":1,"results":{"choice":{"id":"choice","kind":"choice",`+
			`"choice_index":1,"choice_label":"B","choice_probs":[0.2,0.8],"confidence":0.8}}}`)
	choice, err := so.client(t).Choice(ctx, img, "pick", []ChoiceOption{{Label: "A"}, {Label: "B"}})
	if err != nil || choice.Index != 1 || choice.Label != "B" || choice.Confidence != 0.8 || len(choice.Probs) != 2 {
		t.Fatalf("Choice = %+v, %v", choice, err)
	}

	// Score 2 of 3 levels passes through as a level index, not a fraction.
	so = fixedSystemOne(t, http.StatusOK,
		`{"supports_box":true,"latency_ms":1,"results":{"score":{"id":"score","kind":"score",`+
			`"score":2,"confidence":0.7,"score_probs":[0.1,0.2,0.7]}}}`)
	score, err := so.client(t).Score(ctx, img, "rate", []string{"a", "b", "c"})
	if err != nil || score.Score != 2 || score.Confidence != 0.7 || len(score.Probs) != 3 {
		t.Fatalf("Score = %+v, %v; want score passthrough 2", score, err)
	}

	so = fixedSystemOne(t, http.StatusOK,
		`{"supports_box":true,"latency_ms":1,"results":{"box":{"id":"box","kind":"box","found":true,`+
			`"found_prob":0.9,"confidence":0.8,"box":{"left":0.1,"top":0.2,"right":0.3,"bottom":0.4}}}}`)
	box, err := so.client(t).Box(ctx, img, "where?")
	if err != nil || !box.Found || box.FoundProb != 0.9 || box.Box == nil || box.Box.Right != 0.3 {
		t.Fatalf("Box = %+v, %v", box, err)
	}
}

func TestBoxConvenienceUnsupported(t *testing.T) {
	ctx := context.Background()
	img := testImagePNG(t, 4, 4)

	// supports_box false with a result present still maps to
	// ErrBoxUnsupported at the convenience level.
	so := fixedSystemOne(t, http.StatusOK,
		`{"supports_box":false,"latency_ms":1,"results":{"box":{"id":"box","kind":"box","found":true,`+
			`"found_prob":0.9,"confidence":0.8,"box":{"left":0.1,"top":0.2,"right":0.3,"bottom":0.4}}}}`)
	if _, err := so.client(t).Box(ctx, img, "where?"); !errors.Is(err, ErrBoxUnsupported) {
		t.Fatalf("supports_box false error = %v, want ErrBoxUnsupported", err)
	}

	// The error envelope path preserves code and query id.
	so = fixedSystemOne(t, http.StatusBadRequest,
		`{"error":{"code":"box_unsupported","message":"no box here","query_id":"box"}}`)
	_, err := so.client(t).Box(ctx, img, "where?")
	if !errors.Is(err, ErrBoxUnsupported) {
		t.Fatalf("box_unsupported envelope error = %v, want ErrBoxUnsupported", err)
	}
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.QueryID != "box" || apiErr.Code != "box_unsupported" {
		t.Fatalf("APIError = %+v, want code box_unsupported query box", apiErr)
	}
}

func TestSystemOneErrorEnvelopeQueryID(t *testing.T) {
	so := fixedSystemOne(t, http.StatusBadRequest,
		`{"error":{"code":"invalid_request","message":"bad instructions","query_id":"q7"}}`)
	_, err := so.client(t).Query(context.Background(), testImagePNG(t, 4, 4), batchQueries())
	var apiErr *APIError
	if !errors.As(err, &apiErr) {
		t.Fatalf("error %T %v does not unwrap to APIError", err, err)
	}
	if apiErr.QueryID != "q7" || apiErr.Code != "invalid_request" || apiErr.StatusCode != http.StatusBadRequest {
		t.Fatalf("APIError = %+v, want query q7 code invalid_request status 400", apiErr)
	}
	if !errors.Is(err, ErrInvalidRequest) {
		t.Fatalf("error %v does not match ErrInvalidRequest", err)
	}
}

func TestSystemOneResponseValidationFailures(t *testing.T) {
	cases := map[string]string{
		"prob above one": `{"supports_box":true,"latency_ms":1,"results":{` +
			`"n1":{"id":"n1","kind":"noul","prob":1.5}}}`,
		"box crossed edges": `{"supports_box":true,"latency_ms":1,"results":{` +
			`"b1":{"id":"b1","kind":"box","found":true,"found_prob":0.9,"confidence":0.8,` +
			`"box":{"left":0.5,"top":0.2,"right":0.3,"bottom":0.4}}}}`,
		"found with null box": `{"supports_box":true,"latency_ms":1,"results":{` +
			`"b1":{"id":"b1","kind":"box","found":true,"found_prob":0.9,"confidence":0.8,"box":null}}}`,
		"not found with box": `{"supports_box":true,"latency_ms":1,"results":{` +
			`"b1":{"id":"b1","kind":"box","found":false,"found_prob":0.1,"confidence":0.8,` +
			`"box":{"left":0.1,"top":0.2,"right":0.3,"bottom":0.4}}}}`,
		"missing result": `{"supports_box":true,"latency_ms":1,"results":{}}`,
		"kind mismatch": `{"supports_box":true,"latency_ms":1,"results":{` +
			`"n1":{"id":"n1","kind":"choice","prob":0.5}}}`,
	}
	queriesByCase := map[string][]Query{
		"prob above one":      {NoulQuery("n1", "visible?", "", "")},
		"box crossed edges":   {BoxQuery("b1", "where?")},
		"found with null box": {BoxQuery("b1", "where?")},
		"not found with box":  {BoxQuery("b1", "where?")},
		"missing result":      {NoulQuery("n1", "visible?", "", "")},
		"kind mismatch":       {NoulQuery("n1", "visible?", "", "")},
	}
	for name, payload := range cases {
		t.Run(name, func(t *testing.T) {
			so := fixedSystemOne(t, http.StatusOK, payload)
			_, err := so.client(t).Query(context.Background(), testImagePNG(t, 4, 4), queriesByCase[name])
			if !errors.Is(err, ErrInvalidResponse) {
				t.Fatalf("error = %v, want ErrInvalidResponse", err)
			}
		})
	}

	// Choice label/index mismatch and short probs are rejected too.
	choiceCases := map[string]string{
		"label mismatch": `{"supports_box":true,"latency_ms":1,"results":{` +
			`"c1":{"id":"c1","kind":"choice","choice_index":0,"choice_label":"B",` +
			`"choice_probs":[0.9,0.1],"confidence":0.9}}}`,
		"probs too short": `{"supports_box":true,"latency_ms":1,"results":{` +
			`"c1":{"id":"c1","kind":"choice","choice_index":0,"choice_label":"A",` +
			`"choice_probs":[0.9],"confidence":0.9}}}`,
	}
	for name, payload := range choiceCases {
		t.Run(name, func(t *testing.T) {
			so := fixedSystemOne(t, http.StatusOK, payload)
			queries := []Query{ChoiceQuery("c1", "pick", []ChoiceOption{{Label: "A"}, {Label: "B"}})}
			_, err := so.client(t).Query(context.Background(), testImagePNG(t, 4, 4), queries)
			if !errors.Is(err, ErrInvalidResponse) {
				t.Fatalf("error = %v, want ErrInvalidResponse", err)
			}
		})
	}
}

func TestEncodeImageNil(t *testing.T) {
	if _, err := EncodeImage(nil); !errors.Is(err, ErrNilImage) {
		t.Fatalf("EncodeImage(nil) error = %v, want ErrNilImage", err)
	}
}
