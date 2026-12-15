package infer

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// Query kinds served by the systemone endpoint.
const (
	// KindNoul is the calibrated yes/no query kind.
	KindNoul = "noul"
	// KindChoice is the multiple-choice query kind.
	KindChoice = "choice"
	// KindScore is the graded-level query kind.
	KindScore = "score"
	// KindBox is the native bounding-box query kind.
	KindBox = "box"
)

// systemOnePath is the systemone endpoint path.
const systemOnePath = "/v1/systemone"

// mediaTypePNG is the PNG media type produced by EncodeImage.
const mediaTypePNG = "image/png"

// Image is an encoded image sent to the systemone endpoint: raw
// standard base64 data with no prefix, plus its media type.
type Image struct {
	// MediaType is "image/png", "image/jpeg", or "image/webp".
	MediaType string `json:"media_type"`
	// Data is the standard base64 of the encoded image bytes.
	Data string `json:"data"`
}

// EncodeImage PNG-encodes img and returns it as an Image with raw
// standard base64 data and no data: prefix.
func EncodeImage(img *image.RGBA) (Image, error) {
	if img == nil {
		return Image{}, fmt.Errorf("%w: encode image", ErrNilImage)
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return Image{}, fmt.Errorf("%w: png encode: %w", ErrBadImage, err)
	}
	return Image{
		MediaType: mediaTypePNG,
		Data:      base64.StdEncoding.EncodeToString(buf.Bytes()),
	}, nil
}

// ChoiceOption is one criteria entry of a choice query. Description
// may be nil, in which case it is omitted on the wire.
type ChoiceOption struct {
	// Label is the option label; choice_index refers to array order.
	Label string `json:"label"`
	// Description optionally describes the option.
	Description *string `json:"description,omitempty"`
}

// Query is one typed decision query over an image. Build values with
// the NoulQuery, ChoiceQuery, ScoreQuery, and BoxQuery constructors.
type Query struct {
	// ID is the unique non-empty query identifier within a batch.
	ID string
	// Kind is one of the Kind* constants.
	Kind string
	// Instructions is the non-empty natural-language instruction.
	Instructions string
	// TrueLabel and FalseLabel define yes/no meanings for noul
	// queries; empty labels are omitted from the wire criteria.
	TrueLabel string
	// FalseLabel defines what "no" means for a noul query.
	FalseLabel string
	// Options is the ordered option list for a choice query.
	Options []ChoiceOption
	// Levels is the ordered level list for a score query.
	Levels []string
}

// NoulQuery builds a yes/no query. Empty true or false labels omit
// the matching criteria key; when both are empty the criteria field
// is omitted entirely.
func NoulQuery(id, instructions, trueLabel, falseLabel string) Query {
	return Query{
		ID:           id,
		Kind:         KindNoul,
		Instructions: instructions,
		TrueLabel:    trueLabel,
		FalseLabel:   falseLabel,
	}
}

// ChoiceQuery builds a multiple-choice query with ordered options.
func ChoiceQuery(id, instructions string, options []ChoiceOption) Query {
	return Query{ID: id, Kind: KindChoice, Instructions: instructions, Options: options}
}

// ScoreQuery builds a graded query with ordered level strings,
// lowest first.
func ScoreQuery(id, instructions string, levels []string) Query {
	return Query{ID: id, Kind: KindScore, Instructions: instructions, Levels: levels}
}

// BoxQuery builds a native bounding-box query.
func BoxQuery(id, instructions string) Query {
	return Query{ID: id, Kind: KindBox, Instructions: instructions}
}

type queryWire struct {
	ID           string          `json:"id"`
	Kind         string          `json:"kind"`
	Instructions string          `json:"instructions"`
	Criteria     json.RawMessage `json:"criteria,omitempty"`
}

type noulCriteriaWire struct {
	True  *string `json:"true,omitempty"`
	False *string `json:"false,omitempty"`
}

// MarshalJSON emits the query with kind-shaped criteria: a noul
// object omitting empty label keys (or no criteria when both labels
// are empty), a choice array, a score string array, and no criteria
// field for box queries.
func (q Query) MarshalJSON() ([]byte, error) {
	criteria, err := q.marshalCriteria()
	if err != nil {
		return nil, err
	}
	return json.Marshal(queryWire{
		ID:           q.ID,
		Kind:         q.Kind,
		Instructions: q.Instructions,
		Criteria:     criteria,
	})
}

// marshalCriteria builds the wire criteria for the query kind.
func (q Query) marshalCriteria() (json.RawMessage, error) {
	switch q.Kind {
	case KindNoul:
		if q.TrueLabel == "" && q.FalseLabel == "" {
			return nil, nil
		}
		wire := noulCriteriaWire{}
		if q.TrueLabel != "" {
			wire.True = &q.TrueLabel
		}
		if q.FalseLabel != "" {
			wire.False = &q.FalseLabel
		}
		raw, err := json.Marshal(wire)
		if err != nil {
			return nil, fmt.Errorf("%w: marshal noul criteria: %w", ErrInvalidQuery, err)
		}
		return raw, nil
	case KindChoice:
		raw, err := json.Marshal(q.Options)
		if err != nil {
			return nil, fmt.Errorf("%w: marshal choice criteria: %w", ErrInvalidQuery, err)
		}
		return raw, nil
	case KindScore:
		raw, err := json.Marshal(q.Levels)
		if err != nil {
			return nil, fmt.Errorf("%w: marshal score criteria: %w", ErrInvalidQuery, err)
		}
		return raw, nil
	default:
		return nil, nil
	}
}

// Result is the per-kind result object for one query, keyed by query
// id in SystemOneResponse. Only the fields for the result kind are
// populated; pointer fields distinguish absent from zero values.
type Result struct {
	// ID echoes the query id.
	ID string `json:"id"`
	// Kind echoes the query kind.
	Kind string `json:"kind"`
	// Prob is the noul calibrated P(yes).
	Prob *float64 `json:"prob,omitempty"`
	// ChoiceIndex is the argmax choice index.
	ChoiceIndex *int `json:"choice_index,omitempty"`
	// ChoiceLabel is the label at ChoiceIndex.
	ChoiceLabel *string `json:"choice_label,omitempty"`
	// ChoiceProbs aligns with the sent choice criteria order.
	ChoiceProbs []float64 `json:"choice_probs,omitempty"`
	// Confidence is the native confidence for choice, score, and
	// box results.
	Confidence *float64 `json:"confidence,omitempty"`
	// Score is the score level index (not a probability).
	Score *float64 `json:"score,omitempty"`
	// ScoreProbs aligns with the sent score criteria order.
	ScoreProbs []float64 `json:"score_probs,omitempty"`
	// Found reports whether the box target is present.
	Found *bool `json:"found,omitempty"`
	// FoundProb is the calibrated presence probability.
	FoundProb *float64 `json:"found_prob,omitempty"`
	// Box is the grounded box, non-nil exactly when found is true.
	Box *Box `json:"box,omitempty"`
}

// SystemOneResponse is the batched systemone result payload.
type SystemOneResponse struct {
	// SupportsBox reports whether the backend serves box natively.
	SupportsBox bool `json:"supports_box"`
	// LatencyMS is the sidecar-measured batch inference time.
	LatencyMS float64 `json:"latency_ms"`
	// Results holds one result per submitted query id.
	Results map[string]Result `json:"results"`
}

// ChoiceResult is the result of a single choice query.
type ChoiceResult struct {
	// Index is the chosen option index.
	Index int
	// Label is the chosen option label.
	Label string
	// Probs aligns with the sent options order.
	Probs []float64
	// Confidence is the probability of the chosen option.
	Confidence float64
}

// ScoreResult is the result of a single score query. Score is a level
// index in [0, N-1], not a probability.
type ScoreResult struct {
	// Score is the median-readout level index.
	Score float64
	// Confidence is the maximum level probability.
	Confidence float64
	// Probs aligns with the sent levels order.
	Probs []float64
}

// BoxResult is the result of a single box query.
type BoxResult struct {
	// Found reports whether the target is present.
	Found bool
	// FoundProb is the calibrated presence probability.
	FoundProb float64
	// Confidence is the native box confidence.
	Confidence float64
	// Box is the grounded box, non-nil exactly when Found is true.
	Box *Box
}

// SystemOneClient talks to the systemone endpoint of a sidecar.
type SystemOneClient struct {
	baseURL    string
	httpClient *http.Client
	timeout    time.Duration
}

// SystemOneOption configures a SystemOneClient.
type SystemOneOption func(*SystemOneClient)

// WithSystemOneHTTPClient uses client for systemone requests. When
// set, the timeout option does not apply; the client's own Timeout
// governs.
func WithSystemOneHTTPClient(client *http.Client) SystemOneOption {
	return func(c *SystemOneClient) {
		if client != nil {
			c.httpClient = client
		}
	}
}

// WithSystemOneTimeout sets the timeout used when no custom HTTP
// client is supplied. Non-positive values are ignored.
func WithSystemOneTimeout(timeout time.Duration) SystemOneOption {
	return func(c *SystemOneClient) {
		if timeout > 0 {
			c.timeout = timeout
		}
	}
}

// NewSystemOneClient returns a SystemOneClient for baseURL, which may
// or may not have a trailing slash. The default HTTP client timeout
// is 60s unless overridden with WithSystemOneTimeout.
func NewSystemOneClient(baseURL string, opts ...SystemOneOption) (*SystemOneClient, error) {
	trimmed := strings.TrimSpace(baseURL)
	parsed, err := url.Parse(trimmed)
	if err != nil || parsed.Host == "" || (parsed.Scheme != "http" && parsed.Scheme != "https") {
		return nil, fmt.Errorf("%w: invalid base URL %q", ErrInvalidOption, baseURL)
	}
	client := &SystemOneClient{
		baseURL: strings.TrimRight(trimmed, "/"),
		timeout: defaultHTTPTimeout,
	}
	for _, opt := range opts {
		opt(client)
	}
	return client, nil
}

// client returns the HTTP client to use for requests.
func (c *SystemOneClient) client() *http.Client {
	if c.httpClient != nil {
		return c.httpClient
	}
	return &http.Client{Timeout: c.timeout}
}

type systemOneRequest struct {
	Image   Image   `json:"image"`
	Queries []Query `json:"queries"`
}

type systemOneErrorEnvelope struct {
	Error *struct {
		Code    string  `json:"code"`
		Message string  `json:"message"`
		QueryID *string `json:"query_id"`
	} `json:"error"`
}

// Query sends one image and a batch of typed queries to the
// systemone endpoint and returns the validated per-kind results.
func (c *SystemOneClient) Query(ctx context.Context, img Image, queries []Query) (SystemOneResponse, error) {
	if c == nil {
		return SystemOneResponse{}, fmt.Errorf("%w: systemone client", ErrNilClient)
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return SystemOneResponse{}, err
	}
	if err := validateImageArg(img); err != nil {
		return SystemOneResponse{}, err
	}
	if err := validateQueries(queries); err != nil {
		return SystemOneResponse{}, err
	}
	payload, err := json.Marshal(systemOneRequest{Image: img, Queries: queries})
	if err != nil {
		return SystemOneResponse{}, fmt.Errorf("%w: marshal systemone request: %w", ErrInvalidQuery, err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+systemOnePath, bytes.NewReader(payload))
	if err != nil {
		return SystemOneResponse{}, fmt.Errorf("%w: build systemone request: %w", ErrInvalidQuery, err)
	}
	req.Header.Set("Content-Type", contentTypeJSON)
	resp, err := c.client().Do(req)
	if err != nil {
		return SystemOneResponse{}, fmt.Errorf("systemone request: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	if err != nil {
		return SystemOneResponse{}, fmt.Errorf("systemone response read: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return SystemOneResponse{}, decodeSystemOneError(resp.StatusCode, body)
	}
	var decoded SystemOneResponse
	if err := json.Unmarshal(body, &decoded); err != nil {
		return SystemOneResponse{}, fmt.Errorf("%w: decode systemone response: %w", ErrInvalidResponse, err)
	}
	if err := validateResults(decoded, queries); err != nil {
		return SystemOneResponse{}, err
	}
	return decoded, nil
}

// Noul sends a single yes/no query and returns P(yes).
func (c *SystemOneClient) Noul(ctx context.Context, img Image, instructions string) (float64, error) {
	query := NoulQuery("noul", instructions, "", "")
	resp, err := c.Query(ctx, img, []Query{query})
	if err != nil {
		return 0, err
	}
	return *resp.Results[query.ID].Prob, nil
}

// Choice sends a single choice query and returns the winning option.
func (c *SystemOneClient) Choice(
	ctx context.Context, img Image, instructions string, options []ChoiceOption,
) (ChoiceResult, error) {
	query := ChoiceQuery("choice", instructions, options)
	resp, err := c.Query(ctx, img, []Query{query})
	if err != nil {
		return ChoiceResult{}, err
	}
	result := resp.Results[query.ID]
	return ChoiceResult{
		Index:      *result.ChoiceIndex,
		Label:      *result.ChoiceLabel,
		Probs:      result.ChoiceProbs,
		Confidence: *result.Confidence,
	}, nil
}

// Score sends a single score query and returns the level index
// result. Score semantics pass through unchanged: the returned Score
// is a level index, not a probability.
func (c *SystemOneClient) Score(
	ctx context.Context, img Image, instructions string, levels []string,
) (ScoreResult, error) {
	query := ScoreQuery("score", instructions, levels)
	resp, err := c.Query(ctx, img, []Query{query})
	if err != nil {
		return ScoreResult{}, err
	}
	result := resp.Results[query.ID]
	return ScoreResult{
		Score:      *result.Score,
		Confidence: *result.Confidence,
		Probs:      result.ScoreProbs,
	}, nil
}

// Box sends a single box query. It returns an error wrapping
// ErrBoxUnsupported when the response reports supports_box false or
// the sidecar rejects the query with the box_unsupported code.
func (c *SystemOneClient) Box(ctx context.Context, img Image, instructions string) (BoxResult, error) {
	query := BoxQuery("box", instructions)
	resp, err := c.Query(ctx, img, []Query{query})
	if err != nil {
		return BoxResult{}, err
	}
	if !resp.SupportsBox {
		return BoxResult{}, fmt.Errorf("%w: backend does not support box queries", ErrBoxUnsupported)
	}
	result := resp.Results[query.ID]
	return BoxResult{
		Found:      *result.Found,
		FoundProb:  *result.FoundProb,
		Confidence: *result.Confidence,
		Box:        result.Box,
	}, nil
}

// validateImageArg checks the image argument before sending.
func validateImageArg(img Image) error {
	if img.Data == "" {
		return fmt.Errorf("%w: empty image data", ErrBadImage)
	}
	if strings.HasPrefix(img.Data, "data:") {
		return fmt.Errorf("%w: image data must not carry a data: prefix", ErrBadImage)
	}
	switch img.MediaType {
	case mediaTypePNG, "image/jpeg", "image/webp":
		return nil
	default:
		return fmt.Errorf("%w: unsupported media type %q", ErrBadImage, img.MediaType)
	}
}

// validateQueries checks a query batch before sending.
func validateQueries(queries []Query) error {
	if len(queries) == 0 {
		return fmt.Errorf("%w: at least one query is required", ErrInvalidQuery)
	}
	seen := make(map[string]bool, len(queries))
	for i := range queries {
		query := &queries[i]
		if query.ID == "" {
			return fmt.Errorf("%w: query id must be non-empty", ErrInvalidQuery)
		}
		if seen[query.ID] {
			return fmt.Errorf("%w: duplicate query id %q", ErrInvalidQuery, query.ID)
		}
		seen[query.ID] = true
		if query.Instructions == "" {
			return fmt.Errorf("%w: query %q instructions must be non-empty", ErrInvalidQuery, query.ID)
		}
		if err := validateQueryKind(query); err != nil {
			return err
		}
	}
	return nil
}

// validateQueryKind checks kind-specific criteria shapes.
func validateQueryKind(query *Query) error {
	switch query.Kind {
	case KindNoul, KindBox:
		return nil
	case KindChoice:
		return validateChoiceOptions(query)
	case KindScore:
		if len(query.Levels) < 2 || len(query.Levels) > 10 {
			return fmt.Errorf("%w: %w: score query %q requires 2..10 levels, got %d",
				ErrInvalidQuery, ErrInvalidOptionCount, query.ID, len(query.Levels))
		}
		return nil
	default:
		return fmt.Errorf("%w: %w: query %q kind %q", ErrInvalidQuery, ErrUnknownQueryKind, query.ID, query.Kind)
	}
}

// validateChoiceOptions checks choice labels.
func validateChoiceOptions(query *Query) error {
	if len(query.Options) < 2 {
		return fmt.Errorf("%w: %w: choice query %q requires at least 2 options, got %d",
			ErrInvalidQuery, ErrInvalidOptionCount, query.ID, len(query.Options))
	}
	seen := make(map[string]bool, len(query.Options))
	for _, option := range query.Options {
		if option.Label == "" {
			return fmt.Errorf("%w: %w: choice query %q has an empty label",
				ErrInvalidQuery, ErrInvalidOptionCount, query.ID)
		}
		if seen[option.Label] {
			return fmt.Errorf("%w: %w: choice query %q duplicate label %q",
				ErrInvalidQuery, ErrInvalidOptionCount, query.ID, option.Label)
		}
		seen[option.Label] = true
	}
	return nil
}

// validateResults checks decoded results against the submitted
// queries: every id present exactly once, id and kind matching, and
// per-kind field shapes in the specified ranges.
func validateResults(resp SystemOneResponse, queries []Query) error {
	if len(resp.Results) != len(queries) {
		return fmt.Errorf("%w: expected %d results, got %d", ErrInvalidResponse, len(queries), len(resp.Results))
	}
	for i := range queries {
		query := &queries[i]
		result, ok := resp.Results[query.ID]
		if !ok {
			return fmt.Errorf("%w: missing result for query %q", ErrInvalidResponse, query.ID)
		}
		if result.ID != query.ID {
			return fmt.Errorf("%w: result id %q does not match query %q", ErrInvalidResponse, result.ID, query.ID)
		}
		if result.Kind != query.Kind {
			return fmt.Errorf("%w: result kind %q does not match query %q kind %q",
				ErrInvalidResponse, result.Kind, query.ID, query.Kind)
		}
		if err := validateResultKind(&result, query); err != nil {
			return err
		}
	}
	return nil
}

// validateResultKind checks one result against its query kind.
func validateResultKind(result *Result, query *Query) error {
	switch query.Kind {
	case KindNoul:
		return requireUnit(result.Prob, query.ID, "prob")
	case KindChoice:
		return validateChoiceResult(result, query)
	case KindScore:
		return validateScoreResult(result, query)
	case KindBox:
		return validateBoxResult(result, query)
	default:
		return fmt.Errorf("%w: %w: query %q kind %q", ErrInvalidResponse, ErrUnknownQueryKind, query.ID, query.Kind)
	}
}

// requireUnit rejects a nil, non-finite, or out-of-[0,1] probability.
func requireUnit(value *float64, queryID, field string) error {
	if value == nil {
		return fmt.Errorf("%w: query %q missing %s", ErrInvalidResponse, queryID, field)
	}
	if !isFiniteUnit(*value) {
		return fmt.Errorf("%w: query %q %s %v outside [0,1]", ErrInvalidResponse, queryID, field, *value)
	}
	return nil
}

// requireProbs checks a probability vector's length and range.
func requireProbs(probs []float64, wantLen int, queryID, field string) error {
	if len(probs) != wantLen {
		return fmt.Errorf("%w: query %q %s length %d, want %d", ErrInvalidResponse, queryID, field, len(probs), wantLen)
	}
	for _, prob := range probs {
		if !isFiniteUnit(prob) {
			return fmt.Errorf("%w: query %q %s value %v outside [0,1]", ErrInvalidResponse, queryID, field, prob)
		}
	}
	return nil
}

func validateChoiceResult(result *Result, query *Query) error {
	if err := requireUnit(result.Confidence, query.ID, "confidence"); err != nil {
		return err
	}
	if result.ChoiceIndex == nil {
		return fmt.Errorf("%w: query %q missing choice_index", ErrInvalidResponse, query.ID)
	}
	if result.ChoiceLabel == nil {
		return fmt.Errorf("%w: query %q missing choice_label", ErrInvalidResponse, query.ID)
	}
	if err := requireProbs(result.ChoiceProbs, len(query.Options), query.ID, "choice_probs"); err != nil {
		return err
	}
	index := *result.ChoiceIndex
	if index < 0 || index >= len(query.Options) {
		return fmt.Errorf("%w: query %q choice_index %d out of range", ErrInvalidResponse, query.ID, index)
	}
	if *result.ChoiceLabel != query.Options[index].Label {
		return fmt.Errorf("%w: query %q choice_label %q does not match option %d label %q",
			ErrInvalidResponse, query.ID, *result.ChoiceLabel, index, query.Options[index].Label)
	}
	return nil
}

func validateScoreResult(result *Result, query *Query) error {
	if err := requireUnit(result.Confidence, query.ID, "confidence"); err != nil {
		return err
	}
	if result.Score == nil {
		return fmt.Errorf("%w: query %q missing score", ErrInvalidResponse, query.ID)
	}
	if !isFinite(*result.Score) || *result.Score < 0 || *result.Score > float64(len(query.Levels)-1) {
		return fmt.Errorf("%w: query %q score %v outside [0,%d]", ErrInvalidResponse, query.ID, *result.Score, len(query.Levels)-1)
	}
	return requireProbs(result.ScoreProbs, len(query.Levels), query.ID, "score_probs")
}

func validateBoxResult(result *Result, query *Query) error {
	if err := requireUnit(result.FoundProb, query.ID, "found_prob"); err != nil {
		return err
	}
	if err := requireUnit(result.Confidence, query.ID, "confidence"); err != nil {
		return err
	}
	if result.Found == nil {
		return fmt.Errorf("%w: query %q missing found", ErrInvalidResponse, query.ID)
	}
	if *result.Found {
		if result.Box == nil {
			return fmt.Errorf("%w: query %q found without a box", ErrInvalidResponse, query.ID)
		}
		if err := result.Box.Validate(); err != nil {
			return fmt.Errorf("%w: query %q: %w", ErrInvalidResponse, query.ID, err)
		}
		return nil
	}
	if result.Box != nil {
		return fmt.Errorf("%w: query %q box present while not found", ErrInvalidResponse, query.ID)
	}
	return nil
}

// decodeSystemOneError parses the systemone error envelope into an
// APIError, preserving the offending query id when present.
func decodeSystemOneError(statusCode int, body []byte) error {
	var envelope systemOneErrorEnvelope
	if err := json.Unmarshal(body, &envelope); err == nil && envelope.Error != nil {
		apiErr := &APIError{
			StatusCode: statusCode,
			Code:       envelope.Error.Code,
			Message:    envelope.Error.Message,
		}
		if envelope.Error.QueryID != nil {
			apiErr.QueryID = *envelope.Error.QueryID
		}
		return apiErr
	}
	return &APIError{
		StatusCode: statusCode,
		Message:    strings.TrimSpace(string(body)),
	}
}
