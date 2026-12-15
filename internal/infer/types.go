// Package infer provides HTTP clients for the local planner and
// systemone sidecar services described by the parasail HTTP API:
// chat-completion action requests, typed decision queries over an
// image, screen grounding of targets, and sidecar process supervision.
package infer

import (
	"errors"
	"fmt"
	"math"
	"strconv"
)

// API error codes produced by the sidecars. APIError.Is maps these
// codes to the exported sentinel errors below.
const (
	codeModelNotFound        = "model_not_found"
	codeNotReady             = "not_ready"
	codeInferenceError       = "inference_error"
	codePlannerError         = "planner_error"
	codeBoxUnsupported       = "box_unsupported"
	codeInvalidRequest       = "invalid_request"
	codeBadImage             = "bad_image"
	codeUnknownQueryKind     = "unknown_query_kind"
	codeInvalidOptionCount   = "invalid_option_count"
	codeUnsupportedParameter = "unsupported_parameter"
)

// Sentinel errors returned by this package. Match them with errors.Is.
// The ErrModelNotFound through ErrUnsupportedParameter set mirrors the
// sidecar error-code tables: an APIError with the matching code
// satisfies errors.Is for the corresponding sentinel.
var (
	// ErrModelNotFound is returned when the sidecar does not know the
	// requested planner model.
	ErrModelNotFound = errors.New("infer: model not found")
	// ErrNotReady is returned while a sidecar model is still loading.
	ErrNotReady = errors.New("infer: not ready")
	// ErrInferenceError is returned when a sidecar backend fails to
	// produce a usable result.
	ErrInferenceError = errors.New("infer: inference error")
	// ErrBoxUnsupported is returned when a box query is sent to a
	// backend that cannot serve box queries natively.
	ErrBoxUnsupported = errors.New("infer: box unsupported")
	// ErrInvalidRequest is returned for malformed requests.
	ErrInvalidRequest = errors.New("infer: invalid request")
	// ErrBadImage is returned for a malformed or undecodable image.
	ErrBadImage = errors.New("infer: bad image")
	// ErrUnknownQueryKind is returned for a query kind the sidecar
	// does not implement.
	ErrUnknownQueryKind = errors.New("infer: unknown query kind")
	// ErrInvalidOptionCount is returned when a choice or score query
	// carries the wrong number of options or levels.
	ErrInvalidOptionCount = errors.New("infer: invalid option count")
	// ErrUnsupportedParameter is returned for a request parameter the
	// sidecar does not support.
	ErrUnsupportedParameter = errors.New("infer: unsupported parameter")
	// ErrInvalidAction is returned when planner output does not match
	// the action grammar.
	ErrInvalidAction = errors.New("infer: invalid action")
	// ErrInvalidQuery is returned for a client-side invalid query.
	ErrInvalidQuery = errors.New("infer: invalid query")
	// ErrInvalidBox is returned for a box with non-finite edges,
	// edges outside [0,1], or crossed edges.
	ErrInvalidBox = errors.New("infer: invalid box")
	// ErrTargetNotFound is returned when a grounding target cannot be
	// located on the frame.
	ErrTargetNotFound = errors.New("infer: target not found")
	// ErrInvalidTarget is returned for an empty grounding target.
	ErrInvalidTarget = errors.New("infer: invalid target")
	// ErrInvalidBackend is returned for an unknown backend name.
	ErrInvalidBackend = errors.New("infer: invalid backend")
	// ErrUnsupportedPlatform is returned when no backend serves the
	// requested operating system.
	ErrUnsupportedPlatform = errors.New("infer: unsupported platform")
	// ErrMissingModelPath is returned when a required model path or
	// identifier is not configured.
	ErrMissingModelPath = errors.New("infer: missing model path")
	// ErrNilImage is returned when an image argument is nil.
	ErrNilImage = errors.New("infer: nil image")
	// ErrInvalidResponse is returned when a sidecar response does not
	// match the specified shape.
	ErrInvalidResponse = errors.New("infer: invalid response")
	// ErrInvalidOption is returned for an invalid client option.
	ErrInvalidOption = errors.New("infer: invalid option")
	// ErrNilClient is returned when a method is called on a nil client.
	ErrNilClient = errors.New("infer: nil client")
)

// APIError is a sidecar error envelope decoded into a typed error.
// Code carries the wire code; Is maps known codes to the package
// sentinels so callers can match with errors.Is.
type APIError struct {
	// StatusCode is the HTTP status returned by the sidecar.
	StatusCode int
	// Code is the machine-readable error code from the envelope.
	Code string
	// Message is the human-readable error message from the envelope.
	Message string
	// QueryID is the offending query id when the sidecar reported one.
	QueryID string
}

// Error returns the status, code, and message of the API error.
func (e *APIError) Error() string {
	if e == nil {
		return "infer: nil APIError"
	}
	text := "infer: api error status " + strconv.Itoa(e.StatusCode)
	if e.Code != "" {
		text += " code " + e.Code
	}
	if e.QueryID != "" {
		text += " query " + e.QueryID
	}
	if e.Message != "" {
		text += ": " + e.Message
	}
	return text
}

// Is reports whether the API error code maps to target.
func (e *APIError) Is(target error) bool {
	if e == nil {
		return false
	}
	matched, sentinel := sentinelForCode(e.Code)
	return matched && errors.Is(sentinel, target)
}

// sentinelForCode maps a wire error code to its sentinel error.
func sentinelForCode(code string) (bool, error) {
	switch code {
	case codeModelNotFound:
		return true, ErrModelNotFound
	case codeNotReady:
		return true, ErrNotReady
	case codeInferenceError, codePlannerError:
		return true, ErrInferenceError
	case codeBoxUnsupported:
		return true, ErrBoxUnsupported
	case codeInvalidRequest:
		return true, ErrInvalidRequest
	case codeBadImage:
		return true, ErrBadImage
	case codeUnknownQueryKind:
		return true, ErrUnknownQueryKind
	case codeInvalidOptionCount:
		return true, ErrInvalidOptionCount
	case codeUnsupportedParameter:
		return true, ErrUnsupportedParameter
	default:
		return false, nil
	}
}

// Box is an axis-aligned rectangle in normalized image coordinates:
// fractions in [0,1] with a top-left origin, so (Left, Top) is the
// top-left corner and (Right, Bottom) the bottom-right corner.
type Box struct {
	// Left is the left edge fraction.
	Left float64 `json:"left"`
	// Top is the top edge fraction.
	Top float64 `json:"top"`
	// Right is the right edge fraction.
	Right float64 `json:"right"`
	// Bottom is the bottom edge fraction.
	Bottom float64 `json:"bottom"`
}

// Validate reports whether the box edges are finite, within [0,1],
// and ordered (left <= right, top <= bottom).
func (b Box) Validate() error {
	for _, edge := range []struct {
		name  string
		value float64
	}{
		{"left", b.Left}, {"top", b.Top}, {"right", b.Right}, {"bottom", b.Bottom},
	} {
		if !isFiniteUnit(edge.value) {
			return fmt.Errorf("%w: %s edge %v outside [0,1] or non-finite", ErrInvalidBox, edge.name, edge.value)
		}
	}
	if b.Left > b.Right {
		return fmt.Errorf("%w: left %v exceeds right %v", ErrInvalidBox, b.Left, b.Right)
	}
	if b.Top > b.Bottom {
		return fmt.Errorf("%w: top %v exceeds bottom %v", ErrInvalidBox, b.Top, b.Bottom)
	}
	return nil
}

// Center returns the box centre in normalized coordinates.
func (b Box) Center() (cx, cy float64) {
	return (b.Left + b.Right) / 2, (b.Top + b.Bottom) / 2
}

// Health is the sidecar status payload served at GET /health.
type Health struct {
	// Status is "ok", "loading", or "error".
	Status string `json:"status"`
	// Backend names the serving backend, such as "mlx" or
	// "onnx-openvino".
	Backend string `json:"backend"`
	// SidecarVersion is the sidecar version string.
	SidecarVersion string `json:"sidecar_version"`
	// ModelsLoaded lists loaded model identifiers.
	ModelsLoaded []string `json:"models_loaded"`
	// SupportsBox reports whether kind:"box" queries are served
	// natively by the loaded backend.
	SupportsBox bool `json:"supports_box"`
	// SystemOneKinds lists exactly the kinds the loaded backend
	// serves.
	SystemOneKinds []string `json:"systemone_kinds"`
}

// isFiniteUnit reports whether value is finite and within [0,1].
func isFiniteUnit(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0) && value >= 0 && value <= 1
}

// isFinite reports whether value is a finite number.
func isFinite(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}
