package infer

import (
	"errors"
	"math"
	"testing"
)

func TestBoxValidate(t *testing.T) {
	valid := []Box{
		{Left: 0, Top: 0, Right: 1, Bottom: 1},
		{Left: 0.25, Top: 0.25, Right: 0.25, Bottom: 0.25},
		{Left: 0.1, Top: 0.2, Right: 0.3, Bottom: 0.4},
	}
	for _, box := range valid {
		if err := box.Validate(); err != nil {
			t.Errorf("Box %+v: unexpected error %v", box, err)
		}
	}

	invalidHot := []Box{
		{Left: -0.1, Top: 0, Right: 1, Bottom: 1},
		{Left: 0, Top: 0, Right: 1.1, Bottom: 1},
		{Left: 0.5, Top: 0, Right: 0.4, Bottom: 1},
		{Left: 0, Top: 0.9, Right: 1, Bottom: 0.1},
		{Left: math.NaN(), Top: 0, Right: 1, Bottom: 1},
		{Left: 0, Top: 0, Right: math.Inf(1), Bottom: 1},
		{Left: 0, Top: math.Inf(-1), Right: 1, Bottom: 1},
	}
	for _, box := range invalidHot {
		if err := box.Validate(); !errors.Is(err, ErrInvalidBox) {
			t.Errorf("Box %+v: error = %v, want ErrInvalidBox", box, err)
		}
	}
}

func TestBoxCenter(t *testing.T) {
	cx, cy := Box{Left: 0.2, Top: 0.25, Right: 0.4, Bottom: 0.75}.Center()
	if math.Abs(cx-0.3) > 1e-9 || math.Abs(cy-0.5) > 1e-9 {
		t.Fatalf("Center = (%v,%v), want (0.3,0.5)", cx, cy)
	}
	cx, cy = Box{}.Center()
	if cx != 0 || cy != 0 {
		t.Fatalf("zero Center = (%v,%v), want (0,0)", cx, cy)
	}
}

func TestAPIErrorCodeMapping(t *testing.T) {
	cases := []struct {
		code     string
		sentinel error
	}{
		{"model_not_found", ErrModelNotFound},
		{"not_ready", ErrNotReady},
		{"inference_error", ErrInferenceError},
		{"planner_error", ErrInferenceError},
		{"box_unsupported", ErrBoxUnsupported},
		{"invalid_request", ErrInvalidRequest},
		{"bad_image", ErrBadImage},
		{"unknown_query_kind", ErrUnknownQueryKind},
		{"invalid_option_count", ErrInvalidOptionCount},
		{"unsupported_parameter", ErrUnsupportedParameter},
	}
	for _, tc := range cases {
		err := &APIError{StatusCode: 400, Code: tc.code, Message: "boom", QueryID: "q1"}
		if !errors.Is(err, tc.sentinel) {
			t.Errorf("code %q: errors.Is(%v, sentinel) = false", tc.code, err)
		}
		if errors.Is(err, ErrInvalidAction) {
			t.Errorf("code %q: unexpectedly matches ErrInvalidAction", tc.code)
		}
	}
	unknown := &APIError{StatusCode: 500, Code: "mystery", Message: "boom"}
	if errors.Is(unknown, ErrModelNotFound) {
		t.Fatal("unknown code matched a sentinel")
	}
}
