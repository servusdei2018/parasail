package agent

import (
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"sync"
	"time"
)

// tracePoint is a screen point in a trace event.
type tracePoint struct {
	X int `json:"x"`
	Y int `json:"y"`
}

// traceEvent is one tracing record.
type traceEvent struct {
	TS              time.Time     `json:"ts"`
	Step            int           `json:"step"`
	Kind            string        `json:"kind"`
	Action          string        `json:"action,omitempty"`
	Summary         string        `json:"summary,omitempty"`
	Target          string        `json:"target,omitempty"`
	Point           *tracePoint   `json:"point,omitempty"`
	VisibilityProb  *float64      `json:"visibility_prob,omitempty"`
	DestructiveProb *float64      `json:"destructive_prob,omitempty"`
	FoundProb       *float64      `json:"found_prob,omitempty"`
	Message         string        `json:"message,omitempty"`
	Elapsed         time.Duration `json:"-"`
}

// tracer writes human and JSONL trace records.
type tracer struct {
	human   io.Writer
	jsonOut io.Writer
	mu      sync.Mutex
}

// newTracer returns a tracer for the given destinations.
func newTracer(human, jsonOut io.Writer) *tracer {
	return &tracer{human: human, jsonOut: jsonOut}
}

// emit writes one trace event; tracing never fails a run, so write
// errors are ignored.
func (t *tracer) emit(event traceEvent) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if event.TS.IsZero() {
		event.TS = time.Now().UTC()
	}
	if t.human != nil {
		_, _ = fmt.Fprint(t.human, formatHumanTrace(event)+"\n")
	}
	if t.jsonOut == nil {
		return
	}
	data, err := json.Marshal(event)
	if err != nil {
		return
	}
	if _, err := t.jsonOut.Write(append(data, '\n')); err != nil {
		return
	}
}

// formatHumanTrace renders one event as a single human line.
func formatHumanTrace(event traceEvent) string {
	if event.Kind == "step" {
		line := fmt.Sprintf("[step %d | %s] %s", event.Step, event.Elapsed.Truncate(time.Millisecond), event.Action)
		return line + traceSuffix(event)
	}
	line := fmt.Sprintf("[step %d] %s", event.Step, event.Kind)
	details := traceDetails(event)
	if len(details) == 0 {
		return line
	}
	return line + " " + strings.Join(details, " ")
}

// traceDetails returns the detail parts of a non-step human line.
func traceDetails(event traceEvent) []string {
	details := make([]string, 0, 4)
	if event.Action != "" {
		details = append(details, event.Action)
	}
	if event.Target != "" {
		details = append(details, fmt.Sprintf("target=%q", event.Target))
	}
	if suffix := strings.TrimSpace(traceSuffix(event)); suffix != "" {
		details = append(details, suffix)
	}
	if event.Summary != "" {
		details = append(details, event.Summary)
	}
	if event.Message != "" {
		details = append(details, event.Message)
	}
	return details
}

// traceSuffix formats the point and probability parts of a trace line.
func traceSuffix(event traceEvent) string {
	parts := make([]string, 0, 4)
	if event.Point != nil {
		parts = append(parts, fmt.Sprintf("point=(%d, %d)", event.Point.X, event.Point.Y))
	}
	if event.VisibilityProb != nil {
		parts = append(parts, fmt.Sprintf("vis=%.2f", *event.VisibilityProb))
	}
	if event.DestructiveProb != nil {
		parts = append(parts, fmt.Sprintf("destructive=%.2f", *event.DestructiveProb))
	}
	if event.FoundProb != nil {
		parts = append(parts, fmt.Sprintf("found_prob=%.2f", *event.FoundProb))
	}
	if len(parts) == 0 {
		return ""
	}
	return " " + strings.Join(parts, " ")
}
