package main

import (
	"testing"

	"github.com/servusdei2018/parasail/internal/input"
)

// TestParseArgsDefaults checks the default option values.
func TestParseArgsDefaults(t *testing.T) {
	opts, goal, err := parseArgs(nil)
	if err != nil {
		t.Fatalf("parseArgs: %v", err)
	}
	if goal != "" {
		t.Errorf("goal = %q, want empty", goal)
	}
	if opts.plannerURL != "http://127.0.0.1:8080" || opts.systemOneURL != "http://127.0.0.1:8080" {
		t.Errorf("urls = %q and %q, want loopback 8080", opts.plannerURL, opts.systemOneURL)
	}
	if opts.backend != "auto" || opts.root != "." || opts.speed != input.SpeedNormal {
		t.Errorf("backend/root/speed = %q/%q/%q, want auto/./normal", opts.backend, opts.root, opts.speed)
	}
	if opts.maxSteps != 25 || opts.inferenceMaxDim != 1280 || opts.display != 0 {
		t.Errorf("steps/dim/display = %d/%d/%d, want 25/1280/0", opts.maxSteps, opts.inferenceMaxDim, opts.display)
	}
	if opts.confirmThreshold != 0.55 || opts.visibilityThreshold != 0.5 {
		t.Errorf("thresholds = %v/%v, want 0.55/0.5", opts.confirmThreshold, opts.visibilityThreshold)
	}
	if opts.spawn || opts.dryRun || opts.nonInteractive || opts.traceFile != "" {
		t.Errorf("flags = %+v, want spawn/dry-run/non-interactive off and no trace file", opts)
	}
}

// TestParseArgsGoalJoining checks positional words form the goal.
func TestParseArgsGoalJoining(t *testing.T) {
	opts, goal, err := parseArgs([]string{"--dry-run", "--speed", "fast", "click", "the", "export", "button"})
	if err != nil {
		t.Fatalf("parseArgs: %v", err)
	}
	if goal != "click the export button" {
		t.Errorf("goal = %q, want click the export button", goal)
	}
	if !opts.dryRun || opts.speed != input.SpeedFast {
		t.Errorf("dry-run/speed = %v/%q, want true/fast", opts.dryRun, opts.speed)
	}
}

// TestParseArgsCustomValues checks explicit flag values.
func TestParseArgsCustomValues(t *testing.T) {
	opts, goal, err := parseArgs([]string{
		"--planner-url", "http://127.0.0.1:9001",
		"--systemone-url", "http://127.0.0.1:9002",
		"--backend", "llama",
		"--spawn", "--root", "/tmp/root", "--device", "GPU",
		"--planner-model", "p.gguf", "--decider-model", "d.gguf",
		"--max-steps", "7", "--confirm-threshold", "0.7", "--visibility-threshold", "0.3",
		"--display", "-1", "--inference-max-dim", "640", "--non-interactive",
		"--trace-file", "trace.jsonl",
		"do", "a", "thing",
	})
	if err != nil {
		t.Fatalf("parseArgs: %v", err)
	}
	if goal != "do a thing" {
		t.Errorf("goal = %q, want do a thing", goal)
	}
	if opts.backend != "llama" || !opts.spawn || opts.root != "/tmp/root" || opts.device != "GPU" {
		t.Errorf("spawn options = %+v", opts)
	}
	if opts.plannerModel != "p.gguf" || opts.deciderModel != "d.gguf" {
		t.Errorf("models = %q/%q, want p.gguf/d.gguf", opts.plannerModel, opts.deciderModel)
	}
	if opts.maxSteps != 7 || opts.display != -1 || opts.inferenceMaxDim != 640 {
		t.Errorf("ints = %d/%d/%d, want 7/-1/640", opts.maxSteps, opts.display, opts.inferenceMaxDim)
	}
	if opts.confirmThreshold != 0.7 || opts.visibilityThreshold != 0.3 {
		t.Errorf("thresholds = %v/%v, want 0.7/0.3", opts.confirmThreshold, opts.visibilityThreshold)
	}
	if !opts.nonInteractive || opts.traceFile != "trace.jsonl" {
		t.Errorf("non-interactive/trace = %v/%q", opts.nonInteractive, opts.traceFile)
	}
}

// TestParseArgsErrors checks invalid values are rejected.
func TestParseArgsErrors(t *testing.T) {
	cases := []struct {
		name string
		args []string
	}{
		{name: "invalid speed", args: []string{"--speed", "turbo"}},
		{name: "confirm threshold high", args: []string{"--confirm-threshold=1.5"}},
		{name: "visibility threshold low", args: []string{"--visibility-threshold=-0.1"}},
		{name: "max steps zero", args: []string{"--max-steps", "0"}},
		{name: "inference dim zero", args: []string{"--inference-max-dim", "0"}},
		{name: "display too low", args: []string{"--display", "-2"}},
		{name: "bad planner scheme", args: []string{"--planner-url", "ftp://127.0.0.1:8080"}},
		{name: "planner url no scheme", args: []string{"--planner-url", "127.0.0.1:8080"}},
		{name: "bad systemone url", args: []string{"--systemone-url", "://missing"}},
		{name: "unknown backend", args: []string{"--backend", "bogus"}},
		{name: "unknown flag", args: []string{"--nope"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, _, err := parseArgs(tc.args); err == nil {
				t.Fatalf("parseArgs(%v) returned no error", tc.args)
			}
		})
	}
}
