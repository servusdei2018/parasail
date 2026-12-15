package main

import (
	"flag"
	"fmt"
	"io"
	"math"
	"net/url"
	"runtime"
	"strings"

	"github.com/servusdei2018/parasail/internal/infer"
	"github.com/servusdei2018/parasail/internal/input"
)

// usageText describes the program and gives examples.
const usageText = `parasail drives the desktop from a goal: it captures the screen,
plans one action at a time, grounds targets, and acts. With no goal it
starts an interactive session; with a goal it runs just that goal.
Dry-run mode logs actions to stderr instead of touching real input.

Examples:
  parasail click the blue Export button
  parasail --dry-run open the settings page
  parasail --spawn --backend auto

Flags:
`

// options holds parsed command-line settings.
type options struct {
	plannerURL          string
	systemOneURL        string
	backend             string
	spawn               bool
	root                string
	device              string
	plannerModel        string
	deciderModel        string
	dryRun              bool
	speed               input.Speed
	maxSteps            int
	confirmThreshold    float64
	visibilityThreshold float64
	display             int
	inferenceMaxDim     int
	nonInteractive      bool
	traceFile           string
	goal                string
}

// parseArgs parses flags and joins remaining words into the goal.
func parseArgs(args []string) (options, string, error) {
	fs := flag.NewFlagSet("parasail", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	opts := options{}
	speedText := registerFlags(fs, &opts)
	fs.Usage = func() { printUsage(io.Discard) }
	if err := fs.Parse(args); err != nil {
		return options{}, "", fmt.Errorf("%w: %w", errUsage, err)
	}
	speed, err := input.ParseSpeed(*speedText)
	if err != nil {
		return options{}, "", fmt.Errorf("%w: %w", errUsage, err)
	}
	opts.speed = speed
	if err := validateOptions(opts); err != nil {
		return options{}, "", err
	}
	return opts, strings.Join(fs.Args(), " "), nil
}

// registerFlags adds every flag to fs and returns the speed flag value.
func registerFlags(fs *flag.FlagSet, opts *options) *string {
	fs.StringVar(&opts.plannerURL, "planner-url", "http://127.0.0.1:8080", "planner base URL")
	fs.StringVar(&opts.systemOneURL, "systemone-url", "http://127.0.0.1:8080", "systemone base URL")
	fs.StringVar(&opts.backend, "backend", "auto", "backend: auto, mlx, openvino, or llama")
	fs.BoolVar(&opts.spawn, "spawn", false, "start sidecars and stop them on exit")
	fs.StringVar(&opts.root, "root", ".", "repository root for spawned sidecars")
	fs.StringVar(&opts.device, "device", "", "OpenVINO device for the spawned sidecar")
	fs.StringVar(&opts.plannerModel, "planner-model", "", "llama planner model path")
	fs.StringVar(&opts.deciderModel, "decider-model", "", "llama decider model path")
	fs.BoolVar(&opts.dryRun, "dry-run", false, "log actions to stderr instead of real input")
	speedText := fs.String("speed", "normal", "input speed: slow, normal, fast, or instant")
	fs.IntVar(&opts.maxSteps, "max-steps", 25, "maximum planner steps per goal")
	fs.Float64Var(&opts.confirmThreshold, "confirm-threshold", 0.55, "destructive probability that needs confirmation")
	fs.Float64Var(&opts.visibilityThreshold, "visibility-threshold", 0.5, "minimum target visibility probability")
	fs.IntVar(&opts.display, "display", 0, "display index, or -1 for the full virtual desktop")
	fs.IntVar(&opts.inferenceMaxDim, "inference-max-dim", 1280, "maximum inference image dimension in pixels")
	fs.BoolVar(&opts.nonInteractive, "non-interactive", false, "block gated actions and never prompt")
	fs.StringVar(&opts.traceFile, "trace-file", "", "write JSONL trace records to this file")
	return speedText
}

// printUsage writes the program description and flag defaults.
func printUsage(writer io.Writer) {
	_, _ = fmt.Fprint(writer, usageText)
	fs := flag.NewFlagSet("parasail", flag.ContinueOnError)
	fs.SetOutput(writer)
	var opts options
	registerFlags(fs, &opts)
	fs.PrintDefaults()
}

// validateOptions reports invalid option values.
func validateOptions(opts options) error {
	if err := opts.speed.Validate(); err != nil {
		return fmt.Errorf("%w: %w", errUsage, err)
	}
	if _, err := infer.ResolveBackend(infer.Backend(opts.backend), runtime.GOOS); err != nil {
		return fmt.Errorf("%w: %w", errUsage, err)
	}
	if err := validateURL("planner-url", opts.plannerURL); err != nil {
		return err
	}
	if err := validateURL("systemone-url", opts.systemOneURL); err != nil {
		return err
	}
	if err := validateThreshold("confirm-threshold", opts.confirmThreshold); err != nil {
		return err
	}
	if err := validateThreshold("visibility-threshold", opts.visibilityThreshold); err != nil {
		return err
	}
	if opts.maxSteps <= 0 {
		return fmt.Errorf("%w: max-steps must be positive, got %d", errUsage, opts.maxSteps)
	}
	if opts.inferenceMaxDim <= 0 {
		return fmt.Errorf("%w: inference-max-dim must be positive, got %d", errUsage, opts.inferenceMaxDim)
	}
	if opts.display < -1 {
		return fmt.Errorf("%w: display must be at least -1, got %d", errUsage, opts.display)
	}
	return nil
}

// validateURL reports whether value is an http(s) URL with a host.
func validateURL(name, value string) error {
	parsed, err := url.Parse(value)
	if err != nil || parsed.Host == "" || (parsed.Scheme != "http" && parsed.Scheme != "https") {
		return fmt.Errorf("%w: invalid %s %q", errUsage, name, value)
	}
	return nil
}

// validateThreshold reports whether value is a finite probability.
func validateThreshold(name string, value float64) error {
	if math.IsNaN(value) || math.IsInf(value, 0) || value < 0 || value > 1 {
		return fmt.Errorf("%w: %s %v outside [0,1]", errUsage, name, value)
	}
	return nil
}
