package main

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"os"
	"time"

	"github.com/servusdei2018/parasail/internal/agent"
	"github.com/servusdei2018/parasail/internal/capture"
	"github.com/servusdei2018/parasail/internal/infer"
	"github.com/servusdei2018/parasail/internal/input"
)

// openTraceFile creates the trace file when a path is configured.
func openTraceFile(path string, stderr io.Writer) (file *os.File, code int) {
	if path == "" {
		return nil, 0
	}
	file, err := os.Create(path)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "parasail: trace file: %v\n", err)
		return nil, 2
	}
	return file, 0
}

// makeController builds the dry-run or real input controller.
func makeController(opts options, stderr io.Writer) (controller input.Controller, code int) {
	if opts.dryRun {
		controller, err := input.NewDryRunController(stderr, opts.speed)
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "parasail: %v\n", err)
			return nil, 2
		}
		return controller, 0
	}
	controller, err := input.NewMakcController(opts.speed)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "parasail: %v\n", err)
		return nil, 1
	}
	return controller, 0
}

// loopRequest carries the inputs needed to build an agent loop.
type loopRequest struct {
	opts       options
	controller input.Controller
	traceJSON  io.Writer
	reader     *bufio.Reader
	stdout     io.Writer
	stderr     io.Writer
}

// makeLoop builds the agent loop and its inference clients.
func makeLoop(req loopRequest) (loop *agent.Loop, code int) {
	opts := req.opts
	plannerClient, err := infer.NewPlannerClient(opts.plannerURL)
	if err != nil {
		_, _ = fmt.Fprintf(req.stderr, "parasail: %v\n", err)
		return nil, 2
	}
	systemOneClient, err := infer.NewSystemOneClient(opts.systemOneURL)
	if err != nil {
		_, _ = fmt.Fprintf(req.stderr, "parasail: %v\n", err)
		return nil, 2
	}
	grounder, err := infer.NewGrounder(systemOneClient)
	if err != nil {
		_, _ = fmt.Fprintf(req.stderr, "parasail: %v\n", err)
		return nil, 2
	}
	var confirmFn func(ctx context.Context, info agent.GateInfo) (bool, error)
	var askFn func(ctx context.Context, question string) (string, error)
	if !opts.nonInteractive {
		confirmFn = makeConfirm(req.reader, req.stdout)
		askFn = makeAsk(req.reader, req.stdout)
	}
	loop = agent.NewLoop(agent.Deps{
		Capturer:   capture.NewScreenCapturer(opts.display),
		Planner:    plannerClient,
		Grounder:   grounder,
		Decider:    agent.NewSystemOneDecider(systemOneClient),
		Controller: req.controller,
	}, agent.Config{
		MaxSteps:            opts.maxSteps,
		InferenceMaxDim:     opts.inferenceMaxDim,
		VisibilityThreshold: opts.visibilityThreshold,
		ConfirmThreshold:    opts.confirmThreshold,
		PlanReasks:          2,
		SettleMax:           750 * time.Millisecond,
		NonInteractive:      opts.nonInteractive,
		Confirm:             confirmFn,
		AskUser:             askFn,
		TraceOut:            req.stdout,
		TraceJSON:           req.traceJSON,
	})
	return loop, 0
}
