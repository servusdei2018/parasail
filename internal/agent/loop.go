// Package agent provides the computer-use agent loop: it captures the
// screen, asks a planner for one action at a time, grounds targets,
// checks visibility and risk, and acts through an input controller.
package agent

import (
	"context"
	"errors"
	"fmt"
	"image"
	"io"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/servusdei2018/parasail/internal/capture"
	"github.com/servusdei2018/parasail/internal/infer"
	"github.com/servusdei2018/parasail/internal/input"
)

// Defaults applied by Config.resolved to zero-value fields.
const (
	// defaultMaxSteps is the default planner-call limit per run.
	defaultMaxSteps = 25
	// defaultInferenceMaxDim is the default inference image size.
	defaultInferenceMaxDim = 1280
	// defaultVisibilityThreshold is the default visibility cutoff.
	defaultVisibilityThreshold = 0.5
	// defaultConfirmThreshold is the default destructive cutoff.
	defaultConfirmThreshold = 0.55
	// defaultPlanReasks is the default planner re-ask count.
	defaultPlanReasks = 2
	// defaultSettleMax is the default settle budget after acting.
	defaultSettleMax = 750 * time.Millisecond
	// settleInitialDefault is the first settle poll delay.
	settleInitialDefault = 25 * time.Millisecond
	// settleStepMaxDefault caps the settle poll delay.
	settleStepMaxDefault = 100 * time.Millisecond
)

// enterKey is the key sent after a submitted type action.
const enterKey input.Key = "enter"

// tracePlanError is the trace kind for planner failures.
const tracePlanError = "plan_error"

// Sentinel errors returned by this package. Match them with errors.Is.
var (
	// ErrPreempted reports that physical input paused the run.
	ErrPreempted = errors.New("agent: preempted")
	// ErrGateDenied reports that the user declined a gated action.
	ErrGateDenied = errors.New("agent: gate denied")
	// ErrDestructiveBlocked reports a blocked destructive action.
	ErrDestructiveBlocked = errors.New("agent: destructive action blocked")
	// ErrStepLimit reports that the planner-call limit was reached.
	ErrStepLimit = errors.New("agent: step limit reached")
	// ErrInteractionRequired reports a needed user interaction that
	// no callback is configured to provide.
	ErrInteractionRequired = errors.New("agent: interaction required")
	// ErrNilDependency reports a missing loop dependency.
	ErrNilDependency = errors.New("agent: nil dependency")
	// ErrEmptyGoal reports an empty run goal.
	ErrEmptyGoal = errors.New("agent: empty goal")
	// ErrInvalidConfig reports an invalid loop configuration value.
	ErrInvalidConfig = errors.New("agent: invalid config")
	// ErrPlanFailed reports a planner failure, wrapped with the
	// underlying planner error.
	ErrPlanFailed = errors.New("agent: plan failed")
)

// Planner plans one validated action from chat messages.
type Planner interface {
	PlanValidated(ctx context.Context, messages []infer.Message, maxReasks int) (infer.PlanResult, error)
}

// Grounder grounds a textual target on one captured frame.
type Grounder interface {
	Locate(ctx context.Context, frame capture.Frame, target string) (infer.LocateResult, error)
}

// Decider answers batched yes/no questions over one encoded image.
type Decider interface {
	Nouls(ctx context.Context, img infer.Image, questions []string) ([]float64, error)
}

// Deps holds the loop dependencies.
type Deps struct {
	// Capturer captures screen frames.
	Capturer capture.Capturer
	// Planner produces validated actions.
	Planner Planner
	// Grounder locates action targets.
	Grounder Grounder
	// Decider answers visibility and risk questions.
	Decider Decider
	// Controller acts on the desktop and reports preemption.
	Controller input.Controller
}

// validate reports the first missing dependency.
func (deps Deps) validate() error {
	checks := []struct {
		name    string
		present bool
	}{
		{"capturer", deps.Capturer != nil},
		{"planner", deps.Planner != nil},
		{"grounder", deps.Grounder != nil},
		{"decider", deps.Decider != nil},
		{"controller", deps.Controller != nil},
	}
	for _, check := range checks {
		if !check.present {
			return fmt.Errorf("%w: %s", ErrNilDependency, check.name)
		}
	}
	return nil
}

// GateInfo describes one destructive action awaiting confirmation.
type GateInfo struct {
	// Step is the current planner-call number, starting at 1.
	Step int
	// Action is the compact action summary.
	Action string
	// Target is the grounded target in words, or empty.
	Target string
	// Point is the grounded screen point when HasPoint is true.
	Point image.Point
	// HasPoint reports whether Point is set.
	HasPoint bool
	// VisibilityProb is the visibility probability when asked.
	VisibilityProb *float64
	// DestructiveProb is the destructive-action probability.
	DestructiveProb float64
}

// Config holds loop settings. Zero values select the defaults in
// Run: MaxSteps 25, InferenceMaxDim 1280, VisibilityThreshold 0.5,
// ConfirmThreshold 0.55, PlanReasks 2, and SettleMax 750ms.
type Config struct {
	// MaxSteps caps planner calls per run; zero selects 25.
	MaxSteps int
	// InferenceMaxDim caps the larger inference image dimension.
	InferenceMaxDim int
	// VisibilityThreshold is the minimum visibility probability.
	VisibilityThreshold float64
	// ConfirmThreshold gates actions at or above this risk.
	ConfirmThreshold float64
	// PlanReasks is the planner validation re-ask count.
	PlanReasks int
	// SettleMax bounds waiting for the screen to change after acting.
	SettleMax time.Duration
	// NonInteractive disables Confirm and AskUser.
	NonInteractive bool
	// Confirm approves gated actions; nil requires interaction.
	Confirm func(ctx context.Context, info GateInfo) (bool, error)
	// AskUser answers planner questions; nil requires interaction.
	AskUser func(ctx context.Context, question string) (string, error)
	// TraceOut receives one-line human trace records.
	TraceOut io.Writer
	// TraceJSON receives JSONL trace records.
	TraceJSON io.Writer
}

// resolved returns the config with zero-value defaults applied.
func (cfg Config) resolved() (Config, error) {
	out := cfg
	if out.MaxSteps <= 0 {
		out.MaxSteps = defaultMaxSteps
	}
	if out.InferenceMaxDim <= 0 {
		out.InferenceMaxDim = defaultInferenceMaxDim
	}
	if out.VisibilityThreshold == 0 {
		out.VisibilityThreshold = defaultVisibilityThreshold
	}
	if out.ConfirmThreshold == 0 {
		out.ConfirmThreshold = defaultConfirmThreshold
	}
	if out.PlanReasks == 0 {
		out.PlanReasks = defaultPlanReasks
	}
	if out.SettleMax <= 0 {
		out.SettleMax = defaultSettleMax
	}
	if err := validateThreshold("VisibilityThreshold", out.VisibilityThreshold); err != nil {
		return Config{}, err
	}
	if err := validateThreshold("ConfirmThreshold", out.ConfirmThreshold); err != nil {
		return Config{}, err
	}
	return out, nil
}

// validateThreshold reports whether value is a finite probability.
func validateThreshold(name string, value float64) error {
	if math.IsNaN(value) || math.IsInf(value, 0) || value < 0 || value > 1 {
		return fmt.Errorf("%w: %s %v outside [0,1]", ErrInvalidConfig, name, value)
	}
	return nil
}

// Result is the outcome of a completed run.
type Result struct {
	// Summary is the done summary, or the goal when omitted.
	Summary string
	// Steps is the number of planner calls made.
	Steps int
}

// Loop runs one goal at a time and keeps history across runs.
// Construct with NewLoop; runs are serialized.
type Loop struct {
	deps          Deps
	config        Config
	differ        *capture.TileDiffer
	history       []string
	mu            sync.Mutex
	settleInitial time.Duration
	settleStepMax time.Duration
}

// NewLoop returns a Loop using the given dependencies and config.
func NewLoop(deps Deps, cfg Config) *Loop {
	return &Loop{
		deps:   deps,
		config: cfg,
		differ: capture.NewTileDiffer(0),
	}
}

// Run pursues goal until the planner reports done, an error occurs,
// the step limit is reached, or physical input preempts the run.
// Preemption returns an error wrapping ErrPreempted.
func (loop *Loop) Run(ctx context.Context, goal string) (Result, error) {
	if loop == nil {
		return Result{}, fmt.Errorf("%w: nil loop", ErrNilDependency)
	}
	loop.mu.Lock()
	defer loop.mu.Unlock()
	if ctx == nil {
		ctx = context.Background()
	}
	if strings.TrimSpace(goal) == "" {
		return Result{}, fmt.Errorf("%w: empty goal", ErrEmptyGoal)
	}
	if err := loop.deps.validate(); err != nil {
		return Result{}, err
	}
	cfg, err := loop.config.resolved()
	if err != nil {
		return Result{}, err
	}
	if loop.differ == nil {
		loop.differ = capture.NewTileDiffer(0)
	}
	state := newRunState(loop, cfg, ctx, goal)
	if err := state.startWatcher(); err != nil {
		state.cancel()
		return Result{}, err
	}
	defer state.finish()
	for {
		if state.step >= cfg.MaxSteps {
			state.tracer.emit(traceEvent{
				Step:    state.step + 1,
				Kind:    "max_steps",
				Message: fmt.Sprintf("step limit %d reached", cfg.MaxSteps),
			})
			return Result{Steps: state.step}, fmt.Errorf("%w: limit %d", ErrStepLimit, cfg.MaxSteps)
		}
		state.step++
		state.setCurrentStep(state.step)
		state.started = time.Now()
		state.resetStep()
		if err := state.observe(); err != nil {
			return Result{Steps: state.step}, err
		}
		action, err := state.plan()
		if err != nil {
			return Result{Steps: state.step}, err
		}
		finished, result, err := state.handle(action)
		if err != nil {
			return Result{Steps: state.step}, err
		}
		if finished {
			return result, nil
		}
	}
}

// runState carries the state of one Run call.
type runState struct {
	loop           *Loop
	cfg            Config
	tracer         *tracer
	runCtx         context.Context
	cancel         context.CancelFunc
	goal           string
	preempted      atomic.Bool
	currentStepMu  sync.Mutex
	currentStep    int
	watcherDone    chan struct{}
	step           int
	started        time.Time
	mustObserve    bool
	frame          capture.Frame
	diff           capture.DiffResult
	stalled        bool
	sentImage      *image.RGBA
	inferenceFrame capture.Frame
	inferenceReady bool
	encoded        *infer.Image
	encodedErr     error
	encodedReady   bool
}

// newRunState returns state for one run under ctx.
func newRunState(loop *Loop, cfg Config, ctx context.Context, goal string) *runState {
	runCtx, cancel := context.WithCancel(ctx)
	return &runState{
		loop:    loop,
		cfg:     cfg,
		tracer:  newTracer(cfg.TraceOut, cfg.TraceJSON),
		runCtx:  runCtx,
		cancel:  cancel,
		goal:    goal,
		started: time.Now(),
	}
}

// setCurrentStep records the step for the preemption trace event.
func (s *runState) setCurrentStep(step int) {
	s.currentStepMu.Lock()
	defer s.currentStepMu.Unlock()
	s.currentStep = step
}

// stepValue returns the step recorded for the preemption trace event.
func (s *runState) stepValue() int {
	s.currentStepMu.Lock()
	defer s.currentStepMu.Unlock()
	return s.currentStep
}

// startWatcher starts forwarding preemption events to cancellation.
func (s *runState) startWatcher() error {
	preemptCh, err := s.loop.deps.Controller.WatchPreemption(s.runCtx)
	if err != nil {
		if s.preempted.Load() {
			return fmt.Errorf("%w: %w", ErrPreempted, err)
		}
		return fmt.Errorf("agent: watch preemption: %w", err)
	}
	s.watcherDone = make(chan struct{})
	go s.forwardPreemption(preemptCh)
	return nil
}

// forwardPreemption cancels the run context on the first preemption.
func (s *runState) forwardPreemption(preemptCh <-chan input.PreemptEvent) {
	defer close(s.watcherDone)
	for {
		select {
		case <-s.runCtx.Done():
			return
		case _, ok := <-preemptCh:
			if !ok {
				return
			}
			if s.preempted.CompareAndSwap(false, true) {
				s.tracer.emit(traceEvent{Step: s.stepValue(), Kind: "preempted"})
			}
			s.cancel()
			return
		}
	}
}

// finish cancels the run and waits for the watcher goroutine to end.
func (s *runState) finish() {
	s.cancel()
	if s.watcherDone != nil {
		<-s.watcherDone
	}
}

// resetStep clears per-step capture caches.
func (s *runState) resetStep() {
	s.frame = capture.Frame{}
	s.diff = capture.DiffResult{}
	s.stalled = false
	s.sentImage = nil
	s.inferenceFrame = capture.Frame{}
	s.inferenceReady = false
	s.encoded = nil
	s.encodedErr = nil
	s.encodedReady = false
}

// mapErr maps err to ErrPreempted when preemption caused the failure.
func (s *runState) mapErr(what string, err error) error {
	if err == nil {
		if s.preempted.Load() {
			return ErrPreempted
		}
		return nil
	}
	if s.preempted.Load() {
		return fmt.Errorf("%w: %s: %w", ErrPreempted, what, err)
	}
	return fmt.Errorf("agent: %s: %w", what, err)
}

// sleepCtx sleeps for duration or until the run context ends.
func (s *runState) sleepCtx(duration time.Duration) error {
	timer := time.NewTimer(duration)
	defer timer.Stop()
	select {
	case <-s.runCtx.Done():
		return s.mapErr("sleep", s.runCtx.Err())
	case <-timer.C:
		return nil
	}
}

// observe captures a frame, settling after an acted step until the
// screen changes or the settle budget runs out.
func (s *runState) observe() error {
	frame, err := s.loop.deps.Capturer.Capture(s.runCtx)
	if err != nil {
		return s.mapErr("capture", err)
	}
	s.frame = frame
	s.diff = s.loop.differ.Observe(frame)
	if !s.mustObserve {
		return nil
	}
	return s.settle()
}

// settle polls captures until the screen changes or time runs out.
func (s *runState) settle() error {
	wait := s.settleInitialDelay()
	started := time.Now()
	for !s.diff.Changed {
		elapsed := time.Since(started)
		if elapsed >= s.cfg.SettleMax {
			break
		}
		delay := minDuration(wait, s.cfg.SettleMax-elapsed)
		if err := s.sleepCtx(delay); err != nil {
			return err
		}
		frame, err := s.loop.deps.Capturer.Capture(s.runCtx)
		if err != nil {
			return s.mapErr("capture", err)
		}
		s.frame = frame
		s.diff = s.loop.differ.Observe(frame)
		wait = minDuration(wait*2, s.settleStepMaxDelay())
	}
	if s.diff.Changed {
		return nil
	}
	s.stalled = true
	s.tracer.emit(traceEvent{
		Step:    s.step,
		Kind:    "verify_stalled",
		Message: "screen unchanged since last step",
	})
	return nil
}

// settleInitialDelay returns the first settle poll delay.
func (s *runState) settleInitialDelay() time.Duration {
	if s.loop.settleInitial > 0 {
		return s.loop.settleInitial
	}
	return settleInitialDefault
}

// settleStepMaxDelay returns the maximum settle poll delay.
func (s *runState) settleStepMaxDelay() time.Duration {
	if s.loop.settleStepMax > 0 {
		return s.loop.settleStepMax
	}
	return settleStepMaxDefault
}

// minDuration returns the smaller of two durations.
func minDuration(first, second time.Duration) time.Duration {
	if first < second {
		return first
	}
	return second
}

// inferenceFrameForStep returns the downscaled frame for grounding.
func (s *runState) inferenceFrameForStep() capture.Frame {
	if !s.inferenceReady {
		sentImage, _ := capture.Downscale(s.frame.Image, s.cfg.InferenceMaxDim)
		s.sentImage = sentImage
		s.inferenceFrame = capture.Frame{
			Image:     sentImage,
			Bounds:    s.frame.Bounds,
			Timestamp: s.frame.Timestamp,
		}
		s.inferenceReady = true
	}
	return s.inferenceFrame
}

// encodedImageForStep encodes the downscaled image once per step.
func (s *runState) encodedImageForStep() (infer.Image, error) {
	if !s.encodedReady {
		s.inferenceFrameForStep()
		encoded, err := infer.EncodeImage(s.sentImage)
		s.encodedErr = err
		if err == nil {
			s.encoded = &encoded
		}
		s.encodedReady = true
	}
	if s.encodedErr != nil {
		return infer.Image{}, s.encodedErr
	}
	return *s.encoded, nil
}

// plan asks the planner for the next action.
func (s *runState) plan() (*infer.Action, error) {
	observation := Observation{Changed: s.diff.Changed, ChangeRatio: s.diff.ChangeRatio}
	if s.stalled {
		observation.Note = "screen unchanged since last step"
	}
	messages := []infer.Message{
		infer.TextMessage("system", SystemPrompt()),
		infer.TextMessage("user", BuildUserTurn(s.goal, s.step, s.cfg.MaxSteps, observation, s.loop.history)),
	}
	result, err := s.loop.deps.Planner.PlanValidated(s.runCtx, messages, s.cfg.PlanReasks)
	if err != nil {
		if s.preempted.Load() {
			return nil, s.mapErr("plan", err)
		}
		s.tracer.emit(traceEvent{Step: s.step, Kind: tracePlanError, Message: err.Error()})
		return nil, fmt.Errorf("%w: %w", ErrPlanFailed, err)
	}
	if result.Action == nil {
		err := fmt.Errorf("%w: planner returned no action", infer.ErrInvalidAction)
		s.tracer.emit(traceEvent{Step: s.step, Kind: tracePlanError, Message: err.Error()})
		return nil, fmt.Errorf("%w: %w", ErrPlanFailed, err)
	}
	return result.Action, nil
}

// handle executes one planned action.
func (s *runState) handle(action *infer.Action) (bool, Result, error) {
	switch action.Action {
	case infer.ActionDone:
		return s.handleDone(action)
	case infer.ActionAskUser:
		return false, Result{}, s.handleAsk(action)
	case infer.ActionWait:
		return false, Result{}, s.handleWait(action)
	case infer.ActionHotkey:
		return false, Result{}, s.handleHotkey(action)
	case infer.ActionClick, infer.ActionType, infer.ActionScroll:
		return false, Result{}, s.handleSpatial(action)
	default:
		err := fmt.Errorf("%w: unknown action %q", infer.ErrInvalidAction, action.Action)
		s.tracer.emit(traceEvent{Step: s.step, Kind: tracePlanError, Message: err.Error()})
		return false, Result{}, fmt.Errorf("%w: %w", ErrPlanFailed, err)
	}
}

// handleDone finishes the run with the action summary.
func (s *runState) handleDone(action *infer.Action) (bool, Result, error) {
	summary := stringValue(action.Summary)
	if summary == "" {
		summary = s.goal
	}
	s.tracer.emit(traceEvent{
		Step:    s.step,
		Kind:    "done",
		Action:  actionSummary(action),
		Summary: summary,
	})
	return true, Result{Summary: summary, Steps: s.step}, nil
}

// handleAsk asks the user and records the answer in history.
func (s *runState) handleAsk(action *infer.Action) error {
	question := stringValue(action.Question)
	s.tracer.emit(traceEvent{Step: s.step, Kind: "ask_user", Action: actionSummary(action), Message: question})
	if s.cfg.AskUser == nil {
		return fmt.Errorf("%w: %s", ErrInteractionRequired, question)
	}
	answer, err := s.cfg.AskUser(s.runCtx, question)
	if err != nil {
		return s.mapErr("ask user", err)
	}
	s.loop.history = append(s.loop.history, askHistory(s.step, question, answer))
	s.mustObserve = false
	return nil
}

// handleWait pauses for the requested duration.
func (s *runState) handleWait(action *infer.Action) error {
	seconds := floatValue(action.Seconds)
	if seconds > 0 {
		if err := s.sleepCtx(time.Duration(seconds * float64(time.Second))); err != nil {
			return err
		}
	}
	summary := actionSummary(action)
	s.recordActed(historyParams{Step: s.step, Summary: summary})
	s.mustObserve = true
	return nil
}

// handleHotkey gates and then sends a key combination.
func (s *runState) handleHotkey(action *infer.Action) error {
	summary := actionSummary(action)
	_, destructiveProb, err := s.decide(summary, "")
	if err != nil {
		return err
	}
	gateErr := s.runGate(historyParams{Step: s.step, Summary: summary, DestructiveProb: &destructiveProb})
	if gateErr != nil {
		return gateErr
	}
	keys := make([]input.Key, 0, len(action.Keys))
	for _, name := range action.Keys {
		keys = append(keys, input.Key(name))
	}
	if err := s.loop.deps.Controller.Hotkey(s.runCtx, keys...); err != nil {
		return s.mapErr("hotkey", err)
	}
	s.recordActed(historyParams{Step: s.step, Summary: summary, DestructiveProb: &destructiveProb})
	s.mustObserve = true
	return nil
}

// handleSpatial gates and then acts on click, type, and scroll actions.
func (s *runState) handleSpatial(action *infer.Action) error {
	summary := actionSummary(action)
	target := stringValue(action.Target)
	located, err := s.locateTarget(target, summary)
	if err != nil {
		return err
	}
	pointValue, hasPoint := located.point, located.hasPoint
	if located.handled {
		s.mustObserve = false
		return nil
	}
	visibilityProb, destructiveProb, err := s.decide(summary, target)
	if err != nil {
		return err
	}
	params := historyParams{
		Step:            s.step,
		Summary:         summary,
		Target:          target,
		Point:           pointValue,
		HasPoint:        hasPoint,
		VisibilityProb:  visibilityProb,
		DestructiveProb: &destructiveProb,
	}
	if visibilityProb != nil && *visibilityProb < s.cfg.VisibilityThreshold {
		s.recordNotVisible(params)
		s.mustObserve = false
		return nil
	}
	if gateErr := s.runGate(params); gateErr != nil {
		return gateErr
	}
	if err := s.actSpatial(action, pointValue, hasPoint); err != nil {
		return s.mapErr("act", err)
	}
	s.recordActed(params)
	s.mustObserve = true
	return nil
}

// locateResult is the outcome of grounding one target.
type locateResult struct {
	point    image.Point
	hasPoint bool
	handled  bool
}

// locateTarget grounds a target, recording a not-visible outcome when
// the target cannot be found.
func (s *runState) locateTarget(target, summary string) (locateResult, error) {
	if target == "" {
		return locateResult{}, nil
	}
	frame := s.inferenceFrameForStep()
	located, locateErr := s.loop.deps.Grounder.Locate(s.runCtx, frame, target)
	if locateErr == nil {
		return locateResult{point: located.Point, hasPoint: true}, nil
	}
	if !errors.Is(locateErr, infer.ErrTargetNotFound) {
		return locateResult{}, s.mapErr("locate target", locateErr)
	}
	foundProb := located.FoundProb
	s.recordNotVisible(historyParams{
		Step:      s.step,
		Summary:   summary,
		Target:    target,
		FoundProb: &foundProb,
	})
	return locateResult{handled: true}, nil
}

// decide asks the visibility and destructive questions for one step.
func (s *runState) decide(summary, target string) (visibilityProb *float64, destructiveProb float64, err error) {
	questions := make([]string, 0, 2)
	if target != "" {
		questions = append(questions, fmt.Sprintf("Is '%s' visible on screen?", target))
	}
	destructiveQuestion := fmt.Sprintf(
		"Will performing this action (%s) permanently delete files, send a message or email, "+
			"submit a payment, or modify system security settings?", summary)
	questions = append(questions, destructiveQuestion)
	encoded, err := s.encodedImageForStep()
	if err != nil {
		return nil, 0, s.mapErr("encode image", err)
	}
	probs, err := s.loop.deps.Decider.Nouls(s.runCtx, encoded, questions)
	if err != nil {
		return nil, 0, s.mapErr("decide", err)
	}
	if len(probs) != len(questions) {
		return nil, 0, fmt.Errorf(
			"agent: decider returned %d probs for %d questions: %w", len(probs), len(questions), infer.ErrInvalidResponse)
	}
	if target == "" {
		return nil, probs[0], nil
	}
	visProb := probs[0]
	return &visProb, probs[1], nil
}

// actSpatial performs a click, type, or scroll action.
func (s *runState) actSpatial(action *infer.Action, pointValue image.Point, hasPoint bool) error {
	switch action.Action {
	case infer.ActionClick:
		return s.actClick(action, pointValue)
	case infer.ActionType:
		return s.actType(action, pointValue, hasPoint)
	case infer.ActionScroll:
		return s.actScroll(action, pointValue, hasPoint)
	default:
		return fmt.Errorf("%w: unknown spatial action %q", infer.ErrInvalidAction, action.Action)
	}
}

// actClick clicks or double-clicks the grounded point.
func (s *runState) actClick(action *infer.Action, pointValue image.Point) error {
	button := action.EffectiveButton()
	if action.EffectiveDouble() {
		return s.loop.deps.Controller.DoubleClick(s.runCtx, pointValue.X, pointValue.Y, button)
	}
	return s.loop.deps.Controller.Click(s.runCtx, pointValue.X, pointValue.Y, button)
}

// actType focuses the grounded point when present, then types text.
func (s *runState) actType(action *infer.Action, pointValue image.Point, hasPoint bool) error {
	if hasPoint {
		if err := s.loop.deps.Controller.Click(s.runCtx, pointValue.X, pointValue.Y, input.ButtonLeft); err != nil {
			return err
		}
	}
	if err := s.loop.deps.Controller.TypeText(s.runCtx, stringValue(action.Text)); err != nil {
		return err
	}
	if action.EffectiveSubmit() {
		return s.loop.deps.Controller.Hotkey(s.runCtx, enterKey)
	}
	return nil
}

// actScroll moves to the grounded point when present, then scrolls.
func (s *runState) actScroll(action *infer.Action, pointValue image.Point, hasPoint bool) error {
	if hasPoint {
		if err := s.loop.deps.Controller.MoveTo(s.runCtx, pointValue.X, pointValue.Y); err != nil {
			return err
		}
	}
	return s.loop.deps.Controller.Scroll(s.runCtx, intValue(action.DX), intValue(action.DY))
}

// runGate applies the destructive-action gate when the risk is high.
func (s *runState) runGate(params historyParams) error {
	destructiveProb := floatValue(params.DestructiveProb)
	if destructiveProb < s.cfg.ConfirmThreshold {
		return nil
	}
	s.tracer.emit(s.gateEvent("gate", params))
	if s.cfg.NonInteractive {
		s.tracer.emit(s.gateEvent("gate_blocked", params))
		return fmt.Errorf("%w: %s", ErrDestructiveBlocked, params.Summary)
	}
	if s.cfg.Confirm == nil {
		return fmt.Errorf("%w: %s", ErrInteractionRequired, params.Summary)
	}
	info := GateInfo{
		Step:            s.step,
		Action:          params.Summary,
		Target:          params.Target,
		Point:           params.Point,
		HasPoint:        params.HasPoint,
		VisibilityProb:  params.VisibilityProb,
		DestructiveProb: destructiveProb,
	}
	approved, err := s.cfg.Confirm(s.runCtx, info)
	if err != nil {
		if s.preempted.Load() {
			return s.mapErr("confirm", err)
		}
		s.tracer.emit(s.gateEvent("gate_denied", params))
		return fmt.Errorf("%w: %w", ErrGateDenied, err)
	}
	if s.preempted.Load() {
		return ErrPreempted
	}
	if !approved {
		s.tracer.emit(s.gateEvent("gate_denied", params))
		return fmt.Errorf("%w: %s", ErrGateDenied, params.Summary)
	}
	return nil
}

// gateEvent builds a trace event for a gate outcome.
func (s *runState) gateEvent(kind string, params historyParams) traceEvent {
	event := traceEvent{
		Step:            s.step,
		Kind:            kind,
		Action:          params.Summary,
		Target:          params.Target,
		VisibilityProb:  params.VisibilityProb,
		DestructiveProb: params.DestructiveProb,
	}
	if params.HasPoint {
		event.Point = &tracePoint{X: params.Point.X, Y: params.Point.Y}
	}
	return event
}

// recordActed traces an acted step and appends its history entry.
func (s *runState) recordActed(params historyParams) {
	event := traceEvent{
		Step:            s.step,
		Kind:            "step",
		Action:          params.Summary,
		Target:          params.Target,
		Elapsed:         time.Since(s.started),
		VisibilityProb:  params.VisibilityProb,
		DestructiveProb: params.DestructiveProb,
	}
	if params.HasPoint {
		event.Point = &tracePoint{X: params.Point.X, Y: params.Point.Y}
	}
	s.tracer.emit(event)
	params.Outcome = "acted"
	s.loop.history = append(s.loop.history, actedHistory(params))
}

// recordNotVisible traces a missing target and appends its history.
func (s *runState) recordNotVisible(params historyParams) {
	event := traceEvent{
		Step:            s.step,
		Kind:            "not_visible",
		Action:          params.Summary,
		Target:          params.Target,
		VisibilityProb:  params.VisibilityProb,
		DestructiveProb: params.DestructiveProb,
		FoundProb:       params.FoundProb,
	}
	if params.HasPoint {
		event.Point = &tracePoint{X: params.Point.X, Y: params.Point.Y}
	}
	s.tracer.emit(event)
	s.loop.history = append(s.loop.history, notVisibleHistory(params))
}
