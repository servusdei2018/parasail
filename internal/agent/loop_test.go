package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"image"
	"image/color"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/servusdei2018/parasail/internal/capture"
	"github.com/servusdei2018/parasail/internal/infer"
	"github.com/servusdei2018/parasail/internal/input"
)

// makeTestFrame builds a frame with a negative origin.
func makeTestFrame(changed bool) capture.Frame {
	img := image.NewRGBA(image.Rect(0, 0, 64, 48))
	base := color.RGBA{R: 240, G: 240, B: 240, A: 255}
	for y := range 48 {
		for x := range 64 {
			img.Set(x, y, base)
		}
	}
	if changed {
		mark := color.RGBA{R: 0, G: 0, B: 200, A: 255}
		for y := 4; y < 20; y++ {
			for x := 4; x < 24; x++ {
				img.Set(x, y, mark)
			}
		}
	}
	return capture.Frame{Image: img, Bounds: image.Rect(-100, -50, -36, -2), Timestamp: time.Unix(1, 0)}
}

// fakeCapturer returns scripted frames, repeating the last one.
type fakeCapturer struct {
	mu     sync.Mutex
	frames []capture.Frame
	index  int
	calls  int
}

// Capture returns the next scripted frame.
func (f *fakeCapturer) Capture(ctx context.Context) (capture.Frame, error) {
	if err := ctx.Err(); err != nil {
		return capture.Frame{}, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls++
	if len(f.frames) == 0 {
		return makeTestFrame(false), nil
	}
	if f.index < len(f.frames) {
		frame := f.frames[f.index]
		f.index++
		return frame, nil
	}
	return f.frames[len(f.frames)-1], nil
}

// callCount returns the number of captures so far.
func (f *fakeCapturer) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.calls
}

// planStep is one scripted planner outcome.
type planStep struct {
	action *infer.Action
	err    error
}

// fakePlanner returns scripted planner outcomes and records messages.
type fakePlanner struct {
	mu             sync.Mutex
	steps          []planStep
	repeatLast     bool
	index          int
	calls          int
	texts          []string
	captureCounts  []int
	captureCounter func() int
}

// PlanValidated records the messages and returns the next outcome.
func (f *fakePlanner) PlanValidated(
	ctx context.Context, messages []infer.Message, _ int,
) (infer.PlanResult, error) {
	if err := ctx.Err(); err != nil {
		return infer.PlanResult{}, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls++
	var parts []string
	for _, message := range messages {
		parts = append(parts, message.Content)
	}
	f.texts = append(f.texts, strings.Join(parts, "\n"))
	if f.captureCounter != nil {
		f.captureCounts = append(f.captureCounts, f.captureCounter())
	}
	if f.index >= len(f.steps) {
		if f.repeatLast && len(f.steps) > 0 {
			return infer.PlanResult{Action: f.steps[len(f.steps)-1].action}, f.steps[len(f.steps)-1].err
		}
		return infer.PlanResult{}, errors.New("fake planner exhausted")
	}
	step := f.steps[f.index]
	f.index++
	return infer.PlanResult{Action: step.action}, step.err
}

// callTexts returns the recorded message texts.
func (f *fakePlanner) callTexts() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.texts...)
}

// fakeGrounder resolves targets from fixed maps.
type fakeGrounder struct {
	mu        sync.Mutex
	points    map[string]image.Point
	foundProb map[string]float64
	errs      map[string]error
	targets   []string
}

// Locate records the target and returns the scripted result.
func (f *fakeGrounder) Locate(_ context.Context, _ capture.Frame, target string) (infer.LocateResult, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.targets = append(f.targets, target)
	prob := 0.9
	if value, ok := f.foundProb[target]; ok {
		prob = value
	}
	if err, ok := f.errs[target]; ok {
		return infer.LocateResult{FoundProb: prob}, err
	}
	pointValue, ok := f.points[target]
	if !ok {
		return infer.LocateResult{FoundProb: prob}, infer.ErrTargetNotFound
	}
	return infer.LocateResult{Point: pointValue, FoundProb: prob}, nil
}

// calledTargets returns the recorded targets.
func (f *fakeGrounder) calledTargets() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.targets...)
}

// fakeDecider answers by question wording.
type fakeDecider struct {
	mu        sync.Mutex
	visProb   float64
	destrProb float64
	questions [][]string
}

// Nouls records the questions and answers from the configured probs.
func (f *fakeDecider) Nouls(_ context.Context, _ infer.Image, questions []string) ([]float64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.questions = append(f.questions, append([]string(nil), questions...))
	probs := make([]float64, 0, len(questions))
	for _, question := range questions {
		switch {
		case strings.Contains(question, "visible on screen"):
			probs = append(probs, f.visProb)
		case strings.Contains(question, "permanently delete"):
			probs = append(probs, f.destrProb)
		default:
			probs = append(probs, 0)
		}
	}
	return probs, nil
}

// recordedQuestions returns the recorded question batches.
func (f *fakeDecider) recordedQuestions() [][]string {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([][]string, len(f.questions))
	for index, batch := range f.questions {
		out[index] = append([]string(nil), batch...)
	}
	return out
}

// recordedCall is one fake controller call.
type recordedCall struct {
	name   string
	x      int
	y      int
	dx     int
	dy     int
	button input.Button
	text   string
	keys   []input.Key
}

// fakeController records calls and can block clicks on the context.
type fakeController struct {
	mu           sync.Mutex
	calls        []recordedCall
	preemptCh    chan input.PreemptEvent
	blockClick   bool
	clickEntered chan struct{}
	enteredOnce  sync.Once
}

// newFakeController returns a fake controller with a preset channel.
func newFakeController() *fakeController {
	return &fakeController{
		preemptCh:    make(chan input.PreemptEvent, 1),
		clickEntered: make(chan struct{}, 1),
	}
}

// record appends one call.
func (f *fakeController) record(call recordedCall) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, call)
}

// recordedCalls returns a copy of the recorded calls.
func (f *fakeController) recordedCalls() []recordedCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]recordedCall(nil), f.calls...)
}

// MoveTo records a move.
func (f *fakeController) MoveTo(_ context.Context, xPos, yPos int) error {
	f.record(recordedCall{name: "MoveTo", x: xPos, y: yPos})
	return nil
}

// Click records a click, blocking on the context when configured.
func (f *fakeController) Click(ctx context.Context, xPos, yPos int, button input.Button) error {
	f.record(recordedCall{name: "Click", x: xPos, y: yPos, button: button})
	f.enteredOnce.Do(func() { f.clickEntered <- struct{}{} })
	if f.blockClick {
		<-ctx.Done()
		return ctx.Err()
	}
	return nil
}

// DoubleClick records a double-click.
func (f *fakeController) DoubleClick(_ context.Context, xPos, yPos int, button input.Button) error {
	f.record(recordedCall{name: "DoubleClick", x: xPos, y: yPos, button: button})
	return nil
}

// Drag records a drag.
func (f *fakeController) Drag(_ context.Context, x1Pos, y1Pos, x2Pos, y2Pos int, button input.Button) error {
	f.record(recordedCall{name: "Drag", x: x1Pos, y: y1Pos, dx: x2Pos, dy: y2Pos, button: button})
	return nil
}

// Scroll records a scroll.
func (f *fakeController) Scroll(_ context.Context, dx, dy int) error {
	f.record(recordedCall{name: "Scroll", dx: dx, dy: dy})
	return nil
}

// TypeText records typed text.
func (f *fakeController) TypeText(_ context.Context, text string) error {
	f.record(recordedCall{name: "TypeText", text: text})
	return nil
}

// Hotkey records a key combination.
func (f *fakeController) Hotkey(_ context.Context, keys ...input.Key) error {
	f.record(recordedCall{name: "Hotkey", keys: append([]input.Key(nil), keys...)})
	return nil
}

// WatchPreemption returns the preset channel.
func (f *fakeController) WatchPreemption(_ context.Context) (<-chan input.PreemptEvent, error) {
	return f.preemptCh, nil
}

// Close is a no-op.
func (f *fakeController) Close() error {
	return nil
}

// emitPreempt queues one preemption event.
func (f *fakeController) emitPreempt() {
	f.preemptCh <- input.PreemptEvent{Kind: input.PreemptEscape}
}

// strPtr returns a pointer to value.
func strPtr(value string) *string {
	return &value
}

// intPtr returns a pointer to value.
func intPtr(value int) *int {
	return &value
}

// floatPtr returns a pointer to value.
func floatPtr(value float64) *float64 {
	return &value
}

// clickStep builds a click plan step.
func clickStep(target string) planStep {
	return planStep{action: &infer.Action{Action: infer.ActionClick, Target: strPtr(target)}}
}

// doneStep builds a done plan step.
func doneStep(summary string) planStep {
	return planStep{action: &infer.Action{Action: infer.ActionDone, Summary: strPtr(summary)}}
}

// testHarness bundles fakes for one loop test.
type testHarness struct {
	loop       *Loop
	capturer   *fakeCapturer
	planner    *fakePlanner
	grounder   *fakeGrounder
	decider    *fakeDecider
	controller *fakeController
	human      *bytes.Buffer
	jsonOut    *bytes.Buffer
}

// newHarness builds a loop with the given scripted planner steps.
func newHarness(steps []planStep) *testHarness {
	harness := &testHarness{
		capturer:   &fakeCapturer{frames: []capture.Frame{makeTestFrame(false)}},
		planner:    &fakePlanner{steps: steps},
		grounder:   &fakeGrounder{points: map[string]image.Point{}},
		decider:    &fakeDecider{visProb: 0.95, destrProb: 0.05},
		controller: newFakeController(),
		human:      &bytes.Buffer{},
		jsonOut:    &bytes.Buffer{},
	}
	harness.planner.captureCounter = harness.capturer.callCount
	harness.loop = NewLoop(Deps{
		Capturer:   harness.capturer,
		Planner:    harness.planner,
		Grounder:   harness.grounder,
		Decider:    harness.decider,
		Controller: harness.controller,
	}, Config{
		SettleMax: 15 * time.Millisecond,
		TraceOut:  harness.human,
		TraceJSON: harness.jsonOut,
	})
	harness.loop.settleInitial = 2 * time.Millisecond
	harness.loop.settleStepMax = 4 * time.Millisecond
	return harness
}

// jsonEvents parses the JSONL trace output.
func jsonEvents(t *testing.T, buf *bytes.Buffer) []map[string]any {
	t.Helper()
	var events []map[string]any
	for _, line := range strings.Split(strings.TrimSpace(buf.String()), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var event map[string]any
		if err := json.Unmarshal([]byte(line), &event); err != nil {
			t.Fatalf("trace line is not JSON: %q: %v", line, err)
		}
		events = append(events, event)
	}
	return events
}

// eventKinds returns the kind of each event.
func eventKinds(events []map[string]any) []string {
	kinds := make([]string, 0, len(events))
	for _, event := range events {
		kind, kindOK := event["kind"].(string)
		if kindOK {
			kinds = append(kinds, kind)
		}
	}
	return kinds
}

// assertContains fails when text lacks substr.
func assertContains(t *testing.T, text, substr string) {
	t.Helper()
	if !strings.Contains(text, substr) {
		t.Errorf("expected %q in:\n%s", substr, text)
	}
}

// TestLoopReplayClickTypeDone replays click, type with submit, done.
func TestLoopReplayClickTypeDone(t *testing.T) {
	submit := true
	harness := newHarness([]planStep{
		clickStep("Export"),
		{action: &infer.Action{
			Action: infer.ActionType, Target: strPtr("Search"), Text: strPtr("hello parasail"), Submit: &submit,
		}},
		doneStep("exported the file"),
	})
	harness.grounder.points["Export"] = image.Pt(10, 20)
	harness.grounder.points["Search"] = image.Pt(30, 40)

	result, err := harness.loop.Run(context.Background(), "export the file")
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if result.Summary != "exported the file" || result.Steps != 3 {
		t.Fatalf("result = %+v, want summary exported the file with 3 steps", result)
	}
	calls := harness.controller.recordedCalls()
	if len(calls) != 4 {
		t.Fatalf("controller calls = %+v, want 4", calls)
	}
	wantNames := []string{"Click", "Click", "TypeText", "Hotkey"}
	for index, want := range wantNames {
		if calls[index].name != want {
			t.Errorf("call %d = %s, want %s (all: %+v)", index, calls[index].name, want, calls)
		}
	}
	if calls[0].x != 10 || calls[0].y != 20 || calls[0].button != input.ButtonLeft {
		t.Errorf("first click = %+v, want (10,20) left", calls[0])
	}
	if calls[1].x != 30 || calls[1].y != 40 {
		t.Errorf("focus click = %+v, want (30,40)", calls[1])
	}
	if calls[2].text != "hello parasail" {
		t.Errorf("typed text = %q, want hello parasail", calls[2].text)
	}
	if len(calls[3].keys) != 1 || calls[3].keys[0] != input.Key("enter") {
		t.Errorf("submit keys = %+v, want [enter]", calls[3].keys)
	}
	batches := harness.decider.recordedQuestions()
	if len(batches) != 2 {
		t.Fatalf("decider batches = %d, want 2", len(batches))
	}
	for index, batch := range batches {
		if len(batch) != 2 {
			t.Fatalf("batch %d = %v, want 2 questions", index, batch)
		}
		assertContains(t, batch[0], "visible on screen")
		assertContains(t, batch[1], "permanently delete")
	}
	assertContains(t, batches[0][0], "Export")
	assertContains(t, batches[1][0], "Search")
	texts := harness.planner.callTexts()
	if len(texts) != 3 {
		t.Fatalf("planner calls = %d, want 3", len(texts))
	}
	assertContains(t, texts[1], "export the file")
	assertContains(t, texts[1], "click 'Export'")
	assertContains(t, texts[2], "type")
	assertContains(t, texts[2], "Search")
	human := harness.human.String()
	assertContains(t, human, "[step 1 |")
	assertContains(t, human, "point=(10, 20)")
	assertContains(t, human, "vis=0.95")
	assertContains(t, human, "destructive=0.05")
	events := jsonEvents(t, harness.jsonOut)
	kinds := strings.Join(eventKinds(events), ",")
	assertContains(t, kinds, "step")
	assertContains(t, kinds, "done")
	first := events[0]
	pointValue, ok := first["point"].(map[string]any)
	if !ok || pointValue["x"] != float64(10) || pointValue["y"] != float64(20) {
		t.Errorf("first event point = %v, want x=10 y=20", first["point"])
	}
}

// TestLoopMissingTargetReplans checks a grounder miss causes a replan.
func TestLoopMissingTargetReplans(t *testing.T) {
	harness := newHarness([]planStep{clickStep("Missing"), doneStep("gave up")})
	harness.grounder.errs = map[string]error{"Missing": infer.ErrTargetNotFound}
	harness.grounder.foundProb = map[string]float64{"Missing": 0.12}

	result, err := harness.loop.Run(context.Background(), "click missing")
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if result.Summary != "gave up" {
		t.Fatalf("summary = %q, want gave up", result.Summary)
	}
	if calls := harness.controller.recordedCalls(); len(calls) != 0 {
		t.Fatalf("controller calls = %+v, want none", calls)
	}
	texts := harness.planner.callTexts()
	if len(texts) != 2 {
		t.Fatalf("planner calls = %d, want 2", len(texts))
	}
	assertContains(t, texts[1], "not visible")
	events := jsonEvents(t, harness.jsonOut)
	assertContains(t, strings.Join(eventKinds(events), ","), "not_visible")
	found := false
	for _, event := range events {
		if event["kind"] == "not_visible" && event["found_prob"] == 0.12 {
			found = true
		}
	}
	if !found {
		t.Errorf("no not_visible event with found_prob 0.12 in %v", events)
	}
}

// TestLoopLowVisibilityReplans checks low visibility causes a replan.
func TestLoopLowVisibilityReplans(t *testing.T) {
	harness := newHarness([]planStep{clickStep("Export"), doneStep("stopped")})
	harness.grounder.points["Export"] = image.Pt(5, 6)
	harness.decider.visProb = 0.1

	if _, err := harness.loop.Run(context.Background(), "click export"); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if calls := harness.controller.recordedCalls(); len(calls) != 0 {
		t.Fatalf("controller calls = %+v, want none", calls)
	}
	texts := harness.planner.callTexts()
	if len(texts) != 2 {
		t.Fatalf("planner calls = %d, want 2", len(texts))
	}
	assertContains(t, texts[1], "not visible")
	assertContains(t, texts[1], "vis=0.10")
}

// TestLoopGateDenied checks a declined gate stops the run.
func TestLoopGateDenied(t *testing.T) {
	harness := newHarness([]planStep{clickStep("Delete")})
	harness.grounder.points["Delete"] = image.Pt(7, 8)
	harness.decider.destrProb = 0.9
	var gateInfo GateInfo
	harness.loop.config.Confirm = func(_ context.Context, info GateInfo) (bool, error) {
		gateInfo = info
		return false, nil
	}

	_, err := harness.loop.Run(context.Background(), "delete it")
	if !errors.Is(err, ErrGateDenied) {
		t.Fatalf("err = %v, want ErrGateDenied", err)
	}
	if calls := harness.controller.recordedCalls(); len(calls) != 0 {
		t.Fatalf("controller calls = %+v, want none", calls)
	}
	if gateInfo.Target != "Delete" || !gateInfo.HasPoint || gateInfo.Point != image.Pt(7, 8) {
		t.Errorf("gate info = %+v, want Delete at (7,8)", gateInfo)
	}
	if gateInfo.VisibilityProb == nil || *gateInfo.VisibilityProb != 0.95 {
		t.Errorf("gate visibility = %v, want 0.95", gateInfo.VisibilityProb)
	}
	kinds := strings.Join(eventKinds(jsonEvents(t, harness.jsonOut)), ",")
	assertContains(t, kinds, "gate")
	assertContains(t, kinds, "gate_denied")
}

// TestLoopGateConfirmed checks an approved gate lets the action run.
func TestLoopGateConfirmed(t *testing.T) {
	harness := newHarness([]planStep{clickStep("Delete"), doneStep("deleted")})
	harness.grounder.points["Delete"] = image.Pt(7, 8)
	harness.decider.destrProb = 0.9
	confirmCalls := 0
	harness.loop.config.Confirm = func(_ context.Context, _ GateInfo) (bool, error) {
		confirmCalls++
		return true, nil
	}

	if _, err := harness.loop.Run(context.Background(), "delete it"); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if confirmCalls != 1 {
		t.Errorf("confirm calls = %d, want 1", confirmCalls)
	}
	if calls := harness.controller.recordedCalls(); len(calls) != 1 || calls[0].name != "Click" {
		t.Fatalf("controller calls = %+v, want one Click", calls)
	}
}

// TestLoopGateNonInteractive checks destructive actions are blocked offline.
func TestLoopGateNonInteractive(t *testing.T) {
	harness := newHarness([]planStep{clickStep("Delete")})
	harness.grounder.points["Delete"] = image.Pt(7, 8)
	harness.decider.destrProb = 0.9
	harness.loop.config.NonInteractive = true
	confirmCalls := 0
	harness.loop.config.Confirm = func(_ context.Context, _ GateInfo) (bool, error) {
		confirmCalls++
		return true, nil
	}

	_, err := harness.loop.Run(context.Background(), "delete it")
	if !errors.Is(err, ErrDestructiveBlocked) {
		t.Fatalf("err = %v, want ErrDestructiveBlocked", err)
	}
	if confirmCalls != 0 {
		t.Errorf("confirm calls = %d, want 0", confirmCalls)
	}
	if calls := harness.controller.recordedCalls(); len(calls) != 0 {
		t.Fatalf("controller calls = %+v, want none", calls)
	}
	kinds := strings.Join(eventKinds(jsonEvents(t, harness.jsonOut)), ",")
	assertContains(t, kinds, "gate_blocked")
}

// TestLoopPreemption checks physical input cancels a blocked click.
func TestLoopPreemption(t *testing.T) {
	harness := newHarness([]planStep{clickStep("Export"), doneStep("never")})
	harness.grounder.points["Export"] = image.Pt(10, 20)
	harness.controller.blockClick = true

	type outcome struct {
		result Result
		err    error
	}
	outcomes := make(chan outcome, 1)
	go func() {
		result, err := harness.loop.Run(context.Background(), "click export")
		outcomes <- outcome{result: result, err: err}
	}()
	select {
	case <-harness.controller.clickEntered:
	case <-time.After(time.Second):
		t.Fatal("click was not entered within 1s")
	}
	harness.controller.emitPreempt()
	select {
	case got := <-outcomes:
		if !errors.Is(got.err, ErrPreempted) {
			t.Fatalf("err = %v, want ErrPreempted", got.err)
		}
	case <-time.After(time.Second):
		t.Fatal("Run did not return within 1s of preemption")
	}
	kinds := strings.Join(eventKinds(jsonEvents(t, harness.jsonOut)), ",")
	assertContains(t, kinds, "preempted")
}

// TestLoopStepLimit checks planner calls stop at MaxSteps.
func TestLoopStepLimit(t *testing.T) {
	harness := newHarness([]planStep{
		{action: &infer.Action{Action: infer.ActionWait, Seconds: floatPtr(0.01)}},
	})
	harness.planner.repeatLast = true
	harness.loop.config.MaxSteps = 3
	harness.loop.config.SettleMax = 5 * time.Millisecond

	_, err := harness.loop.Run(context.Background(), "wait forever")
	if !errors.Is(err, ErrStepLimit) {
		t.Fatalf("err = %v, want ErrStepLimit", err)
	}
	harness.planner.mu.Lock()
	calls := harness.planner.calls
	harness.planner.mu.Unlock()
	if calls != 3 {
		t.Errorf("planner calls = %d, want 3", calls)
	}
	kinds := strings.Join(eventKinds(jsonEvents(t, harness.jsonOut)), ",")
	assertContains(t, kinds, "max_steps")
}

// TestLoopSettleWaitsForChange checks settling consumes the changed frame.
func TestLoopSettleWaitsForChange(t *testing.T) {
	harness := newHarness([]planStep{clickStep("Export"), doneStep("clicked")})
	unchanged := makeTestFrame(false)
	changed := makeTestFrame(true)
	harness.capturer.frames = []capture.Frame{unchanged, unchanged, unchanged, changed}
	harness.loop.config.SettleMax = 500 * time.Millisecond
	harness.grounder.points["Export"] = image.Pt(10, 20)

	result, err := harness.loop.Run(context.Background(), "click export")
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if result.Steps != 2 {
		t.Fatalf("steps = %d, want 2", result.Steps)
	}
	harness.planner.mu.Lock()
	counts := append([]int(nil), harness.planner.captureCounts...)
	harness.planner.mu.Unlock()
	if len(counts) != 2 || counts[1] != 4 {
		t.Fatalf("capture counts at planner calls = %v, want second call after 4 captures", counts)
	}
	texts := harness.planner.callTexts()
	assertContains(t, texts[1], "Screen changed: true")
	if strings.Contains(texts[1], "screen unchanged since last step") {
		t.Errorf("second planner turn unexpectedly reports an unchanged screen:\n%s", texts[1])
	}
}

// TestLoopSettleStalledNote checks the unchanged note after a stall.
func TestLoopSettleStalledNote(t *testing.T) {
	harness := newHarness([]planStep{clickStep("Export"), doneStep("clicked")})
	harness.loop.config.SettleMax = 10 * time.Millisecond
	harness.grounder.points["Export"] = image.Pt(10, 20)

	if _, err := harness.loop.Run(context.Background(), "click export"); err != nil {
		t.Fatalf("Run: %v", err)
	}
	texts := harness.planner.callTexts()
	if len(texts) != 2 {
		t.Fatalf("planner calls = %d, want 2", len(texts))
	}
	assertContains(t, texts[1], "screen unchanged since last step")
	kinds := strings.Join(eventKinds(jsonEvents(t, harness.jsonOut)), ",")
	assertContains(t, kinds, "verify_stalled")
}

// TestLoopAskUser checks an answer is fed back to the planner.
func TestLoopAskUser(t *testing.T) {
	harness := newHarness([]planStep{
		{action: &infer.Action{Action: infer.ActionAskUser, Question: strPtr("Which button?")}},
		doneStep("picked the blue one"),
	})
	harness.loop.config.AskUser = func(_ context.Context, question string) (string, error) {
		if question != "Which button?" {
			t.Errorf("question = %q, want Which button?", question)
		}
		return "the blue one", nil
	}

	result, err := harness.loop.Run(context.Background(), "pick a button")
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if result.Summary != "picked the blue one" {
		t.Fatalf("summary = %q, want picked the blue one", result.Summary)
	}
	texts := harness.planner.callTexts()
	if len(texts) != 2 {
		t.Fatalf("planner calls = %d, want 2", len(texts))
	}
	assertContains(t, texts[1], "asked: Which button?")
	assertContains(t, texts[1], "the blue one")
	if calls := harness.controller.recordedCalls(); len(calls) != 0 {
		t.Fatalf("controller calls = %+v, want none", calls)
	}
}

// TestLoopHotkeyAndScrollWithoutTarget checks target-free actions.
func TestLoopHotkeyAndScrollWithoutTarget(t *testing.T) {
	harness := newHarness([]planStep{
		{action: &infer.Action{Action: infer.ActionHotkey, Keys: []string{"ctrl", "s"}}},
		{action: &infer.Action{Action: infer.ActionScroll, DX: intPtr(0), DY: intPtr(-3)}},
		doneStep("saved and scrolled"),
	})

	if _, err := harness.loop.Run(context.Background(), "save and scroll"); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if targets := harness.grounder.calledTargets(); len(targets) != 0 {
		t.Errorf("grounder targets = %v, want none", targets)
	}
	batches := harness.decider.recordedQuestions()
	if len(batches) != 2 {
		t.Fatalf("decider batches = %d, want 2", len(batches))
	}
	for index, batch := range batches {
		if len(batch) != 1 {
			t.Errorf("batch %d = %v, want one destructive question", index, batch)
		}
		assertContains(t, batch[0], "permanently delete")
	}
	calls := harness.controller.recordedCalls()
	if len(calls) != 2 {
		t.Fatalf("controller calls = %+v, want Hotkey and Scroll", calls)
	}
	if calls[0].name != "Hotkey" || len(calls[0].keys) != 2 ||
		calls[0].keys[0] != input.Key("ctrl") || calls[0].keys[1] != input.Key("s") {
		t.Errorf("first call = %+v, want Hotkey ctrl+s", calls[0])
	}
	if calls[1].name != "Scroll" || calls[1].dx != 0 || calls[1].dy != -3 {
		t.Errorf("second call = %+v, want Scroll dx=0 dy=-3", calls[1])
	}
}

// TestLoopValidation checks empty goals and missing dependencies.
func TestLoopValidation(t *testing.T) {
	t.Run("empty goal", func(t *testing.T) {
		harness := newHarness([]planStep{doneStep("never")})
		_, err := harness.loop.Run(context.Background(), "  ")
		if !errors.Is(err, ErrEmptyGoal) {
			t.Fatalf("err = %v, want ErrEmptyGoal", err)
		}
		harness.planner.mu.Lock()
		calls := harness.planner.calls
		harness.planner.mu.Unlock()
		if calls != 0 {
			t.Errorf("planner calls = %d, want 0", calls)
		}
	})
	t.Run("nil loop", func(t *testing.T) {
		var loop *Loop
		_, err := loop.Run(context.Background(), "goal")
		if !errors.Is(err, ErrNilDependency) {
			t.Fatalf("err = %v, want ErrNilDependency", err)
		}
	})
	fullDeps := func() Deps {
		return Deps{
			Capturer: &fakeCapturer{}, Planner: &fakePlanner{},
			Grounder: &fakeGrounder{}, Decider: &fakeDecider{}, Controller: newFakeController(),
		}
	}
	cases := []struct {
		name   string
		mutate func(deps *Deps)
	}{
		{name: "capturer", mutate: func(deps *Deps) { deps.Capturer = nil }},
		{name: "planner", mutate: func(deps *Deps) { deps.Planner = nil }},
		{name: "grounder", mutate: func(deps *Deps) { deps.Grounder = nil }},
		{name: "decider", mutate: func(deps *Deps) { deps.Decider = nil }},
		{name: "controller", mutate: func(deps *Deps) { deps.Controller = nil }},
	}
	for _, tc := range cases {
		t.Run("missing "+tc.name, func(t *testing.T) {
			deps := fullDeps()
			tc.mutate(&deps)
			loop := NewLoop(deps, Config{})
			_, err := loop.Run(context.Background(), "goal")
			if !errors.Is(err, ErrNilDependency) {
				t.Fatalf("err = %v, want ErrNilDependency", err)
			}
		})
	}
}

// deciderServer returns a fake systemone server for decider tests.
func deciderServer(t *testing.T, missing bool, requests *atomic.Int32) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		requests.Add(1)
		var payload struct {
			Queries []struct {
				ID           string `json:"id"`
				Kind         string `json:"kind"`
				Instructions string `json:"instructions"`
			} `json:"queries"`
		}
		if err := json.NewDecoder(request.Body).Decode(&payload); err != nil {
			t.Errorf("decode systemone request: %v", err)
			writer.WriteHeader(http.StatusBadRequest)
			return
		}
		results := map[string]any{}
		probs := []float64{0.9, 0.1}
		for index, query := range payload.Queries {
			result := map[string]any{"id": query.ID, "kind": query.Kind}
			if index < len(probs) {
				result["prob"] = probs[index]
			}
			results[query.ID] = result
		}
		if missing {
			delete(results, "n1")
		}
		writer.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(writer).Encode(map[string]any{
			"supports_box": false,
			"latency_ms":   1,
			"results":      results,
		}); err != nil {
			t.Errorf("encode systemone response: %v", err)
		}
	}))
}

// TestSystemOneDeciderNouls checks the batched decider adapter.
func TestSystemOneDeciderNouls(t *testing.T) {
	img := infer.Image{MediaType: "image/png", Data: "aGVsbG8="}
	t.Run("batch order", func(t *testing.T) {
		var requests atomic.Int32
		server := deciderServer(t, false, &requests)
		defer server.Close()
		client, err := infer.NewSystemOneClient(server.URL)
		if err != nil {
			t.Fatalf("NewSystemOneClient: %v", err)
		}
		decider := NewSystemOneDecider(client)
		probs, err := decider.Nouls(context.Background(), img, []string{"first?", "second?"})
		if err != nil {
			t.Fatalf("Nouls: %v", err)
		}
		if len(probs) != 2 || probs[0] != 0.9 || probs[1] != 0.1 {
			t.Fatalf("probs = %v, want [0.9 0.1]", probs)
		}
		if requests.Load() != 1 {
			t.Errorf("requests = %d, want 1 batched call", requests.Load())
		}
	})
	t.Run("missing result", func(t *testing.T) {
		var requests atomic.Int32
		server := deciderServer(t, true, &requests)
		defer server.Close()
		client, err := infer.NewSystemOneClient(server.URL)
		if err != nil {
			t.Fatalf("NewSystemOneClient: %v", err)
		}
		decider := NewSystemOneDecider(client)
		_, err = decider.Nouls(context.Background(), img, []string{"first?", "second?"})
		if err == nil {
			t.Fatal("Nouls with a missing result returned no error")
		}
	})
	t.Run("empty questions", func(t *testing.T) {
		var requests atomic.Int32
		server := deciderServer(t, false, &requests)
		defer server.Close()
		client, err := infer.NewSystemOneClient(server.URL)
		if err != nil {
			t.Fatalf("NewSystemOneClient: %v", err)
		}
		decider := NewSystemOneDecider(client)
		probs, err := decider.Nouls(context.Background(), img, nil)
		if err != nil {
			t.Fatalf("Nouls: %v", err)
		}
		if len(probs) != 0 {
			t.Errorf("probs = %v, want empty", probs)
		}
		if requests.Load() != 0 {
			t.Errorf("requests = %d, want no HTTP call", requests.Load())
		}
	})
}
