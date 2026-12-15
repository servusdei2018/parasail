package input

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/aiwaki/makc"
)

func newDryRun(t *testing.T, speed Speed) (*DryRunController, *bytes.Buffer) {
	t.Helper()
	buffer := &bytes.Buffer{}
	controller, err := NewDryRunController(buffer, speed)
	if err != nil {
		t.Fatalf("NewDryRunController(%q): %v", speed, err)
	}
	return controller, buffer
}

func mustProfile(t *testing.T, speed Speed) makc.InputProfile {
	t.Helper()
	profile, err := speed.inputProfile()
	if err != nil {
		t.Fatalf("inputProfile(%q): %v", speed, err)
	}
	return profile
}

func TestDryRunActionsLog(t *testing.T) {
	controller, buffer := newDryRun(t, SpeedNormal)
	ctx := context.Background()

	assertLogged := func(want string) {
		t.Helper()
		if got := buffer.String(); !strings.Contains(got, want) {
			t.Fatalf("log %q does not contain %q", got, want)
		}
	}

	if err := controller.MoveTo(ctx, 100, 200); err != nil {
		t.Fatalf("MoveTo: %v", err)
	}
	assertLogged("dry-run move_to x=100 y=200 speed=normal\n")

	if err := controller.Click(ctx, 10, 20, ButtonRight); err != nil {
		t.Fatalf("Click: %v", err)
	}
	assertLogged("dry-run click x=10 y=20 button=right speed=normal\n")

	if err := controller.DoubleClick(ctx, 11, 21, ButtonMiddle); err != nil {
		t.Fatalf("DoubleClick: %v", err)
	}
	assertLogged("dry-run double_click x=11 y=21 button=middle speed=normal\n")

	if err := controller.Drag(ctx, 1, 2, 300, 400, ButtonLeft); err != nil {
		t.Fatalf("Drag: %v", err)
	}
	assertLogged("dry-run drag x1=1 y1=2 x2=300 y2=400 button=left speed=normal\n")

	if err := controller.Scroll(ctx, -2, 3); err != nil {
		t.Fatalf("Scroll: %v", err)
	}
	assertLogged("dry-run scroll dx=-2 dy=3 speed=normal\n")

	if err := controller.TypeText(ctx, "hello"); err != nil {
		t.Fatalf("TypeText: %v", err)
	}
	assertLogged("dry-run type_text text=\"hello\" speed=normal\n")

	if err := controller.Hotkey(ctx, "ctrl", "a"); err != nil {
		t.Fatalf("Hotkey: %v", err)
	}
	assertLogged("dry-run hotkey keys=ctrl+a speed=normal\n")

	if err := controller.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func TestDryRunCancelledContext(t *testing.T) {
	controller, buffer := newDryRun(t, SpeedNormal)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	actions := []func() error{
		func() error { return controller.MoveTo(ctx, 1, 2) },
		func() error { return controller.Click(ctx, 1, 2, ButtonLeft) },
		func() error { return controller.DoubleClick(ctx, 1, 2, ButtonLeft) },
		func() error { return controller.Drag(ctx, 1, 2, 3, 4, ButtonLeft) },
		func() error { return controller.Scroll(ctx, 1, 1) },
		func() error { return controller.TypeText(ctx, "hello") },
		func() error { return controller.Hotkey(ctx, "ctrl", "a") },
	}
	for _, action := range actions {
		if err := action(); !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled action error = %v, want context.Canceled", err)
		}
	}
	if buffer.Len() != 0 {
		t.Fatalf("cancelled actions logged %q, want no output", buffer.String())
	}

	channel, err := controller.WatchPreemption(ctx)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("WatchPreemption cancelled error = %v, want context.Canceled", err)
	}
	if channel != nil {
		t.Fatal("WatchPreemption with cancelled ctx returned a channel, want nil")
	}
}

func TestDryRunInvalidInputs(t *testing.T) {
	controller, buffer := newDryRun(t, SpeedNormal)
	ctx := context.Background()

	if err := controller.Click(ctx, 1, 2, Button("bogus")); !errors.Is(err, ErrInvalidButton) {
		t.Fatalf("Click invalid button error = %v, want ErrInvalidButton", err)
	}
	if err := controller.DoubleClick(ctx, 1, 2, Button("")); !errors.Is(err, ErrInvalidButton) {
		t.Fatalf("DoubleClick invalid button error = %v, want ErrInvalidButton", err)
	}
	if err := controller.Drag(ctx, 1, 2, 3, 4, Button("bogus")); !errors.Is(err, ErrInvalidButton) {
		t.Fatalf("Drag invalid button error = %v, want ErrInvalidButton", err)
	}
	if err := controller.Hotkey(ctx, "definitely-not-a-key"); !errors.Is(err, ErrInvalidKey) {
		t.Fatalf("Hotkey invalid key error = %v, want ErrInvalidKey", err)
	}
	if err := controller.Hotkey(ctx, "ctrl", "definitely-not-a-key"); !errors.Is(err, ErrInvalidKey) {
		t.Fatalf("Hotkey invalid second key error = %v, want ErrInvalidKey", err)
	}
	if err := controller.Hotkey(ctx); !errors.Is(err, ErrNoKeys) {
		t.Fatalf("Hotkey without keys error = %v, want ErrNoKeys", err)
	}
	if buffer.Len() != 0 {
		t.Fatalf("invalid actions logged %q, want no output", buffer.String())
	}

	bad, err := NewDryRunController(&bytes.Buffer{}, Speed("warp"))
	if !errors.Is(err, ErrInvalidSpeed) {
		t.Fatalf("NewDryRunController invalid speed error = %v, want ErrInvalidSpeed", err)
	}
	if bad != nil {
		t.Fatalf("NewDryRunController invalid speed = %v, want nil", bad)
	}
}

func TestDryRunNilWriterAndEmptySpeed(t *testing.T) {
	controller, err := NewDryRunController(nil, SpeedFast)
	if err != nil {
		t.Fatalf("NewDryRunController(nil, fast): %v", err)
	}
	if controller.Speed() != SpeedFast {
		t.Fatalf("Speed() = %q, want %q", controller.Speed(), SpeedFast)
	}
	if err := controller.MoveTo(context.Background(), 5, 6); err != nil {
		t.Fatalf("MoveTo with discarded writer: %v", err)
	}

	defaulted, buffer := newDryRun(t, "")
	if defaulted.Speed() != SpeedNormal {
		t.Fatalf("empty speed resolved to %q, want %q", defaulted.Speed(), SpeedNormal)
	}
	if err := defaulted.MoveTo(context.Background(), 5, 6); err != nil {
		t.Fatalf("MoveTo with default speed: %v", err)
	}
	if got := buffer.String(); !strings.Contains(got, "speed=normal") {
		t.Fatalf("default speed log %q does not contain speed=normal", got)
	}
}

func TestDryRunWatchPreemption(t *testing.T) {
	controller, _ := newDryRun(t, SpeedNormal)
	ctx, cancel := context.WithCancel(context.Background())

	channel, err := controller.WatchPreemption(ctx)
	if err != nil {
		t.Fatalf("WatchPreemption: %v", err)
	}
	if channel == nil {
		t.Fatal("WatchPreemption returned a nil channel")
	}
	select {
	case event, ok := <-channel:
		t.Fatalf("dry-run preemption emitted %+v (open=%v) before cancellation", event, ok)
	default:
	}

	cancel()
	select {
	case _, ok := <-channel:
		if ok {
			t.Fatal("dry-run preemption channel emitted an event, want close only")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("dry-run preemption channel not closed after cancellation")
	}
}

func TestButtonMapping(t *testing.T) {
	cases := []struct {
		name    string
		button  Button
		want    makc.MouseButton
		wantErr bool
	}{
		{name: "left", button: ButtonLeft, want: makc.ButtonLeft},
		{name: "right", button: ButtonRight, want: makc.ButtonRight},
		{name: "middle", button: ButtonMiddle, want: makc.ButtonMiddle},
		{name: "empty", button: Button(""), wantErr: true},
		{name: "bogus", button: Button("bogus"), wantErr: true},
	}
	for _, tc := range cases {
		got, err := tc.button.makcButton()
		if tc.wantErr {
			if !errors.Is(err, ErrInvalidButton) {
				t.Fatalf("%s: error = %v, want ErrInvalidButton", tc.name, err)
			}
			continue
		}
		if err != nil {
			t.Fatalf("%s: makcButton: %v", tc.name, err)
		}
		if got != tc.want {
			t.Fatalf("%s: makcButton = %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestKeyParsing(t *testing.T) {
	valid := []struct {
		name string
		key  Key
		want makc.Key
	}{
		{name: "esc", key: "esc", want: makc.KeyEscape},
		{name: "escape", key: "escape", want: makc.KeyEscape},
		{name: "ctrl", key: "ctrl", want: makc.KeyControl},
		{name: "a", key: "a", want: makc.KeyA},
		{name: "upper a", key: "A", want: makc.KeyA},
	}
	for _, tc := range valid {
		got, err := parseMakcKey(tc.key)
		if err != nil {
			t.Fatalf("%s: parseMakcKey: %v", tc.name, err)
		}
		if got != tc.want {
			t.Fatalf("%s: parseMakcKey = %v, want %v", tc.name, got, tc.want)
		}
	}

	for _, keyName := range []Key{"", "   ", "definitely-not-a-key"} {
		if _, err := parseMakcKey(keyName); !errors.Is(err, ErrInvalidKey) {
			t.Fatalf("parseMakcKey(%q) error = %v, want ErrInvalidKey", keyName, err)
		}
	}

	parsed, err := parseMakcKeys([]Key{"ctrl", "a"})
	if err != nil {
		t.Fatalf("parseMakcKeys valid: %v", err)
	}
	if len(parsed) != 2 || parsed[0] != makc.KeyControl || parsed[1] != makc.KeyA {
		t.Fatalf("parseMakcKeys valid = %v, want [control a]", parsed)
	}
	if _, err := parseMakcKeys(nil); !errors.Is(err, ErrNoKeys) {
		t.Fatalf("parseMakcKeys empty error = %v, want ErrNoKeys", err)
	}
	if _, err := parseMakcKeys([]Key{"ctrl", "definitely-not-a-key"}); !errors.Is(err, ErrInvalidKey) {
		t.Fatalf("parseMakcKeys invalid error = %v, want ErrInvalidKey", err)
	}
}

func TestSpeedParsing(t *testing.T) {
	valid := []struct {
		name  string
		value string
		want  Speed
	}{
		{name: "slow", value: "slow", want: SpeedSlow},
		{name: "normal padded upper", value: " NORMAL ", want: SpeedNormal},
		{name: "fast mixed case", value: "Fast", want: SpeedFast},
		{name: "instant", value: "instant", want: SpeedInstant},
	}
	for _, tc := range valid {
		got, err := ParseSpeed(tc.value)
		if err != nil {
			t.Fatalf("%s: ParseSpeed: %v", tc.name, err)
		}
		if got != tc.want {
			t.Fatalf("%s: ParseSpeed = %q, want %q", tc.name, got, tc.want)
		}
		if err := tc.want.Validate(); err != nil {
			t.Fatalf("%s: Validate: %v", tc.name, err)
		}
	}

	for _, value := range []string{"", "warp"} {
		if _, err := ParseSpeed(value); !errors.Is(err, ErrInvalidSpeed) {
			t.Fatalf("ParseSpeed(%q) error = %v, want ErrInvalidSpeed", value, err)
		}
	}
	if err := Speed("warp").Validate(); !errors.Is(err, ErrInvalidSpeed) {
		t.Fatalf("Validate(warp) error = %v, want ErrInvalidSpeed", err)
	}
	if _, err := Speed("warp").inputProfile(); !errors.Is(err, ErrInvalidSpeed) {
		t.Fatalf("inputProfile(warp) error = %v, want ErrInvalidSpeed", err)
	}

	resolved, err := resolveSpeed("")
	if err != nil || resolved != SpeedNormal {
		t.Fatalf("resolveSpeed(empty) = %q, %v; want normal, nil", resolved, err)
	}
	if _, err := resolveSpeed(Speed("warp")); !errors.Is(err, ErrInvalidSpeed) {
		t.Fatalf("resolveSpeed(warp) error = %v, want ErrInvalidSpeed", err)
	}
}

func TestSpeedProfiles(t *testing.T) {
	slow := mustProfile(t, SpeedSlow)
	normal := mustProfile(t, SpeedNormal)
	fast := mustProfile(t, SpeedFast)
	instant := mustProfile(t, SpeedInstant)

	if slow.Movement.Duration <= normal.Movement.Duration ||
		normal.Movement.Duration <= fast.Movement.Duration ||
		fast.Movement.Duration <= instant.Movement.Duration {
		t.Fatalf("movement durations slow=%v normal=%v fast=%v instant=%v, want strictly decreasing",
			slow.Movement.Duration, normal.Movement.Duration, fast.Movement.Duration, instant.Movement.Duration)
	}
	if slow.Typing.Interval.Min != 80*time.Millisecond ||
		normal.Typing.Interval.Min != 45*time.Millisecond ||
		fast.Typing.Interval.Min != 25*time.Millisecond {
		t.Fatalf("typing minimums slow=%v normal=%v fast=%v, want 80ms/45ms/25ms",
			slow.Typing.Interval.Min, normal.Typing.Interval.Min, fast.Typing.Interval.Min)
	}
	if instant.Typing.Interval.Min != 0 || instant.Typing.Interval.Max != 0 {
		t.Fatalf("instant typing interval = %v..%v, want zero", instant.Typing.Interval.Min, instant.Typing.Interval.Max)
	}
	if slow.Click.Hold != 55*time.Millisecond ||
		normal.Click.Hold != 35*time.Millisecond ||
		fast.Click.Hold != 18*time.Millisecond ||
		instant.Click.Hold != 0 {
		t.Fatalf("click holds slow=%v normal=%v fast=%v instant=%v, want 55ms/35ms/18ms/0",
			slow.Click.Hold, normal.Click.Hold, fast.Click.Hold, instant.Click.Hold)
	}
	if instant.Movement.Steps != 1 || instant.Movement.Duration != 0 {
		t.Fatalf("instant movement = %+v, want one zero-duration step", instant.Movement)
	}
	if instant.Click.Count != 1 || instant.DoubleClick.Count != 2 {
		t.Fatalf("instant click counts = %d/%d, want 1/2", instant.Click.Count, instant.DoubleClick.Count)
	}
	if slow.Click.Count != 1 || slow.DoubleClick.Count != 2 {
		t.Fatalf("slow click counts = %d/%d, want 1/2", slow.Click.Count, slow.DoubleClick.Count)
	}
}

func TestMakcControllerInvalidSpeed(t *testing.T) {
	controller, err := NewMakcController(Speed("warp"))
	if !errors.Is(err, ErrInvalidSpeed) {
		t.Fatalf("NewMakcController(warp) error = %v, want ErrInvalidSpeed", err)
	}
	if controller != nil {
		t.Fatalf("NewMakcController(warp) = %v, want nil", controller)
	}
}

func TestPreemptKindString(t *testing.T) {
	cases := []struct {
		kind PreemptKind
		want string
	}{
		{kind: PreemptUnknown, want: "unknown"},
		{kind: PreemptMouseMove, want: "mouse-move"},
		{kind: PreemptMouseButton, want: "mouse-button"},
		{kind: PreemptEscape, want: "escape"},
		{kind: PreemptKind(999), want: "unknown"},
	}
	for _, tc := range cases {
		if got := tc.kind.String(); got != tc.want {
			t.Fatalf("PreemptKind(%d).String() = %q, want %q", int(tc.kind), got, tc.want)
		}
	}
}

func TestTranslatePreemptEvent(t *testing.T) {
	observedAt := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	ref := makc.Point{X: 100, Y: 100}

	moveEvent := func(xPos, yPos int) makc.InputEvent {
		return makc.InputEvent{
			Kind: makc.InputEventMouseMove,
			Time: observedAt,
			Mouse: makc.MouseInputEvent{
				Position: makc.Point{X: xPos, Y: yPos},
			},
		}
	}
	buttonEvent := func(state makc.State, injected bool) makc.InputEvent {
		return makc.InputEvent{
			Kind:     makc.InputEventMouseButton,
			Time:     observedAt,
			Injected: injected,
			Mouse: makc.MouseInputEvent{
				Position: makc.Point{X: 120, Y: 130},
				Button:   makc.ButtonLeft,
				State:    state,
			},
		}
	}
	keyEvent := func(key makc.Key, state makc.State) makc.InputEvent {
		return makc.InputEvent{
			Kind: makc.InputEventKey,
			Time: observedAt,
			Keyboard: makc.KeyboardInputEvent{
				Key:   key,
				State: state,
			},
		}
	}

	ownMove := moveEvent(500, 500)
	ownMove.Own = true
	injectedMove := moveEvent(500, 500)
	injectedMove.Injected = true
	ownEscape := keyEvent(makc.KeyEscape, makc.Down)
	ownEscape.Own = true

	cases := []struct {
		name     string
		event    makc.InputEvent
		wantEmit bool
		wantKind PreemptKind
		wantX    int
		wantY    int
		wantKey  Key
		wantRef  makc.Point
	}{
		{name: "own move ignored", event: ownMove, wantRef: ref},
		{name: "injected move ignored", event: injectedMove, wantRef: ref},
		{name: "move within deadzone", event: moveEvent(105, 105), wantRef: ref},
		{name: "move at deadzone boundary", event: moveEvent(112, 100), wantRef: ref},
		{
			name:     "move beyond deadzone",
			event:    moveEvent(113, 100),
			wantEmit: true,
			wantKind: PreemptMouseMove,
			wantX:    113,
			wantY:    100,
			wantRef:  makc.Point{X: 113, Y: 100},
		},
		{
			name:     "move diagonal beyond deadzone",
			event:    moveEvent(110, 110),
			wantEmit: true,
			wantKind: PreemptMouseMove,
			wantX:    110,
			wantY:    110,
			wantRef:  makc.Point{X: 110, Y: 110},
		},
		{
			name:     "button down emits",
			event:    buttonEvent(makc.Down, false),
			wantEmit: true,
			wantKind: PreemptMouseButton,
			wantX:    120,
			wantY:    130,
			wantRef:  makc.Point{X: 120, Y: 130},
		},
		{name: "button up ignored", event: buttonEvent(makc.Up, false), wantRef: ref},
		{name: "injected button down ignored", event: buttonEvent(makc.Down, true), wantRef: ref},
		{
			name:     "escape down emits",
			event:    keyEvent(makc.KeyEscape, makc.Down),
			wantEmit: true,
			wantKind: PreemptEscape,
			wantX:    100,
			wantY:    100,
			wantKey:  KeyEscape,
			wantRef:  ref,
		},
		{name: "escape up ignored", event: keyEvent(makc.KeyEscape, makc.Up), wantRef: ref},
		{name: "other key down ignored", event: keyEvent(makc.KeyA, makc.Down), wantRef: ref},
		{name: "own escape ignored", event: ownEscape, wantRef: ref},
		{
			name: "wheel ignored",
			event: makc.InputEvent{
				Kind: makc.InputEventMouseWheel,
				Time: observedAt,
				Mouse: makc.MouseInputEvent{
					Position: makc.Point{X: 500, Y: 500},
					Delta:    120,
				},
			},
			wantRef: ref,
		},
	}

	for _, tc := range cases {
		translated, emit, newRef := translatePreemptEvent(tc.event, ref)
		if emit != tc.wantEmit {
			t.Fatalf("%s: emit = %v, want %v (event=%+v)", tc.name, emit, tc.wantEmit, translated)
		}
		if newRef != tc.wantRef {
			t.Fatalf("%s: newRef = %v, want %v", tc.name, newRef, tc.wantRef)
		}
		if !tc.wantEmit {
			continue
		}
		if translated.Kind != tc.wantKind {
			t.Fatalf("%s: kind = %v, want %v", tc.name, translated.Kind, tc.wantKind)
		}
		if translated.X != tc.wantX || translated.Y != tc.wantY {
			t.Fatalf("%s: position = (%d, %d), want (%d, %d)", tc.name, translated.X, translated.Y, tc.wantX, tc.wantY)
		}
		if translated.Key != tc.wantKey {
			t.Fatalf("%s: key = %q, want %q", tc.name, translated.Key, tc.wantKey)
		}
		if !translated.Time.Equal(observedAt) {
			t.Fatalf("%s: time = %v, want %v", tc.name, translated.Time, observedAt)
		}
	}
}
