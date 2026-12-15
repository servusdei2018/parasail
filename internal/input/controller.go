// Package input defines the controller used to drive mouse and keyboard
// input.
package input

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/aiwaki/makc"
)

// Controller drives mouse and keyboard input.
type Controller interface {
	// MoveTo moves the pointer to (x, y).
	MoveTo(ctx context.Context, x, y int) error
	// Click clicks button at (x, y).
	Click(ctx context.Context, x, y int, button Button) error
	// DoubleClick double-clicks button at (x, y).
	DoubleClick(ctx context.Context, x, y int, button Button) error
	// Drag drags button from (x1, y1) to (x2, y2).
	Drag(ctx context.Context, x1, y1, x2, y2 int, button Button) error
	// Scroll scrolls by dx horizontal and dy vertical detents.
	Scroll(ctx context.Context, dx, dy int) error
	// TypeText types text.
	TypeText(ctx context.Context, text string) error
	// Hotkey presses keys together, parsed with makc.ParseKey.
	Hotkey(ctx context.Context, keys ...Key) error
	// WatchPreemption returns a channel of physical-input preemption events.
	WatchPreemption(ctx context.Context) (<-chan PreemptEvent, error)
	// Close releases the controller.
	Close() error
}

// Button identifies a mouse button passed to a Controller.
type Button string

// Mouse buttons understood by a Controller.
const (
	// ButtonLeft is the left mouse button.
	ButtonLeft Button = "left"
	// ButtonRight is the right mouse button.
	ButtonRight Button = "right"
	// ButtonMiddle is the middle mouse button.
	ButtonMiddle Button = "middle"
)

// Key names a keyboard key by its makc.ParseKey name, such as "ctrl", "a",
// or "esc".
type Key string

// KeyEscape is the Escape key.
const KeyEscape Key = "esc"

// Speed selects how quickly a Controller moves, clicks, and types.
type Speed string

// Speeds understood by the controllers in this package.
const (
	// SpeedSlow selects slow movement, clicking, and typing.
	SpeedSlow Speed = "slow"
	// SpeedNormal selects ordinary movement, clicking, and typing.
	SpeedNormal Speed = "normal"
	// SpeedFast selects fast movement, clicking, and typing.
	SpeedFast Speed = "fast"
	// SpeedInstant selects movement, clicking, and typing with no pauses.
	SpeedInstant Speed = "instant"
)

// Errors returned by this package. Match them with errors.Is.
var (
	// ErrInvalidButton is returned for an unknown Button value.
	ErrInvalidButton = errors.New("input: invalid button")
	// ErrInvalidKey is returned for a key name makc.ParseKey rejects.
	ErrInvalidKey = errors.New("input: invalid key")
	// ErrInvalidSpeed is returned for an unknown Speed value.
	ErrInvalidSpeed = errors.New("input: invalid speed")
	// ErrNoKeys is returned when Hotkey is called without keys.
	ErrNoKeys = errors.New("input: no keys given")
	// ErrClosed is returned when a closed MakcController is used.
	ErrClosed = errors.New("input: controller is closed")
	// ErrNilController is returned when a method is called on a nil controller.
	ErrNilController = errors.New("input: nil controller")
)

// Preemption settings shared by the translation helper.
const (
	// mouseMoveDeadzone is the distance in pixels a physical mouse move
	// must exceed, relative to the reference point, to be emitted.
	mouseMoveDeadzone = 12
	// inputTag tags makc input so own events are recognizable.
	inputTag = 0x50415241
	// inputProfileSeed seeds the seeded makc input profiles.
	inputProfileSeed = 0
	// preemptBufferSize is the capacity of the preemption channel.
	preemptBufferSize = 16
	// listenerBufferSize is the capacity requested for the makc listener.
	listenerBufferSize = 64
)

// PreemptKind identifies why a PreemptEvent was emitted.
type PreemptKind int

// Kinds of PreemptEvent.
const (
	// PreemptUnknown is a zero or unrecognized preemption kind.
	PreemptUnknown PreemptKind = iota
	// PreemptMouseMove means the user physically moved the mouse.
	PreemptMouseMove
	// PreemptMouseButton means the user physically pressed a mouse button.
	PreemptMouseButton
	// PreemptEscape means the user physically pressed Escape.
	PreemptEscape
)

// String returns a stable name for the kind.
func (kind PreemptKind) String() string {
	switch kind {
	case PreemptMouseMove:
		return "mouse-move"
	case PreemptMouseButton:
		return "mouse-button"
	case PreemptEscape:
		return "escape"
	case PreemptUnknown:
		return "unknown"
	default:
		return "unknown"
	}
}

// PreemptEvent reports physical input that may preempt automation. X and Y
// carry the pointer position for mouse events, and the last known pointer
// position for PreemptEscape events. Key is set for PreemptEscape events.
type PreemptEvent struct {
	// Kind identifies the physical input that was observed.
	Kind PreemptKind
	// Time is when the physical event was observed.
	Time time.Time
	// X is the horizontal pointer position in pixels.
	X int
	// Y is the vertical pointer position in pixels.
	Y int
	// Key is the pressed key for escape events.
	Key Key
}

// makcButton maps the button to its makc equivalent.
func (button Button) makcButton() (makc.MouseButton, error) {
	switch button {
	case ButtonLeft:
		return makc.ButtonLeft, nil
	case ButtonRight:
		return makc.ButtonRight, nil
	case ButtonMiddle:
		return makc.ButtonMiddle, nil
	default:
		return 0, fmt.Errorf("%w: %q", ErrInvalidButton, string(button))
	}
}

// Validate reports whether the speed is one of the defined speeds.
func (speed Speed) Validate() error {
	switch speed {
	case SpeedSlow, SpeedNormal, SpeedFast, SpeedInstant:
		return nil
	default:
		return fmt.Errorf("%w: %q", ErrInvalidSpeed, string(speed))
	}
}

// ParseSpeed parses a speed name, ignoring surrounding space and case.
func ParseSpeed(value string) (Speed, error) {
	speed := Speed(strings.ToLower(strings.TrimSpace(value)))
	if err := speed.Validate(); err != nil {
		return "", err
	}
	return speed, nil
}

// resolveSpeed replaces an empty speed with SpeedNormal and validates the
// result.
func resolveSpeed(speed Speed) (Speed, error) {
	if speed == "" {
		return SpeedNormal, nil
	}
	if err := speed.Validate(); err != nil {
		return "", err
	}
	return speed, nil
}

// inputProfile derives the makc input profile for the speed.
func (speed Speed) inputProfile() (makc.InputProfile, error) {
	switch speed {
	case SpeedSlow:
		return makc.CarefulInputProfile(inputProfileSeed), nil
	case SpeedNormal:
		return makc.BalancedInputProfile(inputProfileSeed), nil
	case SpeedFast:
		return makc.FastInputProfile(inputProfileSeed), nil
	case SpeedInstant:
		return makc.InstantInputProfile(), nil
	default:
		return makc.InputProfile{}, fmt.Errorf("%w: %q", ErrInvalidSpeed, string(speed))
	}
}

// parseMakcKey parses one key name with makc.ParseKey.
func parseMakcKey(keyName Key) (makc.Key, error) {
	if strings.TrimSpace(string(keyName)) == "" {
		return makc.KeyUnknown, fmt.Errorf("%w: empty key", ErrInvalidKey)
	}
	parsed, err := makc.ParseKey(string(keyName))
	if err != nil {
		return makc.KeyUnknown, fmt.Errorf("%w: %q: %w", ErrInvalidKey, string(keyName), err)
	}
	return parsed, nil
}

// parseMakcKeys parses every key name, failing before any key is acted on.
func parseMakcKeys(keys []Key) ([]makc.Key, error) {
	if len(keys) == 0 {
		return nil, fmt.Errorf("%w: at least one key is required", ErrNoKeys)
	}
	parsed := make([]makc.Key, 0, len(keys))
	for _, keyName := range keys {
		parsedKey, err := parseMakcKey(keyName)
		if err != nil {
			return nil, err
		}
		parsed = append(parsed, parsedKey)
	}
	return parsed, nil
}

// checkedContext returns ctx, or context.Background for a nil ctx, and
// reports ctx.Err() when ctx is already done.
func checkedContext(ctx context.Context) (context.Context, error) {
	if err := contextErr(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		return context.Background(), nil
	}
	return ctx, nil
}

// contextErr reports ctx.Err() for a non-nil ctx, and nil for a nil ctx.
func contextErr(ctx context.Context) error {
	if ctx == nil {
		return nil
	}
	return ctx.Err()
}
