package input

import (
	"context"
	"errors"
	"fmt"
	"sync"

	"github.com/aiwaki/makc"
)

// MakcController drives input through a makc client. It is safe for
// concurrent use; a mutex guards listener startup, the preemption reference
// point, and Close.
type MakcController struct {
	client *makc.Client
	speed  Speed
	// profile holds the makc input profile derived from speed.
	profile makc.InputProfile

	mu             sync.Mutex
	listener       *makc.Listener
	listenerCancel context.CancelFunc
	preemptCh      chan PreemptEvent
	watchStarted   bool
	closed         bool
	closeErr       error
	// ref is the last intended or emitted physical pointer position, used
	// as the deadzone reference for preemption moves.
	ref makc.Point
}

// NewMakcController opens a makc client tagged with WithInputTag and
// WithMouseMotion(makc.MouseMotionVirtualDesk), both portable across
// platforms, and derives its movement, click, and typing profiles from
// speed. An empty speed selects SpeedNormal.
func NewMakcController(speed Speed) (*MakcController, error) {
	resolvedSpeed, err := resolveSpeed(speed)
	if err != nil {
		return nil, err
	}
	profile, err := resolvedSpeed.inputProfile()
	if err != nil {
		return nil, err
	}
	client, err := makc.Open(
		makc.WithInputTag(inputTag),
		makc.WithMouseMotion(makc.MouseMotionVirtualDesk),
	)
	if err != nil {
		return nil, fmt.Errorf("input: open makc client: %w", err)
	}
	return &MakcController{
		client:    client,
		speed:     resolvedSpeed,
		profile:   profile,
		preemptCh: make(chan PreemptEvent, preemptBufferSize),
	}, nil
}

// Speed returns the speed this controller was constructed with.
func (c *MakcController) Speed() Speed {
	if c == nil {
		return ""
	}
	return c.speed
}

var _ Controller = (*MakcController)(nil)

// readyErr reports whether the controller holds a usable makc client.
func (c *MakcController) readyErr() error {
	if c == nil || c.client == nil {
		return fmt.Errorf("%w: nil MakcController", ErrNilController)
	}
	return nil
}

// recordIntended stores point as the preemption deadzone reference.
func (c *MakcController) recordIntended(point makc.Point) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.ref = point
}

// moveTo records the intended destination, then moves to it with the
// configured movement profile.
func (c *MakcController) moveTo(ctx context.Context, xPos, yPos int) error {
	c.recordIntended(makc.Point{X: xPos, Y: yPos})
	point := makc.Point{X: xPos, Y: yPos}
	if err := c.client.Mouse.MoveToProfile(ctx, point, c.profile.Movement); err != nil {
		return fmt.Errorf("input: move to (%d, %d): %w", xPos, yPos, err)
	}
	return nil
}

// MoveTo moves the pointer to (xPos, yPos) with the movement profile.
func (c *MakcController) MoveTo(ctx context.Context, xPos, yPos int) error {
	ctx, err := checkedContext(ctx)
	if err != nil {
		return err
	}
	if notReady := c.readyErr(); notReady != nil {
		return notReady
	}
	return c.moveTo(ctx, xPos, yPos)
}

// Click moves to (xPos, yPos), then clicks button with the click profile.
func (c *MakcController) Click(ctx context.Context, xPos, yPos int, button Button) error {
	ctx, err := checkedContext(ctx)
	if err != nil {
		return err
	}
	if notReady := c.readyErr(); notReady != nil {
		return notReady
	}
	makcBtn, err := button.makcButton()
	if err != nil {
		return err
	}
	if err := c.moveTo(ctx, xPos, yPos); err != nil {
		return err
	}
	if err := c.client.Mouse.ClickWithProfile(ctx, makcBtn, c.profile.Click); err != nil {
		return fmt.Errorf("input: click (%d, %d): %w", xPos, yPos, err)
	}
	return nil
}

// DoubleClick moves to (xPos, yPos), then double-clicks button with the
// double-click profile.
func (c *MakcController) DoubleClick(ctx context.Context, xPos, yPos int, button Button) error {
	ctx, err := checkedContext(ctx)
	if err != nil {
		return err
	}
	if notReady := c.readyErr(); notReady != nil {
		return notReady
	}
	makcBtn, err := button.makcButton()
	if err != nil {
		return err
	}
	if err := c.moveTo(ctx, xPos, yPos); err != nil {
		return err
	}
	if err := c.client.Mouse.ClickWithProfile(ctx, makcBtn, c.profile.DoubleClick); err != nil {
		return fmt.Errorf("input: double-click (%d, %d): %w", xPos, yPos, err)
	}
	return nil
}

// Drag moves to (x1Pos, y1Pos), presses button, moves to (x2Pos, y2Pos),
// and releases button.
//
//nolint:revive // The Drag signature is fixed by the Controller interface.
func (c *MakcController) Drag(
	ctx context.Context,
	x1Pos, y1Pos, x2Pos, y2Pos int,
	button Button,
) error {
	ctx, err := checkedContext(ctx)
	if err != nil {
		return err
	}
	if notReady := c.readyErr(); notReady != nil {
		return notReady
	}
	makcBtn, err := button.makcButton()
	if err != nil {
		return err
	}
	if err := c.moveTo(ctx, x1Pos, y1Pos); err != nil {
		return err
	}
	if err := c.client.Mouse.Press(ctx, makcBtn); err != nil {
		return fmt.Errorf("input: drag press (%d, %d): %w", x1Pos, y1Pos, err)
	}
	if err := c.moveTo(ctx, x2Pos, y2Pos); err != nil {
		moveErr := fmt.Errorf("input: drag move to (%d, %d): %w", x2Pos, y2Pos, err)
		if releaseErr := c.client.Mouse.Release(ctx, makcBtn); releaseErr != nil {
			return errors.Join(moveErr, fmt.Errorf("input: drag release: %w", releaseErr))
		}
		return moveErr
	}
	if err := c.client.Mouse.Release(ctx, makcBtn); err != nil {
		return fmt.Errorf("input: drag release (%d, %d): %w", x2Pos, y2Pos, err)
	}
	return nil
}

// Scroll applies dx horizontal detents with HWheel, then dy vertical
// detents with Wheel. Positive dy scrolls up and negative dy scrolls down;
// positive dx scrolls right and negative dx scrolls left, matching the
// makc detent signs.
func (c *MakcController) Scroll(ctx context.Context, dx, dy int) error {
	ctx, err := checkedContext(ctx)
	if err != nil {
		return err
	}
	if notReady := c.readyErr(); notReady != nil {
		return notReady
	}
	if dx != 0 {
		if err := c.client.Mouse.HWheel(ctx, dx); err != nil {
			return fmt.Errorf("input: scroll horizontal %d detents: %w", dx, err)
		}
	}
	if dy != 0 {
		if err := c.client.Mouse.Wheel(ctx, dy); err != nil {
			return fmt.Errorf("input: scroll vertical %d detents: %w", dy, err)
		}
	}
	return nil
}

// TypeText types text with the typing profile.
func (c *MakcController) TypeText(ctx context.Context, text string) error {
	ctx, err := checkedContext(ctx)
	if err != nil {
		return err
	}
	if notReady := c.readyErr(); notReady != nil {
		return notReady
	}
	if err := c.client.Keyboard.TypeTextWithProfile(ctx, text, c.profile.Typing); err != nil {
		return fmt.Errorf("input: type text: %w", err)
	}
	return nil
}

// Hotkey parses every key with makc.ParseKey before pressing any of them,
// then presses the combination with Keyboard.Combo.
func (c *MakcController) Hotkey(ctx context.Context, keys ...Key) error {
	ctx, err := checkedContext(ctx)
	if err != nil {
		return err
	}
	if notReady := c.readyErr(); notReady != nil {
		return notReady
	}
	parsedKeys, err := parseMakcKeys(keys)
	if err != nil {
		return err
	}
	if err := c.client.Keyboard.Combo(ctx, parsedKeys...); err != nil {
		return fmt.Errorf("input: hotkey: %w", err)
	}
	return nil
}

// WatchPreemption starts the makc listener lazily, once, and returns the
// shared preemption channel. Repeated calls return the same channel. The
// channel is closed when the listener stops, including on Close or when
// ctx is cancelled.
func (c *MakcController) WatchPreemption(ctx context.Context) (<-chan PreemptEvent, error) {
	ctx, err := checkedContext(ctx)
	if err != nil {
		return nil, err
	}
	if notReady := c.readyErr(); notReady != nil {
		return nil, notReady
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil, fmt.Errorf("%w: MakcController is closed", ErrClosed)
	}
	if c.watchStarted {
		return c.preemptCh, nil
	}

	listenCtx, cancel := context.WithCancel(ctx)
	listener, err := c.client.Listen(listenCtx, makc.ListenOptions{
		Mask:                 makc.ListenAll,
		Buffer:               listenerBufferSize,
		IncludeInjected:      true,
		NormalizeOwnInjected: true,
	})
	if err != nil {
		cancel()
		return nil, fmt.Errorf("input: listen for preemption: %w", err)
	}
	c.listener = listener
	c.listenerCancel = cancel
	c.watchStarted = true
	go c.pumpPreemptEvents(listenCtx, listener.Events)
	return c.preemptCh, nil
}

// pumpPreemptEvents translates listener events onto the preemption channel,
// dropping events when the consumer is behind instead of blocking.
func (c *MakcController) pumpPreemptEvents(ctx context.Context, events <-chan makc.InputEvent) {
	defer close(c.preemptCh)
	for {
		select {
		case <-ctx.Done():
			return
		case event, ok := <-events:
			if !ok {
				return
			}
			c.mu.Lock()
			translated, emit, newRef := translatePreemptEvent(event, c.ref)
			c.ref = newRef
			c.mu.Unlock()
			if !emit {
				continue
			}
			select {
			case c.preemptCh <- translated:
			default:
			}
		}
	}
}

// Close stops listening and closes the makc client. It is idempotent and
// returns the result of the first call.
func (c *MakcController) Close() error {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return c.closeErr
	}
	c.closed = true
	if c.listenerCancel != nil {
		c.listenerCancel()
	}
	if c.listener != nil {
		c.listener.Close()
	}
	if c.client != nil {
		if err := c.client.Close(); err != nil {
			c.closeErr = fmt.Errorf("input: close makc client: %w", err)
		}
	}
	return c.closeErr
}

// translatePreemptEvent maps one makc event to a preemption event. Own and
// other injected events are ignored. A physical mouse move is emitted only
// when its Euclidean distance from ref exceeds the deadzone, and then ref
// advances to the move position. A physical button-down and a physical
// Escape-down are emitted immediately; button-up and other keys are
// ignored.
func translatePreemptEvent(event makc.InputEvent, ref makc.Point) (PreemptEvent, bool, makc.Point) {
	if event.Own || event.Injected {
		return PreemptEvent{}, false, ref
	}
	switch event.Kind {
	case makc.InputEventMouseMove:
		position := event.Mouse.Position
		deltaX := int64(position.X - ref.X)
		deltaY := int64(position.Y - ref.Y)
		if deltaX*deltaX+deltaY*deltaY <= mouseMoveDeadzone*mouseMoveDeadzone {
			return PreemptEvent{}, false, ref
		}
		translated := PreemptEvent{Kind: PreemptMouseMove, Time: event.Time, X: position.X, Y: position.Y}
		return translated, true, position
	case makc.InputEventMouseButton:
		if event.Mouse.State != makc.Down {
			return PreemptEvent{}, false, ref
		}
		position := event.Mouse.Position
		translated := PreemptEvent{Kind: PreemptMouseButton, Time: event.Time, X: position.X, Y: position.Y}
		return translated, true, position
	case makc.InputEventKey:
		if event.Keyboard.Key != makc.KeyEscape || event.Keyboard.State != makc.Down {
			return PreemptEvent{}, false, ref
		}
		translated := PreemptEvent{Kind: PreemptEscape, Time: event.Time, X: ref.X, Y: ref.Y, Key: KeyEscape}
		return translated, true, ref
	case makc.InputEventMouseWheel, makc.InputEventMouseHWheel:
		return PreemptEvent{}, false, ref
	default:
		return PreemptEvent{}, false, ref
	}
}
