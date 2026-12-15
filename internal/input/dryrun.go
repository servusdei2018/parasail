package input

import (
	"context"
	"fmt"
	"io"
	"strings"
	"sync"
)

// DryRunController logs each action as one line without touching OS input.
type DryRunController struct {
	writer io.Writer
	speed  Speed
	mu     sync.Mutex
}

// NewDryRunController returns a DryRunController writing to writer, or to
// io.Discard when writer is nil. An empty speed selects SpeedNormal.
func NewDryRunController(writer io.Writer, speed Speed) (*DryRunController, error) {
	resolvedSpeed, err := resolveSpeed(speed)
	if err != nil {
		return nil, err
	}
	if writer == nil {
		writer = io.Discard
	}
	return &DryRunController{writer: writer, speed: resolvedSpeed}, nil
}

// Speed returns the speed this controller was constructed with.
func (d *DryRunController) Speed() Speed {
	if d == nil {
		return ""
	}
	return d.speed
}

var _ Controller = (*DryRunController)(nil)

// readyErr reports whether the receiver is usable.
func (d *DryRunController) readyErr() error {
	if d == nil {
		return fmt.Errorf("%w: nil DryRunController", ErrNilController)
	}
	return nil
}

// writeLine writes one action line under the mutex.
func (d *DryRunController) writeLine(line string) error {
	writer := d.writer
	if writer == nil {
		writer = io.Discard
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if _, err := io.WriteString(writer, line); err != nil {
		return fmt.Errorf("input: write dry-run line: %w", err)
	}
	return nil
}

// MoveTo logs a move to (xPos, yPos).
func (d *DryRunController) MoveTo(ctx context.Context, xPos, yPos int) error {
	if err := contextErr(ctx); err != nil {
		return err
	}
	if notReady := d.readyErr(); notReady != nil {
		return notReady
	}
	line := fmt.Sprintf("dry-run move_to x=%d y=%d speed=%s\n", xPos, yPos, string(d.speed))
	return d.writeLine(line)
}

// Click logs a click of button at (xPos, yPos).
func (d *DryRunController) Click(ctx context.Context, xPos, yPos int, button Button) error {
	if err := contextErr(ctx); err != nil {
		return err
	}
	if notReady := d.readyErr(); notReady != nil {
		return notReady
	}
	if _, err := button.makcButton(); err != nil {
		return err
	}
	line := fmt.Sprintf("dry-run click x=%d y=%d button=%s speed=%s\n", xPos, yPos, string(button), string(d.speed))
	return d.writeLine(line)
}

// DoubleClick logs a double-click of button at (xPos, yPos).
func (d *DryRunController) DoubleClick(ctx context.Context, xPos, yPos int, button Button) error {
	if err := contextErr(ctx); err != nil {
		return err
	}
	if notReady := d.readyErr(); notReady != nil {
		return notReady
	}
	if _, err := button.makcButton(); err != nil {
		return err
	}
	line := fmt.Sprintf("dry-run double_click x=%d y=%d button=%s speed=%s\n", xPos, yPos, string(button), string(d.speed))
	return d.writeLine(line)
}

// Drag logs a drag of button from (x1Pos, y1Pos) to (x2Pos, y2Pos).
//
//nolint:revive // The Drag signature is fixed by the Controller interface.
func (d *DryRunController) Drag(
	ctx context.Context,
	x1Pos, y1Pos, x2Pos, y2Pos int,
	button Button,
) error {
	if err := contextErr(ctx); err != nil {
		return err
	}
	if notReady := d.readyErr(); notReady != nil {
		return notReady
	}
	if _, err := button.makcButton(); err != nil {
		return err
	}
	line := fmt.Sprintf("dry-run drag x1=%d y1=%d x2=%d y2=%d button=%s speed=%s\n",
		x1Pos, y1Pos, x2Pos, y2Pos, string(button), string(d.speed))
	return d.writeLine(line)
}

// Scroll logs a scroll by dx horizontal and dy vertical detents.
func (d *DryRunController) Scroll(ctx context.Context, dx, dy int) error {
	if err := contextErr(ctx); err != nil {
		return err
	}
	if notReady := d.readyErr(); notReady != nil {
		return notReady
	}
	line := fmt.Sprintf("dry-run scroll dx=%d dy=%d speed=%s\n", dx, dy, string(d.speed))
	return d.writeLine(line)
}

// TypeText logs typing text.
func (d *DryRunController) TypeText(ctx context.Context, text string) error {
	if err := contextErr(ctx); err != nil {
		return err
	}
	if notReady := d.readyErr(); notReady != nil {
		return notReady
	}
	line := fmt.Sprintf("dry-run type_text text=%q speed=%s\n", text, string(d.speed))
	return d.writeLine(line)
}

// Hotkey logs a key combination after parsing every key.
func (d *DryRunController) Hotkey(ctx context.Context, keys ...Key) error {
	if err := contextErr(ctx); err != nil {
		return err
	}
	if notReady := d.readyErr(); notReady != nil {
		return notReady
	}
	if _, err := parseMakcKeys(keys); err != nil {
		return err
	}
	names := make([]string, 0, len(keys))
	for _, keyName := range keys {
		names = append(names, string(keyName))
	}
	line := fmt.Sprintf("dry-run hotkey keys=%s speed=%s\n", strings.Join(names, "+"), string(d.speed))
	return d.writeLine(line)
}

// WatchPreemption returns a channel that never emits and is closed when ctx
// is cancelled.
func (d *DryRunController) WatchPreemption(ctx context.Context) (<-chan PreemptEvent, error) {
	ctx, err := checkedContext(ctx)
	if err != nil {
		return nil, err
	}
	if err := d.readyErr(); err != nil {
		return nil, err
	}
	channel := make(chan PreemptEvent)
	go func() {
		<-ctx.Done()
		close(channel)
	}()
	return channel, nil
}

// Close is a no-op for a DryRunController.
func (d *DryRunController) Close() error {
	return nil
}
