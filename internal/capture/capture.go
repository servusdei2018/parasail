// Package capture provides screen capture and frame utilities:
// capturing frames with their global screen bounds, detecting changed
// regions between frames, downscaling frames, and drawing labeled grids.
package capture

import (
	"context"
	"errors"
	"fmt"
	"image"
	"time"

	"github.com/kbinani/screenshot"
)

// Frame is a single captured image with its position on the virtual
// desktop. Bounds is the frame's rectangle in global screen coordinates:
// Image pixel (Bounds.Min) is the top-left pixel of the frame, so a pixel
// at Frame-local offset (x, y) sits at global (Bounds.Min.X+x,
// Bounds.Min.Y+y). Origins may be negative on multi-monitor setups.
type Frame struct {
	Image     *image.RGBA
	Bounds    image.Rectangle
	Timestamp time.Time
}

// Capturer captures one Frame per call.
type Capturer interface {
	Capture(ctx context.Context) (Frame, error)
}

// Display indices understood by ScreenCapturer.
const (
	// PrimaryDisplay is display index 0, the primary display.
	PrimaryDisplay = 0
	// VirtualDisplay selects the full virtual desktop: the union of
	// the bounds of all active displays, captured as one rectangle.
	VirtualDisplay = -1
)

// Errors returned by ScreenCapturer. Match them with errors.Is.
var (
	// ErrNilCapturer is returned when Capture is called on a nil receiver.
	ErrNilCapturer = errors.New("capture: nil ScreenCapturer")
	// ErrInvalidDisplay is returned for a display index below VirtualDisplay.
	ErrInvalidDisplay = errors.New("capture: invalid display index")
	// ErrNilImage is returned when a capture succeeds with a nil image.
	ErrNilImage = errors.New("capture: nil image")
)

// ScreenCapturer captures a single display, or the full virtual desktop,
// using github.com/kbinani/screenshot. There is no display struct in
// that package; displays are addressed purely by int index.
//
// The screenshot calls are held in unexported function fields defaulting
// to the real package functions so tests in this package can substitute
// deterministic fakes without a live display.
type ScreenCapturer struct {
	display int

	numActiveDisplays func() int
	getDisplayBounds  func(int) image.Rectangle
	captureDisplay    func(int) (*image.RGBA, error)
	captureRect       func(image.Rectangle) (*image.RGBA, error)
	now               func() time.Time
}

// NewScreenCapturer returns a ScreenCapturer for display.
//
// display 0 (PrimaryDisplay) is the primary display; any positive index
// selects that display. VirtualDisplay (-1) captures the union of all
// active display bounds as a single frame. Any other negative value is
// invalid and Capture reports an error.
//
// The zero value of ScreenCapturer is also usable and captures the
// primary display with the real screenshot functions.
func NewScreenCapturer(display int) *ScreenCapturer {
	return &ScreenCapturer{
		display:           display,
		numActiveDisplays: screenshot.NumActiveDisplays,
		getDisplayBounds:  screenshot.GetDisplayBounds,
		captureDisplay:    screenshot.CaptureDisplay,
		captureRect:       screenshot.CaptureRect,
		now:               time.Now,
	}
}

// Display returns the display index this capturer was constructed with.
func (c *ScreenCapturer) Display() int {
	if c == nil {
		return PrimaryDisplay
	}
	return c.display
}

var _ Capturer = (*ScreenCapturer)(nil)

// Capture returns the current contents of the configured display, or of
// the full virtual desktop when constructed with VirtualDisplay. The
// returned Frame's Bounds are in global screen coordinates and its
// Timestamp is taken when the capture completes.
//
// If ctx is already cancelled, Capture returns ctx.Err() without
// capturing. Failures from the underlying screenshot calls, including
// screenshot.ErrUnsupported, are wrapped with context and remain
// detectable with errors.Is.
func (c *ScreenCapturer) Capture(ctx context.Context) (Frame, error) {
	if c == nil {
		return Frame{}, ErrNilCapturer
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return Frame{}, err
	}

	if c.display < VirtualDisplay {
		return Frame{}, fmt.Errorf("%w: %d", ErrInvalidDisplay, c.display)
	}

	if c.display == VirtualDisplay {
		return c.captureVirtualDesktop()
	}

	bounds := c.displayBoundsFn()(c.display)
	img, err := c.captureDisplayFn()(c.display)
	if err != nil {
		return Frame{}, fmt.Errorf("capture: display %d: %w", c.display, err)
	}
	if img == nil {
		return Frame{}, fmt.Errorf("%w: display %d", ErrNilImage, c.display)
	}
	if bounds.Empty() {
		// A successful capture with no reported bounds: fall back to
		// the image's own rectangle rather than discarding the frame.
		bounds = img.Bounds()
	}
	return Frame{Image: img, Bounds: bounds, Timestamp: c.nowFn()()}, nil
}

// captureVirtualDesktop captures the union of all active display bounds.
func (c *ScreenCapturer) captureVirtualDesktop() (Frame, error) {
	n := c.numDisplaysFn()()
	if n <= 0 {
		return Frame{}, fmt.Errorf("capture: virtual desktop: %w", screenshot.ErrUnsupported)
	}
	var union image.Rectangle
	for i := range n {
		union = union.Union(c.displayBoundsFn()(i))
	}
	if union.Empty() {
		return Frame{}, fmt.Errorf("capture: virtual desktop: empty union bounds: %w", screenshot.ErrUnsupported)
	}
	img, err := c.captureRectFn()(union)
	if err != nil {
		return Frame{}, fmt.Errorf("capture: virtual desktop rect %v: %w", union, err)
	}
	if img == nil {
		return Frame{}, fmt.Errorf("%w: virtual desktop rect %v", ErrNilImage, union)
	}
	return Frame{Image: img, Bounds: union, Timestamp: c.nowFn()()}, nil
}

func (c *ScreenCapturer) numDisplaysFn() func() int {
	if c.numActiveDisplays != nil {
		return c.numActiveDisplays
	}
	return screenshot.NumActiveDisplays
}

func (c *ScreenCapturer) displayBoundsFn() func(int) image.Rectangle {
	if c.getDisplayBounds != nil {
		return c.getDisplayBounds
	}
	return screenshot.GetDisplayBounds
}

func (c *ScreenCapturer) captureDisplayFn() func(int) (*image.RGBA, error) {
	if c.captureDisplay != nil {
		return c.captureDisplay
	}
	return screenshot.CaptureDisplay
}

func (c *ScreenCapturer) captureRectFn() func(image.Rectangle) (*image.RGBA, error) {
	if c.captureRect != nil {
		return c.captureRect
	}
	return screenshot.CaptureRect
}

func (c *ScreenCapturer) nowFn() func() time.Time {
	if c.now != nil {
		return c.now
	}
	return time.Now
}
