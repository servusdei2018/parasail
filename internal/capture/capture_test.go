package capture

import (
	"context"
	"errors"
	"image"
	"image/color"
	"math"
	"testing"
	"time"

	"github.com/kbinani/screenshot"
)

var (
	solidRed   = color.RGBA{R: 200, G: 10, B: 10, A: 255}
	solidBlue  = color.RGBA{R: 10, G: 10, B: 200, A: 255}
	solidGray  = color.RGBA{R: 128, G: 128, B: 128, A: 255}
	solidWhite = color.RGBA{R: 255, G: 255, B: 255, A: 255}
	solidBlack = color.RGBA{R: 0, G: 0, B: 0, A: 255}
)

// solidImage returns a w by h image filled with col. Its bounds start at
// (minX, minY).
func solidImage(w, h, minX, minY int, col color.RGBA) *image.RGBA {
	img := image.NewRGBA(image.Rect(minX, minY, minX+w, minY+h))
	for y := minY; y < minY+h; y++ {
		for x := minX; x < minX+w; x++ {
			img.SetRGBA(x, y, col)
		}
	}
	return img
}

func equalImage(a, b *image.RGBA) bool {
	if a.Bounds() != b.Bounds() {
		return false
	}
	if len(a.Pix) != len(b.Pix) {
		return false
	}
	for i := range a.Pix {
		if a.Pix[i] != b.Pix[i] {
			return false
		}
	}
	return true
}

// --- TileDiffer ---

func TestTileDifferIdenticalFramesNoChange(t *testing.T) {
	d := NewTileDiffer(16)
	bounds := image.Rect(0, 0, 64, 32)
	frame := Frame{Image: solidImage(64, 32, 0, 0, solidRed), Bounds: bounds}

	first := d.Observe(frame)
	if !first.Changed || first.ChangeRatio != 1 || first.DirtyBounds != bounds {
		t.Fatalf("first frame: got %+v, want Changed, ratio 1, dirty %v", first, bounds)
	}

	second := d.Observe(frame)
	if second.Changed {
		t.Fatalf("identical frame reported changed: %+v", second)
	}
	if second.ChangeRatio != 0 {
		t.Fatalf("identical frame ratio = %v, want 0", second.ChangeRatio)
	}
	if !second.DirtyBounds.Empty() {
		t.Fatalf("identical frame dirty bounds = %v, want empty", second.DirtyBounds)
	}

	// A fresh image with identical pixels also shows no change.
	again := d.Observe(Frame{Image: solidImage(64, 32, 0, 0, solidRed), Bounds: bounds})
	if again.Changed {
		t.Fatalf("identical pixels in new image reported changed: %+v", again)
	}
}

func TestTileDifferSingleTileNegativeOrigin(t *testing.T) {
	d := NewTileDiffer(16)
	// Negative-origin bounds, 64x32.
	bounds := image.Rect(-100, -50, -36, -18)
	base := solidImage(64, 32, 0, 0, solidRed)
	d.Observe(Frame{Image: base, Bounds: bounds})

	// Change one pixel inside tile column 2, row 1 (local), whose local
	// rect is (32,16)-(48,32).
	changed := solidImage(64, 32, 0, 0, solidRed)
	changed.SetRGBA(33, 17, solidBlue)

	got := d.Observe(Frame{Image: changed, Bounds: bounds})
	if !got.Changed {
		t.Fatalf("single-tile change not detected: %+v", got)
	}
	// 8 tiles total (4 cols x 2 rows), 1 dirty.
	if math.Abs(got.ChangeRatio-1.0/8.0) > 1e-9 {
		t.Fatalf("ChangeRatio = %v, want %v", got.ChangeRatio, 1.0/8.0)
	}
	// Local dirty rect (32,16)-(48,32) translated by Bounds.Min (-100,-50).
	wantGlobal := image.Rect(32-100, 16-50, 48-100, 32-50)
	if got.DirtyBounds != wantGlobal {
		t.Fatalf("DirtyBounds = %v, want global %v", got.DirtyBounds, wantGlobal)
	}
}

func TestTileDifferSizeChangeFullRatio(t *testing.T) {
	d := NewTileDiffer(16)
	d.Observe(Frame{Image: solidImage(64, 32, 0, 0, solidRed), Bounds: image.Rect(0, 0, 64, 32)})

	bigBounds := image.Rect(0, 0, 128, 64)
	got := d.Observe(Frame{Image: solidImage(128, 64, 0, 0, solidRed), Bounds: bigBounds})
	if !got.Changed || got.ChangeRatio != 1 || got.DirtyBounds != bigBounds {
		t.Fatalf("size change: got %+v, want Changed, ratio 1, dirty %v", got, bigBounds)
	}
}

func TestTileDifferBoundsChangeFullRatio(t *testing.T) {
	d := NewTileDiffer(16)
	img := solidImage(64, 32, 0, 0, solidRed)
	d.Observe(Frame{Image: img, Bounds: image.Rect(0, 0, 64, 32)})

	moved := image.Rect(-1920, 0, -1856, 32)
	got := d.Observe(Frame{Image: img, Bounds: moved})
	if !got.Changed || got.ChangeRatio != 1 || got.DirtyBounds != moved {
		t.Fatalf("bounds change: got %+v, want Changed, ratio 1, dirty %v", got, moved)
	}
}

func TestTileDifferDefaultTileSizeAndEdgeTiles(t *testing.T) {
	// Zero-value differ uses tile size 64; a 100x65 frame has 2x2 tiles
	// with smaller edge tiles. Changing the last pixel dirties only the
	// bottom-right edge tile.
	var d TileDiffer
	bounds := image.Rect(10, 20, 110, 85)
	d.Observe(Frame{Image: solidImage(100, 65, 0, 0, solidRed), Bounds: bounds})

	changed := solidImage(100, 65, 0, 0, solidRed)
	changed.SetRGBA(99, 64, solidBlue)
	got := d.Observe(Frame{Image: changed, Bounds: bounds})
	if !got.Changed {
		t.Fatalf("edge tile change not detected: %+v", got)
	}
	if math.Abs(got.ChangeRatio-0.25) > 1e-9 {
		t.Fatalf("ChangeRatio = %v, want 0.25", got.ChangeRatio)
	}
	want := image.Rect(64+10, 64+20, 100+10, 65+20)
	if got.DirtyBounds != want {
		t.Fatalf("DirtyBounds = %v, want %v", got.DirtyBounds, want)
	}
	if got := NewTileDiffer(0).TileSize; got != DefaultTileSize {
		t.Fatalf("NewTileDiffer(0).TileSize = %d, want %d", got, DefaultTileSize)
	}
}

// --- Downscale and CoordMapper ---

func TestDownscaleDims(t *testing.T) {
	img := solidImage(200, 100, 0, 0, solidGray)

	out, _ := Downscale(img, 50)
	if out.Bounds().Dx() != 50 || out.Bounds().Dy() != 25 {
		t.Fatalf("Downscale(200x100, 50) = %dx%d, want 50x25", out.Bounds().Dx(), out.Bounds().Dy())
	}

	out, _ = Downscale(img, 0)
	if out.Bounds().Dx() != 200 || out.Bounds().Dy() != 100 {
		t.Fatalf("Downscale(200x100, 0) = %dx%d, want 200x100 copy", out.Bounds().Dx(), out.Bounds().Dy())
	}
	if !equalImage(out, img) {
		t.Fatal("Downscale with maxDim 0 is not an identical copy")
	}

	out, _ = Downscale(img, 500)
	if out.Bounds().Dx() != 200 || out.Bounds().Dy() != 100 {
		t.Fatalf("Downscale(200x100, 500) = %dx%d, want 200x100 copy", out.Bounds().Dx(), out.Bounds().Dy())
	}

	// Portrait: height is the limiting side.
	portrait := solidImage(100, 200, 0, 0, solidGray)
	out, _ = Downscale(portrait, 50)
	if out.Bounds().Dx() != 25 || out.Bounds().Dy() != 50 {
		t.Fatalf("Downscale(100x200, 50) = %dx%d, want 25x50", out.Bounds().Dx(), out.Bounds().Dy())
	}
}

func TestDownscaleDoesNotMutateAndSamples(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 4, 2))
	// Left half black, right half white.
	for y := range 2 {
		for x := range 2 {
			img.SetRGBA(x, y, solidBlack)
		}
		for x := 2; x < 4; x++ {
			img.SetRGBA(x, y, solidWhite)
		}
	}
	before := cloneRGBA(img)

	out, _ := Downscale(img, 2)
	if !equalImage(img, before) {
		t.Fatal("Downscale mutated its input")
	}
	if out.Bounds().Dx() != 2 || out.Bounds().Dy() != 1 {
		t.Fatalf("Downscale(4x2, 2) = %dx%d, want 2x1", out.Bounds().Dx(), out.Bounds().Dy())
	}
	if got := out.RGBAAt(0, 0); got != solidBlack {
		t.Fatalf("downscaled left pixel = %v, want black %v", got, solidBlack)
	}
	if got := out.RGBAAt(1, 0); got != solidWhite {
		t.Fatalf("downscaled right pixel = %v, want white %v", got, solidWhite)
	}

	// Same-size copy is independent of the source.
	cp, _ := Downscale(img, 0)
	cp.SetRGBA(0, 0, solidWhite)
	if got := img.RGBAAt(0, 0); got != solidBlack {
		t.Fatalf("mutating the copy changed the source: %v", got)
	}
	if out2, m := Downscale(nil, 10); out2 != nil || m.Bounds() != (image.Rectangle{}) {
		t.Fatalf("Downscale(nil) = %v, %v; want nil image and zero mapper", out2, m.Bounds())
	}
}

func TestCoordMapperRoundTripPositiveAndNegativeOrigins(t *testing.T) {
	for _, bounds := range []image.Rectangle{
		image.Rect(0, 0, 1920, 1080),
		image.Rect(-1920, 0, 0, 1080),
		image.Rect(-100, -50, -36, 82),   // 64 x 132, both negative
		image.Rect(100, 200, 1101, 1201), // 1001 x 1001 odd size
	} {
		m := NewCoordMapper(bounds)
		if m.Bounds() != bounds {
			t.Fatalf("Bounds() = %v, want %v", m.Bounds(), bounds)
		}
		// norm 0 -> Min, norm 1 -> Max-1.
		if p := m.NormToScreen(0, 0); p != bounds.Min {
			t.Fatalf("bounds %v: NormToScreen(0,0) = %v, want Min %v", bounds, p, bounds.Min)
		}
		last := image.Pt(bounds.Max.X-1, bounds.Max.Y-1)
		if p := m.NormToScreen(1, 1); p != last {
			t.Fatalf("bounds %v: NormToScreen(1,1) = %v, want last pixel %v", bounds, p, last)
		}
		for _, n := range [][2]float64{{0, 0}, {1, 1}, {0.5, 0.5}, {0.25, 0.75}, {0.123, 0.987}, {0.999, 0.001}} {
			p := m.NormToScreen(n[0], n[1])
			nx, ny := m.ScreenToNorm(p)
			p2 := m.NormToScreen(nx, ny)
			if dx := abs(p2.X - p.X); dx > 1 {
				t.Fatalf("bounds %v norm %v round-trip x off by %d (p=%v p2=%v)", bounds, n, dx, p, p2)
			}
			if dy := abs(p2.Y - p.Y); dy > 1 {
				t.Fatalf("bounds %v norm %v round-trip y off by %d (p=%v p2=%v)", bounds, n, dy, p, p2)
			}
			// Screen pixels stay inside bounds.
			if !image.Pt(p.X, p.Y).In(bounds) {
				t.Fatalf("bounds %v norm %v mapped outside: %v", bounds, n, p)
			}
		}
		// Every pixel of a small bounds round-trips through norm within 1px.
		if bounds.Dx() <= 1001 && bounds.Dy() <= 1200 {
			for y := bounds.Min.Y; y < bounds.Max.Y; y += 37 {
				for x := bounds.Min.X; x < bounds.Max.X; x += 41 {
					nx, ny := m.ScreenToNorm(image.Pt(x, y))
					p2 := m.NormToScreen(nx, ny)
					if dx, dy := abs(p2.X-x), abs(p2.Y-y); dx > 1 || dy > 1 {
						t.Fatalf("bounds %v pixel (%d,%d) round-trip to %v (off by %d,%d)", bounds, x, y, p2, dx, dy)
					}
				}
			}
		}
	}
}

func TestCoordMapperClamping(t *testing.T) {
	m := NewCoordMapper(image.Rect(-1920, 0, 0, 1080))
	if p := m.NormToScreen(-5, -1); p != image.Pt(-1920, 0) {
		t.Fatalf("clamped low NormToScreen = %v, want (-1920,0)", p)
	}
	if p := m.NormToScreen(2, 7); p != image.Pt(-1, 1079) {
		t.Fatalf("clamped high NormToScreen = %v, want (-1,1079)", p)
	}
	if nx, ny := m.ScreenToNorm(image.Pt(-99999, -99999)); nx != 0 || ny != 0 {
		t.Fatalf("clamped ScreenToNorm low = (%v,%v), want (0,0)", nx, ny)
	}
	if nx, ny := m.ScreenToNorm(image.Pt(99999, 99999)); nx != 1 || ny != 1 {
		t.Fatalf("clamped ScreenToNorm high = (%v,%v), want (1,1)", nx, ny)
	}
	if nx, ny := m.ScreenToNorm(image.Pt(-1920, 0)); nx != 0 || ny != 0 {
		t.Fatalf("ScreenToNorm(Min) = (%v,%v), want (0,0)", nx, ny)
	}
	if nx, ny := m.ScreenToNorm(image.Pt(-1, 1079)); nx != 1 || ny != 1 {
		t.Fatalf("ScreenToNorm(last) = (%v,%v), want (1,1)", nx, ny)
	}
}

func TestCoordMapperDegenerateDimensions(t *testing.T) {
	// 1px wide.
	m := NewCoordMapper(image.Rect(5, 7, 6, 20))
	for _, nx := range []float64{0, 0.5, 1, 42} {
		if p := m.NormToScreen(nx, 0); p.X != 5 {
			t.Fatalf("1px-wide NormToScreen(%v,0).X = %d, want 5", nx, p.X)
		}
	}
	if nx, _ := m.ScreenToNorm(image.Pt(5, 7)); nx != 0 {
		t.Fatalf("1px-wide ScreenToNorm nx = %v, want 0", nx)
	}
	if nx, _ := m.ScreenToNorm(image.Pt(999, 7)); nx != 0 {
		t.Fatalf("1px-wide clamped ScreenToNorm nx = %v, want 0", nx)
	}

	// 1px tall.
	m = NewCoordMapper(image.Rect(5, 7, 25, 8))
	for _, ny := range []float64{0, 0.5, 1, -3} {
		if p := m.NormToScreen(0, ny); p.Y != 7 {
			t.Fatalf("1px-tall NormToScreen(0,%v).Y = %d, want 7", ny, p.Y)
		}
	}
	if _, ny := m.ScreenToNorm(image.Pt(5, 7)); ny != 0 {
		t.Fatalf("1px-tall ScreenToNorm ny = %v, want 0", ny)
	}

	// Empty bounds.
	m = NewCoordMapper(image.Rectangle{})
	if p := m.NormToScreen(0.5, 0.5); p != image.Pt(0, 0) {
		t.Fatalf("empty NormToScreen = %v, want (0,0)", p)
	}
	if nx, ny := m.ScreenToNorm(image.Pt(3, 4)); nx != 0 || ny != 0 {
		t.Fatalf("empty ScreenToNorm = (%v,%v), want (0,0)", nx, ny)
	}

	// 1x1.
	m = NewCoordMapper(image.Rect(-3, -4, -2, -3))
	if p := m.NormToScreen(1, 1); p != image.Pt(-3, -4) {
		t.Fatalf("1x1 NormToScreen = %v, want (-3,-4)", p)
	}
	if nx, ny := m.ScreenToNorm(image.Pt(-3, -4)); nx != 0 || ny != 0 {
		t.Fatalf("1x1 ScreenToNorm = (%v,%v), want (0,0)", nx, ny)
	}
}

func TestDownscaleMapperMatchesSourceBounds(t *testing.T) {
	img := solidImage(200, 100, -50, 30, solidGray)
	_, m := Downscale(img, 50)
	if m.Bounds() != img.Bounds() {
		t.Fatalf("mapper bounds = %v, want source image bounds %v", m.Bounds(), img.Bounds())
	}
	if p := m.NormToScreen(0, 0); p != image.Pt(-50, 30) {
		t.Fatalf("mapper NormToScreen(0,0) = %v, want (-50,30)", p)
	}
	if p := m.NormToScreen(1, 1); p != image.Pt(149, 129) {
		t.Fatalf("mapper NormToScreen(1,1) = %v, want (149,129)", p)
	}
}

func abs(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

// --- Grid overlay ---

func countColorInRect(img *image.RGBA, rect image.Rectangle, col color.RGBA) int {
	n := 0
	for y := rect.Min.Y; y < rect.Max.Y; y++ {
		for x := rect.Min.X; x < rect.Max.X; x++ {
			if img.RGBAAt(x, y) == col {
				n++
			}
		}
	}
	return n
}

func countNonBackgroundInRect(img *image.RGBA, rect image.Rectangle, bg color.RGBA) int {
	n := 0
	for y := rect.Min.Y; y < rect.Max.Y; y++ {
		for x := rect.Min.X; x < rect.Max.X; x++ {
			if img.RGBAAt(x, y) != bg {
				n++
			}
		}
	}
	return n
}

func TestDrawGridOverlayLinesAndLabels(t *testing.T) {
	// 90x60 with 3x3 cells of 30x20; interior lines at x=30,60 and y=20,40.
	img := solidImage(90, 60, 0, 0, solidGray)
	before := cloneRGBA(img)

	out := DrawGridOverlay(img, 3, 3)
	if out == img {
		t.Fatal("DrawGridOverlay returned the input image, want a copy")
	}
	if !equalImage(img, before) {
		t.Fatal("DrawGridOverlay mutated its input")
	}
	if out.Bounds() != img.Bounds() {
		t.Fatalf("overlay bounds = %v, want %v", out.Bounds(), img.Bounds())
	}

	// Light core at the line, dark edge pixels flanking it.
	for _, tc := range []struct {
		x, y int
		want color.RGBA
	}{
		{30, 10, solidWhite}, // vertical line core
		{29, 10, solidBlack}, // vertical line left edge
		{31, 10, solidBlack}, // vertical line right edge
		{60, 50, solidWhite},
		{59, 50, solidBlack},
		{61, 50, solidBlack},
		{10, 20, solidWhite}, // horizontal line core
		{10, 19, solidBlack},
		{10, 21, solidBlack},
		{50, 40, solidWhite},
	} {
		if got := out.RGBAAt(tc.x, tc.y); got != tc.want {
			t.Fatalf("pixel (%d,%d) = %v, want %v", tc.x, tc.y, got, tc.want)
		}
	}
	// Background away from lines and labels is untouched.
	if got := out.RGBAAt(45, 50); got != solidGray {
		t.Fatalf("untouched pixel (45,50) = %v, want %v", got, solidGray)
	}

	// Label digits are present in cells (white glyph pixels on dark
	// backing, differing from the gray background).
	cells := []image.Rectangle{
		image.Rect(0, 0, 30, 20),   // label 1
		image.Rect(30, 0, 60, 20),  // label 2
		image.Rect(60, 40, 90, 60), // label 9
	}
	for i, cell := range cells {
		if n := countColorInRect(out, cell, solidWhite); n == 0 {
			t.Fatalf("cell %d (%v) has no white label pixels", i, cell)
		}
		if n := countNonBackgroundInRect(out, cell, solidGray); n == 0 {
			t.Fatalf("cell %d (%v) has no label pixels differing from background", i, cell)
		}
	}
}

func TestDrawGridOverlayLabelsRowMajorDistinct(t *testing.T) {
	// 90x60, 3 cols: cell labels 1 and 2 differ, so their glyph pixel
	// patterns inside the label area should differ.
	img := solidImage(90, 60, 0, 0, solidWhite)
	out := DrawGridOverlay(img, 2, 3)
	labelArea := func(cellX int) []color.RGBA {
		var px []color.RGBA
		for y := range 20 {
			for x := cellX; x < cellX+20; x++ {
				px = append(px, out.RGBAAt(x, y))
			}
		}
		return px
	}
	a, b := labelArea(0), labelArea(30)
	same := true
	for i := range a {
		if a[i] != b[i] {
			same = false
			break
		}
	}
	if same {
		t.Fatal("labels 1 and 2 have identical pixels; labels are not drawn per cell")
	}
}

func TestDrawGridOverlayInvalidRowsColsPassthrough(t *testing.T) {
	img := solidImage(40, 30, 0, 0, solidGray)
	for _, tc := range [][2]int{{0, 3}, {3, 0}, {0, 0}, {-1, 3}, {3, -2}} {
		out := DrawGridOverlay(img, tc[0], tc[1])
		if out == img {
			t.Fatalf("rows=%d cols=%d: returned input pointer, want a copy", tc[0], tc[1])
		}
		if !equalImage(out, img) {
			t.Fatalf("rows=%d cols=%d: output != unmodified copy", tc[0], tc[1])
		}
	}
	if out := DrawGridOverlay(nil, 3, 3); out != nil {
		t.Fatalf("DrawGridOverlay(nil) = %v, want nil", out)
	}
}

func TestDrawGridOverlayTinyImage(t *testing.T) {
	// Lines and labels must be clipped without panicking on tiny images.
	img := solidImage(6, 6, 0, 0, solidGray)
	out := DrawGridOverlay(img, 3, 3)
	if out.Bounds().Dx() != 6 || out.Bounds().Dy() != 6 {
		t.Fatalf("tiny overlay bounds = %v, want 6x6", out.Bounds())
	}
	if !equalImage(img, solidImage(6, 6, 0, 0, solidGray)) {
		t.Fatal("tiny overlay mutated input")
	}
}

// --- ScreenCapturer with fakes ---

func TestScreenCapturerPrimaryDisplayBounds(t *testing.T) {
	now := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	wantBounds := image.Rect(1920, 0, 3840, 1080)
	wantImg := solidImage(1920, 1080, 0, 0, solidRed)

	var gotDisplay int
	c := NewScreenCapturer(1)
	c.getDisplayBounds = func(i int) image.Rectangle { return wantBounds }
	c.captureDisplay = func(i int) (*image.RGBA, error) {
		gotDisplay = i
		return wantImg, nil
	}
	c.now = func() time.Time { return now }

	frame, err := c.Capture(context.Background())
	if err != nil {
		t.Fatalf("Capture: %v", err)
	}
	if gotDisplay != 1 {
		t.Fatalf("captureDisplay called with %d, want 1", gotDisplay)
	}
	if frame.Bounds != wantBounds {
		t.Fatalf("Frame.Bounds = %v, want %v", frame.Bounds, wantBounds)
	}
	if frame.Image != wantImg {
		t.Fatal("Frame.Image is not the captured image")
	}
	if !frame.Timestamp.Equal(now) {
		t.Fatalf("Frame.Timestamp = %v, want %v", frame.Timestamp, now)
	}
}

func TestScreenCapturerVirtualDesktopUnion(t *testing.T) {
	boundsByIndex := []image.Rectangle{
		image.Rect(-1920, 0, 0, 1080),
		image.Rect(0, 0, 1920, 1080),
		image.Rect(0, -200, 1920, 0),
	}
	wantUnion := image.Rect(-1920, -200, 1920, 1080)
	wantImg := solidImage(3840, 1280, 0, 0, solidBlue)

	var gotRect image.Rectangle
	c := NewScreenCapturer(VirtualDisplay)
	c.numActiveDisplays = func() int { return len(boundsByIndex) }
	c.getDisplayBounds = func(i int) image.Rectangle { return boundsByIndex[i] }
	c.captureDisplay = func(i int) (*image.RGBA, error) {
		t.Errorf("captureDisplay(%d) called in virtual desktop mode", i)
		return nil, nil
	}
	c.captureRect = func(r image.Rectangle) (*image.RGBA, error) {
		gotRect = r
		return wantImg, nil
	}

	frame, err := c.Capture(context.Background())
	if err != nil {
		t.Fatalf("Capture: %v", err)
	}
	if gotRect != wantUnion {
		t.Fatalf("captureRect rect = %v, want union %v", gotRect, wantUnion)
	}
	if frame.Bounds != wantUnion {
		t.Fatalf("Frame.Bounds = %v, want union %v", frame.Bounds, wantUnion)
	}
	if frame.Image != wantImg {
		t.Fatal("Frame.Image is not the captured image")
	}
	if frame.Timestamp.IsZero() {
		t.Fatal("Frame.Timestamp is zero")
	}
}

func TestScreenCapturerErrUnsupportedWrapped(t *testing.T) {
	c := NewScreenCapturer(PrimaryDisplay)
	c.getDisplayBounds = func(i int) image.Rectangle { return image.Rect(0, 0, 800, 600) }
	c.captureDisplay = func(i int) (*image.RGBA, error) { return nil, screenshot.ErrUnsupported }

	_, err := c.Capture(context.Background())
	if err == nil {
		t.Fatal("Capture with ErrUnsupported display succeeded")
	}
	if !errors.Is(err, screenshot.ErrUnsupported) {
		t.Fatalf("error %v does not wrap screenshot.ErrUnsupported", err)
	}

	// Virtual desktop with no displays is also ErrUnsupported-flavored.
	cv := NewScreenCapturer(VirtualDisplay)
	cv.numActiveDisplays = func() int { return 0 }
	cv.captureRect = func(r image.Rectangle) (*image.RGBA, error) {
		t.Error("captureRect called with no active displays")
		return nil, nil
	}
	_, err = cv.Capture(context.Background())
	if !errors.Is(err, screenshot.ErrUnsupported) {
		t.Fatalf("virtual error %v does not wrap screenshot.ErrUnsupported", err)
	}

	// Generic capture failures are wrapped too.
	boom := errors.New("boom")
	c.captureDisplay = func(i int) (*image.RGBA, error) { return nil, boom }
	_, err = c.Capture(context.Background())
	if !errors.Is(err, boom) {
		t.Fatalf("error %v does not wrap underlying failure", err)
	}
}

func TestScreenCapturerCancelledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	called := false
	c := NewScreenCapturer(PrimaryDisplay)
	c.captureDisplay = func(i int) (*image.RGBA, error) {
		called = true
		return solidImage(1, 1, 0, 0, solidRed), nil
	}

	_, err := c.Capture(ctx)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled ctx error = %v, want context.Canceled", err)
	}
	if called {
		t.Fatal("captureDisplay called despite cancelled context")
	}
}

func TestScreenCapturerInvalidDisplay(t *testing.T) {
	c := NewScreenCapturer(-2)
	if _, err := c.Capture(context.Background()); err == nil {
		t.Fatal("Capture with display -2 succeeded, want error")
	}
}
