package capture

import (
	"image"
	"math"
)

// CoordMapper converts between normalized coordinates and exact global
// screen pixels for a fixed source rectangle.
//
// Convention: normalized (0, 0) is the source Bounds.Min pixel and
// normalized (1, 1) is the last pixel, Bounds.Max-(1,1). A normalized
// coordinate t along an axis of length n therefore maps to offset
// round(t*(n-1)) from Bounds.Min. Normalized inputs are clamped to
// [0, 1]; screen points outside Bounds are clamped to the nearest edge
// pixel by ScreenToNorm. A degenerate axis of length 1 always maps to
// that single pixel and normalizes to 0; an empty Bounds maps to its
// Min corner and normalizes to (0, 0).
//
// With this convention NormToScreen followed by ScreenToNorm and back
// reproduces the original pixel exactly (well within 1px).
type CoordMapper struct {
	bounds image.Rectangle
}

// NewCoordMapper returns a CoordMapper for source bounds in global
// screen coordinates, which may have a negative origin on multi-monitor
// setups.
func NewCoordMapper(bounds image.Rectangle) CoordMapper {
	return CoordMapper{bounds: bounds}
}

// Bounds returns the source rectangle this mapper was built for.
func (m CoordMapper) Bounds() image.Rectangle {
	return m.bounds
}

// NormToScreen maps normalized coordinates in [0,1] x [0,1] to an exact
// global screen pixel within Bounds. Out-of-range inputs are clamped.
func (m CoordMapper) NormToScreen(nx, ny float64) image.Point {
	width := m.bounds.Dx()
	height := m.bounds.Dy()
	originX := m.bounds.Min.X
	originY := m.bounds.Min.Y
	if width > 1 {
		originX += int(math.Round(clamp01(nx) * float64(width-1)))
	}
	if height > 1 {
		originY += int(math.Round(clamp01(ny) * float64(height-1)))
	}
	return image.Pt(originX, originY)
}

// ScreenToNorm maps a global screen pixel to normalized coordinates in
// [0,1] x [0,1] by inverting NormToScreen's convention. Points outside
// Bounds are clamped to the nearest edge pixel first.
func (m CoordMapper) ScreenToNorm(point image.Point) (nx, ny float64) {
	width := m.bounds.Dx()
	height := m.bounds.Dy()
	if width <= 0 || height <= 0 {
		return 0, 0
	}
	if width > 1 {
		cx := clampInt(point.X, m.bounds.Min.X, m.bounds.Max.X-1)
		nx = float64(cx-m.bounds.Min.X) / float64(width-1)
	}
	if height > 1 {
		cy := clampInt(point.Y, m.bounds.Min.Y, m.bounds.Max.Y-1)
		ny = float64(cy-m.bounds.Min.Y) / float64(height-1)
	}
	return nx, ny
}

func clamp01(value float64) float64 {
	switch {
	case math.IsNaN(value) || value < 0:
		return 0
	case value > 1:
		return 1
	default:
		return value
	}
}

func clampInt(value, lo, hi int) int {
	if value < lo {
		return lo
	}
	if value > hi {
		return hi
	}
	return value
}

// Downscale returns a copy of img scaled down so that its larger
// dimension is at most maxDim pixels, using bilinear interpolation,
// together with a CoordMapper for the source image's Bounds. The input
// is never mutated. If maxDim <= 0 or img already fits within maxDim,
// the returned image is a same-size copy. A nil img returns a nil image
// and a zero CoordMapper.
//
// The scaled image's bounds start at (0, 0). To map normalized
// coordinates to global screen pixels of a Frame, build a mapper with
// NewCoordMapper(frame.Bounds) instead of using the returned mapper,
// whose bounds are the input image's own rectangle.
func Downscale(img *image.RGBA, maxDim int) (*image.RGBA, CoordMapper) {
	if img == nil {
		return nil, CoordMapper{}
	}
	bounds := img.Bounds()
	mapper := NewCoordMapper(bounds)
	width, height := bounds.Dx(), bounds.Dy()
	if width <= 0 || height <= 0 {
		return cloneRGBA(img), mapper
	}
	if maxDim <= 0 || (width <= maxDim && height <= maxDim) {
		return cloneRGBA(img), mapper
	}

	newW, newH := scaledDims(width, height, maxDim)
	dst := image.NewRGBA(image.Rect(0, 0, newW, newH))
	for dy := range newH {
		sy := clampFloat((float64(dy)+0.5)*float64(height)/float64(newH)-0.5, 0, float64(height-1))
		y0 := int(math.Floor(sy))
		y1 := min(y0+1, height-1)
		fy := sy - float64(y0)
		for dx := range newW {
			sx := clampFloat((float64(dx)+0.5)*float64(width)/float64(newW)-0.5, 0, float64(width-1))
			x0 := int(math.Floor(sx))
			x1 := min(x0+1, width-1)
			fx := sx - float64(x0)
			c00 := pixelAt(img, x0, y0)
			c10 := pixelAt(img, x1, y0)
			c01 := pixelAt(img, x0, y1)
			c11 := pixelAt(img, x1, y1)
			off := dst.PixOffset(dx, dy)
			for ch := range 4 {
				top := float64(c00[ch])*(1-fx) + float64(c10[ch])*fx
				bottom := float64(c01[ch])*(1-fx) + float64(c11[ch])*fx
				channel := top*(1-fy) + bottom*fy
				dst.Pix[off+ch] = uint8(clampFloat(math.Round(channel), 0, 255))
			}
		}
	}
	return dst, mapper
}

// scaledDims returns the dimensions of an image of width by height scaled
// so the larger side equals maxDim (assumed positive and smaller than
// max(width, height)).
func scaledDims(width, height, maxDim int) (outW, outH int) {
	if width >= height {
		outW = maxDim
		outH = max(1, int(math.Round(float64(height)*float64(maxDim)/float64(width))))
		return outW, outH
	}
	outW = max(1, int(math.Round(float64(width)*float64(maxDim)/float64(height))))
	outH = maxDim
	return outW, outH
}

func clampFloat(value, lo, hi float64) float64 {
	if value < lo {
		return lo
	}
	if value > hi {
		return hi
	}
	return value
}

// pixelAt returns the RGBA bytes at frame-local offset (x, y) in img.
func pixelAt(img *image.RGBA, x, y int) [4]byte {
	bounds := img.Bounds()
	off := img.PixOffset(bounds.Min.X+x, bounds.Min.Y+y)
	var px [4]byte
	copy(px[:], img.Pix[off:off+4])
	return px
}

// cloneRGBA returns a deep copy of img with the same bounds, or nil for
// a nil image.
func cloneRGBA(img *image.RGBA) *image.RGBA {
	if img == nil {
		return nil
	}
	dst := image.NewRGBA(img.Bounds())
	bounds := img.Bounds()
	rowBytes := bounds.Dx() * 4
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		srcOff := img.PixOffset(bounds.Min.X, y)
		dstOff := dst.PixOffset(bounds.Min.X, y)
		copy(dst.Pix[dstOff:dstOff+rowBytes], img.Pix[srcOff:srcOff+rowBytes])
	}
	return dst
}
