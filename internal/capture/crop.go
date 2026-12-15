package capture

import "image"

// Crop returns a copy of the portion of img inside rect, where rect is
// in frame-local coordinates: (0, 0) is the top-left pixel of img
// (img.Bounds().Min) and rect coordinates are offsets from there. The
// rect is clipped to img's bounds, and the returned image has bounds
// starting at (0, 0) with the clipped size. The input is never mutated
// and the result shares no pixels with it.
//
// A nil img, or a rect that is empty after clipping, yields an empty
// RGBA image at (0, 0).
func Crop(img *image.RGBA, rect image.Rectangle) *image.RGBA {
	if img == nil {
		return image.NewRGBA(image.Rectangle{})
	}
	if rect.Empty() {
		return image.NewRGBA(image.Rectangle{})
	}
	bounds := img.Bounds()
	width, height := bounds.Dx(), bounds.Dy()
	local := image.Rect(0, 0, width, height)
	clipped := rect.Intersect(local)
	if clipped.Empty() {
		return image.NewRGBA(image.Rectangle{})
	}
	out := image.NewRGBA(image.Rect(0, 0, clipped.Dx(), clipped.Dy()))
	rowBytes := clipped.Dx() * 4
	for row := range clipped.Dy() {
		srcOff := img.PixOffset(bounds.Min.X+clipped.Min.X, bounds.Min.Y+clipped.Min.Y+row)
		dstOff := out.PixOffset(0, row)
		copy(out.Pix[dstOff:dstOff+rowBytes], img.Pix[srcOff:srcOff+rowBytes])
	}
	return out
}
