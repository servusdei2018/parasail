package capture

import (
	"image"
	"image/color"
	"testing"
)

// gradientImage returns a w by h image at origin (minX, minY) where
// each pixel encodes its frame-local coordinates.
func gradientImage(w, h, minX, minY int) *image.RGBA {
	img := image.NewRGBA(image.Rect(minX, minY, minX+w, minY+h))
	for y := range h {
		for x := range w {
			img.SetRGBA(minX+x, minY+y, color.RGBA{R: uint8(x), G: uint8(y), B: uint8(x + y), A: 255})
		}
	}
	return img
}

func TestCropInterior(t *testing.T) {
	img := gradientImage(10, 8, 0, 0)
	before := cloneRGBA(img)

	out := Crop(img, image.Rect(2, 3, 5, 6))
	if out.Bounds() != image.Rect(0, 0, 3, 3) {
		t.Fatalf("Crop bounds = %v, want (0,0)-(3,3)", out.Bounds())
	}
	for y := range 3 {
		for x := range 3 {
			want := img.RGBAAt(2+x, 3+y)
			if got := out.RGBAAt(x, y); got != want {
				t.Fatalf("pixel (%d,%d) = %v, want %v", x, y, got, want)
			}
		}
	}
	if !equalImage(img, before) {
		t.Fatal("Crop mutated its input")
	}
	// The result is a copy: mutating it must not change the source.
	out.SetRGBA(0, 0, solidWhite)
	if got := img.RGBAAt(2, 3); got == solidWhite {
		t.Fatalf("mutating crop changed source pixel (2,3): %v", got)
	}
}

func TestCropClipsToBounds(t *testing.T) {
	img := gradientImage(10, 8, 0, 0)

	out := Crop(img, image.Rect(-4, -2, 3, 20))
	if out.Bounds() != image.Rect(0, 0, 3, 8) {
		t.Fatalf("clipped bounds = %v, want (0,0)-(3,8)", out.Bounds())
	}
	if got, want := out.RGBAAt(0, 0), img.RGBAAt(0, 0); got != want {
		t.Fatalf("clipped origin pixel = %v, want %v", got, want)
	}
	if got, want := out.RGBAAt(2, 7), img.RGBAAt(2, 7); got != want {
		t.Fatalf("clipped last pixel = %v, want %v", got, want)
	}

	out = Crop(img, image.Rect(8, 6, 100, 100))
	if out.Bounds() != image.Rect(0, 0, 2, 2) {
		t.Fatalf("bottom-right clipped bounds = %v, want (0,0)-(2,2)", out.Bounds())
	}
	if got, want := out.RGBAAt(1, 1), img.RGBAAt(9, 7); got != want {
		t.Fatalf("bottom-right last pixel = %v, want %v", got, want)
	}
}

func TestCropNonZeroOriginImage(t *testing.T) {
	// Frame-local (0,0) is the image's own Min pixel.
	img := gradientImage(6, 4, 10, 20)
	out := Crop(img, image.Rect(1, 1, 3, 3))
	if out.Bounds() != image.Rect(0, 0, 2, 2) {
		t.Fatalf("bounds = %v, want (0,0)-(2,2)", out.Bounds())
	}
	if got, want := out.RGBAAt(0, 0), img.RGBAAt(11, 21); got != want {
		t.Fatalf("origin pixel = %v, want %v (image pixel 11,21)", got, want)
	}
}

func TestCropEmptyAndNil(t *testing.T) {
	img := gradientImage(10, 8, 0, 0)
	for name, rect := range map[string]image.Rectangle{
		"outside right":  image.Rect(10, 0, 20, 8),
		"outside left":   image.Rect(-20, 0, -5, 8),
		"empty rect":     image.Rect(3, 3, 3, 6),
		"inverted rect":  {Min: image.Pt(6, 6), Max: image.Pt(2, 2)},
		"fully negative": image.Rect(-5, -5, -1, -1),
	} {
		out := Crop(img, rect)
		if out == nil {
			t.Fatalf("%s: Crop returned nil", name)
		}
		if out.Bounds() != (image.Rectangle{}) {
			t.Fatalf("%s: bounds = %v, want empty at (0,0)", name, out.Bounds())
		}
	}

	out := Crop(nil, image.Rect(0, 0, 4, 4))
	if out == nil {
		t.Fatal("Crop(nil) returned nil")
	}
	if out.Bounds() != (image.Rectangle{}) {
		t.Fatalf("Crop(nil) bounds = %v, want empty at (0,0)", out.Bounds())
	}
}
