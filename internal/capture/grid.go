package capture

import (
	"image"
	"image/color"
	"strconv"
)

// digitFont holds a tiny 5x7 bitmap font for the digits 0-9. Each glyph
// is 7 rows of 5 pixels; '1' marks a lit pixel. No font files are needed.
var digitFont = [10][7]string{
	{ // 0
		"01110",
		"10001",
		"10011",
		"10101",
		"11001",
		"10001",
		"01110",
	},
	{ // 1
		"00100",
		"01100",
		"10100",
		"00100",
		"00100",
		"00100",
		"01110",
	},
	{ // 2
		"01110",
		"10001",
		"00001",
		"00010",
		"00100",
		"01000",
		"11111",
	},
	{ // 3
		"01110",
		"10001",
		"00001",
		"00110",
		"00001",
		"10001",
		"01110",
	},
	{ // 4
		"00010",
		"00110",
		"01010",
		"10010",
		"11111",
		"00010",
		"00010",
	},
	{ // 5
		"11111",
		"10000",
		"11110",
		"00001",
		"00001",
		"10001",
		"01110",
	},
	{ // 6
		"00110",
		"01000",
		"10000",
		"11110",
		"10001",
		"10001",
		"01110",
	},
	{ // 7
		"11111",
		"00001",
		"00010",
		"00100",
		"01000",
		"01000",
		"01000",
	},
	{ // 8
		"01110",
		"10001",
		"10001",
		"01110",
		"10001",
		"10001",
		"01110",
	},
	{ // 9
		"01110",
		"10001",
		"10001",
		"01111",
		"00001",
		"00010",
		"01100",
	},
}

var (
	gridLineCore  = color.RGBA{R: 255, G: 255, B: 255, A: 255}
	gridLineEdge  = color.RGBA{R: 0, G: 0, B: 0, A: 255}
	gridLabelInk  = color.RGBA{R: 255, G: 255, B: 255, A: 255}
	gridLabelBack = color.RGBA{R: 0, G: 0, B: 0, A: 255}
)

// DrawGridOverlay returns a copy of img with a rows x cols grid drawn on
// it. The input is never mutated. Interior grid lines are drawn at
// x = c*width/cols and y = r*height/cols for interior c and r, each as a
// light core flanked by dark edges so the lines stay visible on any
// background. Every cell is labeled with its row-major number starting
// at 1, drawn in the top-left of the cell as light digits on a dark
// backing rectangle, using the embedded 5x7 digit font. Label size
// scales with the cell, at least 1px per font pixel.
//
// If rows or cols is not positive, an unmodified copy of img is
// returned. A nil img returns nil.
func DrawGridOverlay(img *image.RGBA, rows, cols int) *image.RGBA {
	if img == nil {
		return nil
	}
	out := cloneRGBA(img)
	if rows <= 0 || cols <= 0 {
		return out
	}
	width := out.Bounds().Dx()
	height := out.Bounds().Dy()
	if width <= 0 || height <= 0 {
		return out
	}

	for c := 1; c < cols; c++ {
		x := c * width / cols
		for y := range height {
			setLocal(out, x-1, y, gridLineEdge)
			setLocal(out, x, y, gridLineCore)
			setLocal(out, x+1, y, gridLineEdge)
		}
	}
	for r := 1; r < rows; r++ {
		y := r * height / rows
		for x := range width {
			setLocal(out, x, y-1, gridLineEdge)
			setLocal(out, x, y, gridLineCore)
			setLocal(out, x, y+1, gridLineEdge)
		}
	}

	for row := range rows {
		y0 := row * height / rows
		y1 := (row + 1) * height / rows
		for c := range cols {
			x0 := c * width / cols
			x1 := (c + 1) * width / cols
			label := strconv.Itoa(row*cols + c + 1)
			drawCellLabel(out, image.Rect(x0, y0, x1, y1), label)
		}
	}
	return out
}

// setLocal sets the pixel at frame-local offset (x, y) in img. Pixels
// outside img's bounds are ignored by SetRGBA.
func setLocal(img *image.RGBA, x, y int, col color.RGBA) {
	b := img.Bounds()
	img.SetRGBA(b.Min.X+x, b.Min.Y+y, col)
}

// drawCellLabel draws label (digits only) in the top-left of cell, which
// is in frame-local coordinates, clipped to the cell.
func drawCellLabel(img *image.RGBA, cell image.Rectangle, label string) {
	if cell.Empty() || label == "" {
		return
	}
	textW := len(label)*6 - 1 // 5px glyphs with 1px spacing
	textH := 7
	scale := labelScale(cell.Dx(), cell.Dy(), textW, textH)

	originX := cell.Min.X + 2*scale
	originY := cell.Min.Y + 2*scale
	if originX > cell.Max.X-1 {
		originX = cell.Min.X
	}
	if originY > cell.Max.Y-1 {
		originY = cell.Min.Y
	}

	// Dark backing rectangle behind the glyphs, clipped to the cell, so
	// the light digits read on light backgrounds too.
	bx0 := max(cell.Min.X, originX-scale)
	by0 := max(cell.Min.Y, originY-scale)
	bx1 := min(cell.Max.X, originX+textW*scale+scale)
	by1 := min(cell.Max.Y, originY+textH*scale+scale)
	fillRect(img, image.Rect(bx0, by0, bx1, by1), gridLabelBack)

	for i := range len(label) {
		d := label[i]
		if d < '0' || d > '9' {
			continue
		}
		drawGlyph(img, cell, digitFont[d-'0'], image.Pt(originX+i*6*scale, originY), scale)
	}
}

// fillRect fills the frame-local rectangle rect of img with col.
func fillRect(img *image.RGBA, rect image.Rectangle, col color.RGBA) {
	for y := rect.Min.Y; y < rect.Max.Y; y++ {
		for x := rect.Min.X; x < rect.Max.X; x++ {
			setLocal(img, x, y, col)
		}
	}
}

// drawGlyph draws one 5x7 digit glyph at the frame-local point origin,
// scaled by scale, clipped to cell.
func drawGlyph(img *image.RGBA, cell image.Rectangle, glyph [7]string, origin image.Point, scale int) {
	for row := range 7 {
		for col := range 5 {
			if glyph[row][col] != '1' {
				continue
			}
			for dy := range scale {
				for dx := range scale {
					x := origin.X + col*scale + dx
					y := origin.Y + row*scale + dy
					if x < cell.Min.X || x >= cell.Max.X || y < cell.Min.Y || y >= cell.Max.Y {
						continue
					}
					setLocal(img, x, y, gridLabelInk)
				}
			}
		}
	}
}

// labelScale picks a font pixel size so the label fits inside a cell of
// the given size with padding, clamped to [1, 4].
func labelScale(cellW, cellH, textW, textH int) int {
	scale := min(max(cellW/(textW+4), 1), max(cellH/(textH+4), 1))
	if scale < 1 {
		return 1
	}
	return min(scale, 4)
}
