package capture

import (
	"hash"
	"hash/fnv"
	"image"
)

// DefaultTileSize is the tile size used by TileDiffer when the configured
// size is not positive.
const DefaultTileSize = 64

// DiffResult describes how a frame differs from the previously observed
// frame.
type DiffResult struct {
	// Changed reports whether any tile changed.
	Changed bool
	// DirtyBounds is the union of the changed tiles in global screen
	// coordinates (translated by the current frame's Bounds.Min). It is
	// the full current frame Bounds on the first frame and after a
	// size or bounds change, and the zero rectangle when nothing
	// changed.
	DirtyBounds image.Rectangle
	// ChangeRatio is the fraction of tiles that changed: dirty tiles
	// divided by total tiles. It is 1 on a full change and 0 when
	// nothing changed.
	ChangeRatio float64
}

// TileDiffer is stateful change detection over consecutive frames. Each
// frame is divided into a grid of tiles of TileSize x TileSize pixels
// (edge tiles may be smaller) and each tile is summarized with an
// FNV-1a 64-bit hash. A TileDiffer is not safe for concurrent use.
type TileDiffer struct {
	// TileSize is the tile edge length in pixels. Values <= 0 mean
	// DefaultTileSize.
	TileSize int

	prevHashes   []uint64
	prevBounds   image.Rectangle
	prevWidth    int
	prevHeight   int
	prevTileSize int
	initialized  bool
}

// NewTileDiffer returns a TileDiffer using tileSize-pixel tiles. A
// tileSize <= 0 selects DefaultTileSize.
func NewTileDiffer(tileSize int) *TileDiffer {
	if tileSize <= 0 {
		tileSize = DefaultTileSize
	}
	return &TileDiffer{TileSize: tileSize}
}

func (d *TileDiffer) effectiveTileSize() int {
	if d == nil || d.TileSize <= 0 {
		return DefaultTileSize
	}
	return d.TileSize
}

// Observe compares frame against the previously observed frame and
// returns the result, then stores frame as the new baseline.
//
// Tiles are in frame-local pixels. DirtyBounds is translated into
// global coordinates using the current frame's Bounds.Min. The first
// frame, an empty frame, a frame whose size differs from the previous
// frame, a frame whose Bounds differ, or a tile-size change all report
// Changed with the full current Bounds and ChangeRatio 1.
func (d *TileDiffer) Observe(frame Frame) DiffResult {
	if d == nil {
		return DiffResult{Changed: true, DirtyBounds: frame.Bounds, ChangeRatio: 1}
	}
	tile := d.effectiveTileSize()

	if frame.Image == nil || frame.Image.Bounds().Empty() {
		d.prevHashes = nil
		d.prevBounds = frame.Bounds
		d.prevWidth, d.prevHeight = 0, 0
		d.prevTileSize = tile
		d.initialized = true
		return DiffResult{Changed: true, DirtyBounds: frame.Bounds, ChangeRatio: 1}
	}

	width := frame.Image.Bounds().Dx()
	height := frame.Image.Bounds().Dy()
	total := ((width + tile - 1) / tile) * ((height + tile - 1) / tile)

	hashes := hashFrame(frame.Image, width, height, tile)

	full := !d.initialized ||
		d.prevWidth != width || d.prevHeight != height ||
		d.prevBounds != frame.Bounds ||
		d.prevTileSize != tile ||
		len(d.prevHashes) != len(hashes)
	if full {
		d.prevHashes = hashes
		d.prevBounds = frame.Bounds
		d.prevWidth, d.prevHeight = width, height
		d.prevTileSize = tile
		d.initialized = true
		return DiffResult{Changed: true, DirtyBounds: frame.Bounds, ChangeRatio: 1}
	}

	dirty, dirtyTiles := dirtyTilesRect(hashes, d.prevHashes, frame.Image.Bounds(), tile)

	d.prevHashes = hashes
	d.prevBounds = frame.Bounds
	d.prevWidth, d.prevHeight = width, height
	d.prevTileSize = tile

	if dirtyTiles == 0 {
		return DiffResult{Changed: false, DirtyBounds: image.Rectangle{}, ChangeRatio: 0}
	}
	global := image.Rect(
		dirty.Min.X+frame.Bounds.Min.X,
		dirty.Min.Y+frame.Bounds.Min.Y,
		dirty.Max.X+frame.Bounds.Min.X,
		dirty.Max.Y+frame.Bounds.Min.Y,
	)
	return DiffResult{
		Changed:     true,
		DirtyBounds: global,
		ChangeRatio: float64(dirtyTiles) / float64(total),
	}
}

// hashFrame returns one FNV-1a hash per tile of img, in row-major
// order. Tiles are tile x tile pixels in frame-local coordinates; the
// right and bottom edge tiles are clipped to the image.
func hashFrame(img *image.RGBA, width, height, tile int) []uint64 {
	cols := (width + tile - 1) / tile
	rows := (height + tile - 1) / tile
	hashes := make([]uint64, cols*rows)
	hasher := fnv.New64a()
	for row := range rows {
		y0 := row * tile
		y1 := min(y0+tile, height)
		for col := range cols {
			x0 := col * tile
			x1 := min(x0+tile, width)
			hashes[row*cols+col] = hashTile(hasher, img, image.Rect(x0, y0, x1, y1))
		}
	}
	return hashes
}

// dirtyTilesRect returns the frame-local union of tiles whose hash
// differs between hashes and prev, and how many tiles changed. The
// hashes must have been computed for bounds with the given tile size
// and must be the same length.
func dirtyTilesRect(hashes, prev []uint64, bounds image.Rectangle, tile int) (dirty image.Rectangle, dirtyTiles int) {
	width, height := bounds.Dx(), bounds.Dy()
	cols := (width + tile - 1) / tile
	rows := (height + tile - 1) / tile
	for row := range rows {
		y0 := row * tile
		y1 := min(y0+tile, height)
		for col := range cols {
			if hashes[row*cols+col] == prev[row*cols+col] {
				continue
			}
			dirtyTiles++
			x0 := col * tile
			x1 := min(x0+tile, width)
			rect := image.Rect(x0, y0, x1, y1)
			if dirtyTiles == 1 {
				dirty = rect
			} else {
				dirty = dirty.Union(rect)
			}
		}
	}
	return dirty, dirtyTiles
}

// hashTile returns the FNV-1a 64-bit hash of the pixels in the
// frame-local rectangle tile of img.
func hashTile(hasher hash.Hash64, img *image.RGBA, tile image.Rectangle) uint64 {
	hasher.Reset()
	bounds := img.Bounds()
	var px [4]byte
	for y := tile.Min.Y; y < tile.Max.Y; y++ {
		for x := tile.Min.X; x < tile.Max.X; x++ {
			off := img.PixOffset(bounds.Min.X+x, bounds.Min.Y+y)
			copy(px[:], img.Pix[off:off+4])
			_, _ = hasher.Write(px[:])
		}
	}
	return hasher.Sum64()
}
