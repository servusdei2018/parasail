package infer

import (
	"context"
	"errors"
	"fmt"
	"image"
	"strconv"
	"strings"

	"github.com/servusdei2018/parasail/internal/capture"
)

// defaultFoundThreshold is the native-path presence cutoff applied
// when no threshold option is supplied.
const defaultFoundThreshold = 0.5

// gridSize is the overlay grid dimension for the fallback path.
const gridSize = 3

// gridNotVisible is the choice label meaning the target is absent.
const gridNotVisible = "not_visible"

// locateQueryID is the id of the native box query sent by Locate.
const locateQueryID = "locate"

// gridLabels returns the frozen choice labels for the grid fallback,
// in row-major cell order followed by not_visible.
func gridLabels() []string {
	labels := make([]string, 0, gridSize*gridSize+1)
	for cell := 1; cell <= gridSize*gridSize; cell++ {
		labels = append(labels, strconv.Itoa(cell))
	}
	return append(labels, gridNotVisible)
}

// gridOptions returns the choice criteria for a grid pass.
func gridOptions(labels []string) []ChoiceOption {
	options := make([]ChoiceOption, 0, len(labels))
	for _, label := range labels {
		options = append(options, ChoiceOption{Label: label})
	}
	return options
}

// LocateResult is the outcome of grounding one target on a frame.
type LocateResult struct {
	// Point is the grounded screen point. It is the zero point when
	// the accompanying error reports the target as not found.
	Point image.Point
	// Box is the native grounded box on the box path, and nil on the
	// grid path and when no box was returned.
	Box *Box
	// FoundProb is the native presence probability on the box path.
	// It is zero on the grid path, which has no calibrated presence
	// probability.
	FoundProb float64
	// UsedGrid reports whether the 2-pass grid fallback produced
	// (or attempted) this result.
	UsedGrid bool
}

// Grounder grounds textual targets on captured frames through a
// SystemOneClient, using the native box path when the backend
// supports it and the 2-pass grid choice fallback otherwise.
type Grounder struct {
	client         *SystemOneClient
	foundThreshold float64
}

// GrounderOption configures a Grounder.
type GrounderOption func(*Grounder)

// WithFoundThreshold sets the native-path presence cutoff: a box
// result counts as located only when found is true and its
// found_prob is at least the threshold. Values outside [0,1] or
// non-finite are rejected by NewGrounder.
func WithFoundThreshold(threshold float64) GrounderOption {
	return func(g *Grounder) {
		g.foundThreshold = threshold
	}
}

// NewGrounder returns a Grounder backed by client, with a default
// found threshold of 0.5 unless overridden.
func NewGrounder(client *SystemOneClient, opts ...GrounderOption) (*Grounder, error) {
	if client == nil {
		return nil, fmt.Errorf("%w: grounder systemone client", ErrNilClient)
	}
	grounder := &Grounder{client: client, foundThreshold: defaultFoundThreshold}
	for _, opt := range opts {
		opt(grounder)
	}
	if !isFiniteUnit(grounder.foundThreshold) {
		return nil, fmt.Errorf("%w: found threshold %v outside [0,1]", ErrInvalidOption, grounder.foundThreshold)
	}
	return grounder, nil
}

// Locate grounds target on frame. The image sent is frame.Image
// as-is (callers downscale first; all fractions are relative to the
// sent image) and the final point is produced with a CoordMapper
// built from frame.Bounds. A located result carries the screen
// point; a missing target returns a result with FoundProb set on the
// native path and an error wrapping ErrTargetNotFound.
func (g *Grounder) Locate(ctx context.Context, frame capture.Frame, target string) (LocateResult, error) {
	if g == nil || g.client == nil {
		return LocateResult{}, fmt.Errorf("%w: grounder", ErrNilClient)
	}
	if strings.TrimSpace(target) == "" {
		return LocateResult{}, fmt.Errorf("%w: locate target must be non-empty", ErrInvalidTarget)
	}
	if frame.Image == nil {
		return LocateResult{}, fmt.Errorf("%w: locate frame image", ErrNilImage)
	}
	if ctx == nil {
		ctx = context.Background()
	}
	mapper := capture.NewCoordMapper(frame.Bounds)
	encoded, err := EncodeImage(frame.Image)
	if err != nil {
		return LocateResult{}, err
	}
	query := BoxQuery(locateQueryID, target)
	resp, err := g.client.Query(ctx, encoded, []Query{query})
	if err != nil {
		if errors.Is(err, ErrBoxUnsupported) {
			return g.locateGrid(ctx, frame, target, mapper)
		}
		return LocateResult{}, err
	}
	if !resp.SupportsBox {
		return g.locateGrid(ctx, frame, target, mapper)
	}
	return g.nativeResult(resp.Results[locateQueryID], mapper)
}

// nativeResult converts one validated box result to a screen point,
// or reports the target as not found.
func (g *Grounder) nativeResult(result Result, mapper capture.CoordMapper) (LocateResult, error) {
	foundProb := 0.0
	if result.FoundProb != nil {
		foundProb = *result.FoundProb
	}
	if result.Found != nil && *result.Found && result.Box != nil && foundProb >= g.foundThreshold {
		boxCopy := *result.Box
		cx, cy := result.Box.Center()
		return LocateResult{
			Point:     mapper.NormToScreen(cx, cy),
			Box:       &boxCopy,
			FoundProb: foundProb,
			UsedGrid:  false,
		}, nil
	}
	return LocateResult{Box: result.Box, FoundProb: foundProb, UsedGrid: false},
		fmt.Errorf("%w: %q found_prob %v below threshold %v", ErrTargetNotFound, locateQueryID, foundProb, g.foundThreshold)
}

// locateGrid runs the 2-pass 3x3 grid choice fallback: pick a cell
// on the full frame, crop that cell without padding, pick a sub-cell
// on the crop, then compose the sub-cell centre back to source
// fractions. frame.Image is never mutated; overlays and crops are
// copies.
func (g *Grounder) locateGrid(
	ctx context.Context, frame capture.Frame, target string, mapper capture.CoordMapper,
) (LocateResult, error) {
	labels := gridLabels()
	options := gridOptions(labels)
	instructions := fmt.Sprintf("Which numbered cell contains: %s?", target)

	overlay := capture.DrawGridOverlay(frame.Image, gridSize, gridSize)
	first, err := g.gridPick(ctx, overlay, instructions, labels, options)
	if err != nil {
		return LocateResult{UsedGrid: true}, err
	}
	if first == len(labels)-1 {
		return LocateResult{UsedGrid: true},
			fmt.Errorf("%w: %q not visible in grid pass 1", ErrTargetNotFound, target)
	}
	col1, row1 := first%gridSize, first/gridSize

	width := overlay.Bounds().Dx()
	height := overlay.Bounds().Dy()
	cell := image.Rect(
		col1*width/gridSize, row1*height/gridSize,
		(col1+1)*width/gridSize, (row1+1)*height/gridSize,
	)
	crop := capture.Crop(overlay, cell)
	if crop.Bounds().Empty() {
		return LocateResult{UsedGrid: true},
			fmt.Errorf("%w: %q grid cell crop is empty", ErrTargetNotFound, target)
	}

	secondOverlay := capture.DrawGridOverlay(crop, gridSize, gridSize)
	second, err := g.gridPick(ctx, secondOverlay, instructions, labels, options)
	if err != nil {
		return LocateResult{UsedGrid: true}, err
	}
	if second == len(labels)-1 {
		return LocateResult{UsedGrid: true},
			fmt.Errorf("%w: %q not visible in grid pass 2", ErrTargetNotFound, target)
	}
	col2, row2 := second%gridSize, second/gridSize

	fx := (float64(col1) + (float64(col2)+0.5)/gridSize) / gridSize
	fy := (float64(row1) + (float64(row2)+0.5)/gridSize) / gridSize
	return LocateResult{
		Point:     mapper.NormToScreen(fx, fy),
		FoundProb: 0,
		UsedGrid:  true,
	}, nil
}

// gridPick runs one grid choice pass over img and returns the chosen
// label index, validating the index, label, and probability length
// against the sent criteria.
func (g *Grounder) gridPick(
	ctx context.Context, img *image.RGBA, instructions string, labels []string, options []ChoiceOption,
) (int, error) {
	encoded, err := EncodeImage(img)
	if err != nil {
		return 0, err
	}
	choice, err := g.client.Choice(ctx, encoded, instructions, options)
	if err != nil {
		return 0, err
	}
	if choice.Index < 0 || choice.Index >= len(labels) {
		return 0, fmt.Errorf("%w: grid choice_index %d out of range", ErrInvalidResponse, choice.Index)
	}
	if choice.Label != labels[choice.Index] {
		return 0, fmt.Errorf("%w: grid choice_label %q does not match criteria[%d] %q",
			ErrInvalidResponse, choice.Label, choice.Index, labels[choice.Index])
	}
	if len(choice.Probs) != len(options) {
		return 0, fmt.Errorf("%w: grid choice_probs length %d, want %d",
			ErrInvalidResponse, len(choice.Probs), len(options))
	}
	return choice.Index, nil
}
