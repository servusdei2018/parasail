package infer

import (
	"context"
	"image"
	"image/color"
	"math"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/servusdei2018/parasail/internal/capture"
)

// TestLiveMLXSupervisor drives the real MLX sidecar through the Go
// clients. It is skipped unless PARASAIL_LIVE_MLX=1 because it
// launches Python and loads both models; a first run may download
// them, which can take minutes, so the health budget is generous.
func TestLiveMLXSupervisor(t *testing.T) {
	if os.Getenv("PARASAIL_LIVE_MLX") != "1" {
		t.Skip("set PARASAIL_LIVE_MLX=1 to run the live MLX test")
	}
	if _, err := exec.LookPath("uv"); err != nil {
		t.Skip("uv is not on PATH")
	}
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("runtime.Caller failed")
	}
	repoRoot := filepath.Join(filepath.Dir(file), "..", "..")

	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen for free port: %v", err)
	}
	tcpAddr, ok := listener.Addr().(*net.TCPAddr)
	if !ok {
		_ = listener.Close()
		t.Fatalf("listener address = %T, want *net.TCPAddr", listener.Addr())
	}
	port := tcpAddr.Port
	_ = listener.Close()

	specs, err := SpecsForBackend(BackendMlx, Options{Root: repoRoot, NativePort: port})
	if err != nil {
		t.Fatalf("SpecsForBackend: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	supervisor := NewSupervisor(WithSupervisorHealthTimeout(10 * time.Minute))
	defer func() {
		if stopErr := supervisor.Stop(); stopErr != nil {
			t.Errorf("Stop: %v", stopErr)
		}
	}()
	if startErr := supervisor.Start(ctx, specs); startErr != nil {
		t.Fatalf("Start MLX sidecar: %v", startErr)
	}
	baseURL := specs[0].PlannerURL

	planner, err := NewPlannerClient(baseURL, WithPlannerTimeout(2*time.Minute))
	if err != nil {
		t.Fatalf("NewPlannerClient: %v", err)
	}
	planCtx, planCancel := context.WithTimeout(ctx, 2*time.Minute)
	result, err := planner.PlanValidated(planCtx, []Message{
		TextMessage("system", "Reply with exactly one JSON action object matching the action grammar and no other text."),
		TextMessage("user", "Click the blue Export button."),
	}, 2)
	planCancel()
	if err != nil {
		t.Fatalf("PlanValidated: %v (raw: %s)", err, result.RawContent)
	}
	if result.Action == nil || result.Action.Action != ActionClick {
		t.Fatalf("action = %+v, want click (raw: %s)", result.Action, result.RawContent)
	}
	if result.Action.Target == nil || !strings.Contains(strings.ToLower(*result.Action.Target), "export") {
		t.Fatalf("click target = %v, want it to mention Export (raw: %s)", result.Action.Target, result.RawContent)
	}

	frame := syntheticExportFrame()
	encoded, err := EncodeImage(frame.Image)
	if err != nil {
		t.Fatalf("EncodeImage: %v", err)
	}
	systemOne, err := NewSystemOneClient(baseURL, WithSystemOneTimeout(2*time.Minute))
	if err != nil {
		t.Fatalf("NewSystemOneClient: %v", err)
	}

	boxCtx, boxCancel := context.WithTimeout(ctx, 2*time.Minute)
	boxResult, err := systemOne.Box(boxCtx, encoded, "Where is the blue rectangle?")
	boxCancel()
	if err != nil {
		t.Fatalf("Box: %v", err)
	}
	if !boxResult.Found || boxResult.Box == nil {
		t.Fatalf("box = %+v, want found box", boxResult)
	}
	wantBox := Box{Left: 0.60, Top: 0.50, Right: 0.85, Bottom: 380.0 / 600.0}
	assertBoxNear(t, *boxResult.Box, wantBox, 0.05)

	noulCtx, noulCancel := context.WithTimeout(ctx, 2*time.Minute)
	prob, err := systemOne.Noul(noulCtx, encoded, "Is a blue rectangle visible?")
	noulCancel()
	if err != nil {
		t.Fatalf("Noul: %v", err)
	}
	if prob <= 0.8 {
		t.Fatalf("noul prob = %v, want > 0.8", prob)
	}

	grounder, err := NewGrounder(systemOne)
	if err != nil {
		t.Fatalf("NewGrounder: %v", err)
	}
	locateCtx, locateCancel := context.WithTimeout(ctx, 2*time.Minute)
	located, err := grounder.Locate(locateCtx, frame, "Where is the blue rectangle?")
	locateCancel()
	if err != nil {
		t.Fatalf("Locate: %v", err)
	}
	mapper := capture.NewCoordMapper(frame.Bounds)
	wantPoint := mapper.NormToScreen((wantBox.Left+wantBox.Right)/2, (wantBox.Top+wantBox.Bottom)/2)
	if dist := math.Hypot(float64(located.Point.X-wantPoint.X), float64(located.Point.Y-wantPoint.Y)); dist > 0.05*800 {
		t.Fatalf("located point = %v, want within 0.05 of %v (dist %v)", located.Point, wantPoint, dist)
	}
}

// syntheticExportFrame builds an 800x600 frame with a blue Export
// rectangle at x in [480,680], y in [300,380]. Bounds use a negative
// origin so CoordMapper paths are exercised with offset coordinates.
func syntheticExportFrame() capture.Frame {
	img := image.NewRGBA(image.Rect(0, 0, 800, 600))
	background := color.RGBA{R: 245, G: 245, B: 245, A: 255}
	blue := color.RGBA{R: 30, G: 90, B: 220, A: 255}
	for y := range 600 {
		for x := range 800 {
			img.Set(x, y, background)
		}
	}
	for y := 300; y < 380; y++ {
		for x := 480; x < 680; x++ {
			img.Set(x, y, blue)
		}
	}
	return capture.Frame{
		Image:  img,
		Bounds: image.Rect(-400, -200, 400, 400),
	}
}

func assertBoxNear(t *testing.T, got, want Box, tolerance float64) {
	t.Helper()
	edges := []struct {
		name string
		got  float64
		want float64
	}{
		{"left", got.Left, want.Left},
		{"top", got.Top, want.Top},
		{"right", got.Right, want.Right},
		{"bottom", got.Bottom, want.Bottom},
	}
	for _, edge := range edges {
		if math.Abs(edge.got-edge.want) > tolerance {
			t.Errorf("box %s = %v, want %v within %v (box %+v)", edge.name, edge.got, edge.want, tolerance, got)
		}
	}
}
