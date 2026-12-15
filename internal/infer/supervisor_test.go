package infer

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestSupervisorDefaultHealthTimeout(t *testing.T) {
	if defaultHealthTimeout < 5*time.Minute {
		t.Fatalf("defaultHealthTimeout = %v, want at least 5m for first model load", defaultHealthTimeout)
	}
	if got := NewSupervisor().healthTimeout; got != defaultHealthTimeout {
		t.Fatalf("NewSupervisor healthTimeout = %v, want %v", got, defaultHealthTimeout)
	}
}

func TestResolveBackend(t *testing.T) {
	cases := []struct {
		name      string
		requested Backend
		goos      string
		want      Backend
		wantErr   error
	}{
		{"auto darwin", BackendAuto, "darwin", BackendMlx, nil},
		{"auto windows", BackendAuto, "windows", BackendOpenVINO, nil},
		{"auto linux", BackendAuto, "linux", BackendOpenVINO, nil},
		{"auto unsupported", BackendAuto, "freebsd", "", ErrUnsupportedPlatform},
		{"auto empty goos", BackendAuto, "", "", ErrUnsupportedPlatform},
		{"explicit mlx", BackendMlx, "windows", BackendMlx, nil},
		{"explicit openvino", BackendOpenVINO, "linux", BackendOpenVINO, nil},
		{"explicit llama", BackendLlama, "darwin", BackendLlama, nil},
		{"invalid backend", Backend("cuda"), "linux", "", ErrInvalidBackend},
		{"empty backend", Backend(""), "linux", "", ErrInvalidBackend},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ResolveBackend(tc.requested, tc.goos)
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("ResolveBackend error = %v, want %v", err, tc.wantErr)
				}
				return
			}
			if err != nil || got != tc.want {
				t.Fatalf("ResolveBackend = %q, %v; want %q, nil", got, err, tc.want)
			}
		})
	}
}

func argsEqual(got, want []string) bool {
	return slices.Equal(got, want)
}

func TestSpecsForBackendMLX(t *testing.T) {
	repoRoot := "/repo"
	specs, err := SpecsForBackend(BackendMlx, Options{Root: repoRoot})
	if err != nil {
		t.Fatalf("SpecsForBackend: %v", err)
	}
	if len(specs) != 1 {
		t.Fatalf("specs = %d, want 1", len(specs))
	}
	spec := specs[0]
	wantArgs := []string{"run", "python", "server.py", "--host", "127.0.0.1", "--port", "8080"}
	if spec.Name != "mlx" || spec.Command != "uv" || !argsEqual(spec.Args, wantArgs) {
		t.Fatalf("spec = %+v, want uv %v", spec, wantArgs)
	}
	if spec.Dir != filepath.Join(repoRoot, "sidecars", "mlx") {
		t.Fatalf("dir = %q, want sidecars/mlx under root", spec.Dir)
	}
	if spec.PlannerURL != "http://127.0.0.1:8080" || spec.SystemOneURL != spec.PlannerURL {
		t.Fatalf("urls = %q/%q, want both http://127.0.0.1:8080", spec.PlannerURL, spec.SystemOneURL)
	}
}

func TestSpecsForBackendOpenVINO(t *testing.T) {
	repoRoot := "/repo"
	specs, err := SpecsForBackend(BackendOpenVINO, Options{Root: repoRoot, NativePort: 9090})
	if err != nil {
		t.Fatalf("SpecsForBackend: %v", err)
	}
	if len(specs) != 1 {
		t.Fatalf("specs = %d, want 1", len(specs))
	}
	spec := specs[0]
	wantArgs := []string{"run", "python", "server.py", "--host", "127.0.0.1", "--port", "9090"}
	if spec.Command != "uv" || !argsEqual(spec.Args, wantArgs) {
		t.Fatalf("spec args = %v, want %v (no device flag)", spec.Args, wantArgs)
	}
	if spec.Dir != filepath.Join(repoRoot, "sidecars", "openvino_onnx") {
		t.Fatalf("dir = %q, want sidecars/openvino_onnx under root", spec.Dir)
	}

	specs, err = SpecsForBackend(BackendOpenVINO, Options{Root: repoRoot, Device: "GPU"})
	if err != nil {
		t.Fatalf("SpecsForBackend with device: %v", err)
	}
	args := specs[0].Args
	found := false
	for i := range args {
		if args[i] == "--device" && i+1 < len(args) && args[i+1] == "GPU" {
			found = true
		}
	}
	if !found || len(args) != 9 {
		t.Fatalf("device args = %v, want --device GPU appended", args)
	}
}

func TestSpecsForBackendLlama(t *testing.T) {
	opts := Options{Root: "/repo", PlannerModel: "/models/planner.gguf", DeciderModel: "/models/decider.gguf"}
	specs, err := SpecsForBackend(BackendLlama, opts)
	if err != nil {
		t.Fatalf("SpecsForBackend: %v", err)
	}
	if len(specs) != 2 {
		t.Fatalf("specs = %d, want 2", len(specs))
	}
	planner, decider := specs[0], specs[1]
	if planner.Name != "planner" || planner.Command != "llama-server" {
		t.Fatalf("planner spec = %+v", planner)
	}
	wantPlanner := []string{"-m", "/models/planner.gguf", "--host", "127.0.0.1", "--port", "8081"}
	if !argsEqual(planner.Args, wantPlanner) {
		t.Fatalf("planner args = %v, want %v", planner.Args, wantPlanner)
	}
	if planner.PlannerURL != "http://127.0.0.1:8081" || planner.SystemOneURL != "" {
		t.Fatalf("planner urls = %q/%q", planner.PlannerURL, planner.SystemOneURL)
	}
	wantDecider := []string{"-m", "/models/decider.gguf", "-b", "8192", "-ub", "8192", "--host", "127.0.0.1", "--port", "8082"}
	if !argsEqual(decider.Args, wantDecider) {
		t.Fatalf("decider args = %v, want %v", decider.Args, wantDecider)
	}
	if decider.SystemOneURL != "http://127.0.0.1:8082" || decider.PlannerURL != "" {
		t.Fatalf("decider urls = %q/%q", decider.PlannerURL, decider.SystemOneURL)
	}

	for name, missing := range map[string]Options{
		"missing planner": {DeciderModel: "d.gguf"},
		"missing decider": {PlannerModel: "p.gguf"},
		"missing both":    {},
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := SpecsForBackend(BackendLlama, missing); !errors.Is(err, ErrMissingModelPath) {
				t.Fatalf("error = %v, want ErrMissingModelPath", err)
			}
		})
	}
}

func TestSpecsForBackendInvalid(t *testing.T) {
	if _, err := SpecsForBackend(BackendAuto, Options{}); !errors.Is(err, ErrInvalidBackend) {
		t.Fatalf("auto error = %v, want ErrInvalidBackend", err)
	}
	if _, err := SpecsForBackend(Backend("bogus"), Options{}); !errors.Is(err, ErrInvalidBackend) {
		t.Fatalf("bogus error = %v, want ErrInvalidBackend", err)
	}
}

// healthServer serves /health with a status sequence; the last
// status repeats.
func healthServer(t *testing.T, statuses ...string) *httptest.Server {
	t.Helper()
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" {
			t.Errorf("health path = %s, want /health", r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
			return
		}
		call := int(calls.Add(1))
		status := statuses[len(statuses)-1]
		if call <= len(statuses) {
			status = statuses[call-1]
		}
		w.Header().Set("Content-Type", "application/json")
		if _, err := fmt.Fprintf(w,
			`{"status":%q,"backend":"mlx","sidecar_version":"1.2.3",`+
				`"models_loaded":["m1"],"supports_box":true,"systemone_kinds":["noul","box"]}`, status); err != nil {
			t.Errorf("write health body: %v", err)
		}
	}))
	t.Cleanup(server.Close)
	return server
}

func TestHealthAndWaitHealthy(t *testing.T) {
	server := healthServer(t, "loading", "loading", "ok")
	supervisor := NewSupervisor(WithSupervisorPollInterval(time.Millisecond))
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	health, err := supervisor.WaitHealthy(ctx, server.URL+"/", time.Millisecond)
	if err != nil {
		t.Fatalf("WaitHealthy: %v", err)
	}
	if health.Status != "ok" || health.Backend != "mlx" || health.SidecarVersion != "1.2.3" {
		t.Fatalf("health = %+v, want parsed ok payload", health)
	}
	if !health.SupportsBox || len(health.ModelsLoaded) != 1 || len(health.SystemOneKinds) != 2 {
		t.Fatalf("health fields = %+v", health)
	}

	loading := healthServer(t, "loading")
	ctx2, cancel2 := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel2()
	last, err := supervisor.WaitHealthy(ctx2, loading.URL, time.Millisecond)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("timeout error = %v, want context.DeadlineExceeded wrapped", err)
	}
	if last.Status != "loading" {
		t.Fatalf("last health = %+v, want loading retained", last)
	}
}

type fakeRecorder struct {
	mu      sync.Mutex
	started []string
	killed  []string
}

func (rec *fakeRecorder) snapshot() (started, killed []string) {
	rec.mu.Lock()
	defer rec.mu.Unlock()
	return append([]string(nil), rec.started...), append([]string(nil), rec.killed...)
}

type fakeProcess struct {
	name string
	rec  *fakeRecorder
}

func (p *fakeProcess) Kill() error {
	p.rec.mu.Lock()
	defer p.rec.mu.Unlock()
	p.rec.killed = append(p.rec.killed, p.name)
	return nil
}

func (p *fakeProcess) Wait() error { return nil }

func testSupervisor(rec *fakeRecorder, failOn string, failErr error) *Supervisor {
	supervisor := NewSupervisor(
		WithSupervisorPollInterval(time.Millisecond),
		WithSupervisorHealthTimeout(2*time.Second),
	)
	supervisor.startProcess = func(_ context.Context, spec ProcessSpec) (processHandle, error) {
		if spec.Name == failOn {
			return nil, failErr
		}
		rec.mu.Lock()
		rec.started = append(rec.started, spec.Name)
		rec.mu.Unlock()
		return &fakeProcess{name: spec.Name, rec: rec}, nil
	}
	return supervisor
}

func TestSupervisorStartStopLifecycle(t *testing.T) {
	server := healthServer(t, "ok")
	rec := &fakeRecorder{}
	supervisor := testSupervisor(rec, "", nil)
	specs := []ProcessSpec{
		{Name: "first", Command: "fake", PlannerURL: server.URL, SystemOneURL: server.URL},
		{Name: "second", Command: "fake", PlannerURL: server.URL},
	}
	if err := supervisor.Start(context.Background(), specs); err != nil {
		t.Fatalf("Start: %v", err)
	}
	started, killed := rec.snapshot()
	if !slices.Equal(started, []string{"first", "second"}) {
		t.Fatalf("started = %v, want in order [first second]", started)
	}
	if len(killed) != 0 {
		t.Fatalf("killed before Stop = %v, want none", killed)
	}
	if err := supervisor.Stop(); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	_, killed = rec.snapshot()
	if !slices.Equal(killed, []string{"first", "second"}) {
		t.Fatalf("killed = %v, want both killed", killed)
	}
	if err := supervisor.Stop(); err != nil {
		t.Fatalf("second Stop (idempotent): %v", err)
	}
	_, killed = rec.snapshot()
	if len(killed) != 2 {
		t.Fatalf("killed after idempotent Stop = %v, want still 2", killed)
	}
}

func TestSupervisorHealthFailureCleansUp(t *testing.T) {
	server := healthServer(t, "loading")
	rec := &fakeRecorder{}
	supervisor := testSupervisor(rec, "", nil)
	supervisor.healthTimeout = 30 * time.Millisecond
	specs := []ProcessSpec{
		{Name: "first", Command: "fake", PlannerURL: server.URL},
		{Name: "second", Command: "fake", PlannerURL: server.URL},
	}
	err := supervisor.Start(context.Background(), specs)
	if err == nil {
		t.Fatal("Start with never-healthy sidecar succeeded")
	}
	started, killed := rec.snapshot()
	if !slices.Equal(started, []string{"first", "second"}) {
		t.Fatalf("started = %v, want both started before health gate", started)
	}
	if !slices.Equal(killed, []string{"first", "second"}) {
		t.Fatalf("killed = %v, want cleanup of both started processes", killed)
	}
	if err := supervisor.Stop(); err != nil {
		t.Fatalf("Stop after failed Start: %v", err)
	}
	_, killed = rec.snapshot()
	if len(killed) != 2 {
		t.Fatalf("killed after Stop = %v, want no double kill", killed)
	}
}

func TestSupervisorStartFailureCleansUp(t *testing.T) {
	server := healthServer(t, "ok")
	rec := &fakeRecorder{}
	boom := errors.New("boom")
	supervisor := testSupervisor(rec, "second", boom)
	specs := []ProcessSpec{
		{Name: "first", Command: "fake", PlannerURL: server.URL},
		{Name: "second", Command: "fake", PlannerURL: server.URL},
	}
	err := supervisor.Start(context.Background(), specs)
	if !errors.Is(err, boom) {
		t.Fatalf("Start error = %v, want wrapped boom", err)
	}
	started, killed := rec.snapshot()
	if !slices.Equal(started, []string{"first"}) || !slices.Equal(killed, []string{"first"}) {
		t.Fatalf("started=%v killed=%v, want first cleaned up", started, killed)
	}
	if !strings.Contains(err.Error(), "second") {
		t.Fatalf("error %q does not name failing process", err)
	}
}
