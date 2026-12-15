package infer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Backend names a sidecar serving backend.
type Backend string

// Backends understood by ResolveBackend and SpecsForBackend.
const (
	// BackendAuto selects a backend from the operating system.
	BackendAuto Backend = "auto"
	// BackendMlx selects the darwin MLX sidecar.
	BackendMlx Backend = "mlx"
	// BackendOpenVINO selects the windows/linux OpenVINO sidecar.
	BackendOpenVINO Backend = "openvino"
	// BackendLlama selects dual llama-server processes.
	BackendLlama Backend = "llama"
)

// defaultHost is the loopback host used when Options.Host is empty.
const defaultHost = "127.0.0.1"

// healthPath is the sidecar health endpoint path.
const healthPath = "/health"

// hostFlag and portFlag are the --host/--port argument names shared
// by the sidecar launch commands.
const (
	hostFlag = "--host"
	portFlag = "--port"
)

// defaultPollInterval bounds health polling waits when no interval
// is supplied to WaitHealthy.
const defaultPollInterval = 200 * time.Millisecond

// defaultHealthTimeout bounds one URL wait during Supervisor.Start
// when no timeout option is supplied. It is generous because a
// sidecar may still be downloading or loading its models while it
// reports health status "loading".
const defaultHealthTimeout = 5 * time.Minute

// ResolveBackend maps a requested backend to a concrete backend.
// BackendAuto resolves darwin to MLX and windows or linux to
// OpenVINO; any other operating system is unsupported. Explicit
// backend values are validated and returned unchanged.
func ResolveBackend(requested Backend, goos string) (Backend, error) {
	switch requested {
	case BackendAuto:
		switch goos {
		case "darwin":
			return BackendMlx, nil
		case "windows", "linux":
			return BackendOpenVINO, nil
		default:
			return "", fmt.Errorf("%w: %q", ErrUnsupportedPlatform, goos)
		}
	case BackendMlx, BackendOpenVINO, BackendLlama:
		return requested, nil
	default:
		return "", fmt.Errorf("%w: %q", ErrInvalidBackend, string(requested))
	}
}

// ProcessSpec describes one sidecar process to launch.
type ProcessSpec struct {
	// Name identifies the process in errors and logs.
	Name string
	// Command is the executable to run.
	Command string
	// Args are the command arguments.
	Args []string
	// Dir is the working directory; empty inherits the caller cwd.
	Dir string
	// Env holds extra environment entries appended to os.Environ.
	Env []string
	// PlannerURL is the planner endpoint base URL, when served.
	PlannerURL string
	// SystemOneURL is the systemone endpoint base URL, when served.
	SystemOneURL string
}

// Options configures SpecsForBackend. Zero ports and an empty Host
// take the defaults 8080 (systemone), 8081 (planner), 8082
// (decider), and 127.0.0.1. Root is the repository root containing
// the sidecars directory and may be empty for relative paths.
type Options struct {
	// Root is the repository root containing sidecars/.
	Root string
	// Host is the loopback interface to bind and dial.
	Host string
	// NativePort is the MLX/OpenVINO sidecar port.
	NativePort int
	// PlannerPort is the llama planner port.
	PlannerPort int
	// DeciderPort is the llama decider port.
	DeciderPort int
	// Device is the optional OpenVINO device flag value.
	Device string
	// PlannerModel is the required llama planner model path.
	PlannerModel string
	// DeciderModel is the required llama decider model path.
	DeciderModel string
}

// resolvedOptions returns Options with defaults applied.
func (o Options) resolvedOptions() (Options, error) {
	out := o
	if out.Host == "" {
		out.Host = defaultHost
	}
	if out.NativePort == 0 {
		out.NativePort = 8080
	}
	if out.PlannerPort == 0 {
		out.PlannerPort = 8081
	}
	if out.DeciderPort == 0 {
		out.DeciderPort = 8082
	}
	for name, port := range map[string]int{
		"NativePort": out.NativePort, "PlannerPort": out.PlannerPort, "DeciderPort": out.DeciderPort,
	} {
		if port < 1 || port > 65535 {
			return Options{}, fmt.Errorf("%w: %s %d outside [1,65535]", ErrInvalidOption, name, port)
		}
	}
	return out, nil
}

// baseURLForPort builds a loopback base URL for host and port.
func baseURLForPort(host string, port int) string {
	return "http://" + host + ":" + strconv.Itoa(port)
}

// SpecsForBackend builds the process specifications for a concrete
// backend. MLX and OpenVINO produce one uv-run Python sidecar each;
// llama produces planner and decider llama-server processes and
// requires both model paths.
func SpecsForBackend(backend Backend, opts Options) ([]ProcessSpec, error) {
	resolved, err := opts.resolvedOptions()
	if err != nil {
		return nil, err
	}
	switch backend {
	case BackendMlx:
		return mlxSpecs(resolved), nil
	case BackendOpenVINO:
		return openVINOSpecs(resolved), nil
	case BackendLlama:
		return llamaSpecs(resolved)
	case BackendAuto:
		return nil, fmt.Errorf("%w: %q", ErrInvalidBackend, string(backend))
	default:
		return nil, fmt.Errorf("%w: %q", ErrInvalidBackend, string(backend))
	}
}

// mlxSpecs builds the single MLX sidecar process spec.
func mlxSpecs(opts Options) []ProcessSpec {
	url := baseURLForPort(opts.Host, opts.NativePort)
	return []ProcessSpec{{
		Name:         "mlx",
		Command:      "uv",
		Args:         []string{"run", "python", "server.py", hostFlag, opts.Host, portFlag, strconv.Itoa(opts.NativePort)},
		Dir:          filepath.Join(opts.Root, "sidecars", "mlx"),
		PlannerURL:   url,
		SystemOneURL: url,
	}}
}

// openVINOSpecs builds the single OpenVINO sidecar process spec.
func openVINOSpecs(opts Options) []ProcessSpec {
	url := baseURLForPort(opts.Host, opts.NativePort)
	args := []string{"run", "python", "server.py", hostFlag, opts.Host, portFlag, strconv.Itoa(opts.NativePort)}
	if opts.Device != "" {
		args = append(args, "--device", opts.Device)
	}
	return []ProcessSpec{{
		Name:         "openvino",
		Command:      "uv",
		Args:         args,
		Dir:          filepath.Join(opts.Root, "sidecars", "openvino_onnx"),
		PlannerURL:   url,
		SystemOneURL: url,
	}}
}

// llamaSpecs builds the planner and decider llama-server specs.
func llamaSpecs(opts Options) ([]ProcessSpec, error) {
	if opts.PlannerModel == "" {
		return nil, fmt.Errorf("%w: planner model", ErrMissingModelPath)
	}
	if opts.DeciderModel == "" {
		return nil, fmt.Errorf("%w: decider model", ErrMissingModelPath)
	}
	plannerSpec := ProcessSpec{
		Name:       "planner",
		Command:    "llama-server",
		Args:       []string{"-m", opts.PlannerModel, hostFlag, opts.Host, portFlag, strconv.Itoa(opts.PlannerPort)},
		Dir:        opts.Root,
		PlannerURL: baseURLForPort(opts.Host, opts.PlannerPort),
	}
	deciderSpec := ProcessSpec{
		Name:    "decider",
		Command: "llama-server",
		Args: []string{
			"-m", opts.DeciderModel, "-b", "8192", "-ub", "8192",
			hostFlag, opts.Host, portFlag, strconv.Itoa(opts.DeciderPort),
		},
		Dir:          opts.Root,
		SystemOneURL: baseURLForPort(opts.Host, opts.DeciderPort),
	}
	return []ProcessSpec{plannerSpec, deciderSpec}, nil
}

// processHandle is a started sidecar process.
type processHandle interface {
	// Kill terminates the process.
	Kill() error
	// Wait waits for the process to exit. Exit errors from killed
	// processes are not reported.
	Wait() error
}

// execProcess adapts an *exec.Cmd to processHandle.
type execProcess struct {
	cmd *exec.Cmd
	// pgid is the child process group when the platform starts
	// each child in its own group (unix); zero disables group kill.
	pgid int
}

// Kill terminates the process when it is still running. A process
// group is killed as a whole so grandchildren launched through a
// wrapper such as `uv run` do not outlive Stop.
func (p *execProcess) Kill() error {
	if p == nil || p.cmd == nil || p.cmd.Process == nil {
		return nil
	}
	if p.cmd.ProcessState != nil {
		return nil
	}
	if p.pgid > 0 {
		if err := killProcessGroup(p.pgid); err != nil {
			return fmt.Errorf("supervisor: kill process group: %w", err)
		}
		return nil
	}
	if err := p.cmd.Process.Kill(); err != nil {
		if errors.Is(err, os.ErrProcessDone) {
			return nil
		}
		return fmt.Errorf("supervisor: kill process: %w", err)
	}
	return nil
}

// Wait waits for exit, treating a non-zero exit status (for example
// from a Kill) as a clean stop rather than an error.
func (p *execProcess) Wait() error {
	if p == nil || p.cmd == nil {
		return nil
	}
	err := p.cmd.Wait()
	if err == nil {
		return nil
	}
	var exitErr *exec.ExitError
	if errors.As(err, &exitErr) {
		return nil
	}
	return fmt.Errorf("supervisor: wait process: %w", err)
}

// Supervisor launches sidecar processes and gates startup on their
// health endpoints. The zero value is not usable; construct with
// NewSupervisor. All methods are safe for concurrent use.
type Supervisor struct {
	mu            sync.Mutex
	startProcess  func(ctx context.Context, spec ProcessSpec) (processHandle, error)
	pollInterval  time.Duration
	healthTimeout time.Duration
	httpClient    *http.Client
	processes     []processHandle
}

// SupervisorOption configures a Supervisor.
type SupervisorOption func(*Supervisor)

// WithSupervisorPollInterval sets the health polling interval used
// by WaitHealthy when its interval argument is not positive.
// Non-positive values are ignored.
func WithSupervisorPollInterval(interval time.Duration) SupervisorOption {
	return func(s *Supervisor) {
		if interval > 0 {
			s.pollInterval = interval
		}
	}
}

// WithSupervisorHealthTimeout sets the per-URL health wait bound
// applied by Start. A non-positive value disables the extra bound
// and leaves only the caller's context in force. Negative values
// are ignored.
func WithSupervisorHealthTimeout(timeout time.Duration) SupervisorOption {
	return func(s *Supervisor) {
		if timeout >= 0 {
			s.healthTimeout = timeout
		}
	}
}

// WithSupervisorHTTPClient uses client for health requests.
func WithSupervisorHTTPClient(client *http.Client) SupervisorOption {
	return func(s *Supervisor) {
		if client != nil {
			s.httpClient = client
		}
	}
}

// NewSupervisor returns a Supervisor that launches processes with
// os/exec. The default poll interval is 200ms and the default
// per-URL health timeout during Start is 5m.
func NewSupervisor(opts ...SupervisorOption) *Supervisor {
	supervisor := &Supervisor{
		startProcess:  defaultStartProcess,
		pollInterval:  defaultPollInterval,
		healthTimeout: defaultHealthTimeout,
	}
	for _, opt := range opts {
		opt(supervisor)
	}
	return supervisor
}

// defaultStartProcess launches spec with os/exec bound to ctx:
// cancelling ctx kills the process. Spec.Env entries are appended
// to the inherited environment.
func defaultStartProcess(ctx context.Context, spec ProcessSpec) (processHandle, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	//nolint:gosec // launching the caller-supplied ProcessSpec is the supervisor's purpose.
	cmd := exec.CommandContext(ctx, spec.Command, spec.Args...)
	cmd.Dir = spec.Dir
	cmd.SysProcAttr = newProcessGroupAttr()
	if len(spec.Env) > 0 {
		cmd.Env = append(os.Environ(), spec.Env...)
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("supervisor: start %s: %w", spec.Name, err)
	}
	pgid := 0
	if cmd.SysProcAttr != nil && cmd.Process != nil {
		pgid = cmd.Process.Pid
	}
	return &execProcess{cmd: cmd, pgid: pgid}, nil
}

// Health fetches GET /health from baseURL, which may or may not
// carry a trailing slash.
func (s *Supervisor) Health(ctx context.Context, baseURL string) (Health, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	trimmed := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if trimmed == "" {
		return Health{}, fmt.Errorf("%w: health base URL is empty", ErrInvalidOption)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, trimmed+healthPath, http.NoBody)
	if err != nil {
		return Health{}, fmt.Errorf("%w: build health request: %w", ErrInvalidOption, err)
	}
	client := s.httpClientOrDefault()
	resp, err := client.Do(req)
	if err != nil {
		return Health{}, fmt.Errorf("supervisor: health request: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	if err != nil {
		return Health{}, fmt.Errorf("supervisor: health response read: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return Health{}, fmt.Errorf("%w: health status %d", ErrInvalidResponse, resp.StatusCode)
	}
	var health Health
	if err := json.Unmarshal(body, &health); err != nil {
		return Health{}, fmt.Errorf("%w: decode health response: %w", ErrInvalidResponse, err)
	}
	return health, nil
}

// httpClientOrDefault returns the configured client or a default.
func (s *Supervisor) httpClientOrDefault() *http.Client {
	if s != nil && s.httpClient != nil {
		return s.httpClient
	}
	return http.DefaultClient
}

// WaitHealthy polls /health until the sidecar reports status "ok".
// A non-positive interval falls back to the supervisor poll
// interval. On context expiry it returns the last health value seen
// (zero when none) with the context error wrapped.
func (s *Supervisor) WaitHealthy(ctx context.Context, baseURL string, interval time.Duration) (Health, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if interval <= 0 {
		interval = s.pollIntervalOrDefault()
	}
	var lastHealth Health
	var lastErr error
	for {
		health, err := s.Health(ctx, baseURL)
		if err == nil {
			lastHealth = health
			lastErr = nil
			if health.Status == "ok" {
				return health, nil
			}
		} else {
			lastErr = err
		}
		timer := time.NewTimer(interval)
		select {
		case <-ctx.Done():
			timer.Stop()
			if lastErr != nil {
				return lastHealth, fmt.Errorf("%w: %w", lastErr, ctx.Err())
			}
			return lastHealth, fmt.Errorf("supervisor: wait healthy %s: %w", baseURL, ctx.Err())
		case <-timer.C:
		}
	}
}

// pollIntervalOrDefault returns the configured interval or the
// default.
func (s *Supervisor) pollIntervalOrDefault() time.Duration {
	if s != nil && s.pollInterval > 0 {
		return s.pollInterval
	}
	return defaultPollInterval
}

// Start launches each spec in order, then waits for every unique
// planner and systemone URL to report healthy. On any failure,
// already-started processes are killed and the error is returned
// wrapped. Calling Start twice without Stop is an error.
func (s *Supervisor) Start(ctx context.Context, specs []ProcessSpec) error {
	if s == nil {
		return fmt.Errorf("%w: supervisor", ErrNilClient)
	}
	if ctx == nil {
		ctx = context.Background()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.processes) > 0 {
		return fmt.Errorf("%w: supervisor already started", ErrInvalidOption)
	}
	startFn := s.startProcess
	if startFn == nil {
		startFn = defaultStartProcess
	}
	var handles []processHandle
	for i := range specs {
		spec := specs[i]
		handle, err := startFn(ctx, spec)
		if err != nil {
			cleanupErr := killHandles(handles)
			if cleanupErr != nil {
				return errors.Join(fmt.Errorf("supervisor: start %s: %w", spec.Name, err), cleanupErr)
			}
			return fmt.Errorf("supervisor: start %s: %w", spec.Name, err)
		}
		handles = append(handles, handle)
	}
	s.processes = handles
	for _, url := range uniqueSpecURLs(specs) {
		waitCtx := ctx
		var cancel context.CancelFunc
		if s.healthTimeout > 0 {
			waitCtx, cancel = context.WithTimeout(ctx, s.healthTimeout)
		}
		_, err := s.WaitHealthy(waitCtx, url, s.pollIntervalOrDefault())
		if cancel != nil {
			cancel()
		}
		if err != nil {
			cleanupErr := s.killStartedLocked()
			if cleanupErr != nil {
				return errors.Join(fmt.Errorf("supervisor: wait healthy %s: %w", url, err), cleanupErr)
			}
			return fmt.Errorf("supervisor: wait healthy %s: %w", url, err)
		}
	}
	return nil
}

// Stop kills every started process. It is idempotent: stopping a
// supervisor with nothing running returns nil.
func (s *Supervisor) Stop() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.killStartedLocked()
}

// killStartedLocked kills and clears the started processes. The
// caller must hold s.mu.
func (s *Supervisor) killStartedLocked() error {
	handles := s.processes
	s.processes = nil
	return killHandles(handles)
}

// killHandles kills and waits each handle, joining failures.
func killHandles(handles []processHandle) error {
	var errs []error
	for _, handle := range handles {
		if handle == nil {
			continue
		}
		if err := handle.Kill(); err != nil {
			errs = append(errs, err)
		}
		if err := handle.Wait(); err != nil {
			errs = append(errs, err)
		}
	}
	if len(errs) == 0 {
		return nil
	}
	return errors.Join(errs...)
}

// uniqueSpecURLs returns each non-empty planner and systemone URL
// once, in first-seen order.
func uniqueSpecURLs(specs []ProcessSpec) []string {
	seen := make(map[string]bool)
	var urls []string
	for i := range specs {
		for _, url := range []string{specs[i].PlannerURL, specs[i].SystemOneURL} {
			if url == "" || seen[url] {
				continue
			}
			seen[url] = true
			urls = append(urls, url)
		}
	}
	return urls
}
