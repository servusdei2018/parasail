package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/url"
	"runtime"
	"strconv"
	"strings"

	"github.com/servusdei2018/parasail/internal/infer"
)

// maybeStartSupervisor starts spawned sidecars when requested.
func maybeStartSupervisor(
	ctx context.Context, opts options, stderr io.Writer,
) (supervisor *infer.Supervisor, code int) {
	if !opts.spawn {
		return nil, 0
	}
	supervisor, err := startSupervisor(ctx, opts)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "parasail: %v\n", err)
		if errors.Is(err, errUsage) {
			return nil, 2
		}
		return nil, 1
	}
	return supervisor, 0
}

// stopSupervisor stops spawned sidecars, reporting any failure.
func stopSupervisor(supervisor *infer.Supervisor, stderr io.Writer) {
	if stopErr := supervisor.Stop(); stopErr != nil {
		_, _ = fmt.Fprintf(stderr, "parasail: stop sidecars: %v\n", stopErr)
	}
}

// startSupervisor launches sidecars for the resolved backend.
func startSupervisor(ctx context.Context, opts options) (*infer.Supervisor, error) {
	backend, err := infer.ResolveBackend(infer.Backend(opts.backend), runtime.GOOS)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", errUsage, err)
	}
	specs, err := supervisorSpecs(backend, opts)
	if err != nil {
		return nil, err
	}
	supervisor := infer.NewSupervisor()
	if err := supervisor.Start(ctx, specs); err != nil {
		return nil, fmt.Errorf("start sidecars: %w", err)
	}
	return supervisor, nil
}

// supervisorSpecs derives spawned sidecar specs from the URLs.
func supervisorSpecs(backend infer.Backend, opts options) ([]infer.ProcessSpec, error) {
	plannerHost, plannerPort, err := urlHostPort(opts.plannerURL)
	if err != nil {
		return nil, err
	}
	systemOneHost, systemOnePort, err := urlHostPort(opts.systemOneURL)
	if err != nil {
		return nil, err
	}
	if systemOneHost != plannerHost {
		return nil, fmt.Errorf("%w: planner and systemone hosts differ when spawning", errUsage)
	}
	if backend == infer.BackendLlama {
		specs, specErr := infer.SpecsForBackend(backend, infer.Options{
			Root: opts.root, Host: plannerHost,
			PlannerPort: plannerPort, DeciderPort: systemOnePort,
			Device: opts.device, PlannerModel: opts.plannerModel, DeciderModel: opts.deciderModel,
		})
		if specErr != nil {
			return nil, fmt.Errorf("%w: %w", errUsage, specErr)
		}
		return specs, nil
	}
	if normalizeURL(opts.plannerURL) != normalizeURL(opts.systemOneURL) {
		return nil, fmt.Errorf("%w: native backend needs matching planner and systemone URLs", errUsage)
	}
	specs, specErr := infer.SpecsForBackend(backend, infer.Options{
		Root: opts.root, Host: plannerHost, NativePort: plannerPort, Device: opts.device,
	})
	if specErr != nil {
		return nil, fmt.Errorf("%w: %w", errUsage, specErr)
	}
	return specs, nil
}

// urlHostPort extracts the host and port from a base URL.
func urlHostPort(value string) (host string, port int, err error) {
	parsed, err := url.Parse(value)
	if err != nil || parsed.Host == "" {
		return "", 0, fmt.Errorf("%w: invalid URL %q", errUsage, value)
	}
	portText := parsed.Port()
	if portText == "" {
		return "", 0, fmt.Errorf("%w: URL %q has no port", errUsage, value)
	}
	port, err = strconv.Atoi(portText)
	if err != nil || port < 1 || port > 65535 {
		return "", 0, fmt.Errorf("%w: invalid port in URL %q", errUsage, value)
	}
	return parsed.Hostname(), port, nil
}

// normalizeURL trims trailing slashes for URL comparison.
func normalizeURL(value string) string {
	return strings.TrimRight(value, "/")
}
