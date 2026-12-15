// Command parasail is a real-time computer-use CLI.
package main

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
)

// errUsage marks a command-line usage error.
var errUsage = errors.New("parasail: usage")

func main() {
	opts, goal, err := parseArgs(os.Args[1:])
	if errors.Is(err, flag.ErrHelp) {
		printUsage(os.Stdout)
		os.Exit(0)
	}
	if err != nil {
		_, _ = fmt.Fprintln(os.Stderr, err)
		printUsage(os.Stderr)
		os.Exit(2)
	}
	opts.goal = goal
	ctx, cancel := signalContext()
	code := run(ctx, opts, os.Stdin, os.Stdout, os.Stderr)
	cancel()
	os.Exit(code)
}

// run executes the configured goal or interactive session and returns
// the process exit code.
func run(ctx context.Context, opts options, stdin io.Reader, stdout, stderr io.Writer) int {
	if ctx == nil {
		ctx = context.Background()
	}
	if stdin == nil {
		stdin = os.Stdin
	}
	if stdout == nil {
		stdout = os.Stdout
	}
	if stderr == nil {
		stderr = os.Stderr
	}
	if err := validateOptions(opts); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		_, _ = fmt.Fprint(stderr, usageText)
		return 2
	}
	reader := bufio.NewReader(stdin)
	traceFile, traceCode := openTraceFile(opts.traceFile, stderr)
	if traceCode != 0 {
		return traceCode
	}
	var traceJSON io.Writer
	if traceFile != nil {
		defer func() { _ = traceFile.Close() }()
		traceJSON = traceFile
	}
	supervisor, spawnCode := maybeStartSupervisor(ctx, opts, stderr)
	if spawnCode != 0 {
		return spawnCode
	}
	if supervisor != nil {
		defer stopSupervisor(supervisor, stderr)
	}
	controller, code := makeController(opts, stderr)
	if code != 0 {
		return code
	}
	defer func() { _ = controller.Close() }()
	loop, code := makeLoop(loopRequest{
		opts: opts, controller: controller, traceJSON: traceJSON,
		reader: reader, stdout: stdout, stderr: stderr,
	})
	if code != 0 {
		return code
	}
	if strings.TrimSpace(opts.goal) != "" {
		result, err := loop.Run(ctx, opts.goal)
		reportOutcome(ctx, result, err, stdout, stderr)
		return outcomeExitCode(ctx, err)
	}
	return runRepl(ctx, loop, reader, stdout, stderr)
}
