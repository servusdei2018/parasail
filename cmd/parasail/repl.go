package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/servusdei2018/parasail/internal/agent"
)

// replBannerText is printed when the interactive session starts.
const replBannerText = "parasail ready. Type a task and press enter.\n" +
	"Commands: help, exit, quit. Ctrl-C exits.\n"

// replHelpText answers the help command in the interactive session.
const replHelpText = "Type a task and press enter to run it.\n" +
	"Lines: help shows this text; exit and quit leave. Ctrl-C exits.\n"

// runRepl runs the interactive goal session.
func runRepl(ctx context.Context, loop *agent.Loop, reader *bufio.Reader, stdout, stderr io.Writer) int {
	_, _ = fmt.Fprint(stdout, replBannerText)
	for {
		if ctx.Err() != nil {
			_, _ = fmt.Fprintln(stderr, "interrupted")
			return 130
		}
		line, readErr := readLine(reader)
		atEOF := errors.Is(readErr, io.EOF)
		if readErr != nil && !atEOF {
			_, _ = fmt.Fprintf(stderr, "parasail: read task: %v\n", readErr)
			return 1
		}
		switch {
		case line == "":
			if atEOF {
				return 0
			}
		case strings.EqualFold(line, "help"):
			_, _ = fmt.Fprint(stdout, replHelpText)
			if atEOF {
				return 0
			}
		case strings.EqualFold(line, "exit"), strings.EqualFold(line, "quit"):
			return 0
		default:
			result, err := loop.Run(ctx, line)
			reportOutcome(ctx, result, err, stdout, stderr)
			if ctx.Err() != nil {
				return 130
			}
			if atEOF {
				return 0
			}
		}
	}
}

// reportOutcome prints the outcome of one run.
func reportOutcome(ctx context.Context, result agent.Result, err error, stdout, stderr io.Writer) {
	switch {
	case err == nil:
		_, _ = fmt.Fprintln(stdout, result.Summary)
	case errors.Is(err, agent.ErrPreempted):
		_, _ = fmt.Fprintln(stdout, "paused: hardware preemption")
	case ctx.Err() != nil:
		_, _ = fmt.Fprintln(stderr, "interrupted")
	default:
		_, _ = fmt.Fprintf(stderr, "parasail: %v\n", err)
	}
}

// outcomeExitCode maps a one-shot run outcome to an exit code.
func outcomeExitCode(ctx context.Context, err error) int {
	switch {
	case err == nil:
		return 0
	case errors.Is(err, agent.ErrPreempted):
		return 0
	case ctx.Err() != nil:
		return 130
	default:
		return 1
	}
}
