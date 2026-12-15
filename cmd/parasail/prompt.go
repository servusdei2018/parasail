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

// readLine reads one trimmed line from reader.
func readLine(reader *bufio.Reader) (string, error) {
	line, err := reader.ReadString('\n')
	return strings.TrimSpace(line), err
}

// makeConfirm returns a gate prompt reading answers from reader.
// EOF with no input declines, so a closed stdin denies cleanly.
func makeConfirm(reader *bufio.Reader, stdout io.Writer) func(ctx context.Context, info agent.GateInfo) (bool, error) {
	return func(_ context.Context, info agent.GateInfo) (bool, error) {
		prompt := "Confirm " + info.Action
		if info.HasPoint {
			prompt += fmt.Sprintf(" at (%d, %d)", info.Point.X, info.Point.Y)
		}
		prompt += fmt.Sprintf(" destructive=%.2f [y/N]: ", info.DestructiveProb)
		_, _ = fmt.Fprint(stdout, prompt)
		answer, err := readLine(reader)
		if err != nil && !errors.Is(err, io.EOF) {
			return false, fmt.Errorf("parasail: read confirmation: %w", err)
		}
		answer = strings.ToLower(answer)
		return answer == "y" || answer == "yes", nil
	}
}

// makeAsk returns an ask-user prompt reading answers from reader.
func makeAsk(reader *bufio.Reader, stdout io.Writer) func(ctx context.Context, question string) (string, error) {
	return func(_ context.Context, question string) (string, error) {
		_, _ = fmt.Fprintln(stdout, question)
		answer, err := readLine(reader)
		if err != nil {
			if errors.Is(err, io.EOF) && answer != "" {
				return answer, nil
			}
			return "", fmt.Errorf("parasail: read answer: %w", err)
		}
		return answer, nil
	}
}
