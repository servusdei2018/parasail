//go:build !windows

package infer

import (
	"errors"
	"syscall"
)

// newProcessGroupAttr starts each child in its own process group so
// Stop can kill the whole tree, including grandchildren a wrapper
// such as `uv run` spawns.
func newProcessGroupAttr() *syscall.SysProcAttr {
	return &syscall.SysProcAttr{Setpgid: true}
}

// killProcessGroup sends SIGKILL to every process in pgid. An
// already-gone group is not an error.
func killProcessGroup(pgid int) error {
	if err := syscall.Kill(-pgid, syscall.SIGKILL); err != nil {
		if errors.Is(err, syscall.ESRCH) {
			return nil
		}
		return err
	}
	return nil
}
