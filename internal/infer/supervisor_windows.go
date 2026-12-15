//go:build windows

package infer

import "syscall"

// newProcessGroupAttr has no unix equivalent on Windows; children
// are killed directly and pgid stays zero.
func newProcessGroupAttr() *syscall.SysProcAttr {
	return nil
}

func killProcessGroup(_ int) error {
	return nil
}
