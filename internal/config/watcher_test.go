package config

import (
	"errors"
	"io"
	"log/slog"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const minimalConfig = `
server:
  address: ":8080"
providers:
  openrouter:
    base_url: https://openrouter.ai/api/v1
    keys:
      - key: sk-test
        weight: 1
routing:
  default_provider: openrouter
`

const minimalConfigAlt = `
server:
  address: ":8081"
providers:
  openrouter:
    base_url: https://openrouter.ai/api/v1
    keys:
      - key: sk-reloaded
        weight: 1
routing:
  default_provider: openrouter
`

func newDiscardLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

func writeTempConfig(t *testing.T, content string) string {
	t.Helper()
	f, err := os.CreateTemp("", "butter-cfg-*.yaml")
	if err != nil {
		t.Fatalf("create temp file: %v", err)
	}
	if _, err := f.WriteString(content); err != nil {
		t.Fatalf("write temp file: %v", err)
	}
	_ = f.Close()
	// Pin mtime to a known past value so the filesystem metadata is stable
	// before the watcher seeds its baseline. Without this, APFS may report
	// slightly different mtimes on successive Stat calls for a newly-written
	// file, causing the watcher to fire a spurious reload.
	past := time.Now().Add(-5 * time.Second)
	if err := os.Chtimes(f.Name(), past, past); err != nil {
		t.Fatalf("chtimes: %v", err)
	}
	t.Cleanup(func() { _ = os.Remove(f.Name()) })
	return f.Name()
}

// atomicWriteFile writes content to path atomically via write-to-temp + rename.
// os.WriteFile is NOT atomic — it truncates then writes, so a concurrent reader
// (like the watcher) can see an empty file during the truncation window. Since
// empty YAML parses as a valid default config, this causes spurious reloads.
func atomicWriteFile(t *testing.T, path, content string) {
	t.Helper()
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, []byte(content), 0644); err != nil {
		t.Fatalf("write temp file: %v", err)
	}
	if err := os.Rename(tmp, path); err != nil {
		t.Fatalf("rename temp file: %v", err)
	}
}

func TestWatcherCallsOnChangeWhenFileModified(t *testing.T) {
	path := writeTempConfig(t, minimalConfig)

	changed := make(chan *Config, 1)
	w := NewWatcher(path, 10*time.Millisecond, newDiscardLogger(), func(cfg *Config) error {
		changed <- cfg
		return nil
	})
	w.Start()
	defer w.Stop()

	// Let the watcher run a few poll cycles so it has a stable baseline mtime.
	time.Sleep(50 * time.Millisecond)

	// Atomically overwrite the file with different content, then bump mtime
	// to avoid false negatives on filesystems with 1-second mtime granularity.
	atomicWriteFile(t, path, minimalConfigAlt)
	future := time.Now().Add(2 * time.Second)
	if err := os.Chtimes(path, future, future); err != nil {
		t.Fatalf("chtimes: %v", err)
	}

	select {
	case cfg := <-changed:
		if cfg.Server.Address != ":8081" {
			t.Errorf("expected reloaded address :8081, got %s", cfg.Server.Address)
		}
	case <-time.After(2 * time.Second):
		t.Error("timeout: onChange was not called after file modification")
	}
}

func TestWatcherDoesNotCallOnChangeWhenFileUnchanged(t *testing.T) {
	path := writeTempConfig(t, minimalConfig)

	var calls atomic.Int32
	w := NewWatcher(path, 10*time.Millisecond, newDiscardLogger(), func(_ *Config) error {
		calls.Add(1)
		return nil
	})
	w.Start()
	defer w.Stop()

	// Let the watcher run several cycles without any file change.
	time.Sleep(80 * time.Millisecond)

	if got := calls.Load(); got != 0 {
		t.Errorf("expected 0 onChange calls for unchanged file, got %d", got)
	}
}

func TestWatcherSkipsReloadOnInvalidConfig(t *testing.T) {
	path := writeTempConfig(t, minimalConfig)

	var calls atomic.Int32
	w := NewWatcher(path, 10*time.Millisecond, newDiscardLogger(), func(_ *Config) error {
		calls.Add(1)
		return nil
	})
	w.Start()
	defer w.Stop()

	time.Sleep(30 * time.Millisecond)

	// Write deliberately malformed YAML (unclosed bracket).
	atomicWriteFile(t, path, "key: [unclosed bracket")

	time.Sleep(80 * time.Millisecond)

	if got := calls.Load(); got != 0 {
		t.Errorf("expected 0 onChange calls for invalid config, got %d", got)
	}
}

func TestWatcherStopHaltsPolling(t *testing.T) {
	path := writeTempConfig(t, minimalConfig)

	var calls atomic.Int32
	w := NewWatcher(path, 10*time.Millisecond, newDiscardLogger(), func(_ *Config) error {
		calls.Add(1)
		return nil
	})
	w.Start()

	time.Sleep(30 * time.Millisecond)
	w.Stop()

	// Modify after Stop — onChange must not fire.
	atomicWriteFile(t, path, minimalConfigAlt)
	time.Sleep(80 * time.Millisecond)

	if got := calls.Load(); got != 0 {
		t.Errorf("expected 0 calls after Stop, got %d", got)
	}
}

func TestWatcherStopIdempotent(t *testing.T) {
	path := writeTempConfig(t, minimalConfig)
	w := NewWatcher(path, 10*time.Millisecond, newDiscardLogger(), func(_ *Config) error { return nil })
	w.Start()
	// Multiple Stop calls must not panic.
	w.Stop()
	w.Stop()
}

// triggerReload rewrites path with a later mtime so the next poll reloads it.
func triggerReload(t *testing.T, path string) {
	t.Helper()
	atomicWriteFile(t, path, minimalConfigAlt)
	future := time.Now().Add(2 * time.Second)
	if err := os.Chtimes(path, future, future); err != nil {
		t.Fatalf("chtimes: %v", err)
	}
}

func TestWatcherStopWaitsForInFlightOnChange(t *testing.T) {
	path := writeTempConfig(t, minimalConfig)

	entered := make(chan struct{})
	release := make(chan struct{})
	var finished atomic.Bool
	w := NewWatcher(path, 10*time.Millisecond, newDiscardLogger(), func(_ *Config) error {
		close(entered)
		<-release
		finished.Store(true)
		return nil
	})
	w.Start()
	triggerReload(t, path)

	select {
	case <-entered:
	case <-time.After(2 * time.Second):
		t.Fatal("timeout: onChange was not called")
	}
	stopped := make(chan struct{})
	go func() {
		w.Stop()
		close(stopped)
	}()
	// Stop must still be waiting: onChange has not been released.
	select {
	case <-stopped:
		close(release)
		t.Fatal("Stop returned while onChange was still running")
	case <-time.After(100 * time.Millisecond):
	}
	close(release)
	select {
	case <-stopped:
	case <-time.After(2 * time.Second):
		t.Fatal("timeout: Stop did not return after onChange finished")
	}
	if !finished.Load() {
		t.Fatal("Stop returned before onChange finished")
	}
}

func TestWatcherStopWithoutStart(t *testing.T) {
	path := writeTempConfig(t, minimalConfig)
	w := NewWatcher(path, 10*time.Millisecond, newDiscardLogger(), func(_ *Config) error { return nil })
	// No loop runs, so Stop must not wait for one.
	w.Stop()
	w.Stop()
}

// countLines counts log lines that contain sub.
type countLines struct {
	mu    sync.Mutex
	lines []string
}

func (c *countLines) Write(p []byte) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.lines = append(c.lines, string(p))
	return len(p), nil
}

func (c *countLines) count(sub string) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	n := 0
	for _, l := range c.lines {
		if strings.Contains(l, sub) {
			n++
		}
	}
	return n
}

// bumpMtime gives path a later mtime than any earlier call in the test.
func bumpMtime(t *testing.T, path string, n int) {
	t.Helper()
	future := time.Now().Add(time.Duration(n) * 2 * time.Second)
	if err := os.Chtimes(path, future, future); err != nil {
		t.Fatalf("chtimes: %v", err)
	}
}

func TestWatcherFailedApplyTriedOncePerVersion(t *testing.T) {
	path := writeTempConfig(t, minimalConfig)
	logs := &countLines{}
	var calls atomic.Int32
	fail := atomic.Bool{}
	fail.Store(true)
	w := NewWatcher(path, time.Hour, slog.New(slog.NewTextHandler(logs, nil)), func(_ *Config) error {
		calls.Add(1)
		if fail.Load() {
			return errors.New("provider rejected")
		}
		return nil
	})

	atomicWriteFile(t, path, minimalConfigAlt)
	bumpMtime(t, path, 1)
	for range 5 {
		w.check()
	}
	if got := calls.Load(); got != 1 {
		t.Errorf("onChange calls = %d, want 1 for one file version", got)
	}
	if got := logs.count("keeping current config"); got != 1 {
		t.Errorf(`"keeping current config" lines = %d, want 1`, got)
	}
	if got := logs.count("provider rejected"); got != 1 {
		t.Errorf("error lines = %d, want 1", got)
	}
	if got := logs.count("config reloaded"); got != 0 {
		t.Errorf(`"config reloaded" lines = %d, want 0`, got)
	}

	// A new file version is tried again.
	fail.Store(false)
	bumpMtime(t, path, 2)
	w.check()
	if got := calls.Load(); got != 2 {
		t.Errorf("onChange calls = %d, want 2 after the file changed", got)
	}
	if got := logs.count("config reloaded"); got != 1 {
		t.Errorf(`"config reloaded" lines = %d, want 1`, got)
	}
}

func TestWatcherLoadErrorTriedOncePerVersion(t *testing.T) {
	path := writeTempConfig(t, minimalConfig)
	logs := &countLines{}
	var calls atomic.Int32
	w := NewWatcher(path, time.Hour, slog.New(slog.NewTextHandler(logs, nil)), func(_ *Config) error {
		calls.Add(1)
		return nil
	})

	atomicWriteFile(t, path, "key: [unclosed bracket")
	bumpMtime(t, path, 1)
	for range 5 {
		w.check()
	}
	if got := logs.count("keeping current config"); got != 1 {
		t.Errorf(`"keeping current config" lines = %d, want 1`, got)
	}
	if got := calls.Load(); got != 0 {
		t.Errorf("onChange calls = %d, want 0", got)
	}

	atomicWriteFile(t, path, minimalConfigAlt)
	bumpMtime(t, path, 2)
	w.check()
	if got := calls.Load(); got != 1 {
		t.Errorf("onChange calls = %d, want 1 after the file was fixed", got)
	}
}

func TestWatcherLogsReloadedAfterApply(t *testing.T) {
	path := writeTempConfig(t, minimalConfig)
	logs := &countLines{}
	w := NewWatcher(path, time.Hour, slog.New(slog.NewTextHandler(logs, nil)), func(_ *Config) error {
		if n := logs.count("config reloaded"); n != 0 {
			t.Errorf(`"config reloaded" logged before onChange returned (%d lines)`, n)
		}
		return nil
	})
	triggerReload(t, path)
	w.check()
	if got := logs.count("config reloaded"); got != 1 {
		t.Errorf(`"config reloaded" lines = %d, want 1`, got)
	}
}
