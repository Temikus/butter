package config

import (
	"log/slog"
	"os"
	"sync"
	"time"
)

// Watcher polls a YAML config file for changes and calls onChange whenever
// the file is updated and parses successfully. Change detection uses mtime
// polling — no external dependencies are required. Each file version is
// tried once: a version that fails to load or apply is logged once and is
// not tried again until the file changes.
type Watcher struct {
	path     string
	interval time.Duration
	onChange func(*Config) error
	logger   *slog.Logger
	stop     chan struct{}
	done     chan struct{} // closed when loop returns
	lastMod  time.Time

	mu      sync.Mutex
	started bool
	stopped bool
}

// NewWatcher creates a watcher for the given config file path.
// onChange is called on the watcher's goroutine whenever the file changes
// and the new config parses without error. An error from onChange means the
// config was not applied. onChange must not call Stop: Stop waits for
// onChange to return, so that would deadlock.
func NewWatcher(path string, interval time.Duration, logger *slog.Logger, onChange func(*Config) error) *Watcher {
	return &Watcher{
		path:     path,
		interval: interval,
		onChange: onChange,
		logger:   logger,
		stop:     make(chan struct{}),
		done:     make(chan struct{}),
	}
}

// Start seeds the initial mtime and begins polling in a background goroutine.
// Call Stop to halt the watcher. Start after Stop, or a second Start, does nothing.
func (w *Watcher) Start() {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.started || w.stopped {
		return
	}
	w.started = true
	if info, err := os.Stat(w.path); err == nil {
		w.lastMod = info.ModTime()
	}
	go w.loop()
}

// Stop halts polling and waits for an in-flight onChange to return, so
// onChange is never called after Stop returns. Safe to call more than once
// and before Start. Must not be called from onChange.
func (w *Watcher) Stop() {
	w.mu.Lock()
	if !w.stopped {
		w.stopped = true
		close(w.stop)
	}
	started := w.started
	w.mu.Unlock()
	if started {
		<-w.done
	}
}

func (w *Watcher) loop() {
	defer close(w.done)
	ticker := time.NewTicker(w.interval)
	defer ticker.Stop()
	for {
		select {
		case <-ticker.C:
			w.check()
		case <-w.stop:
			return
		}
	}
}

func (w *Watcher) check() {
	info, err := os.Stat(w.path)
	if err != nil {
		w.logger.Warn("config watcher: stat failed", "path", w.path, "error", err)
		return
	}
	if !info.ModTime().After(w.lastMod) {
		return
	}
	cfg, err := Load(w.path)
	if err != nil {
		w.lastMod = info.ModTime()
		w.logger.Error("config watcher: reload failed, keeping current config",
			"path", w.path, "error", err)
		return
	}
	// select picks a ready tick at random over a closed stop, and Load can
	// overlap Stop: do not apply a reload once Stop has been called.
	select {
	case <-w.stop:
		return
	default:
	}
	w.lastMod = info.ModTime()
	if err := w.onChange(cfg); err != nil {
		w.logger.Error("config watcher: reload failed, keeping current config",
			"path", w.path, "error", err)
		return
	}
	w.logger.Info("config reloaded", "path", w.path)
}
