package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/temikus/butter/internal/config"
	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/proxy"
)

const reloadPoll = 10 * time.Millisecond

// upstream is a mock chat endpoint, OpenAI or Vertex compat. It counts
// requests and records the last path and Authorization header. With hold
// set, each request waits until hold is closed.
type upstream struct {
	*httptest.Server
	hits atomic.Int64
	held atomic.Int64
	mu   sync.Mutex
	path string
	auth string
}

func newUpstream(t *testing.T, hold chan struct{}) *upstream {
	t.Helper()
	u := &upstream{}
	u.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		u.hits.Add(1)
		u.mu.Lock()
		u.path, u.auth = r.URL.Path, r.Header.Get("Authorization")
		u.mu.Unlock()
		if hold != nil {
			u.held.Add(1)
			<-hold
		}
		if strings.Contains(string(body), `"stream":true`) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"r","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`)
	}))
	t.Cleanup(u.Close)
	return u
}

func (u *upstream) last() (path, auth string) {
	u.mu.Lock()
	defer u.mu.Unlock()
	return u.path, u.auth
}

// logBuffer keeps every log line for counting.
type logBuffer struct {
	mu    sync.Mutex
	lines []string
}

func (b *logBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.lines = append(b.lines, string(p))
	return len(p), nil
}

func (b *logBuffer) count(sub string) int {
	b.mu.Lock()
	defer b.mu.Unlock()
	n := 0
	for _, l := range b.lines {
		if strings.Contains(l, sub) {
			n++
		}
	}
	return n
}

// reloadHarness runs a config file through startup and a watcher, as main
// does, with a short poll interval.
type reloadHarness struct {
	t       *testing.T
	path    string
	set     *providerSet
	engine  *proxy.Engine
	logs    *logBuffer
	version int
}

func startReload(t *testing.T, yaml string) *reloadHarness {
	t.Helper()
	h := &reloadHarness{t: t, path: filepath.Join(t.TempDir(), "config.yaml"), logs: &logBuffer{}}
	if err := os.WriteFile(h.path, []byte(yaml), 0o600); err != nil {
		t.Fatal(err)
	}
	// A past mtime, so every write below is a later version.
	past := time.Now().Add(-time.Minute)
	if err := os.Chtimes(h.path, past, past); err != nil {
		t.Fatal(err)
	}
	cfg, err := config.Load(h.path)
	if err != nil {
		t.Fatalf("config.Load: %v", err)
	}
	logger := slog.New(slog.NewTextHandler(h.logs, nil))
	h.set = newProviderSet(provider.NewHTTPClient(time.Minute), logger)
	var reg *provider.Registry
	if err := h.set.apply(cfg.Providers, func(r *provider.Registry) { reg = r }); err != nil {
		t.Fatalf("startup: %v", err)
	}
	h.engine = proxy.NewEngine(reg, cfg, logger, nil)
	w := watchConfig(h.path, reloadPoll, logger, h.set, h.engine)
	w.Start()
	t.Cleanup(func() {
		w.Stop()
		h.set.close()
	})
	return h
}

// write replaces the config file with a later mtime. The mtime is set
// before the rename: the watcher must see each version with one mtime, or
// it loads the same file twice.
func (h *reloadHarness) write(yaml string) {
	h.t.Helper()
	h.version++
	tmp := h.path + ".tmp"
	if err := os.WriteFile(tmp, []byte(yaml), 0o600); err != nil {
		h.t.Fatal(err)
	}
	mt := time.Now().Add(time.Duration(h.version) * 2 * time.Second)
	if err := os.Chtimes(tmp, mt, mt); err != nil {
		h.t.Fatal(err)
	}
	if err := os.Rename(tmp, h.path); err != nil {
		h.t.Fatal(err)
	}
}

// waitFor polls cond until it holds or 10 s pass.
func (h *reloadHarness) waitFor(what string, cond func() bool) {
	h.t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	tick := time.NewTicker(5 * time.Millisecond)
	defer tick.Stop()
	for !cond() {
		if time.Now().After(deadline) {
			h.t.Fatalf("timeout waiting for %s", what)
		}
		<-tick.C
	}
}

func (h *reloadHarness) waitApplied(n int) {
	h.t.Helper()
	h.waitFor(fmt.Sprintf("%d applied reloads", n), func() bool { return h.logs.count("config reloaded") >= n })
}

func (h *reloadHarness) waitRejected(n int) {
	h.t.Helper()
	h.waitFor(fmt.Sprintf("%d rejected reloads", n), func() bool { return h.logs.count("keeping current config") >= n })
}

// waitPolls lets n watcher polls pass. Only for checking that something
// does not happen; wait for effects with waitFor.
func (h *reloadHarness) waitPolls(n int) {
	<-time.After(time.Duration(n) * reloadPoll)
}

func (h *reloadHarness) chat(providerName, model string) (*provider.ChatResponse, error) {
	body := fmt.Sprintf(`{"model":%q,"provider":%q,"messages":[{"role":"user","content":"hi"}]}`, model, providerName)
	return h.engine.Dispatch(context.Background(), []byte(body))
}

func (h *reloadHarness) mustChat(providerName, model string) {
	h.t.Helper()
	if _, err := h.chat(providerName, model); err != nil {
		h.t.Fatalf("chat %s/%s: %v", providerName, model, err)
	}
}

func (h *reloadHarness) running(name string) provider.Provider {
	h.t.Helper()
	b, ok := h.set.running[name]
	if !ok {
		h.t.Fatalf("provider %q not running", name)
	}
	return b.p
}

func openaiYAML(baseURL, key string) string {
	return fmt.Sprintf("  openai:\n    base_url: %s\n    keys:\n      - key: %s\n", baseURL, key)
}

func vertexYAML(name, sa, baseURL, models string) string {
	return fmt.Sprintf("  %s:\n    type: vertex\n    project: test-project\n    credentials_file: %s\n    region: us-central1\n    base_url: %s\n    models:\n%s", name, sa, baseURL, models)
}

const aliasA = "      a: {id: gemini-3.5-flash}\n"

func TestReloadBaseURLMovesRequests(t *testing.T) {
	a, b := newUpstream(t, nil), newUpstream(t, nil)
	h := startReload(t, "providers:\n"+openaiYAML(a.URL, "sk-a"))
	h.mustChat("openai", "gpt-x")

	h.write("providers:\n" + openaiYAML(b.URL, "sk-a"))
	h.waitApplied(1)
	h.mustChat("openai", "gpt-x")
	if a.hits.Load() != 1 || b.hits.Load() != 1 {
		t.Errorf("hits: first mock %d, second mock %d; want 1 and 1", a.hits.Load(), b.hits.Load())
	}
}

func TestReloadVertexAliasAdded(t *testing.T) {
	ts := newTokenServer(t)
	sa := writeFile(t, "sa.json", testSA(t, ts.URL))
	up := newUpstream(t, nil)
	h := startReload(t, "providers:\n"+vertexYAML("vx", sa, up.URL, aliasA))

	var pe *provider.ProviderError
	if _, err := h.chat("vx", "b"); !errors.As(err, &pe) || pe.StatusCode != http.StatusNotFound {
		t.Fatalf("unlisted alias before reload: error = %v, want 404", err)
	}
	h.write("providers:\n" + vertexYAML("vx", sa, up.URL, aliasA+"      b: {id: gemini-2.5-pro}\n"))
	h.waitApplied(1)
	h.mustChat("vx", "b")
	if path, _ := up.last(); !strings.Contains(path, "/locations/us-central1/endpoints/openapi/chat/completions") {
		t.Errorf("upstream path = %s", path)
	}
}

func TestReloadProviderAddedAndRemoved(t *testing.T) {
	a, g := newUpstream(t, nil), newUpstream(t, nil)
	groq := fmt.Sprintf("  groq:\n    base_url: %s\n    keys:\n      - key: gsk-a\n", g.URL)
	h := startReload(t, "providers:\n"+openaiYAML(a.URL, "sk-a"))
	if _, err := h.chat("groq", "llama"); err == nil || !strings.Contains(err.Error(), "not found") {
		t.Fatalf("groq before it is added: error = %v, want not found", err)
	}

	h.write("providers:\n" + openaiYAML(a.URL, "sk-a") + groq)
	h.waitApplied(1)
	h.mustChat("groq", "llama")
	if g.hits.Load() != 1 {
		t.Errorf("groq mock hits = %d, want 1", g.hits.Load())
	}

	h.write("providers:\n" + openaiYAML(a.URL, "sk-a"))
	h.waitApplied(2)
	if _, err := h.chat("groq", "llama"); err == nil || !strings.Contains(err.Error(), "not found") {
		t.Fatalf("groq after removal: error = %v, want not found", err)
	}
	h.mustChat("openai", "gpt-x")
}

// A rejected reload changes nothing, is logged once however many polls
// pass, and a fixed file then applies.
func TestReloadRejected(t *testing.T) {
	tests := []struct {
		name string
		// bad returns the rejected file; it may also change state outside it.
		bad    func(t *testing.T, sa, vx, openaiB string) string
		repair func(t *testing.T, sa string)
		want   string // as the text log handler quotes it
	}{
		{
			name: "keys on vertex",
			bad: func(_ *testing.T, _, vx, openaiB string) string {
				return vx + "    keys:\n      - key: sk-v\n" + openaiB
			},
			want: "keys are not supported",
		},
		{
			name: "bedrock-only key on openai",
			bad: func(_ *testing.T, _, vx, openaiB string) string {
				return vx + openaiB + "    timeout: 5s\n"
			},
			want: `\"timeout\" is not supported`,
		},
		{
			name: "unknown type",
			bad: func(_ *testing.T, _, vx, openaiB string) string {
				return vx + openaiB + "  mine:\n    type: nosuch\n"
			},
			want: `unknown type \"nosuch\"`,
		},
		{
			// vx is the same entry as at startup; its credentials file is gone.
			name: "unchanged entry rejected beside a changed one",
			bad: func(t *testing.T, sa, vx, openaiB string) string {
				if err := os.Rename(sa, sa+".gone"); err != nil {
					t.Fatal(err)
				}
				return vx + openaiB
			},
			repair: func(t *testing.T, sa string) {
				if err := os.Rename(sa+".gone", sa); err != nil {
					t.Fatal(err)
				}
			},
			want: "credentials",
		},
		{
			name: "yaml error",
			bad:  func(*testing.T, string, string, string) string { return "  openai: [unclosed\n" },
			want: "yaml",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ts := newTokenServer(t)
			sa := writeFile(t, "sa.json", testSA(t, ts.URL))
			vup, a, b := newUpstream(t, nil), newUpstream(t, nil), newUpstream(t, nil)
			vx := vertexYAML("vx", sa, vup.URL, aliasA)
			h := startReload(t, "providers:\n"+vx+openaiYAML(a.URL, "sk-a"))

			h.write("providers:\n" + tt.bad(t, sa, vx, openaiYAML(b.URL, "sk-a")))
			h.waitRejected(1)
			h.waitPolls(20)
			if n := h.logs.count("keeping current config"); n != 1 {
				t.Errorf(`"keeping current config" lines = %d, want 1`, n)
			}
			if n := h.logs.count(tt.want); n == 0 {
				t.Errorf("no log line names the cause %q", tt.want)
			}
			if n := h.logs.count("config reloaded"); n != 0 {
				t.Errorf(`"config reloaded" lines = %d, want 0`, n)
			}
			h.mustChat("openai", "gpt-x")
			h.mustChat("vx", "a")
			if a.hits.Load() != 1 || b.hits.Load() != 0 {
				t.Errorf("after rejection: first mock %d hits, second %d; want 1 and 0", a.hits.Load(), b.hits.Load())
			}

			if tt.repair != nil {
				tt.repair(t, sa)
			}
			h.write("providers:\n" + vx + openaiYAML(b.URL, "sk-a"))
			h.waitApplied(1)
			h.mustChat("openai", "gpt-x")
			if b.hits.Load() != 1 {
				t.Errorf("fixed file: second mock hits = %d, want 1", b.hits.Load())
			}
		})
	}
}

// Edits that leave a provider's entry alone keep its instance, and a
// Vertex provider kept that way makes no token fetch.
func TestReloadKeepsUnchangedProviders(t *testing.T) {
	ts := newTokenServer(t)
	sa := writeFile(t, "sa.json", testSA(t, ts.URL))
	vup, a, b := newUpstream(t, nil), newUpstream(t, nil), newUpstream(t, nil)
	vx := vertexYAML("vx", sa, vup.URL, aliasA)
	h := startReload(t, "providers:\n"+vx+openaiYAML(a.URL, "sk-a")+"routing:\n  default_provider: openai\n")
	vp, hits := h.running("vx"), ts.hits.Load()

	h.write("providers:\n" + vx + openaiYAML(a.URL, "sk-a") + "routing:\n  default_provider: vx\n")
	h.waitApplied(1)
	if h.running("vx") != vp {
		t.Error("routing-only edit rebuilt vx")
	}

	h.write("providers:\n" + vx + openaiYAML(b.URL, "sk-a"))
	h.waitApplied(2)
	if h.running("vx") != vp {
		t.Error("edit of another provider rebuilt vx")
	}
	if got := ts.hits.Load(); got != hits {
		t.Errorf("token fetches for unchanged vx: %d, want 0", got-hits)
	}

	op := h.running("openai")
	h.write("providers:\n" + vx + openaiYAML(b.URL, "sk-b"))
	h.waitApplied(3)
	if h.running("openai") != op {
		t.Error("keys-only edit rebuilt openai")
	}
	h.mustChat("openai", "gpt-x")
	if _, auth := b.last(); auth != "Bearer sk-b" {
		t.Errorf("Authorization = %q, want the new key", auth)
	}
}

// A changed Vertex entry whose first token fetch fails still applies; it
// answers 503 until a fetch works.
func TestReloadVertexFirstTokenFails(t *testing.T) {
	tsA, tsB := newTokenServer(t), newTokenServer(t)
	tsB.status.Store(http.StatusInternalServerError)
	saA := writeFile(t, "a.json", testSA(t, tsA.URL))
	saB := writeFile(t, "b.json", testSA(t, tsB.URL))
	up := newUpstream(t, nil)
	h := startReload(t, "providers:\n"+vertexYAML("vx", saA, up.URL, aliasA))

	h.write("providers:\n" + vertexYAML("vx", saB, up.URL, aliasA))
	h.waitApplied(1)
	var pe *provider.ProviderError
	if _, err := h.chat("vx", "a"); !errors.As(err, &pe) || pe.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("before a token: error = %v, want 503", err)
	}
	tsB.status.Store(0)
	h.waitFor("vx to serve after the token server recovers", func() bool {
		_, err := h.chat("vx", "a")
		return err == nil
	})
}

// A replaced Vertex provider's refresher stops, and so does the one built
// for a rejected reload. B refreshing twice is the clock: A and C would
// have refreshed in that time too.
func TestReloadStopsOldRefreshers(t *testing.T) {
	tsA, tsB, tsC := newTokenServer(t), newTokenServer(t), newTokenServer(t)
	for _, ts := range []*tokenServer{tsA, tsB, tsC} {
		ts.expiresIn.Store(2) // refresh about every second
	}
	saA := writeFile(t, "a.json", testSA(t, tsA.URL))
	saB := writeFile(t, "b.json", testSA(t, tsB.URL))
	saC := writeFile(t, "c.json", testSA(t, tsC.URL))
	up := newUpstream(t, nil)
	h := startReload(t, "providers:\n"+vertexYAML("vx", saA, up.URL, aliasA))
	twoRefreshes := func(what string) {
		h.t.Helper()
		from := tsB.hits.Load()
		h.waitFor(what, func() bool { return tsB.hits.Load() >= from+2 })
	}

	h.write("providers:\n" + vertexYAML("vx", saB, up.URL, aliasA))
	h.waitApplied(1)
	hitsA := tsA.hits.Load()
	twoRefreshes("two refreshes on the new credentials")
	if got := tsA.hits.Load(); got != hitsA {
		t.Errorf("old credentials fetched %d tokens after the reload", got-hitsA)
	}

	h.write("providers:\n" + vertexYAML("vx", saB, up.URL, aliasA) + vertexYAML("vx2", saC, up.URL, aliasA) + "  mine:\n    type: nosuch\n")
	h.waitRejected(1)
	hitsC := tsC.hits.Load()
	if hitsC == 0 {
		t.Fatal("the rejected vx2 was never built")
	}
	twoRefreshes("two refreshes after the rejected reload")
	if got := tsC.hits.Load(); got != hitsC {
		t.Errorf("rejected provider fetched %d tokens after the reload", got-hitsC)
	}
	if n := h.logs.count("keeping current config"); n != 1 {
		t.Errorf(`"keeping current config" lines = %d, want 1`, n)
	}
}

// Requests running on a Vertex provider when a reload replaces and closes
// it complete on that provider.
func TestReloadInFlightVertexCompletes(t *testing.T) {
	tsA, tsB := newTokenServer(t), newTokenServer(t)
	saA := writeFile(t, "a.json", testSA(t, tsA.URL))
	saB := writeFile(t, "b.json", testSA(t, tsB.URL))
	hold := make(chan struct{})
	up := newUpstream(t, hold)
	h := startReload(t, "providers:\n"+vertexYAML("vx", saA, up.URL, aliasA))

	errs := make(chan error, 2)
	go func() {
		_, err := h.chat("vx", "a")
		errs <- err
	}()
	go func() {
		body := `{"model":"a","provider":"vx","stream":true,"messages":[{"role":"user","content":"hi"}]}`
		s, err := h.engine.DispatchStream(context.Background(), []byte(body))
		if err != nil {
			errs <- err
			return
		}
		defer func() { _ = s.Close() }()
		for {
			if _, err := s.Next(); err != nil {
				if err == io.EOF {
					err = nil
				}
				errs <- err
				return
			}
		}
	}()
	h.waitFor("both requests held upstream", func() bool { return up.held.Load() == 2 })

	// "config reloaded" is logged after the old provider is closed.
	h.write("providers:\n" + vertexYAML("vx", saB, up.URL, aliasA))
	h.waitApplied(1)
	close(hold)
	for range 2 {
		if err := <-errs; err != nil {
			t.Errorf("request started before the reload: %v", err)
		}
	}
}

// connTracker is a mock upstream that counts connections by state.
type connTracker struct {
	*httptest.Server
	idle, closed atomic.Int64
}

func newConnTracker(t *testing.T, reply string) *connTracker {
	t.Helper()
	c := &connTracker{}
	c.Server = httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, reply)
	}))
	c.Config.ConnState = func(_ net.Conn, s http.ConnState) {
		switch s {
		case http.StateIdle:
			c.idle.Add(1)
		case http.StateClosed:
			c.closed.Add(1)
		}
	}
	c.Start()
	t.Cleanup(c.Close)
	return c
}

// A Bedrock provider with its own client (timeout) that a reload replaces
// closes that client's idle connections, not after IdleConnTimeout (90 s).
func TestReloadClosesReplacedBedrockClient(t *testing.T) {
	bedrockEnv(t)
	up := newConnTracker(t, messageReply)
	t.Setenv("AWS_ENDPOINT_URL", up.URL)
	bedrockYAML := func(timeout string) string {
		return "providers:\n  bedrock:\n    region: us-east-1\n    timeout: " + timeout +
			"\n    models:\n      claude: {id: us.anthropic.claude-sonnet-5-5}\nrouting:\n  default_provider: bedrock\n"
	}
	h := startReload(t, bedrockYAML("30s"))

	resp, err := h.engine.DispatchAnthropicNative(context.Background(), []byte(`{"model":"claude","max_tokens":8,"messages":[]}`), http.Header{})
	if err != nil {
		t.Fatalf("messages: %v", err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	h.waitFor("an idle upstream connection", func() bool { return up.idle.Load() >= 1 })
	if n := up.closed.Load(); n != 0 {
		t.Fatalf("%d connections closed before the reload", n)
	}

	h.write(bedrockYAML("31s"))
	h.waitApplied(1)
	h.waitFor("the replaced client's idle connection to close", func() bool { return up.closed.Load() >= 1 })
}
