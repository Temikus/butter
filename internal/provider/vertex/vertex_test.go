package vertex

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/rsa"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/temikus/butter/internal/provider"
)

var (
	testKeyOnce sync.Once
	testKeyPEM  []byte
)

// testKey returns a PKCS#8 PEM RSA key generated once per test run.
// No key material is committed to the repository.
func testKey(t testing.TB) []byte {
	t.Helper()
	testKeyOnce.Do(func() {
		k, err := rsa.GenerateKey(rand.Reader, 2048)
		if err != nil {
			panic(err)
		}
		der, err := x509.MarshalPKCS8PrivateKey(k)
		if err != nil {
			panic(err)
		}
		testKeyPEM = pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der})
	})
	return testKeyPEM
}

// testSA builds service-account JSON whose token_uri points at tokenURL.
func testSA(t testing.TB, tokenURL string) []byte {
	t.Helper()
	b, err := json.Marshal(map[string]string{
		"type":           "service_account",
		"project_id":     "test-project",
		"private_key_id": "test-key-id",
		"private_key":    string(testKey(t)),
		"client_email":   "butter-test@test-project.iam.gserviceaccount.com",
		"token_uri":      tokenURL,
	})
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// tokenServer is a mock OAuth token endpoint. Each successful fetch returns
// a distinct token "tok-<n>".
type tokenServer struct {
	*httptest.Server
	hits      atomic.Int64
	status    atomic.Int64 // 0 means 200
	expiresIn atomic.Int64
	delay     atomic.Int64 // nanoseconds
}

func newTokenServer(t testing.TB) *tokenServer {
	t.Helper()
	ts := &tokenServer{}
	ts.expiresIn.Store(3600)
	ts.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := ts.hits.Add(1)
		if d := ts.delay.Load(); d > 0 {
			time.Sleep(time.Duration(d))
		}
		if err := r.ParseForm(); err != nil || r.PostForm.Get("assertion") == "" {
			http.Error(w, "missing assertion", http.StatusBadRequest)
			return
		}
		if s := ts.status.Load(); s != 0 {
			http.Error(w, `{"error":"internal"}`, int(s))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"access_token":"tok-%d","token_type":"Bearer","expires_in":%d}`, n, ts.expiresIn.Load())
	}))
	t.Cleanup(ts.Close)
	return ts
}

// writeSA writes service-account JSON to a temp file and returns its path.
func writeSA(t testing.TB, tokenURL string) string {
	t.Helper()
	path := t.TempDir() + "/sa.json"
	if err := writeFile(path, testSA(t, tokenURL)); err != nil {
		t.Fatal(err)
	}
	return path
}

// baseConfig returns a valid Config using credentials_file.
func baseConfig(t testing.TB, ts *tokenServer) Config {
	t.Helper()
	return Config{
		Name:            "vertex-test",
		Project:         "test-project",
		CredentialsFile: writeSA(t, ts.URL),
		Region:          "us-central1",
		Models: map[string]ModelConfig{
			"gemini-flash": {ID: "gemini-3.5-flash"},
		},
	}
}

func newTestProvider(t testing.TB, cfg Config) *Provider {
	t.Helper()
	p, err := New(cfg, nil)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(func() { _ = p.Close() })
	return p
}

func TestNewValidation(t *testing.T) {
	ts := newTokenServer(t)
	saPath := writeSA(t, ts.URL)

	userJSON := t.TempDir() + "/user.json"
	if err := writeFile(userJSON, []byte(`{"type":"authorized_user","client_id":"x","client_secret":"y","refresh_token":"z"}`)); err != nil {
		t.Fatal(err)
	}
	badKey := t.TempDir() + "/badkey.json"
	if err := writeFile(badKey, []byte(`{"type":"service_account","client_email":"a@b","private_key":"not a key","token_uri":"`+ts.URL+`"}`)); err != nil {
		t.Fatal(err)
	}
	notJSON := t.TempDir() + "/notjson.json"
	if err := writeFile(notJSON, []byte(`not json`)); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name    string
		mutate  func(*Config)
		wantErr string
	}{
		{"missing name", func(c *Config) { c.Name = "" }, "name"},
		{"missing project", func(c *Config) { c.Project = "" }, "project"},
		{"missing region", func(c *Config) { c.Region = "" }, "region"},
		{"bad region", func(c *Config) { c.Region = "evil.example.com/x" }, "region"},
		{"bad alias region", func(c *Config) {
			c.Models = map[string]ModelConfig{"a": {ID: "gemini", Region: "US_EAST"}}
		}, "region"},
		{"no credentials", func(c *Config) { c.CredentialsFile = "" }, "credentials_env or credentials_file"},
		{"both credentials", func(c *Config) { c.CredentialsEnv = "SOME_VAR" }, "only one"},
		{"unset env", func(c *Config) { c.CredentialsFile = ""; c.CredentialsEnv = "BUTTER_VERTEX_TEST_UNSET" }, "BUTTER_VERTEX_TEST_UNSET"},
		{"missing file", func(c *Config) { c.CredentialsFile = "/nonexistent/sa.json" }, "credentials"},
		{"not json", func(c *Config) { c.CredentialsFile = notJSON }, "credentials"},
		{"authorized_user refused", func(c *Config) { c.CredentialsFile = userJSON }, "service_account"},
		{"bad private key", func(c *Config) { c.CredentialsFile = badKey }, "private key"},
		{"alias without id", func(c *Config) { c.Models = map[string]ModelConfig{"a": {}} }, "publisher/model"},
		{"alias bad publisher form", func(c *Config) { c.Models = map[string]ModelConfig{"a": {ID: "/x"}} }, "publisher/model"},
		{"alias id with path segments", func(c *Config) { c.Models = map[string]ModelConfig{"a": {ID: "google/x/../../y"}} }, "publisher/model"},
		{"alias id with query", func(c *Config) { c.Models = map[string]ModelConfig{"a": {ID: "anthropic/x:rawPredict?alt=sse#"}} }, "publisher/model"},
		{"unknown safety mode", func(c *Config) { c.SafetySettingsMode = "strict" }, "safety_settings_mode"},
		{"unknown alias safety mode", func(c *Config) {
			c.Models = map[string]ModelConfig{"a": {ID: "g", SafetySettingsMode: "strict"}}
		}, "safety_settings_mode"},
		{"enforce without settings", func(c *Config) {
			c.Models = map[string]ModelConfig{"a": {ID: "g", SafetySettingsMode: SafetyModeEnforce}}
		}, "enforce"},
		{"enforce with empty settings", func(c *Config) {
			c.Models = map[string]ModelConfig{"a": {ID: "g", SafetySettingsMode: SafetyModeEnforce, SafetySettings: json.RawMessage(`[]`)}}
		}, "enforce"},
		{"enforce unlisted without provider settings", func(c *Config) {
			c.AllowUnlistedModels = true
			c.SafetySettingsMode = SafetyModeEnforce
			c.Models = map[string]ModelConfig{"a": {ID: "g", SafetySettings: json.RawMessage(`[{"category":"X","threshold":"Y"}]`)}}
		}, "enforce"},
		{"safety settings not array", func(c *Config) { c.SafetySettings = json.RawMessage(`{"a":1}`) }, "safety_settings"},
		{"alias safety settings not array", func(c *Config) {
			c.Models = map[string]ModelConfig{"a": {ID: "g", SafetySettings: json.RawMessage(`"x"`)}}
		}, "safety_settings"},
		{"bad base url", func(c *Config) { c.BaseURL = "://bad" }, "base_url"},
		{"base url with query", func(c *Config) { c.BaseURL = "http://mock.test?route=x" }, "base_url"},
		{"base url with path", func(c *Config) { c.BaseURL = "http://mock.test/prefix" }, "base_url"},
		{"base url with fragment", func(c *Config) { c.BaseURL = "http://mock.test#x" }, "base_url"},
		{"base url with userinfo", func(c *Config) { c.BaseURL = "http://u:p@mock.test" }, "base_url"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := Config{
				Name:            "vertex-test",
				Project:         "test-project",
				CredentialsFile: saPath,
				Region:          "us-central1",
				Models:          map[string]ModelConfig{"gemini-flash": {ID: "gemini-3.5-flash"}},
			}
			tt.mutate(&cfg)
			p, err := New(cfg, nil)
			if err == nil {
				_ = p.Close()
				t.Fatalf("New succeeded, want error containing %q", tt.wantErr)
			}
			if !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("error %q does not contain %q", err, tt.wantErr)
			}
		})
	}
}

func TestNameAndSupportsOperation(t *testing.T) {
	ts := newTokenServer(t)
	p := newTestProvider(t, baseConfig(t, ts))
	if got := p.Name(); got != "vertex-test" {
		t.Fatalf("Name() = %q", got)
	}
	for _, op := range []provider.Operation{provider.OpChatCompletion, provider.OpChatCompletionStream, provider.OpEmbeddings, provider.OpPassthrough} {
		if !p.SupportsOperation(op) {
			t.Errorf("SupportsOperation(%s) = false", op)
		}
	}
	if p.SupportsOperation(provider.OpModels) {
		t.Error("SupportsOperation(models) = true")
	}
}

// upstream records the last request it received.
type upstream struct {
	*httptest.Server
	mu      sync.Mutex
	lastReq *http.Request
	body    []byte
}

func newUpstream(t testing.TB) *upstream {
	t.Helper()
	u := &upstream{}
	u.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		u.mu.Lock()
		u.lastReq = r.Clone(context.Background())
		u.body = b
		u.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	t.Cleanup(u.Close)
	return u
}

func (u *upstream) last() (*http.Request, []byte) {
	u.mu.Lock()
	defer u.mu.Unlock()
	return u.lastReq, u.body
}

func TestPassthroughInjectsTokenAndDropsClientAuth(t *testing.T) {
	ts := newTokenServer(t)
	up := newUpstream(t)
	cfg := baseConfig(t, ts)
	cfg.BaseURL = up.URL
	p := newTestProvider(t, cfg)

	h := http.Header{}
	h.Set("Authorization", "Bearer client-secret")
	h.Set("X-Api-Key", "client-key")
	h.Set("X-Goog-Api-Key", "client-goog-key")
	h.Set("X-Goog-User-Project", "other-project")
	h.Set("Cookie", "session=client")
	h.Set("Proxy-Authorization", "Basic client")
	h.Set("Content-Type", "application/json")
	h.Set("Anthropic-Beta", "x")

	resp, err := p.Passthrough(context.Background(), http.MethodPost, "/publishers/google/models/gemini:predict", strings.NewReader(`{"a":1}`), h)
	if err != nil {
		t.Fatalf("Passthrough: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}

	req, body := up.last()
	if got, want := req.URL.Path, "/v1/projects/test-project/locations/us-central1/publishers/google/models/gemini:predict"; got != want {
		t.Errorf("path = %q, want %q", got, want)
	}
	if got := req.Header.Get("Authorization"); got != "Bearer tok-1" {
		t.Errorf("Authorization = %q, want provider token", got)
	}
	for _, k := range []string{"X-Api-Key", "X-Goog-Api-Key", "X-Goog-User-Project", "Cookie", "Proxy-Authorization"} {
		if v := req.Header.Get(k); v != "" {
			t.Errorf("%s forwarded: %q", k, v)
		}
	}
	if req.Header.Get("Anthropic-Beta") != "x" || req.Header.Get("Content-Type") != "application/json" {
		t.Errorf("other headers not forwarded: %v", req.Header)
	}
	if string(body) != `{"a":1}` {
		t.Errorf("body = %q", body)
	}
	// The caller's header map must not be changed.
	if h.Get("Authorization") != "Bearer client-secret" {
		t.Error("caller headers mutated")
	}
}

func TestPassthroughRejectsDotDot(t *testing.T) {
	ts := newTokenServer(t)
	up := newUpstream(t)
	cfg := baseConfig(t, ts)
	cfg.BaseURL = up.URL
	p := newTestProvider(t, cfg)

	for _, path := range []string{"/../../projects/other/x", "/a/..", "/a/../b", "/%2e%2e/x", "/%2E./x", "/a/.%2E", "/%2e%2e%2fx"} {
		_, err := p.Passthrough(context.Background(), http.MethodGet, path, nil, http.Header{})
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadRequest {
			t.Errorf("path %q: err = %v, want ProviderError 400", path, err)
		}
	}
	if req, _ := up.last(); req != nil {
		t.Error("upstream called for a rejected path")
	}
}

func TestPassthroughNoToken503(t *testing.T) {
	ts := newTokenServer(t)
	ts.status.Store(http.StatusInternalServerError)
	up := newUpstream(t)
	cfg := baseConfig(t, ts)
	cfg.BaseURL = up.URL
	p := newTestProvider(t, cfg)

	_, err := p.Passthrough(context.Background(), http.MethodGet, "/x", nil, http.Header{})
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("err = %v, want ProviderError 503", err)
	}
	if req, _ := up.last(); req != nil {
		t.Error("upstream called without a token")
	}
}

func TestTokenNeverInErrorsOrLogs(t *testing.T) {
	ts := newTokenServer(t)
	var logBuf bytes.Buffer
	var logMu sync.Mutex
	cfg := baseConfig(t, ts)
	cfg.Logger = slog.New(slog.NewTextHandler(&lockedWriter{w: &logBuf, mu: &logMu}, &slog.HandlerOptions{Level: slog.LevelDebug}))

	// Upstream that is closed, so Passthrough fails after the token is attached.
	dead := httptest.NewServer(http.NotFoundHandler())
	cfg.BaseURL = dead.URL
	dead.Close()

	p := newTestProvider(t, cfg)
	tok, err := p.tokens.token()
	if err != nil {
		t.Fatalf("token: %v", err)
	}

	var errs []error
	_, err = p.Passthrough(context.Background(), http.MethodPost, "/x", strings.NewReader("{}"), http.Header{})
	errs = append(errs, err)
	_, err = p.resolveModel("not-configured")
	errs = append(errs, err)

	// Force the token endpoint to fail and the token to expire: 503 path and failure logs.
	ts.status.Store(http.StatusInternalServerError)
	p.tokens.cur.Store(newAccessToken(tok.raw, time.Now().Add(-time.Second), time.Now().Add(-time.Hour)))
	_, err = p.tokens.token()
	errs = append(errs, err)
	_, err = p.Passthrough(context.Background(), http.MethodGet, "/x", nil, http.Header{})
	errs = append(errs, err)
	waitFor(t, func() bool {
		logMu.Lock()
		defer logMu.Unlock()
		return strings.Contains(logBuf.String(), "vertex token fetch failed")
	})

	for i, e := range errs {
		if e == nil {
			t.Fatalf("errs[%d] is nil, want an error", i)
		}
		if strings.Contains(e.Error(), tok.raw) {
			t.Errorf("errs[%d] %q contains the token", i, e)
		}
	}
	logMu.Lock()
	logs := logBuf.String()
	logMu.Unlock()
	if strings.Contains(logs, tok.raw) {
		t.Errorf("logs contain the token: %s", logs)
	}
}

type lockedWriter struct {
	w  io.Writer
	mu *sync.Mutex
}

func (l *lockedWriter) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.w.Write(p)
}

// waitFor polls cond until it is true or 5s pass.
func waitFor(t testing.TB, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatal("condition not met within 5s")
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// A config reload closes a replaced provider while its requests may still
// run, so a closed provider must keep serving with its cached token.
func TestClosedProviderServesWithCachedToken(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", fixture(t, "gemini-stop.json"))
	p := geminiProvider(t, up, nil)
	if err := p.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := p.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := p.ChatCompletion(context.Background(), chatReq("gemini-flash", `{"model":"gemini-flash","messages":[]}`)); err != nil {
		t.Fatalf("ChatCompletion after Close: %v", err)
	}
	r, _ := up.last(t)
	if got := r.Header.Get("Authorization"); got != "Bearer tok-1" {
		t.Errorf("Authorization = %q, want the cached token", got)
	}
}
