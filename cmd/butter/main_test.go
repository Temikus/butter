package main

import (
	"context"
	"crypto/rand"
	"crypto/rsa"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"io"
	"log/slog"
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
	"github.com/temikus/butter/internal/provider/vertex"
)

// tokenServer is a mock OAuth token endpoint; status 0 means 200 and
// expiresIn 0 means 3600 seconds.
type tokenServer struct {
	*httptest.Server
	hits      atomic.Int64
	status    atomic.Int64
	expiresIn atomic.Int64
}

func newTokenServer(t *testing.T) *tokenServer {
	t.Helper()
	ts := &tokenServer{}
	ts.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		ts.hits.Add(1)
		if s := ts.status.Load(); s != 0 {
			http.Error(w, `{"error":"internal"}`, int(s))
			return
		}
		exp := ts.expiresIn.Load()
		if exp == 0 {
			exp = 3600
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"access_token":"tok","token_type":"Bearer","expires_in":%d}`, exp)
	}))
	t.Cleanup(ts.Close)
	return ts
}

// testSA returns service-account JSON with a key generated at run time.
func testSA(t *testing.T, tokenURL string) []byte {
	t.Helper()
	k, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatal(err)
	}
	der, err := x509.MarshalPKCS8PrivateKey(k)
	if err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(map[string]string{
		"type":         "service_account",
		"private_key":  string(pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der})),
		"client_email": "butter-test@test-project.iam.gserviceaccount.com",
		"token_uri":    tokenURL,
	})
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func writeFile(t *testing.T, name string, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

// registerProviders builds providers into registry the way startup does,
// returning the ones holding background work, for Close.
func registerProviders(registry *provider.Registry, providers map[string]config.ProviderConfig, httpClient *http.Client, logger *slog.Logger) ([]io.Closer, error) {
	s := newProviderSet(httpClient, logger)
	if err := s.apply(providers, func(*provider.Registry) {}); err != nil {
		return nil, err
	}
	var closers []io.Closer
	for _, b := range s.running {
		registry.Register(b.p)
		if c, ok := b.p.(io.Closer); ok {
			closers = append(closers, c)
		}
	}
	return closers, nil
}

// loadProviders runs a providers YAML block through config.Load and
// registerProviders, as main does.
func loadProviders(t *testing.T, providersYAML string) (*provider.Registry, error) {
	t.Helper()
	return loadProvidersLog(t, providersYAML, io.Discard)
}

// loadProvidersLog is loadProviders with startup logs written to logOut.
func loadProvidersLog(t *testing.T, providersYAML string, logOut io.Writer) (*provider.Registry, error) {
	t.Helper()
	cfg, err := config.Load(writeFile(t, "config.yaml", []byte("providers:\n"+providersYAML)))
	if err != nil {
		t.Fatalf("config.Load: %v", err)
	}
	registry := provider.NewRegistry()
	closers, err := registerProviders(registry, cfg.Providers, provider.NewHTTPClient(time.Minute), slog.New(slog.NewTextHandler(logOut, nil)))
	t.Cleanup(func() {
		for _, c := range closers {
			_ = c.Close()
		}
	})
	return registry, err
}

func TestTypeBeatsName(t *testing.T) {
	ts := newTokenServer(t)
	sa := writeFile(t, "sa.json", testSA(t, ts.URL))
	registry, err := loadProviders(t, fmt.Sprintf(`
  vertex-fallbacks:
    type: vertex
    project: test-project
    credentials_file: %[1]s
    region: global
    models:
      gemini-flash: {id: gemini-3.5-flash}
  openai:
    type: vertex
    project: test-project
    credentials_file: %[1]s
    region: global
    models:
      gemini-flash: {id: gemini-3.5-flash}
  azureopenai-x:
    type: vertex
    project: test-project
    credentials_file: %[1]s
    region: global
    models:
      gemini-flash: {id: gemini-3.5-flash}
`, sa))
	if err != nil {
		t.Fatalf("registerProviders: %v", err)
	}
	// openai and azureopenai-x would pick their own types without type:.
	for _, name := range []string{"vertex-fallbacks", "openai", "azureopenai-x"} {
		p, err := registry.Get(name)
		if err != nil {
			t.Fatalf("Get(%q): %v", name, err)
		}
		if _, ok := p.(*vertex.Provider); !ok {
			t.Errorf("provider %q is %T, want *vertex.Provider", name, p)
		}
	}
	if ts.hits.Load() == 0 {
		t.Error("no token fetch at startup")
	}
}

func TestNameIsTypeWhenTypeEmpty(t *testing.T) {
	ts := newTokenServer(t)
	sa := writeFile(t, "sa.json", testSA(t, ts.URL))
	registry, err := loadProviders(t, fmt.Sprintf(`
  openai:
    base_url: http://127.0.0.1:1
  vertex:
    project: test-project
    credentials_file: %s
    region: us-central1
  vertex-unnamed:
    project: test-project
    credentials_file: %s
    region: us-central1
`, sa, sa))
	if err != nil {
		t.Fatalf("registerProviders: %v", err)
	}
	if _, err := registry.Get("openai"); err != nil {
		t.Errorf("openai not registered: %v", err)
	}
	if p, err := registry.Get("vertex"); err != nil {
		t.Errorf("vertex not registered: %v", err)
	} else if _, ok := p.(*vertex.Provider); !ok {
		t.Errorf("vertex is %T", p)
	}
	// No name-prefix matching for vertex: without type it is unknown, as today.
	if _, err := registry.Get("vertex-unnamed"); err == nil {
		t.Error("vertex-unnamed registered without type: vertex")
	}
}

func TestProviderTypeErrors(t *testing.T) {
	tests := []struct {
		name, yaml, want string
	}{
		{"unknown type", `
  mine:
    type: nosuch
`, `provider "mine": unknown type "nosuch"`},
		{"fixed-name type under another name", `
  openai-2:
    type: openai
`, `provider "openai-2"`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := loadProviders(t, tt.yaml)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error = %v, want it to contain %q", err, tt.want)
			}
		})
	}
}

func TestAzureByTypeOrPrefix(t *testing.T) {
	registry, err := loadProviders(t, `
  azureopenai-gpt4o:
    base_url: http://127.0.0.1:1
    api_version: "2024-10-21"
  my-azure:
    type: azureopenai
    base_url: http://127.0.0.1:1
    api_version: "2024-10-21"
`)
	if err != nil {
		t.Fatalf("registerProviders: %v", err)
	}
	for _, name := range []string{"azureopenai-gpt4o", "my-azure"} {
		if _, err := registry.Get(name); err != nil {
			t.Errorf("%s not registered: %v", name, err)
		}
	}

	_, err = loadProviders(t, `
  azureopenai:
    base_url: http://127.0.0.1:1
`)
	if err == nil || !strings.Contains(err.Error(), "api_version") {
		t.Fatalf("missing api_version: error = %v", err)
	}
}

func TestVertexStartupFailures(t *testing.T) {
	ts := newTokenServer(t)
	sa := writeFile(t, "sa.json", testSA(t, ts.URL))
	notJSON := writeFile(t, "bad.json", []byte("not json"))
	userCreds := writeFile(t, "user.json", []byte(`{"type":"authorized_user","client_id":"x","client_secret":"y","refresh_token":"z"}`))
	t.Setenv("BUTTER_T5_SA", string(testSA(t, ts.URL)))
	t.Setenv("BUTTER_T5_BAD", "{not json")

	// Each case is one vertex provider named "vx"; fields replace the defaults.
	base := map[string]string{
		"project":          "test-project",
		"credentials_file": sa,
		"region":           "us-central1",
	}
	tests := []struct {
		name  string
		set   map[string]string // "" deletes the field
		extra string            // more YAML lines under the provider
		want  string
	}{
		{"missing project", map[string]string{"project": ""}, "", "project"},
		{"no credentials", map[string]string{"credentials_file": ""}, "", "credentials_env or credentials_file"},
		{"both credentials", map[string]string{"credentials_env": "BUTTER_T5_SA"}, "", "only one"},
		{"unset credentials_env", map[string]string{"credentials_file": "", "credentials_env": "BUTTER_T5_UNSET"}, "", "BUTTER_T5_UNSET"},
		{"unreadable file", map[string]string{"credentials_file": "/nonexistent/sa.json"}, "", "credentials"},
		{"malformed file", map[string]string{"credentials_file": notJSON}, "", "credentials"},
		{"malformed env", map[string]string{"credentials_file": "", "credentials_env": "BUTTER_T5_BAD"}, "", "credentials"},
		{"not a service account", map[string]string{"credentials_file": userCreds}, "", "service_account"},
		{"missing region", map[string]string{"region": ""}, "", "region"},
		{"model_map set", nil, "    model_map: {a: b}\n", "model_map"},
		{"credential_mode passthrough", nil, "    credential_mode: passthrough\n", "passthrough"},
		{"keys set", nil, "    keys:\n      - key: not-a-real-key\n", "keys"},
		{"unknown provider safety mode", nil, "    safety_settings_mode: strict\n", "safety_settings_mode"},
		{"unknown alias safety mode", nil, "    models:\n      a: {id: gemini-3.5-flash, safety_settings_mode: strict}\n", "safety_settings_mode"},
		{"enforce without alias settings", nil, "    models:\n      a: {id: gemini-3.5-flash, safety_settings_mode: enforce}\n", "enforce"},
		{"enforce with settings cleared", nil, `    safety_settings:
      - {category: HARM_CATEGORY_HARASSMENT, threshold: BLOCK_LOW_AND_ABOVE}
    safety_settings_mode: enforce
    models:
      a: {id: gemini-3.5-flash, safety_settings: []}
`, "enforce"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fields := map[string]string{}
			for k, v := range base {
				fields[k] = v
			}
			for k, v := range tt.set {
				if v == "" {
					delete(fields, k)
				} else {
					fields[k] = v
				}
			}
			var b strings.Builder
			b.WriteString("  vx:\n    type: vertex\n")
			for k, v := range fields {
				fmt.Fprintf(&b, "    %s: %s\n", k, v)
			}
			b.WriteString(tt.extra)

			registry, err := loadProviders(t, b.String())
			if err == nil {
				t.Fatalf("registerProviders succeeded, want error containing %q", tt.want)
			}
			msg := err.Error()
			if !strings.Contains(msg, `"vx"`) || !strings.Contains(msg, tt.want) {
				t.Fatalf("error %q must name provider \"vx\" and contain %q", msg, tt.want)
			}
			if _, err := registry.Get("vx"); err == nil {
				t.Error("failed provider was registered")
			}
		})
	}
}

func TestVertexCredentialsEnvAndSafety(t *testing.T) {
	ts := newTokenServer(t)
	t.Setenv("BUTTER_T5_SA", string(testSA(t, ts.URL)))
	var mu sync.Mutex
	var gotPath, gotBody string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		gotPath, gotBody = r.URL.Path, string(b)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"predictions":[{"embeddings":{"values":[0.5],"statistics":{"token_count":1}}}]}`))
	}))
	t.Cleanup(up.Close)
	last := func() (string, string) { mu.Lock(); defer mu.Unlock(); return gotPath, gotBody }

	registry, err := loadProviders(t, `
  vx:
    type: vertex
    project: test-project
    credentials_env: BUTTER_T5_SA
    base_url: `+up.URL+`
    region: us
    safety_settings_mode: enforce
    safety_settings:
      - {category: HARM_CATEGORY_HARASSMENT, method: SEVERITY, threshold: BLOCK_LOW_AND_ABOVE}
    drop_params: [encoding_format]
    models:
      gemini-flash: {id: gemini-3.5-flash}
      embed: {id: text-embedding-005, region: us-central1, drop_params: []}
`)
	if err != nil {
		t.Fatalf("registerProviders: %v", err)
	}
	if ts.hits.Load() == 0 {
		t.Error("credentials_env did not reach the token endpoint")
	}
	p, err := registry.Get("vx")
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	vp, ok := p.(*vertex.Provider)
	if !ok {
		t.Fatalf("provider is %T, want *vertex.Provider", p)
	}

	// The alias region wins over the provider's us.
	if _, err := vp.Embeddings(context.Background(), &provider.EmbeddingRequest{Model: "embed", RawBody: []byte(`{"input":"a"}`)}); err != nil {
		t.Fatalf("Embeddings: %v", err)
	}
	if path, _ := last(); !strings.Contains(path, "/locations/us-central1/publishers/google/models/text-embedding-005:predict") {
		t.Errorf("embed path = %s", path)
	}

	// Provider region, enforced safety settings and drop_params reach the chat body.
	body := `{"model":"gemini-flash","messages":[],"encoding_format":"float","safety_settings":[{"category":"X","threshold":"BLOCK_NONE"}]}`
	_, _ = vp.ChatCompletion(context.Background(), &provider.ChatRequest{Model: "gemini-flash", RawBody: []byte(body)})
	path, got := last()
	if !strings.Contains(path, "/locations/us/endpoints/openapi/chat/completions") {
		t.Errorf("chat path = %s", path)
	}
	if !strings.Contains(got, "BLOCK_LOW_AND_ABOVE") || strings.Contains(got, "BLOCK_NONE") || strings.Contains(got, "encoding_format") {
		t.Errorf("chat body = %s", got)
	}
}

// The Claude chat keys reach vertex: the provider's thinking_budgets and
// default_max_tokens, and the alias keys, are seen in the upstream body.
func TestVertexClaudeChatKeys(t *testing.T) {
	ts := newTokenServer(t)
	sa := writeFile(t, "sa.json", testSA(t, ts.URL))
	var mu sync.Mutex
	var gotBody string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		gotBody = string(b)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"msg_test_01","type":"message","role":"assistant","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`))
	}))
	t.Cleanup(up.Close)
	last := func() string { mu.Lock(); defer mu.Unlock(); return gotBody }

	var logOut strings.Builder
	registry, err := loadProvidersLog(t, `
  vx:
    type: vertex
    project: test-project
    credentials_file: `+sa+`
    base_url: `+up.URL+`
    region: us-east5
    thinking_budgets: {low: 3000}
    default_max_tokens: 9000
    models:
      haiku: {id: claude-haiku-4-5@20251001}
      sonnet:
        id: claude-sonnet-4-6
        default_max_tokens: 777
        structured_output: tool
        request_injection_points: false
        cache_control_injection_points:
          - {location: message, role: user, control: {type: ephemeral, ttl: 1h}}
      auto: {id: claude-sonnet-4-6, forced_tool_choice: auto}
      flash: {id: gemini-3.5-flash}
`, &logOut)
	if err != nil {
		t.Fatalf("registerProviders: %v", err)
	}
	p, err := registry.Get("vx")
	if err != nil {
		t.Fatal(err)
	}
	chat := func(model, extra string) string {
		t.Helper()
		body := `{"model":"` + model + `","messages":[{"role":"user","content":"Hi"}]` + extra + `}`
		if _, err := p.ChatCompletion(context.Background(), &provider.ChatRequest{Model: model, RawBody: []byte(body)}); err != nil {
			t.Fatalf("%s: ChatCompletion: %v", model, err)
		}
		return last()
	}
	if got := chat("haiku", `,"reasoning_effort":"low"`); !strings.Contains(got, `"budget_tokens":3000`) || !strings.Contains(got, `"max_tokens":9000`) {
		t.Errorf("haiku body = %s, want the provider's budget and default", got)
	}
	got := chat("sonnet", `,"response_format":{"type":"json_schema","json_schema":{"name":"r","schema":{"type":"object"}}}`)
	for _, want := range []string{`"max_tokens":777`, `"butter_structured_output"`, `"cache_control":{"type":"ephemeral","ttl":"1h"}`} {
		if !strings.Contains(got, want) {
			t.Errorf("sonnet body = %s, want %s", got, want)
		}
	}
	if got := chat("auto", `,"tool_choice":"required","tools":[{"type":"function","function":{"name":"f"}}]`); !strings.Contains(got, `"tool_choice":{"type":"auto"}`) {
		t.Errorf("auto body = %s, want tool_choice auto", got)
	}
	if !strings.Contains(logOut.String(), `forced_tool_choice \"auto\"`) {
		t.Errorf("no forced_tool_choice log line:\n%s", logOut.String())
	}
}

// The first token fetches run at once: each request waits for all of them,
// so a serial startup sees one in flight and times out.
func TestVertexFirstTokenFetchesConcurrent(t *testing.T) {
	const n = 3
	var (
		inflight, peak atomic.Int64
		all            = make(chan struct{})
		closeAll       sync.Once
	)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		cur := inflight.Add(1)
		defer inflight.Add(-1)
		for p := peak.Load(); cur > p && !peak.CompareAndSwap(p, cur); p = peak.Load() {
		}
		if cur == n {
			closeAll.Do(func() { close(all) })
		}
		select {
		case <-all:
		case <-time.After(2 * time.Second):
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"access_token":"tok","token_type":"Bearer","expires_in":3600}`)
	}))
	t.Cleanup(ts.Close)
	sa := writeFile(t, "sa.json", testSA(t, ts.URL))

	var b strings.Builder
	for i := range n {
		fmt.Fprintf(&b, "  vx%d:\n    type: vertex\n    project: test-project\n    credentials_file: %s\n    region: global\n", i, sa)
	}
	registry, err := loadProviders(t, b.String())
	if err != nil {
		t.Fatalf("registerProviders: %v", err)
	}
	if got := peak.Load(); got != n {
		t.Errorf("peak concurrent token fetches = %d, want %d", got, n)
	}
	for i := range n {
		if _, err := registry.Get(fmt.Sprintf("vx%d", i)); err != nil {
			t.Errorf("vx%d not registered: %v", i, err)
		}
	}
}

// Every failed vertex provider is reported, and none is registered.
func TestVertexFailuresAllReported(t *testing.T) {
	ts := newTokenServer(t)
	sa := writeFile(t, "sa.json", testSA(t, ts.URL))
	registry, err := loadProviders(t, fmt.Sprintf(`
  vx-good:
    type: vertex
    project: test-project
    credentials_file: %[1]s
    region: global
  vx-a:
    type: vertex
    credentials_file: %[1]s
    region: global
  vx-b:
    type: vertex
    project: test-project
    credentials_file: %[1]s
`, sa))
	if err == nil {
		t.Fatal("registerProviders succeeded")
	}
	for _, want := range []string{`"vx-a"`, `"vx-b"`} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not name %s", err, want)
		}
	}
	if _, err := registry.Get("vx-good"); err == nil {
		t.Error("vx-good registered although startup failed")
	}
}

func TestVertexFailedTokenFetchNotFatal(t *testing.T) {
	ts := newTokenServer(t)
	ts.status.Store(http.StatusInternalServerError)
	sa := writeFile(t, "sa.json", testSA(t, ts.URL))
	registry, err := loadProviders(t, fmt.Sprintf(`
  vx:
    type: vertex
    project: test-project
    credentials_file: %s
    region: global
`, sa))
	if err != nil {
		t.Fatalf("registerProviders: %v", err)
	}
	if _, err := registry.Get("vx"); err != nil {
		t.Fatalf("vx not registered after a failed token fetch: %v", err)
	}
}
