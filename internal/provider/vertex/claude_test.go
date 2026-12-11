package vertex

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/temikus/butter/internal/provider"
)

// claudeUpstream is a mock Vertex publisher endpoint. It records each
// request and answers with status, contentType and body.
type claudeUpstream struct {
	*httptest.Server
	mu          sync.Mutex
	reqs        []*http.Request
	bodies      [][]byte
	status      int
	contentType string
	body        []byte
}

func newClaudeUpstream(t testing.TB, status int, contentType string, body []byte) *claudeUpstream {
	t.Helper()
	u := &claudeUpstream{status: status, contentType: contentType, body: body}
	u.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		u.mu.Lock()
		u.reqs = append(u.reqs, r.Clone(context.Background()))
		u.bodies = append(u.bodies, b)
		u.mu.Unlock()
		w.Header().Set("Content-Type", u.contentType)
		w.WriteHeader(u.status)
		_, _ = w.Write(u.body)
	}))
	t.Cleanup(u.Close)
	return u
}

func (u *claudeUpstream) calls() int {
	u.mu.Lock()
	defer u.mu.Unlock()
	return len(u.reqs)
}

func (u *claudeUpstream) last(t testing.TB) (*http.Request, map[string]json.RawMessage) {
	t.Helper()
	u.mu.Lock()
	defer u.mu.Unlock()
	if len(u.reqs) == 0 {
		t.Fatal("upstream not called")
	}
	var body map[string]json.RawMessage
	if err := json.Unmarshal(u.bodies[len(u.bodies)-1], &body); err != nil {
		t.Fatalf("upstream body is not a JSON object: %v", err)
	}
	return u.reqs[len(u.reqs)-1], body
}

// closeTracker records whether response bodies were closed.
type closeTracker struct {
	base   http.RoundTripper
	opened atomic.Int64
	closed atomic.Int64
}

func (c *closeTracker) RoundTrip(r *http.Request) (*http.Response, error) {
	resp, err := c.base.RoundTrip(r)
	if err != nil {
		return nil, err
	}
	c.opened.Add(1)
	resp.Body = &trackedBody{ReadCloser: resp.Body, closed: &c.closed}
	return resp, nil
}

type trackedBody struct {
	io.ReadCloser
	closed *atomic.Int64
	once   sync.Once
}

func (b *trackedBody) Close() error {
	b.once.Do(func() { b.closed.Add(1) })
	return b.ReadCloser.Close()
}

func readFixture(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// claudeConfig returns a provider config with Claude aliases on us-east5,
// pointed at baseURL.
func claudeConfig(t testing.TB, ts *tokenServer, baseURL string) Config {
	t.Helper()
	cfg := baseConfig(t, ts)
	cfg.BaseURL = baseURL
	cfg.Region = "global"
	cfg.Models = map[string]ModelConfig{
		"claude-coach":     {ID: "claude-sonnet-4-6", Region: "us-east5"},
		"claude-haiku":     {ID: "anthropic/claude-haiku-4-5@20251001", Region: "us-east5"},
		"claude-dated":     {ID: "claude-haiku-4-5-20251001"},
		"claude-drop":      {ID: "claude-sonnet-4-6", DropParams: []string{"metadata", "top_k"}},
		"gemini-flash":     {ID: "gemini-3.5-flash"},
		"partner-anything": {ID: "mistralai/mistral-large"},
	}
	return cfg
}

func claudeBody(t testing.TB, fields map[string]any) []byte {
	t.Helper()
	body := map[string]any{
		"max_tokens": 16,
		"messages":   []map[string]string{{"role": "user", "content": "Hi"}},
	}
	for k, v := range fields {
		if v == nil {
			delete(body, k)
			continue
		}
		body[k] = v
	}
	b, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestClaudeURLAndAction(t *testing.T) {
	ts := newTokenServer(t)
	up := newClaudeUpstream(t, http.StatusOK, "application/json", []byte(`{}`))
	p := newTestProvider(t, claudeConfig(t, ts, up.URL))

	tests := []struct {
		name   string
		model  string
		stream any
		want   string
	}{
		{"non-stream", "claude-coach", nil, "/v1/projects/test-project/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-6:rawPredict"},
		{"stream false", "claude-coach", false, "/v1/projects/test-project/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-6:rawPredict"},
		{"stream true", "claude-coach", true, "/v1/projects/test-project/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-6:streamRawPredict"},
		{"provider default location", "claude-dated", true, "/v1/projects/test-project/locations/global/publishers/anthropic/models/claude-haiku-4-5-20251001:streamRawPredict"},
		{"publisher prefix and @date", "claude-haiku", nil, "/v1/projects/test-project/locations/us-east5/publishers/anthropic/models/claude-haiku-4-5@20251001:rawPredict"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body := claudeBody(t, map[string]any{"model": tt.model, "stream": tt.stream})
			resp, err := p.HandleAnthropicNative(context.Background(), body, http.Header{})
			if err != nil {
				t.Fatalf("HandleAnthropicNative: %v", err)
			}
			_ = resp.Body.Close()
			req, _ := up.last(t)
			if req.Method != http.MethodPost {
				t.Errorf("method = %s, want POST", req.Method)
			}
			if got := req.URL.EscapedPath(); got != tt.want {
				t.Errorf("path = %q, want %q", got, tt.want)
			}
			if req.URL.RawQuery != "" {
				t.Errorf("query = %q, want none", req.URL.RawQuery)
			}
		})
	}
}

func TestClaudeEscapedModelName(t *testing.T) {
	ts := newTokenServer(t)
	up := newClaudeUpstream(t, http.StatusOK, "application/json", []byte(`{}`))
	p := newTestProvider(t, claudeConfig(t, ts, up.URL))

	resp, err := p.HandleAnthropicNative(context.Background(), []byte(`{"model":"claude-coach","stream":true,"max_tokens":1}`), http.Header{})
	if err != nil {
		t.Fatalf("HandleAnthropicNative: %v", err)
	}
	_ = resp.Body.Close()
	req, _ := up.last(t)
	if want := "/v1/projects/test-project/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-6:streamRawPredict"; req.URL.EscapedPath() != want {
		t.Errorf("path = %q, want %q", req.URL.EscapedPath(), want)
	}
}

func TestClaudeBodyRewrite(t *testing.T) {
	ts := newTokenServer(t)
	up := newClaudeUpstream(t, http.StatusOK, "application/json", []byte(`{}`))
	p := newTestProvider(t, claudeConfig(t, ts, up.URL))

	t.Run("model removed, version set, stream kept", func(t *testing.T) {
		body := claudeBody(t, map[string]any{"model": "claude-coach", "stream": true, "system": "Be brief."})
		resp, err := p.HandleAnthropicNative(context.Background(), body, http.Header{})
		if err != nil {
			t.Fatalf("HandleAnthropicNative: %v", err)
		}
		_ = resp.Body.Close()
		_, got := up.last(t)
		if _, ok := got["model"]; ok {
			t.Error("model forwarded")
		}
		if v := string(got["anthropic_version"]); v != `"vertex-2023-10-16"` {
			t.Errorf("anthropic_version = %s, want \"vertex-2023-10-16\"", v)
		}
		if v := string(got["stream"]); v != "true" {
			t.Errorf("stream = %s, want true", v)
		}
		for _, k := range []string{"max_tokens", "messages", "system"} {
			if _, ok := got[k]; !ok {
				t.Errorf("%s dropped", k)
			}
		}
	})

	t.Run("client anthropic_version kept", func(t *testing.T) {
		body := claudeBody(t, map[string]any{"model": "claude-coach", "anthropic_version": "vertex-2099-01-01"})
		resp, err := p.HandleAnthropicNative(context.Background(), body, http.Header{})
		if err != nil {
			t.Fatalf("HandleAnthropicNative: %v", err)
		}
		_ = resp.Body.Close()
		_, got := up.last(t)
		if v := string(got["anthropic_version"]); v != `"vertex-2099-01-01"` {
			t.Errorf("anthropic_version = %s, want the client's value", v)
		}
	})

	t.Run("drop_params removed", func(t *testing.T) {
		body := claudeBody(t, map[string]any{"model": "claude-drop", "metadata": map[string]string{"user_id": "u"}, "top_k": 5, "temperature": 0})
		resp, err := p.HandleAnthropicNative(context.Background(), body, http.Header{})
		if err != nil {
			t.Fatalf("HandleAnthropicNative: %v", err)
		}
		_ = resp.Body.Close()
		_, got := up.last(t)
		for _, k := range []string{"metadata", "top_k"} {
			if _, ok := got[k]; ok {
				t.Errorf("%s forwarded, want dropped", k)
			}
		}
		if _, ok := got["temperature"]; !ok {
			t.Error("temperature dropped, want kept")
		}
	})

	t.Run("caller body not modified", func(t *testing.T) {
		body := claudeBody(t, map[string]any{"model": "claude-coach"})
		orig := bytes.Clone(body)
		resp, err := p.HandleAnthropicNative(context.Background(), body, http.Header{})
		if err != nil {
			t.Fatalf("HandleAnthropicNative: %v", err)
		}
		_ = resp.Body.Close()
		if !bytes.Equal(body, orig) {
			t.Error("caller body mutated")
		}
	})
}

func TestClaudeUnlistedModelID(t *testing.T) {
	ts := newTokenServer(t)
	up := newClaudeUpstream(t, http.StatusOK, "application/json", []byte(`{}`))
	cfg := claudeConfig(t, ts, up.URL)
	cfg.AllowUnlistedModels = true
	p := newTestProvider(t, cfg)

	tests := []struct {
		model, wantID string
	}{
		{"claude-haiku-4-5-20251001", "claude-haiku-4-5@20251001"},
		{"anthropic/claude-haiku-4-5-20251001", "claude-haiku-4-5@20251001"},
		{"claude-haiku-4-5@20251001", "claude-haiku-4-5@20251001"},
		{"claude-sonnet-4-6", "claude-sonnet-4-6"},
		{"claude-3-5-sonnet-v2-2024102", "claude-3-5-sonnet-v2-2024102"}, // 7 digits: not a date
		{"claude-x-2024102a", "claude-x-2024102a"},
		// A listed alias keeps its configured id, dated or not.
		{"claude-dated", "claude-haiku-4-5-20251001"},
	}
	for _, tt := range tests {
		t.Run(tt.model, func(t *testing.T) {
			resp, err := p.HandleAnthropicNative(context.Background(), claudeBody(t, map[string]any{"model": tt.model}), http.Header{})
			if err != nil {
				t.Fatalf("HandleAnthropicNative: %v", err)
			}
			_ = resp.Body.Close()
			req, _ := up.last(t)
			want := "/v1/projects/test-project/locations/global/publishers/anthropic/models/" + tt.wantID + ":rawPredict"
			if got := req.URL.EscapedPath(); got != want {
				t.Errorf("path = %q, want %q", got, want)
			}
		})
	}
}

func TestClaudeRefusedWithoutUpstreamCall(t *testing.T) {
	ts := newTokenServer(t)
	up := newClaudeUpstream(t, http.StatusOK, "application/json", []byte(`{}`))
	p := newTestProvider(t, claudeConfig(t, ts, up.URL))

	tests := []struct {
		name string
		body []byte
		want int
	}{
		{"unlisted model", claudeBody(t, map[string]any{"model": "claude-sonnet-4-6"}), http.StatusNotFound},
		{"google publisher", claudeBody(t, map[string]any{"model": "gemini-flash"}), http.StatusBadRequest},
		{"other publisher", claudeBody(t, map[string]any{"model": "partner-anything"}), http.StatusBadRequest},
		{"missing model", claudeBody(t, nil), http.StatusBadRequest},
		{"model not a string", []byte(`{"model":42,"max_tokens":16}`), http.StatusBadRequest},
		{"stream not a bool", []byte(`{"model":"claude-coach","stream":"yes"}`), http.StatusBadRequest},
		{"invalid JSON", []byte(`{"model":`), http.StatusBadRequest},
		{"not an object", []byte(`["claude-coach"]`), http.StatusBadRequest},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			resp, err := p.HandleAnthropicNative(context.Background(), tt.body, http.Header{})
			if resp != nil {
				_ = resp.Body.Close()
				t.Fatal("got a response, want an error")
			}
			var pe *provider.ProviderError
			if !errors.As(err, &pe) || pe.StatusCode != tt.want {
				t.Fatalf("err = %v, want ProviderError %d", err, tt.want)
			}
			if !strings.Contains(pe.Message, `"vertex-test"`) {
				t.Errorf("message %q does not name the provider", pe.Message)
			}
		})
	}
	if n := up.calls(); n != 0 {
		t.Errorf("upstream called %d times, want 0", n)
	}
}

func TestClaudeHeaders(t *testing.T) {
	ts := newTokenServer(t)
	up := newClaudeUpstream(t, http.StatusOK, "application/json", []byte(`{}`))
	p := newTestProvider(t, claudeConfig(t, ts, up.URL))

	h := http.Header{}
	h.Set("Authorization", "Bearer client-secret")
	h.Set("X-Api-Key", "client-key")
	h.Set("X-Goog-Api-Key", "client-goog-key")
	h.Set("X-Goog-User-Project", "other-project")
	h.Set("Cookie", "session=client")
	h.Set("Anthropic-Version", "2023-06-01")
	h.Set("Content-Type", "text/plain")
	h.Set("X-Custom", "client")
	h.Add("Anthropic-Beta", "prompt-caching-2024-07-31")
	h.Add("Anthropic-Beta", "context-1m-2025-08-07")
	orig := h.Clone()

	resp, err := p.HandleAnthropicNative(context.Background(), claudeBody(t, map[string]any{"model": "claude-coach"}), h)
	if err != nil {
		t.Fatalf("HandleAnthropicNative: %v", err)
	}
	_ = resp.Body.Close()

	req, _ := up.last(t)
	if got := req.Header.Get("Authorization"); got != "Bearer tok-1" {
		t.Errorf("Authorization = %q, want the provider token", got)
	}
	if got := req.Header.Get("Content-Type"); got != "application/json" {
		t.Errorf("Content-Type = %q, want application/json", got)
	}
	if got := req.Header.Values("Anthropic-Beta"); len(got) != 2 || got[0] != "prompt-caching-2024-07-31" || got[1] != "context-1m-2025-08-07" {
		t.Errorf("Anthropic-Beta = %q, want both client values", got)
	}
	for _, k := range []string{"X-Api-Key", "X-Goog-Api-Key", "X-Goog-User-Project", "Cookie", "Anthropic-Version", "X-Custom"} {
		if v := req.Header.Get(k); v != "" {
			t.Errorf("%s forwarded: %q", k, v)
		}
	}
	for k, v := range orig {
		if got := h.Values(k); fmt.Sprint(got) != fmt.Sprint(v) {
			t.Errorf("caller header %s changed to %q", k, got)
		}
	}
}

func TestClaudeRelaysResponseBytes(t *testing.T) {
	tests := []struct {
		name, fixture, contentType string
		stream                     bool
	}{
		{"message", "claude-message.json", "application/json", false},
		{"stream", "claude-stream.sse", "text/event-stream", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ts := newTokenServer(t)
			want := readFixture(t, tt.fixture)
			up := newClaudeUpstream(t, http.StatusOK, tt.contentType, want)
			p := newTestProvider(t, claudeConfig(t, ts, up.URL))

			resp, err := p.HandleAnthropicNative(context.Background(), claudeBody(t, map[string]any{"model": "claude-haiku", "stream": tt.stream}), http.Header{})
			if err != nil {
				t.Fatalf("HandleAnthropicNative: %v", err)
			}
			defer func() { _ = resp.Body.Close() }()
			if resp.StatusCode != http.StatusOK {
				t.Errorf("status = %d, want 200", resp.StatusCode)
			}
			if got := resp.Header.Get("Content-Type"); got != tt.contentType {
				t.Errorf("Content-Type = %q, want %q", got, tt.contentType)
			}
			got, err := io.ReadAll(resp.Body)
			if err != nil {
				t.Fatalf("reading body: %v", err)
			}
			if !bytes.Equal(got, want) {
				t.Errorf("body not relayed byte for byte:\ngot  %q\nwant %q", got, want)
			}
		})
	}
}

func TestClaudeUpstreamErrors(t *testing.T) {
	tests := []struct {
		name   string
		status int
		body   []byte
	}{
		{"not found", http.StatusNotFound, nil},
		{"rate limited", http.StatusTooManyRequests, []byte(`{"error":{"code":429,"message":"Resource exhausted","status":"RESOURCE_EXHAUSTED"}}`)},
		{"overloaded", 529, []byte(`{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`)},
		{"server error", http.StatusInternalServerError, []byte(`{"error":{"code":500,"message":"Internal error"}}`)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body := tt.body
			if body == nil {
				body = readFixture(t, "claude-not-found.json")
			}
			ts := newTokenServer(t)
			up := newClaudeUpstream(t, tt.status, "application/json", body)
			tracker := &closeTracker{base: http.DefaultTransport}
			p, err := New(claudeConfig(t, ts, up.URL), &http.Client{Transport: tracker})
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			t.Cleanup(func() { _ = p.Close() })
			// The first token fetch also goes through tracker.
			waitFor(t, func() bool { return tracker.opened.Load() == tracker.closed.Load() && tracker.opened.Load() >= 1 })

			resp, err := p.HandleAnthropicNative(context.Background(), claudeBody(t, map[string]any{"model": "claude-coach", "stream": true}), http.Header{})
			if resp != nil {
				t.Fatal("got a response, want an error")
			}
			var pe *provider.ProviderError
			if !errors.As(err, &pe) || pe.StatusCode != tt.status {
				t.Fatalf("err = %v, want ProviderError %d", err, tt.status)
			}
			if !strings.Contains(pe.Message, string(bytes.TrimSpace(body))[:20]) {
				t.Errorf("message %q does not carry the upstream error", pe.Message)
			}
			if o, c := tracker.opened.Load(), tracker.closed.Load(); o != c {
				t.Errorf("%d bodies opened, %d closed", o, c)
			}
		})
	}
}

func TestClaudeSuccessLeavesBodyOpen(t *testing.T) {
	ts := newTokenServer(t)
	up := newClaudeUpstream(t, http.StatusOK, "text/event-stream", readFixture(t, "claude-stream.sse"))
	tracker := &closeTracker{base: http.DefaultTransport}
	p, err := New(claudeConfig(t, ts, up.URL), &http.Client{Transport: tracker})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(func() { _ = p.Close() })
	waitFor(t, func() bool { return tracker.opened.Load() == tracker.closed.Load() && tracker.opened.Load() >= 1 })
	before := tracker.closed.Load()

	resp, err := p.HandleAnthropicNative(context.Background(), claudeBody(t, map[string]any{"model": "claude-coach", "stream": true}), http.Header{})
	if err != nil {
		t.Fatalf("HandleAnthropicNative: %v", err)
	}
	if tracker.closed.Load() != before {
		t.Fatal("body closed before the caller read it")
	}
	if _, err := io.ReadAll(resp.Body); err != nil {
		t.Fatalf("reading body: %v", err)
	}
	_ = resp.Body.Close()
}

func TestClaudeNoToken503(t *testing.T) {
	ts := newTokenServer(t)
	ts.status.Store(http.StatusInternalServerError)
	up := newClaudeUpstream(t, http.StatusOK, "application/json", []byte(`{}`))
	p := newTestProvider(t, claudeConfig(t, ts, up.URL))

	_, err := p.HandleAnthropicNative(context.Background(), claudeBody(t, map[string]any{"model": "claude-coach"}), http.Header{})
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("err = %v, want ProviderError 503", err)
	}
	if n := up.calls(); n != 0 {
		t.Errorf("upstream called %d times without a token", n)
	}
}

func TestClaudeTransportErrorIs502WithoutToken(t *testing.T) {
	ts := newTokenServer(t)
	dead := httptest.NewServer(http.NotFoundHandler())
	dead.Close()
	p := newTestProvider(t, claudeConfig(t, ts, dead.URL))
	tok, err := p.tokens.token()
	if err != nil {
		t.Fatalf("token: %v", err)
	}

	_, err = p.HandleAnthropicNative(context.Background(), claudeBody(t, map[string]any{"model": "claude-coach"}), http.Header{})
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadGateway {
		t.Fatalf("err = %v, want ProviderError 502", err)
	}
	if strings.Contains(err.Error(), tok.raw) {
		t.Errorf("error %q contains the token", err)
	}
}

// claudeBenchBody mirrors the bedrock package's benchBody, so the two
// body-prep benchmarks compare like with like.
func claudeBenchBody(turns int) []byte {
	type message struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	}
	msgs := make([]message, 0, turns)
	for i := 0; i < turns; i++ {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		msgs = append(msgs, message{
			Role:    role,
			Content: fmt.Sprintf("Turn %d: summarise the trade-offs of a write-behind cache in under 200 words.", i),
		})
	}
	body, err := json.Marshal(struct {
		Model     string    `json:"model"`
		Stream    bool      `json:"stream"`
		MaxTokens int       `json:"max_tokens"`
		System    string    `json:"system"`
		Messages  []message `json:"messages"`
	}{
		Model:     "claude-coach",
		Stream:    true,
		MaxTokens: 1024,
		System:    "You are a concise assistant.",
		Messages:  msgs,
	})
	if err != nil {
		panic(err)
	}
	return body
}

// BenchmarkPrepareClaudeBody covers all work HandleAnthropicNative does
// before the HTTP call: one parse, alias lookup, publisherURL and the
// re-marshal. Compare with bedrock's BenchmarkPrepareBedrockBody.
func BenchmarkPrepareClaudeBody(b *testing.B) {
	ts := newTokenServer(b)
	p := newTestProvider(b, claudeConfig(b, ts, "http://127.0.0.1:1"))
	sizes := []struct {
		name  string
		turns int
	}{
		{"small", 1},
		{"typical", 8},
		{"large", 64},
	}
	for _, size := range sizes {
		body := claudeBenchBody(size.turns)
		b.Run(fmt.Sprintf("%s_%dB", size.name, len(body)), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(body)))
			for b.Loop() {
				if _, _, err := p.prepareClaude(body); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// An escaped model name decodes before the alias lookup.
func TestPrepareClaudeEscapedModel(t *testing.T) {
	ts := newTokenServer(t)
	p := newTestProvider(t, claudeConfig(t, ts, "http://vertex.test"))
	url, out, err := p.prepareClaude([]byte(`{"model":"claude-\u0063oach","stream":true,"max_tokens":1,"messages":[]}`))
	if err != nil {
		t.Fatal(err)
	}
	if want := p.models["claude-coach"].publisherURL("streamRawPredict"); url != want {
		t.Errorf("url = %q, want %q", url, want)
	}
	if !bytes.Contains(out, []byte(`"anthropic_version":"vertex-2023-10-16"`)) || bytes.Contains(out, []byte(`"model"`)) {
		t.Errorf("body = %s", out)
	}
}

// BenchmarkPrepareClaudeBodyUnlisted is the typical body under
// allow_unlisted_models, with a dated ID that atDate rewrites.
func BenchmarkPrepareClaudeBodyUnlisted(b *testing.B) {
	ts := newTokenServer(b)
	cfg := claudeConfig(b, ts, "http://127.0.0.1:1")
	cfg.AllowUnlistedModels = true
	p := newTestProvider(b, cfg)
	body := bytes.Replace(claudeBenchBody(8), []byte(`"claude-coach"`), []byte(`"claude-haiku-4-5-20251001"`), 1)
	b.ReportAllocs()
	b.SetBytes(int64(len(body)))
	for b.Loop() {
		if _, _, err := p.prepareClaude(body); err != nil {
			b.Fatal(err)
		}
	}
}
