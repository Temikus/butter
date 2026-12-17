//go:build integration

package integration

import (
	"bytes"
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

	"github.com/aws/aws-sdk-go-v2/aws"

	"github.com/temikus/butter/internal/appkey"
	"github.com/temikus/butter/internal/cache"
	"github.com/temikus/butter/internal/config"
	"github.com/temikus/butter/internal/plugin"
	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/anthropic"
	"github.com/temikus/butter/internal/provider/bedrock"
	"github.com/temikus/butter/internal/provider/gemini"
	"github.com/temikus/butter/internal/provider/openai"
	"github.com/temikus/butter/internal/provider/openrouter"
	"github.com/temikus/butter/internal/provider/vertex"
	"github.com/temikus/butter/internal/proxy"
	"github.com/temikus/butter/internal/transport"
)

// ─── Butter Server Builder ───────────────────────────────────────────────────

// serverCfg holds options for building a Butter test server.
// Provider base URLs point at mock httptest servers, not real APIs.
type serverCfg struct {
	providers      map[string]string // provider name → mock base URL
	defaultProv    string
	modelRoutes    map[string][]string // model → ordered provider list
	failover       bool
	cacheEnabled   bool
	appKeysEnabled bool
	appKeyRequire  bool
	appKeyStore    *appkey.Store // set by build() when appKeysEnabled
	maxReqBytes    int64         // 0 → server default applies
	plugins        []plugin.Plugin
	vertex         map[string]vertex.Config // provider name → config
	bedrock        *bedrock.Config          // the "bedrock" provider, built with NewFromConfig
	logOut         io.Writer                // nil discards server logs
}

func newServerCfg() *serverCfg {
	return &serverCfg{
		providers:   make(map[string]string),
		modelRoutes: make(map[string][]string),
	}
}

func (c *serverCfg) withProvider(name, baseURL string) *serverCfg {
	c.providers[name] = baseURL
	return c
}

func (c *serverCfg) withDefault(name string) *serverCfg {
	c.defaultProv = name
	return c
}

func (c *serverCfg) withModel(model string, providers ...string) *serverCfg {
	c.modelRoutes[model] = providers
	return c
}

func (c *serverCfg) withFailover() *serverCfg {
	c.failover = true
	return c
}

func (c *serverCfg) withCache() *serverCfg {
	c.cacheEnabled = true
	return c
}

func (c *serverCfg) withMaxRequestBytes(n int64) *serverCfg {
	c.maxReqBytes = n
	return c
}

// withPlugin registers an already-initialised plugin on the test server.
func (c *serverCfg) withPlugin(p plugin.Plugin) *serverCfg {
	c.plugins = append(c.plugins, p)
	return c
}

// withVertex registers a type: vertex provider named name. Point
// cfg.BaseURL at a mockVertex and cfg.CredentialsFile at writeVertexSA.
func (c *serverCfg) withVertex(name string, cfg vertex.Config) *serverCfg {
	if c.vertex == nil {
		c.vertex = make(map[string]vertex.Config)
	}
	c.vertex[name] = cfg
	return c
}

// withBedrock registers the "bedrock" provider from cfg. Point cfg.AWS at a
// bedrocktest server with its AWSConfig. It replaces withProvider("bedrock", ...).
func (c *serverCfg) withBedrock(cfg bedrock.Config) *serverCfg {
	c.bedrock = &cfg
	return c
}

// withLogOutput sends server and provider logs, at debug level, to w.
func (c *serverCfg) withLogOutput(w io.Writer) *serverCfg {
	c.logOut = w
	return c
}

func (c *serverCfg) withAppKeys(requireKey bool) *serverCfg {
	c.appKeysEnabled = true
	c.appKeyRequire = requireKey
	return c
}

// build starts a Butter httptest.Server wired to the configured mock providers.
// The server is closed automatically when the test ends.
func (c *serverCfg) build(t testing.TB) *httptest.Server {
	t.Helper()

	logger := slog.New(slog.NewTextHandler(io.Discard, nil))
	if c.logOut != nil {
		logger = slog.New(slog.NewTextHandler(c.logOut, &slog.HandlerOptions{Level: slog.LevelDebug}))
	}
	httpClient := &http.Client{Timeout: 5 * time.Second}
	registry := provider.NewRegistry()

	provCfgs := make(map[string]config.ProviderConfig)
	for name, baseURL := range c.providers {
		provCfgs[name] = config.ProviderConfig{
			BaseURL: baseURL,
			Keys:    []config.KeyConfig{{Key: "test-key", Weight: 1}},
		}
		switch name {
		case "openai":
			registry.Register(openai.New(baseURL, httpClient))
		case "openrouter":
			registry.Register(openrouter.New(baseURL, httpClient))
		case "anthropic":
			registry.Register(anthropic.New(baseURL, httpClient))
		case "gemini":
			registry.Register(gemini.New(baseURL, httpClient))
		case "bedrock":
			registry.Register(bedrock.New(mockBedrockConfig(baseURL, httpClient), nil))
		}
	}

	// Vertex has no keys: the provider sends its own OAuth token.
	for name, vcfg := range c.vertex {
		vcfg.Name = name
		vcfg.Logger = logger
		p, err := vertex.New(vcfg, httpClient)
		if err != nil {
			t.Fatalf("vertex provider %q: %v", name, err)
		}
		t.Cleanup(func() { _ = p.Close() })
		registry.Register(p)
		provCfgs[name] = config.ProviderConfig{Type: "vertex", BaseURL: vcfg.BaseURL}
	}

	// Bedrock signs with the AWS credentials in cfg.AWS; it has no keys.
	if c.bedrock != nil {
		p, err := bedrock.NewFromConfig(*c.bedrock)
		if err != nil {
			t.Fatalf("bedrock provider: %v", err)
		}
		registry.Register(p)
		provCfgs["bedrock"] = config.ProviderConfig{}
	}

	models := make(map[string]config.ModelRoute)
	for model, provs := range c.modelRoutes {
		models[model] = config.ModelRoute{Providers: provs, Strategy: "priority"}
	}

	cfg := &config.Config{
		Server: config.ServerConfig{
			ReadTimeout:     5 * time.Second,
			WriteTimeout:    5 * time.Second,
			MaxRequestBytes: c.maxReqBytes,
		},
		Providers: provCfgs,
		Routing: config.RoutingConfig{
			DefaultProvider: c.defaultProv,
			Models:          models,
			Failover: config.FailoverConfig{
				Enabled:    c.failover,
				MaxRetries: 2,
				Backoff: config.BackoffConfig{
					Initial:    1 * time.Millisecond,
					Multiplier: 2.0,
					Max:        5 * time.Millisecond,
				},
				RetryOn: []int{429, 500, 502, 503, 504},
			},
		},
	}

	mgr := plugin.NewManager(logger)
	for _, p := range c.plugins {
		mgr.Register(p)
	}
	chain := plugin.NewChain(mgr, logger)
	engine := proxy.NewEngine(registry, cfg, logger, chain)

	if c.cacheEnabled {
		engine.SetCache(cache.NewMemory(100), 5*time.Minute)
	}

	var serverOpts []transport.Option
	if c.appKeysEnabled {
		c.appKeyStore = appkey.NewStore(slog.New(slog.NewTextHandler(io.Discard, nil)))
		serverOpts = append(serverOpts, transport.WithAppKeyStore(c.appKeyStore, "X-Butter-App-Key", c.appKeyRequire))
	}

	srv := transport.NewServer(&cfg.Server, engine, logger, chain, serverOpts...)
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	return ts
}

// ─── OpenAI-Compatible Mock Servers ─────────────────────────────────────────
//
// openaicompat providers append "/chat/completions" to their base URL, so
// mocks register handlers at "/chat/completions" (not "/v1/chat/completions").

// mockOpenAI returns a mock server for OpenAI-compatible providers.
// handler may be nil to use the default success response.
func mockOpenAI(t *testing.T, handler http.HandlerFunc) *httptest.Server {
	t.Helper()
	if handler == nil {
		handler = openAISuccess
	}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /chat/completions", handler)
	mux.HandleFunc("POST /embeddings", openAIEmbeddingsSuccess)
	// Catch-all for passthrough tests
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprintf(w, `{"path":%q}`, r.URL.Path)
	})
	ts := httptest.NewServer(mux)
	t.Cleanup(ts.Close)
	return ts
}

// mockCountingOpenAI returns a mock server that counts handler invocations.
func mockCountingOpenAI(t *testing.T, handler http.HandlerFunc) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	var count atomic.Int32
	wrapped := func(w http.ResponseWriter, r *http.Request) {
		count.Add(1)
		handler(w, r)
	}
	return mockOpenAI(t, wrapped), &count
}

func openAISuccess(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = fmt.Fprint(w, `{
		"id": "chatcmpl-test",
		"object": "chat.completion",
		"created": 1700000000,
		"model": "gpt-4o",
		"choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}],
		"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
	}`)
}

func openAIStream(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	f := w.(http.Flusher)
	for _, chunk := range []string{
		`data: {"id":"chatcmpl-s","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}`,
		`data: {"id":"chatcmpl-s","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}`,
		`data: {"id":"chatcmpl-s","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"!"},"finish_reason":"stop"}]}`,
		`data: [DONE]`,
	} {
		_, _ = fmt.Fprintf(w, "%s\n\n", chunk)
		f.Flush()
	}
}

func openAIStreamConditionalUsage(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	includeUsage := bytes.Contains(body, []byte(`"include_usage":true`))

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	f := w.(http.Flusher)

	chunks := []string{
		`data: {"id":"chatcmpl-s","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}`,
		`data: {"id":"chatcmpl-s","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}`,
	}
	if includeUsage {
		chunks = append(chunks,
			`data: {"id":"chatcmpl-s","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`)
	} else {
		chunks = append(chunks,
			`data: {"id":"chatcmpl-s","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"!"},"finish_reason":"stop"}]}`)
	}
	chunks = append(chunks, `data: [DONE]`)

	for _, chunk := range chunks {
		_, _ = fmt.Fprintf(w, "%s\n\n", chunk)
		f.Flush()
	}
}

func openAIEmbeddingsSuccess(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = fmt.Fprint(w, `{
		"object": "list",
		"data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
		"model": "text-embedding-3-small",
		"usage": {"prompt_tokens": 5, "total_tokens": 5}
	}`)
}

// errorHandler returns a handler that always responds with the given status.
func errorHandler(code int) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(code)
		_, _ = fmt.Fprintf(w, `{"error":{"message":"mock error","code":%d}}`, code)
	}
}

// waitForUsage polls /v1/app-keys/{key}/usage until pred returns true or the
// timeout elapses, then returns the matching snapshot. Replaces fixed-sleep
// gating on async RecordRequest goroutines, which is timing-dependent and
// flake-prone under load.
func waitForUsage(t *testing.T, butterURL, key string, pred func(*appkey.UsageSnapshot) bool) *appkey.UsageSnapshot {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	var lastSnap *appkey.UsageSnapshot
	for time.Now().Before(deadline) {
		resp, err := http.Get(butterURL + "/v1/app-keys/" + key + "/usage")
		if err == nil && resp.StatusCode == http.StatusOK {
			var snap appkey.UsageSnapshot
			decodeErr := json.NewDecoder(resp.Body).Decode(&snap)
			resp.Body.Close()
			if decodeErr == nil {
				lastSnap = &snap
				if pred(&snap) {
					return &snap
				}
			}
		} else if resp != nil {
			resp.Body.Close()
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("usage condition not satisfied within timeout; last snapshot: %+v", lastSnap)
	return nil
}

// ─── Anthropic Mock Server ───────────────────────────────────────────────────
//
// The anthropic provider appends "/messages" to its base URL.

func mockAnthropic(t *testing.T, handler http.HandlerFunc) *httptest.Server {
	t.Helper()
	if handler == nil {
		handler = anthropicSuccess
	}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /messages", handler)
	ts := httptest.NewServer(mux)
	t.Cleanup(ts.Close)
	return ts
}

func anthropicSuccess(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = fmt.Fprint(w, `{
		"id": "msg_test",
		"type": "message",
		"role": "assistant",
		"content": [{"type": "text", "text": "Hello!"}],
		"model": "claude-3-5-sonnet-20241022",
		"stop_reason": "end_turn",
		"usage": {"input_tokens": 10, "output_tokens": 5}
	}`)
}

// ─── Gemini Mock Server ───────────────────────────────────────────────────────
//
// Gemini uses model name in URL path: /v1beta/models/{model}:generateContent

func mockGemini(t *testing.T, handler http.HandlerFunc) *httptest.Server {
	t.Helper()
	if handler == nil {
		handler = geminiSuccess
	}
	mux := http.NewServeMux()
	// Gemini uses model name in URL path, match with wildcard.
	mux.HandleFunc("/", handler)
	ts := httptest.NewServer(mux)
	t.Cleanup(ts.Close)
	return ts
}

func geminiSuccess(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = fmt.Fprint(w, `{
		"candidates": [{
			"content": {"parts": [{"text": "Hello from Gemini!"}], "role": "model"},
			"finishReason": "STOP"
		}],
		"usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15}
	}`)
}

// geminiThinking replies with a live native body whose usageMetadata has
// thoughtsTokenCount (18 prompt, 2 candidates, 1801 thoughts, 1821 total).
func geminiThinking(t *testing.T) http.HandlerFunc {
	body := vertexFixture(t, "gemini-native-thinking.json")
	return func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(body)
	}
}

func geminiStream(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	f := w.(http.Flusher)
	for _, chunk := range []string{
		`data: {"candidates":[{"content":{"parts":[{"text":"Hello"}],"role":"model"}}]}`,
		`data: {"candidates":[{"content":{"parts":[{"text":" from Gemini!"}],"role":"model"},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":3,"totalTokenCount":8}}`,
	} {
		_, _ = fmt.Fprintf(w, "%s\n\n", chunk)
		f.Flush()
	}
}

func anthropicStream(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	f := w.(http.Flusher)
	for _, event := range []string{
		"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-3-5-sonnet-20241022\",\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}",
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}",
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello!\"}}",
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}",
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":5}}",
		"event: message_stop\ndata: {\"type\":\"message_stop\"}",
	} {
		_, _ = fmt.Fprintf(w, "%s\n\n", event)
		f.Flush()
	}
}

// ─── Bedrock Mock Server ─────────────────────────────────────────────────────
//
// The real bedrock provider, with the AWS SDK pointed at a local mock. The
// SDK signs with dummy credentials and does not retry, so each Butter
// attempt is one mock hit.

func mockBedrockConfig(baseURL string, client *http.Client) aws.Config {
	return aws.Config{
		Region:       "us-east-1",
		BaseEndpoint: aws.String(baseURL),
		HTTPClient:   client,
		Credentials: aws.CredentialsProviderFunc(func(context.Context) (aws.Credentials, error) {
			return aws.Credentials{AccessKeyID: "test", SecretAccessKey: "test"}, nil
		}),
		RetryMaxAttempts: 1,
	}
}

// mockBedrockUnavailable answers every InvokeModel call with 503.
func mockBedrockUnavailable(t testing.TB) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	var hits atomic.Int32
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Amzn-ErrorType", "ServiceUnavailableException")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = fmt.Fprint(w, `{"message":"mock bedrock unavailable"}`)
	}))
	t.Cleanup(ts.Close)
	return ts, &hits
}

// ─── Vertex Mock Servers ─────────────────────────────────────────────────────
//
// Replies are the live T0 bodies in internal/provider/vertex/testdata.

const vertexTestdata = "../../internal/provider/vertex/testdata"

// vertexFixture reads one T0 body.
func vertexFixture(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(vertexTestdata, name))
	if err != nil {
		t.Fatalf("reading vertex fixture: %v", err)
	}
	return b
}

// anthropicChatTestdata holds the Anthropic Messages bodies and streams the
// Claude chat translator's unit tests use; the Vertex mock serves them too.
const anthropicChatTestdata = "../../internal/provider/anthropicchat/testdata"

// anthropicChatFixture reads one of those bodies.
func anthropicChatFixture(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(anthropicChatTestdata, name))
	if err != nil {
		t.Fatalf("reading anthropicchat fixture: %v", err)
	}
	return b
}

var (
	vertexKeyOnce sync.Once
	vertexKeyPEM  []byte
)

// writeVertexSA writes service-account JSON whose token_uri is tokenURL and
// returns its path. The RSA key is generated at run time: no key material
// is committed, which secret scanning would flag.
func writeVertexSA(t testing.TB, tokenURL string) string {
	t.Helper()
	vertexKeyOnce.Do(func() {
		k, err := rsa.GenerateKey(rand.Reader, 2048)
		if err != nil {
			panic(err)
		}
		der, err := x509.MarshalPKCS8PrivateKey(k)
		if err != nil {
			panic(err)
		}
		vertexKeyPEM = pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der})
	})
	sa, err := json.Marshal(map[string]string{
		"type":           "service_account",
		"project_id":     "test-project",
		"private_key_id": "test-key-id",
		"private_key":    string(vertexKeyPEM),
		"client_email":   "butter-test@test-project.iam.gserviceaccount.com",
		"token_uri":      tokenURL,
	})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "sa.json")
	if err := os.WriteFile(path, sa, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

// vertexToken is the access token mockVertexToken issues.
const vertexToken = "mock-vertex-access-token-0123456789"

// mockVertexToken is an OAuth token endpoint. It requires the JWT-bearer
// grant and a three-part assertion, and counts fetches. It does not check
// the signature.
func mockVertexToken(t testing.TB) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	var hits atomic.Int32
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		if err := r.ParseForm(); err != nil ||
			r.PostForm.Get("grant_type") != "urn:ietf:params:oauth:grant-type:jwt-bearer" ||
			len(strings.Split(r.PostForm.Get("assertion"), ".")) != 3 {
			http.Error(w, `{"error":"invalid_request"}`, http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"access_token":%q,"token_type":"Bearer","expires_in":3600}`, vertexToken)
	}))
	t.Cleanup(ts.Close)
	return ts, &hits
}

// vertexCall is one request the Vertex mock received.
type vertexCall struct {
	Path   string
	Query  string
	Header http.Header
	Body   []byte
}

// vertexReplies are the bodies the Vertex mock sends.
type vertexReplies struct {
	chat, chatStream     []byte // OpenAI JSON and SSE
	claude, claudeStream []byte // Anthropic JSON and SSE
	embed                []byte // :predict JSON
	status               int    // non-zero: reply with this status and an error body
}

// vertexUpstream is a mock Vertex API for any project and location: the
// OpenAI-compatible chat endpoint, Claude rawPredict and streamRawPredict,
// and :predict embeddings.
type vertexUpstream struct {
	*httptest.Server
	mu      sync.Mutex
	calls   []vertexCall
	noLog   bool // benchmarks set it so calls does not grow with b.N
	replies vertexReplies
}

func mockVertex(t testing.TB) *vertexUpstream {
	t.Helper()
	u := &vertexUpstream{replies: vertexReplies{
		chat:         vertexFixture(t, "gemini-stop.json"),
		chatStream:   vertexFixture(t, "gemini-stream-usage.sse"),
		claude:       vertexFixture(t, "claude-message.json"),
		claudeStream: vertexFixture(t, "claude-stream.sse"),
		embed:        vertexFixture(t, "embed-gemini-embedding-001.json"),
	}}
	u.Server = httptest.NewServer(http.HandlerFunc(u.serve))
	t.Cleanup(u.Close)
	return u
}

func (u *vertexUpstream) serve(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	u.mu.Lock()
	if !u.noLog {
		u.calls = append(u.calls, vertexCall{Path: r.URL.Path, Query: r.URL.RawQuery, Header: r.Header.Clone(), Body: body})
	}
	rep := u.replies
	u.mu.Unlock()

	if r.Method != http.MethodPost || !strings.HasPrefix(r.URL.Path, "/v1/projects/") {
		http.Error(w, `{"error":{"code":404,"status":"NOT_FOUND"}}`, http.StatusNotFound)
		return
	}
	if rep.status != 0 {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(rep.status)
		_, _ = fmt.Fprintf(w, `{"error":{"code":%d,"message":"mock vertex error","status":"UNAVAILABLE"}}`, rep.status)
		return
	}
	var reply []byte
	sse := false
	switch p := r.URL.Path; {
	case strings.HasSuffix(p, "/endpoints/openapi/chat/completions"):
		sse = bytes.Contains(body, []byte(`"stream":true`))
		reply = rep.chat
		if sse {
			reply = rep.chatStream
		}
	case strings.HasSuffix(p, ":rawPredict"):
		reply = rep.claude
	case strings.HasSuffix(p, ":streamRawPredict"):
		sse, reply = true, rep.claudeStream
	case strings.HasSuffix(p, ":predict"):
		reply = rep.embed
	default:
		http.Error(w, `{"error":{"code":404,"status":"NOT_FOUND"}}`, http.StatusNotFound)
		return
	}
	if sse {
		writeSSE(w, reply)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(reply)
}

// writeSSE sends body one event at a time, flushing after each.
func writeSSE(w http.ResponseWriter, body []byte) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	f, _ := w.(http.Flusher)
	for _, ev := range bytes.SplitAfter(body, []byte("\n\n")) {
		if len(ev) == 0 {
			continue
		}
		_, _ = w.Write(ev)
		if f != nil {
			f.Flush()
		}
	}
}

// Calls returns a copy of the requests received so far.
func (u *vertexUpstream) Calls() []vertexCall {
	u.mu.Lock()
	defer u.mu.Unlock()
	return append([]vertexCall(nil), u.calls...)
}

// stopLogging stops recording calls.
func (u *vertexUpstream) stopLogging() {
	u.mu.Lock()
	defer u.mu.Unlock()
	u.noLog = true
}

// setReplies changes the replies for later requests.
func (u *vertexUpstream) setReplies(fn func(r *vertexReplies)) {
	u.mu.Lock()
	defer u.mu.Unlock()
	fn(&u.replies)
}
