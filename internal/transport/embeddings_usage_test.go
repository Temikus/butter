package transport_test

import (
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/temikus/butter/internal/appkey"
	"github.com/temikus/butter/internal/config"
	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/openrouter"
	"github.com/temikus/butter/internal/proxy"
	"github.com/temikus/butter/internal/transport"
)

const embeddingsUsageResponse = `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2]}],"model":"text-embedding-3-small","usage":{"prompt_tokens":8,"total_tokens":8}}`

// setupEmbeddingsUsageServer serves /v1/embeddings through the openrouter
// provider with an app-key store holding one provisioned key.
func setupEmbeddingsUsageServer(t *testing.T, key string) (*httptest.Server, *appkey.Store) {
	t.Helper()

	mockProvider := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/embeddings" {
			http.Error(w, "not found", http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, embeddingsUsageResponse)
	}))
	t.Cleanup(mockProvider.Close)

	cfg := &config.Config{
		Server: config.ServerConfig{Address: ":0", ReadTimeout: 5 * time.Second, WriteTimeout: 30 * time.Second},
		Providers: map[string]config.ProviderConfig{
			"openrouter": {BaseURL: mockProvider.URL, Keys: []config.KeyConfig{{Key: "test-key", Weight: 1}}},
		},
		Routing: config.RoutingConfig{DefaultProvider: "openrouter"},
	}
	logger := slog.New(slog.NewJSONHandler(io.Discard, nil))
	registry := provider.NewRegistry()
	registry.Register(openrouter.New(mockProvider.URL, nil))

	store := appkey.NewStore(logger)
	store.Provision(key, "test")

	engine := proxy.NewEngine(registry, cfg, logger, nil)
	srv := transport.NewServer(&cfg.Server, engine, logger, nil,
		transport.WithAppKeyStore(store, "X-Butter-App-Key", false))
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	return ts, store
}

func postEmbeddings(t *testing.T, url, key string) {
	t.Helper()
	req, _ := http.NewRequest("POST", url+"/v1/embeddings", strings.NewReader(
		`{"model":"text-embedding-3-small","input":"hello world"}`))
	req.Header.Set("Content-Type", "application/json")
	if key != "" {
		req.Header.Set("X-Butter-App-Key", key)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("request failed: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", resp.StatusCode, body)
	}
	if string(body) != embeddingsUsageResponse {
		t.Errorf("response body changed: %s", body)
	}
}

func TestEmbeddings_UsageTracking(t *testing.T) {
	const key = "btr_embedusage000000000a"
	ts, store := setupEmbeddingsUsageServer(t, key)

	postEmbeddings(t, ts.URL, key)

	snap := waitForUsage(t, store, key, func(s *appkey.UsageSnapshot) bool {
		m := s.Models["text-embedding-3-small"]
		return m != nil && m.PromptTokens > 0
	})
	if snap.TotalRequests != 1 {
		t.Fatalf("expected total_requests=1, got snapshot=%+v", snap)
	}
	if snap.NonStreamRequests != 1 || snap.StreamRequests != 0 {
		t.Errorf("expected 1 non-stream and 0 stream requests, got %d and %d", snap.NonStreamRequests, snap.StreamRequests)
	}
	model, ok := snap.Models["text-embedding-3-small"]
	if !ok {
		t.Fatalf("expected per-model entry for text-embedding-3-small, got %v", snap.Models)
	}
	if model.Requests != 1 {
		t.Errorf("expected model requests=1, got %d", model.Requests)
	}
	if model.PromptTokens != 8 {
		t.Errorf("expected prompt_tokens=8, got %d", model.PromptTokens)
	}
	if model.CompletionTokens != 0 {
		t.Errorf("expected completion_tokens=0, got %d", model.CompletionTokens)
	}
}

func TestEmbeddings_NoKeyRecordsNothing(t *testing.T) {
	const key = "btr_embedusage000000000b"
	ts, store := setupEmbeddingsUsageServer(t, key)

	postEmbeddings(t, ts.URL, "")
	// A keyed request afterwards is the barrier: once it is recorded, the
	// counts show whether the keyless one was recorded too.
	postEmbeddings(t, ts.URL, key)

	snap := waitForUsage(t, store, key, func(s *appkey.UsageSnapshot) bool {
		m := s.Models["text-embedding-3-small"]
		return m != nil && m.PromptTokens > 0
	})
	if snap.TotalRequests != 1 {
		t.Errorf("expected only the keyed request recorded, got total_requests=%d", snap.TotalRequests)
	}
	if m := snap.Models["text-embedding-3-small"]; m == nil || m.Requests != 1 || m.PromptTokens != 8 {
		t.Errorf("expected one model request with 8 prompt tokens, got %+v", m)
	}
}
