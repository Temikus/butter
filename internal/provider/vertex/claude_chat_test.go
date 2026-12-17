package vertex

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/anthropicchat"
	"github.com/temikus/butter/internal/provider/oaichat"
)

// The upstream fixtures are anthropicchat's, written by hand from the
// Messages API shapes on Anthropic's "Claude on Vertex AI", "Streaming"
// and "Handling stop reasons" pages.
const chatTestdata = "../anthropicchat/testdata/"

func chatFixture(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(chatTestdata + name)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func intp(n int) *int { return &n }

// claudeChatProvider serves claudeConfig's aliases from up, with mutate
// applied to the config first.
func claudeChatProvider(t testing.TB, up *claudeUpstream, mutate func(*Config)) *Provider {
	t.Helper()
	cfg := claudeConfig(t, newTokenServer(t), up.URL)
	if mutate != nil {
		mutate(&cfg)
	}
	return newTestProvider(t, cfg)
}

const chatHi = `{"model":"claude-coach","messages":[{"role":"user","content":"Hi"}]}`

// upstreamMaxTokens is max_tokens in the last body up received.
func upstreamMaxTokens(t testing.TB, up *claudeUpstream) string {
	t.Helper()
	_, body := up.last(t)
	return string(body["max_tokens"])
}

func TestClaudeChatNonStreaming(t *testing.T) {
	up := newClaudeUpstream(t, http.StatusOK, "application/json", chatFixture(t, "response-text.json"))
	p := claudeChatProvider(t, up, nil)
	req := chatReq("claude-coach", chatHi)
	req.APIKey = "client-key"

	resp, err := p.ChatCompletion(context.Background(), req)
	if err != nil {
		t.Fatalf("ChatCompletion: %v", err)
	}
	r, body := up.last(t)
	if want := "/v1/projects/test-project/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-6:rawPredict"; r.URL.Path != want {
		t.Errorf("path = %s, want %s", r.URL.Path, want)
	}
	if got := r.Header.Get("Authorization"); !strings.HasPrefix(got, "Bearer tok-") {
		t.Errorf("Authorization = %q, want the provider token", got)
	}
	if strings.Contains(fmt.Sprint(r.Header), "client-key") {
		t.Errorf("client credential sent upstream: %v", r.Header)
	}
	if v := string(body["anthropic_version"]); v != `"vertex-2023-10-16"` {
		t.Errorf("anthropic_version = %s", v)
	}
	for _, k := range []string{"model", "stream"} {
		if _, ok := body[k]; ok {
			t.Errorf("upstream body has %q: %s", k, body[k])
		}
	}

	want, err := anthropicchat.TranslateResponse(chatFixture(t, "response-text.json"), "claude-coach")
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != http.StatusOK || !bytes.Equal(resp.RawBody, want) {
		t.Errorf("response %d %s\nwant %s", resp.StatusCode, resp.RawBody, want)
	}
	if ct := resp.Headers.Get("Content-Type"); ct != "application/json" {
		t.Errorf("Content-Type = %q", ct)
	}
}

func TestClaudeChatStreaming(t *testing.T) {
	sse := chatFixture(t, "stream-text.sse")
	up := newClaudeUpstream(t, http.StatusOK, "text/event-stream", sse)
	p := claudeChatProvider(t, up, nil)
	in := `{"model":"claude-coach","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"Hi"}]}`

	s, err := p.ChatCompletionStream(context.Background(), chatReq("claude-coach", in))
	if err != nil {
		t.Fatalf("ChatCompletionStream: %v", err)
	}
	got := drain(t, s)
	_ = s.Close()

	r, body := up.last(t)
	if !strings.HasSuffix(r.URL.Path, "/claude-sonnet-4-6:streamRawPredict") {
		t.Errorf("path = %s, want streamRawPredict", r.URL.Path)
	}
	if string(body["stream"]) != "true" {
		t.Errorf("stream = %s, want true", body["stream"])
	}
	want := drain(t, anthropicchat.NewStream(context.Background(), io.NopCloser(bytes.NewReader(sse)), "claude-coach", true))
	if !reflect.DeepEqual(got, want) {
		t.Errorf("chunks:\n%s\nwant:\n%s", bytes.Join(got, []byte("\n")), bytes.Join(want, []byte("\n")))
	}
}

// Each anthropicchat request fixture, sent through an alias with the
// fixture's settings, reaches the upstream as the fixture's Messages body.
func TestClaudeChatRequestFixtures(t *testing.T) {
	files, err := filepath.Glob(chatTestdata + "request-*.json")
	if err != nil || len(files) == 0 {
		t.Fatalf("no fixtures: %v", err)
	}
	for _, file := range files {
		t.Run(strings.TrimSuffix(filepath.Base(file), ".json"), func(t *testing.T) {
			var f struct {
				Alias struct {
					ID               string   `json:"id"`
					DropParams       []string `json:"drop_params"`
					StructuredOutput string   `json:"structured_output"`
				} `json:"alias"`
				OpenAI   json.RawMessage `json:"openai"`
				Stream   bool            `json:"stream"`
				Messages json.RawMessage `json:"messages"`
			}
			if err := json.Unmarshal(chatFixture(t, filepath.Base(file)), &f); err != nil {
				t.Fatal(err)
			}
			reply, ctype := chatFixture(t, "response-text.json"), "application/json"
			if f.Stream {
				reply, ctype = chatFixture(t, "stream-text.sse"), "text/event-stream"
			}
			up := newClaudeUpstream(t, http.StatusOK, ctype, reply)
			p := claudeChatProvider(t, up, func(c *Config) {
				c.Models = map[string]ModelConfig{"m": {
					ID: f.Alias.ID, DropParams: f.Alias.DropParams, StructuredOutput: f.Alias.StructuredOutput,
				}}
			})
			req := chatReq("m", string(f.OpenAI))
			if f.Stream {
				s, err := p.ChatCompletionStream(context.Background(), req)
				if err != nil {
					t.Fatalf("ChatCompletionStream: %v", err)
				}
				drain(t, s)
				_ = s.Close()
			} else if _, err := p.ChatCompletion(context.Background(), req); err != nil {
				t.Fatalf("ChatCompletion: %v", err)
			}
			up.mu.Lock()
			got := up.bodies[len(up.bodies)-1]
			up.mu.Unlock()
			jsonEqual(t, got, string(f.Messages))
		})
	}
}

func TestClaudeChatUnlisted(t *testing.T) {
	const in = `{"model":"claude-haiku-4-5-20251001","messages":[{"role":"user","content":"Hi"}]}`
	t.Run("allowed", func(t *testing.T) {
		up := newClaudeUpstream(t, http.StatusOK, "application/json", chatFixture(t, "response-text.json"))
		p := claudeChatProvider(t, up, func(c *Config) { c.AllowUnlistedModels = true })
		resp, err := p.ChatCompletion(context.Background(), chatReq("claude-haiku-4-5-20251001", in))
		if err != nil {
			t.Fatalf("ChatCompletion: %v", err)
		}
		r, _ := up.last(t)
		if want := "/v1/projects/test-project/locations/global/publishers/anthropic/models/claude-haiku-4-5@20251001:rawPredict"; r.URL.Path != want {
			t.Errorf("path = %s, want %s", r.URL.Path, want)
		}
		if got := upstreamMaxTokens(t, up); got != "64000" {
			t.Errorf("max_tokens = %s, want the Haiku 4.5 maximum 64000", got)
		}
		if !bytes.Contains(resp.RawBody, []byte(`"model":"claude-haiku-4-5-20251001"`)) {
			t.Errorf("response model is not the client's name: %s", resp.RawBody)
		}
	})
	t.Run("refused", func(t *testing.T) {
		up := newClaudeUpstream(t, http.StatusOK, "application/json", nil)
		p := claudeChatProvider(t, up, nil)
		_, err := p.ChatCompletion(context.Background(), chatReq("claude-haiku-4-5-20251001", in))
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != http.StatusNotFound {
			t.Fatalf("err = %v, want ProviderError 404", err)
		}
		if n := up.calls(); n != 0 {
			t.Errorf("upstream called %d times", n)
		}
	})
}

// default_max_tokens: the alias's, else the provider's, else the model's
// maximum output; an unlisted name takes the provider's. A client value is
// sent unchanged.
func TestClaudeChatDefaultMaxTokens(t *testing.T) {
	cases := []struct {
		name     string
		provider *int
		alias    *int
		model    string
		body     string
		want     string
	}{
		{name: "alias", provider: intp(2000), alias: intp(1000), model: "claude-coach", want: "1000"},
		{name: "provider", provider: intp(2000), model: "claude-coach", want: "2000"},
		{name: "neither", model: "claude-coach", want: "128000"},
		{name: "unlisted takes the provider value", provider: intp(2000), model: "claude-opus-4-1", want: "2000"},
		{name: "unlisted with neither", model: "claude-opus-4-1", want: "32000"},
		{name: "client value", alias: intp(1000), model: "claude-coach", body: `,"max_tokens":200000`, want: "200000"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			up := newClaudeUpstream(t, http.StatusOK, "application/json", chatFixture(t, "response-text.json"))
			p := claudeChatProvider(t, up, func(c *Config) {
				c.AllowUnlistedModels = true
				c.DefaultMaxTokens = tc.provider
				m := c.Models["claude-coach"]
				m.DefaultMaxTokens = tc.alias
				c.Models["claude-coach"] = m
			})
			in := `{"model":"` + tc.model + `","messages":[{"role":"user","content":"Hi"}]` + tc.body + `}`
			if _, err := p.ChatCompletion(context.Background(), chatReq(tc.model, in)); err != nil {
				t.Fatalf("ChatCompletion: %v", err)
			}
			if got := upstreamMaxTokens(t, up); got != tc.want {
				t.Errorf("max_tokens = %s, want %s", got, tc.want)
			}
		})
	}
}

// A max_tokens of zero never reaches the upstream: every Claude alias
// resolves a positive default at startup.
func TestClaudeChatDefaultMaxTokensPositive(t *testing.T) {
	up := newClaudeUpstream(t, http.StatusOK, "application/json", nil)
	p := claudeChatProvider(t, up, func(c *Config) {
		c.Models["old"] = ModelConfig{ID: "claude-3-5-haiku@20241022"}
		c.Models["odd"] = ModelConfig{ID: "anthropic/claude-next"}
	})
	n := 0
	for alias, m := range p.models {
		if m.publisher != "anthropic" {
			if m.chat != nil {
				t.Errorf("%s: publisher %s has Claude chat options", alias, m.publisher)
			}
			continue
		}
		n++
		if m.chat == nil || m.chat.DefaultMaxTokens <= 0 {
			t.Errorf("%s: chat options %+v, want a positive DefaultMaxTokens", alias, m.chat)
		}
	}
	if n == 0 {
		t.Fatal("no Claude aliases")
	}
}

// A Claude alias whose version cannot be read, with no default_max_tokens,
// logs one warning naming the alias and the 4096 cap.
func TestClaudeChatDefaultMaxTokensWarning(t *testing.T) {
	var logs bytes.Buffer
	up := newClaudeUpstream(t, http.StatusOK, "application/json", nil)
	claudeChatProvider(t, up, func(c *Config) {
		c.Logger = slog.New(slog.NewTextHandler(&logs, nil))
		c.Models = map[string]ModelConfig{
			"old":     {ID: "claude-3-5-haiku@20241022"},
			"old-set": {ID: "claude-3-5-haiku@20241022", DefaultMaxTokens: intp(8192)},
			"new":     {ID: "claude-sonnet-4-6"},
			"flash":   {ID: "gemini-3.5-flash"},
		}
	})
	out := logs.String()
	if n := strings.Count(out, "level=WARN"); n != 1 {
		t.Fatalf("%d warnings, want 1:\n%s", n, out)
	}
	if !strings.Contains(out, `model \"old\"`) || !strings.Contains(out, "4096") || !strings.Contains(out, "default_max_tokens") {
		t.Errorf("warning does not name the alias, the cap and the key:\n%s", out)
	}
}

func TestClaudeChatNoToken503(t *testing.T) {
	ts := newTokenServer(t)
	ts.status.Store(http.StatusInternalServerError)
	up := newClaudeUpstream(t, http.StatusOK, "application/json", nil)
	p := newTestProvider(t, claudeConfig(t, ts, up.URL))
	for _, stream := range []bool{false, true} {
		var err error
		if stream {
			_, err = p.ChatCompletionStream(context.Background(), chatReq("claude-coach", chatHi))
		} else {
			_, err = p.ChatCompletion(context.Background(), chatReq("claude-coach", chatHi))
		}
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != http.StatusServiceUnavailable {
			t.Errorf("stream %v: err = %v, want ProviderError 503", stream, err)
		}
	}
	if n := up.calls(); n != 0 {
		t.Errorf("upstream called %d times without a token", n)
	}
}

// An upstream error status is a ProviderError with that status. Its
// message is the upstream's error.message, from an Anthropic or a Google
// error body, after the provider name; any other body is kept as is.
func TestClaudeChatUpstreamErrors(t *testing.T) {
	cases := []struct {
		name   string
		status int
		body   string
		want   string
	}{
		{
			name: "anthropic", status: http.StatusBadRequest,
			body: `{"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: 200000 > 64000, which is the maximum allowed"}}`,
			want: `vertex provider "vertex-test": max_tokens: 200000 > 64000, which is the maximum allowed`,
		},
		{
			name: "google", status: http.StatusTooManyRequests,
			body: `{"error":{"code":429,"message":"Resource exhausted","status":"RESOURCE_EXHAUSTED"}}`,
			want: `vertex provider "vertex-test": Resource exhausted`,
		},
		{name: "not JSON", status: http.StatusBadGateway, body: `upstream connect error`, want: `upstream connect error`},
		{name: "google list", status: http.StatusNotFound, body: `[{"error":{"code":404,"message":"x"}}]`, want: `[{"error":{"code":404,"message":"x"}}]`},
		{name: "string error", status: http.StatusInternalServerError, body: `{"error":"internal"}`, want: `{"error":"internal"}`},
		{name: "empty message", status: http.StatusInternalServerError, body: `{"error":{"message":""}}`, want: `{"error":{"message":""}}`},
	}
	for _, tc := range cases {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s stream %v", tc.name, stream), func(t *testing.T) {
				up := newClaudeUpstream(t, tc.status, "application/json", []byte(tc.body))
				p := claudeChatProvider(t, up, nil)
				var err error
				if stream {
					_, err = p.ChatCompletionStream(context.Background(), chatReq("claude-coach", chatHi))
				} else {
					_, err = p.ChatCompletion(context.Background(), chatReq("claude-coach", chatHi))
				}
				var pe *provider.ProviderError
				if !errors.As(err, &pe) || pe.StatusCode != tc.status {
					t.Fatalf("err = %v, want ProviderError %d", err, tc.status)
				}
				if pe.Message != tc.want {
					t.Errorf("message = %q, want %q", pe.Message, tc.want)
				}
			})
		}
	}
}

// An error event before any content is ChatCompletionStream's error, so
// the engine can fail over; after content it ends the stream as before.
func TestClaudeChatStreamErrorEvent(t *testing.T) {
	start := "event: message_start\ndata: " + `{"type":"message_start","message":{"id":"msg_test_01","type":"message","role":"assistant","content":[]}}` + "\n\n"
	text := "event: content_block_delta\ndata: " + `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"par"}}` + "\n\n"
	overloaded := "event: error\ndata: " + `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}` + "\n\n"
	for name, sse := range map[string]string{
		"error first":              overloaded,
		"message_start then error": start + overloaded,
	} {
		up := newClaudeUpstream(t, http.StatusOK, "text/event-stream", []byte(sse))
		p := claudeChatProvider(t, up, nil)
		s, err := p.ChatCompletionStream(context.Background(), chatReq("claude-coach", chatHi))
		var pe *provider.ProviderError
		if s != nil || !errors.As(err, &pe) || pe.StatusCode != 529 || pe.Message != `vertex provider "vertex-test": Overloaded` {
			t.Errorf("%s: ChatCompletionStream = %v, %v; want nil, ProviderError 529", name, s, err)
		}
	}

	up := newClaudeUpstream(t, http.StatusOK, "text/event-stream", []byte(start+text+overloaded))
	p := claudeChatProvider(t, up, nil)
	s, err := p.ChatCompletionStream(context.Background(), chatReq("claude-coach", chatHi))
	if err != nil {
		t.Fatalf("content then error: ChatCompletionStream: %v", err)
	}
	defer s.Close()
	for _, want := range []string{`"role":"assistant"`, `"content":"par"`} {
		if c, err := s.Next(); err != nil || !strings.Contains(string(c), want) {
			t.Fatalf("Next = %s, %v; want a chunk with %s", c, err, want)
		}
	}
	var pe *provider.ProviderError
	if _, err := s.Next(); !errors.As(err, &pe) || pe.StatusCode != 529 {
		t.Fatalf("end = %v, want ProviderError 529", err)
	}
}

// cancelAfterHeaders cancels once a streamRawPredict reply's headers have
// arrived, so the context is done when the stream starts to read ahead.
type cancelAfterHeaders struct{ cancel context.CancelFunc }

func (c cancelAfterHeaders) RoundTrip(r *http.Request) (*http.Response, error) {
	resp, err := http.DefaultTransport.RoundTrip(r)
	if err == nil && strings.HasSuffix(r.URL.Path, ":streamRawPredict") {
		c.cancel()
	}
	return resp, err
}

// A done context while the stream reads ahead closes the upstream body
// and returns the context error.
func TestClaudeChatStreamDoneContextBeforeContent(t *testing.T) {
	gone := make(chan struct{})
	up := &claudeUpstream{}
	up.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_test_01\"}}\n\n")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
		close(gone)
	}))
	t.Cleanup(up.Close)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	p, err := New(claudeConfig(t, newTokenServer(t), up.URL), &http.Client{Transport: cancelAfterHeaders{cancel}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = p.Close() })
	s, err := p.ChatCompletionStream(ctx, chatReq("claude-coach", chatHi))
	if s != nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("ChatCompletionStream = %v, %v; want nil, context.Canceled", s, err)
	}
	select {
	case <-gone:
	case <-time.After(5 * time.Second):
		t.Fatal("upstream body still open")
	}
}

// /v1/messages keeps relaying the raw upstream error body.
func TestClaudeNativeErrorBodyUnchanged(t *testing.T) {
	const body = `{"type":"error","error":{"type":"invalid_request_error","message":"bad"}}`
	up := newClaudeUpstream(t, http.StatusBadRequest, "application/json", []byte(body))
	p := claudeChatProvider(t, up, nil)
	_, err := p.HandleAnthropicNative(context.Background(), claudeBody(t, map[string]any{"model": "claude-coach"}), http.Header{})
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadRequest || pe.Message != body {
		t.Fatalf("err = %v, want ProviderError 400 with the raw body", err)
	}
}

// A request the translator refuses is a 400 naming the provider, with no
// upstream call.
func TestClaudeChatRefusedWithoutUpstreamCall(t *testing.T) {
	up := newClaudeUpstream(t, http.StatusOK, "application/json", nil)
	p := claudeChatProvider(t, up, nil)
	in := `{"model":"claude-coach","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}`
	for _, stream := range []bool{false, true} {
		var err error
		if stream {
			_, err = p.ChatCompletionStream(context.Background(), chatReq("claude-coach", in))
		} else {
			_, err = p.ChatCompletion(context.Background(), chatReq("claude-coach", in))
		}
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadRequest || !strings.Contains(pe.Message, `vertex provider "vertex-test"`) {
			t.Errorf("stream %v: err = %v, want a 400 naming the provider", stream, err)
		}
	}
	if n := up.calls(); n != 0 {
		t.Errorf("upstream called %d times", n)
	}
}

// The engine reuses a request across failover attempts, so neither call
// may change it.
func TestClaudeChatRequestNotModified(t *testing.T) {
	in := `{"model":"claude-coach","stream":true,"stream_options":{"include_usage":true},"max_tokens":10,` +
		`"messages":[{"role":"system","content":"s"},{"role":"user","content":"Hi"}]}`
	for _, stream := range []bool{false, true} {
		reply, ctype := chatFixture(t, "response-text.json"), "application/json"
		if stream {
			reply, ctype = chatFixture(t, "stream-text.sse"), "text/event-stream"
		}
		up := newClaudeUpstream(t, http.StatusOK, ctype, reply)
		p := claudeChatProvider(t, up, func(c *Config) {
			m := c.Models["claude-coach"]
			m.CacheControlInjectionPoints = []oaichat.InjectionPoint{{Location: "message", Role: "system"}}
			c.Models["claude-coach"] = m
		})
		req := chatReq("claude-coach", in)
		req.APIKey = "k"
		before := *req
		before.RawBody = bytes.Clone(req.RawBody)
		for range 2 {
			if stream {
				s, err := p.ChatCompletionStream(context.Background(), req)
				if err != nil {
					t.Fatal(err)
				}
				drain(t, s)
				_ = s.Close()
			} else if _, err := p.ChatCompletion(context.Background(), req); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(*req, before) {
				t.Fatalf("stream %v: request changed:\n%+v\nwant\n%+v", stream, *req, before)
			}
		}
	}
}

// The Claude chat keys steer the body as they do on Bedrock.
func TestClaudeChatAliasKeys(t *testing.T) {
	const tools = `"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]`
	cases := []struct {
		name  string
		mc    ModelConfig
		cfg   func(*Config)
		in    string
		check func(t *testing.T, body map[string]json.RawMessage)
	}{
		{
			name: "structured_output tool",
			mc:   ModelConfig{ID: "claude-sonnet-4-6", StructuredOutput: "tool"},
			in:   `"response_format":{"type":"json_schema","json_schema":{"name":"r","schema":{"type":"object"}}}`,
			check: func(t *testing.T, body map[string]json.RawMessage) {
				if _, ok := body["output_config"]; ok || !bytes.Contains(body["tools"], []byte(`"butter_structured_output"`)) {
					t.Errorf("want the output tool, got tools %s output_config %s", body["tools"], body["output_config"])
				}
			},
		},
		{
			name: "structured_output native on old Claude",
			mc:   ModelConfig{ID: "claude-sonnet-4@20250514", StructuredOutput: "native"},
			in:   `"response_format":{"type":"json_schema","json_schema":{"name":"r","schema":{"type":"object"}}}`,
			check: func(t *testing.T, body map[string]json.RawMessage) {
				if !bytes.Contains(body["output_config"], []byte(`"format"`)) {
					t.Errorf("output_config = %s, want format", body["output_config"])
				}
			},
		},
		{
			name: "forced_tool_choice auto",
			mc:   ModelConfig{ID: "claude-sonnet-4-6", ForcedToolChoice: "auto"},
			in:   `"tool_choice":"required",` + tools,
			check: func(t *testing.T, body map[string]json.RawMessage) {
				jsonEqual(t, body["tool_choice"], `{"type":"auto"}`)
			},
		},
		{
			name: "cache_control_injection_points",
			mc: ModelConfig{ID: "claude-sonnet-4-6", CacheControlInjectionPoints: []oaichat.InjectionPoint{
				{Location: "message", Role: "user", Control: &oaichat.CacheControl{Type: "ephemeral", TTL: "1h"}},
			}},
			check: func(t *testing.T, body map[string]json.RawMessage) {
				if !bytes.Contains(body["messages"], []byte(`"cache_control":{"type":"ephemeral","ttl":"1h"}`)) {
					t.Errorf("messages = %s, want a 1h marker", body["messages"])
				}
			},
		},
		{
			name: "request_injection_points",
			mc:   ModelConfig{ID: "claude-sonnet-4-6", RequestInjectionPoints: true},
			in:   `"cache_control_injection_points":[{"location":"message","role":"user"}]`,
			check: func(t *testing.T, body map[string]json.RawMessage) {
				if !bytes.Contains(body["messages"], []byte(`"cache_control":{"type":"ephemeral"}`)) {
					t.Errorf("messages = %s, want a marker", body["messages"])
				}
			},
		},
		{
			name: "thinking_budgets",
			mc:   ModelConfig{ID: "claude-haiku-4-5@20251001"},
			cfg:  func(c *Config) { c.ThinkingBudgets = map[string]int{"low": 3000} },
			in:   `"reasoning_effort":"low"`,
			check: func(t *testing.T, body map[string]json.RawMessage) {
				jsonEqual(t, body["thinking"], `{"type":"enabled","budget_tokens":3000}`)
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			up := newClaudeUpstream(t, http.StatusOK, "application/json", chatFixture(t, "response-text.json"))
			p := claudeChatProvider(t, up, func(c *Config) {
				c.Models = map[string]ModelConfig{"m": tc.mc}
				if tc.cfg != nil {
					tc.cfg(c)
				}
			})
			in := `{"model":"m","messages":[{"role":"user","content":"Hi"}]`
			if tc.in != "" {
				in += "," + tc.in
			}
			if _, err := p.ChatCompletion(context.Background(), chatReq("m", in+"}")); err != nil {
				t.Fatalf("ChatCompletion: %v", err)
			}
			_, body := up.last(t)
			tc.check(t, body)
		})
	}
}

func TestClaudeChatStartupErrors(t *testing.T) {
	cases := []struct {
		name string
		mc   ModelConfig
		cfg  func(*Config)
		want []string
	}{
		{name: "structured_output on Gemini", mc: ModelConfig{ID: "gemini-3.5-flash", StructuredOutput: "native"}, want: []string{`"structured_output"`, `"google"`}},
		{name: "forced_tool_choice on Gemini", mc: ModelConfig{ID: "gemini-3.5-flash", ForcedToolChoice: "auto"}, want: []string{`"forced_tool_choice"`}},
		{name: "injection points on Gemini", mc: ModelConfig{ID: "gemini-3.5-flash", CacheControlInjectionPoints: []oaichat.InjectionPoint{}}, want: []string{`"cache_control_injection_points"`}},
		{name: "request_injection_points on Gemini", mc: ModelConfig{ID: "gemini-3.5-flash", RequestInjectionPoints: true}, want: []string{`"request_injection_points"`}},
		{name: "default_max_tokens on Gemini", mc: ModelConfig{ID: "gemini-3.5-flash", DefaultMaxTokens: intp(10)}, want: []string{`"default_max_tokens"`}},
		{name: "default_max_tokens on a partner model", mc: ModelConfig{ID: "mistralai/mistral-large", DefaultMaxTokens: intp(10)}, want: []string{`"default_max_tokens"`, `"mistralai"`}},
		{name: "bad structured_output", mc: ModelConfig{ID: "claude-sonnet-4-6", StructuredOutput: "json"}, want: []string{`structured_output "json"`}},
		{name: "bad forced_tool_choice", mc: ModelConfig{ID: "claude-sonnet-4-6", ForcedToolChoice: "any"}, want: []string{`forced_tool_choice "any"`}},
		{name: "forced auto on the tool path", mc: ModelConfig{ID: "claude-sonnet-4-6", StructuredOutput: "tool", ForcedToolChoice: "auto"}, want: []string{`forced_tool_choice "auto"`, "structured_output: native"}},
		{name: "forced auto on old Claude", mc: ModelConfig{ID: "claude-sonnet-4@20250514", ForcedToolChoice: "auto"}, want: []string{`forced_tool_choice "auto"`}},
		{name: "malformed injection point", mc: ModelConfig{ID: "claude-sonnet-4-6", CacheControlInjectionPoints: []oaichat.InjectionPoint{{Location: "nowhere"}}}, want: []string{"cache_control_injection_points[0]"}},
		{name: "alias default_max_tokens zero", mc: ModelConfig{ID: "claude-sonnet-4-6", DefaultMaxTokens: intp(0)}, want: []string{"default_max_tokens", "positive"}},
		{name: "alias default_max_tokens negative", mc: ModelConfig{ID: "claude-sonnet-4-6", DefaultMaxTokens: intp(-5)}, want: []string{"default_max_tokens", "positive"}},
		{name: "alias default_max_tokens too large", mc: ModelConfig{ID: "claude-sonnet-4-6", DefaultMaxTokens: intp(math.MaxInt32 + 1)}, want: []string{"default_max_tokens"}},
		{name: "provider default_max_tokens zero", mc: ModelConfig{ID: "gemini-3.5-flash"}, cfg: func(c *Config) { c.DefaultMaxTokens = intp(0) }, want: []string{"provider", "default_max_tokens", "positive"}},
		{name: "bad thinking_budgets level", mc: ModelConfig{ID: "claude-sonnet-4-6"}, cfg: func(c *Config) { c.ThinkingBudgets = map[string]int{"extreme": 2000} }, want: []string{"thinking_budgets", `"extreme"`}},
		{name: "bad thinking_budgets value", mc: ModelConfig{ID: "claude-sonnet-4-6"}, cfg: func(c *Config) { c.ThinkingBudgets = map[string]int{"low": 100} }, want: []string{"thinking_budgets", "low is 100"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := baseConfig(t, newTokenServer(t))
			cfg.Models = map[string]ModelConfig{"a": tc.mc}
			if tc.cfg != nil {
				tc.cfg(&cfg)
			}
			p, err := New(cfg, nil)
			if err == nil {
				_ = p.Close()
				t.Fatal("New succeeded")
			}
			for _, w := range tc.want {
				if !strings.Contains(err.Error(), w) {
					t.Errorf("error %q does not contain %q", err, w)
				}
			}
		})
	}
}

// The provider-level Claude keys are allowed beside Gemini aliases and do
// not change their requests.
func TestClaudeChatProviderKeysBesideGemini(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", fixture(t, "gemini-stop.json"))
	cfg := baseConfig(t, newTokenServer(t))
	cfg.BaseURL = up.URL
	cfg.DefaultMaxTokens = intp(1000)
	cfg.ThinkingBudgets = map[string]int{"low": 2000}
	p := newTestProvider(t, cfg)
	const in = `{"model":"gemini-flash","messages":[{"role":"user","content":"Hi"}]}`
	if _, err := p.ChatCompletion(context.Background(), chatReq("gemini-flash", in)); err != nil {
		t.Fatalf("ChatCompletion: %v", err)
	}
	_, got := up.last(t)
	jsonEqual(t, got, `{"model":"google/gemini-3.5-flash","messages":[{"role":"user","content":"Hi"}]}`)
}

func benchClaudeChat(b *testing.B, stream bool) {
	reply, ctype := chatFixture(b, "response-text.json"), "application/json"
	if stream {
		reply, ctype = chatFixture(b, "stream-text.sse"), "text/event-stream"
	}
	up := newClaudeUpstream(b, http.StatusOK, ctype, reply)
	up.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", ctype)
		_, _ = w.Write(reply)
	})
	p := claudeChatProvider(b, up, nil)
	in := []byte(`{"model":"claude-coach","stream":` + fmt.Sprint(stream) + `,"stream_options":{"include_usage":true},` +
		`"messages":[{"role":"system","content":"You are terse."},{"role":"user","content":"Hi"}]}`)
	req := &provider.ChatRequest{Model: "claude-coach", RawBody: in}
	ctx := context.Background()
	b.ReportAllocs()
	for b.Loop() {
		if !stream {
			if _, err := p.ChatCompletion(ctx, req); err != nil {
				b.Fatal(err)
			}
			continue
		}
		s, err := p.ChatCompletionStream(ctx, req)
		if err != nil {
			b.Fatal(err)
		}
		for {
			if _, err := s.Next(); err != nil {
				if err != io.EOF {
					b.Fatal(err)
				}
				break
			}
		}
		_ = s.Close()
	}
}

// BenchmarkClaudeChat* are one Claude chat call end to end through the
// provider, against a loopback mock. Compare with the Gemini pair in
// tests/integration and bedrock's BenchmarkBedrockChat*.
func BenchmarkClaudeChatNonStreaming(b *testing.B) { benchClaudeChat(b, false) }
func BenchmarkClaudeChatStreaming(b *testing.B)    { benchClaudeChat(b, true) }
