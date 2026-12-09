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
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/temikus/butter/internal/appkey"
	"github.com/temikus/butter/internal/provider"
)

const (
	aliasSafety = `[{"category":"HARM_CATEGORY_HARASSMENT","method":"SEVERITY","threshold":"BLOCK_LOW_AND_ABOVE"}]`
	reqSafety   = `[{"category":"HARM_CATEGORY_HATE_SPEECH","method":"SEVERITY","threshold":"BLOCK_NONE"}]`
)

func fixture(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// chatUpstream is a mock Vertex compat endpoint that serves a fixed reply
// and records every request.
type chatUpstream struct {
	*httptest.Server
	mu     sync.Mutex
	reqs   []*http.Request
	bodies [][]byte
	status int
	ctype  string
	reply  []byte
}

func newChatUpstream(t testing.TB, status int, ctype string, reply []byte) *chatUpstream {
	t.Helper()
	u := &chatUpstream{status: status, ctype: ctype, reply: reply}
	u.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		u.mu.Lock()
		u.reqs = append(u.reqs, r.Clone(context.Background()))
		u.bodies = append(u.bodies, b)
		u.mu.Unlock()
		w.Header().Set("Content-Type", u.ctype)
		w.WriteHeader(u.status)
		_, _ = w.Write(u.reply)
	}))
	t.Cleanup(u.Close)
	return u
}

func (u *chatUpstream) last(t testing.TB) (*http.Request, []byte) {
	t.Helper()
	u.mu.Lock()
	defer u.mu.Unlock()
	if len(u.reqs) == 0 {
		t.Fatal("upstream not called")
	}
	return u.reqs[len(u.reqs)-1], u.bodies[len(u.bodies)-1]
}

func (u *chatUpstream) calls() int {
	u.mu.Lock()
	defer u.mu.Unlock()
	return len(u.reqs)
}

// geminiProvider builds a provider pointed at up with the given aliases.
func geminiProvider(t testing.TB, up *chatUpstream, models map[string]ModelConfig) *Provider {
	t.Helper()
	ts := newTokenServer(t)
	cfg := baseConfig(t, ts)
	cfg.BaseURL = up.URL
	if models != nil {
		cfg.Models = models
	}
	return newTestProvider(t, cfg)
}

func chatReq(model, body string) *provider.ChatRequest {
	return &provider.ChatRequest{Model: model, RawBody: []byte(body)}
}

// jsonEqual compares JSON documents by value.
func jsonEqual(t testing.TB, got []byte, want string) {
	t.Helper()
	var g, w any
	if err := json.Unmarshal(got, &g); err != nil {
		t.Fatalf("got is not JSON: %v: %s", err, got)
	}
	if err := json.Unmarshal([]byte(want), &w); err != nil {
		t.Fatalf("want is not JSON: %v: %s", err, want)
	}
	if !reflect.DeepEqual(g, w) {
		t.Errorf("JSON mismatch\n got: %s\nwant: %s", got, want)
	}
}

func drain(t testing.TB, s provider.Stream) [][]byte {
	t.Helper()
	var chunks [][]byte
	for {
		c, err := s.Next()
		if err == io.EOF {
			return chunks
		}
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		chunks = append(chunks, c)
	}
}

// sseDataLines returns the "data: ..." lines of an SSE fixture, without [DONE].
func sseDataLines(b []byte) [][]byte {
	var out [][]byte
	for _, line := range bytes.Split(b, []byte("\n")) {
		if bytes.HasPrefix(line, []byte("data: ")) && !bytes.Equal(line, []byte("data: [DONE]")) {
			out = append(out, line)
		}
	}
	return out
}

func TestChatURLPerRegion(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", fixture(t, "gemini-stop.json"))
	p := geminiProvider(t, up, map[string]ModelConfig{
		"default-loc": {ID: "gemini-2.5-flash-lite"},
		"global":      {ID: "gemini-3.5-flash", Region: "global"},
		"us":          {ID: "gemini-3.5-flash", Region: "us"},
		"eu":          {ID: "gemini-3.5-flash", Region: "eu"},
	})
	for alias, loc := range map[string]string{"default-loc": "us-central1", "global": "global", "us": "us", "eu": "eu"} {
		if _, err := p.ChatCompletion(context.Background(), chatReq(alias, `{"model":"`+alias+`","messages":[]}`)); err != nil {
			t.Fatalf("%s: %v", alias, err)
		}
		r, _ := up.last(t)
		want := "/v1/projects/test-project/locations/" + loc + "/endpoints/openapi/chat/completions"
		if r.URL.Path != want {
			t.Errorf("%s: path = %q, want %q", alias, r.URL.Path, want)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer tok-1" {
			t.Errorf("%s: Authorization = %q, want provider token", alias, got)
		}
	}
}

func TestChatModelPrefixAndBodyKept(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", fixture(t, "gemini-stop.json"))
	p := geminiProvider(t, up, nil)
	req := chatReq("gemini-flash", `{"model":"gemini-flash","messages":[{"role":"user","content":"hi"}],"temperature":0.2,"tools":[{"type":"function"}]}`)
	before := string(req.RawBody)

	if _, err := p.ChatCompletion(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	_, body := up.last(t)
	jsonEqual(t, body, `{"model":"google/gemini-3.5-flash","messages":[{"role":"user","content":"hi"}],"temperature":0.2,"tools":[{"type":"function"}]}`)
	// The engine reuses req across failover attempts.
	if string(req.RawBody) != before || req.APIKey != "" {
		t.Errorf("request mutated: body %q, APIKey %q", req.RawBody, req.APIKey)
	}
}

func TestRewriteChatBodySafety(t *testing.T) {
	google := func(s string) string { return `{"google":{"safety_settings":` + s + `}}` }
	cases := []struct {
		name   string
		mode   string
		alias  string // "" means no alias settings
		body   string
		wantEB string // expected extra_body; "" means absent
	}{
		// mode default: the request wins.
		{"default/google shape kept", SafetyModeDefault, aliasSafety,
			`{"extra_body":` + google(reqSafety) + `}`, google(reqSafety)},
		{"default/top-level moved", SafetyModeDefault, aliasSafety,
			`{"safety_settings":` + reqSafety + `}`, google(reqSafety)},
		{"default/google shape beats top-level", SafetyModeDefault, aliasSafety,
			`{"safety_settings":` + aliasSafety + `,"extra_body":` + google(reqSafety) + `}`, google(reqSafety)},
		{"default/alias injected", SafetyModeDefault, aliasSafety,
			`{}`, google(aliasSafety)},
		{"default/none", SafetyModeDefault, "",
			`{}`, ""},
		{"default/top-level moved, no alias", SafetyModeDefault, "",
			`{"safety_settings":` + reqSafety + `}`, google(reqSafety)},
		{"default/other extra_body keys kept", SafetyModeDefault, aliasSafety,
			`{"safety_settings":` + reqSafety + `,"extra_body":{"x":1,"google":{"thinking_config":{"thinking_budget":0}}}}`,
			`{"x":1,"google":{"thinking_config":{"thinking_budget":0},"safety_settings":` + reqSafety + `}}`},
		{"default/null top-level is absent", SafetyModeDefault, aliasSafety,
			`{"safety_settings":null}`, google(aliasSafety)},
		// mode enforce: the alias wins, both request shapes go.
		{"enforce/google shape replaced", SafetyModeEnforce, aliasSafety,
			`{"extra_body":` + google(reqSafety) + `}`, google(aliasSafety)},
		{"enforce/top-level replaced", SafetyModeEnforce, aliasSafety,
			`{"safety_settings":` + reqSafety + `}`, google(aliasSafety)},
		{"enforce/both replaced", SafetyModeEnforce, aliasSafety,
			`{"safety_settings":` + reqSafety + `,"extra_body":{"google":{"safety_settings":` + reqSafety + `,"thinking_config":{}}}}`,
			`{"google":{"safety_settings":` + aliasSafety + `,"thinking_config":{}}}`},
		{"enforce/injected", SafetyModeEnforce, aliasSafety,
			`{}`, google(aliasSafety)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := &model{publisher: "google", id: "gemini-3.5-flash", safetyMode: tc.mode}
			if tc.alias != "" {
				m.safety = json.RawMessage(tc.alias)
			}
			out, err := rewriteChatBody([]byte(tc.body), m)
			if err != nil {
				t.Fatal(err)
			}
			var fields map[string]json.RawMessage
			if err := json.Unmarshal(out, &fields); err != nil {
				t.Fatal(err)
			}
			if _, ok := fields["safety_settings"]; ok {
				t.Errorf("top-level safety_settings left in body: %s", out)
			}
			eb, ok := fields["extra_body"]
			if tc.wantEB == "" {
				if ok {
					t.Errorf("extra_body = %s, want absent", eb)
				}
				return
			}
			if !ok {
				t.Fatalf("extra_body missing: %s", out)
			}
			jsonEqual(t, eb, tc.wantEB)
		})
	}
}

func TestRewriteChatBodyMethodPreserved(t *testing.T) {
	m := &model{publisher: "google", id: "g", safetyMode: SafetyModeDefault, safety: json.RawMessage(aliasSafety)}
	out, err := rewriteChatBody([]byte(`{}`), m)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(out, []byte(`"method":"SEVERITY"`)) {
		t.Errorf("method dropped: %s", out)
	}
}

func TestRewriteChatBodyDropParams(t *testing.T) {
	m := &model{publisher: "google", id: "g", safetyMode: SafetyModeDefault, dropParams: []string{"encoding_format", "logit_bias", "absent"}}
	out, err := rewriteChatBody([]byte(`{"model":"a","encoding_format":"float","logit_bias":{"1":2},"messages":[]}`), m)
	if err != nil {
		t.Fatal(err)
	}
	jsonEqual(t, out, `{"model":"google/g","messages":[]}`)
}

func TestRewriteChatBodyRejectsBadJSON(t *testing.T) {
	m := &model{publisher: "google", id: "g", safetyMode: SafetyModeDefault, safety: json.RawMessage(aliasSafety)}
	for _, body := range []string{`not json`, `[]`, `{"extra_body":"x","safety_settings":[]}`, `{"extra_body":{"google":3}}`} {
		_, err := rewriteChatBody([]byte(body), m)
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadRequest {
			t.Errorf("body %s: err = %v, want ProviderError 400", body, err)
		}
	}
}

func TestChatSafetyEndToEnd(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", fixture(t, "gemini-stop.json"))
	p := geminiProvider(t, up, map[string]ModelConfig{
		"safe":     {ID: "gemini-2.5-flash-lite", SafetySettings: json.RawMessage(aliasSafety)},
		"enforced": {ID: "gemini-2.5-flash-lite", SafetySettings: json.RawMessage(aliasSafety), SafetySettingsMode: SafetyModeEnforce},
	})
	cases := []struct{ alias, want string }{
		{"safe", reqSafety},
		{"enforced", aliasSafety},
	}
	for _, tc := range cases {
		if _, err := p.ChatCompletion(context.Background(), chatReq(tc.alias, `{"safety_settings":`+reqSafety+`}`)); err != nil {
			t.Fatal(err)
		}
		_, body := up.last(t)
		jsonEqual(t, body, `{"model":"google/gemini-2.5-flash-lite","extra_body":{"google":{"safety_settings":`+tc.want+`}}}`)
	}
}

func TestChatStreamRelaysChunksUntilDone(t *testing.T) {
	raw := fixture(t, "gemini-stream-usage.sse")
	up := newChatUpstream(t, http.StatusOK, "text/event-stream", raw)
	p := geminiProvider(t, up, nil)

	s, err := p.ChatCompletionStream(context.Background(), chatReq("gemini-flash", `{"model":"gemini-flash","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = s.Close() }()
	got := drain(t, s)
	want := sseDataLines(raw)
	if len(got) != len(want) {
		t.Fatalf("got %d chunks, want %d", len(got), len(want))
	}
	for i := range want {
		if !bytes.Equal(got[i], want[i]) {
			t.Errorf("chunk %d changed:\n got %s\nwant %s", i, got[i], want[i])
		}
	}
	_, body := up.last(t)
	jsonEqual(t, body, `{"model":"google/gemini-3.5-flash","stream":true}`)
}

func TestChatUpstream429(t *testing.T) {
	up := newChatUpstream(t, http.StatusTooManyRequests, "application/json", []byte(`{"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}`))
	p := geminiProvider(t, up, nil)

	_, err := p.ChatCompletion(context.Background(), chatReq("gemini-flash", `{}`))
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusTooManyRequests {
		t.Errorf("ChatCompletion err = %v, want ProviderError 429", err)
	}
	_, err = p.ChatCompletionStream(context.Background(), chatReq("gemini-flash", `{"stream":true}`))
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusTooManyRequests {
		t.Errorf("ChatCompletionStream err = %v, want ProviderError 429", err)
	}
}

func TestChatBlockedNonStreamGainsMessage(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", fixture(t, "gemini-blocked.json"))
	p := geminiProvider(t, up, nil)

	resp, err := p.ChatCompletion(context.Background(), chatReq("gemini-flash", `{}`))
	if err != nil {
		t.Fatal(err)
	}
	var got struct {
		Choices []map[string]json.RawMessage `json:"choices"`
		Usage   map[string]any               `json:"usage"`
	}
	if err := json.Unmarshal(resp.RawBody, &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Choices) != 1 {
		t.Fatalf("choices = %d", len(got.Choices))
	}
	jsonEqual(t, got.Choices[0]["message"], `{"role":"assistant","content":null}`)
	jsonEqual(t, got.Choices[0]["finish_reason"], `"content_filter"`)
	if got.Usage["prompt_tokens"] != float64(117) {
		t.Errorf("usage lost: %v", got.Usage)
	}
}

func TestChatBlockedStreamGainsDelta(t *testing.T) {
	raw := fixture(t, "gemini-blocked-stream.sse")
	up := newChatUpstream(t, http.StatusOK, "text/event-stream", raw)
	p := geminiProvider(t, up, nil)

	s, err := p.ChatCompletionStream(context.Background(), chatReq("gemini-flash", `{"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = s.Close() }()
	got := drain(t, s)
	want := sseDataLines(raw)
	if len(got) != 2 {
		t.Fatalf("got %d chunks, want 2", len(got))
	}
	if !bytes.Equal(got[0], want[0]) {
		t.Errorf("content chunk changed:\n got %s\nwant %s", got[0], want[0])
	}
	if !bytes.HasPrefix(got[1], []byte("data: ")) {
		t.Fatalf("blocked chunk lost its data prefix: %s", got[1])
	}
	var chunk struct {
		Choices []map[string]json.RawMessage `json:"choices"`
		Usage   map[string]any               `json:"usage"`
	}
	if err := json.Unmarshal(got[1][len("data: "):], &chunk); err != nil {
		t.Fatal(err)
	}
	jsonEqual(t, chunk.Choices[0]["delta"], `{}`)
	jsonEqual(t, chunk.Choices[0]["finish_reason"], `"content_filter"`)
	if chunk.Usage["completion_tokens"] != float64(32) {
		t.Errorf("usage lost: %v", chunk.Usage)
	}
}

func TestChatUnblockedRelayedByteForByte(t *testing.T) {
	raw := fixture(t, "gemini-stop.json")
	up := newChatUpstream(t, http.StatusOK, "application/json", raw)
	p := geminiProvider(t, up, nil)

	resp, err := p.ChatCompletion(context.Background(), chatReq("gemini-flash", `{}`))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(resp.RawBody, raw) {
		t.Errorf("body changed:\n got %s\nwant %s", resp.RawBody, raw)
	}
}

func TestPatchIgnoresContentFilterInsideStrings(t *testing.T) {
	// Escaped quotes inside message text do not form the "content_filter" token.
	body := []byte(`{"choices":[{"finish_reason":"stop","message":{"content":"say \"content_filter\"","role":"assistant"}}]}`)
	if got := patchBlockedMessage(body); !bytes.Equal(got, body) {
		t.Errorf("body changed: %s", got)
	}
	// The token present but every choice complete: relayed unchanged.
	body = []byte(`{"choices":[{"finish_reason":"content_filter","message":{"role":"assistant","content":null}}]}`)
	if got := patchBlockedMessage(body); !bytes.Equal(got, body) {
		t.Errorf("complete body changed: %s", got)
	}
	chunk := []byte(`data: {"choices":[{"delta":{},"finish_reason":"content_filter"}]}`)
	if got := patchBlockedChunk(chunk); !bytes.Equal(got, chunk) {
		t.Errorf("complete chunk changed: %s", got)
	}
}

func TestChatAnthropicModelRefused(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", fixture(t, "gemini-stop.json"))
	p := geminiProvider(t, up, map[string]ModelConfig{
		"claude": {ID: "claude-sonnet-4-6"},
	})
	_, err := p.ChatCompletion(context.Background(), chatReq("claude", `{}`))
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadRequest || !strings.Contains(pe.Message, "/v1/messages") {
		t.Errorf("ChatCompletion err = %v, want ProviderError 400 naming /v1/messages", err)
	}
	_, err = p.ChatCompletionStream(context.Background(), chatReq("claude", `{"stream":true}`))
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadRequest {
		t.Errorf("ChatCompletionStream err = %v, want ProviderError 400", err)
	}
	if n := up.calls(); n != 0 {
		t.Errorf("upstream called %d times", n)
	}
}

func TestChatUnlistedModel404(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", fixture(t, "gemini-stop.json"))
	p := geminiProvider(t, up, nil)
	_, err := p.ChatCompletion(context.Background(), chatReq("other-team-model", `{}`))
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusNotFound {
		t.Errorf("ChatCompletion err = %v, want ProviderError 404", err)
	}
	_, err = p.ChatCompletionStream(context.Background(), chatReq("other-team-model", `{}`))
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusNotFound {
		t.Errorf("ChatCompletionStream err = %v, want ProviderError 404", err)
	}
	if n := up.calls(); n != 0 {
		t.Errorf("upstream called %d times", n)
	}
}

func TestChatNoToken503(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", fixture(t, "gemini-stop.json"))
	ts := newTokenServer(t)
	ts.status.Store(http.StatusInternalServerError)
	cfg := baseConfig(t, ts)
	cfg.BaseURL = up.URL
	p := newTestProvider(t, cfg)

	_, err := p.ChatCompletion(context.Background(), chatReq("gemini-flash", `{}`))
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusServiceUnavailable {
		t.Errorf("err = %v, want ProviderError 503", err)
	}
	if n := up.calls(); n != 0 {
		t.Errorf("upstream called %d times", n)
	}
}

func TestChatTokenNotInErrors(t *testing.T) {
	ts := newTokenServer(t)
	cfg := baseConfig(t, ts)
	dead := httptest.NewServer(http.NotFoundHandler())
	cfg.BaseURL = dead.URL
	dead.Close()
	p := newTestProvider(t, cfg)
	tok, err := p.tokens.token()
	if err != nil {
		t.Fatal(err)
	}
	_, err1 := p.ChatCompletion(context.Background(), chatReq("gemini-flash", `{}`))
	_, err2 := p.ChatCompletionStream(context.Background(), chatReq("gemini-flash", `{}`))
	for i, e := range []error{err1, err2} {
		if e == nil {
			t.Fatalf("err %d is nil", i)
		}
		if strings.Contains(e.Error(), tok.raw) {
			t.Errorf("err %d %q contains the token", i, e)
		}
	}
}

// Vertex puts usage in the final chunk next to choices and finish_reason,
// even without stream_options. The app-key sink must still read it.
func TestStreamUsageSinkReadsVertexFinalChunk(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "text/event-stream", fixture(t, "gemini-stream-usage.sse"))
	p := geminiProvider(t, up, nil)

	s, err := p.ChatCompletionStream(context.Background(), chatReq("gemini-flash", `{"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = s.Close() }()
	sink := &appkey.OpenAIStreamUsageSink{}
	for _, c := range drain(t, s) {
		sink.FeedChunk(c)
	}
	if pt, ct := sink.Totals(); pt != 6 || ct != 5 {
		t.Errorf("Totals() = (%d, %d), want (6, 5)", pt, ct)
	}
}

// openAIChatBody mirrors bedrock's benchBody turn shape in OpenAI format.
func openAIChatBody(turns int) []byte {
	type message struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	}
	msgs := []message{{Role: "system", Content: "You are a concise assistant."}}
	for i := 0; i < turns; i++ {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		msgs = append(msgs, message{Role: role, Content: fmt.Sprintf("Turn %d: summarise the trade-offs of a write-behind cache in under 200 words.", i)})
	}
	b, err := json.Marshal(struct {
		Model     string    `json:"model"`
		Stream    bool      `json:"stream"`
		MaxTokens int       `json:"max_tokens"`
		Messages  []message `json:"messages"`
	}{"gemini-flash", true, 1024, msgs})
	if err != nil {
		panic(err)
	}
	return b
}

// BenchmarkRewriteChatBody compares with BenchmarkPrepareBedrockBody at the
// same turn counts. "inject" is the common case: no request safety, alias
// settings added.
func BenchmarkRewriteChatBody(b *testing.B) {
	m := &model{publisher: "google", id: "gemini-3.5-flash", safetyMode: SafetyModeDefault, safety: json.RawMessage(aliasSafety), dropParams: []string{"encoding_format"}}
	for _, size := range []struct {
		name  string
		turns int
	}{{"small", 1}, {"typical", 8}, {"large", 64}} {
		body := openAIChatBody(size.turns)
		b.Run(fmt.Sprintf("inject/%s_%dB", size.name, len(body)), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(body)))
			for b.Loop() {
				if _, err := rewriteChatBody(body, m); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
	moved := bytes.Replace(openAIChatBody(8), []byte(`{"model"`), []byte(`{"safety_settings":`+reqSafety+`,"model"`), 1)
	b.Run(fmt.Sprintf("move/typical_%dB", len(moved)), func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(moved)))
		for b.Loop() {
			if _, err := rewriteChatBody(moved, m); err != nil {
				b.Fatal(err)
			}
		}
	})
}

// hasContentFilter must match exactly where the quoted token does.
func TestHasContentFilter(t *testing.T) {
	for _, in := range []string{
		``,
		`content_filter`,
		`"content_filter"`,
		`"content_filter`,
		`content_filter"`,
		`{"finish_reason":"content_filter"}`,
		`{"content":"say \"content_filter\" twice"}`,
		`{"content":"content_filter","finish_reason":"stop"}`,
		`{"content":"content_filter","finish_reason":"content_filter"}`,
		`{"content":"content_filtered","finish_reason":"stop"}`,
		`data: {"choices":[{"finish_reason":"content_filter"}]}`,
	} {
		want := bytes.Contains([]byte(in), []byte(`"content_filter"`))
		if got := hasContentFilter([]byte(in)); got != want {
			t.Errorf("hasContentFilter(%s) = %t, want %t", in, got, want)
		}
	}
}

// Listed models carry bytes built in New; a model built by hand has none
// and computes them per request. Both must give the same request.
func TestPrecomputedMatchesComputed(t *testing.T) {
	ts := newTokenServer(t)
	cfg := claudeConfig(t, ts, "http://vertex.test")
	cfg.SafetySettings = json.RawMessage(aliasSafety)
	cfg.Models["gemini-enforce"] = ModelConfig{ID: "gemini-3.5-flash", SafetySettings: json.RawMessage(reqSafety), SafetySettingsMode: SafetyModeEnforce}
	cfg.Models["gemini-none"] = ModelConfig{ID: "google/gemini-3.5-pro", SafetySettings: json.RawMessage(`[]`), Region: "europe-west4"}
	p := newTestProvider(t, cfg)

	bodies := []string{
		`{"model":"x","messages":[]}`,
		`{"model":"x","messages":[],"safety_settings":` + reqSafety + `}`,
		`{"model":"x","messages":[],"extra_body":{"other":1}}`,
		`{"model":"x","messages":[],"extra_body":{"google":{"safety_settings":` + reqSafety + `}}}`,
	}
	for alias, m := range p.models {
		fresh := &model{alias: m.alias, publisher: m.publisher, id: m.id, loc: m.loc, safety: m.safety, safetyMode: m.safetyMode, dropParams: m.dropParams}
		for _, stream := range []bool{false, true} {
			if got, want := m.predictURL(stream), fresh.predictURL(stream); got != want {
				t.Errorf("%s: predictURL(%t) = %q, want %q", alias, stream, got, want)
			}
		}
		if m.publisher == "anthropic" {
			continue
		}
		for _, body := range bodies {
			got, err := rewriteChatBody([]byte(body), m)
			if err != nil {
				t.Fatalf("%s: %v", alias, err)
			}
			want, err := rewriteChatBody([]byte(body), fresh)
			if err != nil {
				t.Fatalf("%s: %v", alias, err)
			}
			if !bytes.Equal(got, want) {
				t.Errorf("%s, body %s:\n got %s\nwant %s", alias, body, got, want)
			}
		}
	}
}

// BenchmarkRewriteChatBodyResolved runs the typical body against models
// built by New, listed and unlisted, with provider safety settings added.
func BenchmarkRewriteChatBodyResolved(b *testing.B) {
	ts := newTokenServer(b)
	cfg := baseConfig(b, ts)
	cfg.SafetySettings = json.RawMessage(aliasSafety)
	cfg.AllowUnlistedModels = true
	p := newTestProvider(b, cfg)
	body := openAIChatBody(8)
	for _, name := range []string{"gemini-flash", "gemini-2.5-pro"} {
		m, err := p.resolveModel(name)
		if err != nil {
			b.Fatal(err)
		}
		b.Run(fmt.Sprintf("%s/unlisted=%t", name, m.unlisted), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(body)))
			for b.Loop() {
				if _, err := rewriteChatBody(body, m); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkChatResponsePatch prices the content_filter check on the relay:
// "clean" is every normal response (byte scan only), "blocked" the parse
// and patch.
func BenchmarkChatResponsePatch(b *testing.B) {
	clean := fixture(b, "gemini-stop.json")
	blocked := fixture(b, "gemini-blocked.json")
	streamClean := sseDataLines(fixture(b, "gemini-stream-usage.sse"))
	streamBlocked := sseDataLines(fixture(b, "gemini-blocked-stream.sse"))
	cases := []struct {
		name string
		in   []byte
		fn   func([]byte) []byte
	}{
		{"message/clean", clean, patchBlockedMessage},
		{"message/blocked", blocked, patchBlockedMessage},
		{"chunk/clean", streamClean[len(streamClean)-1], patchBlockedChunk},
		{"chunk/blocked", streamBlocked[len(streamBlocked)-1], patchBlockedChunk},
	}
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(tc.in)))
			for b.Loop() {
				_ = tc.fn(tc.in)
			}
		})
	}
}
