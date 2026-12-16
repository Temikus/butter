//go:build integration

package integration

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/temikus/butter/internal/appkey"
	"github.com/temikus/butter/internal/provider/vertex"
)

// vertexEnv is a mock Vertex API, a mock token endpoint and an SA file
// pointing at it.
type vertexEnv struct {
	up        *vertexUpstream
	tokenHits *atomic.Int32
	saPath    string
}

func newVertexEnv(t testing.TB) *vertexEnv {
	t.Helper()
	tok, hits := mockVertexToken(t)
	return &vertexEnv{up: mockVertex(t), tokenHits: hits, saPath: writeVertexSA(t, tok.URL)}
}

// config returns a provider on project test-project, default location
// us-central1. nil models means vertexModels.
func (e *vertexEnv) config(models map[string]vertex.ModelConfig) vertex.Config {
	if models == nil {
		models = vertexModels()
	}
	return vertex.Config{
		Project:         "test-project",
		CredentialsFile: e.saPath,
		Region:          "us-central1",
		BaseURL:         e.up.URL,
		Models:          models,
	}
}

// vertexModels is one alias per Vertex surface.
func vertexModels() map[string]vertex.ModelConfig {
	return map[string]vertex.ModelConfig{
		"gemini-flash": {ID: "gemini-2.5-flash-lite"},
		"claude-coach": {ID: "claude-haiku-4-5", Region: "us-east5"},
		"embed":        {ID: "text-embedding-005"},
	}
}

// vertexServer builds Butter with one vertex provider named "vertex"
// routing every alias in vertexModels, and app keys on.
func vertexServer(t testing.TB, env *vertexEnv) *httptest.Server {
	t.Helper()
	return newServerCfg().
		withVertex("vertex", env.config(nil)).
		withModel("gemini-flash", "vertex").
		withModel("claude-coach", "vertex").
		withModel("embed", "vertex").
		withAppKeys(false).
		build(t)
}

// vendKey creates an app key and returns it.
func vendKey(t testing.TB, butterURL string) string {
	t.Helper()
	resp, err := testClient.Post(butterURL+"/v1/app-keys", "application/json", strings.NewReader(`{"label":"vertex"}`))
	if err != nil {
		t.Fatalf("vend: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusCreated {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("vend status = %d: %s", resp.StatusCode, b)
	}
	var snap appkey.UsageSnapshot
	if err := json.NewDecoder(resp.Body).Decode(&snap); err != nil {
		t.Fatalf("decoding vend response: %v", err)
	}
	return snap.Key
}

// testClient bounds each call, so a hung response fails the test quickly.
var testClient = &http.Client{Timeout: 30 * time.Second}

// post sends body to path with headers and returns the status and the
// whole response body.
func post(t testing.TB, url, body string, headers http.Header) (int, []byte) {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, url, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	for k, vs := range headers {
		for _, v := range vs {
			req.Header.Add(k, v)
		}
	}
	resp, err := testClient.Do(req)
	if err != nil {
		t.Fatalf("POST %s: %v", url, err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("reading response: %v", err)
	}
	return resp.StatusCode, raw
}

// onlyCall returns the single upstream call, failing if there is not one.
func onlyCall(t *testing.T, up *vertexUpstream) vertexCall {
	t.Helper()
	calls := up.Calls()
	if len(calls) != 1 {
		t.Fatalf("upstream got %d calls, want 1", len(calls))
	}
	return calls[0]
}

// jsonField decodes one top-level field of doc into v.
func jsonField(t *testing.T, doc []byte, key string, v any) bool {
	t.Helper()
	var m map[string]json.RawMessage
	if err := json.Unmarshal(doc, &m); err != nil {
		t.Fatalf("decoding %s: %v", doc, err)
	}
	raw, ok := m[key]
	if !ok {
		return false
	}
	if err := json.Unmarshal(raw, v); err != nil {
		t.Fatalf("decoding %q: %v", key, err)
	}
	return true
}

// checkVertexAuth checks the upstream got Butter's token and none of the
// client's credentials.
func checkVertexAuth(t *testing.T, c vertexCall) {
	t.Helper()
	if got := c.Header.Get("Authorization"); got != "Bearer "+vertexToken {
		t.Errorf("upstream Authorization = %q, want the provider token", got)
	}
	for k, vs := range c.Header {
		for _, v := range vs {
			if strings.Contains(v, "client-secret") {
				t.Errorf("client credential forwarded upstream in %s", k)
			}
		}
	}
}

func modelUsage(alias string, prompt, completion int64) func(*appkey.UsageSnapshot) bool {
	return func(u *appkey.UsageSnapshot) bool {
		m := u.Models[alias]
		return m != nil && m.PromptTokens == prompt && m.CompletionTokens == completion
	}
}

func TestVertex_GeminiChatByAlias(t *testing.T) {
	env := newVertexEnv(t)
	butter := vertexServer(t, env)
	key := vendKey(t, butter.URL)

	status, body := post(t, butter.URL+"/v1/chat/completions",
		`{"model":"gemini-flash","messages":[{"role":"user","content":"hi"}]}`,
		http.Header{"X-Butter-App-Key": {key}, "Authorization": {"Bearer client-secret"}})
	if status != http.StatusOK {
		t.Fatalf("status %d: %s", status, body)
	}
	if want := vertexFixture(t, "gemini-stop.json"); !bytes.Equal(body, want) {
		t.Errorf("body not relayed as is:\ngot  %s\nwant %s", body, want)
	}

	c := onlyCall(t, env.up)
	if want := "/v1/projects/test-project/locations/us-central1/endpoints/openapi/chat/completions"; c.Path != want {
		t.Errorf("upstream path %q, want %q", c.Path, want)
	}
	var model string
	jsonField(t, c.Body, "model", &model)
	if model != "google/gemini-2.5-flash-lite" {
		t.Errorf("upstream model %q, want google/gemini-2.5-flash-lite", model)
	}
	checkVertexAuth(t, c)

	waitForUsage(t, butter.URL, key, modelUsage("gemini-flash", 3, 2))
}

func TestVertex_GeminiStreamByAlias(t *testing.T) {
	env := newVertexEnv(t)
	butter := vertexServer(t, env)
	key := vendKey(t, butter.URL)

	status, body := post(t, butter.URL+"/v1/chat/completions",
		`{"model":"gemini-flash","stream":true,"messages":[{"role":"user","content":"hi"}]}`,
		http.Header{"X-Butter-App-Key": {key}})
	if status != http.StatusOK {
		t.Fatalf("status %d: %s", status, body)
	}
	chunks := collectSSEChunks(t, bytes.NewReader(body))
	if !containsContent(chunks, "Hello there") || !containsContent(chunks, ", friend.") {
		t.Errorf("stream content missing: %q", chunks)
	}
	if len(chunks) == 0 || chunks[len(chunks)-1] != "data: [DONE]" {
		t.Errorf("stream does not end with [DONE]: %q", chunks)
	}

	c := onlyCall(t, env.up)
	if !strings.HasSuffix(c.Path, "/locations/us-central1/endpoints/openapi/chat/completions") {
		t.Errorf("upstream path %q", c.Path)
	}
	// Butter asks for usage when an app key is tracking tokens.
	if !bytes.Contains(c.Body, []byte(`"include_usage":true`)) {
		t.Errorf("upstream body lacks stream_options.include_usage: %s", c.Body)
	}
	checkVertexAuth(t, c)

	u := waitForUsage(t, butter.URL, key, modelUsage("gemini-flash", 6, 5))
	if u.StreamRequests != 1 {
		t.Errorf("stream requests %d, want 1", u.StreamRequests)
	}
}

// Vertex Gemini reports reasoning outside completion_tokens, so the recorded
// output is completion + reasoning. The client body is unchanged.
func TestVertex_GeminiThinkingUsage(t *testing.T) {
	env := newVertexEnv(t)
	env.up.setReplies(func(r *vertexReplies) {
		r.chat = vertexFixture(t, "gemini-thinking.json")
		r.chatStream = vertexFixture(t, "gemini-thinking-stream.sse")
	})
	butter := vertexServer(t, env)

	for _, tc := range []struct {
		name, req, fixture string
		output             int64
	}{
		// p18 c2 r1382 t1402
		{"non-stream", `{"model":"gemini-flash","messages":[{"role":"user","content":"x"}]}`, "gemini-thinking.json", 2 + 1382},
		// p18 c2 r1171 t1191, on the last content chunk
		{"stream", `{"model":"gemini-flash","stream":true,"messages":[{"role":"user","content":"x"}]}`, "gemini-thinking-stream.sse", 2 + 1171},
	} {
		t.Run(tc.name, func(t *testing.T) {
			key := vendKey(t, butter.URL)
			status, body := post(t, butter.URL+"/v1/chat/completions", tc.req,
				http.Header{"X-Butter-App-Key": {key}})
			if status != http.StatusOK {
				t.Fatalf("status %d: %s", status, body)
			}
			if want := vertexFixture(t, tc.fixture); !bytes.Equal(body, want) {
				t.Errorf("body not relayed as is:\ngot  %s\nwant %s", body, want)
			}
			waitForUsage(t, butter.URL, key, modelUsage("gemini-flash", 18, tc.output))
		})
	}
}

func TestVertex_ClaudeMessages(t *testing.T) {
	for _, tc := range []struct {
		name, stream, action, fixture string
	}{
		{"non-stream", "false", ":rawPredict", "claude-message.json"},
		{"stream", "true", ":streamRawPredict", "claude-stream.sse"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			env := newVertexEnv(t)
			butter := vertexServer(t, env)
			key := vendKey(t, butter.URL)

			status, body := post(t, butter.URL+"/v1/messages",
				`{"model":"claude-coach","max_tokens":64,"stream":`+tc.stream+`,"messages":[{"role":"user","content":"hi"}]}`,
				http.Header{
					"X-Butter-App-Key": {key},
					"X-Api-Key":        {"client-secret"},
					"Anthropic-Beta":   {"test-beta-1"},
				})
			if status != http.StatusOK {
				t.Fatalf("status %d: %s", status, body)
			}
			if want := vertexFixture(t, tc.fixture); !bytes.Equal(body, want) {
				t.Errorf("body not relayed as is:\ngot  %s\nwant %s", body, want)
			}

			c := onlyCall(t, env.up)
			if want := "/v1/projects/test-project/locations/us-east5/publishers/anthropic/models/claude-haiku-4-5" + tc.action; c.Path != want {
				t.Errorf("upstream path %q, want %q", c.Path, want)
			}
			var discard any
			if jsonField(t, c.Body, "model", &discard) {
				t.Errorf("upstream body keeps model: %s", c.Body)
			}
			var version string
			jsonField(t, c.Body, "anthropic_version", &version)
			if version != "vertex-2023-10-16" {
				t.Errorf("anthropic_version %q, want vertex-2023-10-16", version)
			}
			if got := c.Header.Get("Anthropic-Beta"); got != "test-beta-1" {
				t.Errorf("anthropic-beta %q, want test-beta-1", got)
			}
			if got := c.Header.Get("X-Api-Key"); got != "" {
				t.Errorf("client x-api-key forwarded: %q", got)
			}
			checkVertexAuth(t, c)

			waitForUsage(t, butter.URL, key, modelUsage("claude-coach", 10, 16))
		})
	}
}

func TestVertex_Embeddings(t *testing.T) {
	env := newVertexEnv(t)
	butter := vertexServer(t, env)

	status, body := post(t, butter.URL+"/v1/embeddings",
		`{"model":"embed","input":["hello","world"],"dimensions":256,"encoding_format":"float"}`,
		http.Header{"Authorization": {"Bearer client-secret"}})
	if status != http.StatusOK {
		t.Fatalf("status %d: %s", status, body)
	}

	c := onlyCall(t, env.up)
	if want := "/v1/projects/test-project/locations/us-central1/publishers/google/models/text-embedding-005:predict"; c.Path != want {
		t.Errorf("upstream path %q, want %q", c.Path, want)
	}
	if want := `{"instances":[{"content":"hello"},{"content":"world"}],"parameters":{"outputDimensionality":256}}`; string(c.Body) != want {
		t.Errorf("upstream body %s, want %s", c.Body, want)
	}
	checkVertexAuth(t, c)

	var fixture struct {
		Predictions []struct {
			Embeddings struct {
				Values []float64 `json:"values"`
			} `json:"embeddings"`
		} `json:"predictions"`
	}
	if err := json.Unmarshal(vertexFixture(t, "embed-gemini-embedding-001.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	var got struct {
		Object string `json:"object"`
		Model  string `json:"model"`
		Data   []struct {
			Index     int       `json:"index"`
			Embedding []float64 `json:"embedding"`
		} `json:"data"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(body, &got); err != nil {
		t.Fatalf("decoding %s: %v", body, err)
	}
	if got.Object != "list" || got.Model != "embed" || len(got.Data) != 2 {
		t.Fatalf("response object %q, model %q, %d items", got.Object, got.Model, len(got.Data))
	}
	for i, d := range got.Data {
		want := fixture.Predictions[i].Embeddings.Values
		if d.Index != i || len(d.Embedding) != len(want) || d.Embedding[0] != want[0] || d.Embedding[len(want)-1] != want[len(want)-1] {
			t.Errorf("data[%d]: index %d, %d values; want the fixture's %d values in order", i, d.Index, len(d.Embedding), len(want))
		}
	}
	// Each prediction has statistics.token_count 1.
	if got.Usage.PromptTokens != 2 {
		t.Errorf("prompt_tokens %d, want 2", got.Usage.PromptTokens)
	}
}

// Two aliases on one project and model differ only in their safety
// defaults; a third enforces its own.
func TestVertex_SafetyDefaultsPerAlias(t *testing.T) {
	const strict = `[{"category":"HARM_CATEGORY_HARASSMENT","method":"SEVERITY","threshold":"BLOCK_LOW_AND_ABOVE"}]`
	const client = `[{"category":"HARM_CATEGORY_HARASSMENT","threshold":"BLOCK_NONE"}]`
	env := newVertexEnv(t)
	butter := newServerCfg().
		withVertex("vertex-si", env.config(map[string]vertex.ModelConfig{
			"gemini-strict":   {ID: "gemini-2.5-flash-lite", SafetySettings: json.RawMessage(strict)},
			"gemini-af":       {ID: "gemini-2.5-flash-lite"},
			"gemini-enforced": {ID: "gemini-2.5-flash-lite", SafetySettings: json.RawMessage(strict), SafetySettingsMode: vertex.SafetyModeEnforce},
		})).
		withDefault("vertex-si").
		build(t)

	for _, tc := range []struct {
		name, request string
		want          string // extra_body.google.safety_settings; "" means no extra_body
	}{
		{"alias default applies", `{"model":"gemini-strict","messages":[]}`, strict},
		{"alias without default", `{"model":"gemini-af","messages":[]}`, ""},
		{"request wins in default mode", `{"model":"gemini-strict","safety_settings":` + client + `,"messages":[]}`, client},
		{"alias wins in enforce mode", `{"model":"gemini-enforced","extra_body":{"google":{"safety_settings":` + client + `}},"messages":[]}`, strict},
	} {
		t.Run(tc.name, func(t *testing.T) {
			before := len(env.up.Calls())
			status, body := post(t, butter.URL+"/v1/chat/completions", tc.request, nil)
			if status != http.StatusOK {
				t.Fatalf("status %d: %s", status, body)
			}
			calls := env.up.Calls()
			if len(calls) != before+1 {
				t.Fatalf("upstream got %d new calls, want 1", len(calls)-before)
			}
			c := calls[len(calls)-1]
			if !strings.HasPrefix(c.Path, "/v1/projects/test-project/") {
				t.Errorf("upstream path %q", c.Path)
			}
			var top any
			if jsonField(t, c.Body, "safety_settings", &top) {
				t.Errorf("top-level safety_settings sent upstream: %s", c.Body)
			}
			var extra struct {
				Google struct {
					SafetySettings json.RawMessage `json:"safety_settings"`
				} `json:"google"`
			}
			has := jsonField(t, c.Body, "extra_body", &extra)
			if tc.want == "" {
				if has {
					t.Errorf("extra_body sent for an alias with no safety default: %s", c.Body)
				}
				return
			}
			if !has || !jsonEqual(t, extra.Google.SafetySettings, []byte(tc.want)) {
				t.Errorf("extra_body.google.safety_settings = %s, want %s", extra.Google.SafetySettings, tc.want)
			}
		})
	}
}

func jsonEqual(t *testing.T, a, b []byte) bool {
	t.Helper()
	var x, y any
	if json.Unmarshal(a, &x) != nil || json.Unmarshal(b, &y) != nil {
		return false
	}
	xa, _ := json.Marshal(x)
	ya, _ := json.Marshal(y)
	return bytes.Equal(xa, ya)
}

// A model the provider does not list is a 404 and never reaches Vertex.
func TestVertex_UnlistedModelRefused(t *testing.T) {
	env := newVertexEnv(t)
	butter := newServerCfg().
		withVertex("vertex", env.config(nil)).
		withDefault("vertex").
		build(t)

	for _, tc := range []struct{ path, body string }{
		{"/v1/chat/completions", `{"model":"gemini-unlisted","messages":[]}`},
		{"/v1/messages", `{"model":"claude-unlisted","max_tokens":8,"messages":[]}`},
		{"/v1/embeddings", `{"model":"embed-unlisted","input":"x"}`},
	} {
		status, body := post(t, butter.URL+tc.path, tc.body, nil)
		if status != http.StatusNotFound {
			t.Errorf("%s: status %d, want 404: %s", tc.path, status, body)
		}
		if !bytes.Contains(body, []byte("is not configured")) {
			t.Errorf("%s: body %s does not name the cause", tc.path, body)
		}
	}
	if n := len(env.up.Calls()); n != 0 {
		t.Errorf("upstream got %d calls for unlisted models, want 0", n)
	}
}

// Bedrock is first for the alias and unavailable; Butter retries it, then
// serves the request from Vertex.
func TestVertex_FailoverFromBedrock(t *testing.T) {
	bedrockMock, bedrockHits := mockBedrockUnavailable(t)
	env := newVertexEnv(t)
	butter := newServerCfg().
		withProvider("bedrock", bedrockMock.URL).
		withVertex("vertex-fallbacks", env.config(nil)).
		withModel("claude-coach", "bedrock", "vertex-fallbacks").
		withFailover().
		build(t)

	status, body := post(t, butter.URL+"/v1/messages",
		`{"model":"claude-coach","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`, nil)
	if status != http.StatusOK {
		t.Fatalf("status %d: %s", status, body)
	}
	if want := vertexFixture(t, "claude-message.json"); !bytes.Equal(body, want) {
		t.Errorf("body is not the Vertex reply:\ngot  %s\nwant %s", body, want)
	}
	// MaxRetries is 2 in build, so Bedrock sees three attempts.
	if n := bedrockHits.Load(); n != 3 {
		t.Errorf("bedrock got %d calls, want 3", n)
	}
	c := onlyCall(t, env.up)
	if !strings.HasSuffix(c.Path, "/publishers/anthropic/models/claude-haiku-4-5:rawPredict") {
		t.Errorf("upstream path %q", c.Path)
	}
	checkVertexAuth(t, c)
}

// Gemini blocks a reply with finish_reason content_filter and no message
// (non-stream) or delta (stream). Clients get the missing object.
func TestVertex_BlockedReply(t *testing.T) {
	env := newVertexEnv(t)
	env.up.setReplies(func(r *vertexReplies) {
		r.chat = vertexFixture(t, "gemini-blocked.json")
		r.chatStream = vertexFixture(t, "gemini-blocked-stream.sse")
	})
	butter := vertexServer(t, env)
	key := vendKey(t, butter.URL)

	type choice struct {
		FinishReason string          `json:"finish_reason"`
		Message      json.RawMessage `json:"message"`
		Delta        json.RawMessage `json:"delta"`
	}

	t.Run("non-stream", func(t *testing.T) {
		status, body := post(t, butter.URL+"/v1/chat/completions",
			`{"model":"gemini-flash","messages":[{"role":"user","content":"x"}]}`,
			http.Header{"X-Butter-App-Key": {key}})
		if status != http.StatusOK {
			t.Fatalf("status %d: %s", status, body)
		}
		var choices []choice
		jsonField(t, body, "choices", &choices)
		if len(choices) != 1 || choices[0].FinishReason != "content_filter" {
			t.Fatalf("choices %s", body)
		}
		if !jsonEqual(t, choices[0].Message, []byte(`{"role":"assistant","content":null}`)) {
			t.Errorf("message = %s, want role assistant and null content", choices[0].Message)
		}
		waitForUsage(t, butter.URL, key, modelUsage("gemini-flash", 117, 172))
	})

	t.Run("stream", func(t *testing.T) {
		status, body := post(t, butter.URL+"/v1/chat/completions",
			`{"model":"gemini-flash","stream":true,"messages":[{"role":"user","content":"x"}]}`, nil)
		if status != http.StatusOK {
			t.Fatalf("status %d: %s", status, body)
		}
		chunks := collectSSEChunks(t, bytes.NewReader(body))
		if !containsContent(chunks, "Here are 20 company") {
			t.Errorf("first chunk missing: %q", chunks)
		}
		var blocked *choice
		for _, ch := range chunks {
			if !strings.Contains(ch, "content_filter") {
				continue
			}
			var choices []choice
			jsonField(t, []byte(strings.TrimPrefix(ch, "data: ")), "choices", &choices)
			if len(choices) == 1 {
				blocked = &choices[0]
			}
		}
		if blocked == nil {
			t.Fatalf("no content_filter chunk in %q", chunks)
		}
		if !jsonEqual(t, blocked.Delta, []byte(`{}`)) {
			t.Errorf("blocked chunk delta = %s, want {}", blocked.Delta)
		}
	})
}

// syncBuffer is a bytes.Buffer safe for concurrent log writes.
type syncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// The OAuth token goes upstream only in the Authorization header: never in
// a URL, a client response or a log line, on success or on upstream error.
func TestVertex_TokenNotExposed(t *testing.T) {
	env := newVertexEnv(t)
	logs := &syncBuffer{}
	butter := newServerCfg().
		withVertex("vertex", env.config(nil)).
		withModel("gemini-flash", "vertex").
		withModel("claude-coach", "vertex").
		withModel("embed", "vertex").
		withLogOutput(logs).
		build(t)

	requests := []struct{ path, body string }{
		{"/v1/chat/completions", `{"model":"gemini-flash","messages":[]}`},
		{"/v1/chat/completions", `{"model":"gemini-flash","stream":true,"messages":[]}`},
		{"/v1/messages", `{"model":"claude-coach","max_tokens":8,"messages":[]}`},
		{"/v1/messages", `{"model":"claude-coach","max_tokens":8,"stream":true,"messages":[]}`},
		{"/v1/embeddings", `{"model":"embed","input":["x","y"]}`},
	}
	var replies [][]byte
	run := func(wantOK bool) {
		for _, r := range requests {
			status, body := post(t, butter.URL+r.path, r.body, nil)
			if (status == http.StatusOK) != wantOK {
				t.Errorf("%s %s: status %d", r.path, r.body, status)
			}
			replies = append(replies, body)
		}
	}
	run(true)
	env.up.setReplies(func(r *vertexReplies) { r.status = http.StatusServiceUnavailable })
	run(false)

	calls := env.up.Calls()
	if len(calls) != 2*len(requests) {
		t.Fatalf("upstream got %d calls, want %d", len(calls), 2*len(requests))
	}
	for _, c := range calls {
		checkVertexAuth(t, c)
		if strings.Contains(c.Path+"?"+c.Query, vertexToken) {
			t.Errorf("token in upstream URL %s?%s", c.Path, c.Query)
		}
	}
	for _, b := range replies {
		if bytes.Contains(b, []byte(vertexToken)) {
			t.Errorf("token in client response: %s", b)
		}
	}
	if l := logs.String(); l == "" {
		t.Error("no logs captured; the check would be empty")
	} else if strings.Contains(l, vertexToken) {
		t.Errorf("token in server logs:\n%s", l)
	}
	// One fetch at startup serves every request.
	if n := env.tokenHits.Load(); n != 1 {
		t.Errorf("token endpoint got %d fetches, want 1", n)
	}
}

// ─── Benchmarks ──────────────────────────────────────────────────────────────
//
// Whole requests through Butter to the mock Vertex, token already fetched:
//   go test -tags integration -run '^$' -bench Vertex -benchmem ./tests/integration/

func benchVertex(b *testing.B, path, body string) {
	env := newVertexEnv(b)
	env.up.stopLogging()
	butter := newServerCfg().
		withVertex("vertex", env.config(nil)).
		withModel("gemini-flash", "vertex").
		withModel("claude-coach", "vertex").
		withModel("embed", "vertex").
		build(b)
	client := butter.Client()
	url := butter.URL + path
	payload := []byte(body)

	b.ReportAllocs()
	for b.Loop() {
		resp, err := client.Post(url, "application/json", bytes.NewReader(payload))
		if err != nil {
			b.Fatal(err)
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			b.Fatalf("status %d", resp.StatusCode)
		}
	}
}

func BenchmarkVertexChatNonStreaming(b *testing.B) {
	benchVertex(b, "/v1/chat/completions", `{"model":"gemini-flash","messages":[{"role":"user","content":"hi"}]}`)
}

func BenchmarkVertexChatStreaming(b *testing.B) {
	benchVertex(b, "/v1/chat/completions", `{"model":"gemini-flash","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
}

func BenchmarkVertexMessages(b *testing.B) {
	benchVertex(b, "/v1/messages", `{"model":"claude-coach","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`)
}

func BenchmarkVertexEmbeddings(b *testing.B) {
	benchVertex(b, "/v1/embeddings", `{"model":"embed","input":["hello","world"]}`)
}
