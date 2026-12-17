//go:build integration

package integration

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"testing"

	"github.com/temikus/butter/internal/provider/bedrock"
	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
	"github.com/temikus/butter/internal/provider/vertex"
)

// /v1/chat/completions for a Claude alias on Vertex: the real provider
// against the mock Vertex API, which answers with the anthropicchat
// fixtures. Those are written by hand from Anthropic's documented shapes
// (see that package's tests), so these tests show butter matches the
// documentation, not that Vertex does.

// Both providers serve the same model under the same aliases. claude-tool
// takes the forced-tool path for structured output.
var (
	claudeChatBedrockModels = map[string]bedrock.ModelConfig{
		"claude":      {ID: "us.anthropic.claude-sonnet-4-6"},
		"claude-tool": {ID: "us.anthropic.claude-sonnet-4-6", StructuredOutput: "tool"},
	}
	claudeChatVertexModels = map[string]vertex.ModelConfig{
		"claude":      {ID: "claude-sonnet-4-6", Region: "us-east5"},
		"claude-tool": {ID: "claude-sonnet-4-6", Region: "us-east5", StructuredOutput: "tool"},
	}
)

// claudeChatIDs maps the made-up IDs in the Bedrock fixtures to the ones
// in the anthropicchat fixtures, so both replies carry the same values.
var claudeChatIDs = strings.NewReplacer(
	"tooluse_1", "toolu_test_01", "tooluse_2", "toolu_test_02",
	"tooluse_o", "toolu_test_o", "tooluse_w", "toolu_test_w",
	"sig-one", "sig-test-1", "sig-two", "sig-test-2",
)

const claudeChatTools = `"tools":[` +
	`{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}},` +
	`{"type":"function","function":{"name":"get_time","parameters":{"type":"object"}}}]`

// claudeChatVolatile matches the two fields the parity check removes.
var claudeChatVolatile = regexp.MustCompile(`"id":"chatcmpl-[^"]*","object":"([a-z.]+)","created":[0-9]+`)

func claudeChatNormalize(b []byte) string {
	return claudeChatVolatile.ReplaceAllString(string(b), `"object":"$1"`)
}

// claudeChatBedrockReply is a Bedrock fixture with its IDs mapped.
func claudeChatBedrockReply(t testing.TB, name string) bedrocktest.Reply {
	return bedrocktest.JSON(claudeChatIDs.Replace(string(bedrockFixture(t, name))))
}

func claudeChatBedrockStream(t testing.TB, name string) bedrocktest.Reply {
	return bedrocktest.Stream(bedrockChatEvents(t, []byte(claudeChatIDs.Replace(string(bedrockFixture(t, name)))))...)
}

// claudeChatBedrockMock answers every call with rep.
func claudeChatBedrockMock(t testing.TB, rep bedrocktest.Reply) *bedrocktest.Server {
	return bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply { return rep })
}

// claudeChatVertexEnv is a mock Vertex that answers Claude calls with the
// named anthropicchat fixture, or with status when it is non-zero.
func claudeChatVertexEnv(t testing.TB, fixture string, status int) *vertexEnv {
	t.Helper()
	env := newVertexEnv(t)
	env.up.setReplies(func(r *vertexReplies) {
		if fixture != "" {
			r.claude = anthropicChatFixture(t, fixture)
			r.claudeStream = r.claude
		}
		r.status = status
	})
	return env
}

func claudeChatBedrockServer(t testing.TB, mock *bedrocktest.Server) *httptest.Server {
	t.Helper()
	return newServerCfg().
		withBedrock(bedrock.Config{AWS: mock.AWSConfig("us-east-1"), Region: "us-east-1", Models: claudeChatBedrockModels}).
		withDefault("bedrock").
		build(t)
}

func claudeChatVertexServer(t testing.TB, env *vertexEnv) *httptest.Server {
	t.Helper()
	return newServerCfg().
		withVertex("vertex-claude", env.config(claudeChatVertexModels)).
		withDefault("vertex-claude").
		withAppKeys(false).
		build(t)
}

type claudeChatRow struct {
	name    string
	req     string
	bedrock bedrocktest.Reply
	vertex  string // anthropicchat fixture; empty with vertexStatus or a refusal
	// vertexStatus non-zero: Vertex answers with that status.
	vertexStatus int
	status       int
	// refused: butter answers status without calling either upstream.
	refused bool
}

const claudeChatSchema = `"response_format":{"type":"json_schema","json_schema":{"name":"person","description":"A person",` +
	`"schema":{"type":"object","properties":{"name":{"type":"string"},"id":{"type":"integer"}},"required":["name"]}}}`

func claudeChatRows(t *testing.T) []claudeChatRow {
	const user = `"messages":[{"role":"user","content":"hi"}]`
	const stream = `"stream":true,"stream_options":{"include_usage":true},`
	nativeJSON := `{"name":"Ada Example","email":"ada@example.com","plan_interest":"Enterprise","demo_requested":true}`
	return []claudeChatRow{
		{name: "text", req: `{"model":"claude",` + user + `}`,
			bedrock: claudeChatBedrockReply(t, "response-text.json"), vertex: "response-text.json", status: 200},
		{name: "text/stream", req: `{"model":"claude",` + stream + user + `}`,
			bedrock: claudeChatBedrockStream(t, "stream-text.json"), vertex: "stream-text.sse", status: 200},
		{name: "tool-use", req: `{"model":"claude",` + claudeChatTools + `,` + user + `}`,
			bedrock: claudeChatBedrockReply(t, "response-tool-use.json"), vertex: "response-tool-use.json", status: 200},
		{name: "tool-use/stream", req: `{"model":"claude",` + stream + claudeChatTools + `,` + user + `}`,
			bedrock: claudeChatBedrockStream(t, "stream-tool-use.json"), vertex: "stream-tool.sse", status: 200},
		{name: "thinking", req: `{"model":"claude","reasoning_effort":"high",` + user + `}`,
			bedrock: claudeChatBedrockReply(t, "response-reasoning.json"), vertex: "response-thinking.json", status: 200},
		{name: "thinking/stream", req: `{"model":"claude","reasoning_effort":"high",` + stream + user + `}`,
			bedrock: claudeChatBedrockStream(t, "stream-reasoning.json"), vertex: "stream-thinking.sse", status: 200},
		{name: "thinking-tool/stream", req: `{"model":"claude","reasoning_effort":"low",` + stream + claudeChatTools + `,` + user + `}`,
			bedrock: bedrocktest.Stream(
				bedrocktest.Event("messageStart", `{"role":"assistant"}`),
				bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"reasoningContent":{"text":"Need the weather."}}}`),
				bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"reasoningContent":{"signature":"sig-test-1"}}}`),
				bedrocktest.Event("contentBlockStop", `{"contentBlockIndex":0}`),
				bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":1,"delta":{"text":"Checking."}}`),
				bedrocktest.Event("contentBlockStop", `{"contentBlockIndex":1}`),
				bedrocktest.Event("contentBlockStart", `{"contentBlockIndex":2,"start":{"toolUse":{"toolUseId":"toolu_test_01","name":"get_weather"}}}`),
				bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":2,"delta":{"toolUse":{"input":"{\"city\":\"Paris\"}"}}}`),
				bedrocktest.Event("contentBlockStop", `{"contentBlockIndex":2}`),
				bedrocktest.Event("messageStop", `{"stopReason":"tool_use"}`),
				bedrocktest.Event("metadata", `{"usage":{"inputTokens":30,"outputTokens":80,"totalTokens":2158,"cacheReadInputTokens":2048,"cacheWriteInputTokens":0},"metrics":{"latencyMs":1}}`),
			),
			vertex: "stream-thinking-tool.sse", status: 200},
		{name: "structured-native", req: `{"model":"claude",` + claudeChatSchema + `,` + user + `}`,
			bedrock: bedrocktest.JSON(`{"output":{"message":{"role":"assistant","content":[{"text":` + bedrockChatQuote(nativeJSON) + `}]}},` +
				`"stopReason":"end_turn","usage":{"inputTokens":90,"outputTokens":30,"totalTokens":120},"metrics":{"latencyMs":1}}`),
			vertex: "response-structured-native.json", status: 200},
		{name: "structured-tool", req: `{"model":"claude-tool",` + claudeChatSchema + `,` + user + `}`,
			bedrock: claudeChatBedrockReply(t, "response-output-tool.json"), vertex: "response-output-tool.json", status: 200},
		{name: "structured-tool/stream", req: `{"model":"claude-tool",` + stream + claudeChatSchema + `,` + user + `}`,
			bedrock: claudeChatBedrockStream(t, "stream-output-tool.json"), vertex: "stream-output-tool.sse", status: 200},
		{name: "structured-tool-client-tool", req: `{"model":"claude-tool",` + claudeChatSchema + `,` + claudeChatTools + `,` + user + `}`,
			bedrock: claudeChatBedrockReply(t, "response-output-tool-client-tool.json"), vertex: "response-output-tool-client-tool.json", status: 200},
		{name: "structured-tool-client-tool/stream", req: `{"model":"claude-tool",` + stream + claudeChatSchema + `,` + claudeChatTools + `,` + user + `}`,
			bedrock: claudeChatBedrockStream(t, "stream-output-tool-client-tool.json"), vertex: "stream-output-tool-client-tool.sse", status: 200},
		{name: "cache-write", req: `{"model":"claude",` + user + `}`,
			bedrock: bedrocktest.JSON(`{"output":{"message":{"role":"assistant","content":[{"text":"Done."}]}},"stopReason":"end_turn",` +
				`"usage":{"inputTokens":21,"outputTokens":393,"totalTokens":188500,"cacheReadInputTokens":0,"cacheWriteInputTokens":188086},"metrics":{"latencyMs":1}}`),
			vertex: "response-cached-write.json", status: 200},
		{name: "cache-read", req: `{"model":"claude",` + user + `}`,
			bedrock: bedrocktest.JSON(`{"output":{"message":{"role":"assistant","content":[{"text":"Done."}]}},"stopReason":"end_turn",` +
				`"usage":{"inputTokens":21,"outputTokens":393,"totalTokens":188500,"cacheReadInputTokens":188086,"cacheWriteInputTokens":0},"metrics":{"latencyMs":1}}`),
			vertex: "response-cached-read.json", status: 200},
		{name: "stop-context-window", req: `{"model":"claude",` + user + `}`,
			bedrock: bedrocktest.JSON(`{"output":{"message":{"role":"assistant","content":[{"text":"The list goes on"}]}},` +
				`"stopReason":"model_context_window_exceeded","usage":{"inputTokens":150000,"outputTokens":50000,"totalTokens":200000},"metrics":{"latencyMs":1}}`),
			vertex: "response-stop-context-window.json", status: 200},

		// Refused by butter on both providers before any upstream call.
		{name: "refused/remote-image", status: 400, refused: true,
			req: `{"model":"claude","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}`},
		{name: "refused/logit_bias", status: 400, refused: true, req: `{"model":"claude","logit_bias":{"1":1},` + user + `}`},
		{name: "refused/n", status: 400, refused: true, req: `{"model":"claude","n":2,` + user + `}`},
		{name: "refused/role", status: 400, refused: true, req: `{"model":"claude","messages":[{"role":"narrator","content":"hi"}]}`},
		{name: "refused/reserved-tool", status: 400, refused: true,
			req: `{"model":"claude","tools":[{"type":"function","function":{"name":"butter_structured_output","parameters":{"type":"object"}}}],` + user + `}`},
		{name: "refused/stream", status: 400, refused: true, req: `{"model":"claude","logit_bias":{"1":1},` + stream + user + `}`},

		// Upstream errors keep their status.
		{name: "upstream-429", req: `{"model":"claude",` + user + `}`, status: 429, vertexStatus: 429,
			bedrock: bedrocktest.Error(http.StatusTooManyRequests, "ThrottlingException", "slow down")},
		{name: "upstream-429/stream", req: `{"model":"claude",` + stream + user + `}`, status: 429, vertexStatus: 429,
			bedrock: bedrocktest.Error(http.StatusTooManyRequests, "ThrottlingException", "slow down")},
		{name: "upstream-400", req: `{"model":"claude",` + user + `}`, status: 400, vertexStatus: 400,
			bedrock: bedrocktest.Error(http.StatusBadRequest, "ValidationException", "bad request")},
	}
}

// Every row goes through butter twice: once served by Bedrock, once by
// Vertex. Both give the same status. A 200 gives the same body or chunks
// once id and created are removed.
func TestVertexClaudeChat_BedrockParity(t *testing.T) {
	for _, row := range claudeChatRows(t) {
		t.Run(row.name, func(t *testing.T) {
			bmock := claudeChatBedrockMock(t, row.bedrock)
			env := claudeChatVertexEnv(t, row.vertex, row.vertexStatus)
			bStatus, bRaw := post(t, claudeChatBedrockServer(t, bmock).URL+"/v1/chat/completions", row.req, nil)
			vStatus, vRaw := post(t, claudeChatVertexServer(t, env).URL+"/v1/chat/completions", row.req, nil)

			if bStatus != row.status || vStatus != row.status {
				t.Fatalf("status: bedrock %d, vertex %d, want %d\nbedrock %s\nvertex  %s", bStatus, vStatus, row.status, bRaw, vRaw)
			}
			bCalls, vCalls := len(bmock.Calls()), len(env.up.Calls())
			if row.refused && (bCalls != 0 || vCalls != 0) {
				t.Errorf("upstream calls: bedrock %d, vertex %d, want 0", bCalls, vCalls)
			} else if !row.refused && (bCalls != 1 || vCalls != 1) {
				t.Errorf("upstream calls: bedrock %d, vertex %d, want 1", bCalls, vCalls)
			}
			if row.status != http.StatusOK {
				for side, raw := range map[string][]byte{"bedrock": bRaw, "vertex": vRaw} {
					var e struct {
						Error struct {
							Message string `json:"message"`
						} `json:"error"`
					}
					if json.Unmarshal(raw, &e) != nil || e.Error.Message == "" {
						t.Errorf("%s error body has no error.message: %s", side, raw)
					}
				}
				return
			}

			want := claudeChatNormalize(bRaw)
			got := claudeChatNormalize(vRaw)
			if !strings.Contains(row.req, `"stream":true`) {
				if got != want {
					t.Errorf("body differs:\n  vertex  %s\n  bedrock %s", got, want)
				}
				return
			}
			gs, ws := strings.Split(got, "\n\n"), strings.Split(want, "\n\n")
			if len(gs) != len(ws) {
				t.Fatalf("%d chunks, Bedrock %d:\nvertex\n%s\nbedrock\n%s", len(gs), len(ws), got, want)
			}
			for i := range gs {
				if gs[i] != ws[i] {
					t.Errorf("chunk %d:\n  vertex  %s\n  bedrock %s", i, gs[i], ws[i])
				}
			}
			if !strings.HasSuffix(got, "data: [DONE]\n\n") {
				t.Errorf("stream does not end with [DONE]: %s", got)
			}
		})
	}
}

// One alias on both providers; the first answers 503. Butter retries it,
// then the second serves the request in OpenAI format.
func TestVertexClaudeChat_Failover(t *testing.T) {
	for _, bedrockFirst := range []bool{true, false} {
		for _, stream := range []bool{false, true} {
			name := "vertex-then-bedrock"
			if bedrockFirst {
				name = "bedrock-then-vertex"
			}
			req := `{"model":"claude","messages":[{"role":"user","content":"hi"}]}`
			if stream {
				name += "/stream"
				req = `{"model":"claude","stream":true,"messages":[{"role":"user","content":"hi"}]}`
			}
			t.Run(name, func(t *testing.T) {
				brep, vstatus := bedrocktest.Error(http.StatusServiceUnavailable, "ServiceUnavailableException", "down"), 0
				order := []string{"bedrock", "vertex-claude"}
				if !bedrockFirst {
					brep, vstatus = claudeChatBedrockReply(t, "response-text.json"), http.StatusServiceUnavailable
					if stream {
						brep = claudeChatBedrockStream(t, "stream-text.json")
					}
					order = []string{"vertex-claude", "bedrock"}
				}
				fixture := "response-text.json"
				if stream {
					fixture = "stream-text.sse"
				}
				bmock := claudeChatBedrockMock(t, brep)
				env := claudeChatVertexEnv(t, fixture, vstatus)
				butter := newServerCfg().
					withBedrock(bedrock.Config{AWS: bmock.AWSConfig("us-east-1"), Region: "us-east-1", Models: claudeChatBedrockModels}).
					withVertex("vertex-claude", env.config(claudeChatVertexModels)).
					withModel("claude", order...).
					withFailover().
					build(t)

				status, raw := post(t, butter.URL+"/v1/chat/completions", req, nil)
				if status != http.StatusOK {
					t.Fatalf("status %d: %s", status, raw)
				}
				var content, model string
				if stream {
					chunks := bedrockChatSSE(t, raw)
					deltas, _ := bedrockChatDeltas(chunks)
					for _, d := range deltas {
						s, _ := d["content"].(string)
						content += s
					}
					model, _ = chunks[0]["model"].(string)
				} else {
					body := bedrockChatDecode(t, raw)
					msg, _ := bedrockChatMessage(t, body)
					content, _ = msg["content"].(string)
					model, _ = body["model"].(string)
				}
				if !strings.HasPrefix(content, "Hello, \"world\".\n") || model != "claude" {
					t.Errorf("content %q, model %q", content, model)
				}
				// MaxRetries is 2 in build: the failing provider sees three attempts.
				failing, serving := len(bmock.Calls()), len(env.up.Calls())
				if !bedrockFirst {
					failing, serving = serving, failing
				}
				if failing != 3 || serving != 1 {
					t.Errorf("calls: failing provider %d, serving provider %d, want 3, 1", failing, serving)
				}
			})
		}
	}
}

// One alias on both providers; the first one's stream errors before any
// content, after its 200. Butter fails over and the client gets the
// second provider's whole stream, as that provider alone sends it.
func TestVertexClaudeChat_StreamErrorBeforeContentFailsOver(t *testing.T) {
	const req = `{"model":"claude","stream":true,"messages":[{"role":"user","content":"hi"}]}`
	// Bedrock throttles (429, in retry_on: three attempts); Vertex is
	// overloaded (529, not in retry_on: one attempt).
	bedrockErr := bedrocktest.Stream(
		bedrocktest.Event("messageStart", `{"role":"assistant"}`),
		bedrocktest.Exception("throttlingException", "slow down"))
	vertexErr := []byte("event: message_start\ndata: " +
		`{"type":"message_start","message":{"id":"msg_test_01","type":"message","role":"assistant","content":[]}}` + "\n\n" +
		"event: error\ndata: " + `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}` + "\n\n")

	for _, bedrockFirst := range []bool{true, false} {
		name := "vertex-then-bedrock"
		if bedrockFirst {
			name = "bedrock-then-vertex"
		}
		t.Run(name, func(t *testing.T) {
			brep := claudeChatBedrockStream(t, "stream-text.json")
			order := []string{"vertex-claude", "bedrock"}
			if bedrockFirst {
				brep, order = bedrockErr, []string{"bedrock", "vertex-claude"}
			}
			bmock := claudeChatBedrockMock(t, brep)
			env := claudeChatVertexEnv(t, "stream-text.sse", 0)
			if !bedrockFirst {
				env.up.setReplies(func(r *vertexReplies) { r.claudeStream = vertexErr })
			}
			butter := newServerCfg().
				withBedrock(bedrock.Config{AWS: bmock.AWSConfig("us-east-1"), Region: "us-east-1", Models: claudeChatBedrockModels}).
				withVertex("vertex-claude", env.config(claudeChatVertexModels)).
				withModel("claude", order...).
				withFailover().
				build(t)

			status, raw := post(t, butter.URL+"/v1/chat/completions", req, nil)
			if status != http.StatusOK {
				t.Fatalf("status %d: %s", status, raw)
			}
			bedrockChatSSE(t, raw) // checks the chunks and the [DONE]

			var alone *httptest.Server
			if bedrockFirst {
				alone = claudeChatVertexServer(t, claudeChatVertexEnv(t, "stream-text.sse", 0))
			} else {
				alone = claudeChatBedrockServer(t, claudeChatBedrockMock(t, claudeChatBedrockStream(t, "stream-text.json")))
			}
			wantStatus, want := post(t, alone.URL+"/v1/chat/completions", req, nil)
			if wantStatus != http.StatusOK {
				t.Fatalf("serving provider alone: status %d: %s", wantStatus, want)
			}
			if got, want := claudeChatNormalize(raw), claudeChatNormalize(want); got != want {
				t.Errorf("stream:\n%s\nwant the serving provider's:\n%s", got, want)
			}

			failing, serving, wantFailing := len(bmock.Calls()), len(env.up.Calls()), 3
			if !bedrockFirst {
				failing, serving, wantFailing = serving, failing, 1
			}
			if failing != wantFailing || serving != 1 {
				t.Errorf("calls: failing provider %d, serving provider %d, want %d, 1", failing, serving, wantFailing)
			}
		})
	}
}

// App-key usage on both chat paths. The stream request carries no
// stream_options: the transport adds include_usage. Counts include cache
// reads and writes.
func TestVertexClaudeChat_AppKeyUsage(t *testing.T) {
	env := claudeChatVertexEnv(t, "response-cached-read.json", 0)
	butter := claudeChatVertexServer(t, env)
	key := vendKey(t, butter.URL)
	hdr := http.Header{"X-Butter-App-Key": {key}}

	if status, raw := post(t, butter.URL+"/v1/chat/completions",
		`{"model":"claude","messages":[{"role":"user","content":"hi"}]}`, hdr); status != http.StatusOK {
		t.Fatalf("chat status %d: %s", status, raw)
	}
	waitForUsage(t, butter.URL, key, modelUsage("claude", 21+188086, 393))

	env.up.setReplies(func(r *vertexReplies) { r.claudeStream = anthropicChatFixture(t, "stream-thinking.sse") })
	if status, raw := post(t, butter.URL+"/v1/chat/completions",
		`{"model":"claude","stream":true,"messages":[{"role":"user","content":"hi"}]}`, hdr); status != http.StatusOK {
		t.Fatalf("stream status %d: %s", status, raw)
	}
	snap := waitForUsage(t, butter.URL, key, modelUsage("claude", 21+188086+28+1600+1898, 393+253))
	if snap.StreamRequests != 1 || snap.NonStreamRequests != 1 {
		t.Errorf("stream, non-stream requests = %d, %d, want 1, 1", snap.StreamRequests, snap.NonStreamRequests)
	}
	for _, c := range env.up.Calls() {
		checkVertexAuth(t, c)
	}
}

// json_schema on the native path goes out as output_config.format; on the
// tool path as the butter_structured_output tool, forced. Either way the
// JSON comes back as content with finish_reason stop.
func TestVertexClaudeChat_StructuredOutput(t *testing.T) {
	const schema = `{"type":"object","properties":{"name":{"type":"string"},"id":{"type":"integer"}},"required":["name"]}`
	tests := []struct {
		name, alias, fixture, want string
		stream                     bool
	}{
		{"native", "claude", "response-structured-native.json",
			`{"name":"Ada Example","email":"ada@example.com","plan_interest":"Enterprise","demo_requested":true}`, false},
		// No native stream fixture: the text block's deltas are the content.
		{"native/stream", "claude", "stream-text.sse", "Hello, \"world\".\n", true},
		{"tool", "claude-tool", "response-output-tool.json", bedrockStructuredAnswer, false},
		// A stream has already sent the text before the output tool; the
		// body drops it. Bedrock does the same.
		{"tool/stream", "claude-tool", "stream-output-tool.sse", "Here is the record." + bedrockStructuredAnswer, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			env := claudeChatVertexEnv(t, tt.fixture, 0)
			butter := claudeChatVertexServer(t, env)
			req := `{"model":"` + tt.alias + `",` + claudeChatSchema + `,"messages":[{"role":"user","content":"Who?"}]}`
			if tt.stream {
				req = `{"model":"` + tt.alias + `","stream":true,` + claudeChatSchema + `,"messages":[{"role":"user","content":"Who?"}]}`
			}
			status, raw := post(t, butter.URL+"/v1/chat/completions", req, nil)
			if status != http.StatusOK {
				t.Fatalf("status %d: %s", status, raw)
			}
			content, finish := bedrockStructuredContent(t, raw, tt.stream)
			if content != tt.want || finish != "stop" {
				t.Errorf("content %q, finish_reason %q, want %q, stop", content, finish, tt.want)
			}

			c := onlyCall(t, env.up)
			wantPath := ":rawPredict"
			if tt.stream {
				wantPath = ":streamRawPredict"
			}
			if !strings.HasSuffix(c.Path, "/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-6"+wantPath) {
				t.Errorf("upstream path %q", c.Path)
			}
			sent := bedrockChatDecode(t, c.Body)
			if tt.alias == "claude" {
				bedrockChatEqual(t, "output_config", sent["output_config"], `{"format":{"type":"json_schema","schema":`+
					`{"type":"object","properties":{"name":{"type":"string"},"id":{"type":"integer"}},"required":["name"],"additionalProperties":false}}}`)
				if _, ok := sent["tools"]; ok {
					t.Errorf("native request has tools: %v", sent["tools"])
				}
				return
			}
			if _, ok := sent["output_config"]; ok {
				t.Errorf("tool-path request has output_config: %v", sent["output_config"])
			}
			bedrockChatEqual(t, "tools", sent["tools"], `[{"name":"butter_structured_output","description":"A person","input_schema":`+schema+`}]`)
			bedrockChatEqual(t, "tool_choice", sent["tool_choice"], `{"type":"tool","name":"butter_structured_output"}`)
		})
	}
}

// Turn 1 returns thinking blocks; the client sends them back in turn 2,
// unchanged, and butter puts them first in the assistant turn.
func TestVertexClaudeChat_ThinkingRoundTrip(t *testing.T) {
	const user = `{"role":"user","content":"Weather in Paris?"}`

	// Streamed: thinking, text and a tool call, then the tool result.
	t.Run("tool/stream", func(t *testing.T) {
		env := claudeChatVertexEnv(t, "stream-thinking-tool.sse", 0)
		butter := claudeChatVertexServer(t, env)
		status, raw := post(t, butter.URL+"/v1/chat/completions",
			`{"model":"claude","stream":true,"reasoning_effort":"low",`+claudeChatTools+`,"messages":[`+user+`]}`, nil)
		if status != http.StatusOK {
			t.Fatalf("turn 1 status %d: %s", status, raw)
		}
		chunks := bedrockChatSSE(t, raw)
		toolCalls, thinking := bedrockChatRebuild(t, chunks)
		bedrockChatEqual(t, "turn 1 tool_calls", toolCalls,
			`[{"id":"toolu_test_01","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]`)
		bedrockChatEqual(t, "turn 1 thinking_blocks", thinking,
			`[{"type":"thinking","thinking":"Need the weather.","signature":"sig-test-1"}]`)
		deltas, _ := bedrockChatDeltas(chunks)
		var text string
		for _, d := range deltas {
			s, _ := d["content"].(string)
			text += s
		}
		if text != "Checking." {
			t.Errorf("turn 1 content = %q", text)
		}

		env.up.setReplies(func(r *vertexReplies) { r.claude = anthropicChatFixture(t, "response-text.json") })
		tc, _ := json.Marshal(toolCalls)
		tb, _ := json.Marshal(thinking)
		req2 := `{"model":"claude",` + claudeChatTools + `,"messages":[` + user + `,` +
			`{"role":"assistant","content":"Checking.","tool_calls":` + string(tc) + `,"thinking_blocks":` + string(tb) + `},` +
			`{"role":"tool","tool_call_id":"toolu_test_01","content":"18C"}]}`
		if status, raw := post(t, butter.URL+"/v1/chat/completions", req2, nil); status != http.StatusOK {
			t.Fatalf("turn 2 status %d: %s", status, raw)
		}
		calls := env.up.Calls()
		if len(calls) != 2 {
			t.Fatalf("upstream calls = %d, want 2", len(calls))
		}
		sent := bedrockChatDecode(t, calls[1].Body)
		bedrockChatEqual(t, "turn 2 messages", sent["messages"], `[
			{"role":"user","content":[{"type":"text","text":"Weather in Paris?"}]},
			{"role":"assistant","content":[
				{"type":"thinking","thinking":"Need the weather.","signature":"sig-test-1"},
				{"type":"text","text":"Checking."},
				{"type":"tool_use","id":"toolu_test_01","name":"get_weather","input":{"city":"Paris"}}
			]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_test_01","content":[{"type":"text","text":"18C"}]}]}
		]`)
		if _, ok := sent["tools"]; !ok {
			t.Error("turn 2 declares no tools")
		}
	})

	// Not streamed: thinking and redacted thinking go back in their order.
	t.Run("redacted/body", func(t *testing.T) {
		env := claudeChatVertexEnv(t, "response-thinking.json", 0)
		butter := claudeChatVertexServer(t, env)
		status, raw := post(t, butter.URL+"/v1/chat/completions",
			`{"model":"claude","reasoning_effort":"high","messages":[{"role":"user","content":"2+2?"}]}`, nil)
		if status != http.StatusOK {
			t.Fatalf("turn 1 status %d: %s", status, raw)
		}
		msg, _ := bedrockChatMessage(t, bedrockChatDecode(t, raw))
		bedrockChatEqual(t, "turn 1 thinking_blocks", msg["thinking_blocks"], `[
			{"type":"thinking","thinking":"First, add.","signature":"sig-test-1"},
			{"type":"redacted_thinking","data":"c2VjcmV0"},
			{"type":"thinking","thinking":" Then check.","signature":"sig-test-2"}]`)

		tb, _ := json.Marshal(msg["thinking_blocks"])
		req2 := `{"model":"claude","reasoning_effort":"high","messages":[{"role":"user","content":"2+2?"},` +
			`{"role":"assistant","content":"4","thinking_blocks":` + string(tb) + `},` +
			`{"role":"user","content":"And 3+3?"}]}`
		if status, raw := post(t, butter.URL+"/v1/chat/completions", req2, nil); status != http.StatusOK {
			t.Fatalf("turn 2 status %d: %s", status, raw)
		}
		calls := env.up.Calls()
		if len(calls) != 2 {
			t.Fatalf("upstream calls = %d, want 2", len(calls))
		}
		sent := bedrockChatDecode(t, calls[1].Body)
		msgs, _ := sent["messages"].([]any)
		if len(msgs) != 3 {
			t.Fatalf("turn 2 messages = %v", sent["messages"])
		}
		bedrockChatEqual(t, "turn 2 assistant", msgs[1], `{"role":"assistant","content":[
			{"type":"thinking","thinking":"First, add.","signature":"sig-test-1"},
			{"type":"redacted_thinking","data":"c2VjcmV0"},
			{"type":"thinking","thinking":" Then check.","signature":"sig-test-2"},
			{"type":"text","text":"4"}]}`)
	})
}

// ─── Benchmarks ──────────────────────────────────────────────────────────────
//
// The input of BenchmarkBedrockChat*, served by Vertex from the matching
// anthropicchat fixtures:
//   go test -tags integration -run '^$' -bench 'ClaudeChat|BedrockChat' -benchmem ./tests/integration/

func benchVertexClaudeChat(b *testing.B, body string) {
	env := claudeChatVertexEnv(b, "", 0)
	env.up.setReplies(func(r *vertexReplies) {
		r.claude = anthropicChatFixture(b, "response-text.json")
		r.claudeStream = anthropicChatFixture(b, "stream-text.sse")
	})
	env.up.stopLogging()
	butter := newServerCfg().
		withVertex("vertex", env.config(claudeChatVertexModels)).
		withDefault("vertex").
		build(b)
	client := butter.Client()
	url := butter.URL + "/v1/chat/completions"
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

func BenchmarkVertexClaudeChatNonStreaming(b *testing.B) {
	benchVertexClaudeChat(b, `{"model":"claude","messages":[{"role":"user","content":"hi"}]}`)
}

func BenchmarkVertexClaudeChatStreaming(b *testing.B) {
	benchVertexClaudeChat(b, `{"model":"claude","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
}
