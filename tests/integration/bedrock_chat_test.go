//go:build integration

package integration

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/bedrock"
	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
)

// /v1/chat/completions on Bedrock: the real provider and AWS SDK against
// the bedrocktest mock, through Converse and ConverseStream. Replies are the
// provider's unit-test fixtures, so both levels read the same shapes.

const bedrockChatTestdata = "../../internal/provider/bedrock/testdata/"

func bedrockChatFixture(t testing.TB, name string) string {
	t.Helper()
	b, err := os.ReadFile(bedrockChatTestdata + name)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// bedrockChatEvents reads a stream fixture: a JSON array of {type, payload}.
func bedrockChatEvents(t testing.TB, fixture string) []bedrocktest.StreamEvent {
	t.Helper()
	var raw []struct {
		Type    string          `json:"type"`
		Payload json.RawMessage `json:"payload"`
	}
	if err := json.Unmarshal([]byte(fixture), &raw); err != nil {
		t.Fatalf("stream fixture: %v", err)
	}
	evs := make([]bedrocktest.StreamEvent, len(raw))
	for i, r := range raw {
		evs[i] = bedrocktest.Event(r.Type, string(r.Payload))
	}
	return evs
}

// bedrockChatMock answers Converse with reply and ConverseStream with events.
func bedrockChatMock(t testing.TB, reply string, events []bedrocktest.StreamEvent) *bedrocktest.Server {
	return bedrocktest.New(t, func(c bedrocktest.Call) bedrocktest.Reply {
		switch c.Operation {
		case bedrocktest.OpConverse:
			return bedrocktest.JSON(reply)
		case bedrocktest.OpConverseStream:
			return bedrocktest.Stream(events...)
		}
		return bedrocktest.Error(http.StatusBadRequest, "ValidationException", "unexpected "+c.Operation)
	})
}

// bedrockChatModels covers the provider region, an alias region and an
// application inference profile.
var bedrockChatModels = map[string]bedrock.ModelConfig{
	"claude":     {ID: "us.anthropic.claude-sonnet-5-5"},
	"nova-west":  {ID: "amazon.nova-2-lite-v1:0", Region: "us-west-2"},
	"claude-app": {ID: "anthropic.claude-sonnet-5-5", InferenceProfile: bedrockProfileARN, Region: "us-west-2"},
}

// bedrockChatServer builds Butter with Bedrock as the default provider,
// region us-east-1, and app keys on.
func bedrockChatServer(t testing.TB, mock *bedrocktest.Server) *httptest.Server {
	t.Helper()
	return newServerCfg().
		withBedrock(bedrock.Config{AWS: mock.AWSConfig("us-east-1"), Region: "us-east-1", Models: bedrockChatModels}).
		withDefault("bedrock").
		withAppKeys(false).
		build(t)
}

// bedrockChatSSE splits a stream body into its JSON chunks. It fails
// unless the body ends with data: [DONE].
func bedrockChatSSE(t *testing.T, body []byte) []map[string]any {
	t.Helper()
	var chunks []map[string]any
	done := false
	sc := bufio.NewScanner(bytes.NewReader(body))
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok {
			continue
		}
		if done {
			t.Fatalf("data after [DONE]: %s", body)
		}
		if data == "[DONE]" {
			done = true
			continue
		}
		var c map[string]any
		if err := json.Unmarshal([]byte(data), &c); err != nil {
			t.Fatalf("chunk %q: %v", data, err)
		}
		chunks = append(chunks, c)
	}
	if !done {
		t.Fatalf("stream has no [DONE]: %s", body)
	}
	return chunks
}

// bedrockChatDeltas returns each chunk's choices[0].delta and the last
// finish_reason; chunks with no choice (the usage chunk) are skipped.
func bedrockChatDeltas(chunks []map[string]any) (deltas []map[string]any, finish string) {
	for _, c := range chunks {
		choices, _ := c["choices"].([]any)
		if len(choices) == 0 {
			continue
		}
		ch, _ := choices[0].(map[string]any)
		d, _ := ch["delta"].(map[string]any)
		deltas = append(deltas, d)
		if f, ok := ch["finish_reason"].(string); ok {
			finish = f
		}
	}
	return deltas, finish
}

// bedrockChatUsageChunk returns the usage of the chunk with no choices.
func bedrockChatUsageChunk(t *testing.T, chunks []map[string]any) any {
	t.Helper()
	for _, c := range chunks {
		if choices, _ := c["choices"].([]any); len(choices) == 0 {
			return c["usage"]
		}
	}
	t.Fatal("stream has no usage chunk")
	return nil
}

// bedrockChatEqual fails unless got, a decoded JSON value, equals want.
func bedrockChatEqual(t *testing.T, what string, got any, want string) {
	t.Helper()
	var w any
	if err := json.Unmarshal([]byte(want), &w); err != nil {
		t.Fatalf("%s: bad want: %v", what, err)
	}
	if !reflect.DeepEqual(got, w) {
		g, _ := json.Marshal(got)
		t.Errorf("%s =\n  %s\nwant\n  %s", what, g, want)
	}
}

func bedrockChatDecode(t *testing.T, b []byte) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("decoding %s: %v", b, err)
	}
	return m
}

// bedrockChatMessage returns choices[0].message and finish_reason of a body.
func bedrockChatMessage(t *testing.T, body map[string]any) (map[string]any, string) {
	t.Helper()
	choices, _ := body["choices"].([]any)
	if len(choices) != 1 {
		t.Fatalf("choices = %v", body["choices"])
	}
	ch, _ := choices[0].(map[string]any)
	msg, _ := ch["message"].(map[string]any)
	f, _ := ch["finish_reason"].(string)
	return msg, f
}

func TestBedrockChat_NonStreaming(t *testing.T) {
	mock := bedrockChatMock(t, bedrockChatFixture(t, "response-text.json"), nil)
	butter := bedrockChatServer(t, mock)

	status, raw := post(t, butter.URL+"/v1/chat/completions",
		`{"model":"claude","max_tokens":64,"temperature":0.5,"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"hi"}]}`, nil)
	if status != http.StatusOK {
		t.Fatalf("status %d: %s", status, raw)
	}
	body := bedrockChatDecode(t, raw)
	if body["object"] != "chat.completion" || body["model"] != "claude" {
		t.Errorf("object %v, model %v", body["object"], body["model"])
	}
	msg, finish := bedrockChatMessage(t, body)
	bedrockChatEqual(t, "message", msg, `{"role":"assistant","content":"Hello, \"world\".\nBye."}`)
	if finish != "stop" {
		t.Errorf("finish_reason = %q", finish)
	}
	bedrockChatEqual(t, "usage", body["usage"], `{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}`)

	c := onlyBedrockCall(t, mock)
	if c.Operation != bedrocktest.OpConverse || c.ModelID != "us.anthropic.claude-sonnet-5-5" || c.Region != "us-east-1" {
		t.Errorf("call = %s %q in %q", c.Operation, c.ModelID, c.Region)
	}
	req := bedrockChatDecode(t, c.Body)
	bedrockChatEqual(t, "converse system", req["system"], `[{"text":"Be brief."}]`)
	bedrockChatEqual(t, "converse messages", req["messages"], `[{"role":"user","content":[{"text":"hi"}]}]`)
	bedrockChatEqual(t, "converse inferenceConfig", req["inferenceConfig"], `{"maxTokens":64,"temperature":0.5}`)
}

func TestBedrockChat_Streaming(t *testing.T) {
	mock := bedrockChatMock(t, "", bedrockChatEvents(t, bedrockChatFixture(t, "stream-text.json")))
	butter := bedrockChatServer(t, mock)

	status, raw := post(t, butter.URL+"/v1/chat/completions",
		`{"model":"claude","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]}`, nil)
	if status != http.StatusOK {
		t.Fatalf("status %d: %s", status, raw)
	}
	chunks := bedrockChatSSE(t, raw)
	var id any
	for i, c := range chunks {
		if c["object"] != "chat.completion.chunk" || c["model"] != "claude" {
			t.Errorf("chunk %d: object %v, model %v", i, c["object"], c["model"])
		}
		if i == 0 {
			id = c["id"]
		} else if c["id"] != id {
			t.Errorf("chunk %d: id %v, want %v", i, c["id"], id)
		}
	}
	deltas, finish := bedrockChatDeltas(chunks)
	if len(deltas) == 0 || deltas[0]["role"] != "assistant" {
		t.Fatalf("first delta = %v", deltas)
	}
	var content strings.Builder
	for _, d := range deltas {
		s, _ := d["content"].(string)
		content.WriteString(s)
	}
	if content.String() != "Hello, \"world\".\n" || finish != "stop" {
		t.Errorf("content %q, finish_reason %q", content.String(), finish)
	}
	bedrockChatEqual(t, "usage chunk", bedrockChatUsageChunk(t, chunks), `{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}`)

	c := onlyBedrockCall(t, mock)
	if c.Operation != bedrocktest.OpConverseStream || c.ModelID != "us.anthropic.claude-sonnet-5-5" {
		t.Errorf("call = %s %q", c.Operation, c.ModelID)
	}
}

// Each alias reaches its own model ID or inference profile in its own
// region, read from the SigV4 credential scope the mock received.
func TestBedrockChat_AliasTargets(t *testing.T) {
	tests := []struct{ alias, modelID, region string }{
		{"claude", "us.anthropic.claude-sonnet-5-5", "us-east-1"},
		{"nova-west", "amazon.nova-2-lite-v1:0", "us-west-2"},
		{"claude-app", bedrockProfileARN, "us-west-2"},
	}
	for _, tt := range tests {
		for _, stream := range []bool{false, true} {
			name := tt.alias
			op := bedrocktest.OpConverse
			body := `{"model":"` + tt.alias + `","messages":[{"role":"user","content":"hi"}]}`
			if stream {
				name += "/stream"
				op = bedrocktest.OpConverseStream
				body = `{"model":"` + tt.alias + `","stream":true,"messages":[{"role":"user","content":"hi"}]}`
			}
			t.Run(name, func(t *testing.T) {
				mock := bedrockChatMock(t, bedrockChatFixture(t, "response-text.json"),
					bedrockChatEvents(t, bedrockChatFixture(t, "stream-text.json")))
				butter := bedrockChatServer(t, mock)
				if status, raw := post(t, butter.URL+"/v1/chat/completions", body, nil); status != http.StatusOK {
					t.Fatalf("status %d: %s", status, raw)
				}
				c := onlyBedrockCall(t, mock)
				if c.Operation != op || c.ModelID != tt.modelID || c.Region != tt.region {
					t.Errorf("call = %s %q in %q, want %s %q in %q", c.Operation, c.ModelID, c.Region, op, tt.modelID, tt.region)
				}
			})
		}
	}
}

// Turn 1 returns reasoning and a tool call; the client sends both back in
// turn 2 with the tool result. Turn 1 runs streamed and not, and the
// client rebuilds the blocks from what it got.
func TestBedrockChat_ToolRoundTripWithThinking(t *testing.T) {
	const turn1Reply = `{"output":{"message":{"role":"assistant","content":[` +
		`{"reasoningContent":{"reasoningText":{"text":"Need the weather.","signature":"sig-w"}}},` +
		`{"toolUse":{"toolUseId":"tooluse_w","name":"get_weather","input":{"city":"Paris"}}}]}},` +
		`"stopReason":"tool_use","usage":{"inputTokens":30,"outputTokens":20,"totalTokens":50},"metrics":{"latencyMs":1}}`
	turn1Events := []bedrocktest.StreamEvent{
		bedrocktest.Event("messageStart", `{"role":"assistant"}`),
		bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"reasoningContent":{"text":"Need the "}}}`),
		bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"reasoningContent":{"text":"weather."}}}`),
		bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"reasoningContent":{"signature":"sig-w"}}}`),
		bedrocktest.Event("contentBlockStop", `{"contentBlockIndex":0}`),
		bedrocktest.Event("contentBlockStart", `{"contentBlockIndex":1,"start":{"toolUse":{"toolUseId":"tooluse_w","name":"get_weather"}}}`),
		bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":1,"delta":{"toolUse":{"input":"{\"city\":"}}}`),
		bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":1,"delta":{"toolUse":{"input":"\"Paris\"}"}}}`),
		bedrocktest.Event("contentBlockStop", `{"contentBlockIndex":1}`),
		bedrocktest.Event("messageStop", `{"stopReason":"tool_use"}`),
		bedrocktest.Event("metadata", `{"usage":{"inputTokens":30,"outputTokens":20,"totalTokens":50},"metrics":{"latencyMs":1}}`),
	}
	const tools = `"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]`
	const user = `{"role":"user","content":"Weather in Paris?"}`

	for _, stream := range []bool{false, true} {
		name := "turn1-body"
		if stream {
			name = "turn1-stream"
		}
		t.Run(name, func(t *testing.T) {
			mock := bedrockChatMock(t, turn1Reply, turn1Events)
			butter := bedrockChatServer(t, mock)

			req1 := `{"model":"claude",` + tools + `,"reasoning_effort":"low","messages":[` + user + `]}`
			if stream {
				req1 = `{"model":"claude","stream":true,` + tools + `,"reasoning_effort":"low","messages":[` + user + `]}`
			}
			status, raw := post(t, butter.URL+"/v1/chat/completions", req1, nil)
			if status != http.StatusOK {
				t.Fatalf("turn 1 status %d: %s", status, raw)
			}
			var toolCalls, thinking any
			if stream {
				toolCalls, thinking = bedrockChatRebuild(t, bedrockChatSSE(t, raw))
			} else {
				msg, finish := bedrockChatMessage(t, bedrockChatDecode(t, raw))
				if finish != "tool_calls" || msg["reasoning_content"] != "Need the weather." {
					t.Errorf("finish_reason %q, reasoning_content %v", finish, msg["reasoning_content"])
				}
				toolCalls, thinking = msg["tool_calls"], msg["thinking_blocks"]
			}
			bedrockChatEqual(t, "turn 1 tool_calls", toolCalls,
				`[{"id":"tooluse_w","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]`)
			bedrockChatEqual(t, "turn 1 thinking_blocks", thinking,
				`[{"type":"thinking","thinking":"Need the weather.","signature":"sig-w"}]`)

			mock.SetHandler(func(bedrocktest.Call) bedrocktest.Reply {
				return bedrocktest.JSON(bedrockChatFixture(t, "response-text.json"))
			})
			tc, _ := json.Marshal(toolCalls)
			tb, _ := json.Marshal(thinking)
			req2 := `{"model":"claude",` + tools + `,"messages":[` + user + `,` +
				`{"role":"assistant","content":null,"tool_calls":` + string(tc) + `,"thinking_blocks":` + string(tb) + `},` +
				`{"role":"tool","tool_call_id":"tooluse_w","content":"18C"}]}`
			if status, raw := post(t, butter.URL+"/v1/chat/completions", req2, nil); status != http.StatusOK {
				t.Fatalf("turn 2 status %d: %s", status, raw)
			}
			calls := mock.Calls()
			if len(calls) != 2 {
				t.Fatalf("bedrock calls = %d, want 2", len(calls))
			}
			sent := bedrockChatDecode(t, calls[1].Body)
			bedrockChatEqual(t, "turn 2 converse messages", sent["messages"], `[
				{"role":"user","content":[{"text":"Weather in Paris?"}]},
				{"role":"assistant","content":[
					{"reasoningContent":{"reasoningText":{"text":"Need the weather.","signature":"sig-w"}}},
					{"toolUse":{"toolUseId":"tooluse_w","name":"get_weather","input":{"city":"Paris"}}}
				]},
				{"role":"user","content":[{"toolResult":{"toolUseId":"tooluse_w","content":[{"text":"18C"}]}}]}
			]`)
		})
	}
}

// bedrockChatRebuild joins streamed tool-call and reasoning deltas into
// the message fields a client sends back.
func bedrockChatRebuild(t *testing.T, chunks []map[string]any) (toolCalls, thinking []any) {
	t.Helper()
	deltas, finish := bedrockChatDeltas(chunks)
	if finish != "tool_calls" {
		t.Errorf("finish_reason = %q", finish)
	}
	type call struct{ id, name, args string }
	var calls []*call
	type block struct{ text, sig string }
	var blocks []*block
	for _, d := range deltas {
		for _, raw := range bedrockChatSlice(d["tool_calls"]) {
			tc, _ := raw.(map[string]any)
			i := int(tc["index"].(float64))
			for len(calls) <= i {
				calls = append(calls, &call{})
			}
			if id, ok := tc["id"].(string); ok {
				calls[i].id = id
			}
			fn, _ := tc["function"].(map[string]any)
			if n, ok := fn["name"].(string); ok {
				calls[i].name = n
			}
			a, _ := fn["arguments"].(string)
			calls[i].args += a
		}
		for _, raw := range bedrockChatSlice(d["thinking_blocks"]) {
			tb, _ := raw.(map[string]any)
			if tb["type"] != "thinking" {
				t.Fatalf("thinking block %v", tb)
			}
			i := int(tb["index"].(float64))
			for len(blocks) <= i {
				blocks = append(blocks, &block{})
			}
			s, _ := tb["thinking"].(string)
			blocks[i].text += s
			if sig, ok := tb["signature"].(string); ok {
				blocks[i].sig = sig
			}
		}
	}
	for _, c := range calls {
		toolCalls = append(toolCalls, map[string]any{"id": c.id, "type": "function",
			"function": map[string]any{"name": c.name, "arguments": c.args}})
	}
	for _, b := range blocks {
		thinking = append(thinking, map[string]any{"type": "thinking", "thinking": b.text, "signature": b.sig})
	}
	return toolCalls, thinking
}

func bedrockChatSlice(v any) []any {
	s, _ := v.([]any)
	return s
}

// json_schema goes out as outputConfig.textFormat with the schema
// rewritten; the JSON text comes back as content.
func TestBedrockChat_StructuredOutput(t *testing.T) {
	const answer = `{"name":"teal"}`
	reply := `{"output":{"message":{"role":"assistant","content":[{"text":` + bedrockChatQuote(answer) + `}]}},` +
		`"stopReason":"end_turn","usage":{"inputTokens":9,"outputTokens":4,"totalTokens":13},"metrics":{"latencyMs":1}}`
	events := []bedrocktest.StreamEvent{
		bedrocktest.Event("messageStart", `{"role":"assistant"}`),
		bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"text":"{\"name\":"}}`),
		bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"text":"\"teal\"}"}}`),
		bedrocktest.Event("contentBlockStop", `{"contentBlockIndex":0}`),
		bedrocktest.Event("messageStop", `{"stopReason":"end_turn"}`),
		bedrocktest.Event("metadata", `{"usage":{"inputTokens":9,"outputTokens":4,"totalTokens":13},"metrics":{"latencyMs":1}}`),
	}
	const format = `"response_format":{"type":"json_schema","json_schema":{"name":"colour","strict":true,` +
		`"schema":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}}}`

	for _, stream := range []bool{false, true} {
		name := "body"
		req := `{"model":"claude",` + format + `,"messages":[{"role":"user","content":"Pick a colour."}]}`
		if stream {
			name = "stream"
			req = `{"model":"claude","stream":true,` + format + `,"messages":[{"role":"user","content":"Pick a colour."}]}`
		}
		t.Run(name, func(t *testing.T) {
			mock := bedrockChatMock(t, reply, events)
			butter := bedrockChatServer(t, mock)
			status, raw := post(t, butter.URL+"/v1/chat/completions", req, nil)
			if status != http.StatusOK {
				t.Fatalf("status %d: %s", status, raw)
			}
			var content string
			if stream {
				deltas, _ := bedrockChatDeltas(bedrockChatSSE(t, raw))
				for _, d := range deltas {
					s, _ := d["content"].(string)
					content += s
				}
			} else {
				msg, _ := bedrockChatMessage(t, bedrockChatDecode(t, raw))
				content, _ = msg["content"].(string)
			}
			if content != answer {
				t.Errorf("content = %q, want %q", content, answer)
			}

			sent := bedrockChatDecode(t, onlyBedrockCall(t, mock).Body)
			bedrockChatEqual(t, "converse outputConfig", sent["outputConfig"], `{"textFormat":{"type":"json_schema","structure":{"jsonSchema":{
				"name":"colour",
				"schema":"{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"}},\"required\":[\"name\"],\"additionalProperties\":false}"
			}}}}`)
		})
	}
}

// bedrockChatQuote is a JSON string literal for s.
func bedrockChatQuote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

// A cache marker becomes a cachePoint; cache read and write tokens count
// in prompt_tokens, in the body and in the app-key store.
func TestBedrockChat_CachedUsage(t *testing.T) {
	const reply = `{"output":{"message":{"role":"assistant","content":[{"text":"ok"}]}},"stopReason":"end_turn",` +
		`"usage":{"inputTokens":20,"outputTokens":5,"totalTokens":1325,"cacheReadInputTokens":1000,"cacheWriteInputTokens":300},"metrics":{"latencyMs":1}}`
	mock := bedrockChatMock(t, reply, nil)
	butter := bedrockChatServer(t, mock)
	key := vendKey(t, butter.URL)

	status, raw := post(t, butter.URL+"/v1/chat/completions",
		`{"model":"claude","messages":[{"role":"system","content":[{"type":"text","text":"Long context","cache_control":{"type":"ephemeral","ttl":"1h"}}]},{"role":"user","content":"go"}]}`,
		http.Header{"X-Butter-App-Key": {key}})
	if status != http.StatusOK {
		t.Fatalf("status %d: %s", status, raw)
	}
	bedrockChatEqual(t, "usage", bedrockChatDecode(t, raw)["usage"], `{
		"prompt_tokens":1320,"completion_tokens":5,"total_tokens":1325,
		"prompt_tokens_details":{"cached_tokens":1000},
		"cache_read_input_tokens":1000,"cache_creation_input_tokens":300}`)

	sent := bedrockChatDecode(t, onlyBedrockCall(t, mock).Body)
	bedrockChatEqual(t, "converse system", sent["system"], `[{"text":"Long context"},{"cachePoint":{"type":"default","ttl":"1h"}}]`)

	waitForUsage(t, butter.URL, key, modelUsage("claude", 1320, 5))
}

// Bedrock's 503 is retried, then the next provider serves the request.
func TestBedrockChat_FailoverOn503(t *testing.T) {
	for _, stream := range []bool{false, true} {
		name, handler, req := "body", openAISuccess, `{"model":"claude","messages":[{"role":"user","content":"hi"}]}`
		if stream {
			name, handler, req = "stream", openAIStream, `{"model":"claude","stream":true,"messages":[{"role":"user","content":"hi"}]}`
		}
		t.Run(name, func(t *testing.T) {
			mock := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
				return bedrocktest.Error(http.StatusServiceUnavailable, "ServiceUnavailableException", "down")
			})
			openaiMock, openaiHits := mockCountingOpenAI(t, handler)
			butter := newServerCfg().
				withBedrock(bedrock.Config{AWS: mock.AWSConfig("us-east-1"), Models: bedrockChatModels}).
				withProvider("openai", openaiMock.URL).
				withModel("claude", "bedrock", "openai").
				withFailover().
				build(t)

			status, raw := post(t, butter.URL+"/v1/chat/completions", req, nil)
			if status != http.StatusOK || !bytes.Contains(raw, []byte(`"Hello`)) {
				t.Fatalf("status %d: %s", status, raw)
			}
			calls := mock.Calls()
			if len(calls) != 3 { // MaxRetries 2: three attempts
				t.Errorf("bedrock calls = %d, want 3", len(calls))
			}
			for _, c := range calls {
				if c.ModelID != "us.anthropic.claude-sonnet-5-5" {
					t.Errorf("call model %q", c.ModelID)
				}
			}
			if n := openaiHits.Load(); n != 1 {
				t.Errorf("openai calls = %d, want 1", n)
			}
		})
	}
}

// Bedrock's 400 is not retried. With no other provider on the route, the
// client gets its status and message.
func TestBedrockChat_ValidationError(t *testing.T) {
	for _, stream := range []bool{false, true} {
		name, req := "body", `{"model":"claude","messages":[{"role":"user","content":"hi"}]}`
		if stream {
			name, req = "stream", `{"model":"claude","stream":true,"messages":[{"role":"user","content":"hi"}]}`
		}
		t.Run(name, func(t *testing.T) {
			mock := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
				return bedrocktest.Error(http.StatusBadRequest, "ValidationException", "maxTokens exceeds the model limit")
			})
			butter := newServerCfg().
				withBedrock(bedrock.Config{AWS: mock.AWSConfig("us-east-1"), Models: bedrockChatModels}).
				withModel("claude", "bedrock").
				withFailover().
				build(t)

			status, raw := post(t, butter.URL+"/v1/chat/completions", req, nil)
			if status != http.StatusBadRequest || !bytes.Contains(raw, []byte("maxTokens exceeds the model limit")) {
				t.Fatalf("status %d: %s", status, raw)
			}
			if n := len(mock.Calls()); n != 1 {
				t.Errorf("bedrock calls = %d, want 1", n)
			}
		})
	}
}

// An exception event after the stream starts ends the body without
// [DONE], after the chunks already sent, and does not fail over.
func TestBedrockChat_StreamErrorEvent(t *testing.T) {
	mock := bedrockChatMock(t, "", []bedrocktest.StreamEvent{
		bedrocktest.Event("messageStart", `{"role":"assistant"}`),
		bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"text":"Hel"}}`),
		bedrocktest.Exception("modelStreamErrorException", "model stream failed"),
	})
	openaiMock, openaiHits := mockCountingOpenAI(t, openAIStream)
	butter := newServerCfg().
		withBedrock(bedrock.Config{AWS: mock.AWSConfig("us-east-1"), Models: bedrockChatModels}).
		withProvider("openai", openaiMock.URL).
		withModel("claude", "bedrock", "openai").
		withFailover().
		build(t)

	status, raw := post(t, butter.URL+"/v1/chat/completions",
		`{"model":"claude","stream":true,"messages":[{"role":"user","content":"hi"}]}`, nil)
	if status != http.StatusOK {
		t.Fatalf("status %d: %s", status, raw)
	}
	if bytes.Contains(raw, []byte("[DONE]")) {
		t.Errorf("stream sent [DONE] after an error event: %s", raw)
	}
	if !bytes.Contains(raw, []byte(`"content":"Hel"`)) {
		t.Errorf("stream lost the chunk sent before the error: %s", raw)
	}
	if n := openaiHits.Load(); n != 0 {
		t.Errorf("openai calls = %d, want 0", n)
	}
}

// App-key usage on both chat paths. The stream request carries no
// stream_options: the transport adds include_usage, and Bedrock's usage
// chunk (with cache tokens) is what gets recorded.
func TestBedrockChat_AppKeyUsage(t *testing.T) {
	mock := bedrockChatMock(t, bedrockChatFixture(t, "response-text.json"),
		bedrockChatEvents(t, bedrockChatFixture(t, "stream-reasoning.json")))
	butter := bedrockChatServer(t, mock)
	key := vendKey(t, butter.URL)
	hdr := http.Header{"X-Butter-App-Key": {key}}

	if status, raw := post(t, butter.URL+"/v1/chat/completions",
		`{"model":"claude","messages":[{"role":"user","content":"hi"}]}`, hdr); status != http.StatusOK {
		t.Fatalf("chat status %d: %s", status, raw)
	}
	waitForUsage(t, butter.URL, key, modelUsage("claude", 12, 5))

	status, raw := post(t, butter.URL+"/v1/chat/completions",
		`{"model":"nova-west","stream":true,"messages":[{"role":"user","content":"hi"}]}`, hdr)
	if status != http.StatusOK {
		t.Fatalf("stream status %d: %s", status, raw)
	}
	bedrockChatEqual(t, "usage chunk", bedrockChatUsageChunk(t, bedrockChatSSE(t, raw)), `{
		"prompt_tokens":3526,"completion_tokens":253,"total_tokens":3779,
		"prompt_tokens_details":{"cached_tokens":1898},
		"cache_read_input_tokens":1898,"cache_creation_input_tokens":1600}`)
	snap := waitForUsage(t, butter.URL, key, modelUsage("nova-west", 3526, 253))
	if snap.StreamRequests != 1 || snap.NonStreamRequests != 1 {
		t.Errorf("stream, non-stream requests = %d, %d, want 1, 1", snap.StreamRequests, snap.NonStreamRequests)
	}
}

// ─── Benchmarks ──────────────────────────────────────────────────────────────
//
// Whole requests through Butter, the AWS SDK (signing, serialisation and,
// for streams, the real event-stream decoder) and the mock Bedrock,
// mirroring BenchmarkVertexChat*:
//   go test -tags integration -run '^$' -bench BedrockChat -benchmem ./tests/integration/

// benchBedrockChat posts body in a loop. Converse answers with the reply
// fixture, ConverseStream with stream-text.json.
func benchBedrockChat(b *testing.B, reply, body string) {
	mock := bedrockChatMock(b, bedrockChatFixture(b, reply),
		bedrockChatEvents(b, bedrockChatFixture(b, "stream-text.json")))
	mock.StopLogging()
	awsCfg := mock.AWSConfig("us-east-1")
	// The production client. With Go's http.Transport default of 2 idle
	// connections per host, the loop runs out of ephemeral ports.
	awsCfg.HTTPClient = provider.NewHTTPClient(0)
	butter := newServerCfg().
		withBedrock(bedrock.Config{AWS: awsCfg, Models: bedrockChatModels}).
		withDefault("bedrock").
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

func BenchmarkBedrockChatNonStreaming(b *testing.B) {
	benchBedrockChat(b, "response-text.json", `{"model":"claude","messages":[{"role":"user","content":"hi"}]}`)
}

// A request with tools keeps the body; the reply's tool calls take their
// arguments from it.
func BenchmarkBedrockChatNonStreamingToolUse(b *testing.B) {
	benchBedrockChat(b, "response-tool-use.json", `{"model":"claude","messages":[{"role":"user","content":"hi"}],`+
		`"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}`)
}

func BenchmarkBedrockChatStreaming(b *testing.B) {
	benchBedrockChat(b, "response-text.json", `{"model":"claude","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
}
