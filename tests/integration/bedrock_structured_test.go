//go:build integration

package integration

import (
	"net/http"
	"strings"
	"testing"

	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
)

// json_schema on a Nova alias takes the forced-tool path: Butter adds the
// butter_structured_output tool, and its input comes back as content.

const bedrockStructuredOutputTool = "butter_structured_output"

const bedrockStructuredFormat = `"response_format":{"type":"json_schema","json_schema":{"name":"person","description":"A person",` +
	`"schema":{"type":"object","properties":{"name":{"type":"string"},"id":{"type":"integer"}},"required":["name"]}}}`

const bedrockStructuredSchema = `{"type":"object","properties":{"name":{"type":"string"},"id":{"type":"integer"}},"required":["name"]}`

// The output tool's input, as the fixtures send it. The id is past
// float64 precision, so a float round trip would change it.
const bedrockStructuredAnswer = `{"name":"Ada","id":12345678901234567890,"tags":["math"]}`

// bedrockStructuredContent returns the content and finish_reason of a
// body, or of a stream with its content deltas joined.
func bedrockStructuredContent(t *testing.T, raw []byte, stream bool) (string, string) {
	t.Helper()
	if !stream {
		msg, finish := bedrockChatMessage(t, bedrockChatDecode(t, raw))
		if _, ok := msg["tool_calls"]; ok {
			t.Errorf("message has tool_calls: %v", msg)
		}
		content, _ := msg["content"].(string)
		return content, finish
	}
	deltas, finish := bedrockChatDeltas(bedrockChatSSE(t, raw))
	var content strings.Builder
	for _, d := range deltas {
		if _, ok := d["tool_calls"]; ok {
			t.Errorf("stream has a tool-call delta: %v", d)
		}
		s, _ := d["content"].(string)
		content.WriteString(s)
	}
	return content.String(), finish
}

// bedrockStructuredTool returns the tool named name from a Converse
// request's toolConfig, failing if it is missing.
func bedrockStructuredTool(t *testing.T, sent map[string]any, name string) map[string]any {
	t.Helper()
	tc, _ := sent["toolConfig"].(map[string]any)
	tools, _ := tc["tools"].([]any)
	for _, raw := range tools {
		tool, _ := raw.(map[string]any)
		spec, _ := tool["toolSpec"].(map[string]any)
		if spec["name"] == name {
			return spec
		}
	}
	t.Fatalf("toolConfig has no tool %q: %v", name, sent["toolConfig"])
	return nil
}

func TestBedrockStructured_NovaForcedTool(t *testing.T) {
	events := []bedrocktest.StreamEvent{
		bedrocktest.Event("messageStart", `{"role":"assistant"}`),
		bedrocktest.Event("contentBlockStart", `{"contentBlockIndex":0,"start":{"toolUse":{"toolUseId":"tooluse_o","name":"`+bedrockStructuredOutputTool+`"}}}`),
		bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"toolUse":{"input":"{\"name\":\"Ada\","}}}`),
		bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"toolUse":{"input":"\"id\":12345678901234567890,\"tags\":[\"math\"]}"}}}`),
		bedrocktest.Event("contentBlockStop", `{"contentBlockIndex":0}`),
		bedrocktest.Event("messageStop", `{"stopReason":"tool_use"}`),
		bedrocktest.Event("metadata", `{"usage":{"inputTokens":50,"outputTokens":20,"totalTokens":70},"metrics":{"latencyMs":1}}`),
	}
	for _, stream := range []bool{false, true} {
		name, req := "body", `{"model":"nova-west",`+bedrockStructuredFormat+`,"messages":[{"role":"user","content":"Who?"}]}`
		if stream {
			name, req = "stream", `{"model":"nova-west","stream":true,`+bedrockStructuredFormat+`,"messages":[{"role":"user","content":"Who?"}]}`
		}
		t.Run(name, func(t *testing.T) {
			// The body fixture also has a text block: the body drops it.
			mock := bedrockChatMock(t, string(bedrockFixture(t, "response-output-tool.json")), events)
			butter := bedrockChatServer(t, mock)
			status, raw := post(t, butter.URL+"/v1/chat/completions", req, nil)
			if status != http.StatusOK {
				t.Fatalf("status %d: %s", status, raw)
			}
			content, finish := bedrockStructuredContent(t, raw, stream)
			if content != bedrockStructuredAnswer || finish != "stop" {
				t.Errorf("content %q, finish_reason %q, want %q, stop", content, finish, bedrockStructuredAnswer)
			}

			sent := bedrockChatDecode(t, onlyBedrockCall(t, mock).Body)
			if _, ok := sent["outputConfig"]; ok {
				t.Errorf("forced-tool request has outputConfig: %v", sent["outputConfig"])
			}
			spec := bedrockStructuredTool(t, sent, bedrockStructuredOutputTool)
			if spec["description"] != "A person" {
				t.Errorf("output tool description = %v", spec["description"])
			}
			bedrockChatEqual(t, "output tool inputSchema", spec["inputSchema"], `{"json":`+bedrockStructuredSchema+`}`)
			tc, _ := sent["toolConfig"].(map[string]any)
			bedrockChatEqual(t, "toolChoice", tc["toolChoice"], `{"tool":{"name":"`+bedrockStructuredOutputTool+`"}}`)
		})
	}
}

// With a client tool, the model may call either: toolChoice is any. The
// output tool is content; the client's call stays in tool_calls.
func TestBedrockStructured_NovaWithClientTool(t *testing.T) {
	const tools = `"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]`
	for _, stream := range []bool{false, true} {
		name, req := "body", `{"model":"nova-west",`+tools+`,`+bedrockStructuredFormat+`,"messages":[{"role":"user","content":"Weather?"}]}`
		if stream {
			name, req = "stream", `{"model":"nova-west","stream":true,`+tools+`,`+bedrockStructuredFormat+`,"messages":[{"role":"user","content":"Weather?"}]}`
		}
		t.Run(name, func(t *testing.T) {
			mock := bedrockChatMock(t, string(bedrockFixture(t, "response-output-tool-client-tool.json")),
				bedrockChatEvents(t, bedrockFixture(t, "stream-output-tool-client-tool.json")))
			butter := bedrockChatServer(t, mock)
			status, raw := post(t, butter.URL+"/v1/chat/completions", req, nil)
			if status != http.StatusOK {
				t.Fatalf("status %d: %s", status, raw)
			}
			var content, finish string
			var toolCalls any
			if stream {
				chunks := bedrockChatSSE(t, raw)
				deltas, f := bedrockChatDeltas(chunks)
				for _, d := range deltas {
					s, _ := d["content"].(string)
					content += s
				}
				finish = f
				toolCalls, _ = bedrockChatRebuild(t, chunks)
			} else {
				msg, f := bedrockChatMessage(t, bedrockChatDecode(t, raw))
				content, _ = msg["content"].(string)
				finish, toolCalls = f, msg["tool_calls"]
			}
			if content != `{"city":"Paris"}` || finish != "tool_calls" {
				t.Errorf("content %q, finish_reason %q", content, finish)
			}
			bedrockChatEqual(t, "tool_calls", toolCalls,
				`[{"id":"tooluse_w","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]`)

			sent := bedrockChatDecode(t, onlyBedrockCall(t, mock).Body)
			bedrockStructuredTool(t, sent, "get_weather")
			bedrockStructuredTool(t, sent, bedrockStructuredOutputTool)
			tc, _ := sent["toolConfig"].(map[string]any)
			bedrockChatEqual(t, "toolChoice", tc["toolChoice"], `{"any":{}}`)
		})
	}
}
