package bedrock

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/aws/smithy-go/middleware"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
)

// Fixtures in testdata/response-* follow the Bedrock API Reference:
// Converse "Response Syntax", ContentBlock, ReasoningContentBlock,
// ReasoningTextBlock, ToolUseBlock and TokenUsage. Not confirmed there:
// that inputTokens excludes cache read and write tokens. An AWS blog post
// on Bedrock prompt caching shows it for Claude on Converse, and a live
// Bedrock call with Claude confirmed it for cache reads.

// testRequest is a minimal Converse request, so tests do not depend on the
// request translator.
var testRequest = &converseRequest{Messages: []types.Message{{
	Role:    types.ConversationRoleUser,
	Content: []types.ContentBlock{&types.ContentBlockMemberText{Value: "hi"}},
}}, ToolConfig: &types.ToolConfiguration{Tools: []types.Tool{&types.ToolMemberToolSpec{Value: types.ToolSpecification{
	Name: aws.String("lookup"), InputSchema: &types.ToolInputSchemaMemberJson{Value: toolHistorySchema},
}}}}}

func readFixture(t testing.TB, name string) string {
	t.Helper()
	b, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// converseReply sends rep through the mock and the real SDK client and
// returns what Converse decoded, with the alias it used.
func converseReply(t testing.TB, rep bedrocktest.Reply) (*bedrockruntime.ConverseOutput, *model) {
	t.Helper()
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply { return rep })
	cfg := Config{AWS: s.AWSConfig("us-east-1"), Models: map[string]ModelConfig{
		"claude": {ID: "us.anthropic.claude-sonnet-5-5"},
	}}
	p, err := NewFromConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}
	m, err := p.resolveModel("claude")
	if err != nil {
		t.Fatal(err)
	}
	out, err := converse(context.Background(), m, testRequest)
	if err != nil {
		t.Fatalf("converse: %v", err)
	}
	return out, m
}

// chatBody is the part of an OpenAI chat.completion body the tests read.
type chatBody struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	Model   string `json:"model"`
	Choices []struct {
		Index        int             `json:"index"`
		Message      json.RawMessage `json:"message"`
		FinishReason string          `json:"finish_reason"`
	} `json:"choices"`
	Usage json.RawMessage `json:"usage"`
}

func translate(t *testing.T, rep bedrocktest.Reply) (chatBody, []byte) {
	t.Helper()
	out, m := converseReply(t, rep)
	b, err := translateConverseResponse(out, m)
	if err != nil {
		t.Fatalf("translateConverseResponse: %v", err)
	}
	if !json.Valid(b) {
		t.Fatalf("body is not JSON: %s", b)
	}
	var cb chatBody
	if err := json.Unmarshal(b, &cb); err != nil {
		t.Fatal(err)
	}
	if len(cb.Choices) != 1 {
		t.Fatalf("choices = %d: %s", len(cb.Choices), b)
	}
	return cb, b
}

// jsonEqual fails unless got and want hold the same JSON value.
func jsonEqual(t *testing.T, what string, got []byte, want string) {
	t.Helper()
	var g, w any
	if err := json.Unmarshal(got, &g); err != nil {
		t.Fatalf("%s: %v: %s", what, err, got)
	}
	if err := json.Unmarshal([]byte(want), &w); err != nil {
		t.Fatalf("%s: bad want: %v", what, err)
	}
	if !reflect.DeepEqual(g, w) {
		t.Errorf("%s =\n  %s\nwant\n  %s", what, got, want)
	}
}

func TestTranslateConverseResponseText(t *testing.T) {
	rep := bedrocktest.JSON(readFixture(t, "response-text.json"))
	rep.Header = http.Header{"X-Amzn-Requestid": {"req-1"}}
	cb, _ := translate(t, rep)
	if cb.ID != "chatcmpl-req-1" || cb.Object != "chat.completion" || cb.Created <= 0 || cb.Model != "claude" {
		t.Errorf("head = %q %q %d %q", cb.ID, cb.Object, cb.Created, cb.Model)
	}
	c := cb.Choices[0]
	if c.Index != 0 || c.FinishReason != "stop" {
		t.Errorf("choice = %d %q", c.Index, c.FinishReason)
	}
	jsonEqual(t, "message", c.Message, `{"role":"assistant","content":"Hello, \"world\".\nBye."}`)
	jsonEqual(t, "usage", cb.Usage, `{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}`)
}

func TestTranslateConverseResponseNoRequestID(t *testing.T) {
	cb, _ := translate(t, bedrocktest.JSON(readFixture(t, "response-text.json")))
	if !strings.HasPrefix(cb.ID, "chatcmpl-") || len(cb.ID) <= len("chatcmpl-") {
		t.Errorf("id = %q", cb.ID)
	}
}

func TestTranslateConverseResponseToolUse(t *testing.T) {
	cb, _ := translate(t, bedrocktest.JSON(readFixture(t, "response-tool-use.json")))
	c := cb.Choices[0]
	if c.FinishReason != "tool_calls" {
		t.Errorf("finish_reason = %q", c.FinishReason)
	}
	var msg struct {
		Role      string  `json:"role"`
		Content   *string `json:"content"`
		ToolCalls []struct {
			ID       string `json:"id"`
			Type     string `json:"type"`
			Function struct {
				Name      string `json:"name"`
				Arguments string `json:"arguments"`
			} `json:"function"`
		} `json:"tool_calls"`
	}
	if err := json.Unmarshal(c.Message, &msg); err != nil {
		t.Fatal(err)
	}
	if msg.Content == nil || *msg.Content != "Let me check." {
		t.Errorf("content = %v", msg.Content)
	}
	if len(msg.ToolCalls) != 2 {
		t.Fatalf("tool_calls = %s", c.Message)
	}
	tc := msg.ToolCalls[0]
	if tc.ID != "tooluse_1" || tc.Type != "function" || tc.Function.Name != "get_weather" {
		t.Errorf("tool call 0 = %+v", tc)
	}
	jsonEqual(t, "arguments 0", []byte(tc.Function.Arguments), `{"city":"Paris","days":2}`)
	if tc := msg.ToolCalls[1]; tc.ID != "tooluse_2" || tc.Function.Name != "get_time" || tc.Function.Arguments != "{}" {
		t.Errorf("tool call 1 = %+v", tc)
	}
}

// A tool call with no input still has arguments "{}"; with no text the
// content is null, as OpenAI sends it.
func TestTranslateConverseResponseToolOnly(t *testing.T) {
	cb, _ := translate(t, bedrocktest.JSON(`{"output":{"message":{"role":"assistant","content":[`+
		`{"toolUse":{"toolUseId":"t1","name":"now"}}]}},"stopReason":"tool_use",`+
		`"usage":{"inputTokens":1,"outputTokens":1,"totalTokens":2},"metrics":{"latencyMs":1}}`))
	jsonEqual(t, "message", cb.Choices[0].Message,
		`{"role":"assistant","content":null,"tool_calls":[{"id":"t1","type":"function","function":{"name":"now","arguments":"{}"}}]}`)
}

// Tool arguments are Bedrock's bytes: a number past float64 precision and
// the key order survive. The SDK's document holds float64.
func TestTranslateConverseResponseToolArgumentsExact(t *testing.T) {
	const args = `{"z":1,"id":12345678901234567890,"a":0.1000000000000000055511151231257827,"s":"é"}`
	cb, _ := translate(t, bedrocktest.JSON(`{"output":{"message":{"role":"assistant","content":[`+
		`{"toolUse":{"toolUseId":"t1","name":"lookup","input":`+args+`}}]}},"stopReason":"tool_use",`+
		`"usage":{"inputTokens":1,"outputTokens":1,"totalTokens":2},"metrics":{"latencyMs":1}}`))
	var msg struct {
		ToolCalls []struct {
			Function struct{ Arguments string } `json:"function"`
		} `json:"tool_calls"`
	}
	if err := json.Unmarshal(cb.Choices[0].Message, &msg); err != nil || len(msg.ToolCalls) != 1 {
		t.Fatalf("message %s: %v", cb.Choices[0].Message, err)
	}
	if got := msg.ToolCalls[0].Function.Arguments; got != args {
		t.Errorf("arguments =\n  %s\nwant\n  %s", got, args)
	}
}

// A request with no tools cannot get a toolUse back, so converse keeps no
// body: a reply that has one anyway gets the SDK's float form.
func TestConverseNoToolsKeepsNoBody(t *testing.T) {
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.JSON(`{"output":{"message":{"role":"assistant","content":[` +
			`{"toolUse":{"toolUseId":"t1","name":"lookup","input":{"id":12345678901234567890}}}]}},"stopReason":"tool_use",` +
			`"usage":{"inputTokens":1,"outputTokens":1,"totalTokens":2},"metrics":{"latencyMs":1}}`)
	})
	p, err := NewFromConfig(Config{AWS: s.AWSConfig("us-east-1"), Models: map[string]ModelConfig{"claude": {ID: "m.claude"}}})
	if err != nil {
		t.Fatal(err)
	}
	m, err := p.resolveModel("claude")
	if err != nil {
		t.Fatal(err)
	}
	out, err := converse(context.Background(), m, &converseRequest{Messages: testRequest.Messages})
	if err != nil {
		t.Fatal(err)
	}
	if kb := out.ResultMetadata.Get(keptBodyKey{}); kb != nil {
		t.Fatalf("body kept for a request with no tools")
	}
	b, err := translateConverseResponse(out, m)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(b, []byte(`{\"id\":12345678901234567000}`)) {
		t.Errorf("arguments not from the SDK document: %s", b)
	}
}

// Kept inputs are used only for the toolUse block at the same position
// with the same id; otherwise the SDK's document is used.
func TestTranslateConverseResponseKeptInputMismatch(t *testing.T) {
	sdkTool := func(id string) types.ContentBlock {
		return &types.ContentBlockMemberToolUse{Value: types.ToolUseBlock{
			ToolUseId: aws.String(id), Name: aws.String("lookup"),
			Input: document.NewLazyDocument(map[string]any{"src": "sdk"}),
		}}
	}
	for name, tt := range map[string]struct {
		kept string
		want string
	}{
		"other id":   {`{"toolUse":{"toolUseId":"other","name":"lookup","input":{"src":"kept"}}}`, `[{"src":"sdk"},{"src":"sdk"}]`},
		"fewer kept": {`{"toolUse":{"toolUseId":"t1","name":"lookup","input":{"src":"kept"}}}`, `[{"src":"kept"},{"src":"sdk"}]`},
	} {
		t.Run(name, func(t *testing.T) {
			var md middleware.Metadata
			md.Set(keptBodyKey{}, &keptBody{data: []byte(`{"output":{"message":{"role":"assistant","content":[` + tt.kept + `]}}}`)})
			out := &bedrockruntime.ConverseOutput{
				Output:         &types.ConverseOutputMemberMessage{Value: types.Message{Content: []types.ContentBlock{sdkTool("t1"), sdkTool("t2")}}},
				StopReason:     types.StopReasonToolUse,
				ResultMetadata: md,
			}
			b, err := translateConverseResponse(out, &model{alias: "x"})
			if err != nil {
				t.Fatal(err)
			}
			var msg struct {
				ToolCalls []struct {
					Function struct{ Arguments string } `json:"function"`
				} `json:"tool_calls"`
			}
			var cb chatBody
			if err := json.Unmarshal(b, &cb); err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(cb.Choices[0].Message, &msg); err != nil {
				t.Fatal(err)
			}
			var got []json.RawMessage
			for _, tc := range msg.ToolCalls {
				got = append(got, json.RawMessage(tc.Function.Arguments))
			}
			g, _ := json.Marshal(got)
			jsonEqual(t, "arguments", g, tt.want)
		})
	}
}

// A ConverseOutput with no kept body, as a caller outside converse builds
// it, falls back to the SDK's document.
func TestTranslateConverseResponseToolArgumentsNoBody(t *testing.T) {
	out := &bedrockruntime.ConverseOutput{
		Output: &types.ConverseOutputMemberMessage{Value: types.Message{Content: []types.ContentBlock{
			&types.ContentBlockMemberToolUse{Value: types.ToolUseBlock{
				ToolUseId: aws.String("t1"), Name: aws.String("lookup"),
				Input: document.NewLazyDocument(map[string]any{"city": "Paris"}),
			}},
			&types.ContentBlockMemberToolUse{Value: types.ToolUseBlock{
				ToolUseId: aws.String("t2"), Name: aws.String(outputToolName),
				Input: document.NewLazyDocument(map[string]any{"n": 1}),
			}},
		}}},
		StopReason: types.StopReasonToolUse,
	}
	b, err := translateConverseResponse(out, &model{alias: "x"})
	if err != nil {
		t.Fatal(err)
	}
	var cb chatBody
	if err := json.Unmarshal(b, &cb); err != nil {
		t.Fatalf("%v: %s", err, b)
	}
	jsonEqual(t, "message", cb.Choices[0].Message, `{"role":"assistant","content":"{\"n\":1}",`+
		`"tool_calls":[{"id":"t1","type":"function","function":{"name":"lookup","arguments":"{\"city\":\"Paris\"}"}}]}`)
}

// The output tool's input, as Bedrock sent it, is the content. Text beside
// it is dropped so content parses as JSON, and with no other tool call the
// finish reason is stop.
func TestTranslateConverseResponseOutputTool(t *testing.T) {
	cb, b := translate(t, bedrocktest.JSON(readFixture(t, "response-output-tool.json")))
	c := cb.Choices[0]
	if c.FinishReason != "stop" {
		t.Errorf("finish_reason = %q", c.FinishReason)
	}
	var msg map[string]any
	if err := json.Unmarshal(c.Message, &msg); err != nil {
		t.Fatal(err)
	}
	const want = `{"name":"Ada","id":12345678901234567890,"tags":["math"]}`
	if msg["content"] != want {
		t.Errorf("content =\n  %v\nwant\n  %s", msg["content"], want)
	}
	if _, ok := msg["tool_calls"]; ok || bytes.Contains(b, []byte(outputToolName)) {
		t.Errorf("output tool leaked into the body: %s", b)
	}
	jsonEqual(t, "usage", cb.Usage, `{"prompt_tokens":50,"completion_tokens":20,"total_tokens":70}`)
}

// With a client tool call beside it, the output tool is still content and
// the real call keeps tool_calls and its finish reason.
func TestTranslateConverseResponseOutputToolWithClientTool(t *testing.T) {
	cb, _ := translate(t, bedrocktest.JSON(readFixture(t, "response-output-tool-client-tool.json")))
	c := cb.Choices[0]
	if c.FinishReason != "tool_calls" {
		t.Errorf("finish_reason = %q", c.FinishReason)
	}
	jsonEqual(t, "message", c.Message, `{"role":"assistant","content":"{\"city\":\"Paris\"}",`+
		`"tool_calls":[{"id":"tooluse_w","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]}`)
}

// An output tool with no input is "{}", so content still parses.
func TestTranslateConverseResponseOutputToolNoInput(t *testing.T) {
	cb, _ := translate(t, bedrocktest.JSON(`{"output":{"message":{"role":"assistant","content":[`+
		`{"toolUse":{"toolUseId":"t1","name":"`+outputToolName+`"}}]}},"stopReason":"tool_use",`+
		`"usage":{"inputTokens":1,"outputTokens":1,"totalTokens":2},"metrics":{"latencyMs":1}}`))
	jsonEqual(t, "message", cb.Choices[0].Message, `{"role":"assistant","content":"{}"}`)
	if f := cb.Choices[0].FinishReason; f != "stop" {
		t.Errorf("finish_reason = %q", f)
	}
}

func TestTranslateConverseResponseReasoning(t *testing.T) {
	cb, _ := translate(t, bedrocktest.JSON(readFixture(t, "response-reasoning.json")))
	jsonEqual(t, "message", cb.Choices[0].Message, `{
		"role": "assistant",
		"content": "4",
		"reasoning_content": "First, add. Then check.",
		"thinking_blocks": [
			{"type": "thinking", "thinking": "First, add.", "signature": "sig-one"},
			{"type": "redacted_thinking", "data": "c2VjcmV0"},
			{"type": "thinking", "thinking": " Then check.", "signature": "sig-two"}
		]
	}`)
}

// prompt_tokens is input plus cache read plus cache write tokens.
func TestTranslateConverseResponseCacheUsage(t *testing.T) {
	cb, _ := translate(t, bedrocktest.JSON(readFixture(t, "response-reasoning.json")))
	jsonEqual(t, "usage", cb.Usage, `{
		"prompt_tokens": 3526,
		"completion_tokens": 253,
		"total_tokens": 3779,
		"prompt_tokens_details": {"cached_tokens": 1898},
		"cache_read_input_tokens": 1898,
		"cache_creation_input_tokens": 1600
	}`)
}

func TestTranslateConverseResponseFinishReasons(t *testing.T) {
	for stop, want := range map[string]string{
		"end_turn":                      "stop",
		"stop_sequence":                 "stop",
		"max_tokens":                    "length",
		"model_context_window_exceeded": "length",
		"tool_use":                      "tool_calls",
		"content_filtered":              "content_filter",
		"guardrail_intervened":          "content_filter",
		"malformed_model_output":        "stop",
		"some_new_reason":               "stop",
	} {
		cb, _ := translate(t, bedrocktest.JSON(`{"output":{"message":{"role":"assistant","content":[{"text":"x"}]}},`+
			`"stopReason":"`+stop+`","usage":{"inputTokens":1,"outputTokens":1,"totalTokens":2},"metrics":{"latencyMs":1}}`))
		if got := cb.Choices[0].FinishReason; got != want {
			t.Errorf("%s: finish_reason = %q, want %q", stop, got, want)
		}
	}
}

func TestTranslateConverseResponseNoMessage(t *testing.T) {
	_, err := translateConverseResponse(&bedrockruntime.ConverseOutput{}, &model{alias: "x"})
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadGateway {
		t.Fatalf("err = %v, want 502 ProviderError", err)
	}
}

var jsonStringCases = []string{
	"",
	"plain ascii",
	"quote \" backslash \\ slash /",
	"\n\r\t\b\f\x00\x01\x1f\x7f",
	"<html> & 'apos'",
	"unicode: h\xc3\xa9llo, \xe6\x97\xa5\xe6\x9c\xac, \xf0\x9f\xa6\x80",
	"separators \xe2\x80\xa8 \xe2\x80\xa9",
	"bad utf8 \xff\xfe end",
	"truncated \xe6\x97",
}

func TestAppendJSONString(t *testing.T) {
	for _, s := range jsonStringCases {
		checkJSONString(t, s)
	}
}

func FuzzAppendJSONString(f *testing.F) {
	for _, s := range jsonStringCases {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, s string) { checkJSONString(t, s) })
}

// checkJSONString checks that appendJSONString writes a JSON string that
// decodes to s, with each invalid UTF-8 byte as U+FFFD, and that it leaves
// no raw control character, U+2028 or U+2029 for a JavaScript reader.
func checkJSONString(t *testing.T, s string) {
	t.Helper()
	got := appendJSONString([]byte("x"), s)
	if got[0] != 'x' {
		t.Fatalf("appendJSONString(%q) overwrote dst", s)
	}
	enc := got[1:]
	if fromBytes := appendJSONString(nil, []byte(s)); !bytes.Equal(fromBytes, enc) {
		t.Errorf("appendJSONString([]byte(%q)) = %s, string form %s", s, fromBytes, enc)
	}
	var dec string
	if err := json.Unmarshal(enc, &dec); err != nil {
		t.Fatalf("appendJSONString(%q) = %s: %v", s, enc, err)
	}
	var want strings.Builder
	for _, r := range s {
		want.WriteRune(r)
	}
	if dec != want.String() {
		t.Errorf("appendJSONString(%q) decodes to %q, want %q", s, dec, want.String())
	}
	for _, c := range enc {
		if c < 0x20 {
			t.Errorf("appendJSONString(%q) = %q: raw control byte", s, enc)
		}
	}
	if bytes.Contains(enc, []byte("\xe2\x80\xa8")) || bytes.Contains(enc, []byte("\xe2\x80\xa9")) {
		t.Errorf("appendJSONString(%q) = %q: raw U+2028 or U+2029", s, enc)
	}
}

// BenchmarkTranslateConverseResponse prices the response translation
// alone; the SDK decodes the fixture once, before the timer.
func BenchmarkTranslateConverseResponse(b *testing.B) {
	for _, name := range []string{"response-text.json", "response-tool-use.json", "response-reasoning.json", "response-output-tool.json"} {
		b.Run(strings.TrimSuffix(strings.TrimPrefix(name, "response-"), ".json"), func(b *testing.B) {
			out, m := converseReply(b, bedrocktest.JSON(readFixture(b, name)))
			b.ReportAllocs()
			for b.Loop() {
				if _, err := translateConverseResponse(out, m); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
