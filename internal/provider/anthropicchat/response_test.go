package anthropicchat

import (
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"reflect"
	"regexp"
	"strings"
	"testing"

	"github.com/temikus/butter/internal/provider"
)

// Fixtures in testdata/response-* are written by hand from Anthropic's
// documented shapes, not recorded: the Messages API reference (message
// body, content blocks, usage), "Structured outputs" (JSON in the text
// block), "Extended thinking" (thinking and redacted_thinking blocks),
// "Prompt caching" (cache fields in usage) and "Handling stop reasons".
// IDs, signatures and redacted data are made up.

func respFixture(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

var respCreated = regexp.MustCompile(`"created":[0-9]+`)

// respTranslate returns TranslateResponse's body for alias "claude" with
// created set to 0, after checking it is JSON.
func respTranslate(t *testing.T, body []byte) string {
	t.Helper()
	b, err := TranslateResponse(body, "claude")
	if err != nil {
		t.Fatalf("TranslateResponse: %v", err)
	}
	if !json.Valid(b) {
		t.Fatalf("body is not JSON: %s", b)
	}
	return respCreated.ReplaceAllString(string(b), `"created":0`)
}

// respMessageOf returns the choice's message and finish reason.
func respMessageOf(t *testing.T, body string) (msg json.RawMessage, finish string, usage json.RawMessage) {
	t.Helper()
	var v struct {
		Choices []struct {
			Message      json.RawMessage `json:"message"`
			FinishReason string          `json:"finish_reason"`
		} `json:"choices"`
		Usage json.RawMessage `json:"usage"`
	}
	if err := json.Unmarshal([]byte(body), &v); err != nil || len(v.Choices) != 1 {
		t.Fatalf("body = %s: %v", body, err)
	}
	return v.Choices[0].Message, v.Choices[0].FinishReason, v.Usage
}

// respJSONEqual fails unless got and want hold the same JSON value.
func respJSONEqual(t *testing.T, what string, got []byte, want string) {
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

func TestTranslateResponseText(t *testing.T) {
	got := respTranslate(t, respFixture(t, "response-text.json"))
	want := `{"id":"chatcmpl-msg_test_01","object":"chat.completion","created":0,"model":"claude",` +
		`"choices":[{"index":0,"message":{"role":"assistant","content":"Hello, \"world\".\nBye."},"finish_reason":"stop"}],` +
		`"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}}`
	if got != want {
		t.Errorf("got  %s\nwant %s", got, want)
	}
}

func TestTranslateResponseNoID(t *testing.T) {
	got := respTranslate(t, []byte(`{"type":"message","content":[{"type":"text","text":"x"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`))
	var v struct{ ID string }
	_ = json.Unmarshal([]byte(got), &v)
	if !strings.HasPrefix(v.ID, "chatcmpl-") || len(v.ID) <= len("chatcmpl-") {
		t.Errorf("id = %q", v.ID)
	}
}

// Tool arguments keep the upstream's bytes; an empty input is "{}".
func TestTranslateResponseToolUse(t *testing.T) {
	msg, finish, _ := respMessageOf(t, respTranslate(t, respFixture(t, "response-tool-use.json")))
	if finish != "tool_calls" {
		t.Errorf("finish_reason = %q", finish)
	}
	respJSONEqual(t, "message", msg, `{"role":"assistant","content":"Let me check.","tool_calls":[`+
		`{"id":"toolu_test_01","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Paris\", \"days\": 2}"}},`+
		`{"id":"toolu_test_02","type":"function","function":{"name":"get_time","arguments":"{}"}}]}`)
}

// With no text the content is null, as OpenAI sends it. A missing or null
// input is "{}"; a number past float64 precision and key order survive.
func TestTranslateResponseToolInputs(t *testing.T) {
	const args = `{"z":1,"id":12345678901234567890,"a":0.1000000000000000055511151231257827,"s":"é"}`
	msg, _, _ := respMessageOf(t, respTranslate(t, []byte(`{"id":"msg_test_01","type":"message","content":[`+
		`{"type":"tool_use","id":"t1","name":"now"},`+
		`{"type":"tool_use","id":"t2","name":"now","input":null},`+
		`{"type":"tool_use","id":"t3","name":"lookup","input":`+args+`}],`+
		`"stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":1}}`)))
	var m struct {
		Content   *string `json:"content"`
		ToolCalls []struct {
			Function struct{ Arguments string } `json:"function"`
		} `json:"tool_calls"`
	}
	if err := json.Unmarshal(msg, &m); err != nil || m.Content != nil || len(m.ToolCalls) != 3 {
		t.Fatalf("message = %s", msg)
	}
	for i, want := range []string{"{}", "{}", args} {
		if got := m.ToolCalls[i].Function.Arguments; got != want {
			t.Errorf("arguments %d = %s, want %s", i, got, want)
		}
	}
}

// The output tool's input is the content and the finish is stop, unless a
// client tool was called too.
func TestTranslateResponseOutputTool(t *testing.T) {
	msg, finish, _ := respMessageOf(t, respTranslate(t, respFixture(t, "response-output-tool.json")))
	respJSONEqual(t, "message", msg, `{"role":"assistant","content":"{\"name\":\"Ada\",\"id\":12345678901234567890,\"tags\":[\"math\"]}"}`)
	if finish != "stop" {
		t.Errorf("finish_reason = %q", finish)
	}

	msg, finish, _ = respMessageOf(t, respTranslate(t, respFixture(t, "response-output-tool-client-tool.json")))
	respJSONEqual(t, "message", msg, `{"role":"assistant","content":"{\"city\":\"Paris\"}","tool_calls":[`+
		`{"id":"toolu_test_w","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]}`)
	if finish != "tool_calls" {
		t.Errorf("with client tool: finish_reason = %q", finish)
	}

	msg, _, _ = respMessageOf(t, respTranslate(t, []byte(`{"id":"m","content":[{"type":"tool_use","id":"o","name":"butter_structured_output"}],"stop_reason":"tool_use","usage":{}}`)))
	respJSONEqual(t, "no input", msg, `{"role":"assistant","content":"{}"}`)
}

// Native structured output is the JSON in the text block, as is.
func TestTranslateResponseStructuredNative(t *testing.T) {
	msg, finish, _ := respMessageOf(t, respTranslate(t, respFixture(t, "response-structured-native.json")))
	var m struct{ Content string }
	if err := json.Unmarshal(msg, &m); err != nil || !json.Valid([]byte(m.Content)) || finish != "stop" {
		t.Fatalf("message = %s, finish %q", msg, finish)
	}
}

// Redacted data is Anthropic's string, relayed as is.
func TestTranslateResponseThinking(t *testing.T) {
	msg, _, _ := respMessageOf(t, respTranslate(t, respFixture(t, "response-thinking.json")))
	respJSONEqual(t, "message", msg, `{
		"role": "assistant",
		"content": "4",
		"reasoning_content": "First, add. Then check.",
		"thinking_blocks": [
			{"type": "thinking", "thinking": "First, add.", "signature": "sig-test-1"},
			{"type": "redacted_thinking", "data": "c2VjcmV0"},
			{"type": "thinking", "thinking": " Then check.", "signature": "sig-test-2"}
		]
	}`)
}

// prompt_tokens is input plus cache read plus cache write tokens. A cache
// count the upstream sends, zero included, is reported.
func TestTranslateResponseUsage(t *testing.T) {
	for _, tc := range []struct{ fixture, want string }{
		{"response-thinking.json", `{"prompt_tokens":3526,"completion_tokens":253,"total_tokens":3779,` +
			`"prompt_tokens_details":{"cached_tokens":1898},"cache_read_input_tokens":1898,"cache_creation_input_tokens":1600}`},
		{"response-cached-write.json", `{"prompt_tokens":188107,"completion_tokens":393,"total_tokens":188500,` +
			`"prompt_tokens_details":{"cached_tokens":0},"cache_read_input_tokens":0,"cache_creation_input_tokens":188086}`},
		{"response-cached-read.json", `{"prompt_tokens":188107,"completion_tokens":393,"total_tokens":188500,` +
			`"prompt_tokens_details":{"cached_tokens":188086},"cache_read_input_tokens":188086,"cache_creation_input_tokens":0}`},
		{"response-text.json", `{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}`},
	} {
		_, _, usage := respMessageOf(t, respTranslate(t, respFixture(t, tc.fixture)))
		if string(usage) != tc.want {
			t.Errorf("%s: usage =\n  %s\nwant\n  %s", tc.fixture, usage, tc.want)
		}
	}
	_, _, usage := respMessageOf(t, respTranslate(t, []byte(`{"id":"m","content":[],"stop_reason":"end_turn",`+
		`"usage":{"input_tokens":3,"output_tokens":4,"cache_read_input_tokens":null}}`)))
	if want := `{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}`; string(usage) != want {
		t.Errorf("null cache count: usage = %s, want %s", usage, want)
	}
}

func TestTranslateResponseFinishReasons(t *testing.T) {
	for stop, want := range map[string]string{
		"end_turn":                      "stop",
		"stop_sequence":                 "stop",
		"pause_turn":                    "stop",
		"max_tokens":                    "length",
		"model_context_window_exceeded": "length",
		"tool_use":                      "tool_calls",
		"refusal":                       "content_filter",
		"some_new_reason":               "stop",
		"":                              "stop",
	} {
		_, got, _ := respMessageOf(t, respTranslate(t, []byte(`{"id":"m","content":[{"type":"text","text":"x"}],`+
			`"stop_reason":"`+stop+`","usage":{"input_tokens":1,"output_tokens":1}}`)))
		if got != want {
			t.Errorf("%q: finish_reason = %q, want %q", stop, got, want)
		}
	}
	if _, got, _ := respMessageOf(t, respTranslate(t, respFixture(t, "response-stop-context-window.json"))); got != "length" {
		t.Errorf("context window fixture: finish_reason = %q", got)
	}
}

// Block types butter does not translate (server tools, results) are left
// out; the rest of the message still goes out.
func TestTranslateResponseUnknownBlock(t *testing.T) {
	msg, _, _ := respMessageOf(t, respTranslate(t, []byte(`{"id":"m","content":[`+
		`{"type":"server_tool_use","id":"s","name":"web_search","input":{"q":"x"}},`+
		`{"type":"text","text":"ok","citations":[{"type":"web_search_result_location"}]}],`+
		`"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`)))
	respJSONEqual(t, "message", msg, `{"role":"assistant","content":"ok"}`)
}

func TestTranslateResponseBadBody(t *testing.T) {
	for _, body := range []string{``, `{`, `{"content":"text"}`, `{"usage":{"input_tokens":"1"}}`} {
		_, err := TranslateResponse([]byte(body), "claude")
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadGateway {
			t.Errorf("%q: err = %v, want 502 ProviderError", body, err)
		}
	}
}

// BenchmarkTranslateMessagesResponse prices decoding the upstream body and
// writing the OpenAI body. Its sub-benchmarks match
// BenchmarkTranslateConverseResponse's, which excludes the SDK's decode.
func BenchmarkTranslateMessagesResponse(b *testing.B) {
	for _, tc := range []struct{ name, fixture string }{
		{"text", "response-text.json"},
		{"tool-use", "response-tool-use.json"},
		{"reasoning", "response-thinking.json"},
		{"output-tool", "response-output-tool.json"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			body := respFixture(b, tc.fixture)
			b.ReportAllocs()
			for b.Loop() {
				if _, err := TranslateResponse(body, "claude"); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// An unknown block whose fields do not fit the known ones is left out like
// any unknown block. A known block that does not decode is still a 502.
func TestTranslateResponseUnknownBlockThatDoesNotDecode(t *testing.T) {
	msg, _, _ := respMessageOf(t, respTranslate(t, []byte(`{"id":"m","content":[`+
		`{"type":"brand_new_block","text":{"a":1},"input":"x","signature":7},`+
		`{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`)))
	respJSONEqual(t, "message", msg, `{"role":"assistant","content":"ok"}`)

	for _, body := range []string{
		`{"id":"m","content":[{"type":"text","text":5}],"stop_reason":"end_turn","usage":{}}`,
		`{"id":"m","content":[{"type":"brand_new_block","text":{}}],"stop_reason":"end_turn","usage":3}`,
	} {
		_, err := TranslateResponse([]byte(body), "claude")
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadGateway {
			t.Errorf("%s: err = %v, want 502 ProviderError", body, err)
		}
	}
}
