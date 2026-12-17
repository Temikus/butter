package oaichat

import (
	"encoding/json"
	"regexp"
	"testing"
	"time"
)

var createdField = regexp.MustCompile(`"created":[0-9]+`)

// completion returns Completion's body with created replaced by 0, after
// checking that created is the current time.
func completion(t *testing.T, r *Reply, reason string, u Usage) string {
	t.Helper()
	before := time.Now().Unix()
	b := Completion("chatcmpl-1", "alias", r, reason, u)
	var v struct{ Created int64 }
	if err := json.Unmarshal(b, &v); err != nil {
		t.Fatalf("Completion = %s: %v", b, err)
	}
	if v.Created < before || v.Created > time.Now().Unix() {
		t.Errorf("created = %d, want about %d", v.Created, before)
	}
	return string(createdField.ReplaceAll(b, []byte(`"created":0`)))
}

const (
	completionHead = `{"id":"chatcmpl-1","object":"chat.completion","created":0,"model":"alias","choices":[{"index":0,"message":{"role":"assistant","content":`
	usage11        = `"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`
)

func TestCompletion(t *testing.T) {
	sig := "sig"
	for _, tc := range []struct {
		name   string
		build  func(*Reply)
		reason string
		want   string
	}{
		{"empty", func(*Reply) {}, "stop",
			`""},"finish_reason":"stop"}],`},
		{"text", func(r *Reply) { r.AddText("a\n"); r.AddText(`"b"`) }, "length",
			`"a\n\"b\""},"finish_reason":"length"}],`},
		{"tool only", func(r *Reply) { r.AddToolCall("t1", "f", []byte(`{"x":1}`)) }, "tool_calls",
			`null,"tool_calls":[{"id":"t1","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}]},"finish_reason":"tool_calls"}],`},
		{"text and tools", func(r *Reply) {
			r.AddText("hi")
			r.AddToolCall("t1", "f", []byte(`{}`))
			r.AddToolCall("t2", "g", []byte(`[]`))
		}, "tool_calls",
			`"hi","tool_calls":[{"id":"t1","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"t2","type":"function","function":{"name":"g","arguments":"[]"}}]},"finish_reason":"tool_calls"}],`},
		{"output tool replaces text", func(r *Reply) { r.AddText("ignored"); r.AddOutput([]byte(`{"a":"b"}`)) }, "tool_calls",
			`"{\"a\":\"b\"}"},"finish_reason":"stop"}],`},
		{"output tool with client tool", func(r *Reply) {
			r.AddOutput([]byte(`{}`))
			r.AddToolCall("t1", "f", []byte(`{}`))
		}, "tool_calls",
			`"{}","tool_calls":[{"id":"t1","type":"function","function":{"name":"f","arguments":"{}"}}]},"finish_reason":"tool_calls"}],`},
		{"reasoning", func(r *Reply) {
			r.AddThinking("one.", &sig)
			r.AddRedactedThinking([]byte("secret"))
			r.AddThinking(" two.", nil)
			r.AddText("4")
		}, "stop",
			`"4","reasoning_content":"one. two.","thinking_blocks":[{"type":"thinking","thinking":"one.","signature":"sig"},{"type":"redacted_thinking","data":"c2VjcmV0"},{"type":"thinking","thinking":" two."}]},"finish_reason":"stop"}],`},
		{"redacted text", func(r *Reply) {
			r.AddRedactedThinkingText("opaque/\"x\"")
			r.AddThinking("t", &sig)
		}, "stop",
			`"","reasoning_content":"t","thinking_blocks":[{"type":"redacted_thinking","data":"opaque/\"x\""},{"type":"thinking","thinking":"t","signature":"sig"}]},"finish_reason":"stop"}],`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var r Reply
			tc.build(&r)
			if got, want := completion(t, &r, tc.reason, Usage{Input: 1, Output: 1}), completionHead+tc.want+usage11; got != want {
				t.Errorf("got  %s\nwant %s", got, want)
			}
		})
	}
}

func TestReplyHas(t *testing.T) {
	var r Reply
	if r.HasOutput() || r.HasToolCalls() {
		t.Fatal("empty reply reports output or tool calls")
	}
	r.AddOutput([]byte(`{}`))
	r.AddToolCall("t", "f", []byte(`{}`))
	if !r.HasOutput() || !r.HasToolCalls() {
		t.Fatal("reply does not report output and tool calls")
	}
}

func TestAppendUsage(t *testing.T) {
	for _, tc := range []struct {
		u    Usage
		want string
	}{
		{Usage{}, `{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}`},
		{Usage{Input: 10, Output: 5}, `{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}`},
		{Usage{Input: 10, Output: 5, CacheRead: 7, HasCacheRead: true},
			`{"prompt_tokens":17,"completion_tokens":5,"total_tokens":22,"prompt_tokens_details":{"cached_tokens":7},"cache_read_input_tokens":7}`},
		{Usage{Input: 10, Output: 5, CacheWrite: 3, HasCacheWrite: true},
			`{"prompt_tokens":13,"completion_tokens":5,"total_tokens":18,"cache_creation_input_tokens":3}`},
		{Usage{Input: 10, Output: 5, CacheRead: 7, CacheWrite: 3, HasCacheRead: true, HasCacheWrite: true},
			`{"prompt_tokens":20,"completion_tokens":5,"total_tokens":25,"prompt_tokens_details":{"cached_tokens":7},"cache_read_input_tokens":7,"cache_creation_input_tokens":3}`},
		// Counts without their flag still add to prompt_tokens, as a
		// reported zero does not change it.
		{Usage{Input: 1, CacheRead: 2, CacheWrite: 4}, `{"prompt_tokens":7,"completion_tokens":0,"total_tokens":7}`},
		{Usage{HasCacheRead: true, HasCacheWrite: true},
			`{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0,"prompt_tokens_details":{"cached_tokens":0},"cache_read_input_tokens":0,"cache_creation_input_tokens":0}`},
	} {
		if got := string(AppendUsage([]byte("x"), tc.u)); got != "x"+tc.want {
			t.Errorf("AppendUsage(%+v) = %s, want x%s", tc.u, got, tc.want)
		}
	}
}

func TestOutputToolFinish(t *testing.T) {
	for _, tc := range []struct {
		reason              string
		output, clientTools bool
		want                string
	}{
		{"tool_calls", true, false, "stop"},
		{"tool_calls", true, true, "tool_calls"},
		{"tool_calls", false, false, "tool_calls"},
		{"length", true, false, "length"},
		{"stop", true, false, "stop"},
		{"content_filter", false, true, "content_filter"},
	} {
		if got := OutputToolFinish(tc.reason, tc.output, tc.clientTools); got != tc.want {
			t.Errorf("OutputToolFinish(%q, %v, %v) = %q, want %q", tc.reason, tc.output, tc.clientTools, got, tc.want)
		}
	}
}
