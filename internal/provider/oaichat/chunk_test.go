package oaichat

import (
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestStreamHead(t *testing.T) {
	before := time.Now().Unix()
	h := string(StreamHead(`chatcmpl-"1"`, "alias"))
	created := createdField.FindString(h)
	if n, err := strconv.ParseInt(strings.TrimPrefix(created, `"created":`), 10, 64); err != nil || n < before || n > time.Now().Unix() {
		t.Errorf("created = %s, want about %d", created, before)
	}
	h = strings.Replace(h, created, `"created":0`, 1)
	if want := `data: {"id":"chatcmpl-\"1\"","object":"chat.completion.chunk","created":0,"model":"alias",`; h != want {
		t.Errorf("StreamHead = %s, want %s", h, want)
	}
}

func TestChunks(t *testing.T) {
	head := []byte("H,")
	choice := func(delta, reason string) string {
		return `H,"choices":[{"index":0,"delta":` + delta + `,"finish_reason":` + reason + `}]}`
	}
	for _, tc := range []struct {
		name string
		got  []byte
		want string
	}{
		{"role", RoleChunk(head), choice(`{"role":"assistant","content":""}`, "null")},
		{"content", ContentChunk(head, "a\"\n"), choice(`{"content":"a\"\n"}`, "null")},
		{"tool start", ToolStartChunk(head, 2, "t1", "get\tweather"),
			choice(`{"tool_calls":[{"index":2,"id":"t1","type":"function","function":{"name":"get\tweather","arguments":""}}]}`, "null")},
		{"tool args", ToolArgsChunk(head, 1, `{"x":`), choice(`{"tool_calls":[{"index":1,"function":{"arguments":"{\"x\":"}}]}`, "null")},
		{"thinking", ThinkingChunk(head, 3, "hm\n"),
			choice(`{"reasoning_content":"hm\n","thinking_blocks":[{"type":"thinking","index":3,"thinking":"hm\n"}]}`, "null")},
		{"signature", SignatureChunk(head, 0, "s\"g"),
			choice(`{"reasoning_content":"","thinking_blocks":[{"type":"thinking","index":0,"thinking":"","signature":"s\"g"}]}`, "null")},
		{"redacted", RedactedThinkingChunk(head, 1, []byte("secret")),
			choice(`{"reasoning_content":"","thinking_blocks":[{"type":"redacted_thinking","index":1,"data":"c2VjcmV0"}]}`, "null")},
		{"redacted text", RedactedThinkingTextChunk(head, 2, `c2Vj"cmV0`),
			choice(`{"reasoning_content":"","thinking_blocks":[{"type":"redacted_thinking","index":2,"data":"c2Vj\"cmV0"}]}`, "null")},
		{"finish", FinishChunk(head, "tool_calls"), choice(`{}`, `"tool_calls"`)},
		{"usage", UsageChunk(head, Usage{Input: 2, Output: 3, CacheRead: 1, HasCacheRead: true}),
			`H,"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":3,"total_tokens":6,"prompt_tokens_details":{"cached_tokens":1},"cache_read_input_tokens":1}}`},
	} {
		if string(tc.got) != tc.want {
			t.Errorf("%s:\ngot  %s\nwant %s", tc.name, tc.got, tc.want)
		}
	}
	if string(head) != "H," {
		t.Errorf("head changed to %q", head)
	}
}

// TestChunkAllocs pins one allocation per chunk: each is built once by
// appending to a copy of the head.
func TestChunkAllocs(t *testing.T) {
	head := StreamHead("chatcmpl-0123456789", "claude")
	frag := "The quick brown fox jumps over the lazy dog, twice."
	for name, f := range map[string]func() []byte{
		"role":         func() []byte { return RoleChunk(head) },
		"content":      func() []byte { return ContentChunk(head, frag) },
		"toolStart":    func() []byte { return ToolStartChunk(head, 0, "tooluse_abc", "get_weather") },
		"toolArgs":     func() []byte { return ToolArgsChunk(head, 0, `{"city":"Paris","days":2}`) },
		"thinking":     func() []byte { return ThinkingChunk(head, 0, frag) },
		"signature":    func() []byte { return SignatureChunk(head, 0, "sig-0123456789") },
		"redacted":     func() []byte { return RedactedThinkingChunk(head, 0, []byte(frag)) },
		"redactedText": func() []byte { return RedactedThinkingTextChunk(head, 0, frag) },
		"finish":       func() []byte { return FinishChunk(head, "stop") },
		"usage":        func() []byte { return UsageChunk(head, Usage{Input: 1000, Output: 1000}) },
	} {
		if n := testing.AllocsPerRun(100, func() { _ = f() }); n != 1 {
			t.Errorf("%s: %v allocs, want 1", name, n)
		}
	}
}
