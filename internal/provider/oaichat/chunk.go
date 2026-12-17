package oaichat

import (
	"encoding/base64"
	"strconv"
	"time"
)

// Each chunk writer builds an SSE chunk in one allocation by appending to
// head, which StreamHead made. No JSON is marshalled. head is not changed.

// StreamHead is the start every chunk of one stream shares:
// `data: {"id":…,"object":…,"created":…,"model":…,`.
func StreamHead(id, model string) []byte {
	b := make([]byte, 0, 96+len(id)+len(model))
	b = append(b, `data: {"id":`...)
	b = AppendJSONString(b, id)
	b = append(b, `,"object":"chat.completion.chunk","created":`...)
	b = strconv.AppendInt(b, time.Now().Unix(), 10)
	b = append(b, `,"model":`...)
	b = AppendJSONString(b, model)
	return append(b, ',')
}

// RoleChunk is the first chunk: the assistant role with empty content.
func RoleChunk(head []byte) []byte {
	b := beginChunk(head, 0)
	b = append(b, `{"role":"assistant","content":""}`...)
	return endChoice(b, "")
}

// ContentChunk sends a text fragment.
func ContentChunk(head []byte, text string) []byte {
	b := beginChunk(head, 16+len(text))
	b = append(b, `{"content":`...)
	b = AppendJSONString(b, text)
	return endChoice(append(b, '}'), "")
}

// ToolStartChunk starts tool call i with empty arguments.
func ToolStartChunk(head []byte, i int, id, name string) []byte {
	b := beginChunk(head, 64+len(id)+len(name))
	b = append(b, `{"tool_calls":[{"index":`...)
	b = strconv.AppendInt(b, int64(i), 10)
	b = append(b, `,"id":`...)
	b = AppendJSONString(b, id)
	b = append(b, `,"type":"function","function":{"name":`...)
	b = AppendJSONString(b, name)
	b = append(b, `,"arguments":""}}]}`...)
	return endChoice(b, "")
}

// ToolArgsChunk sends a fragment of tool call i's arguments.
func ToolArgsChunk(head []byte, i int, frag string) []byte {
	b := beginChunk(head, 64+len(frag))
	b = append(b, `{"tool_calls":[{"index":`...)
	b = strconv.AppendInt(b, int64(i), 10)
	b = append(b, `,"function":{"arguments":`...)
	b = AppendJSONString(b, frag)
	return endChoice(append(b, "}}]}"...), "")
}

// ThinkingChunk sends a reasoning text fragment in both reasoning_content
// and thinking_blocks; i counts reasoning blocks from 0.
func ThinkingChunk(head []byte, i int, text string) []byte {
	b := beginChunk(head, 96+2*len(text))
	b = append(b, `{"reasoning_content":`...)
	b = AppendJSONString(b, text)
	b = append(b, `,"thinking_blocks":[{"type":"thinking","index":`...)
	b = strconv.AppendInt(b, int64(i), 10)
	b = append(b, `,"thinking":`...)
	b = AppendJSONString(b, text)
	return endChoice(append(b, "}]}"...), "")
}

// SignatureChunk sends reasoning block i's signature.
func SignatureChunk(head []byte, i int, sig string) []byte {
	b := beginChunk(head, 112+len(sig))
	b = append(b, `{"reasoning_content":"","thinking_blocks":[{"type":"thinking","index":`...)
	b = strconv.AppendInt(b, int64(i), 10)
	b = append(b, `,"thinking":"","signature":`...)
	b = AppendJSONString(b, sig)
	return endChoice(append(b, "}]}"...), "")
}

// RedactedThinkingChunk sends redacted reasoning block i; data goes out
// as base64.
func RedactedThinkingChunk(head []byte, i int, data []byte) []byte {
	b := beginChunk(head, 96+base64.StdEncoding.EncodedLen(len(data)))
	b = append(b, `{"reasoning_content":"","thinking_blocks":[{"type":"redacted_thinking","index":`...)
	b = strconv.AppendInt(b, int64(i), 10)
	b = append(b, `,"data":"`...)
	b = base64.StdEncoding.AppendEncode(b, data)
	return endChoice(append(b, `"}]}`...), "")
}

// RedactedThinkingTextChunk sends redacted reasoning block i whose data
// is already text, such as Anthropic's: it goes out as is.
func RedactedThinkingTextChunk(head []byte, i int, data string) []byte {
	b := beginChunk(head, 96+len(data))
	b = append(b, `{"reasoning_content":"","thinking_blocks":[{"type":"redacted_thinking","index":`...)
	b = strconv.AppendInt(b, int64(i), 10)
	b = append(b, `,"data":`...)
	b = AppendJSONString(b, data)
	return endChoice(append(b, "}]}"...), "")
}

// FinishChunk ends the choice with an empty delta and reason.
func FinishChunk(head []byte, reason string) []byte {
	b := beginChunk(head, 0)
	b = append(b, "{}"...)
	return endChoice(b, reason)
}

// UsageChunk is the usage chunk sent for stream_options.include_usage.
func UsageChunk(head []byte, u Usage) []byte {
	b := make([]byte, 0, len(head)+192)
	b = append(b, head...)
	b = append(b, `"choices":[],"usage":`...)
	b = AppendUsage(b, u)
	return append(b, '}')
}

// beginChunk starts a chunk up to its delta. n is the expected delta size;
// the escaped text may need more, which append handles.
func beginChunk(head []byte, n int) []byte {
	b := make([]byte, 0, len(head)+n+96)
	b = append(b, head...)
	return append(b, `"choices":[{"index":0,"delta":`...)
}

// endChoice closes a chunk begun by beginChunk. An empty reason is null.
func endChoice(b []byte, reason string) []byte {
	if reason == "" {
		return append(b, `,"finish_reason":null}]}`...)
	}
	b = append(b, `,"finish_reason":"`...)
	b = append(b, reason...)
	return append(b, `"}]}`...)
}
