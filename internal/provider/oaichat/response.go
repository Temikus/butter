package oaichat

import (
	"encoding/base64"
	"strconv"
	"time"
)

// Completion builds an OpenAI chat.completion body. reason is the
// upstream's finish reason in OpenAI terms; the output tool's rule is
// applied to it here.
func Completion(id, model string, r *Reply, reason string, u Usage) []byte {
	b := make([]byte, 0, 256+len(model)+len(r.text)+len(r.reasoning)+len(r.blocks)+len(r.tools)+len(r.output))
	b = append(b, `{"id":`...)
	b = AppendJSONString(b, id)
	b = append(b, `,"object":"chat.completion","created":`...)
	b = strconv.AppendInt(b, time.Now().Unix(), 10)
	b = append(b, `,"model":`...)
	b = AppendJSONString(b, model)
	b = append(b, `,"choices":[{"index":0,"message":{"role":"assistant","content":`...)
	b = r.appendMessage(b)
	b = append(b, `},"finish_reason":"`...)
	b = append(b, OutputToolFinish(reason, r.hasOutput, len(r.tools) > 0)...)
	b = append(b, `"}],"usage":`...)
	b = AppendUsage(b, u)
	return append(b, '}')
}

// OutputToolFinish applies the output tool's rule to an OpenAI finish
// reason: a tool_use stop that called only the output tool is a stop.
func OutputToolFinish(reason string, output, clientTools bool) string {
	if output && !clientTools && reason == "tool_calls" {
		return "stop"
	}
	return reason
}

// Reply collects an assistant message's blocks as escaped JSON, so the
// body is written once. The zero value is an empty reply.
type Reply struct {
	text, reasoning, blocks, tools []byte
	output                         []byte // the output tool's input: the content
	hasText, hasOutput             bool
}

// AddText adds a text block.
func (r *Reply) AddText(s string) {
	r.hasText = true
	r.text = AppendJSONStringBody(r.text, s)
}

// AddOutput adds the output tool's input, which becomes the content.
func (r *Reply) AddOutput(args []byte) {
	r.hasOutput = true
	r.output = AppendJSONStringBody(r.output, args)
}

// AddToolCall adds a client tool call; args is its input as JSON.
func (r *Reply) AddToolCall(id, name string, args []byte) {
	if len(r.tools) > 0 {
		r.tools = append(r.tools, ',')
	}
	r.tools = append(r.tools, `{"id":`...)
	r.tools = AppendJSONString(r.tools, id)
	r.tools = append(r.tools, `,"type":"function","function":{"name":`...)
	r.tools = AppendJSONString(r.tools, name)
	r.tools = append(r.tools, `,"arguments":`...)
	r.tools = AppendJSONString(r.tools, args)
	r.tools = append(r.tools, "}}"...)
}

// AddThinking adds a reasoning block; a nil signature is left out.
func (r *Reply) AddThinking(text string, signature *string) {
	if len(r.blocks) > 0 {
		r.blocks = append(r.blocks, ',')
	}
	r.reasoning = AppendJSONStringBody(r.reasoning, text)
	r.blocks = append(r.blocks, `{"type":"thinking","thinking":`...)
	r.blocks = AppendJSONString(r.blocks, text)
	if signature != nil {
		r.blocks = append(r.blocks, `,"signature":`...)
		r.blocks = AppendJSONString(r.blocks, *signature)
	}
	r.blocks = append(r.blocks, '}')
}

// AddRedactedThinking adds a redacted reasoning block; data goes out as
// base64.
func (r *Reply) AddRedactedThinking(data []byte) {
	if len(r.blocks) > 0 {
		r.blocks = append(r.blocks, ',')
	}
	r.blocks = append(r.blocks, `{"type":"redacted_thinking","data":"`...)
	r.blocks = base64.StdEncoding.AppendEncode(r.blocks, data)
	r.blocks = append(r.blocks, `"}`...)
}

// AddRedactedThinkingText adds a redacted reasoning block whose data is
// already text, such as Anthropic's: it goes out as is.
func (r *Reply) AddRedactedThinkingText(data string) {
	if len(r.blocks) > 0 {
		r.blocks = append(r.blocks, ',')
	}
	r.blocks = append(r.blocks, `{"type":"redacted_thinking","data":`...)
	r.blocks = AppendJSONString(r.blocks, data)
	r.blocks = append(r.blocks, '}')
}

// HasOutput reports whether the output tool was called.
func (r *Reply) HasOutput() bool { return r.hasOutput }

// HasToolCalls reports whether a client tool was called.
func (r *Reply) HasToolCalls() bool { return len(r.tools) > 0 }

// appendMessage writes the message from its content value on. Content is
// null only for a tool-call-only message, as OpenAI sends it. The output
// tool's input replaces any text, so content parses as JSON.
func (r *Reply) appendMessage(b []byte) []byte {
	if r.hasOutput {
		b = append(b, '"')
		b = append(b, r.output...)
		b = append(b, '"')
	} else if r.hasText || len(r.tools) == 0 {
		b = append(b, '"')
		b = append(b, r.text...)
		b = append(b, '"')
	} else {
		b = append(b, "null"...)
	}
	if len(r.blocks) > 0 {
		b = append(b, `,"reasoning_content":"`...)
		b = append(b, r.reasoning...)
		b = append(b, `","thinking_blocks":[`...)
		b = append(b, r.blocks...)
		b = append(b, ']')
	}
	if len(r.tools) > 0 {
		b = append(b, `,"tool_calls":[`...)
		b = append(b, r.tools...)
		b = append(b, ']')
	}
	return b
}

// Usage is a response's token counts. Input excludes cache reads and
// writes; prompt_tokens adds them back. A cache count goes out on its own
// only when its Has flag is set: the upstream reported it.
type Usage struct {
	Input, Output, CacheRead, CacheWrite int64
	HasCacheRead, HasCacheWrite          bool
}

// AppendUsage writes an OpenAI usage object.
func AppendUsage(b []byte, u Usage) []byte {
	prompt := u.Input + u.CacheRead + u.CacheWrite
	b = append(b, `{"prompt_tokens":`...)
	b = strconv.AppendInt(b, prompt, 10)
	b = append(b, `,"completion_tokens":`...)
	b = strconv.AppendInt(b, u.Output, 10)
	b = append(b, `,"total_tokens":`...)
	b = strconv.AppendInt(b, prompt+u.Output, 10)
	if u.HasCacheRead {
		b = append(b, `,"prompt_tokens_details":{"cached_tokens":`...)
		b = strconv.AppendInt(b, u.CacheRead, 10)
		b = append(b, `},"cache_read_input_tokens":`...)
		b = strconv.AppendInt(b, u.CacheRead, 10)
	}
	if u.HasCacheWrite {
		b = append(b, `,"cache_creation_input_tokens":`...)
		b = strconv.AppendInt(b, u.CacheWrite, 10)
	}
	return append(b, '}')
}
