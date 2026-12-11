package bedrock

import (
	"encoding/base64"
	"net/http"
	"strconv"
	"time"
	"unicode/utf8"

	"github.com/aws/aws-sdk-go-v2/aws"
	awsmiddleware "github.com/aws/aws-sdk-go-v2/aws/middleware"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/aws/smithy-go/middleware"

	"github.com/temikus/butter/internal/provider"
)

// translateConverseResponse builds the OpenAI chat.completion body for a
// Converse result of alias m.
func translateConverseResponse(out *bedrockruntime.ConverseOutput, m *model) ([]byte, error) {
	msg, ok := out.Output.(*types.ConverseOutputMemberMessage)
	if !ok {
		return nil, &provider.ProviderError{
			StatusCode: http.StatusBadGateway,
			Message:    "bedrock: Converse returned no message",
		}
	}

	var p messageParts
	for _, cb := range msg.Value.Content {
		p.add(cb)
	}

	b := make([]byte, 0, 256+len(m.alias)+len(p.text)+len(p.reasoning)+len(p.blocks)+len(p.tools))
	b = append(b, `{"id":`...)
	b = appendJSONString(b, completionID(out.ResultMetadata))
	b = append(b, `,"object":"chat.completion","created":`...)
	b = strconv.AppendInt(b, time.Now().Unix(), 10)
	b = append(b, `,"model":`...)
	b = appendJSONString(b, m.alias)
	b = append(b, `,"choices":[{"index":0,"message":{"role":"assistant","content":`...)
	b = p.appendMessage(b)
	b = append(b, `},"finish_reason":"`...)
	b = append(b, finishReason(out.StopReason)...)
	b = append(b, `"}],"usage":`...)
	b = appendUsage(b, out.Usage)
	return append(b, '}'), nil
}

// messageParts collects a message's blocks as escaped JSON, so the body is
// written once.
type messageParts struct {
	text, reasoning, blocks, tools []byte
	hasText                        bool
}

func (p *messageParts) add(cb types.ContentBlock) {
	switch v := cb.(type) {
	case *types.ContentBlockMemberText:
		p.hasText = true
		p.text = appendJSONStringBody(p.text, v.Value)
	case *types.ContentBlockMemberToolUse:
		if len(p.tools) > 0 {
			p.tools = append(p.tools, ',')
		}
		p.tools = append(p.tools, `{"id":`...)
		p.tools = appendJSONString(p.tools, aws.ToString(v.Value.ToolUseId))
		p.tools = append(p.tools, `,"type":"function","function":{"name":`...)
		p.tools = appendJSONString(p.tools, aws.ToString(v.Value.Name))
		p.tools = append(p.tools, `,"arguments":`...)
		p.tools = appendJSONString(p.tools, toolArgumentsJSON(v.Value.Input))
		p.tools = append(p.tools, "}}"...)
	case *types.ContentBlockMemberReasoningContent:
		p.addReasoning(v.Value)
	}
}

func (p *messageParts) addReasoning(rc types.ReasoningContentBlock) {
	switch r := rc.(type) {
	case *types.ReasoningContentBlockMemberReasoningText:
		if len(p.blocks) > 0 {
			p.blocks = append(p.blocks, ',')
		}
		t := aws.ToString(r.Value.Text)
		p.reasoning = appendJSONStringBody(p.reasoning, t)
		p.blocks = append(p.blocks, `{"type":"thinking","thinking":`...)
		p.blocks = appendJSONString(p.blocks, t)
		if r.Value.Signature != nil {
			p.blocks = append(p.blocks, `,"signature":`...)
			p.blocks = appendJSONString(p.blocks, *r.Value.Signature)
		}
		p.blocks = append(p.blocks, '}')
	case *types.ReasoningContentBlockMemberRedactedContent:
		if len(p.blocks) > 0 {
			p.blocks = append(p.blocks, ',')
		}
		p.blocks = append(p.blocks, `{"type":"redacted_thinking","data":"`...)
		p.blocks = base64.StdEncoding.AppendEncode(p.blocks, r.Value)
		p.blocks = append(p.blocks, `"}`...)
	}
}

// appendMessage writes the message from its content value on. Content is
// null only for a tool-call-only message, as OpenAI sends it.
func (p *messageParts) appendMessage(b []byte) []byte {
	if p.hasText || len(p.tools) == 0 {
		b = append(b, '"')
		b = append(b, p.text...)
		b = append(b, '"')
	} else {
		b = append(b, "null"...)
	}
	if len(p.blocks) > 0 {
		b = append(b, `,"reasoning_content":"`...)
		b = append(b, p.reasoning...)
		b = append(b, `","thinking_blocks":[`...)
		b = append(b, p.blocks...)
		b = append(b, ']')
	}
	if len(p.tools) > 0 {
		b = append(b, `,"tool_calls":[`...)
		b = append(b, p.tools...)
		b = append(b, ']')
	}
	return b
}

// completionID names the completion after the AWS request ID, which the
// upstream logs carry too.
func completionID(md middleware.Metadata) string {
	if id, ok := awsmiddleware.GetRequestIDMetadata(md); ok && id != "" {
		return "chatcmpl-" + id
	}
	return "chatcmpl-" + strconv.FormatInt(time.Now().UnixNano(), 36)
}

// toolArgumentsJSON is the tool input as a JSON string. A call with no input
// gets "{}": OpenAI clients parse arguments as JSON.
func toolArgumentsJSON(in document.Interface) string {
	if in == nil {
		return "{}"
	}
	b, err := in.MarshalSmithyDocument()
	if err != nil || len(b) == 0 || string(b) == "null" {
		return "{}"
	}
	return string(b)
}

func finishReason(r types.StopReason) string {
	switch r {
	case types.StopReasonMaxTokens, types.StopReasonModelContextWindowExceeded:
		return "length"
	case types.StopReasonToolUse:
		return "tool_calls"
	case types.StopReasonContentFiltered, types.StopReasonGuardrailIntervened:
		return "content_filter"
	}
	return "stop"
}

// appendUsage writes an OpenAI usage object. Converse inputTokens excludes
// cached tokens, so prompt_tokens adds cache reads and writes back.
func appendUsage(b []byte, u *types.TokenUsage) []byte {
	if u == nil {
		u = &types.TokenUsage{}
	}
	read, write := int64(aws.ToInt32(u.CacheReadInputTokens)), int64(aws.ToInt32(u.CacheWriteInputTokens))
	prompt := int64(aws.ToInt32(u.InputTokens)) + read + write
	completion := int64(aws.ToInt32(u.OutputTokens))
	b = append(b, `{"prompt_tokens":`...)
	b = strconv.AppendInt(b, prompt, 10)
	b = append(b, `,"completion_tokens":`...)
	b = strconv.AppendInt(b, completion, 10)
	b = append(b, `,"total_tokens":`...)
	b = strconv.AppendInt(b, prompt+completion, 10)
	if u.CacheReadInputTokens != nil {
		b = append(b, `,"prompt_tokens_details":{"cached_tokens":`...)
		b = strconv.AppendInt(b, read, 10)
		b = append(b, `},"cache_read_input_tokens":`...)
		b = strconv.AppendInt(b, read, 10)
	}
	if u.CacheWriteInputTokens != nil {
		b = append(b, `,"cache_creation_input_tokens":`...)
		b = strconv.AppendInt(b, write, 10)
	}
	return append(b, '}')
}

// appendJSONString appends s as a quoted JSON string.
func appendJSONString(dst []byte, s string) []byte {
	dst = append(dst, '"')
	dst = appendJSONStringBody(dst, s)
	return append(dst, '"')
}

// appendJSONStringBody appends s escaped as encoding/json does with HTML
// escaping off: invalid UTF-8 becomes U+FFFD, and U+2028 and U+2029 are
// escaped because JavaScript treats them as line ends.
func appendJSONStringBody(dst []byte, s string) []byte {
	start := 0
	for i := 0; i < len(s); {
		c := s[i]
		if c < utf8.RuneSelf {
			if c >= 0x20 && c != '"' && c != '\\' {
				i++
				continue
			}
			dst = appendEscapedASCII(append(dst, s[start:i]...), c)
			i++
			start = i
			continue
		}
		r, size := utf8.DecodeRuneInString(s[i:])
		switch {
		case r == utf8.RuneError && size == 1:
			dst = utf8.AppendRune(append(dst, s[start:i]...), utf8.RuneError)
		case r == 0x2028 || r == 0x2029:
			dst = append(append(dst, s[start:i]...), '\\', 'u', '2', '0', '2', hexDigits[r&0xf])
		default:
			i += size
			continue
		}
		i += size
		start = i
	}
	return append(dst, s[start:]...)
}

const hexDigits = "0123456789abcdef"

func appendEscapedASCII(dst []byte, c byte) []byte {
	switch c {
	case '"', '\\':
		return append(dst, '\\', c)
	case '\n':
		return append(dst, '\\', 'n')
	case '\r':
		return append(dst, '\\', 'r')
	case '\t':
		return append(dst, '\\', 't')
	case '\b':
		return append(dst, '\\', 'b')
	case '\f':
		return append(dst, '\\', 'f')
	}
	return append(dst, '\\', 'u', '0', '0', hexDigits[c>>4], hexDigits[c&0xf])
}
