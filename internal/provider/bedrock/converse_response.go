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

	// Each part holds escaped JSON, so the body is written once below.
	var text, reasoning, blocks, tools []byte
	hasText := false
	for _, cb := range msg.Value.Content {
		switch v := cb.(type) {
		case *types.ContentBlockMemberText:
			hasText = true
			text = appendJSONStringBody(text, v.Value)
		case *types.ContentBlockMemberToolUse:
			if len(tools) > 0 {
				tools = append(tools, ',')
			}
			tools = append(tools, `{"id":`...)
			tools = appendJSONString(tools, aws.ToString(v.Value.ToolUseId))
			tools = append(tools, `,"type":"function","function":{"name":`...)
			tools = appendJSONString(tools, aws.ToString(v.Value.Name))
			tools = append(tools, `,"arguments":`...)
			tools = appendJSONString(tools, toolArguments(v.Value.Input))
			tools = append(tools, "}}"...)
		case *types.ContentBlockMemberReasoningContent:
			switch r := v.Value.(type) {
			case *types.ReasoningContentBlockMemberReasoningText:
				if len(blocks) > 0 {
					blocks = append(blocks, ',')
				}
				t := aws.ToString(r.Value.Text)
				reasoning = appendJSONStringBody(reasoning, t)
				blocks = append(blocks, `{"type":"thinking","thinking":`...)
				blocks = appendJSONString(blocks, t)
				if r.Value.Signature != nil {
					blocks = append(blocks, `,"signature":`...)
					blocks = appendJSONString(blocks, *r.Value.Signature)
				}
				blocks = append(blocks, '}')
			case *types.ReasoningContentBlockMemberRedactedContent:
				if len(blocks) > 0 {
					blocks = append(blocks, ',')
				}
				blocks = append(blocks, `{"type":"redacted_thinking","data":"`...)
				blocks = base64.StdEncoding.AppendEncode(blocks, r.Value)
				blocks = append(blocks, `"}`...)
			}
		}
	}

	b := make([]byte, 0, 256+len(m.alias)+len(text)+len(reasoning)+len(blocks)+len(tools))
	b = append(b, `{"id":`...)
	b = appendJSONString(b, completionID(out.ResultMetadata))
	b = append(b, `,"object":"chat.completion","created":`...)
	b = strconv.AppendInt(b, time.Now().Unix(), 10)
	b = append(b, `,"model":`...)
	b = appendJSONString(b, m.alias)
	b = append(b, `,"choices":[{"index":0,"message":{"role":"assistant","content":`...)
	if hasText || len(tools) == 0 {
		b = append(b, '"')
		b = append(b, text...)
		b = append(b, '"')
	} else {
		b = append(b, "null"...)
	}
	if len(blocks) > 0 {
		b = append(b, `,"reasoning_content":"`...)
		b = append(b, reasoning...)
		b = append(b, `","thinking_blocks":[`...)
		b = append(b, blocks...)
		b = append(b, ']')
	}
	if len(tools) > 0 {
		b = append(b, `,"tool_calls":[`...)
		b = append(b, tools...)
		b = append(b, ']')
	}
	b = append(b, `},"finish_reason":"`...)
	b = append(b, finishReason(out.StopReason)...)
	b = append(b, `"}],"usage":`...)
	b = appendUsage(b, out.Usage)
	return append(b, '}'), nil
}

// completionID names the completion after the AWS request ID, which the
// upstream logs carry too.
func completionID(md middleware.Metadata) string {
	if id, ok := awsmiddleware.GetRequestIDMetadata(md); ok && id != "" {
		return "chatcmpl-" + id
	}
	return "chatcmpl-" + strconv.FormatInt(time.Now().UnixNano(), 36)
}

// toolArguments is the tool input as a JSON string. A call with no input
// gets "{}": OpenAI clients parse arguments as JSON.
func toolArguments(in document.Interface) string {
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
	const hex = "0123456789abcdef"
	start := 0
	for i := 0; i < len(s); {
		c := s[i]
		if c < utf8.RuneSelf {
			if c >= 0x20 && c != '"' && c != '\\' {
				i++
				continue
			}
			dst = append(dst, s[start:i]...)
			switch c {
			case '"', '\\':
				dst = append(dst, '\\', c)
			case '\n':
				dst = append(dst, '\\', 'n')
			case '\r':
				dst = append(dst, '\\', 'r')
			case '\t':
				dst = append(dst, '\\', 't')
			case '\b':
				dst = append(dst, '\\', 'b')
			case '\f':
				dst = append(dst, '\\', 'f')
			default:
				dst = append(dst, '\\', 'u', '0', '0', hex[c>>4], hex[c&0xf])
			}
			i++
			start = i
			continue
		}
		r, size := utf8.DecodeRuneInString(s[i:])
		switch {
		case r == utf8.RuneError && size == 1:
			dst = append(dst, s[start:i]...)
			dst = append(dst, `�`...)
		case r == ' ' || r == ' ':
			dst = append(dst, s[start:i]...)
			dst = append(dst, '\\', 'u', '2', '0', '2', hex[r&0xf])
		default:
			i += size
			continue
		}
		i += size
		start = i
	}
	return append(dst, s[start:]...)
}
