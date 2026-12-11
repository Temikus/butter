package bedrock

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"slices"
	"strconv"
	"time"
	"unicode/utf8"

	"github.com/aws/aws-sdk-go-v2/aws"
	awsmiddleware "github.com/aws/aws-sdk-go-v2/aws/middleware"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/aws/smithy-go/middleware"
	smithyhttp "github.com/aws/smithy-go/transport/http"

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

	p := messageParts{md: out.ResultMetadata}
	for _, cb := range msg.Value.Content {
		p.add(cb)
	}

	b := make([]byte, 0, 256+len(m.alias)+len(p.text)+len(p.reasoning)+len(p.blocks)+len(p.tools)+len(p.output))
	b = append(b, `{"id":`...)
	b = appendJSONString(b, completionID(out.ResultMetadata))
	b = append(b, `,"object":"chat.completion","created":`...)
	b = strconv.AppendInt(b, time.Now().Unix(), 10)
	b = append(b, `,"model":`...)
	b = appendJSONString(b, m.alias)
	b = append(b, `,"choices":[{"index":0,"message":{"role":"assistant","content":`...)
	b = p.appendMessage(b)
	b = append(b, `},"finish_reason":"`...)
	b = append(b, outputToolFinish(finishReason(out.StopReason), p.hasOutput, len(p.tools) > 0)...)
	b = append(b, `"}],"usage":`...)
	b = appendUsage(b, out.Usage)
	return append(b, '}'), nil
}

// outputToolFinish applies the output tool's rule to an OpenAI finish
// reason: a tool_use stop that called only the output tool is a stop.
func outputToolFinish(reason string, output, clientTools bool) string {
	if output && !clientTools && reason == "tool_calls" {
		return "stop"
	}
	return reason
}

// messageParts collects a message's blocks as escaped JSON, so the body is
// written once.
type messageParts struct {
	text, reasoning, blocks, tools []byte
	output                         []byte // the output tool's input: the content
	hasText, hasOutput             bool

	md         middleware.Metadata // holds the body keepConverseBody kept
	kept       []keptToolInput
	keptParsed bool
	toolUses   int // toolUse blocks so far
}

func (p *messageParts) add(cb types.ContentBlock) {
	switch v := cb.(type) {
	case *types.ContentBlockMemberText:
		p.hasText = true
		p.text = appendJSONStringBody(p.text, v.Value)
	case *types.ContentBlockMemberToolUse:
		args := p.toolInput(&v.Value)
		if aws.ToString(v.Value.Name) == outputToolName {
			p.hasOutput = true
			p.output = appendJSONStringBody(p.output, args)
			return
		}
		if len(p.tools) > 0 {
			p.tools = append(p.tools, ',')
		}
		p.tools = append(p.tools, `{"id":`...)
		p.tools = appendJSONString(p.tools, aws.ToString(v.Value.ToolUseId))
		p.tools = append(p.tools, `,"type":"function","function":{"name":`...)
		p.tools = appendJSONString(p.tools, aws.ToString(v.Value.Name))
		p.tools = append(p.tools, `,"arguments":`...)
		p.tools = appendJSONString(p.tools, args)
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
// null only for a tool-call-only message, as OpenAI sends it. The output
// tool's input replaces any text, so content parses as JSON.
func (p *messageParts) appendMessage(b []byte) []byte {
	if p.hasOutput {
		b = append(b, '"')
		b = append(b, p.output...)
		b = append(b, '"')
	} else if p.hasText || len(p.tools) == 0 {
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

// toolInput returns a tool call's input as JSON: Bedrock's own bytes when
// the body was kept, else the SDK's document. A call with no input gets
// "{}": OpenAI clients parse arguments as JSON.
func (p *messageParts) toolInput(tu *types.ToolUseBlock) []byte {
	n := p.toolUses
	p.toolUses++
	if !p.keptParsed {
		p.keptParsed = true
		if kb, ok := p.md.Get(keptBodyKey{}).(*keptBody); ok {
			p.kept = keptToolInputs(kb.data)
		}
	}
	if n < len(p.kept) && p.kept[n].id == aws.ToString(tu.ToolUseId) {
		if in := p.kept[n].input; len(in) > 0 && string(in) != "null" {
			return in
		}
		return toolArgumentsEmpty
	}
	return toolArgumentsJSON(tu.Input)
}

var toolArgumentsEmpty = []byte("{}") // read only

// toolArgumentsJSON is the SDK document as JSON. Its numbers went through
// float64, and its object keys come out sorted.
func toolArgumentsJSON(in document.Interface) []byte {
	if in == nil {
		return toolArgumentsEmpty
	}
	b, err := in.MarshalSmithyDocument()
	if err != nil || len(b) == 0 || string(b) == "null" {
		return toolArgumentsEmpty
	}
	return b
}

type keptToolInput struct {
	id    string
	input []byte
}

// keptToolInputs returns each toolUse block's id and raw input from a kept
// Converse body, in content order; nil if the body does not parse.
func keptToolInputs(body []byte) []keptToolInput {
	var r struct {
		Output struct {
			Message struct {
				Content []struct {
					ToolUse *struct {
						ToolUseID string          `json:"toolUseId"`
						Input     json.RawMessage `json:"input"`
					} `json:"toolUse"`
				} `json:"content"`
			} `json:"message"`
		} `json:"output"`
	}
	if json.Unmarshal(body, &r) != nil {
		return nil
	}
	var ins []keptToolInput
	for _, c := range r.Output.Message.Content {
		if c.ToolUse != nil {
			ins = append(ins, keptToolInput{id: c.ToolUse.ToolUseID, input: c.ToolUse.Input})
		}
	}
	return ins
}

// keepConverseBody is a Converse call option that keeps the raw response
// body in the result metadata. The SDK parses every number in a tool input
// as float64, so only the body has the exact arguments.
func keepConverseBody(o *bedrockruntime.Options) {
	o.APIOptions = append(o.APIOptions, func(st *middleware.Stack) error {
		// After OperationDeserializer: this runs first on the response.
		return st.Deserialize.Insert(keptBodyMiddleware{}, "OperationDeserializer", middleware.After)
	})
}

type keptBodyKey struct{}

type keptBodyMiddleware struct{}

func (keptBodyMiddleware) ID() string { return "ButterKeepConverseBody" }

func (keptBodyMiddleware) HandleDeserialize(ctx context.Context, in middleware.DeserializeInput, next middleware.DeserializeHandler) (
	middleware.DeserializeOutput, middleware.Metadata, error,
) {
	out, md, err := next.HandleDeserialize(ctx, in)
	if err != nil {
		return out, md, err
	}
	resp, ok := out.RawResponse.(*smithyhttp.Response)
	if !ok || resp.Body == nil || resp.StatusCode < 200 || resp.StatusCode > 299 {
		return out, md, err
	}
	body, rerr := readKeptBody(resp.Body, resp.ContentLength)
	if rerr != nil {
		// Replay the bytes, then the error, so the SDK reports the failure
		// as it would have. It closes the original body.
		resp.Body = struct {
			io.Reader
			io.Closer
		}{io.MultiReader(bytes.NewReader(body), keptBodyErr{rerr}), resp.Body}
		return out, md, err
	}
	_ = resp.Body.Close()
	kb := &keptBody{data: body}
	kb.Reset(body)
	resp.Body = kb
	md.Set(keptBodyKey{}, kb)
	return out, md, err
}

// keptBody is both the body the SDK reads and the copy butter keeps, so
// keeping costs one allocation besides the bytes.
type keptBody struct {
	bytes.Reader
	data []byte
}

func (*keptBody) Close() error { return nil }

// readKeptBody reads r to the end. With a known length it allocates once.
func readKeptBody(r io.Reader, n int64) ([]byte, error) {
	if n < 0 || n > 64<<20 {
		n = 512
	}
	b := make([]byte, 0, n+1) // +1: the read that sees EOF needs room
	for {
		if len(b) == cap(b) {
			b = slices.Grow(b, cap(b)) // double: append grows large slices by 1.25x
		}
		m, err := r.Read(b[len(b):cap(b)])
		b = b[:len(b)+m]
		if err == io.EOF {
			return b, nil
		}
		if err != nil {
			return b, err
		}
	}
}

type keptBodyErr struct{ err error }

func (e keptBodyErr) Read([]byte) (int, error) { return 0, e.err }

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
func appendJSONString[S string | []byte](dst []byte, s S) []byte {
	dst = append(dst, '"')
	dst = appendJSONStringBody(dst, s)
	return append(dst, '"')
}

// appendJSONStringBody appends s escaped as encoding/json does with HTML
// escaping off: invalid UTF-8 becomes U+FFFD, and U+2028 and U+2029 are
// escaped because JavaScript treats them as line ends.
func appendJSONStringBody[S string | []byte](dst []byte, s S) []byte {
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
		// At most 4 bytes: for a []byte the conversion stays on the stack.
		r, size := utf8.DecodeRuneInString(string(s[i:min(i+utf8.UTFMax, len(s))]))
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
