package bedrock

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"slices"
	"strconv"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	awsmiddleware "github.com/aws/aws-sdk-go-v2/aws/middleware"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/aws/smithy-go/middleware"
	smithyhttp "github.com/aws/smithy-go/transport/http"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/oaichat"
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
	return oaichat.Completion(completionID(out.ResultMetadata), m.alias, &p.reply, finishReason(out.StopReason), converseUsage(out.Usage)), nil
}

// messageParts decodes a message's blocks into an OpenAI reply.
type messageParts struct {
	reply oaichat.Reply

	md         middleware.Metadata // holds the body keepConverseBody kept
	kept       []keptToolInput
	keptParsed bool
	toolUses   int // toolUse blocks so far
}

func (p *messageParts) add(cb types.ContentBlock) {
	switch v := cb.(type) {
	case *types.ContentBlockMemberText:
		p.reply.AddText(v.Value)
	case *types.ContentBlockMemberToolUse:
		args := p.toolInput(&v.Value)
		if aws.ToString(v.Value.Name) == outputToolName {
			p.reply.AddOutput(args)
			return
		}
		p.reply.AddToolCall(aws.ToString(v.Value.ToolUseId), aws.ToString(v.Value.Name), args)
	case *types.ContentBlockMemberReasoningContent:
		p.addReasoning(v.Value)
	}
}

func (p *messageParts) addReasoning(rc types.ReasoningContentBlock) {
	switch r := rc.(type) {
	case *types.ReasoningContentBlockMemberReasoningText:
		p.reply.AddThinking(aws.ToString(r.Value.Text), r.Value.Signature)
	case *types.ReasoningContentBlockMemberRedactedContent:
		p.reply.AddRedactedThinking(r.Value)
	}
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

// converseUsage reads Converse token counts. Converse inputTokens excludes
// cached tokens, as oaichat.Usage.Input does.
func converseUsage(u *types.TokenUsage) oaichat.Usage {
	if u == nil {
		return oaichat.Usage{}
	}
	return oaichat.Usage{
		Input:         int64(aws.ToInt32(u.InputTokens)),
		Output:        int64(aws.ToInt32(u.OutputTokens)),
		CacheRead:     int64(aws.ToInt32(u.CacheReadInputTokens)),
		CacheWrite:    int64(aws.ToInt32(u.CacheWriteInputTokens)),
		HasCacheRead:  u.CacheReadInputTokens != nil,
		HasCacheWrite: u.CacheWriteInputTokens != nil,
	}
}
