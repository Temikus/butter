package bedrock

import (
	"context"
	"encoding/base64"
	"io"
	"net/http"
	"strconv"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"

	"github.com/temikus/butter/internal/provider"
)

// newConverseStream wraps a ConverseStream result of alias m as OpenAI
// chunks. includeUsage adds the final usage chunk. ctx is the request's
// context. The returned stream owns out's event stream and closes it.
// It fails only when out has no event stream, so there is nothing to close.
func newConverseStream(ctx context.Context, out *bedrockruntime.ConverseStreamOutput, m *model, includeUsage bool) (provider.Stream, error) {
	es := out.GetStream()
	if es == nil {
		return nil, &provider.ProviderError{
			StatusCode: http.StatusBadGateway,
			Message:    "bedrock: ConverseStream returned no event stream",
		}
	}
	return &chatStream{
		ctx:             ctx,
		es:              es,
		events:          es.Events(),
		head:            streamHead(completionID(out.ResultMetadata), m.alias),
		includeUsage:    includeUsage,
		reasoningBlock:  -1,
		outputToolBlock: -1,
	}, nil
}

// chatStream turns ConverseStream events into OpenAI chunks. Each chunk
// is built once by appending to a shared head; no JSON is marshalled.
type chatStream struct {
	ctx          context.Context
	es           *bedrockruntime.ConverseStreamEventStream
	events       <-chan types.ConverseStreamOutput
	head         []byte // `data: {"id":…,"object":…,"created":…,"model":…,`
	includeUsage bool

	tools          []streamTool // in start order; the slice index is the OpenAI index
	reasoningBlock int32        // content block of the current reasoning block, or -1
	reasoningCount int          // reasoning blocks so far

	// The output tool's input goes out as content, never as a tool call.
	outputToolBlock int32 // content block of the current output tool, or -1
	outputToolArgs  bool  // a fragment of that block was sent
	outputToolSeen  bool  // an output tool block started
}

type streamTool struct {
	block   int32 // Converse content block index
	hasArgs bool  // an argument fragment was sent
}

func streamHead(id, alias string) []byte {
	b := make([]byte, 0, 96+len(id)+len(alias))
	b = append(b, `data: {"id":`...)
	b = appendJSONString(b, id)
	b = append(b, `,"object":"chat.completion.chunk","created":`...)
	b = strconv.AppendInt(b, time.Now().Unix(), 10)
	b = append(b, `,"model":`...)
	b = appendJSONString(b, alias)
	return append(b, ',')
}

// Next returns the next chunk, io.EOF at the end of the stream, or the
// stream's error. A done ctx closes the SDK stream.
func (s *chatStream) Next() ([]byte, error) {
	for {
		if err := s.ctx.Err(); err != nil {
			_ = s.Close()
			return nil, err
		}
		select {
		case <-s.ctx.Done():
			_ = s.Close()
			return nil, s.ctx.Err()
		case ev, ok := <-s.events:
			if !ok {
				if err := s.es.Err(); err != nil {
					return nil, awsError(err)
				}
				return nil, io.EOF
			}
			if c := s.chunk(ev); c != nil {
				return c, nil
			}
		}
	}
}

func (s *chatStream) Close() error {
	return s.es.Close()
}

// chunk translates one event; nil means the event sends nothing.
func (s *chatStream) chunk(ev types.ConverseStreamOutput) []byte {
	switch v := ev.(type) {
	case *types.ConverseStreamOutputMemberMessageStart:
		b := s.begin(0)
		b = append(b, `{"role":"assistant","content":""}`...)
		return endChoice(b, "")
	case *types.ConverseStreamOutputMemberContentBlockStart:
		tu, ok := v.Value.Start.(*types.ContentBlockStartMemberToolUse)
		if !ok {
			return nil
		}
		id, name := aws.ToString(tu.Value.ToolUseId), aws.ToString(tu.Value.Name)
		if name == outputToolName {
			s.outputToolBlock, s.outputToolArgs, s.outputToolSeen = aws.ToInt32(v.Value.ContentBlockIndex), false, true
			return nil
		}
		i := len(s.tools)
		s.tools = append(s.tools, streamTool{block: aws.ToInt32(v.Value.ContentBlockIndex)})
		b := s.begin(64 + len(id) + len(name))
		b = append(b, `{"tool_calls":[{"index":`...)
		b = strconv.AppendInt(b, int64(i), 10)
		b = append(b, `,"id":`...)
		b = appendJSONString(b, id)
		b = append(b, `,"type":"function","function":{"name":`...)
		b = appendJSONString(b, name)
		b = append(b, `,"arguments":""}}]}`...)
		return endChoice(b, "")
	case *types.ConverseStreamOutputMemberContentBlockDelta:
		return s.delta(aws.ToInt32(v.Value.ContentBlockIndex), v.Value.Delta)
	case *types.ConverseStreamOutputMemberContentBlockStop:
		block := aws.ToInt32(v.Value.ContentBlockIndex)
		if block == s.outputToolBlock {
			if s.outputToolArgs {
				return nil
			}
			s.outputToolArgs = true
			return s.content("{}")
		}
		i := s.tool(block)
		if i < 0 || s.tools[i].hasArgs {
			return nil
		}
		// A call with no input still sends "{}": clients parse arguments as JSON.
		s.tools[i].hasArgs = true
		return s.toolArgs(i, "{}")
	case *types.ConverseStreamOutputMemberMessageStop:
		b := s.begin(0)
		b = append(b, "{}"...)
		return endChoice(b, outputToolFinish(finishReason(v.Value.StopReason), s.outputToolSeen, len(s.tools) > 0))
	case *types.ConverseStreamOutputMemberMetadata:
		if !s.includeUsage {
			return nil
		}
		b := make([]byte, 0, len(s.head)+192)
		b = append(b, s.head...)
		b = append(b, `"choices":[],"usage":`...)
		b = appendUsage(b, v.Value.Usage)
		return append(b, '}')
	}
	return nil
}

func (s *chatStream) delta(block int32, d types.ContentBlockDelta) []byte {
	switch v := d.(type) {
	case *types.ContentBlockDeltaMemberText:
		if v.Value == "" {
			return nil
		}
		return s.content(v.Value)
	case *types.ContentBlockDeltaMemberToolUse:
		frag := aws.ToString(v.Value.Input)
		if frag != "" && block == s.outputToolBlock {
			s.outputToolArgs = true
			return s.content(frag)
		}
		i := s.tool(block)
		if frag == "" || i < 0 {
			return nil
		}
		s.tools[i].hasArgs = true
		return s.toolArgs(i, frag)
	case *types.ContentBlockDeltaMemberReasoningContent:
		return s.reasoning(block, v.Value)
	}
	return nil
}

// reasoning sends a reasoning delta in both reasoning_content and
// thinking_blocks; index counts reasoning blocks from 0.
func (s *chatStream) reasoning(block int32, d types.ReasoningContentBlockDelta) []byte {
	if block != s.reasoningBlock {
		s.reasoningBlock = block
		s.reasoningCount++
	}
	n := int64(s.reasoningCount - 1)
	switch v := d.(type) {
	case *types.ReasoningContentBlockDeltaMemberText:
		b := s.begin(96 + 2*len(v.Value))
		b = append(b, `{"reasoning_content":`...)
		b = appendJSONString(b, v.Value)
		b = append(b, `,"thinking_blocks":[{"type":"thinking","index":`...)
		b = strconv.AppendInt(b, n, 10)
		b = append(b, `,"thinking":`...)
		b = appendJSONString(b, v.Value)
		return endChoice(append(b, "}]}"...), "")
	case *types.ReasoningContentBlockDeltaMemberSignature:
		b := s.begin(112 + len(v.Value))
		b = append(b, `{"reasoning_content":"","thinking_blocks":[{"type":"thinking","index":`...)
		b = strconv.AppendInt(b, n, 10)
		b = append(b, `,"thinking":"","signature":`...)
		b = appendJSONString(b, v.Value)
		return endChoice(append(b, "}]}"...), "")
	case *types.ReasoningContentBlockDeltaMemberRedactedContent:
		b := s.begin(96 + base64.StdEncoding.EncodedLen(len(v.Value)))
		b = append(b, `{"reasoning_content":"","thinking_blocks":[{"type":"redacted_thinking","index":`...)
		b = strconv.AppendInt(b, n, 10)
		b = append(b, `,"data":"`...)
		b = base64.StdEncoding.AppendEncode(b, v.Value)
		return endChoice(append(b, `"}]}`...), "")
	}
	return nil
}

func (s *chatStream) content(text string) []byte {
	b := s.begin(16 + len(text))
	b = append(b, `{"content":`...)
	b = appendJSONString(b, text)
	return endChoice(append(b, '}'), "")
}

func (s *chatStream) toolArgs(i int, frag string) []byte {
	b := s.begin(64 + len(frag))
	b = append(b, `{"tool_calls":[{"index":`...)
	b = strconv.AppendInt(b, int64(i), 10)
	b = append(b, `,"function":{"arguments":`...)
	b = appendJSONString(b, frag)
	return endChoice(append(b, "}}]}"...), "")
}

// tool returns the OpenAI index of the tool call in a content block, or -1.
func (s *chatStream) tool(block int32) int {
	for i := range s.tools {
		if s.tools[i].block == block {
			return i
		}
	}
	return -1
}

// begin starts a chunk up to its delta. n is the expected delta size; the
// escaped text may need more, which append handles.
func (s *chatStream) begin(n int) []byte {
	b := make([]byte, 0, len(s.head)+n+96)
	b = append(b, s.head...)
	return append(b, `"choices":[{"index":0,"delta":`...)
}

// endChoice closes a chunk begun by begin. An empty reason is null.
func endChoice(b []byte, reason string) []byte {
	if reason == "" {
		return append(b, `,"finish_reason":null}]}`...)
	}
	b = append(b, `,"finish_reason":"`...)
	b = append(b, reason...)
	return append(b, `"}]}`...)
}
