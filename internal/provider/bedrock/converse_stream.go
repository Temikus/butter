package bedrock

import (
	"context"
	"errors"
	"io"
	"net/http"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/oaichat"
)

// newConverseStream wraps a ConverseStream result of alias m as OpenAI
// chunks. includeUsage adds the final usage chunk. ctx is the request's
// context. The returned stream owns out's event stream and closes it.
// It first reads up to the first chunk with content. An error before any
// content is its error, so the engine can fail over before the transport
// sends a 200; the event stream is then closed.
func newConverseStream(ctx context.Context, out *bedrockruntime.ConverseStreamOutput, m *model, includeUsage bool) (provider.Stream, error) {
	es := out.GetStream()
	if es == nil {
		return nil, &provider.ProviderError{
			StatusCode: http.StatusBadGateway,
			Message:    "bedrock: ConverseStream returned no event stream",
		}
	}
	s := &chatStream{
		ctx:             ctx,
		es:              es,
		events:          es.Events(),
		head:            oaichat.StreamHead(completionID(out.ResultMetadata), m.alias),
		includeUsage:    includeUsage,
		reasoningBlock:  -1,
		outputToolBlock: -1,
	}
	if err := s.readAhead(); err != nil {
		_ = s.Close()
		return nil, err
	}
	return s, nil
}

// readAhead holds the chunks up to the first one that is not the role
// chunk. Content is every other chunk: text, reasoning, a tool call or
// its arguments, the finish chunk or the usage chunk.
func (s *chatStream) readAhead() error {
	s.held = s.heldBuf[:0]
	for {
		c, err := s.next()
		if err != nil {
			if err == io.EOF {
				return nil
			}
			return err
		}
		s.held = append(s.held, c)
		if !s.role {
			return nil
		}
	}
}

// chatStream turns ConverseStream events into OpenAI chunks, which the
// oaichat chunk writers build.
type chatStream struct {
	ctx          context.Context
	es           *bedrockruntime.ConverseStreamEventStream
	events       <-chan types.ConverseStreamOutput
	head         []byte // from oaichat.StreamHead
	includeUsage bool
	role         bool      // the last chunk was the role chunk
	held         [][]byte  // chunks readAhead read, sent first
	heldBuf      [2][]byte // held's array: the role chunk and one more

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

// Next returns the next chunk, io.EOF at the end of the stream, or the
// stream's error. A done ctx closes the SDK stream.
func (s *chatStream) Next() ([]byte, error) {
	if len(s.held) > 0 && s.ctx.Err() == nil {
		c := s.held[0]
		s.held[0] = nil
		s.held = s.held[1:]
		return c, nil
	}
	return s.next()
}

func (s *chatStream) next() ([]byte, error) {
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
					return nil, streamError(err)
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

// streamErrorStatus is the HTTP status the API Reference gives each
// exception event of ConverseStreamOutput, by error code.
var streamErrorStatus = map[string]int{
	"InternalServerException":     http.StatusInternalServerError,
	"ModelStreamErrorException":   http.StatusFailedDependency,
	"ServiceUnavailableException": http.StatusServiceUnavailable,
	"ThrottlingException":         http.StatusTooManyRequests,
	"ValidationException":         http.StatusBadRequest,
}

// streamError is awsError with the status of a stream exception event,
// which carries no HTTP status of its own.
func streamError(err error) error {
	var ae interface{ ErrorCode() string }
	if errors.As(err, &ae) {
		if st, ok := streamErrorStatus[ae.ErrorCode()]; ok {
			return &provider.ProviderError{StatusCode: st, Message: err.Error()}
		}
	}
	return awsError(err)
}

// chunk translates one event; nil means the event sends nothing.
func (s *chatStream) chunk(ev types.ConverseStreamOutput) []byte {
	_, s.role = ev.(*types.ConverseStreamOutputMemberMessageStart)
	switch v := ev.(type) {
	case *types.ConverseStreamOutputMemberMessageStart:
		return oaichat.RoleChunk(s.head)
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
		return oaichat.ToolStartChunk(s.head, i, id, name)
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
		return oaichat.FinishChunk(s.head, oaichat.OutputToolFinish(finishReason(v.Value.StopReason), s.outputToolSeen, len(s.tools) > 0))
	case *types.ConverseStreamOutputMemberMetadata:
		if !s.includeUsage {
			return nil
		}
		return oaichat.UsageChunk(s.head, converseUsage(v.Value.Usage))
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
	n := s.reasoningCount - 1
	switch v := d.(type) {
	case *types.ReasoningContentBlockDeltaMemberText:
		return oaichat.ThinkingChunk(s.head, n, v.Value)
	case *types.ReasoningContentBlockDeltaMemberSignature:
		return oaichat.SignatureChunk(s.head, n, v.Value)
	case *types.ReasoningContentBlockDeltaMemberRedactedContent:
		return oaichat.RedactedThinkingChunk(s.head, n, v.Value)
	}
	return nil
}

func (s *chatStream) content(text string) []byte {
	return oaichat.ContentChunk(s.head, text)
}

func (s *chatStream) toolArgs(i int, frag string) []byte {
	return oaichat.ToolArgsChunk(s.head, i, frag)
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
