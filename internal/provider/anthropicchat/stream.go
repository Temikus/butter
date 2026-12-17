package anthropicchat

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"sync"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/oaichat"
)

// streamBufSize is the SSE read buffer, 4 KiB as in the other SSE
// readers: one is held per open stream, and most events are small deltas.
// A longer line (a signature, redacted thinking) reads into a buffer of
// its own.
const streamBufSize = 4 << 10

// NewStream turns an Anthropic Messages SSE body into OpenAI chunks for
// alias model. includeUsage adds the final usage chunk. The stream owns
// body and closes it, also as soon as ctx is done.
func NewStream(ctx context.Context, body io.ReadCloser, model string, includeUsage bool) provider.Stream {
	return newChatStream(ctx, body, model, includeUsage)
}

// OpenStream is NewStream, but it first reads up to the first chunk with
// content. An error before any content is its error, so the engine can
// fail over before the transport sends a 200. On an error the body is
// closed. The chunks read are the stream's first chunks.
func OpenStream(ctx context.Context, body io.ReadCloser, model string, includeUsage bool) (provider.Stream, error) {
	s := newChatStream(ctx, body, model, includeUsage)
	if err := s.readAhead(); err != nil {
		_ = s.Close()
		return nil, err
	}
	return s, nil
}

func newChatStream(ctx context.Context, body io.ReadCloser, model string, includeUsage bool) *chatStream {
	s := &chatStream{
		ctx:             ctx,
		body:            body,
		sse:             newSSEReader(body, streamBufSize),
		model:           model,
		includeUsage:    includeUsage,
		reasoningBlock:  -1,
		outputToolBlock: -1,
	}
	s.stopClose = context.AfterFunc(ctx, func() { _ = s.closeBody() })
	return s
}

// readAhead holds the chunks up to the first one that is not the role
// chunk. Content is every other chunk: text, reasoning, a tool call or
// its arguments, or the finish chunk.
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

// chatStream turns Anthropic stream events into OpenAI chunks, which the
// oaichat chunk writers build. Unknown events, deltas and block types send
// nothing: the Streaming page says new ones may be added.
type chatStream struct {
	ctx          context.Context
	body         io.ReadCloser
	stopClose    func() bool
	closeOnce    sync.Once // the body closes once: from ctx, Next or Close
	closeErr     error
	sse          *sseReader
	model        string
	head         []byte // from oaichat.StreamHead, made at message_start
	includeUsage bool
	ev           streamEvent // reused for every event
	role         bool        // the last chunk was the role chunk
	held         [][]byte    // chunks readAhead read, sent first
	heldBuf      [2][]byte   // held's array: the role chunk and one more

	usage      respUsage // cumulative: each message_delta replaces what it carries
	stopReason string
	pending    []byte // the usage chunk, sent after the finish chunk
	done       bool   // message_stop was read

	tools          []streamTool // in start order; the slice index is the OpenAI index
	reasoningBlock int          // content block of the current reasoning block, or -1
	reasoningCount int          // reasoning blocks so far

	// The output tool's input goes out as content, never as a tool call.
	outputToolBlock int  // content block of the current output tool, or -1
	outputToolArgs  bool // a fragment of that block was sent
	outputToolSeen  bool // an output tool block started
}

type streamTool struct {
	block   int  // Anthropic content block index
	hasArgs bool // an argument fragment was sent
}

// streamEvent is any stream event; Type says which fields apply. Only the
// fields of rare events are pointers, so a delta decodes with one
// allocation for its text.
type streamEvent struct {
	Type    respKind `json:"type"`
	Index   int      `json:"index"`
	Message *struct {
		ID    string     `json:"id"`
		Usage *respUsage `json:"usage"`
	} `json:"message"`
	ContentBlock streamBlock `json:"content_block"`
	Delta        streamDelta `json:"delta"`
	Usage        *respUsage  `json:"usage"`
	Error        *struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error"`
}

type streamBlock struct {
	Type     respKind `json:"type"`
	Text     string   `json:"text"`
	ID       string   `json:"id"`
	Name     string   `json:"name"`
	Thinking string   `json:"thinking"`
	Data     string   `json:"data"`
}

// streamDelta is a content block delta or, in message_delta, the message
// delta.
type streamDelta struct {
	Type        respKind `json:"type"`
	Text        string   `json:"text"`
	PartialJSON string   `json:"partial_json"`
	Thinking    string   `json:"thinking"`
	Signature   string   `json:"signature"`
	StopReason  string   `json:"stop_reason"`
}

// Next returns the next chunk, io.EOF after message_stop, or the stream's
// error. A body that ends before message_stop is an error, so the
// transport sends no [DONE].
func (s *chatStream) Next() ([]byte, error) {
	if len(s.held) > 0 {
		c := s.held[0]
		s.held[0] = nil
		s.held = s.held[1:]
		return c, nil
	}
	return s.next()
}

func (s *chatStream) next() ([]byte, error) {
	for {
		if c := s.pending; c != nil {
			s.pending = nil
			return c, nil
		}
		if s.done {
			return nil, io.EOF
		}
		if err := s.ctx.Err(); err != nil {
			_ = s.Close()
			return nil, err
		}
		name, data, err := s.sse.next()
		if err != nil {
			if cerr := s.ctx.Err(); cerr != nil {
				_ = s.Close()
				return nil, cerr
			}
			return nil, streamReadError(err)
		}
		c, err := s.event(name, data)
		if c != nil || err != nil {
			return c, err
		}
	}
}

func (s *chatStream) Close() error {
	s.stopClose()
	return s.closeBody()
}

func (s *chatStream) closeBody() error {
	s.closeOnce.Do(func() { s.closeErr = s.body.Close() })
	return s.closeErr
}

func streamReadError(err error) error {
	msg := "reading the stream: " + err.Error()
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		msg = "stream ended before message_stop"
	}
	return &provider.ProviderError{StatusCode: http.StatusBadGateway, Message: msg}
}

// event translates one event; a nil chunk and error mean it sends nothing.
func (s *chatStream) event(name, data []byte) ([]byte, error) {
	s.ev = streamEvent{}
	if err := json.Unmarshal(data, &s.ev); err != nil {
		if streamUnknown(name, data, err) {
			return nil, nil
		}
		return nil, &provider.ProviderError{
			StatusCode: http.StatusBadGateway,
			Message:    "stream event does not parse: " + err.Error(),
		}
	}
	ev := &s.ev
	kind := ev.Type
	if kind == respKindUnknown {
		kind = respKindOf(name)
	}
	s.role = kind == respKindMessageStart
	switch kind {
	case respKindMessageStart:
		return s.messageStart(ev), nil
	case respKindContentBlockStart:
		return s.blockStart(ev.Index, &ev.ContentBlock), nil
	case respKindContentBlockDelta:
		return s.delta(ev.Index, &ev.Delta), nil
	case respKindContentBlockStop:
		return s.blockStop(ev.Index), nil
	case respKindMessageDelta:
		if ev.Delta.StopReason != "" {
			s.stopReason = ev.Delta.StopReason
		}
		if ev.Usage != nil {
			s.usage.merge(ev.Usage)
		}
		return nil, nil
	case respKindMessageStop:
		return s.messageStop(), nil
	case respKindError:
		return nil, streamErrorEvent(ev)
	}
	return nil, nil
}

// messageStart sends the role chunk; a second message_start sends nothing.
func (s *chatStream) messageStart(ev *streamEvent) []byte {
	if s.head != nil {
		return nil
	}
	var id string
	if ev.Message != nil {
		id = ev.Message.ID
		if ev.Message.Usage != nil {
			s.usage.merge(ev.Message.Usage)
		}
	}
	s.head = oaichat.StreamHead(respCompletionID(id), s.model)
	return oaichat.RoleChunk(s.head)
}

// messageStop sends the finish chunk and queues the usage chunk, from the
// last stop_reason and counts.
func (s *chatStream) messageStop() []byte {
	s.done = true
	head := s.headOrNew()
	if s.includeUsage {
		s.pending = oaichat.UsageChunk(head, s.usage.usage())
	}
	reason := oaichat.OutputToolFinish(respFinish(s.stopReason), s.outputToolSeen, len(s.tools) > 0)
	return oaichat.FinishChunk(head, reason)
}

// streamUnknown reports whether an event that failed to decode is one
// butter does not translate: an unknown event, or a content_block_start or
// content_block_delta of an unknown type. Those send nothing; a known one
// that does not decode is an error. It runs only after a failed decode.
func streamUnknown(name, data []byte, err error) bool {
	var p struct {
		Type         respKind `json:"type"`
		ContentBlock *struct {
			Type respKind `json:"type"`
		} `json:"content_block"`
		Delta *struct {
			Type respKind `json:"type"`
		} `json:"delta"`
	}
	var se *json.SyntaxError
	probed := !errors.As(err, &se) && json.Unmarshal(data, &p) == nil
	kind := p.Type // a type error leaves the type decoded
	if kind == respKindUnknown {
		kind = respKindOf(name)
	}
	switch {
	case kind == respKindUnknown:
		return true
	case !probed:
		// The data, its block or its delta is not an object.
		return false
	case kind == respKindContentBlockStart:
		return p.ContentBlock != nil && p.ContentBlock.Type == respKindUnknown
	case kind == respKindContentBlockDelta:
		return p.Delta != nil && p.Delta.Type == respKindUnknown
	}
	return false
}

// headOrNew returns the chunk head; a stream with no message_start gets
// one with a made-up ID.
func (s *chatStream) headOrNew() []byte {
	if s.head == nil {
		s.head = oaichat.StreamHead(respCompletionID(""), s.model)
	}
	return s.head
}

func (s *chatStream) blockStart(block int, cb *streamBlock) []byte {
	switch cb.Type {
	case respKindText:
		if cb.Text == "" {
			return nil
		}
		return oaichat.ContentChunk(s.headOrNew(), cb.Text)
	case respKindToolUse:
		if cb.Name == oaichat.OutputToolName {
			s.outputToolBlock, s.outputToolArgs, s.outputToolSeen = block, false, true
			return nil
		}
		i := len(s.tools)
		s.tools = append(s.tools, streamTool{block: block})
		return oaichat.ToolStartChunk(s.headOrNew(), i, cb.ID, cb.Name)
	case respKindThinking:
		n := s.reasoningIndex(block)
		if cb.Thinking == "" {
			return nil
		}
		return oaichat.ThinkingChunk(s.headOrNew(), n, cb.Thinking)
	case respKindRedactedThinking:
		// It arrives whole, with no delta.
		return oaichat.RedactedThinkingTextChunk(s.headOrNew(), s.reasoningIndex(block), cb.Data)
	}
	return nil
}

func (s *chatStream) delta(block int, d *streamDelta) []byte {
	switch d.Type {
	case respKindTextDelta:
		if d.Text == "" {
			return nil
		}
		return oaichat.ContentChunk(s.headOrNew(), d.Text)
	case respKindInputJSONDelta:
		frag := d.PartialJSON
		if frag != "" && block == s.outputToolBlock {
			s.outputToolArgs = true
			return oaichat.ContentChunk(s.headOrNew(), frag)
		}
		i := s.tool(block)
		if frag == "" || i < 0 {
			return nil
		}
		s.tools[i].hasArgs = true
		return oaichat.ToolArgsChunk(s.headOrNew(), i, frag)
	case respKindThinkingDelta:
		// An empty fragment (display "omitted") still goes out, as on Bedrock.
		return oaichat.ThinkingChunk(s.headOrNew(), s.reasoningIndex(block), d.Thinking)
	case respKindSignatureDelta:
		return oaichat.SignatureChunk(s.headOrNew(), s.reasoningIndex(block), d.Signature)
	}
	return nil
}

func (s *chatStream) blockStop(block int) []byte {
	if block == s.outputToolBlock {
		if s.outputToolArgs {
			return nil
		}
		s.outputToolArgs = true
		return oaichat.ContentChunk(s.headOrNew(), "{}")
	}
	i := s.tool(block)
	if i < 0 || s.tools[i].hasArgs {
		return nil
	}
	// A call with no input still sends "{}": clients parse arguments as JSON.
	s.tools[i].hasArgs = true
	return oaichat.ToolArgsChunk(s.headOrNew(), i, "{}")
}

// reasoningIndex returns the OpenAI index of the reasoning block in a
// content block; it counts reasoning blocks from 0.
func (s *chatStream) reasoningIndex(block int) int {
	if block != s.reasoningBlock {
		s.reasoningBlock = block
		s.reasoningCount++
	}
	return s.reasoningCount - 1
}

// tool returns the OpenAI index of the tool call in a content block, or -1.
func (s *chatStream) tool(block int) int {
	for i := range s.tools {
		if s.tools[i].block == block {
			return i
		}
	}
	return -1
}

// streamErrorStatus maps an Anthropic error type to its HTTP status, from
// Anthropic's "Claude API errors" page. An unknown type is a 502.
var streamErrorStatus = map[string]int{
	"invalid_request_error": http.StatusBadRequest,
	"authentication_error":  http.StatusUnauthorized,
	"billing_error":         http.StatusPaymentRequired,
	"permission_error":      http.StatusForbidden,
	"not_found_error":       http.StatusNotFound,
	"conflict_error":        http.StatusConflict,
	"request_too_large":     http.StatusRequestEntityTooLarge,
	"rate_limit_error":      http.StatusTooManyRequests,
	"api_error":             http.StatusInternalServerError,
	"timeout_error":         http.StatusGatewayTimeout,
	"overloaded_error":      529,
}

func streamErrorEvent(ev *streamEvent) error {
	pe := &provider.ProviderError{StatusCode: http.StatusBadGateway, Message: "upstream sent an error event"}
	if ev.Error != nil {
		if st, ok := streamErrorStatus[ev.Error.Type]; ok {
			pe.StatusCode = st
		}
		if ev.Error.Message != "" {
			pe.Message = ev.Error.Message
		}
	}
	return pe
}
