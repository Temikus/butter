package bedrock

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
	"github.com/temikus/butter/internal/provider/oaichat"
)

// Fixtures in testdata/stream-* follow the Bedrock API Reference:
// ConverseStream "Response Syntax", ContentBlockStartEvent,
// ContentBlockDeltaEvent, ContentBlockDelta, ReasoningContentBlockDelta,
// ToolUseBlockStart, ToolUseBlockDelta and ConverseStreamMetadataEvent.
// Not confirmed there: that a reasoning signature comes as its own delta
// after the block's text, that redacted reasoning is a block of its own,
// and that a tool call with no input sends no toolUse delta. Only a live
// Bedrock call can confirm them.

// loadEvents reads a stream fixture: a JSON array of {type, payload}.
func loadEvents(t testing.TB, name string) []bedrocktest.StreamEvent {
	t.Helper()
	var raw []struct {
		Type    string          `json:"type"`
		Payload json.RawMessage `json:"payload"`
	}
	if err := json.Unmarshal([]byte(readFixture(t, name)), &raw); err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	evs := make([]bedrocktest.StreamEvent, len(raw))
	for i, r := range raw {
		evs[i] = bedrocktest.Event(r.Type, string(r.Payload))
	}
	return evs
}

// openStream sends events through the mock and the real SDK client and
// wraps the result with newConverseStream.
func openStream(t testing.TB, ctx context.Context, includeUsage bool, events ...bedrocktest.StreamEvent) provider.Stream {
	t.Helper()
	st, err := openStreamReply(t, ctx, includeUsage, bedrocktest.Stream(events...))
	if err != nil {
		t.Fatalf("newConverseStream: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })
	return st
}

// openStreamReply is openStream for any reply; it returns
// newConverseStream's result.
func openStreamReply(t testing.TB, ctx context.Context, includeUsage bool, rep bedrocktest.Reply) (provider.Stream, error) {
	t.Helper()
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply { return rep })
	p, err := NewFromConfig(Config{AWS: s.AWSConfig("us-east-1"), Models: map[string]ModelConfig{
		"claude": {ID: "us.anthropic.claude-sonnet-5-5"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	m, err := p.resolveModel("claude")
	if err != nil {
		t.Fatal(err)
	}
	out, err := converseStream(ctx, m, testRequest)
	if err != nil {
		t.Fatalf("converseStream: %v", err)
	}
	return newConverseStream(ctx, out, m, includeUsage)
}

func TestNewConverseStreamNoEventStream(t *testing.T) {
	st, err := newConverseStream(context.Background(), &bedrockruntime.ConverseStreamOutput{}, testModel(t, claudeID), false)
	var pe *provider.ProviderError
	if st != nil || !errors.As(err, &pe) || pe.StatusCode != http.StatusBadGateway {
		t.Fatalf("newConverseStream = %v, %v; want nil, 502", st, err)
	}
}

// readStream calls Next until it fails and returns the chunks and the
// final error.
func readStream(t *testing.T, st provider.Stream) ([][]byte, error) {
	t.Helper()
	var chunks [][]byte
	for range 100 {
		c, err := st.Next()
		if err != nil {
			return chunks, err
		}
		chunks = append(chunks, c)
	}
	t.Fatal("stream did not end")
	return nil, nil
}

// checkChunks compares each chunk, without the fields every chunk shares,
// to want. It also checks those shared fields.
func checkChunks(t *testing.T, chunks [][]byte, want ...string) {
	t.Helper()
	var id string
	var created float64
	for i, c := range chunks {
		payload, ok := bytes.CutPrefix(c, []byte("data: "))
		if !ok {
			t.Fatalf("chunk %d has no data prefix: %q", i, c)
		}
		var m map[string]any
		if err := json.Unmarshal(payload, &m); err != nil {
			t.Fatalf("chunk %d: %v: %s", i, err, payload)
		}
		if m["object"] != "chat.completion.chunk" || m["model"] != "claude" {
			t.Errorf("chunk %d: object %v, model %v", i, m["object"], m["model"])
		}
		cid, _ := m["id"].(string)
		cc, _ := m["created"].(float64)
		if i == 0 {
			id, created = cid, cc
			if !strings.HasPrefix(id, "chatcmpl-") || created <= 0 {
				t.Errorf("chunk 0: id %q, created %v", id, created)
			}
		} else if cid != id || cc != created {
			t.Errorf("chunk %d: id %q created %v, want %q %v", i, cid, cc, id, created)
		}
		for _, k := range []string{"id", "object", "created", "model"} {
			delete(m, k)
		}
		rest, _ := json.Marshal(m)
		if i < len(want) {
			jsonEqual(t, "chunk "+strconv.Itoa(i), rest, want[i])
		} else {
			t.Errorf("extra chunk %d: %s", i, rest)
		}
	}
	if len(chunks) < len(want) {
		t.Errorf("got %d chunks, want %d", len(chunks), len(want))
	}
}

const roleChunk = `{"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}`

func delta(d string) string {
	return `{"choices":[{"index":0,"delta":` + d + `,"finish_reason":null}]}`
}

func finish(reason string) string {
	return `{"choices":[{"index":0,"delta":{},"finish_reason":"` + reason + `"}]}`
}

func TestConverseStreamText(t *testing.T) {
	st := openStream(t, context.Background(), true, loadEvents(t, "stream-text.json")...)
	chunks, err := readStream(t, st)
	if err != io.EOF {
		t.Fatalf("end = %v, want io.EOF", err)
	}
	checkChunks(t, chunks,
		roleChunk,
		delta(`{"content":"Hello, \"wor"}`),
		delta(`{"content":"ld\".\n"}`),
		finish("stop"),
		`{"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}}`,
	)
}

func TestConverseStreamNoUsageChunk(t *testing.T) {
	st := openStream(t, context.Background(), false, loadEvents(t, "stream-text.json")...)
	chunks, err := readStream(t, st)
	if err != io.EOF {
		t.Fatalf("end = %v, want io.EOF", err)
	}
	checkChunks(t, chunks, roleChunk, delta(`{"content":"Hello, \"wor"}`), delta(`{"content":"ld\".\n"}`), finish("stop"))
}

func TestConverseStreamToolUse(t *testing.T) {
	st := openStream(t, context.Background(), false, loadEvents(t, "stream-tool-use.json")...)
	chunks, err := readStream(t, st)
	if err != io.EOF {
		t.Fatalf("end = %v, want io.EOF", err)
	}
	checkChunks(t, chunks,
		roleChunk,
		delta(`{"content":"Let me check."}`),
		delta(`{"tool_calls":[{"index":0,"id":"tooluse_1","type":"function","function":{"name":"get_weather","arguments":""}}]}`),
		delta(`{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":"}}]}`),
		delta(`{"tool_calls":[{"index":0,"function":{"arguments":"\"Paris\"}"}}]}`),
		delta(`{"tool_calls":[{"index":1,"id":"tooluse_2","type":"function","function":{"name":"get_time","arguments":""}}]}`),
		// No input: the block stop sends "{}".
		delta(`{"tool_calls":[{"index":1,"function":{"arguments":"{}"}}]}`),
		finish("tool_calls"),
	)
}

// Argument fragments go out as Bedrock sent them: a number past float64
// precision is kept.
func TestConverseStreamToolArgumentsExact(t *testing.T) {
	st := openStream(t, context.Background(), false,
		bedrocktest.Event("messageStart", `{"role":"assistant"}`),
		bedrocktest.Event("contentBlockStart", `{"contentBlockIndex":0,"start":{"toolUse":{"toolUseId":"t1","name":"lookup"}}}`),
		bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"toolUse":{"input":"{\"id\":12345678901234567890}"}}}`),
		bedrocktest.Event("contentBlockStop", `{"contentBlockIndex":0}`),
		bedrocktest.Event("messageStop", `{"stopReason":"tool_use"}`))
	chunks, err := readStream(t, st)
	if err != io.EOF {
		t.Fatalf("end = %v, want io.EOF", err)
	}
	checkChunks(t, chunks,
		roleChunk,
		delta(`{"tool_calls":[{"index":0,"id":"t1","type":"function","function":{"name":"lookup","arguments":""}}]}`),
		delta(`{"tool_calls":[{"index":0,"function":{"arguments":"{\"id\":12345678901234567890}"}}]}`),
		finish("tool_calls"),
	)
}

// The output tool's input fragments go out as content, as they arrive; no
// tool-call chunk names it. With no other tool call the finish is stop.
func TestConverseStreamOutputTool(t *testing.T) {
	st := openStream(t, context.Background(), true, loadEvents(t, "stream-output-tool.json")...)
	chunks, err := readStream(t, st)
	if err != io.EOF {
		t.Fatalf("end = %v, want io.EOF", err)
	}
	checkChunks(t, chunks,
		roleChunk,
		delta(`{"content":"Here is the record."}`),
		delta(`{"content":"{\"name\":\"Ada\","}`),
		delta(`{"content":"\"id\":12345678901234567890,\"tags\":[\"math\"]}"}`),
		finish("stop"),
		`{"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":20,"total_tokens":70}}`,
	)
}

// A client tool call after the output tool keeps OpenAI index 0 and the
// tool_calls finish reason.
func TestConverseStreamOutputToolWithClientTool(t *testing.T) {
	st := openStream(t, context.Background(), false, loadEvents(t, "stream-output-tool-client-tool.json")...)
	chunks, err := readStream(t, st)
	if err != io.EOF {
		t.Fatalf("end = %v, want io.EOF", err)
	}
	checkChunks(t, chunks,
		roleChunk,
		delta(`{"content":"{\"city\":\"Paris\"}"}`),
		delta(`{"tool_calls":[{"index":0,"id":"tooluse_w","type":"function","function":{"name":"get_weather","arguments":""}}]}`),
		delta(`{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":\"Paris\"}"}}]}`),
		finish("tool_calls"),
	)
}

// An output tool with no input sends "{}" as content at its block stop.
func TestConverseStreamOutputToolNoInput(t *testing.T) {
	st := openStream(t, context.Background(), false,
		bedrocktest.Event("messageStart", `{"role":"assistant"}`),
		bedrocktest.Event("contentBlockStart", `{"contentBlockIndex":0,"start":{"toolUse":{"toolUseId":"t1","name":"`+outputToolName+`"}}}`),
		bedrocktest.Event("contentBlockStop", `{"contentBlockIndex":0}`),
		bedrocktest.Event("messageStop", `{"stopReason":"tool_use"}`))
	chunks, err := readStream(t, st)
	if err != io.EOF {
		t.Fatalf("end = %v, want io.EOF", err)
	}
	checkChunks(t, chunks, roleChunk, delta(`{"content":"{}"}`), finish("stop"))
}

func TestConverseStreamReasoning(t *testing.T) {
	st := openStream(t, context.Background(), true, loadEvents(t, "stream-reasoning.json")...)
	chunks, err := readStream(t, st)
	if err != io.EOF {
		t.Fatalf("end = %v, want io.EOF", err)
	}
	checkChunks(t, chunks,
		roleChunk,
		delta(`{"reasoning_content":"First, ","thinking_blocks":[{"type":"thinking","index":0,"thinking":"First, "}]}`),
		delta(`{"reasoning_content":"add.","thinking_blocks":[{"type":"thinking","index":0,"thinking":"add."}]}`),
		delta(`{"reasoning_content":"","thinking_blocks":[{"type":"thinking","index":0,"thinking":"","signature":"sig-one"}]}`),
		delta(`{"reasoning_content":"","thinking_blocks":[{"type":"redacted_thinking","index":1,"data":"c2VjcmV0"}]}`),
		delta(`{"content":"4"}`),
		finish("stop"),
		`{"choices":[],"usage":{"prompt_tokens":3526,"completion_tokens":253,"total_tokens":3779,`+
			`"prompt_tokens_details":{"cached_tokens":1898},"cache_read_input_tokens":1898,"cache_creation_input_tokens":1600}}`,
	)
}

func TestConverseStreamFinishReasons(t *testing.T) {
	for stop, want := range map[string]string{"max_tokens": "length", "guardrail_intervened": "content_filter"} {
		st := openStream(t, context.Background(), false,
			bedrocktest.Event("messageStart", `{"role":"assistant"}`),
			bedrocktest.Event("messageStop", `{"stopReason":"`+stop+`"}`))
		chunks, err := readStream(t, st)
		if err != io.EOF {
			t.Fatalf("%s: end = %v", stop, err)
		}
		checkChunks(t, chunks, roleChunk, finish(want))
	}
}

// A mid-stream exception ends Next with an error, not io.EOF, so the
// transport sends no [DONE].
func TestConverseStreamMidStreamError(t *testing.T) {
	st := openStream(t, context.Background(), true,
		bedrocktest.Event("messageStart", `{"role":"assistant"}`),
		bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"text":"par"}}`),
		bedrocktest.Exception("throttlingException", "slow down"),
	)
	chunks, err := readStream(t, st)
	checkChunks(t, chunks, roleChunk, delta(`{"content":"par"}`))
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusTooManyRequests || !strings.Contains(pe.Message, "slow down") {
		t.Fatalf("end = %v, want ProviderError 429 with the upstream message", err)
	}
}

// An exception before any content is newConverseStream's error, with the
// status the API Reference gives it (ConverseStreamOutput), so the engine
// can fail over.
func TestConverseStreamErrorBeforeContent(t *testing.T) {
	start := bedrocktest.Event("messageStart", `{"role":"assistant"}`)
	for typ, status := range map[string]int{
		"throttlingException":         http.StatusTooManyRequests,
		"modelStreamErrorException":   http.StatusFailedDependency,
		"internalServerException":     http.StatusInternalServerError,
		"serviceUnavailableException": http.StatusServiceUnavailable,
		"validationException":         http.StatusBadRequest,
	} {
		for name, events := range map[string][]bedrocktest.StreamEvent{
			"first":              {bedrocktest.Exception(typ, "no luck")},
			"after messageStart": {start, bedrocktest.Exception(typ, "no luck")},
			"after empty text": {start, bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"text":""}}`),
				bedrocktest.Exception(typ, "no luck")},
		} {
			st, err := openStreamReply(t, context.Background(), true, bedrocktest.Stream(events...))
			var pe *provider.ProviderError
			if st != nil || !errors.As(err, &pe) || pe.StatusCode != status || !strings.Contains(pe.Message, "no luck") {
				t.Errorf("%s %s: newConverseStream = %v, %v; want nil, ProviderError %d", typ, name, st, err, status)
			}
		}
	}
}

// A stream that ends before any content still gives its role chunk and
// io.EOF, as before.
func TestConverseStreamEndsBeforeContent(t *testing.T) {
	st := openStream(t, context.Background(), true, bedrocktest.Event("messageStart", `{"role":"assistant"}`))
	chunks, err := readStream(t, st)
	if err != io.EOF {
		t.Fatalf("end = %v, want io.EOF", err)
	}
	checkChunks(t, chunks, roleChunk)
}

// A done context while newConverseStream reads ahead closes the SDK
// stream and returns the context error.
func TestConverseStreamDoneContextBeforeContent(t *testing.T) {
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		rep := bedrocktest.Stream(bedrocktest.Event("messageStart", `{"role":"assistant"}`))
		rep.Stall = true
		return rep
	})
	p, err := NewFromConfig(Config{AWS: s.AWSConfig("us-east-1"), Models: map[string]ModelConfig{
		"claude": {ID: "us.anthropic.claude-sonnet-5-5"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	m, err := p.resolveModel("claude")
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	out, err := converseStream(ctx, m, testRequest)
	if err != nil {
		t.Fatalf("converseStream: %v", err)
	}
	cancel()
	st, err := newConverseStream(ctx, out, m, false)
	if st != nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("newConverseStream = %v, %v; want nil, context.Canceled", st, err)
	}
	closed := make(chan struct{})
	go func() {
		for range out.GetStream().Events() {
		}
		close(closed)
	}()
	select {
	case <-closed:
	case <-time.After(5 * time.Second):
		t.Fatal("SDK event channel still open")
	}
}

// A client disconnect ends Next with the context error and closes the
// SDK stream, whose event channel then closes.
func TestConverseStreamClientDisconnect(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	st := openStream(t, ctx, false, loadEvents(t, "stream-text.json")...)
	if _, err := st.Next(); err != nil {
		t.Fatalf("first Next: %v", err)
	}
	cancel()
	if _, err := st.Next(); !errors.Is(err, context.Canceled) {
		t.Fatalf("Next after cancel = %v, want context.Canceled", err)
	}
	closed := make(chan struct{})
	go func() {
		for range st.(*chatStream).events {
		}
		close(closed)
	}()
	select {
	case <-closed:
	case <-time.After(5 * time.Second):
		t.Fatal("SDK event channel still open after the client went away")
	}
}

// BenchmarkConverseStreamChunk prices one event's translation, without the
// SDK's decoding: each chunk must be one allocation and no json.Marshal.
func BenchmarkConverseStreamChunk(b *testing.B) {
	frag := "The quick brown fox jumps over the lazy dog, twice."
	idx := aws.Int32(0)
	events := map[string]types.ConverseStreamOutput{
		"content": &types.ConverseStreamOutputMemberContentBlockDelta{Value: types.ContentBlockDeltaEvent{
			ContentBlockIndex: idx, Delta: &types.ContentBlockDeltaMemberText{Value: frag},
		}},
		"reasoning": &types.ConverseStreamOutputMemberContentBlockDelta{Value: types.ContentBlockDeltaEvent{
			ContentBlockIndex: idx, Delta: &types.ContentBlockDeltaMemberReasoningContent{
				Value: &types.ReasoningContentBlockDeltaMemberText{Value: frag},
			},
		}},
		"tool_args": &types.ConverseStreamOutputMemberContentBlockDelta{Value: types.ContentBlockDeltaEvent{
			ContentBlockIndex: idx, Delta: &types.ContentBlockDeltaMemberToolUse{
				Value: types.ToolUseBlockDelta{Input: aws.String(`{"city":"Paris","days":2}`)},
			},
		}},
	}
	events["output_tool"] = events["tool_args"]
	for _, name := range []string{"content", "reasoning", "tool_args", "output_tool"} {
		b.Run(name, func(b *testing.B) {
			s := &chatStream{head: oaichat.StreamHead("chatcmpl-0123456789", "claude"), reasoningBlock: -1, outputToolBlock: -1}
			if name == "output_tool" {
				s.outputToolBlock = 0
			} else {
				s.tools = []streamTool{{block: 0}}
			}
			ev := events[name]
			b.ReportAllocs()
			for b.Loop() {
				if s.chunk(ev) == nil {
					b.Fatal("no chunk")
				}
			}
		})
	}
}
