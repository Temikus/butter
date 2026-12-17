package anthropicchat

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/oaichat"
)

// Fixtures in testdata/stream-* follow Anthropic's Streaming page: its
// "Event types" flow and its basic, tool use and extended thinking
// streams. The redacted_thinking block is from the Extended thinking page.
// stream-thinking-tool.sse is composed from the thinking and tool streams:
// no page shows both in one stream. Nothing here was recorded on Vertex.

// streamBody is an SSE body that counts Close calls.
type streamBody struct {
	io.Reader
	closes atomic.Int32
}

func (b *streamBody) Close() error {
	b.closes.Add(1)
	return nil
}

func streamOpen(t testing.TB, ctx context.Context, sse string, includeUsage bool) (provider.Stream, *streamBody) {
	t.Helper()
	body := &streamBody{Reader: strings.NewReader(sse)}
	st := NewStream(ctx, body, "claude", includeUsage)
	t.Cleanup(func() { _ = st.Close() })
	return st, body
}

// streamReadAll reads chunks until an error, with created set to 0. Each
// chunk must be a "data: " line holding JSON.
func streamReadAll(t *testing.T, st provider.Stream) ([]string, error) {
	t.Helper()
	var chunks []string
	for range 1000 {
		c, err := st.Next()
		if err != nil {
			return chunks, err
		}
		s, ok := strings.CutPrefix(string(c), "data: ")
		if !ok || !json.Valid([]byte(s)) {
			t.Fatalf("chunk is not a JSON data line: %s", c)
		}
		chunks = append(chunks, respCreated.ReplaceAllString(s, `"created":0`))
	}
	t.Fatal("stream does not end")
	return nil, nil
}

func streamRun(t *testing.T, sse string, includeUsage bool) []string {
	t.Helper()
	st, _ := streamOpen(t, context.Background(), sse, includeUsage)
	chunks, err := streamReadAll(t, st)
	if err != io.EOF {
		t.Fatalf("end = %v, want io.EOF; chunks %q", err, chunks)
	}
	return chunks
}

const streamHead = `{"id":"chatcmpl-msg_test_01","object":"chat.completion.chunk","created":0,"model":"claude",`

func chunkChoice(delta, reason string) string {
	return streamHead + `"choices":[{"index":0,"delta":` + delta + `,"finish_reason":` + reason + `}]}`
}

func chunkDelta(delta string) string   { return chunkChoice(delta, "null") }
func chunkFinish(reason string) string { return chunkChoice(`{}`, `"`+reason+`"`) }
func chunkUsage(usage string) string   { return streamHead + `"choices":[],"usage":` + usage + `}` }
func chunkText(s string) string {
	b, _ := json.Marshal(s)
	return chunkDelta(`{"content":` + string(b) + `}`)
}
func chunkToolStart(i, id, name string) string {
	return chunkDelta(`{"tool_calls":[{"index":` + i + `,"id":"` + id + `","type":"function","function":{"name":"` + name + `","arguments":""}}]}`)
}
func chunkToolArgs(i, frag string) string {
	b, _ := json.Marshal(frag)
	return chunkDelta(`{"tool_calls":[{"index":` + i + `,"function":{"arguments":` + string(b) + `}}]}`)
}
func chunkThinking(i, text string) string {
	b, _ := json.Marshal(text)
	return chunkDelta(`{"reasoning_content":` + string(b) + `,"thinking_blocks":[{"type":"thinking","index":` + i + `,"thinking":` + string(b) + `}]}`)
}
func chunkSignature(i, sig string) string {
	return chunkDelta(`{"reasoning_content":"","thinking_blocks":[{"type":"thinking","index":` + i + `,"thinking":"","signature":"` + sig + `"}]}`)
}
func chunkRedacted(i, data string) string {
	return chunkDelta(`{"reasoning_content":"","thinking_blocks":[{"type":"redacted_thinking","index":` + i + `,"data":"` + data + `"}]}`)
}

var chunkRole = chunkDelta(`{"role":"assistant","content":""}`)

func streamCheck(t *testing.T, got []string, want ...string) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("got %d chunks:\n  %s\nwant %d:\n  %s", len(got), strings.Join(got, "\n  "), len(want), strings.Join(want, "\n  "))
	}
	for i := range got {
		if got[i] != want[i] {
			t.Errorf("chunk %d:\n  got  %s\n  want %s", i, got[i], want[i])
		}
	}
}

// Event builders for inline streams.
func sseEv(typ, data string) string { return "event: " + typ + "\ndata: " + data + "\n\n" }
func sseStart(usage string) string {
	m := `{"id":"msg_test_01","type":"message","role":"assistant","content":[],"model":"claude-sonnet-4-6","stop_reason":null,"stop_sequence":null`
	if usage != "" {
		m += `,"usage":` + usage
	}
	return sseEv("message_start", `{"type":"message_start","message":`+m+`}}`)
}
func sseBlockStart(i, block string) string {
	return sseEv("content_block_start", `{"type":"content_block_start","index":`+i+`,"content_block":`+block+`}`)
}
func sseBlockDelta(i, delta string) string {
	return sseEv("content_block_delta", `{"type":"content_block_delta","index":`+i+`,"delta":`+delta+`}`)
}
func sseBlockStop(i string) string {
	return sseEv("content_block_stop", `{"type":"content_block_stop","index":`+i+`}`)
}
func sseMsgDelta(stop, usage string) string {
	d := `{"type":"message_delta","delta":{"stop_reason":` + stop + `,"stop_sequence":null}`
	if usage != "" {
		d += `,"usage":` + usage
	}
	return sseEv("message_delta", d+"}")
}

var sseStop = sseEv("message_stop", `{"type":"message_stop"}`)

func TestStreamText(t *testing.T) {
	streamCheck(t, streamRun(t, string(respFixture(t, "stream-text.sse")), true),
		chunkRole, chunkText(`Hello, "wor`), chunkText("ld\".\n"), chunkFinish("stop"),
		chunkUsage(`{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}`))
}

func TestStreamNoUsageChunk(t *testing.T) {
	streamCheck(t, streamRun(t, string(respFixture(t, "stream-text.sse")), false),
		chunkRole, chunkText(`Hello, "wor`), chunkText("ld\".\n"), chunkFinish("stop"))
}

// Two tool calls: the first input_json_delta is empty and sends nothing;
// a call with no input sends "{}".
func TestStreamToolUse(t *testing.T) {
	streamCheck(t, streamRun(t, string(respFixture(t, "stream-tool.sse")), true),
		chunkRole, chunkText("Let me check."),
		chunkToolStart("0", "toolu_test_01", "get_weather"), chunkToolArgs("0", `{"city":`), chunkToolArgs("0", `"Paris"}`),
		chunkToolStart("1", "toolu_test_02", "get_time"), chunkToolArgs("1", "{}"),
		chunkFinish("tool_calls"),
		chunkUsage(`{"prompt_tokens":40,"completion_tokens":30,"total_tokens":70}`))
}

// The signature comes just before content_block_stop; redacted thinking
// arrives whole in content_block_start; message_start has no usage and
// message_delta carries all of it.
func TestStreamThinking(t *testing.T) {
	streamCheck(t, streamRun(t, string(respFixture(t, "stream-thinking.sse")), true),
		chunkRole, chunkThinking("0", "First, "), chunkThinking("0", "add."), chunkSignature("0", "sig-test-1"),
		chunkRedacted("1", "c2VjcmV0"), chunkText("4"), chunkFinish("stop"),
		chunkUsage(`{"prompt_tokens":3526,"completion_tokens":253,"total_tokens":3779,"prompt_tokens_details":{"cached_tokens":1898},`+
			`"cache_read_input_tokens":1898,"cache_creation_input_tokens":1600}`))
}

func TestStreamThinkingAndTool(t *testing.T) {
	streamCheck(t, streamRun(t, string(respFixture(t, "stream-thinking-tool.sse")), true),
		chunkRole, chunkThinking("0", "Need the weather."), chunkSignature("0", "sig-test-1"), chunkText("Checking."),
		chunkToolStart("0", "toolu_test_01", "get_weather"), chunkToolArgs("0", `{"city":"Paris"}`),
		chunkFinish("tool_calls"),
		chunkUsage(`{"prompt_tokens":2078,"completion_tokens":80,"total_tokens":2158,"prompt_tokens_details":{"cached_tokens":2048},`+
			`"cache_read_input_tokens":2048,"cache_creation_input_tokens":0}`))
}

func TestStreamOutputTool(t *testing.T) {
	streamCheck(t, streamRun(t, string(respFixture(t, "stream-output-tool.sse")), false),
		chunkRole, chunkText("Here is the record."), chunkText(`{"name":"Ada",`), chunkText(`"id":12345678901234567890,"tags":["math"]}`),
		chunkFinish("stop"))
}

func TestStreamOutputToolWithClientTool(t *testing.T) {
	streamCheck(t, streamRun(t, string(respFixture(t, "stream-output-tool-client-tool.sse")), false),
		chunkRole, chunkText(`{"city":"Paris"}`),
		chunkToolStart("0", "toolu_test_w", "get_weather"), chunkToolArgs("0", `{"city":"Paris"}`),
		chunkFinish("tool_calls"))
}

func TestStreamOutputToolNoInput(t *testing.T) {
	streamCheck(t, streamRun(t, sseStart(`{"input_tokens":1,"output_tokens":1}`)+
		sseBlockStart("0", `{"type":"tool_use","id":"o","name":"butter_structured_output","input":{}}`)+
		sseBlockDelta("0", `{"type":"input_json_delta","partial_json":""}`)+sseBlockStop("0")+
		sseMsgDelta(`"tool_use"`, `{"output_tokens":2}`)+sseStop, false),
		chunkRole, chunkText("{}"), chunkFinish("stop"))
}

func TestStreamFinishReasons(t *testing.T) {
	for stop, want := range map[string]string{
		`"end_turn"`: "stop", `"stop_sequence"`: "stop", `"pause_turn"`: "stop", `"max_tokens"`: "length",
		`"model_context_window_exceeded"`: "length", `"tool_use"`: "tool_calls", `"refusal"`: "content_filter",
		`"some_new_reason"`: "stop", `null`: "stop",
	} {
		chunks := streamRun(t, sseStart("")+sseMsgDelta(stop, "")+sseStop, false)
		if len(chunks) != 2 || chunks[1] != chunkFinish(want) {
			t.Errorf("%s: chunks = %q, want finish %q", stop, chunks, want)
		}
	}
}

// Counts are cumulative: a count in message_delta replaces the earlier
// one, and one it leaves out keeps its value. The last stop_reason wins.
func TestStreamUsage(t *testing.T) {
	for _, tc := range []struct {
		name, sse, finish, want string
	}{
		{"start and output-only delta",
			sseStart(`{"input_tokens":10,"cache_read_input_tokens":5,"output_tokens":1}`) + sseMsgDelta(`"end_turn"`, `{"output_tokens":7}`) + sseStop,
			"stop", `{"prompt_tokens":15,"completion_tokens":7,"total_tokens":22,"prompt_tokens_details":{"cached_tokens":5},"cache_read_input_tokens":5}`},
		{"delta replaces input and cache",
			sseStart(`{"input_tokens":10,"cache_read_input_tokens":5,"output_tokens":1}`) +
				sseMsgDelta(`"end_turn"`, `{"input_tokens":11,"cache_read_input_tokens":6,"cache_creation_input_tokens":2,"output_tokens":7}`) + sseStop,
			"stop", `{"prompt_tokens":19,"completion_tokens":7,"total_tokens":26,"prompt_tokens_details":{"cached_tokens":6},"cache_read_input_tokens":6,"cache_creation_input_tokens":2}`},
		{"no usage anywhere", sseStart("") + sseMsgDelta(`"end_turn"`, "") + sseStop,
			"stop", `{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}`},
		{"two message_delta events",
			sseStart(`{"input_tokens":3,"output_tokens":1}`) + sseMsgDelta(`"pause_turn"`, `{"output_tokens":4}`) +
				sseMsgDelta(`"max_tokens"`, `{"output_tokens":9}`) + sseMsgDelta(`null`, "") + sseStop,
			"length", `{"prompt_tokens":3,"completion_tokens":9,"total_tokens":12}`},
	} {
		chunks := streamRun(t, tc.sse, true)
		if len(chunks) != 3 || chunks[1] != chunkFinish(tc.finish) || chunks[2] != chunkUsage(tc.want) {
			t.Errorf("%s: chunks =\n  %s\nwant finish %q and usage %s", tc.name, strings.Join(chunks, "\n  "), tc.finish, tc.want)
		}
	}
}

// An empty thinking_delta (display "omitted") still sends a chunk, as the
// Bedrock stream does for an empty reasoning delta.
func TestStreamEmptyThinking(t *testing.T) {
	streamCheck(t, streamRun(t, sseStart("")+
		sseBlockStart("0", `{"type":"thinking","thinking":""}`)+
		sseBlockDelta("0", `{"type":"thinking_delta","thinking":""}`)+
		sseBlockDelta("0", `{"type":"signature_delta","signature":"sig-test-1"}`)+sseBlockStop("0")+
		sseBlockStart("1", `{"type":"thinking","thinking":""}`)+
		sseBlockDelta("1", `{"type":"thinking_delta","thinking":"b"}`)+sseBlockStop("1")+
		sseMsgDelta(`"end_turn"`, "")+sseStop, false),
		chunkRole, chunkThinking("0", ""), chunkSignature("0", "sig-test-1"), chunkThinking("1", "b"), chunkFinish("stop"))
}

// Unknown events, deltas and block types send nothing and the stream goes
// on; so do ping, an empty text delta, and a delta for a block that never
// started.
func TestStreamUnknownEvents(t *testing.T) {
	streamCheck(t, streamRun(t, sseStart("")+
		sseEv("ping", `{"type":"ping"}`)+
		sseEv("brand_new_event", `{"type":"brand_new_event","x":[1,{"y":null}]}`)+
		sseBlockStart("0", `{"type":"brand_new_block","stuff":{}}`)+
		sseBlockDelta("0", `{"type":"brand_new_delta","value":"x"}`)+sseBlockStop("0")+
		sseBlockStart("1", `{"type":"text","text":""}`)+
		sseBlockDelta("1", `{"type":"citations_delta","citation":{"type":"char_location"}}`)+
		sseBlockDelta("1", `{"type":"text_delta","text":""}`)+
		sseBlockDelta("1", `{"type":"text_delta","text":"ok"}`)+sseBlockStop("1")+
		sseBlockDelta("5", `{"type":"input_json_delta","partial_json":"{}"}`)+sseBlockStop("5")+
		sseMsgDelta(`"end_turn"`, "")+sseStop, false),
		chunkRole, chunkText("ok"), chunkFinish("stop"))
}

// Data-only events with CRLF line ends read the same; the event line
// names the event when the data has no type.
func TestStreamEventLineAndCRLF(t *testing.T) {
	sse := "data: " + `{"type":"message_start","message":{"id":"msg_test_01","usage":{"input_tokens":2,"output_tokens":1}}}` + "\r\n\r\n" +
		"event: content_block_delta\r\ndata: " + `{"index":0,"delta":{"type":"text_delta","text":"hi"}}` + "\r\n\r\n" +
		"event: message_delta\r\ndata: " + `{"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}` + "\r\n\r\n" +
		"event: message_stop\r\ndata: {}\r\n\r\n"
	streamCheck(t, streamRun(t, sse, true),
		chunkRole, chunkText("hi"), chunkFinish("stop"), chunkUsage(`{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}`))
}

// Text and thinking in content_block_start, which the pages show empty,
// still go out.
func TestStreamTextInBlockStart(t *testing.T) {
	streamCheck(t, streamRun(t, sseStart("")+
		sseBlockStart("0", `{"type":"thinking","thinking":"pre"}`)+sseBlockStop("0")+
		sseBlockStart("1", `{"type":"text","text":"pre"}`)+sseBlockStop("1")+
		sseMsgDelta(`"end_turn"`, "")+sseStop, false),
		chunkRole, chunkThinking("0", "pre"), chunkText("pre"), chunkFinish("stop"))
}

// Nothing is read after message_stop.
func TestStreamStopsAtMessageStop(t *testing.T) {
	streamCheck(t, streamRun(t, sseStart("")+sseMsgDelta(`"end_turn"`, "")+sseStop+"data: not json\n\n", false),
		chunkRole, chunkFinish("stop"))
}

// A line longer than the read buffer is read whole.
func TestStreamLongLine(t *testing.T) {
	long := strings.Repeat("é", 3*streamBufSize)
	streamCheck(t, streamRun(t, sseStart("")+
		sseBlockDelta("0", `{"type":"text_delta","text":"`+long+`"}`)+
		sseMsgDelta(`"end_turn"`, "")+sseStop, false),
		chunkRole, chunkText(long), chunkFinish("stop"))
}

// An error event ends Next with the upstream's status and message, not
// io.EOF, so the transport sends no [DONE].
func TestStreamErrorEvent(t *testing.T) {
	for _, tc := range []struct {
		data   string
		status int
		msg    string
	}{
		{`{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`, 529, "Overloaded"},
		{`{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}`, http.StatusTooManyRequests, "slow down"},
		{`{"type":"error","error":{"type":"api_error","message":"boom"}}`, http.StatusInternalServerError, "boom"},
		{`{"type":"error","error":{"type":"brand_new_error","message":"odd"}}`, http.StatusBadGateway, "odd"},
		{`{"type":"error"}`, http.StatusBadGateway, "upstream sent an error event"},
	} {
		st, _ := streamOpen(t, context.Background(), sseStart("")+
			sseBlockDelta("0", `{"type":"text_delta","text":"par"}`)+sseEv("error", tc.data)+sseStop, true)
		chunks, err := streamReadAll(t, st)
		streamCheck(t, chunks, chunkRole, chunkText("par"))
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != tc.status || pe.Message != tc.msg {
			t.Errorf("%s: end = %v, want ProviderError %d %q", tc.data, err, tc.status, tc.msg)
		}
	}
}

// A body that ends before message_stop, in an event or between events,
// ends Next with a 502, not io.EOF. So does an event that does not parse.
func TestStreamCutBody(t *testing.T) {
	for name, sse := range map[string]string{
		"mid-event":       sseStart("") + "event: content_block_delta\ndata: {\"type\":\"content_bl",
		"between events":  sseStart("") + sseMsgDelta(`"end_turn"`, ""),
		"empty body":      "",
		"bad event JSON":  sseStart("") + "event: content_block_delta\ndata: {\"type\":\n\n",
		"bad usage count": sseStart("") + sseMsgDelta(`"end_turn"`, `{"output_tokens":"7"}`),
	} {
		st, _ := streamOpen(t, context.Background(), sse, true)
		_, err := streamReadAll(t, st)
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadGateway {
			t.Errorf("%s: end = %v, want a 502 ProviderError", name, err)
		}
	}
}

// streamBlockingBody is an SSE body whose reads wait until it is closed.
type streamBlockingBody struct {
	first  chan struct{} // closed after the first read
	closed chan struct{}
	once   atomic.Bool
	reads  atomic.Int32
}

func (b *streamBlockingBody) Read(p []byte) (int, error) {
	if b.reads.Add(1) == 1 {
		defer close(b.first)
		return copy(p, sseStart("")), nil
	}
	<-b.closed
	return 0, errors.New("read on closed body")
}

func (b *streamBlockingBody) Close() error {
	if b.once.CompareAndSwap(false, true) {
		close(b.closed)
	}
	return nil
}

// A client disconnect closes the body, which ends a read that waits for
// the upstream, and Next returns the context error.
func TestStreamClientDisconnect(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	body := &streamBlockingBody{first: make(chan struct{}), closed: make(chan struct{})}
	st := NewStream(ctx, body, "claude", false)
	defer st.Close()
	if c, err := st.Next(); err != nil || !strings.Contains(string(c), `"role":"assistant"`) {
		t.Fatalf("first Next = %s, %v", c, err)
	}
	done := make(chan error, 1)
	go func() {
		_, err := st.Next()
		done <- err
	}()
	for deadline := time.Now().Add(5 * time.Second); body.reads.Load() < 2; {
		if time.Now().After(deadline) {
			t.Fatal("Next did not read again")
		}
		runtime.Gosched()
	}
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Next after cancel = %v, want context.Canceled", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Next still waiting after the client went away")
	}
	select {
	case <-body.closed:
	default:
		t.Fatal("body not closed")
	}
}

// Next after a done context returns its error without reading, and Close
// closes the body.
func TestStreamDoneContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	st, body := streamOpen(t, ctx, string(respFixture(t, "stream-text.sse")), false)
	cancel()
	if _, err := st.Next(); !errors.Is(err, context.Canceled) {
		t.Fatalf("Next = %v, want context.Canceled", err)
	}
	if body.closes.Load() == 0 {
		t.Fatal("body not closed")
	}
}

// An error before any content is OpenStream's error, with the error
// event's status, so the engine can fail over. The body is closed.
func TestOpenStreamErrorBeforeContent(t *testing.T) {
	overloaded := sseEv("error", `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`)
	limited := sseEv("error", `{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}`)
	for name, tc := range map[string]struct {
		sse    string
		status int
		msg    string
	}{
		"error first":               {overloaded + sseStop, 529, "Overloaded"},
		"message_start then error":  {sseStart("") + overloaded, 529, "Overloaded"},
		"ping and empty text first": {sseStart("") + sseEv("ping", `{"type":"ping"}`) + sseBlockStart("0", `{"type":"text","text":""}`) + limited, http.StatusTooManyRequests, "slow down"},
		"body ends":                 {sseStart(""), http.StatusBadGateway, "stream ended before message_stop"},
		"empty body":                {"", http.StatusBadGateway, "stream ended before message_stop"},
	} {
		body := &streamBody{Reader: strings.NewReader(tc.sse)}
		st, err := OpenStream(context.Background(), body, "claude", true)
		var pe *provider.ProviderError
		if st != nil || !errors.As(err, &pe) || pe.StatusCode != tc.status || pe.Message != tc.msg {
			t.Errorf("%s: OpenStream = %v, %v; want nil, ProviderError %d %q", name, st, err, tc.status, tc.msg)
		}
		if body.closes.Load() == 0 {
			t.Errorf("%s: body not closed", name)
		}
	}
}

// After the first content chunk an error ends the stream as before.
func TestOpenStreamErrorAfterContent(t *testing.T) {
	body := &streamBody{Reader: strings.NewReader(sseStart("") +
		sseBlockDelta("0", `{"type":"text_delta","text":"par"}`) +
		sseEv("error", `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`))}
	st, err := OpenStream(context.Background(), body, "claude", true)
	if err != nil {
		t.Fatalf("OpenStream: %v", err)
	}
	defer st.Close()
	chunks, err := streamReadAll(t, st)
	streamCheck(t, chunks, chunkRole, chunkText("par"))
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != 529 {
		t.Fatalf("end = %v, want ProviderError 529", err)
	}
}

// The chunks read ahead come out first, in order, then the rest: the
// stream is the one NewStream gives.
func TestOpenStreamHeldChunks(t *testing.T) {
	for name, sse := range map[string]string{
		"text":           string(respFixture(t, "stream-text.sse")),
		"tool":           string(respFixture(t, "stream-tool.sse")),
		"thinking":       string(respFixture(t, "stream-thinking.sse")),
		"finish first":   sseStart(`{"input_tokens":3,"output_tokens":1}`) + sseMsgDelta(`"end_turn"`, `{"output_tokens":1}`) + sseStop,
		"two starts":     sseStart("") + sseStart("") + sseBlockDelta("0", `{"type":"text_delta","text":"hi"}`) + sseStop,
		"empty thinking": sseStart("") + sseBlockDelta("0", `{"type":"thinking_delta","thinking":""}`) + sseStop,
	} {
		want := streamRun(t, sse, true)
		st, err := OpenStream(context.Background(), &streamBody{Reader: strings.NewReader(sse)}, "claude", true)
		if err != nil {
			t.Fatalf("%s: OpenStream: %v", name, err)
		}
		got, err := streamReadAll(t, st)
		_ = st.Close()
		if err != io.EOF {
			t.Fatalf("%s: end = %v, want io.EOF", name, err)
		}
		t.Run(name, func(t *testing.T) { streamCheck(t, got, want...) })
	}
}

// A done context while OpenStream reads ahead closes the body and returns
// the context error.
func TestOpenStreamDoneContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	body := &streamBlockingBody{first: make(chan struct{}), closed: make(chan struct{})}
	go func() {
		for deadline := time.Now().Add(5 * time.Second); body.reads.Load() < 2 && time.Now().Before(deadline); {
			runtime.Gosched()
		}
		cancel()
	}()
	st, err := OpenStream(ctx, body, "claude", false)
	if st != nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("OpenStream = %v, %v; want nil, context.Canceled", st, err)
	}
	select {
	case <-body.closed:
	default:
		t.Fatal("body not closed")
	}
}

// BenchmarkMessagesStreamChunk prices one event's decode and translation,
// without the SSE read; its sub-benchmarks match BenchmarkConverseStreamChunk's.
func BenchmarkMessagesStreamChunk(b *testing.B) {
	frag := "The quick brown fox jumps over the lazy dog, twice."
	events := map[string]string{
		"content":   `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"` + frag + `"}}`,
		"reasoning": `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"` + frag + `"}}`,
		"tool_args": `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"city\":\"Paris\",\"days\":2}"}}`,
	}
	events["output_tool"] = events["tool_args"]
	name := []byte("content_block_delta")
	for _, sub := range []string{"content", "reasoning", "tool_args", "output_tool"} {
		b.Run(sub, func(b *testing.B) {
			s := &chatStream{head: oaichat.StreamHead("chatcmpl-0123456789", "claude"), reasoningBlock: -1, outputToolBlock: -1}
			if sub == "output_tool" {
				s.outputToolBlock = 0
			} else {
				s.tools = []streamTool{{block: 0}}
			}
			data := []byte(events[sub])
			b.ReportAllocs()
			for b.Loop() {
				if c, err := s.event(name, data); c == nil || err != nil {
					b.Fatal("no chunk", err)
				}
			}
		})
	}
}

// An unknown event, block or delta whose fields do not fit the known ones
// sends nothing and the stream goes on, like any unknown event.
func TestStreamUnknownEventsThatDoNotDecode(t *testing.T) {
	for name, ev := range map[string]string{
		"string delta":               sseEv("brand_new_event", `{"type":"brand_new_event","delta":"x"}`),
		"string index":               sseEv("brand_new_event", `{"type":"brand_new_event","index":"a"}`),
		"number usage":               sseEv("brand_new_event", `{"type":"brand_new_event","usage":3}`),
		"string message":             sseEv("brand_new_event", `{"type":"brand_new_event","message":"x"}`),
		"non-JSON data":              sseEv("brand_new_event", `not json`),
		"no type, unknown name":      "event: brand_new_event\ndata: {\"usage\":3}\n\n",
		"unknown block, object text": sseBlockStart("0", `{"type":"brand_new_block","text":{"a":1}}`),
		"unknown delta, array text":  sseBlockDelta("0", `{"type":"brand_new_delta","text":[1]}`),
	} {
		t.Run(name, func(t *testing.T) {
			streamCheck(t, streamRun(t, sseStart("")+ev+
				sseBlockDelta("1", `{"type":"text_delta","text":"ok"}`)+
				sseMsgDelta(`"end_turn"`, "")+sseStop, false),
				chunkRole, chunkText("ok"), chunkFinish("stop"))
		})
	}
}

// A known event, block or delta that does not decode is still a 502.
func TestStreamKnownEventsThatDoNotDecode(t *testing.T) {
	for name, ev := range map[string]string{
		"non-JSON content_block_delta":       "event: content_block_delta\ndata: not json\n\n",
		"array content_block_delta":          "event: content_block_delta\ndata: [1]\n\n",
		"string delta":                       sseEv("content_block_delta", `{"type":"content_block_delta","index":0,"delta":"x"}`),
		"string content_block":               sseEv("content_block_start", `{"type":"content_block_start","index":0,"content_block":"x"}`),
		"number text in text_delta":          sseBlockDelta("0", `{"type":"text_delta","text":5}`),
		"object text in text block":          sseBlockStart("0", `{"type":"text","text":{"a":1}}`),
		"number usage in message_delta":      sseEv("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":3}`),
		"string index in content_block_stop": sseEv("content_block_stop", `{"type":"content_block_stop","index":"a"}`),
	} {
		st, _ := streamOpen(t, context.Background(), sseStart("")+ev+sseMsgDelta(`"end_turn"`, "")+sseStop, false)
		_, err := streamReadAll(t, st)
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadGateway || !strings.Contains(pe.Message, "does not parse") {
			t.Errorf("%s: end = %v, want a 502 that the event does not parse", name, err)
		}
	}
}

// The body closes once, however many of the context, Next and Close try.
func TestStreamClosesBodyOnce(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	body := &streamBody{Reader: strings.NewReader(string(respFixture(t, "stream-text.sse")))}
	st := NewStream(ctx, body, "claude", false)
	cancel()
	for deadline := time.Now().Add(5 * time.Second); body.closes.Load() == 0; {
		if time.Now().After(deadline) {
			t.Fatal("done context did not close the body")
		}
		runtime.Gosched()
	}
	if _, err := st.Next(); !errors.Is(err, context.Canceled) {
		t.Fatalf("Next = %v, want context.Canceled", err)
	}
	_ = st.Close()
	_ = st.Close()
	if n := body.closes.Load(); n != 1 {
		t.Errorf("body closed %d times, want 1", n)
	}
}
