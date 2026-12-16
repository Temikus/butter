package appkey

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestExtractUsage(t *testing.T) {
	body := []byte(`{"id":"chatcmpl-1","choices":[{"message":{"content":"hi"}}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`)
	pt, ct := ExtractUsage(body)
	if pt != 10 {
		t.Errorf("expected prompt_tokens=10, got %d", pt)
	}
	if ct != 5 {
		t.Errorf("expected completion_tokens=5, got %d", ct)
	}
}

func TestExtractUsage_NoUsageField(t *testing.T) {
	body := []byte(`{"id":"chatcmpl-1","choices":[]}`)
	pt, ct := ExtractUsage(body)
	if pt != 0 || ct != 0 {
		t.Errorf("expected zeros, got %d, %d", pt, ct)
	}
}

func TestExtractUsage_InvalidJSON(t *testing.T) {
	pt, ct := ExtractUsage([]byte(`not json`))
	if pt != 0 || ct != 0 {
		t.Errorf("expected zeros for invalid JSON, got %d, %d", pt, ct)
	}
}

func TestExtractUsage_Empty(t *testing.T) {
	pt, ct := ExtractUsage(nil)
	if pt != 0 || ct != 0 {
		t.Errorf("expected zeros for nil body, got %d, %d", pt, ct)
	}
}

func TestExtractAnthropicUsage(t *testing.T) {
	body := []byte(`{"id":"msg_1","type":"message","model":"claude-3-5-sonnet","usage":{"input_tokens":42,"output_tokens":17}}`)
	in, out := ExtractAnthropicUsage(body)
	if in != 42 {
		t.Errorf("expected input_tokens=42, got %d", in)
	}
	if out != 17 {
		t.Errorf("expected output_tokens=17, got %d", out)
	}
}

func TestExtractAnthropicUsage_NoUsageField(t *testing.T) {
	body := []byte(`{"id":"msg_1","type":"message","content":[]}`)
	in, out := ExtractAnthropicUsage(body)
	if in != 0 || out != 0 {
		t.Errorf("expected zeros, got %d, %d", in, out)
	}
}

func TestExtractAnthropicUsage_InvalidJSON(t *testing.T) {
	in, out := ExtractAnthropicUsage([]byte(`not json`))
	if in != 0 || out != 0 {
		t.Errorf("expected zeros for invalid JSON, got %d, %d", in, out)
	}
}

func TestExtractAnthropicUsage_Empty(t *testing.T) {
	in, out := ExtractAnthropicUsage(nil)
	if in != 0 || out != 0 {
		t.Errorf("expected zeros for nil body, got %d, %d", in, out)
	}
}

// realisticAnthropicStream returns an SSE transcript matching Anthropic's
// streaming Messages API event sequence: message_start carrying input_tokens,
// content block events, message_delta with cumulative output_tokens, then
// message_stop.
func realisticAnthropicStream() string {
	return strings.Join([]string{
		`event: message_start`,
		`data: {"type":"message_start","message":{"id":"msg_01","type":"message","role":"assistant","model":"claude-3-5-sonnet","content":[],"stop_reason":null,"usage":{"input_tokens":42,"output_tokens":1}}}`,
		``,
		`event: content_block_start`,
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
		``,
		`event: content_block_delta`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}`,
		``,
		`event: content_block_stop`,
		`data: {"type":"content_block_stop","index":0}`,
		``,
		`event: message_delta`,
		`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":17}}`,
		``,
		`event: message_stop`,
		`data: {"type":"message_stop"}`,
		``,
	}, "\n")
}

func TestAnthropicStreamUsageSink_HappyPath(t *testing.T) {
	sink := &AnthropicStreamUsageSink{}
	if _, err := sink.Write([]byte(realisticAnthropicStream())); err != nil {
		t.Fatalf("write: %v", err)
	}
	in, out := sink.Totals()
	if in != 42 {
		t.Errorf("expected input=42, got %d", in)
	}
	if out != 17 {
		t.Errorf("expected output=17, got %d", out)
	}
}

func TestAnthropicStreamUsageSink_PartialChunks(t *testing.T) {
	stream := realisticAnthropicStream()
	sink := &AnthropicStreamUsageSink{}
	// Write one byte at a time to exercise mid-line buffering.
	for i := 0; i < len(stream); i++ {
		if _, err := sink.Write([]byte{stream[i]}); err != nil {
			t.Fatalf("write at %d: %v", i, err)
		}
	}
	in, out := sink.Totals()
	if in != 42 || out != 17 {
		t.Errorf("expected (42,17), got (%d,%d)", in, out)
	}
}

func TestAnthropicStreamUsageSink_AwkwardChunkBoundaries(t *testing.T) {
	stream := realisticAnthropicStream()
	sink := &AnthropicStreamUsageSink{}
	// Write in irregular chunks straddling event boundaries.
	chunks := []string{
		stream[:7],
		stream[7:50],
		stream[50:200],
		stream[200:600],
		stream[600:],
	}
	for _, c := range chunks {
		if _, err := sink.Write([]byte(c)); err != nil {
			t.Fatalf("write: %v", err)
		}
	}
	in, out := sink.Totals()
	if in != 42 || out != 17 {
		t.Errorf("expected (42,17), got (%d,%d)", in, out)
	}
}

func TestAnthropicStreamUsageSink_OnlyMessageStart(t *testing.T) {
	sink := &AnthropicStreamUsageSink{}
	body := "event: message_start\n" +
		`data: {"type":"message_start","message":{"usage":{"input_tokens":99,"output_tokens":1}}}` + "\n\n"
	if _, err := sink.Write([]byte(body)); err != nil {
		t.Fatalf("write: %v", err)
	}
	in, out := sink.Totals()
	if in != 99 {
		t.Errorf("expected input=99, got %d", in)
	}
	if out != 1 {
		t.Errorf("expected output=1, got %d", out)
	}
}

func TestAnthropicStreamUsageSink_DeltaIsLastWriteWins(t *testing.T) {
	// Anthropic's output_tokens on message_delta is cumulative across the
	// stream. The sink stores the most recent value, so multiple deltas
	// should result in the last delta's value, not their sum.
	sink := &AnthropicStreamUsageSink{}
	body := strings.Join([]string{
		`data: {"type":"message_start","message":{"usage":{"input_tokens":10,"output_tokens":1}}}`,
		`data: {"type":"message_delta","usage":{"output_tokens":5}}`,
		`data: {"type":"message_delta","usage":{"output_tokens":12}}`,
		`data: {"type":"message_delta","usage":{"output_tokens":20}}`,
		``,
	}, "\n")
	if _, err := sink.Write([]byte(body)); err != nil {
		t.Fatalf("write: %v", err)
	}
	in, out := sink.Totals()
	if in != 10 || out != 20 {
		t.Errorf("expected (10,20), got (%d,%d)", in, out)
	}
}

func TestAnthropicStreamUsageSink_IgnoresMalformedAndUnknown(t *testing.T) {
	sink := &AnthropicStreamUsageSink{}
	body := strings.Join([]string{
		`event: ping`,
		`data: garbage not json`,
		`data: {"type":"unknown_event","usage":{"output_tokens":999}}`,
		`data: {"type":"message_start","message":{"usage":{"input_tokens":7,"output_tokens":1}}}`,
		`data: {"type":"message_delta","usage":{"output_tokens":11}}`,
		``,
	}, "\n")
	if _, err := sink.Write([]byte(body)); err != nil {
		t.Fatalf("write: %v", err)
	}
	in, out := sink.Totals()
	if in != 7 {
		t.Errorf("expected input=7, got %d", in)
	}
	if out != 11 {
		t.Errorf("expected output=11, got %d", out)
	}
}

func TestAnthropicStreamUsageSink_NoEvents(t *testing.T) {
	sink := &AnthropicStreamUsageSink{}
	if _, err := sink.Write([]byte("event: ping\n: keepalive\n\n")); err != nil {
		t.Fatalf("write: %v", err)
	}
	in, out := sink.Totals()
	if in != 0 || out != 0 {
		t.Errorf("expected zeros, got (%d,%d)", in, out)
	}
}

func TestAnthropicStreamUsageSink_WriteNeverErrors(t *testing.T) {
	// Composes safely with io.MultiWriter — must always return len(p), nil.
	sink := &AnthropicStreamUsageSink{}
	for _, s := range []string{
		"",
		"\n",
		"data: {bad\n",
		"data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":5}}\n",
	} {
		n, err := sink.Write([]byte(s))
		if err != nil {
			t.Errorf("Write(%q) err=%v, want nil", s, err)
		}
		if n != len(s) {
			t.Errorf("Write(%q) n=%d, want %d", s, n, len(s))
		}
	}
}

// --- OpenAIStreamUsageSink tests ---

func TestOpenAIStreamUsageSink_HappyPath(t *testing.T) {
	sink := &OpenAIStreamUsageSink{}
	chunks := []string{
		`data: {"id":"chatcmpl-s","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}`,
		`data: {"id":"chatcmpl-s","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hello"}}]}`,
		`data: {"id":"chatcmpl-s","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"!"}}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`,
	}
	for _, c := range chunks {
		sink.FeedChunk([]byte(c))
	}
	pt, ct := sink.Totals()
	if pt != 10 {
		t.Errorf("expected prompt_tokens=10, got %d", pt)
	}
	if ct != 5 {
		t.Errorf("expected completion_tokens=5, got %d", ct)
	}
}

func TestOpenAIStreamUsageSink_NoUsageChunks(t *testing.T) {
	sink := &OpenAIStreamUsageSink{}
	chunks := []string{
		`data: {"id":"chatcmpl-s","choices":[{"delta":{"content":"Hello"}}]}`,
		`data: {"id":"chatcmpl-s","choices":[{"delta":{"content":"!"}}]}`,
	}
	for _, c := range chunks {
		sink.FeedChunk([]byte(c))
	}
	pt, ct := sink.Totals()
	if pt != 0 || ct != 0 {
		t.Errorf("expected zeros, got (%d, %d)", pt, ct)
	}
}

func TestOpenAIStreamUsageSink_NonDataLines(t *testing.T) {
	sink := &OpenAIStreamUsageSink{}
	sink.FeedChunk([]byte("event: ping"))
	sink.FeedChunk([]byte(""))
	sink.FeedChunk([]byte(": keepalive"))
	sink.FeedChunk([]byte("data: [DONE]"))
	pt, ct := sink.Totals()
	if pt != 0 || ct != 0 {
		t.Errorf("expected zeros, got (%d, %d)", pt, ct)
	}
}

func TestOpenAIStreamUsageSink_MalformedJSON(t *testing.T) {
	sink := &OpenAIStreamUsageSink{}
	sink.FeedChunk([]byte("data: {bad json"))
	sink.FeedChunk([]byte("data: not even close"))
	pt, ct := sink.Totals()
	if pt != 0 || ct != 0 {
		t.Errorf("expected zeros for malformed JSON, got (%d, %d)", pt, ct)
	}
}

func TestOpenAIStreamUsageSink_LastWriteWins(t *testing.T) {
	sink := &OpenAIStreamUsageSink{}
	sink.FeedChunk([]byte(`data: {"usage":{"prompt_tokens":5,"completion_tokens":3}}`))
	sink.FeedChunk([]byte(`data: {"usage":{"prompt_tokens":10,"completion_tokens":7}}`))
	pt, ct := sink.Totals()
	if pt != 10 {
		t.Errorf("expected prompt_tokens=10, got %d", pt)
	}
	if ct != 7 {
		t.Errorf("expected completion_tokens=7, got %d", ct)
	}
}

// --- Output-token formula, through ExtractUsage and FeedChunk ---

// usageShapes are usage objects as providers send them. Each row names its
// source. wantOutput is what an app key must record as output tokens.
var usageShapes = []struct {
	name       string
	usage      string
	wantPrompt int64
	wantOutput int64
}{
	{
		// OpenAI, Azure OpenAI, OpenRouter, Together: reasoning is inside
		// completion_tokens and total = prompt + completion (Azure doc example).
		name:       "reasoning inside completion",
		usage:      `{"prompt_tokens":20,"completion_tokens":1843,"total_tokens":1863,"completion_tokens_details":{"reasoning_tokens":448}}`,
		wantPrompt: 20, wantOutput: 1843,
	},
	{
		// Bedrock Converse, Anthropic, Vertex Claude: butter writes total = p + c.
		name:       "butter translated total",
		usage:      `{"prompt_tokens":25,"completion_tokens":253,"total_tokens":278}`,
		wantPrompt: 25, wantOutput: 253,
	},
	{
		name:       "no total_tokens",
		usage:      `{"prompt_tokens":10,"completion_tokens":5}`,
		wantPrompt: 10, wantOutput: 5,
	},
	{
		// Perplexity sonar-deep-research public sample: reasoning and citation
		// tokens are top-level and outside the total.
		name:       "perplexity sample",
		usage:      `{"prompt_tokens":19,"completion_tokens":498,"total_tokens":517,"citation_tokens":2400,"reasoning_tokens":3600,"num_search_queries":20}`,
		wantPrompt: 19, wantOutput: 498,
	},
	{
		// Only completion_tokens_details.reasoning_tokens counts as reasoning;
		// with the top-level field read, rule 2 would give 8.
		name:       "top-level reasoning_tokens not read",
		usage:      `{"prompt_tokens":10,"completion_tokens":5,"total_tokens":20,"reasoning_tokens":3}`,
		wantPrompt: 10, wantOutput: 10,
	},
	{
		// Vertex Gemini, live call from issue #189.
		name:       "vertex gemini thinking",
		usage:      `{"prompt_tokens":6,"completion_tokens":5,"total_tokens":288,"completion_tokens_details":{"reasoning_tokens":277}}`,
		wantPrompt: 6, wantOutput: 282,
	},
	{
		// Vertex gemini-3.5-flash, live, not streamed.
		name:       "vertex gemini-3.5-flash",
		usage:      `{"completion_tokens":2,"completion_tokens_details":{"reasoning_tokens":1382},"extra_properties":{"google":{"traffic_type":"ON_DEMAND"}},"prompt_tokens":18,"total_tokens":1402}`,
		wantPrompt: 18, wantOutput: 1384,
	},
	{
		// Vertex gemini-3.5-flash, live, usage from the stream.
		name:       "vertex gemini-3.5-flash stream usage",
		usage:      `{"completion_tokens":2,"completion_tokens_details":{"reasoning_tokens":1171},"prompt_tokens":18,"total_tokens":1191}`,
		wantPrompt: 18, wantOutput: 1173,
	},
	{
		// Gemini Developer API OpenAI endpoint (forum post) and Gemini direct
		// through butter: hidden tokens show only in the total.
		name:       "reasoning only in total",
		usage:      `{"prompt_tokens":15,"completion_tokens":18,"total_tokens":175}`,
		wantPrompt: 15, wantOutput: 160,
	},
	{
		// Google totals also hold tool-use prompt tokens; rule 2 keeps them out.
		name:       "total includes tool-use tokens",
		usage:      `{"prompt_tokens":14,"completion_tokens":21,"total_tokens":133,"completion_tokens_details":{"reasoning_tokens":78}}`,
		wantPrompt: 14, wantOutput: 99,
	},
	{
		name:       "total below prompt plus completion",
		usage:      `{"prompt_tokens":10,"completion_tokens":5,"total_tokens":12}`,
		wantPrompt: 10, wantOutput: 5,
	},
	{
		name:       "reasoning larger than the gap",
		usage:      `{"prompt_tokens":10,"completion_tokens":5,"total_tokens":20,"completion_tokens_details":{"reasoning_tokens":50}}`,
		wantPrompt: 10, wantOutput: 10,
	},
	{
		// /v1/embeddings body.
		name:       "embeddings",
		usage:      `{"prompt_tokens":8,"total_tokens":8}`,
		wantPrompt: 8, wantOutput: 0,
	},
	{
		// Groq API reference example, with its time fields.
		name:       "groq timings",
		usage:      `{"queue_time":0.037,"prompt_tokens":18,"prompt_time":0.000680,"completion_tokens":556,"completion_time":0.463,"total_tokens":574,"total_time":0.464}`,
		wantPrompt: 18, wantOutput: 556,
	},
	{
		// No prompt count: the total may include the prompt, so rule 3 is
		// not applied.
		name:       "total without prompt_tokens",
		usage:      `{"completion_tokens":7,"total_tokens":20}`,
		wantPrompt: 0, wantOutput: 7,
	},
}

func TestExtractUsage_OutputTokens(t *testing.T) {
	for _, tc := range usageShapes {
		t.Run(tc.name, func(t *testing.T) {
			body := `{"id":"chatcmpl-1","choices":[{"message":{"content":"hi"}}],"usage":` + tc.usage + `}`
			pt, out := ExtractUsage([]byte(body))
			if pt != tc.wantPrompt || out != tc.wantOutput {
				t.Errorf("ExtractUsage = (%d, %d), want (%d, %d)", pt, out, tc.wantPrompt, tc.wantOutput)
			}
		})
	}
}

func TestOpenAIStreamUsageSink_OutputTokens(t *testing.T) {
	for _, tc := range usageShapes {
		t.Run(tc.name, func(t *testing.T) {
			sink := &OpenAIStreamUsageSink{}
			sink.FeedChunk([]byte(`data: {"id":"chatcmpl-s","choices":[{"index":0,"delta":{"content":"Hi"}}]}`))
			sink.FeedChunk([]byte(`data: {"id":"chatcmpl-s","choices":[],"usage":` + tc.usage + `}`))
			sink.FeedChunk([]byte(`data: [DONE]`))
			pt, out := sink.Totals()
			if pt != tc.wantPrompt || out != tc.wantOutput {
				t.Errorf("Totals = (%d, %d), want (%d, %d)", pt, out, tc.wantPrompt, tc.wantOutput)
			}
		})
	}
}

func TestOpenAIStreamUsageSink_UsageOnLastContentChunk(t *testing.T) {
	// Vertex Gemini sends usage once, on the finish_reason chunk; earlier
	// chunks carry no usage key.
	sink := &OpenAIStreamUsageSink{}
	for _, c := range []string{
		`data: {"choices":[{"delta":{"content":"4","role":"assistant"},"index":0}],"model":"google/gemini-3.5-flash","object":"chat.completion.chunk"}`,
		`data: {"choices":[{"delta":{"content":"6","role":"assistant"},"finish_reason":"stop","index":0}],"model":"google/gemini-3.5-flash","object":"chat.completion.chunk","usage":{"completion_tokens":2,"completion_tokens_details":{"reasoning_tokens":1171},"prompt_tokens":18,"total_tokens":1191}}`,
		`data: [DONE]`,
	} {
		sink.FeedChunk([]byte(c))
	}
	if pt, out := sink.Totals(); pt != 18 || out != 1173 {
		t.Errorf("Totals = (%d, %d), want (18, 1173)", pt, out)
	}
}

func TestOpenAIStreamUsageSink_UsageNullChunks(t *testing.T) {
	sink := &OpenAIStreamUsageSink{}
	for _, c := range []string{
		`data: {"choices":[{"index":0,"delta":{"content":"Hi"}}],"usage":null}`,
		`data: {"choices":[],"usage":{"prompt_tokens":6,"completion_tokens":5,"total_tokens":288,"completion_tokens_details":{"reasoning_tokens":277}}}`,
		`data: {"choices":[{"index":0,"delta":{}}],"usage":null}`,
	} {
		sink.FeedChunk([]byte(c))
	}
	if pt, out := sink.Totals(); pt != 6 || out != 282 {
		t.Errorf("Totals = (%d, %d), want (6, 282)", pt, out)
	}
}

func TestOpenAIStreamUsageSink_TwoUsageChunksLastWins(t *testing.T) {
	sink := &OpenAIStreamUsageSink{}
	sink.FeedChunk([]byte(`data: {"choices":[],"usage":{"prompt_tokens":6,"completion_tokens":1,"total_tokens":100,"completion_tokens_details":{"reasoning_tokens":93}}}`))
	sink.FeedChunk([]byte(`data: {"choices":[],"usage":{"prompt_tokens":6,"completion_tokens":5,"total_tokens":288,"completion_tokens_details":{"reasoning_tokens":277}}}`))
	if pt, out := sink.Totals(); pt != 6 || out != 282 {
		t.Errorf("Totals = (%d, %d), want (6, 282)", pt, out)
	}
}

func TestOpenAIStreamUsageSink_FormulaPerChunk(t *testing.T) {
	// The second chunk has no prompt_tokens. Its total is not combined with
	// the first chunk's prompt, and with no prompt of its own it keeps
	// completion_tokens (20 would count a cumulative prompt twice).
	sink := &OpenAIStreamUsageSink{}
	sink.FeedChunk([]byte(`data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`))
	sink.FeedChunk([]byte(`data: {"choices":[],"usage":{"completion_tokens":7,"total_tokens":20}}`))
	if pt, out := sink.Totals(); pt != 10 || out != 7 {
		t.Errorf("Totals = (%d, %d), want (10, 7)", pt, out)
	}
}

func TestOpenAIStreamUsageSink_ReasoningDetailsAddNoAllocs(t *testing.T) {
	plain := []byte(`data: {"choices":[],"usage":{"prompt_tokens":6,"completion_tokens":5,"total_tokens":288}}`)
	detailed := []byte(`data: {"choices":[],"usage":{"prompt_tokens":6,"completion_tokens":5,"total_tokens":288,"completion_tokens_details":{"reasoning_tokens":277}}}`)
	sink := &OpenAIStreamUsageSink{}
	without := testing.AllocsPerRun(200, func() { sink.FeedChunk(plain) })
	with := testing.AllocsPerRun(200, func() { sink.FeedChunk(detailed) })
	if with > without {
		t.Errorf("chunk with completion_tokens_details: %.1f allocs, without: %.1f", with, without)
	}
}

// --- InjectStreamOptions tests ---

func TestInjectStreamOptions_AddsWhenAbsent(t *testing.T) {
	body := []byte(`{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"stream":true}`)
	result := InjectStreamOptions(body)

	var m map[string]json.RawMessage
	if err := json.Unmarshal(result, &m); err != nil {
		t.Fatalf("result is not valid JSON: %v", err)
	}
	so, ok := m["stream_options"]
	if !ok {
		t.Fatal("stream_options not found in result")
	}
	var opts struct {
		IncludeUsage bool `json:"include_usage"`
	}
	if err := json.Unmarshal(so, &opts); err != nil {
		t.Fatalf("parsing stream_options: %v", err)
	}
	if !opts.IncludeUsage {
		t.Error("expected include_usage=true")
	}
}

func TestInjectStreamOptions_NoopWhenPresent(t *testing.T) {
	body := []byte(`{"model":"gpt-4o","stream":true,"stream_options":{"include_usage":false}}`)
	result := InjectStreamOptions(body)
	if string(result) != string(body) {
		t.Errorf("expected unchanged body when stream_options present")
	}
}

func TestInjectStreamOptions_EmptyBody(t *testing.T) {
	result := InjectStreamOptions(nil)
	if result != nil {
		t.Errorf("expected nil for nil input, got %q", result)
	}
	result = InjectStreamOptions([]byte{})
	if len(result) != 0 {
		t.Errorf("expected empty for empty input, got %q", result)
	}
}

func TestInjectStreamOptions_PreservesAllFields(t *testing.T) {
	body := []byte(`{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"stream":true,"temperature":0.7,"max_tokens":100}`)
	result := InjectStreamOptions(body)

	var m map[string]json.RawMessage
	if err := json.Unmarshal(result, &m); err != nil {
		t.Fatalf("result is not valid JSON: %v", err)
	}
	for _, key := range []string{"model", "messages", "stream", "temperature", "max_tokens", "stream_options"} {
		if _, ok := m[key]; !ok {
			t.Errorf("missing key %q in result", key)
		}
	}
}

func TestInjectStreamOptions_InvalidJSON(t *testing.T) {
	body := []byte(`not json at all`)
	result := InjectStreamOptions(body)
	if string(result) != string(body) {
		t.Errorf("expected unchanged body for invalid JSON")
	}
}

// Benchmark payloads. The Vertex rows use the usage numbers of a live
// gemini-3.5-flash call with thinking; the body shape follows the fixtures
// in internal/provider/vertex/testdata.
const (
	benchContentChunk     = `data: {"id":"chatcmpl-b","object":"chat.completion.chunk","created":1796772007,"model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"Hello, world"},"finish_reason":null}]}`
	benchUsageNullChunk   = `data: {"id":"chatcmpl-b","object":"chat.completion.chunk","created":1796772007,"model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"Hello, world"},"finish_reason":null}],"usage":null}`
	benchOpenAIUsageChunk = `data: {"id":"chatcmpl-b","object":"chat.completion.chunk","created":1796772007,"model":"gpt-4o-mini","choices":[],"usage":{"prompt_tokens":20,"completion_tokens":1843,"total_tokens":1863,"prompt_tokens_details":{"cached_tokens":0,"audio_tokens":0},"completion_tokens_details":{"reasoning_tokens":448,"audio_tokens":0,"accepted_prediction_tokens":0,"rejected_prediction_tokens":0}}}`
	benchVertexUsageChunk = `data: {"choices":[{"delta":{"content":"46","role":"assistant"},"finish_reason":"stop","index":0,"logprobs":null}],"created":1796772007,"id":"p5AYa9P3F9nXqMgP9__DmAs","model":"google/gemini-3.5-flash","object":"chat.completion.chunk","system_fingerprint":"","usage":{"completion_tokens":2,"completion_tokens_details":{"reasoning_tokens":1171},"extra_properties":{"google":{"traffic_type":"ON_DEMAND"}},"prompt_tokens":18,"total_tokens":1191}}`

	benchOpenAIBody = `{"id":"chatcmpl-b","object":"chat.completion","created":1796772007,"model":"gpt-4o-mini","choices":[{"index":0,"message":{"role":"assistant","content":"Hello, world"},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":1843,"total_tokens":1863,"prompt_tokens_details":{"cached_tokens":0,"audio_tokens":0},"completion_tokens_details":{"reasoning_tokens":448,"audio_tokens":0,"accepted_prediction_tokens":0,"rejected_prediction_tokens":0}}}`
	benchVertexBody = `{"choices":[{"finish_reason":"stop","index":0,"logprobs":null,"message":{"content":"46","role":"assistant"}}],"created":1796772007,"id":"p5AYa9P3F9nXqMgP9__DmAs","model":"google/gemini-3.5-flash","object":"chat.completion","system_fingerprint":"","usage":{"completion_tokens":2,"completion_tokens_details":{"reasoning_tokens":1382},"extra_properties":{"google":{"traffic_type":"ON_DEMAND"}},"prompt_tokens":18,"total_tokens":1402}}`
)

func BenchmarkOpenAIStreamUsageSink(b *testing.B) {
	for _, bc := range []struct {
		name  string
		chunk string
	}{
		{"content_chunk", benchContentChunk},
		{"content_chunk_usage_null", benchUsageNullChunk},
		{"openai_usage_chunk", benchOpenAIUsageChunk},
		{"vertex_thinking_usage_chunk", benchVertexUsageChunk},
	} {
		b.Run(bc.name, func(b *testing.B) {
			chunk := []byte(bc.chunk)
			sink := &OpenAIStreamUsageSink{}
			b.ReportAllocs()
			for b.Loop() {
				sink.FeedChunk(chunk)
			}
		})
	}
}

func BenchmarkExtractUsage(b *testing.B) {
	for _, bc := range []struct {
		name string
		body string
	}{
		{"openai", benchOpenAIBody},
		{"vertex_thinking", benchVertexBody},
	} {
		b.Run(bc.name, func(b *testing.B) {
			body := []byte(bc.body)
			b.ReportAllocs()
			for b.Loop() {
				_, _ = ExtractUsage(body)
			}
		})
	}
}

func BenchmarkInjectStreamOptions(b *testing.B) {
	body := []byte(`{"model":"gpt-4o","messages":[{"role":"user","content":"Write me a story about a brave knight"}],"stream":true,"temperature":0.7,"max_tokens":1024}`)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = InjectStreamOptions(body)
	}
}
