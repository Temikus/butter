package bedrock

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
)

func TestName(t *testing.T) {
	p := New(aws.Config{}, nil)
	if p.Name() != "bedrock" {
		t.Errorf("expected 'bedrock', got %q", p.Name())
	}
}

func TestSupportsOperation(t *testing.T) {
	p := New(aws.Config{}, nil)

	// Chat and embeddings go through Converse and InvokeModel; /v1/messages
	// uses the AnthropicNativeHandler interface. No passthrough.
	want := map[provider.Operation]bool{
		provider.OpPassthrough:          false,
		provider.OpChatCompletion:       true,
		provider.OpChatCompletionStream: true,
		provider.OpEmbeddings:           true,
		provider.OpModels:               false,
	}
	for op, w := range want {
		if got := p.SupportsOperation(op); got != w {
			t.Errorf("SupportsOperation(%q) = %v, want %v", op, got, w)
		}
	}
}

func TestMapModel_ExplicitMap(t *testing.T) {
	p := New(aws.Config{}, map[string]string{
		"my-custom-model": "custom.my-custom-model-v1:0",
	})

	tests := []struct {
		input string
		want  string
	}{
		// Explicit override takes precedence.
		{"my-custom-model", "custom.my-custom-model-v1:0"},
		// Default map entries still work.
		{"claude-3-5-sonnet-20241022", "anthropic.claude-3-5-sonnet-20241022-v2:0"},
		{"claude-3-opus-20240229", "anthropic.claude-3-opus-20240229-v1:0"},
	}
	for _, tt := range tests {
		if got := p.MapModel(tt.input); got != tt.want {
			t.Errorf("MapModel(%q) = %q, want %q", tt.input, got, tt.want)
		}
	}
}

func TestMapModel_ConventionFallback(t *testing.T) {
	p := New(aws.Config{}, nil)

	// Unknown model falls back to convention: anthropic.{model}-v1:0
	got := p.MapModel("claude-4-future-99990101")
	want := "anthropic.claude-4-future-99990101-v1:0"
	if got != want {
		t.Errorf("MapModel fallback = %q, want %q", got, want)
	}
}

func TestMapModel_DefaultEntries(t *testing.T) {
	p := New(aws.Config{}, nil)

	// Verify key entries from the default map.
	tests := []struct {
		input string
		want  string
	}{
		{"claude-opus-4-20250514", "anthropic.claude-opus-4-20250514-v1:0"},
		{"claude-sonnet-4-20250514", "anthropic.claude-sonnet-4-20250514-v1:0"},
		{"claude-3-5-sonnet-20241022", "anthropic.claude-3-5-sonnet-20241022-v2:0"},
		{"claude-3-5-haiku-20241022", "anthropic.claude-3-5-haiku-20241022-v1:0"},
		{"claude-3-haiku-20240307", "anthropic.claude-3-haiku-20240307-v1:0"},
	}
	for _, tt := range tests {
		if got := p.MapModel(tt.input); got != tt.want {
			t.Errorf("MapModel(%q) = %q, want %q", tt.input, got, tt.want)
		}
	}
}

func TestMapModel_OverrideDefaultEntry(t *testing.T) {
	// Override a default entry with a custom mapping.
	p := New(aws.Config{}, map[string]string{
		"claude-3-5-sonnet-20241022": "anthropic.claude-3-5-sonnet-20241022-v99:0",
	})

	got := p.MapModel("claude-3-5-sonnet-20241022")
	want := "anthropic.claude-3-5-sonnet-20241022-v99:0"
	if got != want {
		t.Errorf("MapModel override = %q, want %q", got, want)
	}
}

func TestPrepareBedrockBody(t *testing.T) {
	tests := []struct {
		name       string
		body       string
		wantHas    []string
		wantAbsent []string
	}{
		{
			name:       "strips model and stream, injects anthropic_version",
			body:       `{"model":"claude-sonnet-4-6","stream":true,"max_tokens":10,"messages":[]}`,
			wantHas:    []string{`"anthropic_version":"bedrock-2023-05-31"`, `"max_tokens":10`},
			wantAbsent: []string{`"model"`, `"stream"`},
		},
		{
			name:       "preserves existing anthropic_version",
			body:       `{"model":"x","anthropic_version":"custom","max_tokens":10}`,
			wantHas:    []string{`"anthropic_version":"custom"`},
			wantAbsent: []string{`"model"`},
		},
		{
			name:    "injects version when no model or stream present",
			body:    `{"max_tokens":10,"messages":[]}`,
			wantHas: []string{`"anthropic_version":"bedrock-2023-05-31"`},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := string(prepareBedrockBody([]byte(tt.body)))
			for _, want := range tt.wantHas {
				if !strings.Contains(got, want) {
					t.Errorf("prepareBedrockBody() = %q, want it to contain %q", got, want)
				}
			}
			for _, absent := range tt.wantAbsent {
				if strings.Contains(got, absent) {
					t.Errorf("prepareBedrockBody() = %q, want it to NOT contain %q", got, absent)
				}
			}
		})
	}
}

func TestPrepareBedrockBody_InvalidJSON(t *testing.T) {
	// Invalid JSON is returned unchanged.
	body := []byte(`not json`)
	if got := prepareBedrockBody(body); string(got) != string(body) {
		t.Errorf("prepareBedrockBody(invalid) = %q, want %q", got, body)
	}
}

// benchBody builds a representative Anthropic Messages API request body with
// turns conversation messages, mirroring what a /v1/messages client sends:
// model and stream (both stripped by prepareBedrockBody), plus fields that
// survive the transform.
func benchBody(turns int) []byte {
	type message struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	}
	msgs := make([]message, 0, turns)
	for i := 0; i < turns; i++ {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		msgs = append(msgs, message{
			Role:    role,
			Content: fmt.Sprintf("Turn %d: summarise the trade-offs of a write-behind cache in under 200 words.", i),
		})
	}

	body, err := json.Marshal(struct {
		Model     string    `json:"model"`
		Stream    bool      `json:"stream"`
		MaxTokens int       `json:"max_tokens"`
		System    string    `json:"system"`
		Messages  []message `json:"messages"`
	}{
		Model:     "claude-3-5-sonnet-20241022",
		Stream:    true,
		MaxTokens: 1024,
		System:    "You are a concise assistant.",
		Messages:  msgs,
	})
	if err != nil {
		panic(err)
	}
	return body
}

func BenchmarkPrepareBedrockBody(b *testing.B) {
	sizes := []struct {
		name  string
		turns int
	}{
		{"small", 1},
		{"typical", 8},
		{"large", 64},
	}
	for _, size := range sizes {
		body := benchBody(size.turns)
		b.Run(fmt.Sprintf("%s_%dB", size.name, len(body)), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(body)))
			for b.Loop() {
				_ = prepareBedrockBody(body)
			}
		})
	}
}

// BenchmarkAnthropicNativeBodyPrep measures every byte of JSON work
// HandleAnthropicNative performs before handing the body to the AWS SDK: one
// partial unmarshal to pull model/stream for routing, then prepareBedrockBody's
// full unmarshal/marshal round-trip. It mirrors rather than calls
// HandleAnthropicNative, which would dispatch to the Bedrock client.
//
// Compare against BenchmarkPrepareBedrockBody at the same body size to price
// the second parse and decide whether collapsing the two is worth it.
func BenchmarkAnthropicNativeBodyPrep(b *testing.B) {
	body := benchBody(8)
	b.ReportAllocs()
	b.SetBytes(int64(len(body)))
	for b.Loop() {
		var partial struct {
			Model  string `json:"model"`
			Stream bool   `json:"stream"`
		}
		if err := json.Unmarshal(body, &partial); err != nil {
			b.Fatal(err)
		}
		_ = prepareBedrockBody(body)
	}
}

// mockHTTPError simulates an AWS SDK error with an HTTP status code.
type mockHTTPError struct {
	code int
}

func (e *mockHTTPError) Error() string       { return "mock error" }
func (e *mockHTTPError) HTTPStatusCode() int { return e.code }

// mockTimeoutError is an SDK error with a status whose cause timed out.
type mockTimeoutError struct{ mockHTTPError }

func (e *mockTimeoutError) Timeout() bool { return true }

func TestErrorStatusCode(t *testing.T) {
	tests := []struct {
		name string
		err  error
		want int
	}{
		{"aws error with status", &mockHTTPError{code: 429}, 429},
		{"aws error 503", &mockHTTPError{code: 503}, 503},
		{"aws error 400", &mockHTTPError{code: 400}, 400},
		// A transport failure carries status 0; WriteHeader(0) would panic.
		{"transport failure", &mockHTTPError{code: 0}, 502},
		{"below 100", &mockHTTPError{code: 99}, 502},
		// A failure after a 200 (bad JSON, a stalled body) is not a success.
		{"after 200", &mockHTTPError{code: 200}, 502},
		{"after 304", &mockHTTPError{code: 304}, 502},
		{"timeout after 200", &mockTimeoutError{mockHTTPError{code: 200}}, 504},
		{"timeout, no response", &mockTimeoutError{mockHTTPError{code: 0}}, 504},
		{"timeout keeps an error status", &mockTimeoutError{mockHTTPError{code: 503}}, 503},
		{"generic error without status", &provider.ProviderError{Message: "test"}, 502},
		{"plain error", fmt.Errorf("plain"), 502},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := errorStatusCode(tt.err); got != tt.want {
				t.Errorf("errorStatusCode() = %d, want %d", got, tt.want)
			}
		})
	}
}

// A call that fails after the upstream answered 200 gets a 5xx, so the
// transport does not send 200 and failover can retry it.
func TestErrorAfterOK(t *testing.T) {
	const idle = 200 * time.Millisecond
	stall := func(body string) bedrocktest.Reply { return bedrocktest.Reply{Body: []byte(body), Stall: true} }
	tests := []struct {
		name  string
		reply bedrocktest.Reply
		call  func(*Provider) error
		want  int
	}{
		{"messages stall", stall(`{"id":`), messagesCall, http.StatusGatewayTimeout},
		{"chat stall", stall(`{"output":`), chatCall, http.StatusGatewayTimeout},
		{"chat bad JSON", bedrocktest.JSON(`{"output":`), chatCall, http.StatusBadGateway},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply { return tt.reply })
			cfg := s.AWSConfig("us-east-1")
			cfg.HTTPClient = provider.NewHTTPClient(idle)
			p, err := NewFromConfig(Config{AWS: cfg, Models: map[string]ModelConfig{"claude": {ID: "us.anthropic.claude-sonnet-5-5"}}})
			if err != nil {
				t.Fatal(err)
			}
			var pe *provider.ProviderError
			if err := tt.call(p); !errors.As(err, &pe) || pe.StatusCode != tt.want {
				t.Fatalf("error = %v, want a ProviderError with status %d", err, tt.want)
			}
		})
	}
}

func messagesCall(p *Provider) error {
	_, err := p.HandleAnthropicNative(context.Background(), []byte(`{"model":"claude","max_tokens":8,"messages":[]}`), http.Header{})
	return err
}

func chatCall(p *Provider) error {
	_, err := p.ChatCompletion(context.Background(), &provider.ChatRequest{
		Model:   "claude",
		RawBody: []byte(`{"model":"claude","messages":[{"role":"user","content":"hi"}]}`),
	})
	return err
}

// Verify that the Provider implements AnthropicNativeHandler at compile time.
var _ provider.AnthropicNativeHandler = (*Provider)(nil)

var _ provider.EmbeddingProvider = (*Provider)(nil)

// mockProvider builds a provider from cfg with its AWS config pointed at s.
func mockProvider(t *testing.T, s *bedrocktest.Server, cfg Config) *Provider {
	t.Helper()
	cfg.AWS = s.AWSConfig("us-east-1")
	p, err := NewFromConfig(cfg)
	if err != nil {
		t.Fatalf("NewFromConfig: %v", err)
	}
	return p
}

const messageReply = `{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":1}}`

func TestHandleAnthropicNativeTargets(t *testing.T) {
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply { return bedrocktest.JSON(messageReply) })
	p := mockProvider(t, s, Config{
		ModelMap: map[string]string{"my-claude": "anthropic.my-claude-v7:0"},
		Models: map[string]ModelConfig{
			"claude-west": {ID: "us.anthropic.claude-sonnet-5-5", Region: "us-west-2"},
			"claude-app":  {ID: "anthropic.claude-sonnet-5-5", InferenceProfile: testProfileARN, Region: "us-west-2"},
		},
	})
	tests := []struct {
		model, modelID, region string
	}{
		{"claude-west", "us.anthropic.claude-sonnet-5-5", "us-west-2"},
		{"claude-app", testProfileARN, "us-west-2"},
		{"my-claude", "anthropic.my-claude-v7:0", "us-east-1"},
		{"claude-x-1", "anthropic.claude-x-1-v1:0", "us-east-1"},
	}
	for _, tt := range tests {
		resp, err := p.HandleAnthropicNative(context.Background(), []byte(`{"model":"`+tt.model+`","max_tokens":8,"messages":[]}`), nil)
		if err != nil {
			t.Fatalf("%s: %v", tt.model, err)
		}
		body, _ := io.ReadAll(resp.Body)
		if resp.StatusCode != http.StatusOK || string(body) != messageReply {
			t.Errorf("%s: %d %s", tt.model, resp.StatusCode, body)
		}
		calls := s.Calls()
		c := calls[len(calls)-1]
		if c.Operation != bedrocktest.OpInvokeModel || c.ModelID != tt.modelID || c.Region != tt.region {
			t.Errorf("%s: call = %s %q in %q, want %q in %q", tt.model, c.Operation, c.ModelID, c.Region, tt.modelID, tt.region)
		}
		if strings.Contains(string(c.Body), `"model"`) || !strings.Contains(string(c.Body), `"anthropic_version":"bedrock-2023-05-31"`) {
			t.Errorf("%s: body = %s", tt.model, c.Body)
		}
	}
}

func TestHandleAnthropicNativeStreamThroughAlias(t *testing.T) {
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.Stream(
			bedrocktest.Chunk(`{"type":"message_start","message":{"usage":{"input_tokens":3}}}`),
			bedrocktest.Chunk(`{"type":"message_stop"}`),
		)
	})
	p := mockProvider(t, s, Config{Models: map[string]ModelConfig{"c": {ID: "anthropic.claude-sonnet-5-5", Region: "eu-west-1"}}})
	resp, err := p.HandleAnthropicNative(context.Background(), []byte(`{"model":"c","stream":true,"max_tokens":8,"messages":[]}`), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	want := "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3}}}\n\n" +
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
	if string(body) != want {
		t.Errorf("body = %q, want %q", body, want)
	}
	if c := s.Calls(); len(c) != 1 || c[0].Operation != bedrocktest.OpInvokeModelWithResponseStream || c[0].Region != "eu-west-1" {
		t.Errorf("calls = %+v", c)
	}
}

func TestHandleAnthropicNativeUpstreamError(t *testing.T) {
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.Error(http.StatusServiceUnavailable, "ServiceUnavailableException", "down")
	})
	p := mockProvider(t, s, Config{})
	_, err := p.HandleAnthropicNative(context.Background(), []byte(`{"model":"claude-x-1","max_tokens":8,"messages":[]}`), nil)
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("err = %v, want 503 ProviderError", err)
	}
}

// With nothing listening, the SDK error has status 0. Both paths must
// still report 502, which failover and the transport can use.
func TestUpstreamUnreachable(t *testing.T) {
	s := bedrocktest.New(t, nil)
	p := mockProvider(t, s, Config{Models: map[string]ModelConfig{"titan": {ID: "amazon.titan-embed-text-v2:0"}}})
	s.Close()
	ctx := context.Background()
	check := func(what string, err error) {
		t.Helper()
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadGateway {
			t.Errorf("%s: err = %v, want 502 ProviderError", what, err)
		}
	}
	_, err := p.Embeddings(ctx, &provider.EmbeddingRequest{Model: "titan", RawBody: []byte(`{"model":"titan","input":"x"}`)})
	check("embeddings", err)
	_, err = p.HandleAnthropicNative(ctx, []byte(`{"model":"claude-x-1","max_tokens":8,"messages":[]}`), nil)
	check("/v1/messages", err)
	_, err = p.HandleAnthropicNative(ctx, []byte(`{"model":"claude-x-1","stream":true,"max_tokens":8,"messages":[]}`), nil)
	check("/v1/messages stream", err)
}

// The seams are stubs until their tasks fill them: a listed model reaches a
// seam and gets 501; nothing reaches Bedrock.
func TestChatAndEmbeddingsStubs(t *testing.T) {
	s := bedrocktest.New(t, nil)
	p := mockProvider(t, s, Config{Models: map[string]ModelConfig{"nova": {ID: "amazon.nova-2-lite-v1:0"}}})
	ctx := context.Background()
	status := func(err error) int {
		var pe *provider.ProviderError
		if !errors.As(err, &pe) {
			return 0
		}
		return pe.StatusCode
	}

	chat := &provider.ChatRequest{Model: "nova", RawBody: []byte(`{"model":"nova","messages":[]}`)}
	if _, err := p.ChatCompletion(ctx, chat); status(err) != http.StatusBadRequest {
		t.Errorf("ChatCompletion: %v, want 400", err)
	}
	if _, err := p.ChatCompletionStream(ctx, chat); status(err) != http.StatusBadRequest {
		t.Errorf("ChatCompletionStream: %v, want 400", err)
	}

	unlisted := &provider.ChatRequest{Model: "amazon.nova-micro-v1:0"}
	if _, err := p.ChatCompletion(ctx, unlisted); status(err) != http.StatusNotFound {
		t.Errorf("ChatCompletion unlisted: %v, want 404", err)
	}
	if _, err := p.ChatCompletionStream(ctx, unlisted); status(err) != http.StatusNotFound {
		t.Errorf("ChatCompletionStream unlisted: %v, want 404", err)
	}
	if n := len(s.Calls()); n != 0 {
		t.Errorf("upstream calls = %d, want 0", n)
	}
}

func TestConverseGlue(t *testing.T) {
	s := bedrocktest.New(t, func(c bedrocktest.Call) bedrocktest.Reply {
		switch c.Operation {
		case bedrocktest.OpConverse:
			return bedrocktest.JSON(`{"output":{"message":{"role":"assistant","content":[{"text":"hi"}]}},"stopReason":"end_turn","usage":{"inputTokens":3,"outputTokens":1,"totalTokens":4},"metrics":{"latencyMs":1}}`)
		case bedrocktest.OpConverseStream:
			return bedrocktest.Stream(
				bedrocktest.Event("messageStart", `{"role":"assistant"}`),
				bedrocktest.Event("messageStop", `{"stopReason":"end_turn"}`),
			)
		}
		return bedrocktest.Error(http.StatusBadRequest, "ValidationException", "unexpected")
	})
	p := mockProvider(t, s, Config{Models: map[string]ModelConfig{
		"nova": {ID: "amazon.nova-2-lite-v1:0", InferenceProfile: "us.amazon.nova-2-lite-v1:0", Region: "us-west-2"},
	}})
	m, _ := p.resolveModel("nova")
	cr := &converseRequest{Messages: []types.Message{{
		Role:    types.ConversationRoleUser,
		Content: []types.ContentBlock{&types.ContentBlockMemberText{Value: "hello"}},
	}}}

	out, err := converse(context.Background(), m, cr)
	if err != nil {
		t.Fatalf("converse: %v", err)
	}
	if out.StopReason != types.StopReasonEndTurn {
		t.Errorf("stop reason = %q", out.StopReason)
	}
	so, err := converseStream(context.Background(), m, cr)
	if err != nil {
		t.Fatalf("converseStream: %v", err)
	}
	n := 0
	for range so.GetStream().Events() {
		n++
	}
	_ = so.GetStream().Close()
	if n != 2 || so.GetStream().Err() != nil {
		t.Errorf("events = %d, err = %v", n, so.GetStream().Err())
	}

	calls := s.Calls()
	if len(calls) != 2 || calls[0].Operation != bedrocktest.OpConverse || calls[1].Operation != bedrocktest.OpConverseStream {
		t.Fatalf("calls = %+v", calls)
	}
	for _, c := range calls {
		if c.ModelID != "us.amazon.nova-2-lite-v1:0" || c.Region != "us-west-2" || !strings.Contains(string(c.Body), `"hello"`) {
			t.Errorf("call = %s %q in %q: %s", c.Operation, c.ModelID, c.Region, c.Body)
		}
	}

	s.SetHandler(func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.Error(http.StatusTooManyRequests, "ThrottlingException", "slow down")
	})
	for name, call := range map[string]func() error{
		"converse":       func() error { _, err := converse(context.Background(), m, cr); return err },
		"converseStream": func() error { _, err := converseStream(context.Background(), m, cr); return err },
	} {
		var pe *provider.ProviderError
		if err := call(); !errors.As(err, &pe) || pe.StatusCode != http.StatusTooManyRequests || !strings.Contains(pe.Message, "slow down") {
			t.Errorf("%s: err = %v, want 429 ProviderError", name, err)
		}
	}
}

func TestInputTokenCount(t *testing.T) {
	s := bedrocktest.New(t, nil)
	p := mockProvider(t, s, Config{})
	invokeWith := func(header string) (int, bool) {
		s.SetHandler(func(bedrocktest.Call) bedrocktest.Reply {
			r := bedrocktest.JSON(`{"embeddings":[[0.5]]}`)
			if header != "" {
				r.Header = http.Header{"X-Amzn-Bedrock-Input-Token-Count": {header}}
			}
			return r
		})
		out, err := p.defaultClient.InvokeModel(context.Background(), &bedrockruntime.InvokeModelInput{
			ModelId: aws.String("cohere.embed-v4:0"),
			Body:    []byte(`{"texts":["a"]}`),
		})
		if err != nil {
			t.Fatal(err)
		}
		return inputTokenCount(out.ResultMetadata)
	}
	if n, ok := invokeWith(""); ok {
		t.Errorf("no header: got %d, true", n)
	}
	if n, ok := invokeWith("7"); !ok || n != 7 {
		t.Errorf("header 7: got %d, %v", n, ok)
	}
	if _, ok := invokeWith("x"); ok {
		t.Error("non-numeric header: ok = true")
	}
}
