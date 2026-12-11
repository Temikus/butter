package bedrocktest_test

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"

	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
)

const profileARN = "arn:aws:bedrock:us-west-2:111122223333:application-inference-profile/EXAMPLE"

func client(s *bedrocktest.Server, region string) *bedrockruntime.Client {
	return bedrockruntime.NewFromConfig(s.AWSConfig(region))
}

func TestConverseRecordsCall(t *testing.T) {
	s := bedrocktest.New(t, func(c bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.JSON(`{"output":{"message":{"role":"assistant","content":[{"text":"hi"}]}},"stopReason":"end_turn","usage":{"inputTokens":3,"outputTokens":1,"totalTokens":4},"metrics":{"latencyMs":1}}`)
	})
	out, err := client(s, "us-west-2").Converse(context.Background(), &bedrockruntime.ConverseInput{
		ModelId:  aws.String(profileARN),
		Messages: []types.Message{{Role: types.ConversationRoleUser, Content: []types.ContentBlock{&types.ContentBlockMemberText{Value: "hello"}}}},
	})
	if err != nil {
		t.Fatalf("Converse: %v", err)
	}
	if out.StopReason != types.StopReasonEndTurn || aws.ToInt32(out.Usage.InputTokens) != 3 {
		t.Errorf("output not decoded: %+v", out)
	}
	msg, ok := out.Output.(*types.ConverseOutputMemberMessage)
	if !ok || len(msg.Value.Content) != 1 {
		t.Fatalf("output = %#v", out.Output)
	}
	if txt, ok := msg.Value.Content[0].(*types.ContentBlockMemberText); !ok || txt.Value != "hi" {
		t.Errorf("content = %#v", msg.Value.Content[0])
	}

	calls := s.Calls()
	if len(calls) != 1 {
		t.Fatalf("calls = %d, want 1", len(calls))
	}
	c := calls[0]
	if c.Operation != bedrocktest.OpConverse || c.ModelID != profileARN || c.Region != "us-west-2" {
		t.Errorf("call = %+v", c)
	}
	var body struct {
		Messages []struct {
			Role    string           `json:"role"`
			Content []map[string]any `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(c.Body, &body); err != nil || len(body.Messages) != 1 || body.Messages[0].Content[0]["text"] != "hello" {
		t.Errorf("body = %s (%v)", c.Body, err)
	}
}

func TestConverseStreamEvents(t *testing.T) {
	s := bedrocktest.New(t, func(c bedrocktest.Call) bedrocktest.Reply {
		if c.Operation != bedrocktest.OpConverseStream {
			return bedrocktest.Error(http.StatusBadRequest, "ValidationException", "wrong operation "+c.Operation)
		}
		return bedrocktest.Stream(
			bedrocktest.Event("messageStart", `{"role":"assistant"}`),
			bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"text":"Hel"}}`),
			bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"text":"lo"}}`),
			bedrocktest.Event("contentBlockStop", `{"contentBlockIndex":0}`),
			bedrocktest.Event("messageStop", `{"stopReason":"end_turn"}`),
			bedrocktest.Event("metadata", `{"usage":{"inputTokens":3,"outputTokens":2,"totalTokens":5},"metrics":{"latencyMs":1}}`),
		)
	})
	out, err := client(s, "eu-west-1").ConverseStream(context.Background(), &bedrockruntime.ConverseStreamInput{
		ModelId:  aws.String("amazon.nova-2-lite-v1:0"),
		Messages: []types.Message{{Role: types.ConversationRoleUser, Content: []types.ContentBlock{&types.ContentBlockMemberText{Value: "hi"}}}},
	})
	if err != nil {
		t.Fatalf("ConverseStream: %v", err)
	}
	stream := out.GetStream()
	defer func() { _ = stream.Close() }()
	var text strings.Builder
	var stop types.StopReason
	var usage *types.TokenUsage
	for ev := range stream.Events() {
		switch v := ev.(type) {
		case *types.ConverseStreamOutputMemberContentBlockDelta:
			if d, ok := v.Value.Delta.(*types.ContentBlockDeltaMemberText); ok {
				text.WriteString(d.Value)
			}
		case *types.ConverseStreamOutputMemberMessageStop:
			stop = v.Value.StopReason
		case *types.ConverseStreamOutputMemberMetadata:
			usage = v.Value.Usage
		}
	}
	if err := stream.Err(); err != nil {
		t.Fatalf("stream error: %v", err)
	}
	if text.String() != "Hello" || stop != types.StopReasonEndTurn || usage == nil || aws.ToInt32(usage.OutputTokens) != 2 {
		t.Errorf("text %q, stop %q, usage %+v", text.String(), stop, usage)
	}
	if c := s.Calls(); len(c) != 1 || c[0].Region != "eu-west-1" || c[0].ModelID != "amazon.nova-2-lite-v1:0" {
		t.Errorf("calls = %+v", c)
	}
}

func TestStreamException(t *testing.T) {
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.Stream(
			bedrocktest.Event("messageStart", `{"role":"assistant"}`),
			bedrocktest.Exception("throttlingException", "slow down"),
		)
	})
	out, err := client(s, "us-east-1").ConverseStream(context.Background(), &bedrockruntime.ConverseStreamInput{ModelId: aws.String("m")})
	if err != nil {
		t.Fatalf("ConverseStream: %v", err)
	}
	stream := out.GetStream()
	defer func() { _ = stream.Close() }()
	for range stream.Events() {
	}
	var te *types.ThrottlingException
	if err := stream.Err(); !errors.As(err, &te) || !strings.Contains(err.Error(), "slow down") {
		t.Errorf("stream error = %v, want ThrottlingException", err)
	}
}

func TestErrorReply(t *testing.T) {
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.Error(http.StatusTooManyRequests, "ThrottlingException", "too many")
	})
	_, err := client(s, "us-east-1").Converse(context.Background(), &bedrockruntime.ConverseInput{ModelId: aws.String("m")})
	var te *types.ThrottlingException
	if !errors.As(err, &te) {
		t.Fatalf("error = %v, want ThrottlingException", err)
	}
	var he interface{ HTTPStatusCode() int }
	if !errors.As(err, &he) || he.HTTPStatusCode() != http.StatusTooManyRequests {
		t.Errorf("status = %v, want 429", err)
	}
}

func TestInvokeModelWithResponseStreamChunks(t *testing.T) {
	s := bedrocktest.New(t, func(c bedrocktest.Call) bedrocktest.Reply {
		if c.Operation != bedrocktest.OpInvokeModelWithResponseStream {
			return bedrocktest.Error(http.StatusBadRequest, "ValidationException", "wrong operation "+c.Operation)
		}
		return bedrocktest.Stream(bedrocktest.Chunk(`{"type":"message_stop"}`))
	})
	out, err := client(s, "us-east-1").InvokeModelWithResponseStream(context.Background(), &bedrockruntime.InvokeModelWithResponseStreamInput{
		ModelId: aws.String("anthropic.claude-x-v1:0"),
		Body:    []byte(`{}`),
	})
	if err != nil {
		t.Fatalf("InvokeModelWithResponseStream: %v", err)
	}
	stream := out.GetStream()
	defer func() { _ = stream.Close() }()
	var got []string
	for ev := range stream.Events() {
		if v, ok := ev.(*types.ResponseStreamMemberChunk); ok {
			got = append(got, string(v.Value.Bytes))
		}
	}
	if err := stream.Err(); err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0] != `{"type":"message_stop"}` {
		t.Errorf("chunks = %q", got)
	}
}

func TestInvokeModelHeaders(t *testing.T) {
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		r := bedrocktest.JSON(`{"embeddings":[[0.5]]}`)
		r.Header = http.Header{"X-Amzn-Bedrock-Input-Token-Count": {"7"}}
		return r
	})
	out, err := client(s, "us-east-1").InvokeModel(context.Background(), &bedrockruntime.InvokeModelInput{
		ModelId: aws.String("cohere.embed-v4:0"),
		Body:    []byte(`{"texts":["a"]}`),
	})
	if err != nil {
		t.Fatalf("InvokeModel: %v", err)
	}
	if string(out.Body) != `{"embeddings":[[0.5]]}` {
		t.Errorf("body = %s", out.Body)
	}
	if c := s.Calls(); len(c) != 1 || c[0].Operation != bedrocktest.OpInvokeModel || string(c[0].Body) != `{"texts":["a"]}` {
		t.Errorf("calls = %+v", c)
	}
}

func TestStallHoldsReplyOpen(t *testing.T) {
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.Reply{Body: []byte(`{"output":`), Stall: true}
	})
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, s.URL+"/model/m/converse", nil)
	resp, err := s.Client().Do(req)
	if err != nil {
		t.Fatalf("headers did not arrive: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	start := time.Now()
	_, err = io.ReadAll(resp.Body)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("read error = %v, want the client deadline", err)
	}
	if d := time.Since(start); d > bedrocktest.StallLimit/2 {
		t.Errorf("stall did not end with the client: %v", d)
	}
}

func TestSetHandlerAndStopLogging(t *testing.T) {
	s := bedrocktest.New(t, nil)
	_, err := client(s, "us-east-1").Converse(context.Background(), &bedrockruntime.ConverseInput{ModelId: aws.String("m")})
	if err == nil {
		t.Fatal("nil handler: want an error reply")
	}
	s.SetHandler(func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.JSON(`{"output":{"message":{"role":"assistant","content":[]}},"stopReason":"end_turn","usage":{"inputTokens":0,"outputTokens":0,"totalTokens":0},"metrics":{"latencyMs":0}}`)
	})
	s.StopLogging()
	if _, err := client(s, "us-east-1").Converse(context.Background(), &bedrockruntime.ConverseInput{ModelId: aws.String("m")}); err != nil {
		t.Fatalf("Converse after SetHandler: %v", err)
	}
	if n := len(s.Calls()); n != 1 {
		t.Errorf("calls = %d, want 1 (logging stopped after the first)", n)
	}
}

// Neither the handler nor a Calls caller can change a recorded call.
func TestCallsAreCopies(t *testing.T) {
	s := bedrocktest.New(t, func(c bedrocktest.Call) bedrocktest.Reply {
		c.Header.Set("X-Test", "handler")
		c.Body[0] = 'h'
		return bedrocktest.Error(http.StatusBadRequest, "ValidationException", "no")
	})
	_, _ = client(s, "us-east-1").Converse(context.Background(), &bedrockruntime.ConverseInput{ModelId: aws.String("m")})
	got := s.Calls()
	if len(got) != 1 {
		t.Fatalf("calls = %d, want 1", len(got))
	}
	want := string(got[0].Body)
	if got[0].Header.Get("X-Test") != "" || want[0] == 'h' {
		t.Fatalf("handler changed the recorded call: %v %q", got[0].Header, want)
	}
	got[0].Header.Set("X-Test", "caller")
	got[0].Body[0] = 'c'
	again := s.Calls()[0]
	if again.Header.Get("X-Test") != "" || string(again.Body) != want {
		t.Errorf("caller changed the recorded call: %v %q", again.Header, again.Body)
	}
}
