//go:build integration

package integration

import (
	"net/http"
	"strings"
	"testing"

	"github.com/temikus/butter/internal/provider/bedrock"
	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
)

// /v1/messages on Bedrock: the real provider and AWS SDK against the
// bedrocktest mock. The region is read from the SigV4 credential scope.

const bedrockMessageReply = `{"id":"msg_b","type":"message","role":"assistant","model":"claude","content":[{"type":"text","text":"Hello!"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":5}}`

const bedrockProfileARN = "arn:aws:bedrock:us-west-2:111122223333:application-inference-profile/EXAMPLE"

func newBedrockMock(t *testing.T) *bedrocktest.Server {
	return bedrocktest.New(t, func(c bedrocktest.Call) bedrocktest.Reply {
		switch c.Operation {
		case bedrocktest.OpInvokeModel:
			return bedrocktest.JSON(bedrockMessageReply)
		case bedrocktest.OpInvokeModelWithResponseStream:
			return bedrocktest.Stream(
				bedrocktest.Chunk(`{"type":"message_start","message":{"id":"msg_s","type":"message","role":"assistant","usage":{"input_tokens":10,"output_tokens":0}}}`),
				bedrocktest.Chunk(`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello!"}}`),
				bedrocktest.Chunk(`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}`),
				bedrocktest.Chunk(`{"type":"message_stop"}`),
			)
		}
		return bedrocktest.Error(http.StatusBadRequest, "ValidationException", "unexpected "+c.Operation)
	})
}

func onlyBedrockCall(t *testing.T, s *bedrocktest.Server) bedrocktest.Call {
	t.Helper()
	calls := s.Calls()
	if len(calls) != 1 {
		t.Fatalf("bedrock calls = %d, want 1: %+v", len(calls), calls)
	}
	return calls[0]
}

// A config with no models: model_map, then the convention, in the provider
// region, as before aliases existed.
func TestBedrockMessages_NoModels(t *testing.T) {
	tests := []struct{ model, modelID string }{
		{"my-claude", "anthropic.my-claude-v7:0"},
		{"claude-3-5-haiku-20241022", "anthropic.claude-3-5-haiku-20241022-v1:0"},
		{"claude-x-1", "anthropic.claude-x-1-v1:0"},
	}
	for _, tt := range tests {
		t.Run(tt.model, func(t *testing.T) {
			mock := newBedrockMock(t)
			butter := newServerCfg().
				withBedrock(bedrock.Config{
					AWS:      mock.AWSConfig("eu-west-1"),
					ModelMap: map[string]string{"my-claude": "anthropic.my-claude-v7:0"},
				}).
				withDefault("bedrock").
				build(t)

			status, body := post(t, butter.URL+"/v1/messages",
				`{"model":"`+tt.model+`","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`, nil)
			if status != http.StatusOK || string(body) != bedrockMessageReply {
				t.Fatalf("status %d: %s", status, body)
			}
			c := onlyBedrockCall(t, mock)
			if c.Operation != bedrocktest.OpInvokeModel || c.ModelID != tt.modelID || c.Region != "eu-west-1" {
				t.Errorf("call = %s %q in %q, want InvokeModel %q in eu-west-1", c.Operation, c.ModelID, c.Region, tt.modelID)
			}
			if strings.Contains(string(c.Body), `"model"`) || !strings.Contains(string(c.Body), `"anthropic_version":"bedrock-2023-05-31"`) {
				t.Errorf("body = %s", c.Body)
			}
		})
	}
}

// An alias under models wins over model_map: its ID or inference profile, in its region.
func TestBedrockMessages_Alias(t *testing.T) {
	tests := []struct {
		model, modelID, region string
	}{
		{"claude-sonnet", "us.anthropic.claude-sonnet-5-5", "us-east-1"},
		{"claude-west", bedrockProfileARN, "us-west-2"},
		{"unlisted-falls-back", "anthropic.unlisted-falls-back-v1:0", "us-east-1"},
	}
	for _, tt := range tests {
		t.Run(tt.model, func(t *testing.T) {
			mock := newBedrockMock(t)
			butter := newServerCfg().
				withBedrock(bedrock.Config{
					AWS:      mock.AWSConfig("us-east-1"),
					Region:   "us-east-1",
					ModelMap: map[string]string{"claude-sonnet": "anthropic.loses-to-alias-v1:0"},
					Models: map[string]bedrock.ModelConfig{
						"claude-sonnet": {ID: "us.anthropic.claude-sonnet-5-5"},
						"claude-west":   {ID: "anthropic.claude-sonnet-5-5", InferenceProfile: bedrockProfileARN, Region: "us-west-2"},
					},
				}).
				withModel(tt.model, "bedrock").
				build(t)

			status, body := post(t, butter.URL+"/v1/messages",
				`{"model":"`+tt.model+`","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`, nil)
			if status != http.StatusOK {
				t.Fatalf("status %d: %s", status, body)
			}
			if c := onlyBedrockCall(t, mock); c.ModelID != tt.modelID || c.Region != tt.region {
				t.Errorf("call = %q in %q, want %q in %q", c.ModelID, c.Region, tt.modelID, tt.region)
			}
		})
	}
}

func TestBedrockMessages_StreamThroughAlias(t *testing.T) {
	mock := newBedrockMock(t)
	butter := newServerCfg().
		withBedrock(bedrock.Config{
			AWS:    mock.AWSConfig("us-east-1"),
			Models: map[string]bedrock.ModelConfig{"claude-eu": {ID: "eu.anthropic.claude-sonnet-5-5", Region: "eu-central-1"}},
		}).
		withDefault("bedrock").
		build(t)

	status, body := post(t, butter.URL+"/v1/messages",
		`{"model":"claude-eu","stream":true,"max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`, nil)
	if status != http.StatusOK {
		t.Fatalf("status %d: %s", status, body)
	}
	for _, want := range []string{
		"event: message_start\ndata: ",
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello!\"}}\n\n",
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
	} {
		if !strings.Contains(string(body), want) {
			t.Errorf("stream body lacks %q:\n%s", want, body)
		}
	}
	c := onlyBedrockCall(t, mock)
	if c.Operation != bedrocktest.OpInvokeModelWithResponseStream || c.ModelID != "eu.anthropic.claude-sonnet-5-5" || c.Region != "eu-central-1" {
		t.Errorf("call = %s %q in %q", c.Operation, c.ModelID, c.Region)
	}
}

// Bedrock's 503 is retried, then the next provider serves the request.
func TestBedrockMessages_FailoverThroughAlias(t *testing.T) {
	mock := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.Error(http.StatusServiceUnavailable, "ServiceUnavailableException", "down")
	})
	anthropicMock := mockAnthropic(t, nil)
	butter := newServerCfg().
		withBedrock(bedrock.Config{
			AWS:    mock.AWSConfig("us-east-1"),
			Models: map[string]bedrock.ModelConfig{"claude-coach": {ID: "us.anthropic.claude-sonnet-5-5", Region: "us-west-2"}},
		}).
		withProvider("anthropic", anthropicMock.URL).
		withModel("claude-coach", "bedrock", "anthropic").
		withFailover().
		build(t)

	status, body := post(t, butter.URL+"/v1/messages",
		`{"model":"claude-coach","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`, nil)
	if status != http.StatusOK {
		t.Fatalf("status %d: %s", status, body)
	}
	calls := mock.Calls()
	if len(calls) != 3 { // MaxRetries 2: three attempts
		t.Errorf("bedrock calls = %d, want 3", len(calls))
	}
	for _, c := range calls {
		if c.Region != "us-west-2" || c.ModelID != "us.anthropic.claude-sonnet-5-5" {
			t.Errorf("call = %q in %q", c.ModelID, c.Region)
		}
	}
}
