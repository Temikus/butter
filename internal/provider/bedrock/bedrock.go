package bedrock

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"

	"github.com/temikus/butter/internal/provider"
)

// defaultModelMap maps Anthropic model IDs to Bedrock model IDs.
// Users can override or extend via the model_map config field.
var defaultModelMap = map[string]string{
	"claude-opus-4-20250514":     "anthropic.claude-opus-4-20250514-v1:0",
	"claude-sonnet-4-20250514":   "anthropic.claude-sonnet-4-20250514-v1:0",
	"claude-3-5-sonnet-20241022": "anthropic.claude-3-5-sonnet-20241022-v2:0",
	"claude-3-5-sonnet-20240620": "anthropic.claude-3-5-sonnet-20240620-v1:0",
	"claude-3-5-haiku-20241022":  "anthropic.claude-3-5-haiku-20241022-v1:0",
	"claude-3-opus-20240229":     "anthropic.claude-3-opus-20240229-v1:0",
	"claude-3-sonnet-20240229":   "anthropic.claude-3-sonnet-20240229-v1:0",
	"claude-3-haiku-20240307":    "anthropic.claude-3-haiku-20240307-v1:0",
}

// Provider is the AWS Bedrock provider: Anthropic Messages on /v1/messages
// (InvokeModel), chat through Converse and embeddings through InvokeModel.
type Provider struct {
	modelMap      map[string]string // /v1/messages: Anthropic ID -> Bedrock ID
	defaultRegion string
	defaultClient *bedrockruntime.Client
	clients       map[string]*bedrockruntime.Client // by region; shared by aliases
	models        map[string]*model                 // by alias

	allowUnlisted    bool
	unlistedDefaults model // provider-level values for unlisted names
}

// New creates a provider with no aliases, for /v1/messages only. The
// awsCfg should be loaded via config.LoadDefaultConfig with the region and
// credentials to use.
func New(awsCfg aws.Config, modelOverrides map[string]string) *Provider {
	// Without Region or Models, NewFromConfig has nothing to reject.
	p, err := NewFromConfig(Config{AWS: awsCfg, ModelMap: modelOverrides})
	if err != nil {
		panic("bedrock.New: " + err.Error())
	}
	return p
}

// NewFromConfig validates cfg and builds one client per region in use.
func NewFromConfig(cfg Config) (*Provider, error) {
	region := cfg.AWS.Region
	if cfg.Region != "" {
		if !validRegion(cfg.Region) {
			return nil, fmt.Errorf("region %q is not a valid AWS region", cfg.Region)
		}
		region = cfg.Region
	}

	// Merge default map with overrides (overrides take precedence).
	merged := make(map[string]string, len(defaultModelMap)+len(cfg.ModelMap))
	for k, v := range defaultModelMap {
		merged[k] = v
	}
	for k, v := range cfg.ModelMap {
		merged[k] = v
	}

	p := &Provider{
		modelMap:      merged,
		defaultRegion: region,
		clients:       make(map[string]*bedrockruntime.Client),
		allowUnlisted: cfg.AllowUnlistedModels,
	}
	p.defaultClient = p.client(cfg.AWS, region)
	if err := p.buildModels(cfg); err != nil {
		return nil, err
	}
	return p, nil
}

func (p *Provider) Name() string { return "bedrock" }

// SupportsOperation reports chat and embeddings. /v1/messages goes through
// the AnthropicNativeHandler interface instead.
func (p *Provider) SupportsOperation(op provider.Operation) bool {
	switch op {
	case provider.OpChatCompletion, provider.OpChatCompletionStream, provider.OpEmbeddings:
		return true
	}
	return false
}

// MapModel converts an Anthropic model ID to a Bedrock model ID.
// Checks the explicit model map first, then falls back to a convention-based
// mapping (anthropic.{model}-v1:0).
func (p *Provider) MapModel(model string) string {
	if mapped, ok := p.modelMap[model]; ok {
		return mapped
	}
	// Convention fallback: prepend anthropic. prefix and append -v1:0
	return "anthropic." + model + "-v1:0"
}

// HandleAnthropicNative processes an Anthropic Messages API request by forwarding
// it to Bedrock's InvokeModel (or InvokeModelWithResponseStream for streaming).
// The response is returned in Anthropic Messages API format. For streaming,
// the response body is SSE (text/event-stream) converted from Bedrock's
// event-stream binary framing.
func (p *Provider) HandleAnthropicNative(ctx context.Context, body []byte, _ http.Header) (*http.Response, error) {
	// Extract model and stream from the request body.
	var partial struct {
		Model  string `json:"model"`
		Stream bool   `json:"stream"`
	}
	if err := json.Unmarshal(body, &partial); err != nil {
		return nil, fmt.Errorf("parsing request body: %w", err)
	}

	client, bedrockModel := p.messagesTarget(partial.Model)

	// Bedrock requires anthropic_version but rejects model/stream in the body.
	body = prepareBedrockBody(body)

	if partial.Stream {
		return invokeStream(ctx, client, bedrockModel, body)
	}
	return invoke(ctx, client, bedrockModel, body)
}

// prepareBedrockBody transforms an Anthropic Messages API body for Bedrock:
// strips "model" and "stream" (handled by SDK params) and ensures
// "anthropic_version" is present.
func prepareBedrockBody(body []byte) []byte {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(body, &raw); err != nil {
		return body
	}
	delete(raw, "model")
	delete(raw, "stream")
	if _, ok := raw["anthropic_version"]; !ok {
		raw["anthropic_version"] = json.RawMessage(`"bedrock-2023-05-31"`)
	}
	out, err := json.Marshal(raw)
	if err != nil {
		return body
	}
	return out
}

// invoke handles non-streaming InvokeModel calls.
func invoke(ctx context.Context, client *bedrockruntime.Client, modelID string, body []byte) (*http.Response, error) {
	output, err := client.InvokeModel(ctx, &bedrockruntime.InvokeModelInput{
		ModelId:     aws.String(modelID),
		Body:        body,
		ContentType: aws.String("application/json"),
		Accept:      aws.String("application/json"),
	})
	if err != nil {
		return nil, awsError(err)
	}

	return &http.Response{
		StatusCode: 200,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(bytes.NewReader(output.Body)),
	}, nil
}

// invokeStream handles streaming InvokeModelWithResponseStream calls.
// It converts Bedrock's event-stream binary framing to SSE text format.
func invokeStream(ctx context.Context, client *bedrockruntime.Client, modelID string, body []byte) (*http.Response, error) {
	output, err := client.InvokeModelWithResponseStream(ctx, &bedrockruntime.InvokeModelWithResponseStreamInput{
		ModelId:     aws.String(modelID),
		Body:        body,
		ContentType: aws.String("application/json"),
		Accept:      aws.String("application/json"),
	})
	if err != nil {
		return nil, awsError(err)
	}

	pr, pw := io.Pipe()
	go func() {
		defer func() { _ = pw.Close() }()
		events := output.GetStream().Events()
		for {
			select {
			case <-ctx.Done():
				_ = output.GetStream().Close()
				pw.CloseWithError(ctx.Err())
				return
			case event, ok := <-events:
				if !ok {
					// Channel closed — check for stream errors.
					if err := output.GetStream().Err(); err != nil {
						pw.CloseWithError(err)
					}
					return
				}
				switch v := event.(type) {
				case *types.ResponseStreamMemberChunk:
					// Each chunk contains an Anthropic streaming event JSON.
					// Extract the event type and re-emit as SSE text.
					var evt struct {
						Type string `json:"type"`
					}
					if err := json.Unmarshal(v.Value.Bytes, &evt); err != nil {
						pw.CloseWithError(fmt.Errorf("parsing event type: %w", err))
						return
					}
					_, err := fmt.Fprintf(pw, "event: %s\ndata: %s\n\n", evt.Type, string(v.Value.Bytes))
					if err != nil {
						pw.CloseWithError(err)
						return
					}
				}
			}
		}
	}()

	return &http.Response{
		StatusCode: 200,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       pr,
	}, nil
}

func (p *Provider) Passthrough(_ context.Context, _, _ string, _ io.Reader, _ http.Header) (*http.Response, error) {
	return nil, fmt.Errorf("bedrock: Passthrough not implemented; use HandleAnthropicNative")
}

// awsError maps an AWS SDK error to a ProviderError with the upstream
// status, so failover and retry see 429 and 5xx as for other providers.
func awsError(err error) error {
	return &provider.ProviderError{StatusCode: errorStatusCode(err), Message: err.Error()}
}

// errorStatusCode extracts an HTTP status code from an AWS SDK error: the
// upstream's error status, else 504 for a timeout and 502 for the rest.
func errorStatusCode(err error) int {
	// AWS SDK errors implement smithy.APIError wrapping an HTTP response.
	type httpErr interface {
		HTTPStatusCode() int
	}
	var he httpErr
	if errors.As(err, &he) && he.HTTPStatusCode() >= 400 {
		return he.HTTPStatusCode()
	}
	// No error status: a transport failure (status 0) or a failure after a
	// 2xx/3xx reply (bad JSON, a stalled body). Passing 200 on would send
	// the client a success and skip failover.
	var te interface{ Timeout() bool }
	if errors.As(err, &te) && te.Timeout() {
		return http.StatusGatewayTimeout // includes the shared client's idle timeout
	}
	return http.StatusBadGateway
}
