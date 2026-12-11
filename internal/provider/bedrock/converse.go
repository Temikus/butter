package bedrock

import (
	"context"
	"net/http"

	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"

	"github.com/temikus/butter/internal/provider"
)

// ChatCompletion serves an OpenAI chat request through Converse on the
// alias's region client.
func (p *Provider) ChatCompletion(ctx context.Context, req *provider.ChatRequest) (*provider.ChatResponse, error) {
	m, err := p.resolveModel(req.Model)
	if err != nil {
		return nil, err
	}
	cr, err := buildConverseRequest(req.RawBody, m)
	if err != nil {
		return nil, err
	}
	out, err := converse(ctx, m, cr)
	if err != nil {
		return nil, err
	}
	body, err := translateConverseResponse(out, m)
	if err != nil {
		return nil, err
	}
	return &provider.ChatResponse{
		RawBody:    body,
		StatusCode: http.StatusOK,
		Headers:    http.Header{"Content-Type": []string{"application/json"}},
	}, nil
}

// ChatCompletionStream serves a streaming OpenAI chat request through
// ConverseStream on the alias's region client.
func (p *Provider) ChatCompletionStream(ctx context.Context, req *provider.ChatRequest) (provider.Stream, error) {
	m, err := p.resolveModel(req.Model)
	if err != nil {
		return nil, err
	}
	cr, err := buildConverseRequest(req.RawBody, m)
	if err != nil {
		return nil, err
	}
	out, err := converseStream(ctx, m, cr)
	if err != nil {
		return nil, err
	}
	s, err := newConverseStream(ctx, out, m, cr.IncludeUsage)
	if err != nil {
		_ = out.GetStream().Close()
		return nil, err
	}
	return s, nil
}

func converse(ctx context.Context, m *model, cr *converseRequest) (*bedrockruntime.ConverseOutput, error) {
	// Only a request that offers tools can get a toolUse block back.
	var opts []func(*bedrockruntime.Options)
	if cr.ToolConfig != nil {
		opts = keepBodyOpts
	}
	out, err := m.client.Converse(ctx, cr.converseInput(m.modelID), opts...)
	if err != nil {
		return nil, awsError(err)
	}
	return out, nil
}

func converseStream(ctx context.Context, m *model, cr *converseRequest) (*bedrockruntime.ConverseStreamOutput, error) {
	out, err := m.client.ConverseStream(ctx, cr.converseStreamInput(m.modelID))
	if err != nil {
		return nil, awsError(err)
	}
	return out, nil
}

var keepBodyOpts = []func(*bedrockruntime.Options){keepConverseBody}
