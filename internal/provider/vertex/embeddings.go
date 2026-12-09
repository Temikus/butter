package vertex

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strconv"

	"github.com/temikus/butter/internal/provider"
)

var _ provider.EmbeddingProvider = (*Provider)(nil)

// maxPredictErrorBody caps how much of an upstream error body is kept.
const maxPredictErrorBody = 64 << 10

// Embeddings sends every input of an OpenAI embeddings request to the
// model's :predict endpoint in one call and returns an OpenAI-format body.
func (p *Provider) Embeddings(ctx context.Context, req *provider.EmbeddingRequest) (*provider.EmbeddingResponse, error) {
	m, err := p.resolveModel(req.Model)
	if err != nil {
		return nil, err
	}
	if m.publisher == "anthropic" {
		return nil, &provider.ProviderError{
			StatusCode: http.StatusBadRequest,
			Message:    fmt.Sprintf("vertex provider %q: model %q is a Claude model and has no embeddings", p.name, req.Model),
		}
	}
	body, n, err := buildPredictBody(req.RawBody, m)
	if err != nil {
		return nil, err
	}
	tok, err := p.tokens.token()
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, m.publisherURL("predict"), bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("vertex provider %q: building request: %w", p.name, err)
	}
	httpReq.Header.Set("Authorization", tok.header)
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := p.client.Do(httpReq)
	if err != nil {
		// *url.Error carries the URL only; the token is in a header.
		return nil, p.badGateway("%v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, maxPredictErrorBody))
		status := resp.StatusCode
		if status < 400 {
			status = http.StatusBadGateway
		}
		return nil, &provider.ProviderError{StatusCode: status, Message: string(msg)}
	}
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, p.badGateway("reading predict response: %v", err)
	}
	out, err := translatePredictResponse(raw, req.Model, n)
	if err != nil {
		return nil, p.badGateway("%v", err)
	}
	return &provider.EmbeddingResponse{RawBody: out, StatusCode: resp.StatusCode, Headers: resp.Header}, nil
}

func (p *Provider) badGateway(format string, args ...any) error {
	return &provider.ProviderError{
		StatusCode: http.StatusBadGateway,
		Message:    fmt.Sprintf("vertex provider %q: ", p.name) + fmt.Sprintf(format, args...),
	}
}

// buildPredictBody turns an OpenAI embeddings body into
// {"instances":[{"content":...}],"parameters":{"outputDimensionality":N}}
// and returns the instance count. Only input and dimensions are read, so
// encoding_format and every other field are dropped. Input strings are
// copied as JSON literals, without decoding.
func buildPredictBody(raw []byte, m *model) ([]byte, int, error) {
	var in struct {
		Input      json.RawMessage `json:"input"`
		Dimensions json.RawMessage `json:"dimensions"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return nil, 0, badBody("must be a JSON object")
	}

	var inputs []json.RawMessage
	switch {
	case len(in.Input) > 0 && in.Input[0] == '"':
		inputs = []json.RawMessage{in.Input}
	case len(in.Input) > 0 && in.Input[0] == '[':
		if err := json.Unmarshal(in.Input, &inputs); err != nil {
			return nil, 0, badBody("input is not valid JSON")
		}
		if len(inputs) == 0 {
			return nil, 0, badBody("input must not be an empty array")
		}
		for _, s := range inputs {
			if len(s) == 0 || s[0] != '"' {
				return nil, 0, badBody("input must be a string or an array of strings; Vertex does not take token arrays")
			}
		}
	default:
		return nil, 0, badBody("input must be a string or an array of strings; Vertex does not take token arrays")
	}

	dims := 0
	if !isNull(in.Dimensions) && !slices.Contains(m.dropParams, "dimensions") {
		if json.Unmarshal(in.Dimensions, &dims) != nil || dims <= 0 {
			return nil, 0, badBody("dimensions must be a positive integer")
		}
	}

	size := len(`{"instances":[],"parameters":{"outputDimensionality":}}`) + 20
	for _, s := range inputs {
		size += len(`{"content":},`) + len(s)
	}
	out := make([]byte, 0, size)
	out = append(out, `{"instances":[`...)
	for i, s := range inputs {
		if i > 0 {
			out = append(out, ',')
		}
		out = append(out, `{"content":`...)
		out = append(out, s...)
		out = append(out, '}')
	}
	out = append(out, ']')
	if dims > 0 {
		out = append(out, `,"parameters":{"outputDimensionality":`...)
		out = strconv.AppendInt(out, int64(dims), 10)
		out = append(out, '}')
	}
	out = append(out, '}')
	return out, len(inputs), nil
}

type predictResponse struct {
	Predictions []struct {
		Embeddings struct {
			Values     json.RawMessage `json:"values"`
			Statistics struct {
				TokenCount float64 `json:"token_count"`
			} `json:"statistics"`
		} `json:"embeddings"`
	} `json:"predictions"`
}

// translatePredictResponse builds the OpenAI embeddings body from a
// :predict reply with want predictions, in input order. Values arrays are
// copied as bytes. prompt_tokens sums statistics.token_count.
func translatePredictResponse(raw []byte, alias string, want int) ([]byte, error) {
	var pr predictResponse
	if err := json.Unmarshal(raw, &pr); err != nil {
		return nil, fmt.Errorf("predict response is not valid JSON: %v", err)
	}
	if len(pr.Predictions) != want {
		return nil, fmt.Errorf("predict returned %d predictions for %d inputs", len(pr.Predictions), want)
	}
	name, err := json.Marshal(alias)
	if err != nil {
		return nil, err
	}

	size := len(`{"object":"list","data":[],"model":,"usage":{"prompt_tokens":,"total_tokens":}}`) + len(name) + 40
	for _, pred := range pr.Predictions {
		size += len(`{"object":"embedding","index":,"embedding":},`) + 10 + len(pred.Embeddings.Values)
	}
	out := make([]byte, 0, size)
	out = append(out, `{"object":"list","data":[`...)
	var tokens float64
	for i, pred := range pr.Predictions {
		v := pred.Embeddings.Values
		if len(v) == 0 || v[0] != '[' {
			return nil, fmt.Errorf("prediction %d has no embeddings.values array", i)
		}
		if i > 0 {
			out = append(out, ',')
		}
		out = append(out, `{"object":"embedding","index":`...)
		out = strconv.AppendInt(out, int64(i), 10)
		out = append(out, `,"embedding":`...)
		out = append(out, v...)
		out = append(out, '}')
		tokens += pred.Embeddings.Statistics.TokenCount
	}
	out = append(out, `],"model":`...)
	out = append(out, name...)
	out = append(out, `,"usage":{"prompt_tokens":`...)
	out = strconv.AppendInt(out, int64(tokens), 10)
	out = append(out, `,"total_tokens":`...)
	out = strconv.AppendInt(out, int64(tokens), 10)
	out = append(out, `}}`...)
	return out, nil
}
