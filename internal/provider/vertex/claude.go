package vertex

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"

	"github.com/temikus/butter/internal/provider"
)

var _ provider.AnthropicNativeHandler = (*Provider)(nil)

// anthropicVersion is the anthropic_version Vertex requires in the body.
const anthropicVersion = "vertex-2023-10-16"

// claudeVersion is anthropicVersion as a JSON value. Shared by every
// request; do not modify it.
var claudeVersion = json.RawMessage(`"` + anthropicVersion + `"`)

// HandleAnthropicNative sends an Anthropic Messages request to Claude on
// Vertex (rawPredict, or streamRawPredict when stream is true). The
// response is Anthropic JSON or SSE already, so a 2xx body is returned
// open and unchanged. Only anthropic-beta is taken from headers.
func (p *Provider) HandleAnthropicNative(ctx context.Context, body []byte, headers http.Header) (*http.Response, error) {
	url, out, err := p.prepareClaude(body)
	if err != nil {
		return nil, err
	}
	return p.sendClaude(ctx, url, out, headers.Values("Anthropic-Beta"))
}

// sendClaude posts a Messages body to a Claude predict URL with the
// provider's token and the anthropic-beta values in beta. A non-2xx answer
// is a ProviderError with its status; a 2xx body is returned open.
func (p *Provider) sendClaude(ctx context.Context, url string, body []byte, beta []string) (*http.Response, error) {
	tok, err := p.tokens.token()
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("vertex provider %q: building request: %w", p.name, err)
	}
	req.Header.Set("Authorization", tok.header)
	req.Header.Set("Content-Type", "application/json")
	for _, v := range beta {
		req.Header.Add("Anthropic-Beta", v)
	}

	resp, err := p.client.Do(req)
	if err != nil {
		// *url.Error carries the URL only; the token is in a header.
		return nil, &provider.ProviderError{
			StatusCode: http.StatusBadGateway,
			Message:    fmt.Sprintf("vertex provider %q: %v", p.name, err),
		}
	}
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		defer func() { _ = resp.Body.Close() }()
		return nil, upstreamError(resp)
	}
	return resp, nil
}

// prepareClaude parses body once and returns the upstream URL and the
// rewritten body: model removed, anthropic_version added when absent,
// drop_params fields removed. stream is kept. body is not modified.
func (p *Provider) prepareClaude(body []byte) (string, []byte, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(body, &raw); err != nil {
		return "", nil, p.badRequest("request body must be a JSON object: %v", err)
	}
	var (
		m    *model // set here for a listed alias
		name string
	)
	if plain, ok := plainJSONString(raw["model"]); ok {
		// string(plain) in a map index does not copy.
		if m = p.models[string(plain)]; m != nil {
			name = m.alias
		} else {
			name = string(plain)
		}
	} else {
		name, _ = jsonString(raw["model"]) // "" when not a string
	}
	if name == "" {
		return "", nil, p.badRequest("request body needs a string model")
	}
	// Values in raw are exact literals from a valid document.
	var stream bool
	if s, ok := raw["stream"]; ok {
		switch string(s) {
		case "true":
			stream = true
		case "false", "null":
		default:
			return "", nil, p.badRequest("stream must be a boolean")
		}
	}

	if m == nil {
		var err error
		if m, err = p.resolveModel(name); err != nil {
			return "", nil, err
		}
	}
	if m.publisher != "anthropic" {
		return "", nil, p.badRequest("model %q is publisher %q; /v1/messages serves anthropic models only", name, m.publisher)
	}
	if m.unlisted {
		// resolveModel returns a fresh copy for unlisted names.
		m.id = atDate(m.id)
	}

	delete(raw, "model")
	for _, k := range m.dropParams {
		delete(raw, k)
	}
	if _, ok := raw["anthropic_version"]; !ok {
		raw["anthropic_version"] = claudeVersion
	}
	out, err := json.Marshal(raw)
	if err != nil {
		return "", nil, p.badRequest("re-encoding request body: %v", err)
	}
	return m.predictURL(stream), out, nil
}

func (p *Provider) badRequest(format string, args ...any) error {
	return &provider.ProviderError{
		StatusCode: http.StatusBadRequest,
		Message:    fmt.Sprintf("vertex provider %q: ", p.name) + fmt.Sprintf(format, args...),
	}
}

// jsonString decodes a JSON string literal, skipping the decoder when it
// has no escapes.
func jsonString(v json.RawMessage) (string, bool) {
	if s, ok := plainJSONString(v); ok {
		return string(s), true
	}
	var s string
	if err := json.Unmarshal(v, &s); err != nil {
		return "", false
	}
	return s, true
}

// plainJSONString returns the bytes inside a string literal with no
// escapes, which are the decoded value.
func plainJSONString(v json.RawMessage) ([]byte, bool) {
	if len(v) >= 2 && v[0] == '"' && v[len(v)-1] == '"' && bytes.IndexByte(v, '\\') < 0 {
		return v[1 : len(v)-1], true
	}
	return nil, false
}

// atDate turns an Anthropic dated ID (claude-haiku-4-5-20251001) into the
// Vertex form (claude-haiku-4-5@20251001). Other IDs are returned as is.
func atDate(id string) string {
	const n = len("-20060102")
	if len(id) <= n || id[len(id)-n] != '-' {
		return id
	}
	for i := len(id) - n + 1; i < len(id); i++ {
		if id[i] < '0' || id[i] > '9' {
			return id
		}
	}
	return id[:len(id)-n] + "@" + id[len(id)-n+1:]
}
