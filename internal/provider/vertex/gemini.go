package vertex

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"slices"

	"github.com/temikus/butter/internal/provider"
)

var _ provider.Provider = (*Provider)(nil)

// ChatCompletion sends OpenAI-format chat to the alias's location: Claude
// through claudeChat, every other publisher through Vertex's
// OpenAI-compatible endpoint.
func (p *Provider) ChatCompletion(ctx context.Context, req *provider.ChatRequest) (*provider.ChatResponse, error) {
	m, err := p.resolveModel(req.Model)
	if err != nil {
		return nil, err
	}
	if m.publisher == "anthropic" {
		return p.claudeChat(ctx, req, m)
	}
	out, err := p.prepareChat(req, m)
	if err != nil {
		return nil, err
	}
	resp, err := m.loc.compat.ChatCompletion(ctx, out)
	if err != nil {
		return nil, err
	}
	resp.RawBody = patchBlockedMessage(resp.RawBody)
	return resp, nil
}

// ChatCompletionStream is ChatCompletion for SSE. Chunks from the
// OpenAI-compatible endpoint relay as returned by openaicompat; only a
// blocked chunk is rewritten.
func (p *Provider) ChatCompletionStream(ctx context.Context, req *provider.ChatRequest) (provider.Stream, error) {
	m, err := p.resolveModel(req.Model)
	if err != nil {
		return nil, err
	}
	if m.publisher == "anthropic" {
		return p.claudeChatStream(ctx, req, m)
	}
	out, err := p.prepareChat(req, m)
	if err != nil {
		return nil, err
	}
	s, err := m.loc.compat.ChatCompletionStream(ctx, out)
	if err != nil {
		return nil, err
	}
	return blockPatchStream{s}, nil
}

// prepareChat returns a copy of req with the rewritten body and the OAuth
// token. req itself is not changed: the engine reuses it across failover
// attempts.
func (p *Provider) prepareChat(req *provider.ChatRequest, m *model) (*provider.ChatRequest, error) {
	body, err := rewriteChatBody(req.RawBody, m)
	if err != nil {
		return nil, err
	}
	tok, err := p.tokens.token()
	if err != nil {
		return nil, err
	}
	out := *req
	out.RawBody = body
	out.APIKey = tok.raw
	return &out, nil
}

// rewriteChatBody sets model to "{publisher}/{id}", removes the alias's
// drop_params and places safety settings where Vertex reads them:
// extra_body.google.safety_settings. Vertex ignores a top-level
// safety_settings field, so it is always removed.
func rewriteChatBody(raw []byte, m *model) ([]byte, error) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil || fields == nil {
		return nil, badBody("must be a JSON object")
	}
	for _, k := range m.dropParams {
		delete(fields, k)
	}
	fields["model"] = m.modelLiteral()
	if err := applySafety(fields, m); err != nil {
		return nil, err
	}
	return json.Marshal(fields)
}

// applySafety implements safety_settings_mode. default: the request's
// Google shape, else its top-level field, else the alias settings.
// enforce: the alias settings replace both request shapes.
func applySafety(fields map[string]json.RawMessage, m *model) error {
	top := fields["safety_settings"]
	delete(fields, "safety_settings")
	extra, google, err := readExtraBody(fields["extra_body"])
	if err != nil {
		return err
	}

	// extraBody is settings already wrapped for a request without extra_body.
	settings, extraBody := m.safety, m.safetyExtraBody()
	switch {
	case m.safetyMode == SafetyModeEnforce: // alias settings, whatever the request has
	case !isNull(google["safety_settings"]):
		return nil
	case !isNull(top):
		settings, extraBody = top, nil
	}

	if settings == nil {
		if _, ok := google["safety_settings"]; !ok {
			return nil
		}
		delete(google, "safety_settings")
	} else {
		if extra == nil {
			// No extra_body in the request, the common case: skip two map marshals.
			if extraBody == nil {
				extraBody = wrapSafety(settings)
			}
			fields["extra_body"] = extraBody
			return nil
		}
		if google == nil {
			google = make(map[string]json.RawMessage, 1)
		}
		google["safety_settings"] = settings
	}
	g, err := json.Marshal(google)
	if err != nil {
		return err
	}
	extra["google"] = g
	e, err := json.Marshal(extra)
	if err != nil {
		return err
	}
	fields["extra_body"] = e
	return nil
}

// wrapSafety returns settings as a whole extra_body value.
func wrapSafety(settings json.RawMessage) json.RawMessage {
	return slices.Concat([]byte(`{"google":{"safety_settings":`), settings, []byte(`}}`))
}

// readExtraBody parses extra_body and extra_body.google. Absent or null
// values give nil maps.
func readExtraBody(raw json.RawMessage) (extra, google map[string]json.RawMessage, err error) {
	if isNull(raw) {
		return nil, nil, nil
	}
	if json.Unmarshal(raw, &extra) != nil || extra == nil {
		return nil, nil, badBody("extra_body must be a JSON object")
	}
	if g := extra["google"]; !isNull(g) {
		if json.Unmarshal(g, &google) != nil || google == nil {
			return nil, nil, badBody("extra_body.google must be a JSON object")
		}
	}
	return extra, google, nil
}

func isNull(raw json.RawMessage) bool {
	raw = bytes.TrimSpace(raw)
	return len(raw) == 0 || bytes.Equal(raw, []byte("null"))
}

func badBody(msg string) error {
	return &provider.ProviderError{StatusCode: http.StatusBadRequest, Message: "vertex: request body " + msg}
}

// A blocked Gemini reply has finish_reason "content_filter" but no message
// (non-stream) or delta (stream) on the choice. Clients read
// choices[0].message.content, so the missing object is added. The byte
// check keeps every other reply free of JSON parsing. Inside a JSON string
// the quotes are escaped, so message text cannot match.
var (
	contentFilterWord = []byte("content_filter")
	sseDataPrefix     = []byte("data: ")
	blockedMessage    = json.RawMessage(`{"role":"assistant","content":null}`)
	blockedDelta      = json.RawMessage(`{}`)
)

// hasContentFilter reports whether b contains "content_filter" with its
// quotes. It searches for the bare word, which is faster than a needle that
// starts with the common '"' byte, and then checks the quotes.
func hasContentFilter(b []byte) bool {
	for {
		i := bytes.Index(b, contentFilterWord)
		if i < 0 {
			return false
		}
		end := i + len(contentFilterWord)
		if i > 0 && b[i-1] == '"' && end < len(b) && b[end] == '"' {
			return true
		}
		b = b[end:]
	}
}

// patchBlockedMessage returns body, or a copy with message added to every
// choice that lacks one when body contains "content_filter".
func patchBlockedMessage(body []byte) []byte {
	if !hasContentFilter(body) {
		return body
	}
	if out, ok := fillChoices(body, "message", blockedMessage); ok {
		return out
	}
	return body
}

// patchBlockedChunk does the same for one SSE "data: " line, adding delta.
func patchBlockedChunk(chunk []byte) []byte {
	if !hasContentFilter(chunk) {
		return chunk
	}
	payload, ok := bytes.CutPrefix(chunk, sseDataPrefix)
	if !ok {
		return chunk
	}
	out, ok := fillChoices(payload, "delta", blockedDelta)
	if !ok {
		return chunk
	}
	return append(append(make([]byte, 0, len(sseDataPrefix)+len(out)), sseDataPrefix...), out...)
}

// fillChoices sets key to value on each choice without it. ok is false when
// doc is not a chat object or nothing changed.
func fillChoices(doc []byte, key string, value json.RawMessage) ([]byte, bool) {
	var top map[string]json.RawMessage
	if json.Unmarshal(doc, &top) != nil {
		return nil, false
	}
	var choices []map[string]json.RawMessage
	if json.Unmarshal(top["choices"], &choices) != nil {
		return nil, false
	}
	changed := false
	for _, c := range choices {
		if c == nil {
			continue
		}
		if _, ok := c[key]; !ok {
			c[key] = value
			changed = true
		}
	}
	if !changed {
		return nil, false
	}
	cb, err := json.Marshal(choices)
	if err != nil {
		return nil, false
	}
	top["choices"] = cb
	out, err := json.Marshal(top)
	if err != nil {
		return nil, false
	}
	return out, true
}

// blockPatchStream relays chunks one at a time, patching blocked ones.
type blockPatchStream struct{ provider.Stream }

func (s blockPatchStream) Next() ([]byte, error) {
	chunk, err := s.Stream.Next()
	if err != nil {
		return chunk, err
	}
	return patchBlockedChunk(chunk), nil
}
