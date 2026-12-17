package vertex

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/anthropicchat"
	"github.com/temikus/butter/internal/provider/oaichat"
)

// claudeChat serves OpenAI chat for a Claude alias: the body is translated
// to the Messages API, sent to rawPredict, and the reply translated back.
func (p *Provider) claudeChat(ctx context.Context, req *provider.ChatRequest, m *model) (*provider.ChatResponse, error) {
	body, _, err := p.buildClaudeChat(req, m, false)
	if err != nil {
		return nil, err
	}
	resp, err := p.sendClaude(ctx, m.predictURL(false), body, nil)
	if err != nil {
		return nil, p.chatUpstreamError(err)
	}
	defer func() { _ = resp.Body.Close() }()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, &provider.ProviderError{
			StatusCode: http.StatusBadGateway,
			Message:    fmt.Sprintf("vertex provider %q: reading the response: %v", p.name, err),
		}
	}
	out, err := anthropicchat.TranslateResponse(raw, m.alias)
	if err != nil {
		return nil, p.prefixed(err)
	}
	return &provider.ChatResponse{
		RawBody:    out,
		StatusCode: http.StatusOK,
		Headers:    http.Header{"Content-Type": []string{"application/json"}},
	}, nil
}

// claudeChatStream is claudeChat on streamRawPredict. The stream owns the
// upstream body. An error before any content is returned here, so the
// engine can fail over.
func (p *Provider) claudeChatStream(ctx context.Context, req *provider.ChatRequest, m *model) (provider.Stream, error) {
	body, includeUsage, err := p.buildClaudeChat(req, m, true)
	if err != nil {
		return nil, err
	}
	resp, err := p.sendClaude(ctx, m.predictURL(true), body, nil)
	if err != nil {
		return nil, p.chatUpstreamError(err)
	}
	s, err := anthropicchat.OpenStream(ctx, resp.Body, m.alias, includeUsage)
	if err != nil {
		return nil, p.prefixed(err)
	}
	return s, nil
}

// buildClaudeChat returns the Messages body for req. req is not changed.
func (p *Provider) buildClaudeChat(req *provider.ChatRequest, m *model, stream bool) ([]byte, bool, error) {
	opts := m.chat
	if opts == nil {
		// An unlisted name: resolveModel returned a fresh copy.
		m.id = atDate(m.id)
		var err error
		if opts, err = p.claudeChatOptions(m.alias, m.id, ModelConfig{}, m.dropParams); err != nil {
			return nil, false, err
		}
	}
	body, includeUsage, err := anthropicchat.BuildRequest(req.RawBody, opts, stream)
	if err != nil {
		return nil, false, p.prefixed(err)
	}
	return body, includeUsage, nil
}

// claudeChatOptions resolves one Claude alias's chat options. Capabilities
// are read from id. An unlisted name passes an empty mc, which cannot fail.
func (p *Provider) claudeChatOptions(alias, id string, mc ModelConfig, drop []string) (*anthropicchat.RequestOptions, error) {
	opts := &anthropicchat.RequestOptions{
		Version:         anthropicVersion,
		DropParams:      drop,
		RequestPoints:   mc.RequestInjectionPoints,
		Adaptive:        oaichat.ClaudeAtLeast(id, 4, 6),
		ThinkingBudgets: p.budgets,
	}
	switch mc.StructuredOutput {
	case "":
		opts.OutputTool = !oaichat.ClaudeAtLeast(id, 4, 5)
	case "native":
	case "tool":
		opts.OutputTool = true
	default:
		return nil, fmt.Errorf(`structured_output %q is not one of "native", "tool"`, mc.StructuredOutput)
	}
	switch mc.ForcedToolChoice {
	case "", "native":
	case "auto":
		// The structured output fallback needs a forced tool.
		if opts.OutputTool {
			return nil, errors.New(`forced_tool_choice "auto" needs the native structured output path, and this alias uses the tool path (the default for Claude older than 4.5); set structured_output: native`)
		}
		opts.ForcedAuto = true
		p.logger.Info(fmt.Sprintf(`provider %q model %q: forced_tool_choice "auto": a tool_choice of required or a named function is sent as auto`, p.name, alias))
	default:
		return nil, fmt.Errorf(`forced_tool_choice %q is not one of "native", "auto"`, mc.ForcedToolChoice)
	}
	if mc.CacheControlInjectionPoints != nil {
		points, err := oaichat.BuildPoints(anthropicchat.CacheRules, mc.CacheControlInjectionPoints, func(msg string) {
			p.logger.Warn(fmt.Sprintf("provider %q model %q: %s", p.name, alias, msg))
		})
		if err != nil {
			return nil, err
		}
		opts.InjectionPoints = points
	}
	n, err := maxTokensValue(mc.DefaultMaxTokens)
	if err != nil {
		return nil, err
	}
	switch {
	case n > 0:
	case p.defaultMaxTokens > 0:
		n = p.defaultMaxTokens
	default:
		n = oaichat.ClaudeMaxOutput(id)
	}
	opts.DefaultMaxTokens = n
	return opts, nil
}

// warnUnreadableMaxTokens logs once per listed Claude alias whose version
// cannot be read and that has no default_max_tokens: its default is 4096.
func (p *Provider) warnUnreadableMaxTokens(alias, id string, mc ModelConfig) {
	if mc.DefaultMaxTokens != nil || p.defaultMaxTokens > 0 || oaichat.ClaudeAtLeast(id, 4, 0) {
		return
	}
	p.logger.Warn(fmt.Sprintf("provider %q model %q: no Claude 4 version in id %q, so max_tokens is 4096 when the client sends none; set default_max_tokens to change it", p.name, alias, id))
}

// maxTokensValue checks a default_max_tokens value. nil is 0: unset.
func maxTokensValue(v *int) (int32, error) {
	if v == nil {
		return 0, nil
	}
	if *v < 1 || *v > math.MaxInt32 {
		return 0, fmt.Errorf("default_max_tokens is %d; it must be a positive integer up to %d", *v, math.MaxInt32)
	}
	return int32(*v), nil
}

// claudeOnlyKey returns the first Claude chat key mc sets, or "".
func claudeOnlyKey(mc ModelConfig) string {
	switch {
	case mc.StructuredOutput != "":
		return "structured_output"
	case mc.ForcedToolChoice != "":
		return "forced_tool_choice"
	case mc.CacheControlInjectionPoints != nil:
		return "cache_control_injection_points"
	case mc.RequestInjectionPoints:
		return "request_injection_points"
	case mc.DefaultMaxTokens != nil:
		return "default_max_tokens"
	}
	return ""
}

// chatUpstreamError gives a chat client the upstream's error.message, which
// Anthropic and Google error bodies both carry, after the provider name.
// Any other message, and the status, are kept. /v1/messages clients get the
// raw body instead.
func (p *Provider) chatUpstreamError(err error) error {
	var pe *provider.ProviderError
	if !errors.As(err, &pe) {
		return err
	}
	var body struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal([]byte(pe.Message), &body) != nil || body.Error.Message == "" {
		return err
	}
	return &provider.ProviderError{StatusCode: pe.StatusCode, Message: fmt.Sprintf("vertex provider %q: %s", p.name, body.Error.Message)}
}

// prefixed adds the provider name to a translator ProviderError.
func (p *Provider) prefixed(err error) error {
	var pe *provider.ProviderError
	if !errors.As(err, &pe) {
		return err
	}
	return &provider.ProviderError{StatusCode: pe.StatusCode, Message: fmt.Sprintf("vertex provider %q: %s", p.name, pe.Message)}
}
