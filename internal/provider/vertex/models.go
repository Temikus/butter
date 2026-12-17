package vertex

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/anthropicchat"
	"github.com/temikus/butter/internal/provider/oaichat"
)

// Values of safety_settings_mode.
const (
	// SafetyModeDefault lets request safety settings win; configured ones
	// apply only when the request has none.
	SafetyModeDefault = "default"
	// SafetyModeEnforce replaces request safety settings with configured ones.
	SafetyModeEnforce = "enforce"
)

// ModelConfig is one client-facing alias. A nil SafetySettings or DropParams
// and an empty Region or SafetySettingsMode inherit the provider value; a
// set value replaces it, so an empty JSON array or slice clears it.
type ModelConfig struct {
	// ID is the upstream model, optionally "publisher/model".
	ID                 string
	Region             string
	SafetySettings     json.RawMessage // JSON array, passed to Google as is
	SafetySettingsMode string
	DropParams         []string

	// Claude chat; set on another publisher they are a startup error.
	// StructuredOutput is "native" or "tool"; empty means tool for Claude
	// older than 4.5. ForcedToolChoice is "native" (default) or "auto".
	// DefaultMaxTokens replaces Config.DefaultMaxTokens.
	StructuredOutput            string
	ForcedToolChoice            string
	CacheControlInjectionPoints []oaichat.InjectionPoint
	RequestInjectionPoints      bool
	DefaultMaxTokens            *int
}

// model is a resolved alias. Listed models are built once in New and shared;
// do not modify one.
type model struct {
	alias      string
	publisher  string // "google", "anthropic" or another Vertex publisher
	id         string // upstream model ID without the publisher
	loc        *location
	safety     json.RawMessage // nil when none configured; never an empty array
	safetyMode string          // SafetyModeDefault or SafetyModeEnforce
	dropParams []string
	unlisted   bool // resolved under allow_unlisted_models; id is the client's name
	// chat is set for a listed Claude alias; an unlisted name builds its
	// own per request.
	chat *anthropicchat.RequestOptions
	// pre is set by precompute; nil means compute per request. A pointer,
	// so the per-request copy for an unlisted name stays small.
	pre *modelBytes
}

// modelBytes are request bytes built once in New. An unlisted name shares
// the provider defaults' copy, which has only safetyExtraBody.
type modelBytes struct {
	safetyExtraBody     json.RawMessage // wrapSafety(safety); nil when safety is nil
	modelJSON           json.RawMessage
	rawPredictURL       string
	streamRawPredictURL string
}

// modelLiteral is the JSON "model" value Vertex's OpenAI endpoint reads.
func (m *model) modelLiteral() json.RawMessage {
	if m.pre != nil && m.pre.modelJSON != nil {
		return m.pre.modelJSON
	}
	// publisher and id are safe path segments, so they need no JSON escaping.
	return json.RawMessage(`"` + m.publisher + "/" + m.id + `"`)
}

// safetyExtraBody is the precomputed wrapSafety(m.safety), or nil.
func (m *model) safetyExtraBody() json.RawMessage {
	if m.pre == nil {
		return nil
	}
	return m.pre.safetyExtraBody
}

// precompute builds m.pre. Call it last: the bytes derive from safety, loc,
// publisher and id. Without an id only safetyExtraBody is set.
func (m *model) precompute() {
	pre := &modelBytes{}
	if m.safety != nil {
		pre.safetyExtraBody = wrapSafety(m.safety)
	}
	if m.id != "" {
		pre.modelJSON = json.RawMessage(`"` + m.publisher + "/" + m.id + `"`)
		pre.rawPredictURL = m.publisherURL("rawPredict")
		pre.streamRawPredictURL = m.publisherURL("streamRawPredict")
	}
	m.pre = pre
}

// splitPublisher reads "publisher/model". A bare claude-* name is
// anthropic; any other bare name is google. Both parts go into URL paths,
// so each must be a safe path segment.
func splitPublisher(name string) (publisher, id string, ok bool) {
	if pub, rest, found := strings.Cut(name, "/"); found {
		return pub, rest, safeSegment(pub) && safeSegment(rest)
	}
	if !safeSegment(name) {
		return "", "", false
	}
	if strings.HasPrefix(name, "claude-") {
		return "anthropic", name, true
	}
	return "google", name, true
}

// safeSegment accepts [A-Za-z0-9._@-]+ except "." and "..". Nothing in it
// can add a path segment, query or fragment to a URL.
func safeSegment(s string) bool {
	if s == "" || s == "." || s == ".." {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z', c >= '0' && c <= '9':
		case c == '.', c == '_', c == '@', c == '-':
		default:
			return false
		}
	}
	return true
}

// resolveModel maps a client model name to its alias. An unlisted name is a
// 404 ProviderError unless allow_unlisted_models is set.
func (p *Provider) resolveModel(name string) (*model, error) {
	if m, ok := p.models[name]; ok {
		return m, nil
	}
	if !p.allowUnlisted {
		return nil, p.notFound(name)
	}
	pub, id, ok := splitPublisher(name)
	if !ok {
		return nil, p.notFound(name)
	}
	m := p.unlistedDefaults // has no id, so no id-derived bytes
	m.alias, m.publisher, m.id, m.unlisted = name, pub, id, true
	return &m, nil
}

func (p *Provider) notFound(name string) error {
	return &provider.ProviderError{
		StatusCode: http.StatusNotFound,
		Message:    fmt.Sprintf("vertex provider %q: model %q is not configured", p.name, name),
	}
}

// buildModels resolves every alias and the unlisted-model defaults.
func (p *Provider) buildModels(cfg Config) error {
	safety, err := normalizeSafety(cfg.SafetySettings)
	if err != nil {
		return fmt.Errorf("provider: %w", err)
	}
	defaults := model{
		loc:        p.defaultLoc,
		safety:     safety,
		safetyMode: cfg.SafetySettingsMode,
		dropParams: slices.Clone(cfg.DropParams),
	}
	if defaults.safetyMode == "" {
		defaults.safetyMode = SafetyModeDefault
	}
	if err := checkSafetyMode(defaults.safety, defaults.safetyMode, cfg.AllowUnlistedModels); err != nil {
		return fmt.Errorf("provider: %w", err)
	}
	if p.budgets, err = oaichat.BuildThinkingBudgets(cfg.ThinkingBudgets); err != nil {
		return fmt.Errorf("provider: %w", err)
	}
	if p.defaultMaxTokens, err = maxTokensValue(cfg.DefaultMaxTokens); err != nil {
		return fmt.Errorf("provider: %w", err)
	}
	defaults.precompute()
	p.unlistedDefaults = defaults

	p.models = make(map[string]*model, len(cfg.Models))
	for alias, mc := range cfg.Models {
		m, err := p.buildModel(alias, mc, defaults)
		if err != nil {
			return fmt.Errorf("model %q: %w", alias, err)
		}
		p.models[alias] = m
	}
	return nil
}

func (p *Provider) buildModel(alias string, mc ModelConfig, defaults model) (*model, error) {
	if alias == "" {
		return nil, errors.New("alias name is empty")
	}
	pub, id, ok := splitPublisher(mc.ID)
	if !ok {
		return nil, fmt.Errorf("id %q must be a model name or publisher/model", mc.ID)
	}
	m := defaults
	m.alias, m.publisher, m.id = alias, pub, id
	if mc.Region != "" {
		loc, err := p.location(mc.Region)
		if err != nil {
			return nil, err
		}
		m.loc = loc
	}
	if mc.SafetySettings != nil {
		safety, err := normalizeSafety(mc.SafetySettings)
		if err != nil {
			return nil, err
		}
		m.safety = safety
	}
	if mc.SafetySettingsMode != "" {
		m.safetyMode = mc.SafetySettingsMode
	}
	if mc.DropParams != nil {
		m.dropParams = slices.Clone(mc.DropParams)
	}
	if err := checkSafetyMode(m.safety, m.safetyMode, true); err != nil {
		return nil, err
	}
	if pub != "anthropic" {
		if key := claudeOnlyKey(mc); key != "" {
			return nil, fmt.Errorf("%q applies to anthropic models only, and this alias is publisher %q", key, pub)
		}
	} else {
		chat, err := p.claudeChatOptions(alias, id, mc, m.dropParams)
		if err != nil {
			return nil, err
		}
		m.chat = chat
		p.warnUnreadableMaxTokens(alias, id, mc)
	}
	m.precompute()
	return &m, nil
}

// normalizeSafety checks raw is a JSON array or null and copies it. An empty
// array or null becomes nil, so nil always means "no settings".
func normalizeSafety(raw json.RawMessage) (json.RawMessage, error) {
	if raw == nil {
		return nil, nil
	}
	var entries []json.RawMessage
	if err := json.Unmarshal(raw, &entries); err != nil {
		return nil, fmt.Errorf("safety_settings must be a JSON array: %w", err)
	}
	if len(entries) == 0 {
		return nil, nil
	}
	return bytes.Clone(raw), nil
}

// checkSafetyMode validates mode. enforce needs settings when the values
// are in use.
func checkSafetyMode(settings json.RawMessage, mode string, inUse bool) error {
	if mode != SafetyModeDefault && mode != SafetyModeEnforce {
		return fmt.Errorf("safety_settings_mode %q must be %q or %q", mode, SafetyModeDefault, SafetyModeEnforce)
	}
	if inUse && mode == SafetyModeEnforce && settings == nil {
		return errors.New("safety_settings_mode enforce needs safety_settings")
	}
	return nil
}
