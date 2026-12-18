// Package vertex is the Google Cloud Vertex AI provider. One Provider is
// one (GCP project, service-account credential) pair serving the aliases
// listed in its config.
package vertex

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"strings"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/oaichat"
)

// Config configures one Vertex provider. It mirrors the provider's YAML
// block; this package does not import internal/config.
type Config struct {
	Name    string
	Project string
	// Exactly one of CredentialsEnv and CredentialsFile. CredentialsEnv
	// names a variable holding service-account JSON or a path to it.
	CredentialsEnv  string
	CredentialsFile string
	// Region is the default location for aliases and Passthrough.
	Region string
	// BaseURL, when set, replaces the scheme and host of every URL (tests).
	BaseURL string
	Models  map[string]ModelConfig
	// Provider-level defaults; see ModelConfig for inheritance.
	SafetySettings      json.RawMessage
	SafetySettingsMode  string
	DropParams          []string
	AllowUnlistedModels bool
	// Claude chat. ThinkingBudgets sets budget_tokens per reasoning_effort
	// level for Claude older than 4.6. DefaultMaxTokens is max_tokens when
	// the client sends none; nil means oaichat.ClaudeMaxOutput(id).
	ThinkingBudgets  map[string]int
	DefaultMaxTokens *int
	// Logger defaults to slog.Default().
	Logger *slog.Logger
}

// Provider serves Vertex AI. Chat, Claude and embeddings methods live in
// the other files of this package.
type Provider struct {
	name    string
	project string
	baseURL string // cfg.BaseURL; empty means Google hosts
	client  *http.Client
	tokens  *tokenSource
	logger  *slog.Logger

	defaultLoc *location
	locations  map[string]*location // by location name; shared by aliases
	models     map[string]*model    // by alias

	allowUnlisted    bool
	unlistedDefaults model // provider-level values for unlisted names

	// Claude chat provider defaults; defaultMaxTokens 0 means none.
	budgets          *oaichat.ThinkingBudgets
	defaultMaxTokens int32
}

// New validates cfg, loads the credentials and makes a first token fetch.
// Bad config or credentials are an error; a failed fetch is logged and
// retried in the background. Call Close to stop the refresher.
func New(cfg Config, client *http.Client) (*Provider, error) {
	if client == nil {
		client = &http.Client{}
	}
	logger := cfg.Logger
	if logger == nil {
		logger = slog.Default()
	}
	if err := checkConfig(cfg); err != nil {
		return nil, fmt.Errorf("vertex provider %q: %w", cfg.Name, err)
	}
	load, err := credentialLoader(cfg.CredentialsEnv, cfg.CredentialsFile)
	if err != nil {
		return nil, fmt.Errorf("vertex provider %q: %w", cfg.Name, err)
	}
	data, err := load()
	if err != nil {
		return nil, fmt.Errorf("vertex provider %q: credentials: %w", cfg.Name, err)
	}
	if err := validateServiceAccount(data); err != nil {
		return nil, fmt.Errorf("vertex provider %q: %w", cfg.Name, err)
	}

	p := &Provider{
		name:          cfg.Name,
		project:       cfg.Project,
		baseURL:       cfg.BaseURL,
		client:        client,
		logger:        logger,
		locations:     make(map[string]*location),
		allowUnlisted: cfg.AllowUnlistedModels,
	}
	p.defaultLoc, err = p.location(cfg.Region)
	if err != nil {
		return nil, fmt.Errorf("vertex provider %q: %w", cfg.Name, err)
	}
	if err := p.buildModels(cfg); err != nil {
		return nil, fmt.Errorf("vertex provider %q: %w", cfg.Name, err)
	}

	p.tokens = newTokenSource(cfg.Name, load, client, logger)
	return p, nil
}

func checkConfig(cfg Config) error {
	if cfg.Name == "" {
		return errors.New("name is required")
	}
	if cfg.Project == "" {
		return errors.New("project is required")
	}
	if cfg.Region == "" {
		return errors.New("region is required")
	}
	if cfg.BaseURL != "" {
		u, err := url.Parse(cfg.BaseURL)
		if err != nil || u.Scheme == "" || u.Host == "" || u.User != nil ||
			(u.Path != "" && u.Path != "/") || u.RawQuery != "" || u.Fragment != "" || u.ForceQuery {
			return fmt.Errorf("base_url %q must be a scheme and host only", cfg.BaseURL)
		}
	}
	return nil
}

// location returns the shared location for name, creating it once.
func (p *Provider) location(name string) (*location, error) {
	if l, ok := p.locations[name]; ok {
		return l, nil
	}
	if !validLocation(name) {
		return nil, fmt.Errorf("region %q is not a valid location", name)
	}
	l := newLocation(p.name, p.baseURL, p.project, name, p.client)
	p.locations[name] = l
	return l, nil
}

func (p *Provider) Name() string { return p.name }

// SupportsOperation reports the operations this package implements across
// its files. Model listing comes from config, not from Vertex.
func (p *Provider) SupportsOperation(op provider.Operation) bool {
	switch op {
	case provider.OpChatCompletion, provider.OpChatCompletionStream, provider.OpEmbeddings, provider.OpPassthrough:
		return true
	}
	return false
}

// Passthrough sends a raw request under the project and default location.
// The provider's token replaces any client credentials.
func (p *Provider) Passthrough(ctx context.Context, method, path string, body io.Reader, headers http.Header) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, method, p.defaultLoc.baseURL+path, body)
	if err != nil {
		return nil, fmt.Errorf("vertex provider %q: building request: %w", p.name, err)
	}
	// Check the decoded path: "%2e%2e" in the raw string is ".." here.
	if hasDotDot(req.URL.Path) {
		return nil, &provider.ProviderError{
			StatusCode: http.StatusBadRequest,
			Message:    fmt.Sprintf("vertex provider %q: path must not contain '..' segments", p.name),
		}
	}
	tok, err := p.tokens.token()
	if err != nil {
		return nil, err
	}
	for k, vs := range headers {
		switch http.CanonicalHeaderKey(k) {
		case "Authorization", "Proxy-Authorization", "X-Api-Key", "X-Goog-Api-Key", "Cookie":
			continue
		case "X-Goog-User-Project": // would bill quota to another project
			continue
		}
		for _, v := range vs {
			req.Header.Add(k, v)
		}
	}
	req.Header.Set("Authorization", tok.header)
	return p.client.Do(req)
}

// hasDotDot reports a ".." path segment, which could leave the project.
func hasDotDot(path string) bool {
	return path == ".." || strings.HasPrefix(path, "../") || strings.HasSuffix(path, "/..") || strings.Contains(path, "/../")
}

// Close stops the token refresher. It is safe to call more than once.
// A closed provider still serves with its cached token while that token
// is still valid; a config reload relies on this to close a replaced provider
// while its requests are still running.
func (p *Provider) Close() error {
	p.tokens.close()
	return nil
}
