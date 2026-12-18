package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"reflect"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"

	awsconfig "github.com/aws/aws-sdk-go-v2/config"
	"github.com/aws/smithy-go/logging"

	"github.com/temikus/butter/internal/appkey"
	"github.com/temikus/butter/internal/cache"
	"github.com/temikus/butter/internal/config"
	"github.com/temikus/butter/internal/plugin"
	"github.com/temikus/butter/internal/plugin/builtin/metrics"
	"github.com/temikus/butter/internal/plugin/builtin/ratelimit"
	"github.com/temikus/butter/internal/plugin/builtin/requestlog"
	"github.com/temikus/butter/internal/plugin/builtin/tracing"
	pluginwasm "github.com/temikus/butter/internal/plugin/wasm"
	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/anthropic"
	"github.com/temikus/butter/internal/provider/azureopenai"
	"github.com/temikus/butter/internal/provider/bedrock"
	"github.com/temikus/butter/internal/provider/fireworks"
	"github.com/temikus/butter/internal/provider/gemini"
	"github.com/temikus/butter/internal/provider/groq"
	"github.com/temikus/butter/internal/provider/mistral"
	"github.com/temikus/butter/internal/provider/openai"
	"github.com/temikus/butter/internal/provider/openrouter"
	"github.com/temikus/butter/internal/provider/perplexity"
	"github.com/temikus/butter/internal/provider/together"
	"github.com/temikus/butter/internal/provider/vertex"
	"github.com/temikus/butter/internal/proxy"
	"github.com/temikus/butter/internal/transport"
	"github.com/temikus/butter/internal/version"
)

func main() { //nolint:gocyclo // composition root: wires config, providers, plugins and server
	if len(os.Args) > 1 && os.Args[1] == "version" {
		fmt.Println(version.String())
		os.Exit(0)
	}

	configPath := flag.String("config", "config.yaml", "path to configuration file")
	flag.Parse()

	logger := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{
		Level: slog.LevelInfo,
	}))
	logger.Info("starting butter", "version", version.Version, "commit", version.Commit)

	cfg, err := config.Load(*configPath)
	if err != nil {
		logger.Error("failed to load config", "error", err)
		os.Exit(1)
	}

	// Startup builds providers the way every reload does.
	httpClient := provider.NewHTTPClient(cfg.Server.WriteTimeout)
	providers := newProviderSet(httpClient, logger)
	var registry *provider.Registry
	if err := providers.apply(cfg.Providers, func(r *provider.Registry) { registry = r }); err != nil {
		logger.Error("failed to configure providers", "error", err)
		os.Exit(1)
	}

	// Plugin system.
	pluginMgr := plugin.NewManager(logger)

	// Register built-in plugins based on config.
	// Rate limiter runs first so it can reject before other plugins process.
	if _, ok := cfg.Plugins["ratelimit"]; ok {
		pluginMgr.Register(ratelimit.New())
	}
	if _, ok := cfg.Plugins["requestlog"]; ok {
		pluginMgr.Register(requestlog.New(logger))
	}

	var metricsPlugin *metrics.Plugin
	if _, ok := cfg.Plugins["metrics"]; ok {
		metricsPlugin = metrics.New()
		pluginMgr.Register(metricsPlugin)
	}

	if _, ok := cfg.Plugins["tracing"]; ok {
		pluginMgr.Register(tracing.New())
	}

	// Register WASM plugins in config order. Each plugin's user-supplied
	// config is merged into cfg.Plugins so that InitAll can pass it through.
	for _, wpc := range cfg.WASMPlugins {
		wp := pluginwasm.New(wpc.Name, wpc.Path, logger,
			pluginwasm.WithTimeout(wpc.Timeout),
			pluginwasm.WithMaxPages(wpc.MaxPages),
		)
		pluginMgr.Register(wp)

		wasmCfg := make(map[string]any, len(wpc.Config))
		for k, v := range wpc.Config {
			wasmCfg[k] = v
		}
		if cfg.Plugins == nil {
			cfg.Plugins = make(map[string]map[string]any)
		}
		cfg.Plugins[wpc.Name] = wasmCfg
	}

	if err := pluginMgr.InitAll(cfg.Plugins); err != nil {
		logger.Error("failed to initialize plugins", "error", err)
		os.Exit(1)
	}

	pluginChain := plugin.NewChain(pluginMgr, logger)

	// Build server options.
	var serverOpts []transport.Option
	var appKeyPersister *appkey.Persister
	if metricsPlugin != nil {
		serverOpts = append(serverOpts, transport.WithMetricsHandler(metricsPlugin.Handler()))
	}
	if cfg.AppKeys.Enabled {
		store := appkey.NewStore(logger)

		// Provision config-defined keys first so their labels are in the store
		// before bbolt loads. Restore merges persisted counters into existing
		// records while preserving config labels (config is authoritative for
		// labels, bbolt is authoritative for counters).
		for _, entry := range cfg.AppKeys.Keys {
			store.Provision(entry.Key, entry.Label)
			if len(entry.AllowedModels) > 0 || len(entry.AllowedProviders) > 0 {
				if rec := store.Lookup(entry.Key); rec != nil {
					rec.SetScopes(&appkey.KeyScopes{
						AllowedModels:    entry.AllowedModels,
						AllowedProviders: entry.AllowedProviders,
					})
				}
			}
		}

		if cfg.AppKeys.Persistence.Enabled {
			var err error
			appKeyPersister, err = appkey.NewPersister(
				cfg.AppKeys.Persistence.Path,
				store,
				cfg.AppKeys.Persistence.FlushInterval,
				logger,
			)
			if err != nil {
				logger.Error("failed to open app key database", "error", err)
				os.Exit(1)
			}
			appKeyPersister.Start()
			logger.Info("app key persistence enabled",
				"path", cfg.AppKeys.Persistence.Path,
				"flush_interval", cfg.AppKeys.Persistence.FlushInterval,
			)
		}

		serverOpts = append(serverOpts, transport.WithAppKeyStore(store, cfg.AppKeys.Header, cfg.AppKeys.RequireKey))
		if cfg.AppKeys.DefaultTTL > 0 {
			serverOpts = append(serverOpts, transport.WithAppKeyDefaultTTL(cfg.AppKeys.DefaultTTL))
		}
		logger.Info("app key tracking enabled",
			"require_key", cfg.AppKeys.RequireKey,
			"header", cfg.AppKeys.Header,
			"default_ttl", cfg.AppKeys.DefaultTTL,
			"pre_provisioned", len(cfg.AppKeys.Keys),
		)
	}

	engine := proxy.NewEngine(registry, cfg, logger, pluginChain)

	// Response cache.
	if cfg.Cache.Enabled {
		var c cache.Cache
		switch cfg.Cache.Backend {
		case "redis":
			rc, err := cache.NewRedis(
				cfg.Cache.Redis.Address,
				cfg.Cache.Redis.Password,
				cfg.Cache.Redis.DB,
				cfg.Cache.Redis.KeyPrefix,
			)
			if err != nil {
				logger.Error("failed to connect to Redis cache", "error", err)
				os.Exit(1)
			}
			defer func() { _ = rc.Close() }()
			c = rc
			logger.Info("response cache enabled",
				"backend", "redis",
				"address", cfg.Cache.Redis.Address,
				"ttl", cfg.Cache.TTL,
			)
		default: // "memory"
			c = cache.NewMemory(cfg.Cache.MaxEntries)
			logger.Info("response cache enabled",
				"backend", "memory",
				"max_entries", cfg.Cache.MaxEntries,
				"ttl", cfg.Cache.TTL,
			)
		}
		engine.SetCache(c, cfg.Cache.TTL)
	}

	server := transport.NewServer(&cfg.Server, engine, logger, pluginChain, serverOpts...)

	// Config hot-reload: poll for file changes and swap providers, routing
	// and keys atomically.
	watcher := watchConfig(*configPath, 5*time.Second, logger, providers, engine)
	watcher.Start()

	// Graceful shutdown.
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	go func() {
		if err := server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			logger.Error("server error", "error", err)
			os.Exit(1)
		}
	}()

	<-ctx.Done()
	logger.Info("shutting down...")
	// Stop waits for a reload in flight, up to 10s for a vertex token
	// fetch, so it runs beside the drain. Providers close after it returns.
	watcherStopped := make(chan struct{})
	go func() {
		watcher.Stop()
		close(watcherStopped)
	}()

	shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	if err := server.Shutdown(shutdownCtx); err != nil {
		logger.Error("shutdown error", "error", err)
	}

	// Final flush and close of app key persistence (after HTTP drains, before plugins).
	if err := appKeyPersister.Close(); err != nil {
		logger.Error("app key persistence close error", "error", err)
	}

	pluginMgr.CloseAll()
	<-watcherStopped
	providers.close()
	fmt.Println("butter stopped")
}

// providerSet holds the running providers, each with the entry it was
// built from. Startup and every reload go through apply. It is not safe
// for concurrent use: the watcher runs one reload at a time.
type providerSet struct {
	httpClient *http.Client
	logger     *slog.Logger
	running    map[string]builtProvider
}

// builtProvider is a running provider and its entry without Keys: the
// engine holds the keys, so a key edit does not rebuild the provider.
type builtProvider struct {
	p      provider.Provider
	cfg    config.ProviderConfig
	client *http.Client // the provider's own client; nil for the shared one
}

// release stops b's background work and closes its own client's idle
// connections. Requests still running finish; a connection they return to
// the pool afterwards closes after IdleConnTimeout.
func (b builtProvider) release() {
	if c, ok := b.p.(io.Closer); ok {
		_ = c.Close()
	}
	if b.client != nil {
		b.client.CloseIdleConnections()
	}
}

func newProviderSet(httpClient *http.Client, logger *slog.Logger) *providerSet {
	return &providerSet{httpClient: httpClient, logger: logger}
}

// apply checks every entry and builds the new and changed ones; an
// unchanged entry keeps its running provider. On success it passes the new
// registry to commit, then releases the providers it replaced or dropped.
// On error it releases what it built and changes nothing.
func (s *providerSet) apply(providers map[string]config.ProviderConfig, commit func(*provider.Registry)) error {
	next := make(map[string]builtProvider, len(providers))
	// vertex.New waits up to 10s for a first token, so start every vertex
	// build now and wait once, after the other providers.
	waitVertex := s.startVertexBuilds(providers)
	errs := []error{s.buildOthers(providers, next)}
	for _, b := range waitVertex() {
		switch {
		case b.err != nil:
			errs = append(errs, b.err)
		case b.p != nil:
			next[b.name] = builtProvider{p: b.p, cfg: b.cfg}
		default:
			next[b.name] = s.running[b.name]
		}
	}
	if err := errors.Join(errs...); err != nil {
		for name, b := range next {
			if b.p != s.running[name].p {
				b.release()
			}
		}
		return err
	}
	reg := provider.NewRegistry()
	for _, b := range next {
		reg.Register(b.p)
	}
	commit(reg)
	old := s.running
	s.running = next
	for name, b := range old {
		if next[name].p != b.p {
			b.release()
		}
	}
	return nil
}

// close releases every running provider.
func (s *providerSet) close() {
	for _, b := range s.running {
		b.release()
	}
}

// kept returns the running provider for name when its entry equals cfg.
// reflect.DeepEqual counts nil and empty as different. That rebuilds only
// when the file changed, and safety_settings needs the difference.
func (s *providerSet) kept(name string, cfg config.ProviderConfig) (builtProvider, bool) {
	cur, ok := s.running[name]
	return cur, ok && reflect.DeepEqual(cur.cfg, cfg)
}

// entryOf is the part of an entry a provider is built from.
func entryOf(provCfg config.ProviderConfig) config.ProviderConfig {
	provCfg.Keys = nil
	return provCfg
}

// watchConfig applies each new version of the config file at path:
// providers through set, then routing, keys and providers in one engine swap.
func watchConfig(path string, interval time.Duration, logger *slog.Logger, set *providerSet, engine *proxy.Engine) *config.Watcher {
	return config.NewWatcher(path, interval, logger, func(newCfg *config.Config) error {
		return set.apply(newCfg.Providers, func(reg *provider.Registry) { engine.Reload(newCfg, reg) })
	})
}

type vertexBuild struct {
	name string
	cfg  config.ProviderConfig
	p    *vertex.Provider // nil when the running provider is kept
	err  error
}

// startVertexBuilds checks every vertex entry at once and builds the new
// and changed ones. The returned func waits and gives results in name order.
func (s *providerSet) startVertexBuilds(providers map[string]config.ProviderConfig) func() []vertexBuild {
	var names []string
	for name, provCfg := range providers {
		if providerType(name, provCfg) == "vertex" {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	builds := make([]vertexBuild, len(names))
	var wg sync.WaitGroup
	for i, name := range names {
		provCfg := providers[name]
		builds[i].name, builds[i].cfg = name, entryOf(provCfg)
		_, keep := s.kept(name, builds[i].cfg)
		wg.Go(func() {
			vc, err := vertexConfig(name, provCfg, s.logger)
			switch {
			case err != nil:
			case keep:
				err = checkVertex(vc)
			default:
				builds[i].p, err = vertex.New(vc, s.httpClient)
			}
			builds[i].err = err
		})
	}
	return func() []vertexBuild {
		wg.Wait()
		return builds
	}
}

// noFetch fails every request at once.
type noFetch struct{}

func (noFetch) RoundTrip(*http.Request) (*http.Response, error) {
	return nil, errors.New("check only: no token fetch")
}

// checkVertex runs vertex.New's checks, credentials included, for an entry
// whose running provider is kept. Its token request fails at once, so no
// token is fetched, and the provider is closed.
func checkVertex(vc vertex.Config) error {
	vc.Logger = slog.New(slog.DiscardHandler)
	p, err := vertex.New(vc, &http.Client{Transport: noFetch{}})
	if err != nil {
		return err
	}
	return p.Close()
}

// buildOthers builds every entry but vertex into next. These builds are
// cheap and run every check, so unchanged entries are built too; such a
// build is released and the entry keeps its running provider.
func (s *providerSet) buildOthers(providers map[string]config.ProviderConfig, next map[string]builtProvider) error {
	for name, provCfg := range providers {
		b, err := newOtherProvider(name, provCfg, s.httpClient, s.logger)
		if err != nil {
			return err
		}
		if b.p == nil {
			continue
		}
		b.cfg = entryOf(provCfg)
		if cur, ok := s.kept(name, b.cfg); ok {
			b.release()
			next[name] = cur
			continue
		}
		next[name] = b
	}
	return nil
}

// newOtherProvider builds any provider but vertex, which startVertexBuilds
// builds. Its p is nil for vertex and for an unknown name with no type.
func newOtherProvider(name string, provCfg config.ProviderConfig, httpClient *http.Client, logger *slog.Logger) (builtProvider, error) { //nolint:gocyclo // one case per provider type
	typ := providerType(name, provCfg)
	// These providers report a fixed Name(), which is their registry key.
	if fixedNameProviders[typ] && name != typ {
		return builtProvider{}, fmt.Errorf("provider %q: type %q must be named %q", name, typ, typ)
	}
	if key := bedrockOnlyProviderKey(provCfg); key != "" && typ != "bedrock" && typ != "vertex" {
		return builtProvider{}, fmt.Errorf("provider %q: %q is not supported", name, key) // vertex: vertexConfig
	}
	if provCfg.DefaultMaxTokens != nil && typ != "vertex" {
		return builtProvider{}, fmt.Errorf("provider %q: %q is not supported", name, "default_max_tokens")
	}
	switch typ {
	case "openrouter":
		return builtProvider{p: openrouter.New(provCfg.BaseURL, httpClient)}, nil
	case "openai":
		return builtProvider{p: openai.New(provCfg.BaseURL, httpClient)}, nil
	case "anthropic":
		return builtProvider{p: anthropic.New(provCfg.BaseURL, httpClient)}, nil
	case "groq":
		return builtProvider{p: groq.New(provCfg.BaseURL, httpClient)}, nil
	case "mistral":
		return builtProvider{p: mistral.New(provCfg.BaseURL, httpClient)}, nil
	case "together":
		return builtProvider{p: together.New(provCfg.BaseURL, httpClient)}, nil
	case "fireworks":
		return builtProvider{p: fireworks.New(provCfg.BaseURL, httpClient)}, nil
	case "gemini":
		return builtProvider{p: gemini.New(provCfg.BaseURL, httpClient)}, nil
	case "perplexity":
		return builtProvider{p: perplexity.New(provCfg.BaseURL, httpClient)}, nil
	case "bedrock":
		// A provider timeout gives Bedrock its own client in place of the shared one.
		var own *http.Client
		if provCfg.Timeout > 0 {
			own = provider.NewHTTPClient(provCfg.Timeout)
			httpClient = own
		}
		p, err := newBedrockProvider(name, provCfg, httpClient, logger)
		if err != nil {
			return builtProvider{}, err
		}
		return builtProvider{p: p, client: own}, nil
	case "azureopenai":
		if provCfg.APIVersion == "" {
			return builtProvider{}, fmt.Errorf("provider %q: azureopenai requires api_version", name)
		}
		return builtProvider{p: azureopenai.New(name, provCfg.BaseURL, provCfg.APIVersion, httpClient)}, nil
	case "vertex": // built by startVertexBuilds
		return builtProvider{}, nil
	}
	if provCfg.Type != "" {
		return builtProvider{}, fmt.Errorf("provider %q: unknown type %q", name, provCfg.Type)
	}
	logger.Warn("unknown provider, skipping", "provider", name)
	return builtProvider{}, nil
}

var fixedNameProviders = map[string]bool{
	"openrouter": true, "openai": true, "anthropic": true, "groq": true, "mistral": true,
	"together": true, "fireworks": true, "gemini": true, "perplexity": true, "bedrock": true,
}

// providerType is the configured type, or for configs without one the
// provider name, with any azureopenai* name meaning azureopenai.
func providerType(name string, provCfg config.ProviderConfig) string {
	if provCfg.Type != "" {
		return provCfg.Type
	}
	if strings.HasPrefix(name, "azureopenai") {
		return "azureopenai"
	}
	return name
}

// vertexConfig checks a config entry and maps it to vertex.Config.
// vertex.New checks the rest and fetches the first token (up to 10s; a
// failure is logged).
func vertexConfig(name string, provCfg config.ProviderConfig, logger *slog.Logger) (vertex.Config, error) {
	if len(provCfg.ModelMap) > 0 {
		return vertex.Config{}, fmt.Errorf("vertex provider %q: model_map is not supported; list aliases under models", name)
	}
	if provCfg.CredentialMode == "passthrough" {
		return vertex.Config{}, fmt.Errorf("vertex provider %q: credential_mode passthrough is not supported", name)
	}
	if len(provCfg.Keys) > 0 {
		return vertex.Config{}, fmt.Errorf("vertex provider %q: keys are not supported; the service-account credential authenticates", name)
	}
	if key := bedrockOnlyProviderKey(provCfg); key != "" && key != "thinking_budgets" {
		return vertex.Config{}, fmt.Errorf("vertex provider %q: %q is not supported", name, key)
	}
	if old := provCfg.DeprecatedKeysSet(); len(old) > 0 {
		return vertex.Config{}, fmt.Errorf("vertex provider %q: %q is not supported", name, old[0].Old)
	}
	safety, err := safetyJSON(provCfg.SafetySettings)
	if err != nil {
		return vertex.Config{}, fmt.Errorf("vertex provider %q: safety_settings: %w", name, err)
	}
	models := make(map[string]vertex.ModelConfig, len(provCfg.Models))
	for alias, m := range provCfg.Models {
		for _, f := range []struct {
			key string
			set bool
		}{
			{"inference_profile", m.InferenceProfile != ""},
			{"cache_control_mode", m.CacheControlMode != ""},
		} {
			if f.set {
				return vertex.Config{}, fmt.Errorf("vertex provider %q: model %q: %q is not supported", name, alias, f.key)
			}
		}
		if old := m.DeprecatedKeysSet(); len(old) > 0 {
			return vertex.Config{}, fmt.Errorf("vertex provider %q: model %q: %q is not supported", name, alias, old[0])
		}
		ms, err := safetyJSON(m.SafetySettings)
		if err != nil {
			return vertex.Config{}, fmt.Errorf("vertex provider %q: model %q: safety_settings: %w", name, alias, err)
		}
		points, err := injectionPoints(m.CacheControlInjectionPoints)
		if err != nil {
			return vertex.Config{}, fmt.Errorf("vertex provider %q: model %q: %w", name, alias, err)
		}
		// vertex.New refuses the Claude chat keys on another publisher.
		models[alias] = vertex.ModelConfig{
			ID:                          m.ID,
			Region:                      m.Region,
			SafetySettings:              ms,
			SafetySettingsMode:          m.SafetySettingsMode,
			DropParams:                  m.DropParams,
			StructuredOutput:            m.StructuredOutput,
			ForcedToolChoice:            m.ForcedToolChoice,
			CacheControlInjectionPoints: points,
			RequestInjectionPoints:      m.RequestInjectionPoints,
			DefaultMaxTokens:            m.DefaultMaxTokens,
		}
	}
	return vertex.Config{
		Name:                name,
		Project:             provCfg.Project,
		CredentialsEnv:      provCfg.CredentialsEnv,
		CredentialsFile:     provCfg.CredentialsFile,
		Region:              provCfg.Region,
		BaseURL:             provCfg.BaseURL,
		Models:              models,
		SafetySettings:      safety,
		SafetySettingsMode:  provCfg.SafetySettingsMode,
		DropParams:          provCfg.DropParams,
		AllowUnlistedModels: provCfg.AllowUnlistedModels,
		ThinkingBudgets:     provCfg.ThinkingBudgets,
		DefaultMaxTokens:    provCfg.DefaultMaxTokens,
		Logger:              logger,
	}, nil
}

// newBedrockProvider maps a config entry to bedrock.Config, moving the
// deprecated alias keys to their replacements with one warning per use.
// bedrock.NewFromConfig checks aliases, regions and cache settings. Calls go
// through httpClient, so its idle timeout bounds a stalled upstream.
func newBedrockProvider(name string, provCfg config.ProviderConfig, httpClient *http.Client, logger *slog.Logger) (*bedrock.Provider, error) {
	if err := checkBedrockProviderKeys(provCfg); err != nil {
		return nil, fmt.Errorf("bedrock provider %q: %w", name, err)
	}
	aliases := make([]string, 0, len(provCfg.Models))
	for alias := range provCfg.Models {
		aliases = append(aliases, alias)
	}
	slices.Sort(aliases) // stable warning order
	models := make(map[string]bedrock.ModelConfig, len(aliases))
	for _, alias := range aliases {
		mc, err := bedrockModelConfig(name, alias, provCfg.Models[alias], logger)
		if err != nil {
			return nil, err
		}
		models[alias] = mc
	}
	awsCfg, err := awsconfig.LoadDefaultConfig(context.Background(), bedrockAWSOptions(name, provCfg, httpClient, logger)...)
	if err != nil {
		return nil, fmt.Errorf("provider %q: loading AWS config: %w", name, err)
	}
	p, err := bedrock.NewFromConfig(bedrock.Config{
		AWS:                 awsCfg,
		Region:              provCfg.Region,
		ModelMap:            provCfg.ModelMap,
		Models:              models,
		DropParams:          provCfg.DropParams,
		AllowUnlistedModels: provCfg.AllowUnlistedModels,
		CacheControlMode:    provCfg.CacheControlMode,
		ThinkingBudgets:     provCfg.ThinkingBudgets,
		Warn: func(alias, msg string) {
			logger.Warn(fmt.Sprintf("provider %q model %q: %s", name, alias, msg))
		},
	})
	if err != nil {
		return nil, fmt.Errorf("bedrock provider %q: %w", name, err)
	}
	for _, alias := range aliases {
		if provCfg.Models[alias].ForcedToolChoice == "auto" {
			logger.Info(fmt.Sprintf(`provider %q model %q: forced_tool_choice "auto": a tool_choice of required or a named function is sent as auto`, name, alias))
		}
	}
	return p, nil
}

// bedrockModelConfig maps one alias, logging a warning per deprecated key.
func bedrockModelConfig(name, alias string, m config.ModelConfig, logger *slog.Logger) (bedrock.ModelConfig, error) {
	if m.SafetySettings != nil || m.SafetySettingsMode != "" || m.DefaultMaxTokens != nil {
		key := "safety_settings"
		switch {
		case m.DefaultMaxTokens != nil:
			key = "default_max_tokens"
		case m.SafetySettings == nil:
			key = "safety_settings_mode"
		}
		return bedrock.ModelConfig{}, fmt.Errorf("bedrock provider %q: model %q: %q is not supported", name, alias, key)
	}
	used, err := m.UseDeprecatedKeys()
	if err != nil {
		return bedrock.ModelConfig{}, fmt.Errorf("bedrock provider %q: model %q: %w", name, alias, err)
	}
	for _, k := range used {
		logger.Warn(fmt.Sprintf("provider %q model %q: %q is deprecated, use %q", name, alias, k.Old, k.New))
	}
	points, err := injectionPoints(m.CacheControlInjectionPoints)
	if err != nil {
		return bedrock.ModelConfig{}, fmt.Errorf("bedrock provider %q: model %q: %w", name, alias, err)
	}
	return bedrock.ModelConfig{
		ID:                          m.ID,
		InferenceProfile:            m.InferenceProfile,
		Region:                      m.Region,
		DropParams:                  m.DropParams,
		CacheControlMode:            m.CacheControlMode,
		StructuredOutput:            m.StructuredOutput,
		CacheControlInjectionPoints: points,
		ForcedToolChoice:            m.ForcedToolChoice,
		RequestInjectionPoints:      m.RequestInjectionPoints,
	}, nil
}

// bedrockAWSOptions builds the SDK load options.
func bedrockAWSOptions(name string, provCfg config.ProviderConfig, httpClient *http.Client, logger *slog.Logger) []func(*awsconfig.LoadOptions) error {
	opts := []func(*awsconfig.LoadOptions) error{
		awsconfig.WithHTTPClient(httpClient),
		awsconfig.WithLogger(sdkLogger(logger, name)),
	}
	if provCfg.MaxAttempts != nil {
		opts = append(opts, awsconfig.WithRetryMaxAttempts(*provCfg.MaxAttempts))
	}
	if provCfg.Region != "" {
		opts = append(opts, awsconfig.WithRegion(provCfg.Region))
	}
	if provCfg.AWSProfile != "" {
		opts = append(opts, awsconfig.WithSharedConfigProfile(provCfg.AWSProfile))
	}
	return opts
}

// bedrockOnlyProviderKey returns the first Bedrock provider key set, or "".
// Vertex also takes thinking_budgets.
func bedrockOnlyProviderKey(provCfg config.ProviderConfig) string {
	switch {
	case provCfg.CacheControlMode != "":
		return "cache_control_mode"
	case provCfg.Timeout != 0:
		return "timeout"
	case provCfg.MaxAttempts != nil:
		return "max_attempts"
	case provCfg.ThinkingBudgets != nil:
		return "thinking_budgets"
	}
	return ""
}

// sdkLogger sends AWS SDK log lines to slog instead of stderr: SDK
// warnings stay warnings, everything else is debug.
func sdkLogger(logger *slog.Logger, name string) logging.Logger {
	return logging.LoggerFunc(func(c logging.Classification, format string, v ...any) {
		level := slog.LevelDebug
		if c == logging.Warn {
			level = slog.LevelWarn
		}
		logger.Log(context.Background(), level, fmt.Sprintf(format, v...), "provider", name, "source", "aws-sdk")
	})
}

// checkBedrockProviderKeys rejects provider-level keys Bedrock does not use,
// including the old alias key names.
func checkBedrockProviderKeys(provCfg config.ProviderConfig) error {
	if old := provCfg.DeprecatedKeysSet(); len(old) > 0 {
		k := old[0]
		use := fmt.Sprintf("%q", k.New)
		if k.Old == "model_id" {
			use += " on an alias" // inference_profile has no provider-level form
		}
		return fmt.Errorf("%q is not supported at provider level, use %s", k.Old, use)
	}
	for _, f := range []struct {
		key string
		set bool
	}{
		{"safety_settings", provCfg.SafetySettings != nil},
		{"safety_settings_mode", provCfg.SafetySettingsMode != ""},
		{"project", provCfg.Project != ""},
		{"credentials_env", provCfg.CredentialsEnv != ""},
		{"credentials_file", provCfg.CredentialsFile != ""},
	} {
		if f.set {
			return fmt.Errorf("%q is not supported", f.key)
		}
	}
	if provCfg.Timeout < 0 {
		return fmt.Errorf("%q must not be negative", "timeout")
	}
	if provCfg.MaxAttempts != nil && *provCfg.MaxAttempts < 1 {
		return fmt.Errorf("%q must be 1 or more, not %d", "max_attempts", *provCfg.MaxAttempts)
	}
	return nil
}

// injectionPoints maps config points to bedrock's, checking that each
// index is an integer. bedrock.NewFromConfig checks the rest.
func injectionPoints(points []config.CacheInjectionPoint) ([]bedrock.InjectionPoint, error) {
	if points == nil {
		return nil, nil
	}
	out := make([]bedrock.InjectionPoint, len(points))
	for i, ip := range points {
		out[i] = bedrock.InjectionPoint{Location: ip.Location, Role: ip.Role}
		if ip.Index != nil {
			n, ok := ip.Index.(int)
			if !ok {
				return nil, fmt.Errorf("cache_control_injection_points[%d]: index must be an integer, not %v", i, ip.Index)
			}
			out[i].Index = &n
		}
		if c := ip.Control; c != nil {
			out[i].Control = &bedrock.CacheControl{Type: c.Type, TTL: c.TTL}
		}
	}
	return out, nil
}

// safetyJSON keeps nil as nil (inherit) and an empty list as [] (clear).
func safetyJSON(entries []map[string]any) (json.RawMessage, error) {
	if entries == nil {
		return nil, nil
	}
	return json.Marshal(entries)
}
