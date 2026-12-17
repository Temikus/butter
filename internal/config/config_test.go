package config

import (
	"log/slog"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"gopkg.in/yaml.v3"
)

func writeTestConfig(t *testing.T, content string) string {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "config.yaml")
	if err := os.WriteFile(path, []byte(content), 0644); err != nil {
		t.Fatalf("failed to write config: %v", err)
	}
	return path
}

func TestLoadValidConfig(t *testing.T) {
	path := writeTestConfig(t, `
server:
  address: ":9090"
  read_timeout: 10s
  write_timeout: 60s

providers:
  openrouter:
    base_url: https://openrouter.ai/api/v1
    keys:
      - key: "sk-test-123"
        weight: 3

routing:
  default_provider: openrouter
  failover:
    enabled: true
    max_retries: 5
    retry_on: [429, 500]
`)

	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if cfg.Server.Address != ":9090" {
		t.Errorf("expected :9090, got %s", cfg.Server.Address)
	}
	if cfg.Server.ReadTimeout != 10*time.Second {
		t.Errorf("expected 10s, got %v", cfg.Server.ReadTimeout)
	}
	if cfg.Server.WriteTimeout != 60*time.Second {
		t.Errorf("expected 60s, got %v", cfg.Server.WriteTimeout)
	}
	if cfg.Routing.DefaultProvider != "openrouter" {
		t.Errorf("expected openrouter, got %s", cfg.Routing.DefaultProvider)
	}
	if cfg.Routing.Failover.MaxRetries != 5 {
		t.Errorf("expected 5 retries, got %d", cfg.Routing.Failover.MaxRetries)
	}
	if len(cfg.Routing.Failover.RetryOn) != 2 {
		t.Errorf("expected 2 retry codes, got %d", len(cfg.Routing.Failover.RetryOn))
	}

	p := cfg.Providers["openrouter"]
	if len(p.Keys) != 1 || p.Keys[0].Key != "sk-test-123" || p.Keys[0].Weight != 3 {
		t.Errorf("unexpected key config: %+v", p.Keys)
	}
}

func TestEnvVarSubstitution(t *testing.T) {
	t.Setenv("BUTTER_TEST_KEY", "sk-from-env")

	path := writeTestConfig(t, `
providers:
  openrouter:
    base_url: https://openrouter.ai/api/v1
    keys:
      - key: "${BUTTER_TEST_KEY}"
routing:
  default_provider: openrouter
`)

	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if cfg.Providers["openrouter"].Keys[0].Key != "sk-from-env" {
		t.Errorf("env var not substituted, got: %s", cfg.Providers["openrouter"].Keys[0].Key)
	}
}

func TestUnsetEnvVarFailsLoad(t *testing.T) {
	path := writeTestConfig(t, `
providers:
  openrouter:
    base_url: https://openrouter.ai/api/v1
    keys:
      - key: "${THIS_VAR_DOES_NOT_EXIST}"
routing:
  default_provider: openrouter
`)

	_, err := Load(path)
	if err == nil {
		t.Fatal("expected an error for an unset env var, got nil")
	}
	if !strings.Contains(err.Error(), "THIS_VAR_DOES_NOT_EXIST") {
		t.Errorf("error should name the unset variable, got: %v", err)
	}
}

func TestUnsetEnvVarsAllReported(t *testing.T) {
	t.Setenv("BUTTER_SET_VAR", "sk-set")

	path := writeTestConfig(t, `
providers:
  openrouter:
    base_url: "${BUTTER_MISSING_URL}"
    keys:
      - key: "${BUTTER_SET_VAR}"
      - key: "${BUTTER_MISSING_KEY}"
      - key: "${BUTTER_MISSING_KEY}"
routing:
  default_provider: openrouter
`)

	_, err := Load(path)
	if err == nil {
		t.Fatal("expected an error for unset env vars, got nil")
	}
	msg := err.Error()
	for _, name := range []string{"BUTTER_MISSING_URL", "BUTTER_MISSING_KEY"} {
		if !strings.Contains(msg, name) {
			t.Errorf("error should name %s, got: %v", name, err)
		}
	}
	if strings.Contains(msg, "BUTTER_SET_VAR") {
		t.Errorf("error should not name a set variable, got: %v", err)
	}
	if n := strings.Count(msg, "BUTTER_MISSING_KEY"); n != 1 {
		t.Errorf("repeated variable should be reported once, got %d occurrences", n)
	}
}

func TestUnsetEnvVarInCommentIgnored(t *testing.T) {
	path := writeTestConfig(t, `
providers:
  openrouter:
    base_url: https://openrouter.ai/api/v1
    keys:
      - key: "sk-test"
  # groq:
  #   base_url: https://api.groq.com/openai/v1
  #   keys:
  #     - key: "${BUTTER_COMMENTED_KEY}"
routing:
  default_provider: openrouter
`)

	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(cfg.Providers) != 1 {
		t.Errorf("expected 1 provider, got %d", len(cfg.Providers))
	}
}

func TestDefaults(t *testing.T) {
	path := writeTestConfig(t, `
providers:
  openrouter:
    base_url: https://openrouter.ai/api/v1
    keys:
      - key: "sk-test"
routing:
  default_provider: openrouter
`)

	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if cfg.Server.Address != ":8080" {
		t.Errorf("expected default :8080, got %s", cfg.Server.Address)
	}
	if cfg.Server.ReadTimeout != 30*time.Second {
		t.Errorf("expected default 30s read timeout, got %v", cfg.Server.ReadTimeout)
	}
	if cfg.Server.WriteTimeout != 120*time.Second {
		t.Errorf("expected default 120s write timeout, got %v", cfg.Server.WriteTimeout)
	}
	if cfg.Server.MaxRequestBytes != DefaultMaxRequestBytes {
		t.Errorf("expected default max request bytes %d, got %d", DefaultMaxRequestBytes, cfg.Server.MaxRequestBytes)
	}
	if cfg.Routing.Failover.MaxRetries != 3 {
		t.Errorf("expected default 3 retries, got %d", cfg.Routing.Failover.MaxRetries)
	}
	if cfg.Providers["openrouter"].Keys[0].Weight != 1 {
		t.Errorf("expected default weight 1, got %d", cfg.Providers["openrouter"].Keys[0].Weight)
	}
	if cfg.Providers["openrouter"].CredentialMode != "stored" {
		t.Errorf("expected default credential_mode 'stored', got %q", cfg.Providers["openrouter"].CredentialMode)
	}
}

func TestCredentialModePassthrough(t *testing.T) {
	path := writeTestConfig(t, `
providers:
  anthropic:
    credential_mode: passthrough
routing:
  default_provider: anthropic
`)

	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if cfg.Providers["anthropic"].CredentialMode != "passthrough" {
		t.Errorf("expected credential_mode 'passthrough', got %q", cfg.Providers["anthropic"].CredentialMode)
	}
}

func TestLoadMissingFile(t *testing.T) {
	_, err := Load("/nonexistent/path/config.yaml")
	if err == nil {
		t.Fatal("expected error for missing file")
	}
}

func TestLoadInvalidYAML(t *testing.T) {
	path := writeTestConfig(t, `{{invalid yaml`)

	_, err := Load(path)
	if err == nil {
		t.Fatal("expected error for invalid YAML")
	}
}

func TestLoadEmptyProviders(t *testing.T) {
	path := writeTestConfig(t, `
server:
  address: ":9090"
routing:
  default_provider: ""
`)

	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(cfg.Providers) != 0 {
		t.Errorf("expected empty providers, got %d", len(cfg.Providers))
	}
}

func TestMultipleEnvVars(t *testing.T) {
	t.Setenv("BUTTER_KEY_1", "sk-first")
	t.Setenv("BUTTER_KEY_2", "sk-second")
	t.Setenv("BUTTER_URL", "https://custom.api/v1")

	path := writeTestConfig(t, `
providers:
  openrouter:
    base_url: "${BUTTER_URL}"
    keys:
      - key: "${BUTTER_KEY_1}"
      - key: "${BUTTER_KEY_2}"
routing:
  default_provider: openrouter
`)

	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	p := cfg.Providers["openrouter"]
	if p.BaseURL != "https://custom.api/v1" {
		t.Errorf("expected custom URL, got %s", p.BaseURL)
	}
	if len(p.Keys) != 2 {
		t.Fatalf("expected 2 keys, got %d", len(p.Keys))
	}
	if p.Keys[0].Key != "sk-first" {
		t.Errorf("expected sk-first, got %s", p.Keys[0].Key)
	}
	if p.Keys[1].Key != "sk-second" {
		t.Errorf("expected sk-second, got %s", p.Keys[1].Key)
	}
}

func TestMultipleProvidersAndRoutes(t *testing.T) {
	path := writeTestConfig(t, `
providers:
  openrouter:
    base_url: https://openrouter.ai/api/v1
    keys:
      - key: "sk-or"
  openai:
    base_url: https://api.openai.com/v1
    keys:
      - key: "sk-oai"
  anthropic:
    base_url: https://api.anthropic.com/v1
    keys:
      - key: "sk-ant"
routing:
  default_provider: openrouter
  models:
    gpt-4o:
      providers: [openai]
      strategy: priority
    claude-3-opus:
      providers: [anthropic, openrouter]
      strategy: priority
`)

	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(cfg.Providers) != 3 {
		t.Fatalf("expected 3 providers, got %d", len(cfg.Providers))
	}
	if len(cfg.Routing.Models) != 2 {
		t.Fatalf("expected 2 model routes, got %d", len(cfg.Routing.Models))
	}

	claudeRoute := cfg.Routing.Models["claude-3-opus"]
	if len(claudeRoute.Providers) != 2 {
		t.Errorf("expected 2 providers for claude route, got %d", len(claudeRoute.Providers))
	}
	if claudeRoute.Providers[0] != "anthropic" {
		t.Errorf("expected anthropic first, got %s", claudeRoute.Providers[0])
	}
}

func TestKeyWeightDefaults(t *testing.T) {
	path := writeTestConfig(t, `
providers:
  openrouter:
    base_url: https://openrouter.ai/api/v1
    keys:
      - key: "sk-1"
      - key: "sk-2"
      - key: "sk-3"
        weight: 5
routing:
  default_provider: openrouter
`)

	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	keys := cfg.Providers["openrouter"].Keys
	if len(keys) != 3 {
		t.Fatalf("expected 3 keys, got %d", len(keys))
	}
	if keys[0].Weight != 1 {
		t.Errorf("key 0: expected default weight 1, got %d", keys[0].Weight)
	}
	if keys[1].Weight != 1 {
		t.Errorf("key 1: expected default weight 1, got %d", keys[1].Weight)
	}
	if keys[2].Weight != 5 {
		t.Errorf("key 2: expected weight 5, got %d", keys[2].Weight)
	}
}

func TestWASMPluginBoundsDefaults(t *testing.T) {
	path := writeTestConfig(t, `
providers:
  openrouter:
    base_url: https://openrouter.ai/api/v1
    keys:
      - key: "sk-1"
routing:
  default_provider: openrouter
wasm_plugins:
  - name: defaults
    path: ./a.wasm
  - name: explicit
    path: ./b.wasm
    timeout: 1500ms
    max_pages: 64
  - name: unbounded
    path: ./c.wasm
    timeout: -1s
    max_pages: -1
`)

	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(cfg.WASMPlugins) != 3 {
		t.Fatalf("expected 3 wasm plugins, got %d", len(cfg.WASMPlugins))
	}

	if got := cfg.WASMPlugins[0].Timeout; got != DefaultWASMTimeout {
		t.Errorf("defaults: timeout = %v, want %v", got, DefaultWASMTimeout)
	}
	if got := cfg.WASMPlugins[0].MaxPages; got != DefaultWASMMaxPages {
		t.Errorf("defaults: max_pages = %d, want %d", got, DefaultWASMMaxPages)
	}

	if got := cfg.WASMPlugins[1].Timeout; got != 1500*time.Millisecond {
		t.Errorf("explicit: timeout = %v, want 1.5s", got)
	}
	if got := cfg.WASMPlugins[1].MaxPages; got != 64 {
		t.Errorf("explicit: max_pages = %d, want 64", got)
	}

	// Negative values are an explicit opt-out and must survive defaulting.
	if got := cfg.WASMPlugins[2].Timeout; got != -1*time.Second {
		t.Errorf("unbounded: timeout = %v, want -1s", got)
	}
	if got := cfg.WASMPlugins[2].MaxPages; got != -1 {
		t.Errorf("unbounded: max_pages = %d, want -1", got)
	}
}

func TestVertexProviderFields(t *testing.T) {
	path := writeTestConfig(t, `
providers:
  vertex-fallbacks:
    type: vertex
    project: test-project
    credentials_env: TEST_VERTEX_SA
    region: global
    base_url: http://127.0.0.1:1
    safety_settings:
      - {category: HARM_CATEGORY_HARASSMENT, method: SEVERITY, threshold: BLOCK_LOW_AND_ABOVE}
    safety_settings_mode: enforce
    drop_params: [encoding_format]
    allow_unlisted_models: true
    models:
      gemini-flash:
        id: gemini-3.5-flash
        region: us
        safety_settings: []
        safety_settings_mode: default
        drop_params: [logit_bias, metadata]
      claude-sonnet:
        id: anthropic/claude-sonnet-4-6
  vertex-files:
    type: vertex
    project: other
    credentials_file: /etc/butter/sa.json
    region: us-central1
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	v := cfg.Providers["vertex-fallbacks"]
	if v.Type != "vertex" || v.Project != "test-project" || v.CredentialsEnv != "TEST_VERTEX_SA" ||
		v.Region != "global" || v.BaseURL != "http://127.0.0.1:1" || v.SafetySettingsMode != "enforce" ||
		!v.AllowUnlistedModels {
		t.Errorf("scalar fields not parsed: %+v", v)
	}
	if len(v.SafetySettings) != 1 || v.SafetySettings[0]["method"] != "SEVERITY" || v.SafetySettings[0]["threshold"] != "BLOCK_LOW_AND_ABOVE" {
		t.Errorf("safety_settings = %v", v.SafetySettings)
	}
	if strings.Join(v.DropParams, ",") != "encoding_format" {
		t.Errorf("drop_params = %v", v.DropParams)
	}
	g, ok := v.Models["gemini-flash"]
	if !ok {
		t.Fatalf("models = %v", v.Models)
	}
	if g.ID != "gemini-3.5-flash" || g.Region != "us" || g.SafetySettingsMode != "default" ||
		strings.Join(g.DropParams, ",") != "logit_bias,metadata" {
		t.Errorf("alias fields not parsed: %+v", g)
	}
	// An explicit empty list clears the provider value; an absent one inherits it.
	if g.SafetySettings == nil || len(g.SafetySettings) != 0 {
		t.Errorf("explicit empty safety_settings = %#v, want empty non-nil", g.SafetySettings)
	}
	c := v.Models["claude-sonnet"]
	if c.ID != "anthropic/claude-sonnet-4-6" || c.SafetySettings != nil || c.DropParams != nil {
		t.Errorf("absent alias fields must stay nil: %+v", c)
	}
	if f := cfg.Providers["vertex-files"]; f.CredentialsFile != "/etc/butter/sa.json" || f.CredentialsEnv != "" {
		t.Errorf("credentials_file not parsed: %+v", f)
	}
}

func TestCredentialsEnvTakesVariableName(t *testing.T) {
	t.Setenv("TEST_VERTEX_SA", `{"type":"service_account"}`)
	path := writeTestConfig(t, `
providers:
  vertex:
    type: vertex
    credentials_env: TEST_VERTEX_SA
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if got := cfg.Providers["vertex"].CredentialsEnv; got != "TEST_VERTEX_SA" {
		t.Errorf("credentials_env = %q, want the variable name", got)
	}

	// ${VAR} there is expanded like anywhere else, and key JSON breaks the YAML.
	path = writeTestConfig(t, `
providers:
  vertex:
    type: vertex
    credentials_env: ${TEST_VERTEX_SA}
`)
	if _, err := Load(path); err == nil {
		t.Error("Load accepted ${VAR} expanding to key JSON in credentials_env")
	}
}

// The Claude chat keys parse on a Vertex provider and alias; an absent
// default_max_tokens stays nil, so 0 can be told apart from unset.
func TestVertexClaudeChatFields(t *testing.T) {
	path := writeTestConfig(t, `
providers:
  vx:
    type: vertex
    thinking_budgets: {low: 2000}
    default_max_tokens: 8000
    models:
      sonnet:
        id: claude-sonnet-4-6
        default_max_tokens: 0
        structured_output: tool
        forced_tool_choice: native
        request_injection_points: true
        cache_control_injection_points:
          - {location: message, role: system}
      plain: {id: claude-haiku-4-5@20251001}
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	v := cfg.Providers["vx"]
	if v.DefaultMaxTokens == nil || *v.DefaultMaxTokens != 8000 || v.ThinkingBudgets["low"] != 2000 {
		t.Errorf("provider fields: default_max_tokens %v, thinking_budgets %v", v.DefaultMaxTokens, v.ThinkingBudgets)
	}
	s := v.Models["sonnet"]
	if s.DefaultMaxTokens == nil || *s.DefaultMaxTokens != 0 {
		t.Errorf("alias default_max_tokens = %v, want 0 kept as set", s.DefaultMaxTokens)
	}
	if s.StructuredOutput != "tool" || s.ForcedToolChoice != "native" || !s.RequestInjectionPoints ||
		len(s.CacheControlInjectionPoints) != 1 {
		t.Errorf("alias fields not parsed: %+v", s)
	}
	if p := v.Models["plain"].DefaultMaxTokens; p != nil {
		t.Errorf("absent default_max_tokens = %v, want nil", *p)
	}
}

func TestNonVertexProviderUnchanged(t *testing.T) {
	path := writeTestConfig(t, `
providers:
  openai:
    base_url: https://api.openai.com/v1
    keys:
      - key: sk-test
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	want := ProviderConfig{
		BaseURL:        "https://api.openai.com/v1",
		Keys:           []KeyConfig{{Key: "sk-test", Weight: 1}},
		CredentialMode: "stored",
	}
	if got := cfg.Providers["openai"]; !reflect.DeepEqual(got, want) {
		t.Errorf("provider = %+v, want %+v", got, want)
	}

	out, err := yaml.Marshal(cfg.Providers["openai"])
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	for _, key := range []string{"type", "project", "credentials_env", "credentials_file", "models", "safety_settings", "drop_params", "allow_unlisted_models"} {
		if strings.Contains(string(out), key+":") {
			t.Errorf("non-vertex provider marshals %q:\n%s", key, out)
		}
	}
}

func TestBedrockAliasFields(t *testing.T) {
	path := writeTestConfig(t, `
providers:
  bedrock:
    region: us-east-1
    drop_params: [logprobs]
    allow_unlisted_models: true
    models:
      claude-sonnet:
        id: us.anthropic.claude-sonnet-5-5
      embed:
        id: cohere.embed-v4:0
        inference_profile: arn:aws:bedrock:us-west-2:111122223333:application-inference-profile/EXAMPLE
        region: us-west-2
        drop_params: []
      legacy:
        id: amazon.nova-2-lite-v1:0
        model_id: us.amazon.nova-2-lite-v1:0
        aws_region_name: us-west-2
        additional_drop_params: [encoding_format]
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	b := cfg.Providers["bedrock"]
	if b.Region != "us-east-1" || !b.AllowUnlistedModels || strings.Join(b.DropParams, ",") != "logprobs" {
		t.Errorf("provider fields not parsed: %+v", b)
	}
	if c := b.Models["claude-sonnet"]; c.ID != "us.anthropic.claude-sonnet-5-5" || c.InferenceProfile != "" || c.DropParams != nil {
		t.Errorf("claude-sonnet = %+v", c)
	}
	e := b.Models["embed"]
	if e.InferenceProfile != "arn:aws:bedrock:us-west-2:111122223333:application-inference-profile/EXAMPLE" || e.Region != "us-west-2" {
		t.Errorf("embed = %+v", e)
	}
	if e.DropParams == nil || len(e.DropParams) != 0 {
		t.Errorf("explicit empty drop_params = %#v, want empty non-nil", e.DropParams)
	}
	l := b.Models["legacy"]
	if l.DeprecatedModelID != "us.amazon.nova-2-lite-v1:0" || l.DeprecatedRegion != "us-west-2" ||
		strings.Join(l.DeprecatedDropParams, ",") != "encoding_format" {
		t.Errorf("deprecated keys not parsed: %+v", l)
	}
}

func TestUseDeprecatedKeys(t *testing.T) {
	m := ModelConfig{
		ID:                   "amazon.nova-2-lite-v1:0",
		DeprecatedModelID:    "us.amazon.nova-2-lite-v1:0",
		DeprecatedRegion:     "us-west-2",
		DeprecatedDropParams: []string{},
	}
	used, err := m.UseDeprecatedKeys()
	if err != nil {
		t.Fatalf("UseDeprecatedKeys: %v", err)
	}
	want := []DeprecatedKey{
		{Old: "model_id", New: "inference_profile"},
		{Old: "aws_region_name", New: "region"},
		{Old: "additional_drop_params", New: "drop_params"},
	}
	if !reflect.DeepEqual(used, want) {
		t.Errorf("used = %v, want %v", used, want)
	}
	if m.InferenceProfile != "us.amazon.nova-2-lite-v1:0" || m.Region != "us-west-2" || m.DropParams == nil || len(m.DropParams) != 0 {
		t.Errorf("values not moved: %+v", m)
	}
	if len(m.DeprecatedKeysSet()) != 0 {
		t.Errorf("old keys still set after move: %v", m.DeprecatedKeysSet())
	}

	none := ModelConfig{ID: "x", Region: "us-east-1"}
	if used, err := none.UseDeprecatedKeys(); err != nil || used != nil {
		t.Errorf("no old keys: used = %v, err = %v", used, err)
	}
}

func TestUseDeprecatedKeysBothSet(t *testing.T) {
	tests := []struct {
		name string
		m    ModelConfig
		want string
	}{
		{"model_id", ModelConfig{InferenceProfile: "p", DeprecatedModelID: "p"}, `"model_id" and "inference_profile"`},
		{"aws_region_name", ModelConfig{Region: "us-east-1", DeprecatedRegion: "us-east-1"}, `"aws_region_name" and "region"`},
		{"additional_drop_params", ModelConfig{DropParams: []string{}, DeprecatedDropParams: []string{}}, `"additional_drop_params" and "drop_params"`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := tt.m.UseDeprecatedKeys()
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error = %v, want it to contain %q", err, tt.want)
			}
		})
	}
}

func TestDeprecatedKeysSet(t *testing.T) {
	m := ModelConfig{DeprecatedRegion: "us-east-1", DeprecatedDropParams: []string{}}
	if got := strings.Join(m.DeprecatedKeysSet(), ","); got != "aws_region_name,additional_drop_params" {
		t.Errorf("DeprecatedKeysSet = %q", got)
	}
}

func TestProviderDeprecatedKeys(t *testing.T) {
	path := writeTestConfig(t, `
providers:
  bedrock:
    model_id: p
    aws_region_name: us-west-2
    additional_drop_params: []
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	b := cfg.Providers["bedrock"]
	want := []DeprecatedKey{
		{Old: "model_id", New: "inference_profile"},
		{Old: "aws_region_name", New: "region"},
		{Old: "additional_drop_params", New: "drop_params"},
	}
	if got := b.DeprecatedKeysSet(); !reflect.DeepEqual(got, want) {
		t.Errorf("DeprecatedKeysSet = %v, want %v", got, want)
	}
	if b.Region != "" {
		t.Errorf("aws_region_name moved to region: %q", b.Region)
	}
	var none ProviderConfig
	if got := none.DeprecatedKeysSet(); got != nil {
		t.Errorf("no old keys: %v", got)
	}
}

func TestBedrockCacheFields(t *testing.T) {
	path := writeTestConfig(t, `
providers:
  bedrock:
    cache_control_mode: strict
    models:
      nova-2-lite:
        id: amazon.nova-2-lite-v1:0
        cache_control_mode: soft
        structured_output: tool
        cache_control_injection_points:
          - location: message
            role: system
          - location: message
            index: -1
            control: {type: ephemeral, ttl: 1h}
          - location: message
            index: "1"
          - location: tool_config
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	b := cfg.Providers["bedrock"]
	if b.CacheControlMode != "strict" {
		t.Errorf("provider cache_control_mode = %q", b.CacheControlMode)
	}
	m := b.Models["nova-2-lite"]
	if m.CacheControlMode != "soft" || m.StructuredOutput != "tool" {
		t.Errorf("alias fields = %+v", m)
	}
	want := []CacheInjectionPoint{
		{Location: "message", Role: "system"},
		{Location: "message", Index: -1, Control: &CacheControl{Type: "ephemeral", TTL: "1h"}},
		{Location: "message", Index: "1"}, // kept as written; startup rejects it
		{Location: "tool_config"},
	}
	if !reflect.DeepEqual(m.CacheControlInjectionPoints, want) {
		t.Errorf("points = %#v, want %#v", m.CacheControlInjectionPoints, want)
	}
}

func TestBedrockClientAndToolFields(t *testing.T) {
	path := writeTestConfig(t, `
providers:
  bedrock:
    timeout: 200ms
    max_attempts: 1
    thinking_budgets: {low: 2000, max: 32000}
    models:
      sonnet:
        id: us.anthropic.claude-sonnet-5-5
        forced_tool_choice: auto
        request_injection_points: true
      nova:
        id: amazon.nova-2-lite-v1:0
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	b := cfg.Providers["bedrock"]
	if b.Timeout != 200*time.Millisecond || b.MaxAttempts == nil || *b.MaxAttempts != 1 {
		t.Errorf("timeout %v, max_attempts %v", b.Timeout, b.MaxAttempts)
	}
	if !reflect.DeepEqual(b.ThinkingBudgets, map[string]int{"low": 2000, "max": 32000}) {
		t.Errorf("thinking_budgets = %v", b.ThinkingBudgets)
	}
	if m := b.Models["sonnet"]; m.ForcedToolChoice != "auto" || !m.RequestInjectionPoints {
		t.Errorf("sonnet = %+v", m)
	}
	if m := b.Models["nova"]; m.ForcedToolChoice != "" || m.RequestInjectionPoints {
		t.Errorf("nova = %+v", m)
	}
}

func TestLoadRejectsUnknownKeys(t *testing.T) {
	tests := []struct {
		name, yaml, key, line string
	}{
		{"top level", "sever:\n  address: \":9090\"\n", "sever", "line 1"},
		{"server", "server:\n  adress: \":9090\"\n", "adress", "line 2"},
		{"provider entry", `
providers:
  vertex:
    project: p
    safety_settings_mod: enforce
`, "safety_settings_mod", "line 5"},
		{"provider key", `
providers:
  openai:
    keys:
      - key: sk-test
        wieght: 2
`, "wieght", "line 6"},
		{"vertex models alias", `
providers:
  vertex:
    models:
      flash:
        id: gemini-3.5-flash
        regoin: us
`, "regoin", "line 7"},
		{"routing", `
routing:
  default_providr: openai
`, "default_providr", "line 3"},
		{"routing model route", `
routing:
  models:
    gpt-4o:
      providers: [openai]
      stratgy: priority
`, "stratgy", "line 6"},
		{"failover backoff", `
routing:
  failover:
    backoff:
      inital: 1s
`, "inital", "line 5"},
		{"cache redis", `
cache:
  redis:
    adress: localhost:6379
`, "adress", "line 4"},
		{"app key entry", `
app_keys:
  keys:
    - key: btr_x
      allowed_model: [gpt-4o]
`, "allowed_model", "line 5"},
		{"wasm plugin", `
wasm_plugins:
  - name: guard
    path: guard.wasm
    max_page: 10
`, "max_page", "line 5"},
		{"cache injection point", `
providers:
  bedrock:
    models:
      sonnet:
        id: us.anthropic.claude-sonnet-5-5
        cache_control_injection_points:
          - location: message
            control: {type: ephemeral, tll: 1h}
`, "tll", "line 9"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := Load(writeTestConfig(t, tt.yaml))
			if err == nil {
				t.Fatal("Load accepted an unknown key")
			}
			for _, want := range []string{tt.key, tt.line} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not name %q", err, want)
				}
			}
		})
	}
}

func TestLoadEmptyFileUsesDefaults(t *testing.T) {
	for _, content := range []string{"", "\n\n", "# all commented out\n# server:\n", "---\n"} {
		cfg, err := Load(writeTestConfig(t, content))
		if err != nil {
			t.Fatalf("Load(%q): %v", content, err)
		}
		if cfg.Server.Address != ":8080" || cfg.AppKeys.Header != "X-Butter-App-Key" {
			t.Errorf("Load(%q): defaults not applied: %+v", content, cfg.Server)
		}
	}
}

func TestLoadSecondDocument(t *testing.T) {
	// Empty trailing documents are harmless; a later one with content would
	// be silently ignored, so it fails.
	for _, content := range []string{"server:\n  address: \":9090\"\n---\n", "server:\n  address: \":9090\"\n---\n# note\n", "server:\n  address: \":9090\"\n---\n---\n~\n"} {
		cfg, err := Load(writeTestConfig(t, content))
		if err != nil {
			t.Fatalf("Load(%q): %v", content, err)
		}
		if cfg.Server.Address != ":9090" {
			t.Errorf("Load(%q): address = %q", content, cfg.Server.Address)
		}
	}

	_, err := Load(writeTestConfig(t, "server:\n  address: \":9090\"\n---\nserver:\n  address: \":9091\"\n"))
	if err == nil || !strings.Contains(err.Error(), "more than one YAML document") || !strings.Contains(err.Error(), "line 4") {
		t.Fatalf("second document: error = %v, want it to name the extra document and line 4", err)
	}

	_, err = Load(writeTestConfig(t, "server:\n  address: \":9090\"\n---\n---\nserver:\n  address: \":1\"\n"))
	if err == nil || !strings.Contains(err.Error(), "more than one YAML document") || !strings.Contains(err.Error(), "line 5") {
		t.Fatalf("third document after an empty one: error = %v, want it to name the extra document and line 5", err)
	}

	_, err = Load(writeTestConfig(t, "server:\n  address: \":9090\"\n---\n{{invalid\n"))
	if err == nil {
		t.Fatal("second document with invalid YAML: Load accepted it")
	}
}

func TestLoadFreeFormMapsKeepArbitraryKeys(t *testing.T) {
	path := writeTestConfig(t, `
plugins:
  ratelimit:
    requests_per_minute: 60
    anything_goes: {nested: true}
  custom:
    whatever: x
providers:
  vertex:
    safety_settings:
      - {category: HARM_CATEGORY_HARASSMENT, threshold: BLOCK_NONE, future_field: 1}
    models:
      flash:
        id: gemini-3.5-flash
        safety_settings:
          - {category: HARM_CATEGORY_HATE_SPEECH, method: PROBABILITY}
  bedrock:
    model_map: {claude-x: us.anthropic.claude-x}
    thinking_budgets: {low: 1000}
    models:
      sonnet:
        id: us.anthropic.claude-sonnet-5-5
        cache_control_injection_points:
          - {location: message, index: last}
wasm_plugins:
  - name: guard
    path: guard.wasm
    config: {mode: block, extra: y}
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if cfg.Plugins["ratelimit"]["anything_goes"] == nil || cfg.Plugins["custom"]["whatever"] != "x" {
		t.Errorf("plugins = %v", cfg.Plugins)
	}
	if v := cfg.Providers["vertex"]; v.SafetySettings[0]["future_field"] != 1 || v.Models["flash"].SafetySettings[0]["method"] != "PROBABILITY" {
		t.Errorf("safety_settings = %v / %v", v.SafetySettings, v.Models["flash"].SafetySettings)
	}
	if p := cfg.Providers["bedrock"].Models["sonnet"].CacheControlInjectionPoints; len(p) != 1 || p[0].Index != "last" {
		t.Errorf("cache_control_injection_points = %+v", p)
	}
	if cfg.WASMPlugins[0].Config["extra"] != "y" {
		t.Errorf("wasm config = %v", cfg.WASMPlugins[0].Config)
	}
}

// logLines sends each log line written to it on a buffered channel.
type logLines chan string

func (l logLines) Write(p []byte) (int, error) {
	select {
	case l <- string(p):
	default:
	}
	return len(p), nil
}

func TestWatcherKeepsConfigOnUnknownKey(t *testing.T) {
	path := writeTempConfig(t, minimalConfig)

	lines := make(logLines, 64)
	changed := make(chan *Config, 1)
	w := NewWatcher(path, 10*time.Millisecond, slog.New(slog.NewTextHandler(lines, nil)), func(cfg *Config) {
		changed <- cfg
	})
	w.Start()
	defer w.Stop()

	atomicWriteFile(t, path, strings.Replace(minimalConfigAlt, "address:", "adress:", 1))
	future := time.Now().Add(2 * time.Second)
	if err := os.Chtimes(path, future, future); err != nil {
		t.Fatalf("chtimes: %v", err)
	}

	deadline := time.After(2 * time.Second)
	for logged := false; !logged; {
		select {
		case line := <-lines:
			logged = strings.Contains(line, "reload failed") && strings.Contains(line, "adress")
		case cfg := <-changed:
			t.Fatalf("config swapped despite unknown key: address %s", cfg.Server.Address)
		case <-deadline:
			t.Fatal("timeout: reload failure for unknown key was not logged")
		}
	}

	// The fixed file reloads, so the failed load left the watcher retrying.
	atomicWriteFile(t, path, minimalConfigAlt)
	future = future.Add(2 * time.Second)
	if err := os.Chtimes(path, future, future); err != nil {
		t.Fatalf("chtimes: %v", err)
	}
	select {
	case cfg := <-changed:
		if cfg.Server.Address != ":8081" {
			t.Errorf("reloaded address = %s, want :8081", cfg.Server.Address)
		}
	case <-time.After(2 * time.Second):
		t.Error("timeout: fixed config was not reloaded")
	}
}

// TestLoadConfigExample keeps the shipped example loadable under strict
// decoding, with every live ${VAR} set.
func TestLoadConfigExample(t *testing.T) {
	path := filepath.Join("..", "..", "config.example.yaml")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read example: %v", err)
	}
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(strings.TrimSpace(line), "#") {
			continue
		}
		for _, m := range envVarRegex.FindAllStringSubmatch(line, -1) {
			t.Setenv(m[1], "test-value")
		}
	}
	if _, err := Load(path); err != nil {
		t.Fatalf("Load(config.example.yaml): %v", err)
	}
}
