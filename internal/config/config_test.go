package config

import (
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
