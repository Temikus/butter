package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/temikus/butter/internal/config"
	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
	"github.com/temikus/butter/internal/proxy"
)

const messageReply = `{"id":"msg_1","type":"message","role":"assistant","content":[],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`

// bedrockEnv points the AWS SDK's default config at a mock with dummy
// credentials, and keeps it away from the user's AWS files.
func bedrockEnv(t *testing.T) *bedrocktest.Server {
	t.Helper()
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply { return bedrocktest.JSON(messageReply) })
	dir := t.TempDir()
	t.Setenv("AWS_CONFIG_FILE", filepath.Join(dir, "config"))
	t.Setenv("AWS_SHARED_CREDENTIALS_FILE", filepath.Join(dir, "credentials"))
	t.Setenv("AWS_ACCESS_KEY_ID", "test")
	t.Setenv("AWS_SECRET_ACCESS_KEY", "test")
	t.Setenv("AWS_SESSION_TOKEN", "")
	t.Setenv("AWS_PROFILE", "")
	t.Setenv("AWS_REGION", "")
	t.Setenv("AWS_DEFAULT_REGION", "")
	t.Setenv("AWS_EC2_METADATA_DISABLED", "true")
	t.Setenv("AWS_ENDPOINT_URL", s.URL)
	return s
}

// sendMessages posts a /v1/messages body for model to the registered
// bedrock provider and returns the call the mock saw.
func sendMessages(t *testing.T, registry *provider.Registry, s *bedrocktest.Server, model string) bedrocktest.Call {
	t.Helper()
	p, err := registry.Get("bedrock")
	if err != nil {
		t.Fatalf("bedrock not registered: %v", err)
	}
	h, ok := p.(provider.AnthropicNativeHandler)
	if !ok {
		t.Fatalf("bedrock is %T, not an AnthropicNativeHandler", p)
	}
	resp, err := h.HandleAnthropicNative(context.Background(), []byte(`{"model":"`+model+`","max_tokens":8,"messages":[]}`), http.Header{})
	if err != nil {
		t.Fatalf("HandleAnthropicNative(%q): %v", model, err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	_ = resp.Body.Close()
	calls := s.Calls()
	if len(calls) == 0 {
		t.Fatal("no call reached the mock")
	}
	return calls[len(calls)-1]
}

// A config without models: behaves as before (model_map, convention, provider region).
func TestBedrockExistingConfig(t *testing.T) {
	s := bedrockEnv(t)
	registry, err := loadProviders(t, `
  bedrock:
    region: eu-west-1
    model_map:
      my-claude: anthropic.my-claude-v7:0
`)
	if err != nil {
		t.Fatalf("registerProviders: %v", err)
	}
	for model, want := range map[string]string{
		"my-claude":  "anthropic.my-claude-v7:0",
		"claude-x-1": "anthropic.claude-x-1-v1:0",
	} {
		c := sendMessages(t, registry, s, model)
		if c.ModelID != want || c.Region != "eu-west-1" {
			t.Errorf("%s: %q in %q, want %q in eu-west-1", model, c.ModelID, c.Region, want)
		}
	}
}

func TestBedrockAliases(t *testing.T) {
	s := bedrockEnv(t)
	registry, err := loadProviders(t, `
  bedrock:
    region: us-east-1
    models:
      claude:
        id: us.anthropic.claude-sonnet-5-5
      claude-west:
        id: anthropic.claude-sonnet-5-5
        inference_profile: arn:aws:bedrock:us-west-2:111122223333:application-inference-profile/EXAMPLE
        region: us-west-2
`)
	if err != nil {
		t.Fatalf("registerProviders: %v", err)
	}
	if c := sendMessages(t, registry, s, "claude"); c.ModelID != "us.anthropic.claude-sonnet-5-5" || c.Region != "us-east-1" {
		t.Errorf("claude: %q in %q", c.ModelID, c.Region)
	}
	c := sendMessages(t, registry, s, "claude-west")
	if c.ModelID != "arn:aws:bedrock:us-west-2:111122223333:application-inference-profile/EXAMPLE" || c.Region != "us-west-2" {
		t.Errorf("claude-west: %q in %q", c.ModelID, c.Region)
	}
}

func TestBedrockDeprecatedKeys(t *testing.T) {
	s := bedrockEnv(t)
	var logs bytes.Buffer
	registry, err := loadProvidersLog(t, `
  bedrock:
    region: us-east-1
    models:
      nova-2-lite:
        id: amazon.nova-2-lite-v1:0
        model_id: us.amazon.nova-2-lite-v1:0
        aws_region_name: us-west-2
        additional_drop_params: [encoding_format]
`, &logs)
	if err != nil {
		t.Fatalf("registerProviders: %v", err)
	}
	for _, want := range []string{
		`provider \"bedrock\" model \"nova-2-lite\": \"model_id\" is deprecated, use \"inference_profile\"`,
		`provider \"bedrock\" model \"nova-2-lite\": \"aws_region_name\" is deprecated, use \"region\"`,
		`provider \"bedrock\" model \"nova-2-lite\": \"additional_drop_params\" is deprecated, use \"drop_params\"`,
	} {
		if n := strings.Count(logs.String(), want); n != 1 {
			t.Errorf("warning %s logged %d times, want once; logs:\n%s", want, n, logs.String())
		}
	}
	if n := strings.Count(logs.String(), "level=WARN"); n != 3 {
		t.Errorf("%d warnings, want 3:\n%s", n, logs.String())
	}
	// The old keys take effect.
	if c := sendMessages(t, registry, s, "nova-2-lite"); c.ModelID != "us.amazon.nova-2-lite-v1:0" || c.Region != "us-west-2" {
		t.Errorf("nova-2-lite: %q in %q", c.ModelID, c.Region)
	}
}

func TestBedrockStartupFailures(t *testing.T) {
	bedrockEnv(t)
	tests := []struct {
		name, yaml string
		want       []string
	}{
		{"model_id and inference_profile", `
    models:
      a: {id: x.y, model_id: p, inference_profile: p}
`, []string{`model "a"`, `"model_id"`, `"inference_profile"`}},
		{"aws_region_name and region", `
    models:
      a: {id: x.y, aws_region_name: us-east-1, region: us-east-1}
`, []string{`model "a"`, `"aws_region_name"`, `"region"`}},
		{"additional_drop_params and drop_params", `
    models:
      a: {id: x.y, additional_drop_params: [], drop_params: []}
`, []string{`model "a"`, `"additional_drop_params"`, `"drop_params"`}},
		{"provider safety_settings", `
    safety_settings: []
`, []string{"safety_settings"}},
		{"provider safety_settings_mode", `
    safety_settings_mode: enforce
`, []string{"safety_settings_mode"}},
		{"project", `
    project: p
`, []string{"project"}},
		{"credentials_env", `
    credentials_env: X
`, []string{"credentials_env"}},
		{"credentials_file", `
    credentials_file: /x
`, []string{"credentials_file"}},
		{"alias safety_settings", `
    models:
      a: {id: x.y, safety_settings: []}
`, []string{`model "a"`, "safety_settings"}},
		{"alias safety_settings_mode", `
    models:
      a: {id: x.y, safety_settings_mode: default}
`, []string{`model "a"`, "safety_settings_mode"}},
		{"ARN region mismatch", `
    models:
      a: {id: cohere.embed-v4:0, inference_profile: "arn:aws:bedrock:us-west-2:111122223333:application-inference-profile/EXAMPLE"}
`, []string{`model "a"`, "us-west-2"}},
		{"missing id", `
    models:
      a: {region: us-east-1}
`, []string{`model "a"`, "id is required"}},
		{"bad region", `
    models:
      a: {id: x.y, region: "us-east-1.evil"}
`, []string{`model "a"`, "region"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			registry, err := loadProviders(t, "  bedrock:\n    region: us-east-1\n"+strings.TrimPrefix(tt.yaml, "\n"))
			if err == nil {
				t.Fatalf("registerProviders succeeded, want an error containing %q", tt.want)
			}
			for _, w := range append([]string{`"bedrock"`}, tt.want...) {
				if !strings.Contains(err.Error(), w) {
					t.Errorf("error %q does not contain %q", err, w)
				}
			}
			if _, err := registry.Get("bedrock"); err == nil {
				t.Error("failed provider was registered")
			}
		})
	}
}

func TestBedrockProviderLevelOldKeys(t *testing.T) {
	bedrockEnv(t)
	for key, want := range map[string]string{
		"aws_region_name: us-west-2":      `"aws_region_name" is not supported at provider level, use "region"`,
		"additional_drop_params: []":      `"additional_drop_params" is not supported at provider level, use "drop_params"`,
		"model_id: us.amazon.nova-2-lite": `"model_id" is not supported at provider level, use "inference_profile" on an alias`,
	} {
		t.Run(key, func(t *testing.T) {
			registry, err := loadProviders(t, "  bedrock:\n    "+key+"\n")
			if err == nil || !strings.Contains(err.Error(), want) || !strings.Contains(err.Error(), `"bedrock"`) {
				t.Fatalf("error = %v, want it to contain %q", err, want)
			}
			if _, err := registry.Get("bedrock"); err == nil {
				t.Error("failed provider was registered")
			}
		})
	}
}

func TestBedrockCacheConfig(t *testing.T) {
	bedrockEnv(t)
	var logs bytes.Buffer
	_, err := loadProvidersLog(t, `
  bedrock:
    region: us-east-1
    cache_control_mode: soft
    models:
      nova:
        id: amazon.nova-2-lite-v1:0
        structured_output: native
        cache_control_injection_points:
          - location: message
            role: system
            control: {type: ephemeral, ttl: 5m}
          - location: tool_config
      claude:
        id: us.anthropic.claude-sonnet-5-5
        cache_control_mode: strict
        cache_control_injection_points:
          - {location: message, index: -1, control: {type: ephemeral, ttl: 1h}}
          - {location: tool_config}
`, &logs)
	if err != nil {
		t.Fatalf("registerProviders: %v", err)
	}
	for _, want := range []string{
		`provider \"bedrock\" model \"nova\": cache_control_injection_points[0] (message): the nova family cannot take a cache ttl; ttl dropped`,
		`provider \"bedrock\" model \"nova\": cache_control_injection_points[1] (tool_config): the nova family cannot cache tools; point dropped`,
	} {
		if n := strings.Count(logs.String(), want); n != 1 {
			t.Errorf("warning %s logged %d times, want once; logs:\n%s", want, n, logs.String())
		}
	}
	if n := strings.Count(logs.String(), "level=WARN"); n != 2 {
		t.Errorf("%d warnings, want 2:\n%s", n, logs.String())
	}
}

func TestBedrockCacheConfigFailures(t *testing.T) {
	bedrockEnv(t)
	tests := []struct {
		name, yaml string
		want       []string
	}{
		{"provider mode", `
    cache_control_mode: hard
`, []string{`cache_control_mode "hard"`}},
		{"alias mode", `
    models:
      a: {id: amazon.nova-2-lite-v1:0, cache_control_mode: hard}
`, []string{`model "a"`, `cache_control_mode "hard"`}},
		{"structured_output", `
    models:
      a: {id: amazon.nova-2-lite-v1:0, structured_output: json}
`, []string{`model "a"`, `structured_output "json"`}},
		{"tool on embeddings", `
    models:
      a: {id: cohere.embed-v4:0, structured_output: tool}
`, []string{`model "a"`, `structured_output "tool"`, "cohere-embed-v4"}},
		{"index not an integer", `
    models:
      a:
        id: amazon.nova-2-lite-v1:0
        cache_control_injection_points: [{location: message, role: user}, {location: message, index: "1"}]
`, []string{`model "a"`, "cache_control_injection_points[1]", "index must be an integer"}},
		{"index a float", `
    models:
      a:
        id: amazon.nova-2-lite-v1:0
        cache_control_injection_points: [{location: message, index: 1.5}]
`, []string{`model "a"`, "cache_control_injection_points[0]", "index must be an integer"}},
		{"strict point the family cannot take", `
    cache_control_mode: strict
    models:
      a:
        id: amazon.nova-2-lite-v1:0
        cache_control_injection_points: [{location: tool_config}]
`, []string{`model "a"`, "cache_control_injection_points[0] (tool_config)", "strict"}},
		{"bad point", `
    models:
      a:
        id: amazon.nova-2-lite-v1:0
        cache_control_injection_points: [{location: message, role: user, control: {type: ephemeral, ttl: 2h}}]
`, []string{`model "a"`, `control.ttl "2h"`}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			registry, err := loadProviders(t, "  bedrock:\n    region: us-east-1\n"+strings.TrimPrefix(tt.yaml, "\n"))
			if err == nil {
				t.Fatalf("registerProviders succeeded, want an error containing %q", tt.want)
			}
			for _, w := range append([]string{`"bedrock"`}, tt.want...) {
				if !strings.Contains(err.Error(), w) {
					t.Errorf("error %q does not contain %q", err, w)
				}
			}
			if _, err := registry.Get("bedrock"); err == nil {
				t.Error("failed provider was registered")
			}
		})
	}
}

// syncBuffer is a bytes.Buffer safe for the SDK's log calls from other
// goroutines.
type syncBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

// idle is the upstream idle timeout in the stall tests.
const idle = 200 * time.Millisecond

// stalledBedrock registers bedrock against a mock that sends headers and a
// partial body (or one stream event), then stalls. maxAttempts sets the
// SDK's AWS_MAX_ATTEMPTS; startup and SDK logs go to logOut.
func stalledBedrock(t *testing.T, maxAttempts string, logOut io.Writer) (*bedrocktest.Server, provider.Provider) {
	t.Helper()
	s := bedrockEnv(t)
	t.Setenv("AWS_MAX_ATTEMPTS", maxAttempts)
	s.SetHandler(func(c bedrocktest.Call) bedrocktest.Reply {
		if c.Operation == bedrocktest.OpInvokeModelWithResponseStream {
			r := bedrocktest.Stream(bedrocktest.Chunk(`{"type":"message_start"}`))
			r.Stall = true
			return r
		}
		return bedrocktest.Reply{Body: []byte(`{"id":`), Stall: true}
	})
	cfg, err := config.Load(writeFile(t, "config.yaml", []byte(`
providers:
  bedrock:
    region: us-east-1
    models:
      claude: {id: us.anthropic.claude-sonnet-5-5}
`)))
	if err != nil {
		t.Fatalf("config.Load: %v", err)
	}
	registry := provider.NewRegistry()
	if _, err := registerProviders(registry, cfg.Providers, provider.NewHTTPClient(idle), slog.New(slog.NewTextHandler(logOut, nil))); err != nil {
		t.Fatalf("registerProviders: %v", err)
	}
	p, err := registry.Get("bedrock")
	if err != nil {
		t.Fatal(err)
	}
	return s, p
}

// checkIdleError wants the idle timeout error after one idle period per
// attempt, not a hang until the mock's StallLimit.
func checkIdleError(t *testing.T, err error, start time.Time, attempts int) {
	t.Helper()
	elapsed := time.Since(start)
	if err == nil || !strings.Contains(err.Error(), "upstream idle timeout") {
		t.Errorf("error = %v, want the upstream idle timeout", err)
	}
	// Retry backoff adds up to 2s after the first attempt.
	limit := time.Duration(attempts)*idle + time.Second
	if attempts > 1 {
		limit += 2 * time.Second
	}
	if elapsed < time.Duration(attempts)*idle || elapsed > limit {
		t.Errorf("took %v, want %d idle periods (%v) and under %v", elapsed, attempts, idle, limit)
	}
}

func TestBedrockIdleTimeout(t *testing.T) {
	messages := []byte(`{"model":"claude","max_tokens":8,"messages":[]}`)
	t.Run("messages", func(t *testing.T) {
		var logs syncBuffer
		_, p := stalledBedrock(t, "1", &logs)
		start := time.Now()
		_, err := p.(provider.AnthropicNativeHandler).HandleAnthropicNative(context.Background(), messages, http.Header{})
		checkIdleError(t, err, start, 1)
		// The SDK's own warning reaches slog, at WARN, not stderr.
		want := `level=WARN msg="failed to discard remaining HTTP response body, this may affect connection reuse: upstream idle timeout" provider=bedrock source=aws-sdk`
		if !strings.Contains(logs.String(), want) {
			t.Errorf("logs do not contain %s:\n%s", want, logs.String())
		}
	})
	t.Run("messages stream", func(t *testing.T) {
		_, p := stalledBedrock(t, "1", io.Discard)
		start := time.Now()
		resp, err := p.(provider.AnthropicNativeHandler).HandleAnthropicNative(context.Background(),
			[]byte(`{"model":"claude","max_tokens":8,"stream":true,"messages":[]}`), http.Header{})
		if err != nil {
			t.Fatalf("HandleAnthropicNative: %v", err)
		}
		defer func() { _ = resp.Body.Close() }()
		body, err := io.ReadAll(resp.Body)
		if !strings.Contains(string(body), "message_start") {
			t.Errorf("body = %q, want the event sent before the stall", body)
		}
		checkIdleError(t, err, start, 1)
	})
	t.Run("chat", func(t *testing.T) {
		_, p := stalledBedrock(t, "1", io.Discard)
		start := time.Now()
		_, err := p.ChatCompletion(context.Background(), &provider.ChatRequest{
			Model:   "claude",
			RawBody: []byte(`{"model":"claude","messages":[{"role":"user","content":"hi"}]}`),
		})
		checkIdleError(t, err, start, 1)
	})
	// The SDK retryer re-sends a timed-out call over the same transport.
	t.Run("retried", func(t *testing.T) {
		s, p := stalledBedrock(t, "2", io.Discard)
		start := time.Now()
		_, err := p.(provider.AnthropicNativeHandler).HandleAnthropicNative(context.Background(), messages, http.Header{})
		checkIdleError(t, err, start, 2)
		if n := len(s.Calls()); n != 2 {
			t.Errorf("mock saw %d calls, want 2", n)
		}
	})
}

// A Bedrock call that fails after a 200 now carries a 5xx, so retry_on
// fires on it. Before, it carried 200 and was not retried.
func TestBedrockErrorAfterOKFailover(t *testing.T) {
	stall := func(body string) bedrocktest.Reply { return bedrocktest.Reply{Body: []byte(body), Stall: true} }
	chat := []byte(`{"model":"claude","messages":[{"role":"user","content":"hi"}]}`)
	messages := []byte(`{"model":"claude","max_tokens":8,"messages":[]}`)
	tests := []struct {
		name     string
		reply    bedrocktest.Reply
		dispatch func(*proxy.Engine) error
		status   int
	}{
		{"messages stall", stall(`{"id":`), func(e *proxy.Engine) error {
			_, err := e.DispatchAnthropicNative(context.Background(), messages, http.Header{})
			return err
		}, http.StatusGatewayTimeout},
		{"chat stall", stall(`{"output":`), func(e *proxy.Engine) error {
			_, err := e.Dispatch(context.Background(), chat)
			return err
		}, http.StatusGatewayTimeout},
		{"chat bad JSON", bedrocktest.JSON(`{"output":`), func(e *proxy.Engine) error {
			_, err := e.Dispatch(context.Background(), chat)
			return err
		}, http.StatusBadGateway},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := bedrockEnv(t)
			t.Setenv("AWS_MAX_ATTEMPTS", "1")
			s.SetHandler(func(bedrocktest.Call) bedrocktest.Reply { return tt.reply })
			cfg, err := config.Load(writeFile(t, "config.yaml", []byte(`
providers:
  bedrock:
    region: us-east-1
    models:
      claude: {id: us.anthropic.claude-sonnet-5-5}
routing:
  default_provider: bedrock
  failover:
    enabled: true
    max_retries: 1
    retry_on: [502, 504]
    backoff: {initial: 1ms, max: 1ms}
`)))
			if err != nil {
				t.Fatalf("config.Load: %v", err)
			}
			registry := provider.NewRegistry()
			if _, err := registerProviders(registry, cfg.Providers, provider.NewHTTPClient(idle), slog.New(slog.DiscardHandler)); err != nil {
				t.Fatalf("registerProviders: %v", err)
			}
			engine := proxy.NewEngine(registry, cfg, slog.New(slog.DiscardHandler), nil)
			err = tt.dispatch(engine)
			var pe *provider.ProviderError
			if !errors.As(err, &pe) || pe.StatusCode != tt.status {
				t.Errorf("error = %v, want a ProviderError with status %d", err, tt.status)
			}
			if n := len(s.Calls()); n != 2 {
				t.Errorf("mock saw %d calls, want 2 (one retry_on retry)", n)
			}
		})
	}
}

// With its own timeout and one SDK attempt, a stalled Bedrock call fails
// at the Bedrock timeout, not the shared client's, and retry_on retries it
// once: two calls, not the SDK's three per dispatch.
func TestBedrockTimeoutAndMaxAttempts(t *testing.T) {
	s := bedrockEnv(t)
	s.SetHandler(func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.Reply{Body: []byte(`{"output":`), Stall: true}
	})
	cfg, err := config.Load(writeFile(t, "config.yaml", []byte(`
providers:
  bedrock:
    region: us-east-1
    timeout: 200ms
    max_attempts: 1
    models:
      claude: {id: us.anthropic.claude-sonnet-5-5}
routing:
  default_provider: bedrock
  failover:
    enabled: true
    max_retries: 1
    retry_on: [504]
    backoff: {initial: 1ms, max: 1ms}
`)))
	if err != nil {
		t.Fatalf("config.Load: %v", err)
	}
	registry := provider.NewRegistry()
	// The shared client would wait a minute.
	if _, err := registerProviders(registry, cfg.Providers, provider.NewHTTPClient(time.Minute), slog.New(slog.DiscardHandler)); err != nil {
		t.Fatalf("registerProviders: %v", err)
	}
	engine := proxy.NewEngine(registry, cfg, slog.New(slog.DiscardHandler), nil)
	start := time.Now()
	_, err = engine.Dispatch(context.Background(), []byte(`{"model":"claude","messages":[{"role":"user","content":"hi"}]}`))
	elapsed := time.Since(start)
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusGatewayTimeout {
		t.Errorf("error = %v, want a 504 ProviderError", err)
	}
	if n := len(s.Calls()); n != 2 {
		t.Errorf("mock saw %d calls, want 2 (one SDK attempt, one retry_on retry)", n)
	}
	if elapsed > 10*time.Second {
		t.Errorf("took %v: the Bedrock timeout did not apply", elapsed)
	}
}

func TestBedrockClientKeyErrors(t *testing.T) {
	bedrockEnv(t)
	for name, yaml := range map[string]string{
		`"max_attempts" must be 1 or more`:      "max_attempts: 0",
		`"timeout" must not be negative`:        "timeout: -1s",
		`thinking_budgets: low is 100`:          "thinking_budgets: {low: 100}",
		`thinking_budgets: "extreme" is not on`: "thinking_budgets: {extreme: 2000}",
	} {
		t.Run(name, func(t *testing.T) {
			_, err := loadProviders(t, `
  bedrock:
    region: us-east-1
    `+yaml+`
`)
			if err == nil || !strings.Contains(err.Error(), `"bedrock"`) || !strings.Contains(err.Error(), name) {
				t.Fatalf("error = %v, want it to name the provider and contain %q", err, name)
			}
		})
	}
}

// Bedrock-only provider keys are a startup error on any other entry.
func TestBedrockOnlyProviderKeysElsewhere(t *testing.T) {
	for _, key := range []string{"timeout: 1s", "max_attempts: 2", "thinking_budgets: {low: 2000}"} {
		t.Run(key, func(t *testing.T) {
			_, err := loadProviders(t, `
  openai:
    keys: [{key: test}]
    `+key+`
`)
			name, _, _ := strings.Cut(key, ":")
			if err == nil || !strings.Contains(err.Error(), `"openai"`) || !strings.Contains(err.Error(), `"`+name+`" is not supported`) {
				t.Fatalf("error = %v, want it to name the provider and %q", err, name)
			}
		})
	}
}

// One startup Info line per alias that sends forced tool choices as auto.
func TestBedrockForcedToolChoiceLog(t *testing.T) {
	bedrockEnv(t)
	var logOut strings.Builder
	if _, err := loadProvidersLog(t, `
  bedrock:
    region: us-east-1
    models:
      sonnet: {id: us.anthropic.claude-sonnet-5-5, forced_tool_choice: auto}
      haiku: {id: us.anthropic.claude-haiku-4-5-20251001-v1:0, forced_tool_choice: native}
`, &logOut); err != nil {
		t.Fatal(err)
	}
	if got := strings.Count(logOut.String(), "forced_tool_choice"); got != 1 {
		t.Errorf("forced_tool_choice log lines = %d, want 1:\n%s", got, logOut.String())
	}
	if !strings.Contains(logOut.String(), `level=INFO`) || !strings.Contains(logOut.String(), `model \"sonnet\"`) {
		t.Errorf("log = %s", logOut.String())
	}
}

func TestVertexRejectsBedrockAliasKeys(t *testing.T) {
	ts := newTokenServer(t)
	sa := writeFile(t, "sa.json", testSA(t, ts.URL))
	for key, val := range map[string]string{
		"inference_profile":              "p",
		"model_id":                       "p",
		"aws_region_name":                "us-east-1",
		"additional_drop_params":         "[]",
		"cache_control_mode":             "soft",
		"structured_output":              "native",
		"cache_control_injection_points": "[{location: tool_config}]",
		"forced_tool_choice":             "auto",
		"request_injection_points":       "true",
		"default_max_tokens":             "100",
	} {
		t.Run(key, func(t *testing.T) {
			_, err := loadProviders(t, `
  vx:
    type: vertex
    project: test-project
    credentials_file: `+sa+`
    region: us-central1
    models:
      a: {id: gemini-3.5-flash, `+key+`: `+val+`}
`)
			if err == nil || !strings.Contains(err.Error(), `"vx"`) || !strings.Contains(err.Error(), `model "a"`) || !strings.Contains(err.Error(), `"`+key+`"`) {
				t.Fatalf("error = %v, want it to name the provider, the alias and %q", err, key)
			}
		})
	}
}

func TestVertexRejectsBedrockProviderKeys(t *testing.T) {
	ts := newTokenServer(t)
	sa := writeFile(t, "sa.json", testSA(t, ts.URL))
	for key, val := range map[string]string{
		"cache_control_mode":     "soft",
		"model_id":               "p",
		"aws_region_name":        "us-east-1",
		"additional_drop_params": "[]",
		"timeout":                "1s",
		"max_attempts":           "2",
	} {
		t.Run(key, func(t *testing.T) {
			_, err := loadProviders(t, `
  vx:
    type: vertex
    project: test-project
    credentials_file: `+sa+`
    region: us-central1
    `+key+`: `+val+`
`)
			if err == nil || !strings.Contains(err.Error(), `"vx"`) || !strings.Contains(err.Error(), `"`+key+`" is not supported`) {
				t.Fatalf("error = %v, want it to name the provider and %q", err, key)
			}
		})
	}
}

// A Claude alias keeps refusing the Bedrock keys that have no Vertex
// meaning.
func TestVertexClaudeAliasRejectsBedrockOnlyKeys(t *testing.T) {
	ts := newTokenServer(t)
	sa := writeFile(t, "sa.json", testSA(t, ts.URL))
	for key, val := range map[string]string{
		"inference_profile":  "p",
		"cache_control_mode": "soft",
	} {
		t.Run(key, func(t *testing.T) {
			_, err := loadProviders(t, `
  vx:
    type: vertex
    project: test-project
    credentials_file: `+sa+`
    region: us-central1
    models:
      a: {id: claude-sonnet-4-6, `+key+`: `+val+`}
`)
			if err == nil || !strings.Contains(err.Error(), `model "a"`) || !strings.Contains(err.Error(), `"`+key+`" is not supported`) {
				t.Fatalf("error = %v, want it to name the alias and %q", err, key)
			}
		})
	}
}

// default_max_tokens is a Vertex key: elsewhere it is a startup error, at
// provider level and on a Bedrock alias.
func TestDefaultMaxTokensOnlyOnVertex(t *testing.T) {
	bedrockEnv(t)
	for name, yaml := range map[string]string{
		"openai provider": `
  openai:
    keys: [{key: test}]
    default_max_tokens: 100
`,
		"bedrock provider": `
  bedrock:
    region: us-east-1
    default_max_tokens: 100
`,
		"bedrock alias": `
  bedrock:
    region: us-east-1
    models:
      a: {id: us.anthropic.claude-sonnet-5-5, default_max_tokens: 100}
`,
	} {
		t.Run(name, func(t *testing.T) {
			_, err := loadProviders(t, yaml)
			if err == nil || !strings.Contains(err.Error(), `"default_max_tokens" is not supported`) {
				t.Fatalf("error = %v, want default_max_tokens refused", err)
			}
		})
	}
}
