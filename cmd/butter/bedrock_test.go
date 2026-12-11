package main

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"path/filepath"
	"strings"
	"testing"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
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

func TestVertexRejectsBedrockAliasKeys(t *testing.T) {
	ts := newTokenServer(t)
	sa := writeFile(t, "sa.json", testSA(t, ts.URL))
	for key, val := range map[string]string{
		"inference_profile":      "p",
		"model_id":               "p",
		"aws_region_name":        "us-east-1",
		"additional_drop_params": "[]",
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
