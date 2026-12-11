package bedrock

import (
	"errors"
	"net/http"
	"strings"
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws"

	"github.com/temikus/butter/internal/provider"
)

const testProfileARN = "arn:aws:bedrock:us-west-2:111122223333:application-inference-profile/EXAMPLE"

func TestDetectFamily(t *testing.T) {
	tests := []struct {
		id   string
		want family
	}{
		{"anthropic.claude-3-5-sonnet-20241022-v2:0", familyClaude},
		{"us.anthropic.claude-sonnet-5-5", familyClaude},
		{"global.anthropic.claude-opus-5-5", familyClaude},
		{"arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-5-5", familyClaude},
		{"amazon.nova-2-lite-v1:0", familyNova},
		{"us.amazon.nova-micro-v1:0", familyNova},
		{"cohere.embed-english-v3", familyCohereEmbedV3},
		{"cohere.embed-multilingual-v3", familyCohereEmbedV3},
		{"cohere.embed-v4:0", familyCohereEmbedV4},
		{"us.cohere.embed-v4:0", familyCohereEmbedV4},
		{"amazon.titan-embed-text-v2:0", familyTitanEmbedV2},
		{"amazon.titan-embed-text-v1", familyOther},
		{"meta.llama3-70b-instruct-v1:0", familyOther},
		{"anthropic.notclaude", familyOther},
		{testProfileARN, familyOther},
		{"", familyOther},
	}
	for _, tt := range tests {
		if got := detectFamily(tt.id); got != tt.want {
			t.Errorf("detectFamily(%q) = %v, want %v", tt.id, got, tt.want)
		}
	}
}

func TestAdaptiveClaude(t *testing.T) {
	tests := []struct {
		id   string
		want bool
	}{
		{"anthropic.claude-3-7-sonnet-20250219-v1:0", false},
		{"anthropic.claude-sonnet-4-20250514-v1:0", false},
		{"us.anthropic.claude-opus-4-1-20250805-v1:0", false},
		{"global.anthropic.claude-sonnet-4-5-20250929-v1:0", false},
		{"anthropic.claude-opus-4-6-v1", true},
		{"us.anthropic.claude-sonnet-5-5", true},
		{"anthropic.claude-sonnet-5", true},
		{"arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0", false},
		{"arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-opus-4-7", true},
		{"anthropic.claude-instant-v1", false},
		{"anthropic.claude-v2:1", false},
		{"anthropic.claude-4-20250101", false},
		{"anthropic.claude--5", false},
		{"anthropic.claude-", false},
		{"amazon.nova-2-lite-v1:0", false},
		{testProfileARN, false},
		{"", false},
	}
	for _, tt := range tests {
		if got := adaptiveClaude(tt.id); got != tt.want {
			t.Errorf("adaptiveClaude(%q) = %v, want %v", tt.id, got, tt.want)
		}
	}
}

func TestAdaptiveFromAliasID(t *testing.T) {
	p, err := NewFromConfig(Config{
		Region:              "us-west-2",
		AllowUnlistedModels: true,
		Models: map[string]ModelConfig{
			"new": {ID: "us.anthropic.claude-sonnet-5-5", InferenceProfile: testProfileARN},
			"old": {ID: "us.anthropic.claude-sonnet-4-5-20250929-v1:0", InferenceProfile: "us.anthropic.claude-sonnet-5-5"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for name, want := range map[string]bool{"new": true, "old": false, "anthropic.claude-opus-5-5": true, "anthropic.claude-3-haiku-20240307-v1:0": false} {
		m, err := p.resolveModel(name)
		if err != nil {
			t.Fatal(err)
		}
		if m.adaptive != want {
			t.Errorf("%s: adaptive = %v, want %v", name, m.adaptive, want)
		}
	}
}

func testConfig() Config {
	return Config{
		AWS:        aws.Config{Region: "us-east-1"},
		Region:     "us-east-1",
		DropParams: []string{"logprobs"},
		Models: map[string]ModelConfig{
			"claude":  {ID: "us.anthropic.claude-sonnet-5-5"},
			"nova":    {ID: "amazon.nova-2-lite-v1:0", Region: "us-west-2"},
			"nova-eu": {ID: "amazon.nova-2-lite-v1:0", Region: "eu-west-1", DropParams: []string{}},
			"embed": {
				ID:               "cohere.embed-v4:0",
				InferenceProfile: testProfileARN,
				Region:           "us-west-2",
				DropParams:       []string{"encoding_format", "dimensions"},
			},
		},
	}
}

func TestNewFromConfigAliases(t *testing.T) {
	p, err := NewFromConfig(testConfig())
	if err != nil {
		t.Fatalf("NewFromConfig: %v", err)
	}
	tests := []struct {
		alias, modelID, region string
		family                 family
		drops                  string
	}{
		{"claude", "us.anthropic.claude-sonnet-5-5", "us-east-1", familyClaude, "logprobs"},
		{"nova", "amazon.nova-2-lite-v1:0", "us-west-2", familyNova, "logprobs"},
		{"nova-eu", "amazon.nova-2-lite-v1:0", "eu-west-1", familyNova, ""},
		{"embed", testProfileARN, "us-west-2", familyCohereEmbedV4, "encoding_format,dimensions"},
	}
	for _, tt := range tests {
		m, err := p.resolveModel(tt.alias)
		if err != nil {
			t.Fatalf("resolveModel(%q): %v", tt.alias, err)
		}
		if m.alias != tt.alias || m.modelID != tt.modelID || m.region != tt.region || m.family != tt.family ||
			strings.Join(m.dropParams, ",") != tt.drops || m.unlisted {
			t.Errorf("%s = %+v", tt.alias, m)
		}
		if got := m.client.Options().Region; got != tt.region {
			t.Errorf("%s client region = %q, want %q", tt.alias, got, tt.region)
		}
	}

	// One client per region, shared by aliases and the default.
	nova, _ := p.resolveModel("nova")
	embed, _ := p.resolveModel("embed")
	claude, _ := p.resolveModel("claude")
	if nova.client != embed.client {
		t.Error("aliases in us-west-2 do not share a client")
	}
	if claude.client != p.defaultClient {
		t.Error("alias in the provider region does not share the default client")
	}
	if len(p.clients) != 3 {
		t.Errorf("clients = %d, want 3 (us-east-1, us-west-2, eu-west-1)", len(p.clients))
	}

	if !embed.drops("dimensions") || embed.drops("logprobs") || !claude.drops("logprobs") {
		t.Error("drops() does not match dropParams")
	}
}

func TestNewFromConfigRegionDefaults(t *testing.T) {
	// No provider region: the AWS config's region is the default.
	p, err := NewFromConfig(Config{
		AWS:    aws.Config{Region: "ap-southeast-2"},
		Models: map[string]ModelConfig{"claude": {ID: "anthropic.claude-sonnet-5-5"}},
	})
	if err != nil {
		t.Fatalf("NewFromConfig: %v", err)
	}
	if m, _ := p.resolveModel("claude"); m.region != "ap-southeast-2" {
		t.Errorf("region = %q, want the AWS config region", m.region)
	}

	// A provider region wins over the AWS config's.
	p, err = NewFromConfig(Config{AWS: aws.Config{Region: "ap-southeast-2"}, Region: "eu-central-1"})
	if err != nil {
		t.Fatalf("NewFromConfig: %v", err)
	}
	if got := p.defaultClient.Options().Region; got != "eu-central-1" {
		t.Errorf("default client region = %q", got)
	}
}

func TestNewFromConfigErrors(t *testing.T) {
	tests := []struct {
		name string
		edit func(*Config)
		want string
	}{
		{"empty id", func(c *Config) { c.Models["x"] = ModelConfig{Region: "us-east-1"} }, `model "x": id is required`},
		{"empty alias", func(c *Config) { c.Models[""] = ModelConfig{ID: "amazon.nova-2-lite-v1:0"} }, "alias name is empty"},
		{"bad alias region", func(c *Config) { c.Models["x"] = ModelConfig{ID: "m", Region: "evil.example.com/"} }, `model "x": region "evil.example.com/"`},
		{"bad provider region", func(c *Config) { c.Region = "US_EAST" }, `region "US_EAST"`},
		{"ARN region mismatch", func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "cohere.embed-v4:0", InferenceProfile: testProfileARN, Region: "us-east-1"}
		}, `model "x": inference_profile is in region "us-west-2", but the alias uses "us-east-1"`},
		{"ARN region mismatch via default", func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "cohere.embed-v4:0", InferenceProfile: testProfileARN}
		}, `model "x": inference_profile is in region "us-west-2", but the alias uses "us-east-1"`},
		{"malformed ARN", func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "cohere.embed-v4:0", InferenceProfile: "arn:aws:bedrock"}
		}, `model "x": inference_profile "arn:aws:bedrock" is not a valid ARN`},
		{"no region anywhere", func(c *Config) { c.AWS.Region, c.Region = "", "" }, `model "claude": no region`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := testConfig()
			tt.edit(&cfg)
			_, err := NewFromConfig(cfg)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error = %v, want it to contain %q", err, tt.want)
			}
		})
	}
}

func TestResolveModelUnlisted(t *testing.T) {
	p, err := NewFromConfig(testConfig())
	if err != nil {
		t.Fatal(err)
	}
	_, err = p.resolveModel("amazon.nova-micro-v1:0")
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusNotFound || !strings.Contains(pe.Message, `"amazon.nova-micro-v1:0"`) {
		t.Fatalf("unlisted without allow_unlisted_models: err = %v, want 404 naming the model", err)
	}

	cfg := testConfig()
	cfg.AllowUnlistedModels = true
	p, err = NewFromConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}
	m, err := p.resolveModel("amazon.nova-micro-v1:0")
	if err != nil {
		t.Fatalf("unlisted with allow_unlisted_models: %v", err)
	}
	if !m.unlisted || m.alias != "amazon.nova-micro-v1:0" || m.modelID != "amazon.nova-micro-v1:0" ||
		m.family != familyNova || m.region != "us-east-1" || m.client != p.defaultClient || !m.drops("logprobs") {
		t.Errorf("unlisted model = %+v", m)
	}
	// The per-request copy must not alias the provider defaults.
	m.dropParams[0] = "changed"
	if again, _ := p.resolveModel("x"); again.dropParams[0] != "logprobs" {
		t.Error("an unlisted model shares dropParams storage with the defaults")
	}
	if _, err := p.resolveModel(""); err == nil {
		t.Error("empty model name resolved")
	}
	// Listed aliases still win.
	if m, _ := p.resolveModel("nova"); m.unlisted || m.region != "us-west-2" {
		t.Errorf("listed alias = %+v", m)
	}
}

func TestMessagesTarget(t *testing.T) {
	cfg := testConfig()
	cfg.ModelMap = map[string]string{"nova": "ignored-because-alias-wins", "my-claude": "anthropic.my-claude-v7:0"}
	p, err := NewFromConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		model, modelID, region string
	}{
		{"nova", "amazon.nova-2-lite-v1:0", "us-west-2"},                                   // alias wins over model_map
		{"embed", testProfileARN, "us-west-2"},                                             // alias inference_profile
		{"my-claude", "anthropic.my-claude-v7:0", "us-east-1"},                             // model_map
		{"claude-3-haiku-20240307", "anthropic.claude-3-haiku-20240307-v1:0", "us-east-1"}, // default map
		{"claude-x-1", "anthropic.claude-x-1-v1:0", "us-east-1"},                           // convention
	}
	for _, tt := range tests {
		client, id := p.messagesTarget(tt.model)
		if id != tt.modelID || client.Options().Region != tt.region {
			t.Errorf("messagesTarget(%q) = %q in %q, want %q in %q", tt.model, id, client.Options().Region, tt.modelID, tt.region)
		}
	}
}

func BenchmarkResolveModel(b *testing.B) {
	cfg := testConfig()
	cfg.AllowUnlistedModels = true
	p, err := NewFromConfig(cfg)
	if err != nil {
		b.Fatal(err)
	}
	for _, name := range []string{"nova", "amazon.nova-micro-v1:0"} {
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := p.resolveModel(name); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkMessagesTarget(b *testing.B) {
	p, err := NewFromConfig(testConfig())
	if err != nil {
		b.Fatal(err)
	}
	for _, tt := range []struct{ name, model string }{
		{"alias", "nova"},
		{"model_map", "claude-3-haiku-20240307"},
		{"convention", "claude-x-1"},
	} {
		b.Run(tt.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				_, _ = p.messagesTarget(tt.model)
			}
		})
	}
}
