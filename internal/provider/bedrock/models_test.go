package bedrock

import (
	"errors"
	"math"
	"net/http"
	"slices"
	"strings"
	"testing"
	"unsafe"

	"github.com/aws/aws-sdk-go-v2/aws"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/oaichat"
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
		{"anthropic.claude-sonnet-5:0", true},
		{"us.anthropic.claude-opus-4-6:0", true},
		{"anthropic.claude-sonnet-4-5:0", false},
		{"anthropic.claude-haiku-4:0", false},
		{"anthropic.claude-sonnet-:0", false},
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
			strings.Join(derefDrops(m.dropParams), ",") != tt.drops || m.unlisted {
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
		}, `model "x": inference_profile "arn:aws:bedrock" is not a Bedrock ARN (arn:<partition>:bedrock:<region>:<account>:<resource>)`},
		{"ARN no partition", func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "cohere.embed-v4:0", InferenceProfile: "arn::bedrock:us-east-1:123456789012:inference-profile/p"}
		}, `model "x": inference_profile "arn::bedrock:`},
		{"ARN other service", func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "cohere.embed-v4:0", InferenceProfile: "arn:aws:s3:us-east-1:123456789012:inference-profile/p"}
		}, `model "x": inference_profile "arn:aws:s3:`},
		{"SageMaker endpoint ARN", func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "cohere.embed-v4:0", InferenceProfile: "arn:aws:sagemaker:us-east-1:123456789012:endpoint/e"}
		}, `model "x": inference_profile "arn:aws:sagemaker:us-east-1:123456789012:endpoint/e" is not a Bedrock ARN (arn:<partition>:bedrock:<region>:<account>:<resource>)`},
		{"ARN no resource", func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "cohere.embed-v4:0", InferenceProfile: "arn:aws:bedrock:us-east-1:123456789012:"}
		}, `model "x": inference_profile "arn:aws:bedrock:us-east-1:123456789012:" is not a Bedrock ARN (arn:<partition>:bedrock:<region>:<account>:<resource>)`},
		{"no region anywhere", func(c *Config) { c.AWS.Region, c.Region = "", "" }, `model "claude": no region`},
		{"unlisted with no region", func(c *Config) {
			c.AWS.Region, c.Region, c.Models, c.AllowUnlistedModels = "", "", nil, true
		}, "allow_unlisted_models: no region: set region on the provider"},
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

// model is copied per unlisted request; keep it from growing unnoticed.
func TestModelSize(t *testing.T) {
	if got := unsafe.Sizeof(model{}); got != 88 {
		t.Errorf("unsafe.Sizeof(model{}) = %d, want 88", got)
	}
}

func TestDefaultOutputByClaudeVersion(t *testing.T) {
	for id, want := range map[string]outputPath{
		"anthropic.claude-3-7-sonnet-20250219-v1:0":                                            outputTool,
		"anthropic.claude-sonnet-4-20250514-v1:0":                                              outputTool,
		"us.anthropic.claude-opus-4-1-20250805-v1:0":                                           outputTool,
		"global.anthropic.claude-sonnet-4-5-20250929-v1:0":                                     outputNative,
		"arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0": outputNative,
		"anthropic.claude-opus-4-6-v1":                                                         outputNative,
		"anthropic.claude-sonnet-5:0":                                                          outputNative,
		"us.anthropic.claude-sonnet-5-5":                                                       outputNative,
		"anthropic.claude-instant-v1":                                                          outputTool,
		"amazon.nova-2-lite-v1:0":                                                              outputTool,
		"meta.llama3-70b-instruct-v1:0":                                                        outputNative,
	} {
		if got := detectFamily(id).defaultOutput(id); got != want {
			t.Errorf("%s: defaultOutput = %v, want %v", id, got, want)
		}
	}
	// The alias key still wins.
	p, err := NewFromConfig(Config{Region: "us-east-1", Models: map[string]ModelConfig{
		"old": {ID: "anthropic.claude-sonnet-4-20250514-v1:0", StructuredOutput: "native"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	if m, _ := p.resolveModel("old"); m.output != outputNative {
		t.Errorf("structured_output native: output = %v", m.output)
	}
}

func TestThinkingBudgets(t *testing.T) {
	p, err := NewFromConfig(Config{Region: "us-east-1", AllowUnlistedModels: true,
		ThinkingBudgets: map[string]int{"low": 2000, "max": 32000},
		Models:          map[string]ModelConfig{"c": {ID: "anthropic.claude-sonnet-4-20250514-v1:0"}}})
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"c", "anthropic.claude-3-7-sonnet-20250219-v1:0"} {
		m, _ := p.resolveModel(name)
		got := []int32{m.budgets.Budget("minimal"), m.budgets.Budget("low"), m.budgets.Budget("medium"), m.budgets.Budget("max"), m.budgets.Budget("none")}
		if want := []int32{1024, 2000, 2048, 32000, 0}; !slices.Equal(got, want) {
			t.Errorf("%s: budgets = %v, want %v", name, got, want)
		}
	}
	if defaults, _ := oaichat.BuildThinkingBudgets(nil); *defaults != (oaichat.ThinkingBudgets{1024, 1024, 2048, 4096, 8192, 16384}) {
		t.Errorf("defaults changed: %v", *defaults)
	}
	for cfg, want := range map[string]map[string]int{
		`thinking_budgets: "huge" is not one of`:                                   {"huge": 4096},
		`thinking_budgets: medium is 1023; it must be between 1024 and 2147479551`: {"medium": 1023},
		`thinking_budgets: high is 0`:                                              {"high": 0},
		`thinking_budgets: max is 2147479552`:                                      {"max": math.MaxInt32 - oaichat.BudgetHeadroom + 1},
	} {
		_, err := NewFromConfig(Config{Region: "us-east-1", ThinkingBudgets: want})
		if err == nil || !strings.Contains(err.Error(), cfg) {
			t.Errorf("%v: error = %v, want %q", want, err, cfg)
		}
	}
}

func TestFamilyCanCache(t *testing.T) {
	tests := []struct {
		f                            family
		system, messages, tools, ttl bool
	}{
		{familyClaude, true, true, true, true},
		{familyNova, true, true, false, false},
		{familyOther, false, false, false, false},
		{familyCohereEmbedV4, false, false, false, false},
		{familyTitanEmbedV2, false, false, false, false},
	}
	for _, tt := range tests {
		got := []bool{tt.f.canCache(cacheSystem), tt.f.canCache(cacheMessages), tt.f.canCache(cacheTools), tt.f.canCache(cacheTTL)}
		want := []bool{tt.system, tt.messages, tt.tools, tt.ttl}
		if !slices.Equal(got, want) {
			t.Errorf("%v: system, messages, tools, ttl = %v, want %v", tt.f, got, want)
		}
	}
}

func TestOutputToolName(t *testing.T) {
	if outputToolName != "butter_structured_output" {
		t.Errorf("outputToolName = %q", outputToolName)
	}
}

func intp(i int) *int { return &i }

// cacheConfig has one alias per family and mode case.
func cacheConfig() Config {
	return Config{
		AWS:              aws.Config{Region: "us-east-1"},
		CacheControlMode: "strict",
		Models: map[string]ModelConfig{
			"claude": {ID: "us.anthropic.claude-sonnet-5-5", CacheControlInjectionPoints: []InjectionPoint{
				{Location: "message", Role: "system"},
				{Location: "message", Index: intp(-1), Role: "user", Control: &CacheControl{Type: "ephemeral", TTL: "1h"}},
				{Location: "tool_config"},
			}},
			"nova": {ID: "amazon.nova-2-lite-v1:0", CacheControlMode: "soft", CacheControlInjectionPoints: []InjectionPoint{
				{Location: "message", Role: "developer"},
				{Location: "tool_config"},
				{Location: "message", Index: intp(2), Control: &CacheControl{Type: "ephemeral", TTL: "5m"}},
				{Location: "message", Role: "assistant", Control: &CacheControl{Type: "ephemeral"}},
			}},
			"nova-native": {ID: "amazon.nova-2-lite-v1:0", StructuredOutput: "native"},
			"claude-tool": {ID: "anthropic.claude-3-haiku-20240307-v1:0", StructuredOutput: "tool"},
			"llama":       {ID: "meta.llama3-70b-instruct-v1:0"},
			"embed":       {ID: "cohere.embed-v4:0", StructuredOutput: "native"},
		},
	}
}

func TestNewFromConfigCacheAndOutput(t *testing.T) {
	var warnings []string
	cfg := cacheConfig()
	cfg.Warn = func(alias, msg string) { warnings = append(warnings, alias+": "+msg) }
	p, err := NewFromConfig(cfg)
	if err != nil {
		t.Fatalf("NewFromConfig: %v", err)
	}
	tests := []struct {
		alias  string
		mode   cacheMode
		output outputPath
		points []oaichat.CheckedPoint
	}{
		{"claude", cacheStrict, outputNative, []oaichat.CheckedPoint{
			{Location: oaichat.PointMessageRole, Role: "system"},
			{Location: oaichat.PointMessageIndex, Index: -1, TTL: "1h"},
			{Location: oaichat.PointToolConfig},
		}},
		// Soft mode: the tools point is left out and the ttl removed.
		{"nova", cacheSoft, outputTool, []oaichat.CheckedPoint{
			{Location: oaichat.PointMessageRole, Role: "developer"},
			{Location: oaichat.PointMessageIndex, Index: 2},
			{Location: oaichat.PointMessageRole, Role: "assistant"},
		}},
		{"nova-native", cacheStrict, outputNative, nil},
		{"claude-tool", cacheStrict, outputTool, nil},
		{"llama", cacheStrict, outputNative, nil},
		{"embed", cacheStrict, outputNative, nil},
	}
	for _, tt := range tests {
		m, err := p.resolveModel(tt.alias)
		if err != nil {
			t.Fatalf("resolveModel(%q): %v", tt.alias, err)
		}
		if m.cacheMode != tt.mode || m.output != tt.output {
			t.Errorf("%s: cacheMode %v, output %v; want %v, %v", tt.alias, m.cacheMode, m.output, tt.mode, tt.output)
		}
		var got []oaichat.CheckedPoint
		if m.points != nil {
			got = *m.points
		}
		if !slices.Equal(got, tt.points) {
			t.Errorf("%s: points = %+v, want %+v", tt.alias, got, tt.points)
		}
	}
	want := []string{
		`nova: cache_control_injection_points[1] (tool_config): the nova family cannot cache tools; point dropped`,
		`nova: cache_control_injection_points[2] (message): the nova family cannot take a cache ttl; ttl dropped`,
	}
	if !slices.Equal(warnings, want) {
		t.Errorf("warnings = %q, want %q", warnings, want)
	}
}

func TestForcedAndRequestPoints(t *testing.T) {
	p, err := NewFromConfig(Config{
		Region:              "us-east-1",
		AllowUnlistedModels: true,
		Models: map[string]ModelConfig{
			"default":    {ID: "us.anthropic.claude-sonnet-5-5"},
			"native":     {ID: "us.anthropic.claude-sonnet-5-5", ForcedToolChoice: "native"},
			"auto":       {ID: "us.anthropic.claude-sonnet-5-5", ForcedToolChoice: "auto", RequestInjectionPoints: true},
			"nova-auto":  {ID: "amazon.nova-2-lite-v1:0", StructuredOutput: "native", ForcedToolChoice: "auto"},
			"nova-point": {ID: "amazon.nova-2-lite-v1:0", RequestInjectionPoints: true},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for alias, want := range map[string][2]bool{
		"default": {false, false}, "native": {false, false}, "auto": {true, true},
		"nova-auto": {true, false}, "nova-point": {false, true}, "anthropic.claude-opus-5-5": {false, false},
	} {
		m, err := p.resolveModel(alias)
		if err != nil {
			t.Fatal(err)
		}
		if got := [2]bool{m.forcedAuto, m.requestPoints}; got != want {
			t.Errorf("%s: forcedAuto, requestPoints = %v, want %v", alias, got, want)
		}
	}
}

func TestCacheModeDefaults(t *testing.T) {
	p, err := NewFromConfig(Config{
		Region:              "us-east-1",
		AllowUnlistedModels: true,
		Models:              map[string]ModelConfig{"nova": {ID: "amazon.nova-2-lite-v1:0", CacheControlMode: "strict"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if m, _ := p.resolveModel("nova"); m.cacheMode != cacheStrict {
		t.Errorf("alias mode = %v, want strict", m.cacheMode)
	}
	// Unlisted: the provider mode (default soft), the family default path, no points.
	for name, output := range map[string]outputPath{"amazon.nova-micro-v1:0": outputTool, "anthropic.claude-opus-5-5": outputNative} {
		m, err := p.resolveModel(name)
		if err != nil {
			t.Fatal(err)
		}
		if m.cacheMode != cacheSoft || m.output != output || m.points != nil {
			t.Errorf("%s: cacheMode %v, output %v, points %v", name, m.cacheMode, m.output, m.points)
		}
	}

	cfg := cacheConfig()
	cfg.AllowUnlistedModels = true
	cfg.Models = nil
	p, err = NewFromConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if m, _ := p.resolveModel("amazon.nova-micro-v1:0"); m.cacheMode != cacheStrict {
		t.Errorf("unlisted under a strict provider: cacheMode %v", m.cacheMode)
	}
}

func TestNewFromConfigCacheErrors(t *testing.T) {
	point := func(ip InjectionPoint) func(*Config) {
		return func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "us.anthropic.claude-sonnet-5-5", CacheControlInjectionPoints: []InjectionPoint{{Location: "tool_config"}, ip}}
		}
	}
	tests := []struct {
		name string
		edit func(*Config)
		want string
	}{
		{"provider mode", func(c *Config) { c.CacheControlMode = "lax" }, `cache_control_mode "lax" is not one of "soft", "strict"`},
		{"alias mode", func(c *Config) { c.Models["x"] = ModelConfig{ID: "m.x", CacheControlMode: "Strict"} }, `model "x": cache_control_mode "Strict" is not one of "soft", "strict"`},
		{"structured_output", func(c *Config) { c.Models["x"] = ModelConfig{ID: "m.x", StructuredOutput: "json"} }, `model "x": structured_output "json" is not one of "native", "tool"`},
		{"tool on embeddings", func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "amazon.titan-embed-text-v2:0", StructuredOutput: "tool"}
		}, `model "x": structured_output "tool" does not apply to the titan-embed-v2 family`},
		{"location", point(InjectionPoint{Location: "system"}), `model "x": cache_control_injection_points[1]: location "system" is not one of "message", "tool_config"`},
		{"no role or index", point(InjectionPoint{Location: "message"}), `model "x": cache_control_injection_points[1]: a message point needs role or index`},
		{"role", point(InjectionPoint{Location: "message", Role: "function"}), `model "x": cache_control_injection_points[1]: role "function" is not one of "system", "developer", "user", "assistant", "tool"`},
		{"control type", point(InjectionPoint{Location: "message", Role: "user", Control: &CacheControl{Type: "persistent"}}), `model "x": cache_control_injection_points[1]: control.type "persistent" is not "ephemeral"`},
		{"control type empty", point(InjectionPoint{Location: "message", Role: "user", Control: &CacheControl{TTL: "5m"}}), `model "x": cache_control_injection_points[1]: control.type "" is not "ephemeral"`},
		{"control ttl", point(InjectionPoint{Location: "message", Role: "user", Control: &CacheControl{Type: "ephemeral", TTL: "10m"}}), `model "x": cache_control_injection_points[1]: control.ttl "10m" is not one of "5m", "1h"`},
		{"strict: tools on nova", func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "amazon.nova-2-lite-v1:0", CacheControlMode: "strict", CacheControlInjectionPoints: []InjectionPoint{{Location: "tool_config"}}}
		}, `model "x": cache_control_injection_points[0] (tool_config): the nova family cannot cache tools, and cache_control_mode is strict`},
		{"strict: ttl on nova", func(c *Config) {
			c.CacheControlMode = "strict"
			c.Models["x"] = ModelConfig{ID: "amazon.nova-2-lite-v1:0", CacheControlInjectionPoints: []InjectionPoint{{Location: "message", Role: "system", Control: &CacheControl{Type: "ephemeral", TTL: "5m"}}}}
		}, `model "x": cache_control_injection_points[0] (message): the nova family cannot take a cache ttl, and cache_control_mode is strict`},
		{"strict: other family", func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "meta.llama3-70b-instruct-v1:0", CacheControlMode: "strict", CacheControlInjectionPoints: []InjectionPoint{{Location: "message", Index: intp(0)}}}
		}, `model "x": cache_control_injection_points[0] (message): the other family cannot cache messages, and cache_control_mode is strict`},
		{"forced_tool_choice value", func(c *Config) { c.Models["x"] = ModelConfig{ID: "m.x", ForcedToolChoice: "any"} }, `model "x": forced_tool_choice "any" is not one of "native", "auto"`},
		{"forced auto with tool output", func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "us.anthropic.claude-sonnet-5-5", StructuredOutput: "tool", ForcedToolChoice: "auto"}
		}, `model "x": forced_tool_choice "auto" needs the native structured output path, and this alias uses the tool path (the default for Nova and Claude older than 4.5); set structured_output: native`},
		{"forced auto on nova default", func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "amazon.nova-2-lite-v1:0", ForcedToolChoice: "auto"}
		}, `model "x": forced_tool_choice "auto" needs the native structured output path`},
		{"forced auto on older claude default", func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "anthropic.claude-sonnet-4-20250514-v1:0", ForcedToolChoice: "auto"}
		}, `model "x": forced_tool_choice "auto" needs the native structured output path`},
		{"forced on embeddings", func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "cohere.embed-v4:0", ForcedToolChoice: "native"}
		}, `model "x": forced_tool_choice does not apply to the cohere-embed-v4 family`},
		{"request points on embeddings", func(c *Config) {
			c.Models["x"] = ModelConfig{ID: "cohere.embed-v4:0", RequestInjectionPoints: true}
		}, `model "x": request_injection_points does not apply to the cohere-embed-v4 family`},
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

func derefDrops(p *[]string) []string {
	if p == nil {
		return nil
	}
	return *p
}
