package bedrock

import (
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"

	"github.com/temikus/butter/internal/provider"
)

// Config configures the Bedrock provider. It mirrors the provider's YAML
// block; this package does not import internal/config.
type Config struct {
	// AWS carries credentials, HTTP client and endpoint. Its Region is the
	// default when Region is empty.
	AWS    aws.Config
	Region string
	// ModelMap overrides the default Anthropic -> Bedrock ID map. It
	// applies to /v1/messages only.
	ModelMap map[string]string
	Models   map[string]ModelConfig // by client-facing alias
	// Provider-level defaults; see ModelConfig for inheritance.
	DropParams []string
	// AllowUnlistedModels sends an unlisted chat or embeddings model name
	// as the model ID, in the default region.
	AllowUnlistedModels bool
}

// ModelConfig is one client-facing alias. An empty Region and a nil
// DropParams inherit the provider value; a set value replaces it.
type ModelConfig struct {
	// ID is the foundation model or system inference profile ID. It sets
	// the model family, which picks the request and embeddings format.
	ID string
	// InferenceProfile, when set, is sent as the model ID in place of ID.
	InferenceProfile string
	Region           string
	DropParams       []string
}

// family is what ID says about the request format a model takes.
type family int

const (
	familyOther family = iota
	familyClaude
	familyNova
	familyCohereEmbedV3
	familyCohereEmbedV4
	familyTitanEmbedV2
)

func (f family) String() string {
	switch f {
	case familyClaude:
		return "claude"
	case familyNova:
		return "nova"
	case familyCohereEmbedV3:
		return "cohere-embed-v3"
	case familyCohereEmbedV4:
		return "cohere-embed-v4"
	case familyTitanEmbedV2:
		return "titan-embed-v2"
	}
	return "other"
}

// detectFamily reads a foundation model ID ("amazon.nova-2-lite-v1:0"), a
// system inference profile ID ("us.anthropic.claude-sonnet-5-5") or a
// foundation model ARN.
func detectFamily(id string) family {
	if strings.HasPrefix(id, "arn:") {
		i := strings.LastIndexByte(id, '/')
		if i < 0 {
			return familyOther
		}
		id = id[i+1:]
	}
	vendor, name, ok := strings.Cut(id, ".")
	if ok && !isVendor(vendor) {
		// A profile's geography prefix comes first: us., eu., global. ...
		vendor, name, ok = strings.Cut(name, ".")
	}
	if !ok {
		return familyOther
	}
	switch vendor {
	case "anthropic":
		if strings.HasPrefix(name, "claude-") {
			return familyClaude
		}
	case "amazon":
		switch {
		case strings.HasPrefix(name, "nova-"):
			return familyNova
		case strings.HasPrefix(name, "titan-embed-text-v2"):
			return familyTitanEmbedV2
		}
	case "cohere":
		switch {
		case strings.HasPrefix(name, "embed-v4"):
			return familyCohereEmbedV4
		case strings.HasPrefix(name, "embed-english-v3"), strings.HasPrefix(name, "embed-multilingual-v3"):
			return familyCohereEmbedV3
		}
	}
	return familyOther
}

func isVendor(s string) bool {
	return s == "anthropic" || s == "amazon" || s == "cohere"
}

// adaptiveClaude reports whether id names Claude 4.6 or later, which
// takes adaptive thinking and an effort level; older Claude takes a
// thinking budget. An ID it cannot read counts as older.
func adaptiveClaude(id string) bool {
	if detectFamily(id) != familyClaude {
		return false
	}
	_, name, _ := strings.Cut(id, "anthropic.claude-")
	tokens := strings.Split(name, "-")
	if len(tokens) < 2 || tokens[0] == "" || isDigit(tokens[0][0]) {
		return false // claude-3-7-sonnet-... or claude-instant-v1
	}
	major, ok := versionNumber(tokens[1])
	if !ok {
		return false
	}
	minor := 0
	if len(tokens) > 2 {
		minor, _ = versionNumber(tokens[2])
	}
	return major > 4 || major == 4 && minor >= 6
}

// versionNumber reads a one- or two-digit version token. Dates and
// suffixes such as "v1:0" are not versions.
func versionNumber(s string) (int, bool) {
	if len(s) == 0 || len(s) > 2 || !isDigit(s[0]) || !isDigit(s[len(s)-1]) {
		return 0, false
	}
	n := int(s[0] - '0')
	if len(s) == 2 {
		n = n*10 + int(s[1]-'0')
	}
	return n, true
}

func isDigit(c byte) bool { return c >= '0' && c <= '9' }

// model is a resolved alias. Listed models are built once in NewFromConfig
// and shared; do not modify one.
type model struct {
	alias      string // client-facing name
	modelID    string // sent as modelId: InferenceProfile, else ID
	family     family
	adaptive   bool // Claude 4.6 or later, read from ID (not the profile)
	region     string
	client     *bedrockruntime.Client // the region's shared client
	dropParams []string
	unlisted   bool // resolved under allow_unlisted_models
}

// drops reports whether the alias lists param in drop_params.
func (m *model) drops(param string) bool {
	return slices.Contains(m.dropParams, param)
}

// resolveModel maps a chat or embeddings model name to its alias. An
// unlisted name is a 404 ProviderError unless allow_unlisted_models is set.
func (p *Provider) resolveModel(name string) (*model, error) {
	if m, ok := p.models[name]; ok {
		return m, nil
	}
	if !p.allowUnlisted || name == "" {
		return nil, &provider.ProviderError{
			StatusCode: http.StatusNotFound,
			Message:    fmt.Sprintf("bedrock: model %q is not configured", name),
		}
	}
	m := p.unlistedDefaults
	m.alias, m.modelID, m.family, m.unlisted = name, name, detectFamily(name), true
	m.adaptive = adaptiveClaude(name)
	m.dropParams = slices.Clone(m.dropParams)
	return &m, nil
}

// messagesTarget picks the client and model ID for a /v1/messages model:
// an alias first, then model_map and the convention fallback in the
// default region. allow_unlisted_models does not apply here.
func (p *Provider) messagesTarget(name string) (*bedrockruntime.Client, string) {
	if m, ok := p.models[name]; ok {
		return m.client, m.modelID
	}
	return p.defaultClient, p.MapModel(name)
}

// buildModels resolves every alias and the unlisted-model defaults.
func (p *Provider) buildModels(cfg Config) error {
	p.unlistedDefaults = model{
		region:     p.defaultRegion,
		client:     p.defaultClient,
		dropParams: slices.Clone(cfg.DropParams),
	}
	p.models = make(map[string]*model, len(cfg.Models))
	for _, alias := range sortedKeys(cfg.Models) {
		m, err := p.buildModel(cfg.AWS, alias, cfg.Models[alias])
		if err != nil {
			if alias == "" {
				return err
			}
			return fmt.Errorf("model %q: %w", alias, err)
		}
		p.models[alias] = m
	}
	return nil
}

func (p *Provider) buildModel(awsCfg aws.Config, alias string, mc ModelConfig) (*model, error) {
	if alias == "" {
		return nil, errors.New("alias name is empty")
	}
	if mc.ID == "" {
		return nil, errors.New("id is required")
	}
	m := p.unlistedDefaults
	m.alias, m.modelID, m.family = alias, mc.ID, detectFamily(mc.ID)
	m.adaptive = adaptiveClaude(mc.ID)
	if mc.InferenceProfile != "" {
		m.modelID = mc.InferenceProfile
	}
	if mc.Region != "" {
		if !validRegion(mc.Region) {
			return nil, fmt.Errorf("region %q is not a valid AWS region", mc.Region)
		}
		m.region, m.client = mc.Region, p.client(awsCfg, mc.Region)
	}
	if m.region == "" {
		return nil, errors.New("no region: set region on the alias or the provider")
	}
	if region, isARN, err := arnRegion(mc.InferenceProfile); err != nil {
		return nil, err
	} else if isARN && region != m.region {
		return nil, fmt.Errorf("inference_profile is in region %q, but the alias uses %q", region, m.region)
	}
	if mc.DropParams != nil {
		m.dropParams = slices.Clone(mc.DropParams)
	}
	return &m, nil
}

// client returns the shared client for region, creating it once.
func (p *Provider) client(awsCfg aws.Config, region string) *bedrockruntime.Client {
	if c, ok := p.clients[region]; ok {
		return c
	}
	c := bedrockruntime.NewFromConfig(awsCfg, func(o *bedrockruntime.Options) { o.Region = region })
	p.clients[region] = c
	return c
}

// arnRegion reads the region of "arn:partition:bedrock:region:account:resource".
func arnRegion(s string) (region string, isARN bool, err error) {
	if !strings.HasPrefix(s, "arn:") {
		return "", false, nil
	}
	parts := strings.SplitN(s, ":", 6)
	if len(parts) < 6 || parts[3] == "" {
		return "", true, fmt.Errorf("inference_profile %q is not a valid ARN", s)
	}
	return parts[3], true, nil
}

// validRegion accepts lowercase words of letters and digits joined by
// single hyphens, such as us-gov-west-1. The region becomes part of the
// endpoint host, so nothing else may pass.
func validRegion(s string) bool {
	if s == "" || s[0] == '-' || s[len(s)-1] == '-' || strings.Contains(s, "--") {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < 'a' || c > 'z') && (c < '0' || c > '9') && c != '-' {
			return false
		}
	}
	return true
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}
