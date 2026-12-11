package bedrock

import (
	"errors"
	"fmt"
	"math"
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
	// CacheControlMode is "soft" (default) or "strict": what to do with a
	// cache marker the model family cannot take.
	CacheControlMode string
	// ThinkingBudgets overrides budget_tokens per reasoning_effort level
	// for Claude older than 4.6. A level it does not set keeps the default.
	ThinkingBudgets map[string]int
	// Warn, when set, receives one startup warning per soft-mode injection
	// point (or ttl) that NewFromConfig leaves out.
	Warn func(alias, msg string)
}

// ModelConfig is one client-facing alias. An empty Region, CacheControlMode
// and a nil DropParams inherit the provider value; a set value replaces it.
type ModelConfig struct {
	// ID is the foundation model or system inference profile ID. It sets
	// the model family, which picks the request and embeddings format.
	ID string
	// InferenceProfile, when set, is sent as the model ID in place of ID.
	InferenceProfile string
	Region           string
	DropParams       []string
	CacheControlMode string
	// StructuredOutput is "native" or "tool"; empty means tool for Nova and
	// Claude older than 4.5, native for every other model.
	StructuredOutput            string
	CacheControlInjectionPoints []InjectionPoint
	// ForcedToolChoice is "native" (default) or "auto". With auto, a client
	// tool_choice of required or a named function is sent as Converse
	// auto, for models that reject any and tool.
	ForcedToolChoice string
	// RequestInjectionPoints lets a request body's
	// cache_control_injection_points replace CacheControlInjectionPoints.
	RequestInjectionPoints bool
}

// InjectionPoint is a cache marker butter adds to each chat request.
type InjectionPoint struct {
	Location string // "message" or "tool_config"
	Role     string // message points: every message with this role
	Index    *int   // message points: this position; wins over Role
	Control  *CacheControl
}

// CacheControl is a cache marker; nil means {type: ephemeral}.
type CacheControl struct {
	Type string // "ephemeral"
	TTL  string // "", "5m" or "1h"
}

// outputToolName is the forced tool that carries structured output when
// the alias's path is outputTool. A client tool may not use the name.
const outputToolName = "butter_structured_output"

// family is what ID says about the request format a model takes.
type family uint8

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

func (f family) embeddings() bool {
	return f == familyCohereEmbedV3 || f == familyCohereEmbedV4 || f == familyTitanEmbedV2
}

// defaultOutput is the structured output path when the alias sets none.
// Nova and Claude older than 4.5 have no native structured output; id is
// read only for Claude.
func (f family) defaultOutput(id string) outputPath {
	switch {
	case f == familyNova:
		return outputTool
	case f == familyClaude && !claudeAtLeast(id, 4, 5):
		return outputTool
	}
	return outputNative
}

// cacheSite is where a cache marker sits, or cacheTTL for its ttl.
type cacheSite uint8

const (
	cacheSystem cacheSite = iota
	cacheMessages
	cacheTools
	cacheTTL
)

func (s cacheSite) String() string {
	switch s {
	case cacheSystem:
		return "system"
	case cacheMessages:
		return "messages"
	case cacheTools:
		return "tools"
	}
	return "ttl"
}

// canCache reports whether the family takes a cache marker at s. Source:
// the AWS prompt caching page, "Supported models, Regions, and explicit
// caching limits" (read 2026-12-11). Nova takes a 5-minute TTL only.
func (f family) canCache(s cacheSite) bool {
	switch f {
	case familyClaude:
		return true
	case familyNova:
		return s == cacheSystem || s == cacheMessages
	}
	return false
}

// cacheMode is what to do with a cache marker the family cannot take.
type cacheMode uint8

const (
	cacheSoft   cacheMode = iota // drop the marker, or its ttl
	cacheStrict                  // reject the request (or, for a point, the config)
)

func parseCacheMode(s string) (cacheMode, error) {
	switch s {
	case "", "soft":
		return cacheSoft, nil
	case "strict":
		return cacheStrict, nil
	}
	return 0, fmt.Errorf(`cache_control_mode %q is not one of "soft", "strict"`, s)
}

// outputPath is how a json_schema response_format reaches the model.
type outputPath uint8

const (
	outputNative outputPath = iota // outputConfig.textFormat
	outputTool                     // forced tool named outputToolName
)

// pointLocation is where an injection point puts its marker.
type pointLocation uint8

const (
	pointMessageIndex pointLocation = iota // the message at index
	pointMessageRole                       // every message with role
	pointToolConfig                        // the last tool
)

// injectionPoint is a checked InjectionPoint: the family can take it, and
// its ttl when set, so the request path does no capability check.
type injectionPoint struct {
	location pointLocation
	index    int    // pointMessageIndex; negative counts from the end
	role     string // pointMessageRole
	ttl      string // "", "5m" or "1h"
}

var pointRoles = []string{"system", "developer", "user", "assistant", "tool"}

// checkPoint validates ip and returns where it sits.
func checkPoint(ip InjectionPoint) (injectionPoint, cacheSite, error) {
	var pt injectionPoint
	if c := ip.Control; c != nil {
		if c.Type != "ephemeral" {
			return pt, 0, fmt.Errorf(`control.type %q is not "ephemeral"`, c.Type)
		}
		if c.TTL != "" && c.TTL != "5m" && c.TTL != "1h" {
			return pt, 0, fmt.Errorf(`control.ttl %q is not one of "5m", "1h"`, c.TTL)
		}
		pt.ttl = c.TTL
	}
	switch ip.Location {
	case "tool_config":
		pt.location = pointToolConfig
		return pt, cacheTools, nil
	case "message":
	default:
		return pt, 0, fmt.Errorf(`location %q is not one of "message", "tool_config"`, ip.Location)
	}
	if ip.Role != "" && !slices.Contains(pointRoles, ip.Role) {
		return pt, 0, fmt.Errorf(`role %q is not one of "system", "developer", "user", "assistant", "tool"`, ip.Role)
	}
	switch {
	case ip.Index != nil:
		// An index may land on a system message too; every family in the
		// table caches system and messages alike.
		pt.location, pt.index = pointMessageIndex, *ip.Index
		return pt, cacheMessages, nil
	case ip.Role == "":
		return pt, 0, errors.New("a message point needs role or index")
	case ip.Role == "system" || ip.Role == "developer":
		pt.location, pt.role = pointMessageRole, ip.Role
		return pt, cacheSystem, nil
	}
	pt.location, pt.role = pointMessageRole, ip.Role
	return pt, cacheMessages, nil
}

// buildPoints checks the alias's points against its family. In soft mode a
// point (or ttl) the family cannot take is left out, with a warning.
func buildPoints(f family, mode cacheMode, points []InjectionPoint, warn func(string)) (*[]injectionPoint, error) {
	var out []injectionPoint
	for i, ip := range points {
		pt, site, err := checkPoint(ip)
		if err != nil {
			return nil, fmt.Errorf("cache_control_injection_points[%d]: %w", i, err)
		}
		name := fmt.Sprintf("cache_control_injection_points[%d] (%s)", i, ip.Location)
		if !f.canCache(site) {
			if mode == cacheStrict {
				return nil, fmt.Errorf("%s: the %v family cannot cache %v, and cache_control_mode is strict", name, f, site)
			}
			warn(fmt.Sprintf("%s: the %v family cannot cache %v; point dropped", name, f, site))
			continue
		}
		if pt.ttl != "" && !f.canCache(cacheTTL) {
			if mode == cacheStrict {
				return nil, fmt.Errorf("%s: the %v family cannot take a cache ttl, and cache_control_mode is strict", name, f)
			}
			warn(fmt.Sprintf("%s: the %v family cannot take a cache ttl; ttl dropped", name, f))
			pt.ttl = ""
		}
		out = append(out, pt)
	}
	if len(out) == 0 {
		return nil, nil
	}
	return &out, nil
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

// adaptiveClaude reports whether a Claude-family id names Claude 4.6 or
// later, which takes adaptive thinking and an effort level; older Claude
// takes a thinking budget. An ID it cannot read counts as older. The
// caller checks the family.
func adaptiveClaude(id string) bool {
	return claudeAtLeast(id, 4, 6)
}

// claudeAtLeast reports whether a Claude-family id names Claude major.minor
// or later. An ID it cannot read counts as older.
func claudeAtLeast(id string, major, minor int) bool {
	_, name, _ := strings.Cut(id, "anthropic.claude-")
	tokens := strings.Split(name, "-")
	if len(tokens) < 2 || tokens[0] == "" || isDigit(tokens[0][0]) {
		return false // claude-3-7-sonnet-... or claude-instant-v1
	}
	got, ok := versionNumber(tokens[1])
	if !ok {
		return false
	}
	gotMinor := 0
	if len(tokens) > 2 {
		gotMinor, _ = versionNumber(tokens[2])
	}
	return got > major || got == major && gotMinor >= minor
}

// thinkingBudgetLevels are the reasoning_effort values that map to a
// thinking budget on Claude older than 4.6, in thinkingBudgets order.
var thinkingBudgetLevels = [...]string{"minimal", "low", "medium", "high", "xhigh", "max"}

// thinkingBudgets holds budget_tokens per thinkingBudgetLevels entry.
type thinkingBudgets [len(thinkingBudgetLevels)]int32

// defaultThinkingBudgets apply to a level thinking_budgets does not set.
var defaultThinkingBudgets = thinkingBudgets{1024, 1024, 2048, 4096, 8192, 16384}

// minThinkingBudget is the smallest budget_tokens Claude takes.
const minThinkingBudget = 1024

// maxThinkingBudget is the largest configured budget: thinkingBudget adds
// budgetHeadroom to it for maxTokens, an int32.
const maxThinkingBudget = math.MaxInt32 - budgetHeadroom

// budget returns the budget for effort, or 0 for a level with none.
func (t *thinkingBudgets) budget(effort string) int32 {
	if t == nil {
		t = &defaultThinkingBudgets
	}
	for i, level := range thinkingBudgetLevels {
		if level == effort {
			return t[i]
		}
	}
	return 0
}

// buildThinkingBudgets applies the provider's thinking_budgets over the
// defaults.
func buildThinkingBudgets(cfg map[string]int) (*thinkingBudgets, error) {
	if cfg == nil {
		return &defaultThinkingBudgets, nil
	}
	t := defaultThinkingBudgets
	for _, level := range sortedKeys(cfg) {
		i := slices.Index(thinkingBudgetLevels[:], level)
		if i < 0 {
			return nil, fmt.Errorf(`thinking_budgets: %q is not one of "minimal", "low", "medium", "high", "xhigh", "max"`, level)
		}
		v := cfg[level]
		if v < minThinkingBudget || v > maxThinkingBudget {
			return nil, fmt.Errorf("thinking_budgets: %s is %d; it must be between %d and %d", level, v, minThinkingBudget, maxThinkingBudget)
		}
		t[i] = int32(v)
	}
	return &t, nil
}

// versionNumber reads a one- or two-digit version token, with an optional
// ":N" suffix ("5:0"). Dates and suffixes such as "v1:0" are not versions.
func versionNumber(s string) (int, bool) {
	s, _, _ = strings.Cut(s, ":")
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
// Fields are ordered so the struct stays 88 bytes (TestModelSize).
type model struct {
	alias   string // client-facing name
	modelID string // sent as modelId: InferenceProfile, else ID
	region  string
	client  *bedrockruntime.Client // the region's shared client
	// dropParams is shared with the provider defaults for unlisted names:
	// never write to it.
	dropParams *[]string
	// points is nil when the alias has none (always for unlisted names).
	// A pointer, not a slice, keeps the struct small.
	points *[]injectionPoint
	// budgets is the provider's table, shared by all its aliases.
	budgets   *thinkingBudgets
	family    family
	cacheMode cacheMode
	output    outputPath
	adaptive  bool // Claude 4.6 or later, read from ID (not the profile)
	unlisted  bool // resolved under allow_unlisted_models
	// forcedAuto sends a forced client tool_choice as auto.
	forcedAuto bool
	// requestPoints accepts cache_control_injection_points in the body.
	requestPoints bool
}

// drops reports whether the alias lists param in drop_params.
func (m *model) drops(param string) bool {
	return m.dropParams != nil && slices.Contains(*m.dropParams, param)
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
	m.adaptive = m.family == familyClaude && adaptiveClaude(name)
	m.output = m.family.defaultOutput(name)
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
	mode, err := parseCacheMode(cfg.CacheControlMode)
	if err != nil {
		return err
	}
	budgets, err := buildThinkingBudgets(cfg.ThinkingBudgets)
	if err != nil {
		return err
	}
	if p.allowUnlisted && p.defaultRegion == "" {
		return errors.New("allow_unlisted_models: no region: set region on the provider")
	}
	p.unlistedDefaults = model{
		region:     p.defaultRegion,
		client:     p.defaultClient,
		dropParams: dropList(cfg.DropParams),
		budgets:    budgets,
		cacheMode:  mode,
	}
	p.models = make(map[string]*model, len(cfg.Models))
	for _, alias := range sortedKeys(cfg.Models) {
		warn := func(msg string) {
			if cfg.Warn != nil {
				cfg.Warn(alias, msg)
			}
		}
		m, err := p.buildModel(cfg.AWS, alias, cfg.Models[alias], warn)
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

func (p *Provider) buildModel(awsCfg aws.Config, alias string, mc ModelConfig, warn func(string)) (*model, error) {
	if alias == "" {
		return nil, errors.New("alias name is empty")
	}
	if mc.ID == "" {
		return nil, errors.New("id is required")
	}
	m := p.unlistedDefaults
	m.alias, m.modelID, m.family = alias, mc.ID, detectFamily(mc.ID)
	m.adaptive = m.family == familyClaude && adaptiveClaude(mc.ID)
	if err := m.setCacheAndOutput(mc, warn); err != nil {
		return nil, err
	}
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
		m.dropParams = dropList(mc.DropParams)
	}
	return &m, nil
}

// setCacheAndOutput sets the alias's cache mode (the provider's unless set),
// structured output path and injection points. m.family must be set.
func (m *model) setCacheAndOutput(mc ModelConfig, warn func(string)) error {
	if mc.CacheControlMode != "" {
		mode, err := parseCacheMode(mc.CacheControlMode)
		if err != nil {
			return err
		}
		m.cacheMode = mode
	}
	switch mc.StructuredOutput {
	case "":
		m.output = m.family.defaultOutput(mc.ID)
	case "native":
		m.output = outputNative
	case "tool":
		if m.family.embeddings() {
			return fmt.Errorf(`structured_output "tool" does not apply to the %v family`, m.family)
		}
		m.output = outputTool
	default:
		return fmt.Errorf(`structured_output %q is not one of "native", "tool"`, mc.StructuredOutput)
	}
	if err := m.setForcedAndRequestPoints(mc); err != nil {
		return err
	}
	points, err := buildPoints(m.family, m.cacheMode, mc.CacheControlInjectionPoints, warn)
	if err != nil {
		return err
	}
	m.points = points
	return nil
}

// setForcedAndRequestPoints sets forcedAuto and requestPoints. m.family and
// m.output must be set.
func (m *model) setForcedAndRequestPoints(mc ModelConfig) error {
	if m.family.embeddings() {
		switch {
		case mc.ForcedToolChoice != "":
			return fmt.Errorf("forced_tool_choice does not apply to the %v family", m.family)
		case mc.RequestInjectionPoints:
			return fmt.Errorf("request_injection_points does not apply to the %v family", m.family)
		}
	}
	switch mc.ForcedToolChoice {
	case "", "native":
	case "auto":
		// The structured output fallback needs a forced tool.
		if m.output == outputTool {
			return errors.New(`forced_tool_choice "auto" needs the native structured output path, and this alias uses the tool path (the default for Nova and Claude older than 4.5); set structured_output: native`)
		}
		m.forcedAuto = true
	default:
		return fmt.Errorf(`forced_tool_choice %q is not one of "native", "auto"`, mc.ForcedToolChoice)
	}
	m.requestPoints = mc.RequestInjectionPoints
	return nil
}

// client returns the shared client for region, creating it once.
func (p *Provider) client(awsCfg aws.Config, region string) *bedrockruntime.Client {
	if c, ok := p.clients[region]; ok {
		return c
	}
	c := bedrockruntime.NewFromConfig(awsCfg, func(o *bedrockruntime.Options) {
		o.Region = region
		o.HTTPClient = eofSafeClient{o.HTTPClient}
	})
	p.clients[region] = c
	return c
}

// arnRegion reads the region of "arn:partition:bedrock:region:account:resource".
// Any resource type passes: Bedrock takes several.
func arnRegion(s string) (region string, isARN bool, err error) {
	if !strings.HasPrefix(s, "arn:") {
		return "", false, nil
	}
	parts := strings.SplitN(s, ":", 6)
	if len(parts) < 6 || parts[1] == "" || parts[2] != "bedrock" || parts[3] == "" || parts[5] == "" {
		return "", true, fmt.Errorf("inference_profile %q is not a Bedrock ARN (arn:<partition>:bedrock:<region>:<account>:<resource>)", s)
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

func dropList(params []string) *[]string {
	if params == nil {
		return nil
	}
	c := slices.Clone(params)
	return &c
}
