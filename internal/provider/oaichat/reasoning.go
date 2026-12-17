package oaichat

import (
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
)

// CheckEffort checks a reasoning_effort value. thinking is whether the
// client also sent a thinking object. Which families take reasoning at all
// is the caller's check.
func CheckEffort(effort string, thinking bool) error {
	switch effort {
	case "minimal", "low", "medium", "high", "xhigh", "max":
	case "none":
		if thinking {
			return badRequest(`"thinking" cannot be sent with reasoning_effort "none"`)
		}
	default:
		return badRequest(fmt.Sprintf("reasoning_effort %q is not supported", effort))
	}
	return nil
}

// EffortLevel is the effort sent for a reasoning_effort: minimal has no
// effort level of its own.
func EffortLevel(e string) string {
	if e == "minimal" {
		return "low"
	}
	return e
}

// thinkingBudgetLevels are the reasoning_effort values that map to a
// thinking budget on Claude older than 4.6, in ThinkingBudgets order.
var thinkingBudgetLevels = [...]string{"minimal", "low", "medium", "high", "xhigh", "max"}

// ThinkingBudgets holds budget_tokens per thinkingBudgetLevels entry.
type ThinkingBudgets [len(thinkingBudgetLevels)]int32

// defaultThinkingBudgets apply to a level thinking_budgets does not set.
var defaultThinkingBudgets = ThinkingBudgets{1024, 1024, 2048, 4096, 8192, 16384}

// MinThinkingBudget is the smallest budget_tokens Claude takes.
const MinThinkingBudget = 1024

// BudgetHeadroom is added to a mapped budget for max tokens when the
// client sent none: the upstream rejects max tokens at or below the budget.
const BudgetHeadroom = 4096

// MaxThinkingBudget is the largest configured budget: FitThinkingBudget
// adds BudgetHeadroom to it for max tokens, an int32.
const MaxThinkingBudget = math.MaxInt32 - BudgetHeadroom

// Budget returns the budget for effort, or 0 for a level with none.
func (t *ThinkingBudgets) Budget(effort string) int32 {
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

// BuildThinkingBudgets applies a provider's thinking_budgets over the
// defaults. The result is the provider's own copy.
func BuildThinkingBudgets(cfg map[string]int) (*ThinkingBudgets, error) {
	t := defaultThinkingBudgets
	for _, level := range slices.Sorted(maps.Keys(cfg)) {
		i := slices.Index(thinkingBudgetLevels[:], level)
		if i < 0 {
			return nil, fmt.Errorf(`thinking_budgets: %q is not one of "minimal", "low", "medium", "high", "xhigh", "max"`, level)
		}
		v := cfg[level]
		if v < MinThinkingBudget || v > MaxThinkingBudget {
			return nil, fmt.Errorf("thinking_budgets: %s is %d; it must be between %d and %d", level, v, MinThinkingBudget, MaxThinkingBudget)
		}
		t[i] = int32(v)
	}
	return &t, nil
}

// FitThinkingBudget fits a mapped budget to max tokens, which the upstream
// needs above the budget. maxTokens is the value to send: the client's,
// or the budget plus BudgetHeadroom when it sent none. A client value at
// or below the budget lowers the budget to that value minus 1, or is a 400
// when that is under MinThinkingBudget. A client value MaxTokensLimit
// rejects is its 400.
func (r *Request) FitThinkingBudget(budget int32) (fitted, maxTokens int32, err error) {
	maxTokens, sent, err := r.MaxTokensLimit()
	if err != nil {
		return 0, 0, err
	}
	if !sent {
		return budget, budget + BudgetHeadroom, nil
	}
	if maxTokens > budget {
		return budget, maxTokens, nil
	}
	if maxTokens-1 >= MinThinkingBudget {
		return maxTokens - 1, maxTokens, nil
	}
	name := "max_tokens"
	if r.MaxCompletionTokens != nil {
		name = "max_completion_tokens"
	}
	return 0, 0, badRequest(fmt.Sprintf("%s %d leaves no room for a thinking budget of %d or more (the reasoning_effort budget is %d); raise %s above %d",
		name, maxTokens, MinThinkingBudget, budget, name, MinThinkingBudget))
}

// ClaudeThinking is the reasoning a Claude request sends.
type ClaudeThinking struct {
	// Thinking is the thinking object, or nil for none. A client object
	// keeps its json.Number values.
	Thinking map[string]any
	Effort   string // the effort level, or "" for none
	// MaxTokens is the max tokens a budget needs when the client sent
	// none, or 0.
	MaxTokens int32
}

// ClaudeReasoning maps reasoning_effort and a client thinking object for
// Claude. adaptive is Claude 4.6 and later: adaptive thinking plus an
// effort level. Older Claude: a thinking budget from budgets. A client
// thinking object replaces butter's own; on adaptive Claude an enabled one
// becomes adaptive. The caller has checked the effort with CheckEffort.
func (r *Request) ClaudeReasoning(adaptive bool, budgets *ThinkingBudgets) (ClaudeThinking, error) {
	var e string
	if r.ReasoningEffort != nil {
		e = *r.ReasoningEffort
	}
	switch {
	case r.Thinking != nil:
		var out ClaudeThinking
		if adaptive && e != "" {
			out.Effort = EffortLevel(e)
		}
		out.Thinking = r.Thinking
		if adaptive && r.Thinking["type"] == "enabled" {
			out.Thinking = adaptiveThinking(r.Thinking)
		}
		return out, nil
	case e == "none" && adaptive:
		return ClaudeThinking{Thinking: map[string]any{"type": "disabled"}}, nil
	case e == "none":
		return ClaudeThinking{}, nil // thinking is off by default on older Claude
	case adaptive:
		return ClaudeThinking{Thinking: map[string]any{"type": "adaptive", "display": "summarized"}, Effort: EffortLevel(e)}, nil
	}
	budget, maxTokens, err := r.FitThinkingBudget(budgets.Budget(e))
	if err != nil {
		return ClaudeThinking{}, err
	}
	out := ClaudeThinking{Thinking: map[string]any{"type": "enabled", "budget_tokens": budget}}
	if r.MaxTokens == nil && r.MaxCompletionTokens == nil {
		out.MaxTokens = maxTokens
	}
	return out, nil
}

// adaptiveThinking turns an enabled thinking object into adaptive thinking,
// which Claude 4.6 and later require: the budget is dropped (effort comes
// from reasoning_effort) and display defaults to summarized.
func adaptiveThinking(t map[string]any) map[string]any {
	out := make(map[string]any, len(t)+1)
	for k, v := range t {
		if k != "budget_tokens" {
			out[k] = v
		}
	}
	out["type"] = "adaptive"
	if _, ok := out["display"]; !ok {
		out["display"] = "summarized"
	}
	return out
}

// ClaudeAtLeast reports whether a Claude model ID names Claude major.minor
// or later. It reads Bedrock IDs ("us.anthropic.claude-sonnet-4-5-...")
// and bare Vertex IDs ("claude-haiku-4-5@20251001"). An ID it cannot read
// counts as older.
func ClaudeAtLeast(id string, major, minor int) bool {
	_, name, found := strings.Cut(id, "anthropic.claude-")
	if !found {
		if name, found = strings.CutPrefix(id, "claude-"); !found {
			return false
		}
		name, _, _ = strings.Cut(name, "@") // Vertex version date
	}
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
