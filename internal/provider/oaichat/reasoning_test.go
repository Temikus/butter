package oaichat

import (
	"encoding/json"
	"math"
	"reflect"
	"strings"
	"testing"
)

func TestClaudeAtLeast(t *testing.T) {
	tests := []struct {
		id                   string
		atLeast45, atLeast46 bool
	}{
		// Bedrock IDs.
		{"anthropic.claude-3-7-sonnet-20250219-v1:0", false, false},
		{"anthropic.claude-sonnet-4-20250514-v1:0", false, false},
		{"global.anthropic.claude-sonnet-4-5-20250929-v1:0", true, false},
		{"arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0", true, false},
		{"anthropic.claude-opus-4-6-v1", true, true},
		{"us.anthropic.claude-sonnet-5-5", true, true},
		{"anthropic.claude-sonnet-5:0", true, true},
		{"anthropic.claude-instant-v1", false, false},
		{"anthropic.claude-", false, false},
		// Vertex IDs.
		{"claude-sonnet-4-6", true, true},
		{"claude-haiku-4-5@20251001", true, false},
		{"claude-sonnet-4-5@20250929", true, false},
		{"claude-opus-4-1@20250805", false, false},
		{"claude-opus-4@20250514", false, false},
		{"claude-sonnet-5", true, true},
		{"claude-opus-4-7@20260101", true, true},
		{"claude-3-7-sonnet@20250219", false, false},
		{"claude-3-5-haiku", false, false},
		{"claude-sonnet-4-6@", true, true},
		{"claude-", false, false},
		{"claude", false, false},
		// Neither form.
		{"gemini-2.5-pro", false, false},
		{"gpt-5-0", false, false},
		{"mistral-large-5-1", false, false},
		{"", false, false},
	}
	for _, tt := range tests {
		if got := ClaudeAtLeast(tt.id, 4, 5); got != tt.atLeast45 {
			t.Errorf("ClaudeAtLeast(%q, 4, 5) = %v, want %v", tt.id, got, tt.atLeast45)
		}
		if got := ClaudeAtLeast(tt.id, 4, 6); got != tt.atLeast46 {
			t.Errorf("ClaudeAtLeast(%q, 4, 6) = %v, want %v", tt.id, got, tt.atLeast46)
		}
	}
}

func TestCheckEffort(t *testing.T) {
	for _, e := range []string{"minimal", "low", "medium", "high", "xhigh", "max", "none"} {
		if err := CheckEffort(e, false); err != nil {
			t.Errorf("%s: %v", e, err)
		}
	}
	if err := CheckEffort("high", true); err != nil {
		t.Errorf("high with thinking: %v", err)
	}
	assertBadRequest(t, CheckEffort("none", true), `"thinking" cannot be sent with reasoning_effort "none"`)
	assertBadRequest(t, CheckEffort("extreme", false), `reasoning_effort "extreme" is not supported`)
	if EffortLevel("minimal") != "low" || EffortLevel("high") != "high" {
		t.Error("EffortLevel")
	}
}

func TestBuildThinkingBudgets(t *testing.T) {
	b, err := BuildThinkingBudgets(map[string]int{"low": 2000, "max": 32000})
	if err != nil {
		t.Fatal(err)
	}
	if got := [...]int32{b.Budget("minimal"), b.Budget("low"), b.Budget("max"), b.Budget("none")}; got != [...]int32{1024, 2000, 32000, 0} {
		t.Errorf("budgets = %v", got)
	}
	// A provider writing through its table must not change the defaults.
	if b, _ := BuildThinkingBudgets(nil); b == &defaultThinkingBudgets || *b != defaultThinkingBudgets {
		t.Errorf("nil config = %p %v, want a copy of the defaults", b, b)
	} else if b[0] = 1; defaultThinkingBudgets[0] != 1024 {
		t.Error("writing a provider table changed the defaults")
	}
	var nilTable *ThinkingBudgets
	if nilTable.Budget("medium") != 2048 {
		t.Error("nil table does not read the defaults")
	}
	// Levels are checked in sorted order, so the first error is stable.
	_, err = BuildThinkingBudgets(map[string]int{"medium": 1, "high": 1})
	if err == nil || !strings.Contains(err.Error(), "thinking_budgets: high is 1;") {
		t.Errorf("err = %v", err)
	}
	_, err = BuildThinkingBudgets(map[string]int{"max": math.MaxInt32 - BudgetHeadroom + 1})
	if err == nil || !strings.Contains(err.Error(), "thinking_budgets: max is 2147479552; it must be between 1024 and 2147479551") {
		t.Errorf("err = %v", err)
	}
}

func TestFitThinkingBudget(t *testing.T) {
	cases := []struct {
		extra             string
		budget            int32
		fitted, maxTokens int32
		err               string
	}{
		{extra: ``, budget: 2048, fitted: 2048, maxTokens: 2048 + BudgetHeadroom},
		{extra: `"max_tokens":5000`, budget: 2048, fitted: 2048, maxTokens: 5000},
		{extra: `"max_tokens":2048`, budget: 2048, fitted: 2047, maxTokens: 2048},
		{extra: `"max_tokens":1025`, budget: 2048, fitted: 1024, maxTokens: 1025},
		{extra: `"max_tokens":1024`, budget: 1024, err: "max_tokens 1024 leaves no room for a thinking budget of 1024 or more (the reasoning_effort budget is 1024); raise max_tokens above 1024"},
		{extra: `"max_tokens":9000,"max_completion_tokens":500`, budget: 4096, err: "max_completion_tokens 500 leaves no room"},
		{extra: `"max_tokens":-1`, budget: 2048, err: `"max_tokens" is out of range`},
		{extra: `"max_completion_tokens":2147483648`, budget: 2048, err: `"max_completion_tokens" is out of range`},
	}
	for _, tc := range cases {
		req, err := parse(t, tc.extra)
		if err != nil {
			t.Fatal(err)
		}
		fitted, maxTokens, err := req.FitThinkingBudget(tc.budget)
		if tc.err != "" {
			assertBadRequest(t, err, tc.err)
			continue
		}
		if err != nil || fitted != tc.fitted || maxTokens != tc.maxTokens {
			t.Errorf("%s: = %d, %d, %v; want %d, %d", tc.extra, fitted, maxTokens, err, tc.fitted, tc.maxTokens)
		}
	}
}

// TestClaudeReasoning walks the Claude reasoning table: adaptive (4.6 and
// later) and budget (older).
func TestClaudeReasoning(t *testing.T) {
	adaptive := map[string]any{"type": "adaptive", "display": "summarized"}
	budget := func(n int32) map[string]any { return map[string]any{"type": "enabled", "budget_tokens": n} }
	cases := []struct {
		adaptive bool
		extra    string
		want     ClaudeThinking
	}{
		{true, `"reasoning_effort":"high"`, ClaudeThinking{Thinking: adaptive, Effort: "high"}},
		{true, `"reasoning_effort":"minimal"`, ClaudeThinking{Thinking: adaptive, Effort: "low"}},
		{true, `"reasoning_effort":"none"`, ClaudeThinking{Thinking: map[string]any{"type": "disabled"}}},
		{true, `"thinking":{"type":"enabled","budget_tokens":2048},"reasoning_effort":"high"`, ClaudeThinking{Thinking: adaptive, Effort: "high"}},
		{true, `"thinking":{"type":"enabled","budget_tokens":2048,"display":"omitted"}`,
			ClaudeThinking{Thinking: map[string]any{"type": "adaptive", "display": "omitted"}}},
		{true, `"thinking":{"type":"adaptive"}`, ClaudeThinking{Thinking: map[string]any{"type": "adaptive"}}},
		{false, `"reasoning_effort":"none"`, ClaudeThinking{}},
		{false, `"reasoning_effort":"medium"`, ClaudeThinking{Thinking: budget(2048), MaxTokens: 2048 + BudgetHeadroom}},
		{false, `"reasoning_effort":"high","max_tokens":3000`, ClaudeThinking{Thinking: budget(2999)}},
		{false, `"reasoning_effort":"high","max_tokens":9000`, ClaudeThinking{Thinking: budget(4096)}},
		{false, `"reasoning_effort":"high","thinking":{"type":"enabled","budget_tokens":2000}`,
			ClaudeThinking{Thinking: map[string]any{"type": "enabled", "budget_tokens": json.Number("2000")}}},
	}
	for _, tc := range cases {
		req, err := parse(t, tc.extra)
		if err != nil {
			t.Fatal(err)
		}
		got, err := req.ClaudeReasoning(tc.adaptive, nil)
		if err != nil {
			t.Errorf("%v %s: %v", tc.adaptive, tc.extra, err)
			continue
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%v %s: = %#v, want %#v", tc.adaptive, tc.extra, got, tc.want)
		}
	}
	req, _ := parse(t, `"reasoning_effort":"low","max_tokens":1024`)
	_, err := req.ClaudeReasoning(false, nil)
	assertBadRequest(t, err, "max_tokens 1024 leaves no room")
	// A configured table is read.
	budgets, _ := BuildThinkingBudgets(map[string]int{"medium": 3000})
	req, _ = parse(t, `"reasoning_effort":"medium"`)
	if got, _ := req.ClaudeReasoning(false, budgets); !reflect.DeepEqual(got.Thinking, budget(3000)) {
		t.Errorf("configured budget: %#v", got.Thinking)
	}
}
