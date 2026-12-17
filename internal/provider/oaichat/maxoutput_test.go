package oaichat

import "testing"

// Values from Anthropic's "Models overview" table, max output per model.
func TestClaudeMaxOutput(t *testing.T) {
	cases := []struct {
		vertex, bedrock string
		want            int32
	}{
		{"claude-opus-4-7", "global.anthropic.claude-opus-4-7", 128000},
		{"claude-opus-4-6", "anthropic.claude-opus-4-6-v1", 128000},
		{"claude-sonnet-4-6", "us.anthropic.claude-sonnet-4-6", 128000},
		{"claude-sonnet-5", "anthropic.claude-sonnet-5:0", 128000},
		{"claude-sonnet-5-5", "us.anthropic.claude-sonnet-5-5", 128000},
		{"claude-opus-4-5@20251101", "global.anthropic.claude-opus-4-5-20251101-v1:0", 64000},
		{"claude-sonnet-4-5@20250929", "global.anthropic.claude-sonnet-4-5-20250929-v1:0", 64000},
		{"claude-haiku-4-5@20251001", "us.anthropic.claude-haiku-4-5-20251001-v1:0", 64000},
		{"claude-sonnet-4@20250514", "anthropic.claude-sonnet-4-20250514-v1:0", 64000},
		{"claude-opus-4-1@20250805", "us.anthropic.claude-opus-4-1-20250805-v1:0", 32000},
		{"claude-opus-4@20250514", "anthropic.claude-opus-4-20250514-v1:0", 32000},
		{"claude-3-7-sonnet@20250219", "anthropic.claude-3-7-sonnet-20250219-v1:0", 4096},
		{"claude-3-5-haiku@20241022", "anthropic.claude-3-5-haiku-20241022-v1:0", 4096},
		{"claude-instant", "anthropic.claude-instant-v1", 4096},
		{"my-deployment", "", 4096},
	}
	for _, tc := range cases {
		for _, id := range []string{tc.vertex, tc.bedrock} {
			if id == "" {
				continue
			}
			if got := ClaudeMaxOutput(id); got != tc.want {
				t.Errorf("ClaudeMaxOutput(%q) = %d, want %d", id, got, tc.want)
			}
		}
	}
}
