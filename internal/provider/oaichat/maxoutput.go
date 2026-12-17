package oaichat

import "strings"

// ClaudeMaxOutput is the default max_tokens for a Claude model when the
// client sends none, read from its ID by version. From 4.0 it is the
// model's maximum output: 128000 from 4.6; 64000 from 4.0, except 32000
// for Opus 4 and 4.1. Older or unreadable IDs get 4096.
func ClaudeMaxOutput(id string) int32 {
	switch {
	case ClaudeAtLeast(id, 4, 6):
		return 128000
	case ClaudeAtLeast(id, 4, 5):
		return 64000
	case ClaudeAtLeast(id, 4, 0) && strings.Contains(id, "claude-opus-"):
		return 32000
	case ClaudeAtLeast(id, 4, 0):
		return 64000
	}
	return 4096
}
