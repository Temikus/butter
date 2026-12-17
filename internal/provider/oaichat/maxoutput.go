package oaichat

import "strings"

// ClaudeMaxOutput is the maximum output of a Claude model, read from its
// ID by version: 128000 from 4.6; 64000 from 4.0, except 32000 for Opus 4
// and 4.1; 4096 for older or unreadable IDs. It is the max_tokens default
// when the client sends none.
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
