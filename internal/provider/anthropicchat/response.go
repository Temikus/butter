package anthropicchat

import (
	"bytes"
	"encoding/json"
	"net/http"
	"strconv"
	"time"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/oaichat"
)

// TranslateResponse turns an Anthropic message body into an OpenAI
// chat.completion body for alias model. Tool inputs keep their bytes.
func TranslateResponse(body []byte, model string) ([]byte, error) {
	var m respMessage
	if err := json.Unmarshal(body, &m); err != nil && !respDecodeSkipping(body, &m) {
		return nil, &provider.ProviderError{
			StatusCode: http.StatusBadGateway,
			Message:    "upstream message does not parse: " + err.Error(),
		}
	}
	var r oaichat.Reply
	for i := range m.Content {
		respAddBlock(&r, &m.Content[i])
	}
	return oaichat.Completion(respCompletionID(m.ID), model, &r, respFinish(m.StopReason), m.Usage.usage()), nil
}

// respDecodeSkipping decodes body block by block, leaving out unknown
// blocks that do not decode. It runs only after a failed decode, and
// reports false when a known part does not decode.
func respDecodeSkipping(body []byte, m *respMessage) bool {
	var raw struct {
		respMessage
		Content []json.RawMessage `json:"content"`
	}
	if json.Unmarshal(body, &raw) != nil {
		return false
	}
	*m = raw.respMessage
	m.Content = make([]respBlock, 0, len(raw.Content))
	for _, rb := range raw.Content {
		var b respBlock
		if err := json.Unmarshal(rb, &b); err != nil {
			if b.Type == respKindUnknown {
				continue // a type error leaves the type decoded
			}
			return false
		}
		m.Content = append(m.Content, b)
	}
	return true
}

type respMessage struct {
	ID         string      `json:"id"`
	Content    []respBlock `json:"content"`
	StopReason string      `json:"stop_reason"`
	Usage      respUsage   `json:"usage"`
}

// respBlock is a content block of any type; Type says which fields apply.
type respBlock struct {
	Type      respKind        `json:"type"`
	Text      string          `json:"text"`
	ID        string          `json:"id"`
	Name      string          `json:"name"`
	Input     json.RawMessage `json:"input"`
	Thinking  string          `json:"thinking"`
	Signature *string         `json:"signature"`
	Data      string          `json:"data"`
}

func respAddBlock(r *oaichat.Reply, b *respBlock) {
	switch b.Type {
	case respKindText:
		r.AddText(b.Text)
	case respKindToolUse:
		args := respToolArgs(b.Input)
		if b.Name == oaichat.OutputToolName {
			r.AddOutput(args)
			return
		}
		r.AddToolCall(b.ID, b.Name, args)
	case respKindThinking:
		r.AddThinking(b.Thinking, b.Signature)
	case respKindRedactedThinking:
		r.AddRedactedThinkingText(b.Data)
	}
}

var respEmptyArgs = []byte("{}") // read only

// respToolArgs is a tool input as JSON. A call with no input gets "{}":
// OpenAI clients parse arguments as JSON.
func respToolArgs(in json.RawMessage) []byte {
	if len(in) == 0 || bytes.Equal(in, []byte("null")) {
		return respEmptyArgs
	}
	return in
}

// respCompletionID names the completion after the Anthropic message ID,
// which the upstream logs carry too.
func respCompletionID(id string) string {
	if id != "" {
		return "chatcmpl-" + id
	}
	return "chatcmpl-" + strconv.FormatInt(time.Now().UnixNano(), 36)
}

// respFinish maps an Anthropic stop_reason to an OpenAI finish_reason.
// Unknown values, pause_turn included, are a stop.
func respFinish(stop string) string {
	switch stop {
	case "max_tokens", "model_context_window_exceeded":
		return "length"
	case "tool_use":
		return "tool_calls"
	case "refusal":
		return "content_filter"
	}
	return "stop"
}

// respUsage is an Anthropic usage object. input_tokens excludes cache reads
// and writes, as oaichat.Usage.Input does.
type respUsage struct {
	Input      respCount `json:"input_tokens"`
	Output     respCount `json:"output_tokens"`
	CacheRead  respCount `json:"cache_read_input_tokens"`
	CacheWrite respCount `json:"cache_creation_input_tokens"`
}

func (u respUsage) usage() oaichat.Usage {
	return oaichat.Usage{
		Input:         u.Input.n,
		Output:        u.Output.n,
		CacheRead:     u.CacheRead.n,
		CacheWrite:    u.CacheWrite.n,
		HasCacheRead:  u.CacheRead.set,
		HasCacheWrite: u.CacheWrite.set,
	}
}

// merge replaces each count that v carries: stream counts are cumulative.
func (u *respUsage) merge(v *respUsage) {
	for _, c := range [...]struct{ dst, src *respCount }{
		{&u.Input, &v.Input}, {&u.Output, &v.Output}, {&u.CacheRead, &v.CacheRead}, {&u.CacheWrite, &v.CacheWrite},
	} {
		if c.src.set {
			*c.dst = *c.src
		}
	}
}

// respCount is a token count that remembers whether it was sent. JSON
// null counts as not sent.
type respCount struct {
	n   int64
	set bool
}

func (c *respCount) UnmarshalJSON(b []byte) error {
	if string(b) == "null" {
		return nil
	}
	n, err := strconv.ParseInt(string(b), 10, 64)
	if err != nil {
		return err
	}
	c.n, c.set = n, true
	return nil
}

// respKind is a content block, delta or event type. It decodes without
// allocating a string.
type respKind uint8

const (
	respKindUnknown respKind = iota
	respKindText
	respKindToolUse
	respKindThinking
	respKindRedactedThinking
	respKindTextDelta
	respKindInputJSONDelta
	respKindThinkingDelta
	respKindSignatureDelta
	respKindMessageStart
	respKindContentBlockStart
	respKindContentBlockDelta
	respKindContentBlockStop
	respKindMessageDelta
	respKindMessageStop
	respKindPing
	respKindError
)

var respKinds = map[string]respKind{
	"text":                respKindText,
	"tool_use":            respKindToolUse,
	"thinking":            respKindThinking,
	"redacted_thinking":   respKindRedactedThinking,
	"text_delta":          respKindTextDelta,
	"input_json_delta":    respKindInputJSONDelta,
	"thinking_delta":      respKindThinkingDelta,
	"signature_delta":     respKindSignatureDelta,
	"message_start":       respKindMessageStart,
	"content_block_start": respKindContentBlockStart,
	"content_block_delta": respKindContentBlockDelta,
	"content_block_stop":  respKindContentBlockStop,
	"message_delta":       respKindMessageDelta,
	"message_stop":        respKindMessageStop,
	"ping":                respKindPing,
	"error":               respKindError,
}

// respKindOf returns the kind a type name names; the lookup does not
// allocate.
func respKindOf(name []byte) respKind {
	return respKinds[string(name)]
}

// UnmarshalJSON reads a type name. A name with an escape is unknown: none
// of the known names has one.
func (k *respKind) UnmarshalJSON(b []byte) error {
	*k = respKindUnknown
	if len(b) >= 2 && b[0] == '"' && b[len(b)-1] == '"' {
		*k = respKindOf(b[1 : len(b)-1])
	}
	return nil
}
