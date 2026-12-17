package oaichat

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
)

// Top-level OpenAI parameters fall in three classes. A parameter listed in
// the alias's drop_params is skipped as if the client never sent it, and a
// JSON null is the same as an absent parameter.
//
//	translated: messages, max_tokens, max_completion_tokens, temperature,
//	            top_p, stop, tools, tool_choice, stream_options,
//	            response_format, reasoning_effort, thinking,
//	            cache_control_injection_points (request_injection_points)
//	ignored:    model, provider, stream, user, metadata, store, n (1),
//	            logprobs (false), parallel_tool_calls (true),
//	            frequency_penalty (0), presence_penalty (0)
//	rejected:   n (other than 1), logprobs (true), seed, other values of
//	            the ignored defaults, any other name
//
// Message fields: cache_control (on a message, content part or tool) and
// assistant thinking_blocks are translated; drop_params "cache_control"
// strips every client marker. reasoning_content and unknown message fields
// are ignored.

// decodeOther reads a parameter that is not translated: it is ignored or
// rejected.
func decodeOther(key string, dec *json.Decoder) error {
	switch key {
	case "n":
		var n *json.Number
		if err := dec.Decode(&n); err != nil || n == nil || *n == "1" {
			return err
		}
	case "logprobs":
		var on *bool
		if err := dec.Decode(&on); err != nil || on == nil || !*on {
			return err
		}
	case "parallel_tool_calls", "frequency_penalty", "presence_penalty":
		return decodeNoOpDefault(key, dec)
	default:
		var raw json.RawMessage
		if err := dec.Decode(&raw); err != nil || bytes.Equal(raw, jsonNull) || ignoredParams[key] {
			return err
		}
	}
	return unsupported(key)
}

// decodeNoOpDefault accepts null and the OpenAI default, which asks the
// upstream for nothing: parallel_tool_calls true, or a penalty of the
// number 0. json.Number is not used for the penalty: it also takes the
// string "0".
func decodeNoOpDefault(key string, dec *json.Decoder) error {
	var raw json.RawMessage
	if err := dec.Decode(&raw); err != nil || bytes.Equal(raw, jsonNull) {
		return err
	}
	if key == "parallel_tool_calls" {
		if string(raw) == "true" {
			return nil
		}
	} else if raw[0] != '"' {
		if f, err := strconv.ParseFloat(string(raw), 64); err == nil && f == 0 {
			return nil
		}
	}
	return unsupported(key)
}

var ignoredParams = map[string]bool{
	"model": true, "provider": true, "stream": true, "user": true, "metadata": true, "store": true,
}

func unsupported(param string) error {
	return badRequest(fmt.Sprintf("parameter %q is not supported; add it to drop_params to ignore it", param))
}

// MaxTokensLimit returns max_completion_tokens, else max_tokens. ok is false
// when the client sent neither. A negative value or one above MaxInt32 is a
// 400, with ok false.
func (r *Request) MaxTokensLimit() (n int32, ok bool, err error) {
	maxTokens, name := r.MaxCompletionTokens, "max_completion_tokens"
	if maxTokens == nil {
		maxTokens, name = r.MaxTokens, "max_tokens"
	}
	if maxTokens == nil {
		return 0, false, nil
	}
	if *maxTokens < 0 || *maxTokens > math.MaxInt32 {
		return 0, false, badRequest(fmt.Sprintf("%q is out of range", name))
	}
	return int32(*maxTokens), true, nil
}

// CheckToolNames rejects a client tool named OutputToolName.
func (r *Request) CheckToolNames() error {
	if slices.ContainsFunc(r.Tools, func(t Tool) bool { return t.Function.Name == OutputToolName }) {
		return badRequest(fmt.Sprintf("tool name %q is reserved", OutputToolName))
	}
	return nil
}

// ToolChoiceKind is what a tool_choice asks for.
type ToolChoiceKind uint8

const (
	ToolChoiceUnset ToolChoiceKind = iota // absent or null
	ToolChoiceAuto
	ToolChoiceAny   // "required"
	ToolChoiceNamed // one function, in ToolChoice.Name
	ToolChoiceNone  // the request offers no tools
)

type ToolChoice struct {
	Kind ToolChoiceKind
	Name string // ToolChoiceNamed
}

// ParseToolChoice maps auto / required / a named function to auto / any /
// named; with forcedAuto, all three to auto.
func ParseToolChoice(raw json.RawMessage, forcedAuto bool) (ToolChoice, error) {
	if raw == nil || bytes.Equal(raw, jsonNull) {
		return ToolChoice{}, nil
	}
	if raw[0] == '"' {
		var s string
		_ = json.Unmarshal(raw, &s)
		switch s {
		case "auto":
			return ToolChoice{Kind: ToolChoiceAuto}, nil
		case "required":
			if forcedAuto {
				return ToolChoice{Kind: ToolChoiceAuto}, nil
			}
			return ToolChoice{Kind: ToolChoiceAny}, nil
		case "none":
			return ToolChoice{Kind: ToolChoiceNone}, nil
		}
		return ToolChoice{}, badRequest(fmt.Sprintf("tool_choice %q is not supported", s))
	}
	var named struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if err := json.Unmarshal(raw, &named); err != nil || named.Type != "function" || named.Function.Name == "" {
		return ToolChoice{}, badRequest(`tool_choice must be "auto", "required", "none" or a named function`)
	}
	if forcedAuto {
		return ToolChoice{Kind: ToolChoiceAuto}, nil
	}
	return ToolChoice{Kind: ToolChoiceNamed, Name: named.Function.Name}, nil
}
