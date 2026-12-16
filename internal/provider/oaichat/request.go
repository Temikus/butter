// Package oaichat reads an OpenAI chat completions request for a provider
// that translates it to another API. Providers that serve one alias share
// these rules, so failover between them accepts and refuses the same
// requests. It takes plain values, never config or provider types.
//
// Errors are 400 ProviderErrors whose Message has no provider prefix; the
// caller adds its own.
package oaichat

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"

	"github.com/temikus/butter/internal/provider"
)

// OutputToolName is the forced tool that carries structured output on the
// tool path. A client tool may not use the name.
const OutputToolName = "butter_structured_output"

// Request is the parsed body. Each field is set only when the client sent
// it and the alias does not drop it.
type Request struct {
	Messages            []Message
	MaxTokens           *int64
	MaxCompletionTokens *int64
	Temperature         *float64
	TopP                *float64
	Stop                []string
	Tools               []Tool
	ToolChoice          json.RawMessage
	StreamOptions       *struct {
		IncludeUsage bool `json:"include_usage"`
	}
	ResponseFormat  *ResponseFormat
	ReasoningEffort *string
	Thinking        map[string]any
	// cache_control_injection_points is returned beside this struct, which
	// it would push into the next allocation size class.
}

type Message struct {
	Role           string        `json:"role"`
	Content        Content       `json:"content"`
	ToolCalls      []ToolCall    `json:"tool_calls"`
	ToolCallID     string        `json:"tool_call_id"`
	ThinkingBlocks []Thinking    `json:"thinking_blocks"`
	CacheControl   *CacheControl `json:"cache_control"`
}

// Content is a message's content: a string, an array of parts, or null.
type Content struct {
	Text  string
	Parts []Part
}

func (c *Content) UnmarshalJSON(b []byte) error {
	switch b[0] {
	case '"':
		return json.Unmarshal(b, &c.Text)
	case '[':
		return json.Unmarshal(b, &c.Parts)
	case 'n':
		return nil
	}
	return badRequest("message content must be a string, an array or null")
}

type Part struct {
	Type         string        `json:"type"`
	Text         string        `json:"text"`
	ImageURL     *ImageURL     `json:"image_url"`
	CacheControl *CacheControl `json:"cache_control"`
}

type ImageURL struct {
	URL string `json:"url"`
}

type ToolCall struct {
	ID       string `json:"id"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

// Thinking is a reasoning block a client sends back on an assistant
// message. Other fields, such as index, are ignored.
type Thinking struct {
	Type      string `json:"type"`
	Thinking  string `json:"thinking"`
	Signature string `json:"signature"`
	Data      string `json:"data"`
}

type Tool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
	} `json:"function"`
	CacheControl *CacheControl `json:"cache_control"`
}

type ResponseFormat struct {
	Type       string      `json:"type"`
	JSONSchema *JSONSchema `json:"json_schema"`
}

type JSONSchema struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Schema      json.RawMessage `json:"schema"`
}

// Parse decodes the body in one pass, key by key, so dropped and unknown
// parameters are found without a second parse. drop is the alias's
// drop_params. bodyPoints is the body's cache_control_injection_points
// when requestPoints is set and the body sent a list (an empty one
// included).
func Parse(body []byte, drop []string, requestPoints bool) (req *Request, bodyPoints []BodyPoint, err error) {
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber() // tool schemas and thinking keep their numbers exact
	if tok, err := dec.Token(); err != nil || tok != json.Delim('{') {
		return nil, nil, badRequest("invalid request body: not a JSON object")
	}
	req = &Request{}
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			return nil, nil, invalidBody(err)
		}
		key, ok := tok.(string)
		if !ok {
			return nil, nil, badRequest("invalid request body: object key is not a string")
		}
		if slices.Contains(drop, key) {
			var skip json.RawMessage
			if err := dec.Decode(&skip); err != nil {
				return nil, nil, invalidBody(err)
			}
			continue
		}
		if key == "cache_control_injection_points" && requestPoints {
			pts := new([]BodyPoint) // allocated only for this key
			if err := decodeError(key, dec.Decode(pts)); err != nil {
				return nil, nil, err
			}
			bodyPoints = *pts
			continue
		}
		if err := req.decode(key, dec); err != nil {
			return nil, nil, err
		}
	}
	if _, err := dec.Token(); err != nil {
		return nil, nil, invalidBody(err)
	}
	if len(req.Messages) == 0 {
		return nil, nil, badRequest("messages must not be empty")
	}
	return req, bodyPoints, nil
}

var jsonNull = []byte("null")

// decode reads the value of key from dec straight into its field. A null
// decodes to the zero value, which every later step treats as absent.
func (r *Request) decode(key string, dec *json.Decoder) error {
	if dst := r.field(key); dst != nil {
		return decodeError(key, dec.Decode(dst))
	}
	return decodeError(key, decodeOther(key, dec))
}

func (r *Request) field(key string) any {
	switch key {
	case "messages":
		return &r.Messages
	case "max_tokens":
		return &r.MaxTokens
	case "max_completion_tokens":
		return &r.MaxCompletionTokens
	case "temperature":
		return &r.Temperature
	case "top_p":
		return &r.TopP
	case "stop":
		return (*stopList)(&r.Stop)
	case "tools":
		return &r.Tools
	case "tool_choice":
		return &r.ToolChoice
	case "stream_options":
		return &r.StreamOptions
	case "response_format":
		return &r.ResponseFormat
	case "reasoning_effort":
		return &r.ReasoningEffort
	case "thinking":
		return &r.Thinking
	}
	return nil
}

func decodeError(key string, err error) error {
	if err == nil {
		return nil
	}
	var syntax *json.SyntaxError
	var pe *provider.ProviderError
	switch {
	case errors.As(err, &pe):
		return pe
	case errors.As(err, &syntax), errors.Is(err, io.ErrUnexpectedEOF), errors.Is(err, io.EOF):
		return invalidBody(err)
	}
	return badRequest(fmt.Sprintf("invalid %q: %v", key, err))
}

// stopList is OpenAI's stop: a string or an array of strings.
type stopList []string

func (s *stopList) UnmarshalJSON(b []byte) error {
	switch b[0] {
	case '"':
		var one string
		if err := json.Unmarshal(b, &one); err != nil {
			return err
		}
		if one != "" {
			*s = stopList{one}
		}
		return nil
	case 'n':
		return nil
	}
	return json.Unmarshal(b, (*[]string)(s))
}

// badRequest is a 400 with no provider prefix. Each call returns a new
// error, so a caller may edit its Message.
func badRequest(msg string) error {
	return &provider.ProviderError{StatusCode: http.StatusBadRequest, Message: msg}
}

func invalidBody(err error) error {
	return badRequest(fmt.Sprintf("invalid request body: %v", err))
}
