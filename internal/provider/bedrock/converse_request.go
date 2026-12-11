package bedrock

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	smithydocument "github.com/aws/smithy-go/document"

	"github.com/temikus/butter/internal/provider"
)

// converseRequest holds the fields ConverseInput and ConverseStreamInput
// share, built from one OpenAI request.
type converseRequest struct {
	Messages                          []types.Message
	System                            []types.SystemContentBlock
	InferenceConfig                   *types.InferenceConfiguration
	ToolConfig                        *types.ToolConfiguration
	OutputConfig                      *types.OutputConfig
	AdditionalModelRequestFields      document.Interface
	AdditionalModelResponseFieldPaths []string
	// IncludeUsage is stream_options.include_usage: the stream ends with a
	// usage chunk.
	IncludeUsage bool
	// additionalFields collects additionalModelRequestFields until
	// finishAdditionalFields builds the document.
	additionalFields map[string]any
}

// mergeAdditionalField sets one key of additionalModelRequestFields and
// keeps the keys other features set.
func (r *converseRequest) mergeAdditionalField(key string, value any) {
	if r.additionalFields == nil {
		r.additionalFields = make(map[string]any, 1)
	}
	r.additionalFields[key] = value
}

func (r *converseRequest) finishAdditionalFields() {
	if r.additionalFields != nil {
		r.AdditionalModelRequestFields = document.NewLazyDocument(r.additionalFields)
	}
}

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

// openAIRequest is the parsed body. Each field is set only when the
// client sent it and the alias does not drop it.
type openAIRequest struct {
	Messages            []oaMessage
	MaxTokens           *int64
	MaxCompletionTokens *int64
	Temperature         *float64
	TopP                *float64
	Stop                []string
	Tools               []oaTool
	ToolChoice          json.RawMessage
	StreamOptions       *struct {
		IncludeUsage bool `json:"include_usage"`
	}
	ResponseFormat  *oaResponseFormat
	ReasoningEffort *string
	Thinking        map[string]any
	// cache_control_injection_points is returned beside this struct, which
	// it would push into the next allocation size class.
}

// cacheInjectBodyPoint is one cache_control_injection_points entry in a
// request body; it has the config key's shape.
type cacheInjectBodyPoint struct {
	Location string `json:"location"`
	Role     string `json:"role"`
	Index    *int   `json:"index"`
	Control  *struct {
		Type string `json:"type"`
		TTL  string `json:"ttl"`
	} `json:"control"`
}

type oaMessage struct {
	Role           string          `json:"role"`
	Content        oaContent       `json:"content"`
	ToolCalls      []oaToolCall    `json:"tool_calls"`
	ToolCallID     string          `json:"tool_call_id"`
	ThinkingBlocks []oaThinking    `json:"thinking_blocks"`
	CacheControl   *oaCacheControl `json:"cache_control"`
}

// oaContent is a message's content: a string, an array of parts, or null.
type oaContent struct {
	Text  string
	Parts []oaPart
}

func (c *oaContent) UnmarshalJSON(b []byte) error {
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

type oaPart struct {
	Type         string          `json:"type"`
	Text         string          `json:"text"`
	ImageURL     *oaImageURL     `json:"image_url"`
	CacheControl *oaCacheControl `json:"cache_control"`
}

type oaImageURL struct {
	URL string `json:"url"`
}

type oaCacheControl struct {
	Type string `json:"type"`
	TTL  string `json:"ttl"`
}

type oaToolCall struct {
	ID       string `json:"id"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

// oaThinking is a reasoning block a client sends back on an assistant
// message. Other fields, such as index, are ignored.
type oaThinking struct {
	Type      string `json:"type"`
	Thinking  string `json:"thinking"`
	Signature string `json:"signature"`
	Data      string `json:"data"`
}

type oaTool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
	} `json:"function"`
	CacheControl *oaCacheControl `json:"cache_control"`
}

type oaResponseFormat struct {
	Type       string `json:"type"`
	JSONSchema *struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Schema      json.RawMessage `json:"schema"`
	} `json:"json_schema"`
}

// buildConverseRequest translates an OpenAI chat body for alias m. A
// request butter cannot translate is a 400 ProviderError.
func buildConverseRequest(body []byte, m *model) (*converseRequest, error) {
	req, bodyPoints, err := parseOpenAIRequest(body, m)
	if err != nil {
		return nil, err
	}
	b := requestBuilder{m: m, dropCache: m.drops("cache_control")}
	points := m.points
	if bodyPoints != nil {
		if points, err = cacheInjectBodyPoints(m, bodyPoints); err != nil {
			return nil, err
		}
	}
	if points != nil {
		// Injected markers survive drop_params: strip the client's first.
		if b.dropCache {
			cacheInjectStripClient(req)
			b.dropCache = false
		}
		cacheInjectApply(req, *points)
	}
	cr := &converseRequest{IncludeUsage: req.StreamOptions != nil && req.StreamOptions.IncludeUsage}
	if err := b.messages(cr, req.Messages); err != nil {
		return nil, err
	}
	if err := inferenceConfig(cr, req); err != nil {
		return nil, err
	}
	fallback, err := responseFormat(cr, m, req.ResponseFormat)
	if err != nil {
		return nil, err
	}
	if err := b.toolConfig(cr, req, fallback); err != nil {
		return nil, err
	}
	if err := reasoning(cr, m, req); err != nil {
		return nil, err
	}
	cr.finishAdditionalFields()
	return cr, nil
}

// parseOpenAIRequest decodes the body in one pass, key by key, so dropped
// and unknown parameters are found without a second parse. bodyPoints is
// the body's cache_control_injection_points when the alias accepts them
// and the body sent a list (an empty one included).
func parseOpenAIRequest(body []byte, m *model) (req *openAIRequest, bodyPoints []cacheInjectBodyPoint, err error) {
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber() // tool schemas and thinking keep their numbers exact
	if tok, err := dec.Token(); err != nil || tok != json.Delim('{') {
		return nil, nil, badRequest("invalid request body: not a JSON object")
	}
	req = &openAIRequest{}
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			return nil, nil, invalidBody(err)
		}
		key, ok := tok.(string)
		if !ok {
			return nil, nil, badRequest("invalid request body: object key is not a string")
		}
		if m.drops(key) {
			var skip json.RawMessage
			if err := dec.Decode(&skip); err != nil {
				return nil, nil, invalidBody(err)
			}
			continue
		}
		if key == "cache_control_injection_points" && m.requestPoints {
			pts := new([]cacheInjectBodyPoint) // allocated only for this key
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
func (r *openAIRequest) decode(key string, dec *json.Decoder) error {
	if dst := r.field(key); dst != nil {
		return decodeError(key, dec.Decode(dst))
	}
	return decodeError(key, decodeOther(key, dec))
}

func (r *openAIRequest) field(key string) any {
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

// decodeNoOpDefault accepts null and the OpenAI default, which asks Bedrock
// for nothing: parallel_tool_calls true, or a penalty of the number 0.
// json.Number is not used for the penalty: it also takes the string "0".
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

var ignoredParams = map[string]bool{
	"model": true, "provider": true, "stream": true, "user": true, "metadata": true, "store": true,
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

// decodeNumbers decodes raw into v, keeping numbers in any-typed values
// as json.Number; toDocument turns them into document numbers.
func decodeNumbers(raw []byte, v any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	return dec.Decode(v)
}

// toDocument makes a decoded JSON value safe for a document: the SDK's
// encoder writes json.Number as a string but document.Number verbatim.
func toDocument(v any) any {
	switch x := v.(type) {
	case json.Number:
		return smithydocument.Number(x)
	case map[string]any:
		for k, e := range x {
			x[k] = toDocument(e)
		}
	case []any:
		for i, e := range x {
			x[i] = toDocument(e)
		}
	}
	return v
}

type requestBuilder struct {
	m         *model
	dropCache bool
	// toolHistory is set when the messages carry toolUse or toolResult
	// blocks: Bedrock then needs a toolConfig.
	toolHistory bool
	// msg and site are the message being translated, for cache markers.
	msg  int
	site cacheSite
}

// cacheMarkerAt is where a cache marker sits: tools[index], or
// messages[index] with part -1 or messages[index].content[part].
type cacheMarkerAt struct {
	site        cacheSite
	index, part int
}

func (at cacheMarkerAt) path() string {
	switch {
	case at.site == cacheTools:
		return fmt.Sprintf("tools[%d].cache_control", at.index)
	case at.part >= 0:
		return fmt.Sprintf("messages[%d].content[%d].cache_control", at.index, at.part)
	}
	return fmt.Sprintf("messages[%d].cache_control", at.index)
}

// at is the place of a marker on part of the current message, or on the
// message itself for part -1.
func (b *requestBuilder) at(part int) cacheMarkerAt {
	return cacheMarkerAt{site: b.site, index: b.msg, part: part}
}

// messages fills System and Messages. Converse needs alternating roles,
// so consecutive turns of one role are merged.
func (b *requestBuilder) messages(cr *converseRequest, msgs []oaMessage) error {
	for i := range msgs {
		msg := &msgs[i]
		b.msg, b.site = i, cacheMessages
		switch msg.Role {
		case "system", "developer":
			b.site = cacheSystem
			if err := b.system(cr, msg); err != nil {
				return err
			}
		case "user":
			blocks, err := b.userBlocks(msg)
			if err != nil {
				return err
			}
			cr.appendTurn(types.ConversationRoleUser, blocks)
		case "assistant":
			blocks, err := b.assistantBlocks(msg)
			if err != nil {
				return err
			}
			b.toolHistory = b.toolHistory || len(msg.ToolCalls) > 0
			cr.appendTurn(types.ConversationRoleAssistant, blocks)
		case "tool":
			b.toolHistory = true
			blocks, err := b.toolResult(msg)
			if err != nil {
				return err
			}
			cr.appendTurn(types.ConversationRoleUser, blocks)
		default:
			return badRequest(fmt.Sprintf("message role %q is not supported", msg.Role))
		}
	}
	return nil
}

func (r *converseRequest) appendTurn(role types.ConversationRole, blocks []types.ContentBlock) {
	if len(blocks) == 0 {
		return
	}
	if n := len(r.Messages); n > 0 && r.Messages[n-1].Role == role {
		r.Messages[n-1].Content = append(r.Messages[n-1].Content, blocks...)
		return
	}
	r.Messages = append(r.Messages, types.Message{Role: role, Content: blocks})
}

func (b *requestBuilder) system(cr *converseRequest, msg *oaMessage) error {
	if msg.Content.Text != "" {
		cr.System = append(cr.System, &types.SystemContentBlockMemberText{Value: msg.Content.Text})
	}
	for i := range msg.Content.Parts {
		part := &msg.Content.Parts[i]
		if part.Type != "text" {
			return badRequest(fmt.Sprintf("content part %q is not supported in a %s message", part.Type, msg.Role))
		}
		if part.Text != "" {
			cr.System = append(cr.System, &types.SystemContentBlockMemberText{Value: part.Text})
		}
		if cp, err := b.cachePoint(part.CacheControl, b.at(i)); err != nil {
			return err
		} else if cp != nil {
			cr.System = append(cr.System, &types.SystemContentBlockMemberCachePoint{Value: *cp})
		}
	}
	cp, err := b.cachePoint(msg.CacheControl, b.at(-1))
	if err != nil {
		return err
	}
	if cp != nil {
		cr.System = append(cr.System, &types.SystemContentBlockMemberCachePoint{Value: *cp})
	}
	return nil
}

func (b *requestBuilder) userBlocks(msg *oaMessage) ([]types.ContentBlock, error) {
	blocks := make([]types.ContentBlock, 0, max(1, len(msg.Content.Parts)))
	if msg.Content.Text != "" {
		blocks = append(blocks, &types.ContentBlockMemberText{Value: msg.Content.Text})
	}
	for i := range msg.Content.Parts {
		part := &msg.Content.Parts[i]
		switch part.Type {
		case "text":
			if part.Text != "" {
				blocks = append(blocks, &types.ContentBlockMemberText{Value: part.Text})
			}
		case "image_url":
			img, err := imageBlock(part.ImageURL)
			if err != nil {
				return nil, err
			}
			blocks = append(blocks, img)
		default:
			return nil, badRequest(fmt.Sprintf("content part %q is not supported", part.Type))
		}
		var err error
		if blocks, err = b.appendCachePoint(blocks, part.CacheControl, i); err != nil {
			return nil, err
		}
	}
	return b.appendCachePoint(blocks, msg.CacheControl, -1)
}

// assistantBlocks orders a turn as Converse expects: reasoning sent back,
// then text, then tool calls.
func (b *requestBuilder) assistantBlocks(msg *oaMessage) ([]types.ContentBlock, error) {
	blocks := make([]types.ContentBlock, 0, len(msg.ThinkingBlocks)+len(msg.Content.Parts)+len(msg.ToolCalls)+1)
	for i := range msg.ThinkingBlocks {
		tb := &msg.ThinkingBlocks[i]
		switch tb.Type {
		case "thinking":
			blocks = append(blocks, &types.ContentBlockMemberReasoningContent{
				Value: &types.ReasoningContentBlockMemberReasoningText{Value: types.ReasoningTextBlock{
					Text:      aws.String(tb.Thinking),
					Signature: optional(tb.Signature),
				}},
			})
		case "redacted_thinking":
			data, err := base64.StdEncoding.DecodeString(tb.Data)
			if err != nil {
				return nil, badRequest("redacted_thinking data is not valid base64")
			}
			blocks = append(blocks, &types.ContentBlockMemberReasoningContent{
				Value: &types.ReasoningContentBlockMemberRedactedContent{Value: data},
			})
		default:
			return nil, badRequest(fmt.Sprintf("thinking block type %q is not supported", tb.Type))
		}
	}
	if msg.Content.Text != "" {
		blocks = append(blocks, &types.ContentBlockMemberText{Value: msg.Content.Text})
	}
	for i := range msg.Content.Parts {
		part := &msg.Content.Parts[i]
		if part.Type != "text" {
			return nil, badRequest(fmt.Sprintf("content part %q is not supported in an assistant message", part.Type))
		}
		if part.Text != "" {
			blocks = append(blocks, &types.ContentBlockMemberText{Value: part.Text})
		}
		var err error
		if blocks, err = b.appendCachePoint(blocks, part.CacheControl, i); err != nil {
			return nil, err
		}
	}
	for i := range msg.ToolCalls {
		tc := &msg.ToolCalls[i]
		input, err := toolArguments(tc.Function.Arguments)
		if err != nil {
			return nil, err
		}
		blocks = append(blocks, &types.ContentBlockMemberToolUse{Value: types.ToolUseBlock{
			ToolUseId: aws.String(tc.ID),
			Name:      aws.String(tc.Function.Name),
			Input:     input,
		}})
	}
	return b.appendCachePoint(blocks, msg.CacheControl, -1)
}

func toolArguments(args string) (document.Interface, error) {
	if strings.TrimSpace(args) == "" {
		return requestRawDocument{raw: []byte("{}")}, nil
	}
	if !json.Valid([]byte(args)) {
		return nil, badRequest("tool call arguments are not valid JSON")
	}
	return requestRawDocument{raw: []byte(args)}, nil
}

// rawDocumentNotUTF8 rejects a raw document field. The decoder copies a
// json.RawMessage without checking UTF-8, and Bedrock would get the bytes
// as they are. Arguments need no check: they decode as a string, which
// turns bad bytes into U+FFFD.
func rawDocumentNotUTF8(field string) error {
	return badRequest(field + " is not valid UTF-8")
}

// requestRawDocument is a document whose JSON is already known; the SDK's JSON
// serializer writes MarshalSmithyDocument's bytes as they are.
type requestRawDocument struct {
	document.Interface // promotes the unexported marker; never called
	raw                []byte
}

func (d requestRawDocument) MarshalSmithyDocument() ([]byte, error) { return d.raw, nil }
func (d requestRawDocument) UnmarshalSmithyDocument(v any) error    { return decodeNumbers(d.raw, v) }

// toolResult turns a tool message into a toolResult block for the next
// user turn. A cache marker anywhere in it goes after the block.
func (b *requestBuilder) toolResult(msg *oaMessage) ([]types.ContentBlock, error) {
	if msg.ToolCallID == "" {
		return nil, badRequest("a tool message needs tool_call_id")
	}
	content := make([]types.ToolResultContentBlock, 0, max(1, len(msg.Content.Parts)))
	if msg.Content.Text != "" {
		content = append(content, &types.ToolResultContentBlockMemberText{Value: msg.Content.Text})
	}
	marker, markerPart := msg.CacheControl, -1
	for i := range msg.Content.Parts {
		part := &msg.Content.Parts[i]
		if part.Type != "text" {
			return nil, badRequest(fmt.Sprintf("content part %q is not supported in a tool message", part.Type))
		}
		content = append(content, &types.ToolResultContentBlockMemberText{Value: part.Text})
		if part.CacheControl != nil {
			marker, markerPart = part.CacheControl, i
		}
	}
	blocks := []types.ContentBlock{&types.ContentBlockMemberToolResult{Value: types.ToolResultBlock{
		ToolUseId: aws.String(msg.ToolCallID),
		Content:   content,
	}}}
	return b.appendCachePoint(blocks, marker, markerPart)
}

// imageBlock decodes a base64 data URI. Converse takes image bytes, not
// URLs.
func imageBlock(u *oaImageURL) (types.ContentBlock, error) {
	if u == nil {
		return nil, badRequest("image_url part has no image_url")
	}
	rest, ok := strings.CutPrefix(u.URL, "data:")
	if !ok {
		return nil, badRequest("remote image URLs are not supported; send the image as a base64 data URI")
	}
	meta, data, ok := strings.Cut(rest, ",")
	mime, isBase64 := strings.CutSuffix(meta, ";base64")
	if !ok || !isBase64 {
		return nil, badRequest("image data URI must be base64")
	}
	var format types.ImageFormat
	switch mime {
	case "image/png":
		format = types.ImageFormatPng
	case "image/jpeg", "image/jpg":
		format = types.ImageFormatJpeg
	case "image/gif":
		format = types.ImageFormatGif
	case "image/webp":
		format = types.ImageFormatWebp
	default:
		return nil, badRequest(fmt.Sprintf("image type %q is not supported; use png, jpeg, gif or webp", mime))
	}
	raw, err := base64.StdEncoding.DecodeString(data)
	if err != nil {
		return nil, badRequest("image data is not valid base64")
	}
	return &types.ContentBlockMemberImage{Value: types.ImageBlock{
		Format: format,
		Source: &types.ImageSourceMemberBytes{Value: raw},
	}}, nil
}

// cachePoint translates a cache_control marker at at. It returns nil when
// there is no marker, the alias drops cache_control, or the family cannot
// cache there in soft mode (strict mode: a 400 naming the place). A ttl
// the family cannot take is dropped the same way.
func (b *requestBuilder) cachePoint(cc *oaCacheControl, at cacheMarkerAt) (*types.CachePointBlock, error) {
	if cc == nil || b.dropCache {
		return nil, nil
	}
	if cc.Type != "ephemeral" {
		return nil, badRequest(fmt.Sprintf("cache_control type %q is not supported; use \"ephemeral\"", cc.Type))
	}
	cp := &types.CachePointBlock{Type: types.CachePointTypeDefault}
	switch cc.TTL {
	case "":
	case "5m":
		cp.Ttl = types.CacheTTLFiveMinutes
	case "1h":
		cp.Ttl = types.CacheTTLOneHour
	default:
		return nil, badRequest(fmt.Sprintf("cache_control ttl %q is not supported; use \"5m\" or \"1h\"", cc.TTL))
	}
	f, strict := b.m.family, b.m.cacheMode == cacheStrict
	if !f.canCache(at.site) {
		if strict {
			return nil, badRequest(fmt.Sprintf("%q: the %v family cannot cache %v, and cache_control_mode is strict", at.path(), f, at.site))
		}
		return nil, nil
	}
	if cp.Ttl != "" && !f.canCache(cacheTTL) {
		if strict {
			return nil, badRequest(fmt.Sprintf("%q: the %v family cannot take a cache ttl, and cache_control_mode is strict", at.path()+".ttl", f))
		}
		cp.Ttl = ""
	}
	return cp, nil
}

// cacheInjectMax caps the markers in one request, the client's included.
const cacheInjectMax = 4

// Injected markers, one per ttl. Translation only reads them, so requests
// share them.
var (
	cacheInjectDefault = oaCacheControl{Type: "ephemeral"}
	cacheInject5m      = oaCacheControl{Type: "ephemeral", TTL: "5m"}
	cacheInject1h      = oaCacheControl{Type: "ephemeral", TTL: "1h"}
)

func cacheInjectMarker(ttl string) *oaCacheControl {
	switch ttl {
	case "5m":
		return &cacheInject5m
	case "1h":
		return &cacheInject1h
	}
	return &cacheInjectDefault
}

// cacheInjectBodyPoints checks a body's cache_control_injection_points by
// the startup rules, under the alias's cache mode: a malformed point, or in
// strict mode one the family cannot take, is a 400; soft mode drops it.
func cacheInjectBodyPoints(m *model, body []cacheInjectBodyPoint) (*[]injectionPoint, error) {
	points := make([]InjectionPoint, len(body))
	for i, bp := range body {
		points[i] = InjectionPoint{Location: bp.Location, Role: bp.Role, Index: bp.Index}
		if c := bp.Control; c != nil {
			points[i].Control = &CacheControl{Type: c.Type, TTL: c.TTL}
		}
	}
	out, err := buildPoints(m.family, m.cacheMode, points, func(string) {})
	if err != nil {
		return nil, badRequest(err.Error())
	}
	return out, nil
}

// cacheInjectStripClient removes every client marker, for an alias that
// drops cache_control but injects its own.
func cacheInjectStripClient(req *openAIRequest) {
	for i := range req.Messages {
		msg := &req.Messages[i]
		msg.CacheControl = nil
		for j := range msg.Content.Parts {
			msg.Content.Parts[j].CacheControl = nil
		}
	}
	for i := range req.Tools {
		req.Tools[i].CacheControl = nil
	}
}

// cacheInjectApply adds markers at points, in order, until the request
// holds cacheInjectMax. A message or tool list the client already marked
// is skipped, so the client's marker and ttl win.
func cacheInjectApply(req *openAIRequest, points []injectionPoint) {
	n := cacheInjectCount(req)
	for i := range points {
		if n >= cacheInjectMax {
			return
		}
		n = cacheInjectPoint(req, &points[i], n)
	}
}

// cacheInjectPoint adds the markers for one point to a request holding n
// and returns the new count.
func cacheInjectPoint(req *openAIRequest, pt *injectionPoint, n int) int {
	cc := cacheInjectMarker(pt.ttl)
	switch pt.location {
	case pointMessageIndex:
		j := pt.index
		if j < 0 {
			j += len(req.Messages)
		}
		if j >= 0 && j < len(req.Messages) && cacheInjectMessage(&req.Messages[j], cc) {
			n++
		}
	case pointMessageRole:
		for j := range req.Messages {
			if n >= cacheInjectMax {
				break
			}
			if req.Messages[j].Role == pt.role && cacheInjectMessage(&req.Messages[j], cc) {
				n++
			}
		}
	case pointToolConfig:
		if len(req.Tools) > 0 && !slices.ContainsFunc(req.Tools, func(t oaTool) bool { return t.CacheControl != nil }) {
			req.Tools[len(req.Tools)-1].CacheControl = cc
			n++
		}
	}
	return n
}

// cacheInjectCount counts the markers a request already carries.
func cacheInjectCount(req *openAIRequest) int {
	n := 0
	for i := range req.Messages {
		msg := &req.Messages[i]
		if msg.CacheControl != nil {
			n++
		}
		for j := range msg.Content.Parts {
			if msg.Content.Parts[j].CacheControl != nil {
				n++
			}
		}
	}
	for i := range req.Tools {
		if req.Tools[i].CacheControl != nil {
			n++
		}
	}
	return n
}

// cacheInjectMessage marks msg: string content on the message, array
// content on its last image or non-empty text part (an empty one sends no
// block). It reports false, changing nothing, for a message already marked
// or with neither.
func cacheInjectMessage(msg *oaMessage, cc *oaCacheControl) bool {
	if msg.CacheControl != nil {
		return false
	}
	last := -1
	for j := range msg.Content.Parts {
		part := &msg.Content.Parts[j]
		if part.CacheControl != nil {
			return false
		}
		if part.Type == "text" && part.Text != "" || part.Type == "image_url" {
			last = j
		}
	}
	switch {
	case last >= 0:
		msg.Content.Parts[last].CacheControl = cc
	case len(msg.Content.Parts) == 0 && msg.Content.Text != "":
		msg.CacheControl = cc
	default:
		return false
	}
	return true
}

// appendCachePoint appends the marker of part (or of the message, for -1)
// of the current message.
func (b *requestBuilder) appendCachePoint(blocks []types.ContentBlock, cc *oaCacheControl, part int) ([]types.ContentBlock, error) {
	cp, err := b.cachePoint(cc, b.at(part))
	if err != nil || cp == nil {
		return blocks, err
	}
	return append(blocks, &types.ContentBlockMemberCachePoint{Value: *cp}), nil
}

func inferenceConfig(cr *converseRequest, req *openAIRequest) error {
	maxTokens, name := req.MaxCompletionTokens, "max_completion_tokens"
	if maxTokens == nil {
		maxTokens, name = req.MaxTokens, "max_tokens"
	}
	if maxTokens == nil && req.Temperature == nil && req.TopP == nil && len(req.Stop) == 0 {
		return nil
	}
	ic := &types.InferenceConfiguration{StopSequences: req.Stop}
	if maxTokens != nil {
		if *maxTokens < 0 || *maxTokens > math.MaxInt32 {
			return badRequest(fmt.Sprintf("%q is out of range", name))
		}
		ic.MaxTokens = aws.Int32(int32(*maxTokens))
	}
	if req.Temperature != nil {
		ic.Temperature = aws.Float32(float32(*req.Temperature))
	}
	if req.TopP != nil {
		ic.TopP = aws.Float32(float32(*req.TopP))
	}
	cr.InferenceConfig = ic
	return nil
}

// structuredFallbackTool is the forced output tool that carries a
// json_schema response_format on an alias whose path is outputTool.
type structuredFallbackTool struct {
	description string
	schema      []byte // the client's schema, as sent
}

// add appends the output tool to tc and returns the tool choice. With no
// client tool to call, the output tool is forced; otherwise the model may
// call any tool, unless the client named one.
func (out *structuredFallbackTool) add(tc *types.ToolConfiguration, choice types.ToolChoice, force bool) types.ToolChoice {
	tc.Tools = append(tc.Tools, &types.ToolMemberToolSpec{Value: types.ToolSpecification{
		Name:        aws.String(outputToolName),
		Description: optional(out.description),
		InputSchema: &types.ToolInputSchemaMemberJson{Value: requestRawDocument{raw: out.schema}},
	}})
	if force {
		return &types.ToolChoiceMemberTool{Value: types.SpecificToolChoice{Name: aws.String(outputToolName)}}
	}
	if _, named := choice.(*types.ToolChoiceMemberTool); named {
		return choice
	}
	return &types.ToolChoiceMemberAny{}
}

// toolHistorySchema is the input schema of a tool butter declares only
// because the history uses it.
var toolHistorySchema = requestRawDocument{raw: []byte(`{"type":"object"}`)}

// toolConfig fills ToolConfig from the client's tools, the tool history and
// the structured output fallback. Bedrock rejects toolUse or toolResult
// blocks without a toolConfig, so the history always gets one: the client's
// tools (with no toolChoice on none), else one spec per name it uses.
func (b *requestBuilder) toolConfig(cr *converseRequest, req *openAIRequest, out *structuredFallbackTool) error {
	tools := req.Tools
	if slices.ContainsFunc(tools, func(t oaTool) bool { return t.Function.Name == outputToolName }) {
		return badRequest(fmt.Sprintf("tool name %q is reserved", outputToolName))
	}
	var choice types.ToolChoice
	sendClient, none := false, false
	if len(tools) > 0 {
		var err error
		if choice, none, err = toolChoice(req.ToolChoice, b.m.forcedAuto); err != nil {
			return err
		}
		sendClient = !none || b.toolHistory
	}
	fromHistory := len(tools) == 0 && b.toolHistory
	if !sendClient && !fromHistory && out == nil {
		return nil
	}
	tc := &types.ToolConfiguration{Tools: make([]types.Tool, 0, len(tools)+1)}
	switch {
	case sendClient:
		if err := b.clientTools(tc, tools); err != nil {
			return err
		}
	case fromHistory:
		toolHistorySpecs(tc, req.Messages, out != nil)
	}
	if out != nil {
		choice = out.add(tc, choice, !sendClient || none)
	}
	if len(tc.Tools) == 0 {
		return nil // a history of tool results only names no tool
	}
	tc.ToolChoice = choice // nil on none, unless the fallback forces its tool
	cr.ToolConfig = tc
	return nil
}

func (b *requestBuilder) clientTools(tc *types.ToolConfiguration, tools []oaTool) error {
	for i := range tools {
		t := &tools[i]
		if t.Type != "function" {
			return badRequest(fmt.Sprintf("tool type %q is not supported", t.Type))
		}
		schema := []byte(t.Function.Parameters)
		if len(schema) == 0 || bytes.Equal(schema, jsonNull) {
			schema = []byte(`{"type":"object","properties":{}}`)
		} else if !utf8.Valid(schema) {
			return rawDocumentNotUTF8(fmt.Sprintf("tools[%d].function.parameters", i))
		}
		tc.Tools = append(tc.Tools, &types.ToolMemberToolSpec{Value: types.ToolSpecification{
			Name:        aws.String(t.Function.Name),
			Description: optional(t.Function.Description),
			InputSchema: &types.ToolInputSchemaMemberJson{Value: requestRawDocument{raw: schema}},
		}})
		cp, err := b.cachePoint(t.CacheControl, cacheMarkerAt{site: cacheTools, index: i})
		if err != nil {
			return err
		}
		if cp != nil {
			tc.Tools = append(tc.Tools, &types.ToolMemberCachePoint{Value: *cp})
		}
	}
	return nil
}

// toolHistorySpecs adds one spec per tool name the assistant turns call,
// in first-use order. skipOutput leaves out the output tool's name, which
// the fallback adds itself.
func toolHistorySpecs(tc *types.ToolConfiguration, msgs []oaMessage, skipOutput bool) {
	var names []string
	for i := range msgs {
		for j := range msgs[i].ToolCalls {
			name := msgs[i].ToolCalls[j].Function.Name
			if name == "" || skipOutput && name == outputToolName || slices.Contains(names, name) {
				continue
			}
			names = append(names, name)
			tc.Tools = append(tc.Tools, &types.ToolMemberToolSpec{Value: types.ToolSpecification{
				Name:        aws.String(name),
				InputSchema: &types.ToolInputSchemaMemberJson{Value: toolHistorySchema},
			}})
		}
	}
}

// toolChoice maps auto / required / a named function to auto / any /
// tool; with forcedAuto, all three to auto. none means the request offers
// no tools.
func toolChoice(raw json.RawMessage, forcedAuto bool) (choice types.ToolChoice, none bool, err error) {
	if raw == nil || bytes.Equal(raw, jsonNull) {
		return nil, false, nil
	}
	if raw[0] == '"' {
		var s string
		_ = json.Unmarshal(raw, &s)
		switch s {
		case "auto":
			return &types.ToolChoiceMemberAuto{}, false, nil
		case "required":
			if forcedAuto {
				return &types.ToolChoiceMemberAuto{}, false, nil
			}
			return &types.ToolChoiceMemberAny{}, false, nil
		case "none":
			return nil, true, nil
		}
		return nil, false, badRequest(fmt.Sprintf("tool_choice %q is not supported", s))
	}
	var named struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if err := json.Unmarshal(raw, &named); err != nil || named.Type != "function" || named.Function.Name == "" {
		return nil, false, badRequest(`tool_choice must be "auto", "required", "none" or a named function`)
	}
	if forcedAuto {
		return &types.ToolChoiceMemberAuto{}, false, nil
	}
	return &types.ToolChoiceMemberTool{Value: types.SpecificToolChoice{Name: aws.String(named.Function.Name)}}, false, nil
}

// responseFormat maps json_schema to Converse structured output, or for an
// alias on the tool path returns the output tool. text and json_object
// send nothing: Converse has no schema-less JSON mode.
func responseFormat(cr *converseRequest, m *model, rf *oaResponseFormat) (*structuredFallbackTool, error) {
	if rf == nil {
		return nil, nil
	}
	switch rf.Type {
	case "text", "json_object":
		return nil, nil
	case "json_schema":
	default:
		return nil, badRequest(fmt.Sprintf("response_format type %q is not supported", rf.Type))
	}
	js := rf.JSONSchema
	if js == nil || len(js.Schema) == 0 || bytes.Equal(js.Schema, jsonNull) {
		return nil, badRequest("response_format json_schema needs a schema")
	}
	if m.output == outputTool {
		return structuredFallback(js.Schema, js.Description)
	}
	schema, err := strictSchema(js.Schema)
	if err != nil {
		return nil, err
	}
	cr.outputConfig().TextFormat = &types.OutputFormat{
		Type: types.OutputFormatTypeJsonSchema,
		Structure: &types.OutputFormatStructureMemberJsonSchema{Value: types.JsonSchemaDefinition{
			Schema:      aws.String(string(schema)),
			Name:        optional(js.Name),
			Description: optional(js.Description),
		}},
	}
	return nil, nil
}

// structuredFallback checks a schema for the output tool: a tool input is
// an object, so its top level must be type "object".
func structuredFallback(schema []byte, description string) (*structuredFallbackTool, error) {
	var top struct {
		Type json.RawMessage `json:"type"`
	}
	if schema[0] != '{' || json.Unmarshal(schema, &top) != nil {
		return nil, badRequest("response_format json_schema schema must be a JSON object")
	}
	if string(top.Type) != `"object"` {
		return nil, badRequest(`response_format json_schema schema must have type "object" on this model, which takes structured output as a tool call`)
	}
	if !utf8.Valid(schema) {
		return nil, rawDocumentNotUTF8("response_format.json_schema.schema")
	}
	return &structuredFallbackTool{description: description, schema: schema}, nil
}

// strictSchema returns the schema compacted, with "additionalProperties":
// false added to each object node that lacks the key: Bedrock rejects a
// schema without it. It edits the bytes so key order, which models tend
// to follow, is kept.
func strictSchema(raw []byte) ([]byte, error) {
	var compact bytes.Buffer
	if err := json.Compact(&compact, raw); err != nil {
		return nil, badRequest(fmt.Sprintf("invalid response_format schema: %v", err))
	}
	b := compact.Bytes()
	if b[0] != '{' {
		return nil, badRequest("response_format json_schema schema must be a JSON object")
	}
	return appendStrict(make([]byte, 0, len(b)+64), b), nil
}

// appendStrict appends schema node v, which is compact, valid JSON. It
// walks properties, $defs and definitions values, items as one schema,
// and anyOf / allOf / oneOf entries; nothing else.
func appendStrict(dst, v []byte) []byte {
	if v[0] != '{' {
		return append(dst, v...)
	}
	isObject, hasKey := false, false
	dst = append(dst, '{')
	n := 0
	eachMember(v, func(key, val []byte) {
		if n > 0 {
			dst = append(dst, ',')
		}
		n++
		dst = append(append(dst, key...), ':')
		switch string(key) {
		case `"type"`:
			isObject = string(val) == `"object"` || val[0] == '[' && hasElement(val, `"object"`)
			dst = append(dst, val...)
		case `"additionalProperties"`:
			hasKey = true
			dst = append(dst, val...)
		case `"properties"`, `"$defs"`, `"definitions"`:
			dst = appendSchemaMap(dst, val)
		case `"items"`:
			dst = appendStrict(dst, val)
		case `"anyOf"`, `"allOf"`, `"oneOf"`:
			dst = appendSchemaList(dst, val)
		default:
			dst = append(dst, val...)
		}
	})
	if isObject && !hasKey {
		dst = append(dst, `,"additionalProperties":false`...)
	}
	return append(dst, '}')
}

// appendSchemaMap appends an object whose values are schemas.
func appendSchemaMap(dst, v []byte) []byte {
	if v[0] != '{' {
		return append(dst, v...)
	}
	dst = append(dst, '{')
	n := 0
	eachMember(v, func(key, sub []byte) {
		if n > 0 {
			dst = append(dst, ',')
		}
		n++
		dst = appendStrict(append(append(dst, key...), ':'), sub)
	})
	return append(dst, '}')
}

// appendSchemaList appends an array whose entries are schemas.
func appendSchemaList(dst, v []byte) []byte {
	if v[0] != '[' {
		return append(dst, v...)
	}
	dst = append(dst, '[')
	n := 0
	eachElement(v, func(sub []byte) {
		if n > 0 {
			dst = append(dst, ',')
		}
		n++
		dst = appendStrict(dst, sub)
	})
	return append(dst, ']')
}

// eachMember calls fn with each raw key (quoted) and value of compact
// object v.
func eachMember(v []byte, fn func(key, val []byte)) {
	for i := 1; v[i] != '}'; {
		k := skipValue(v, i)
		end := skipValue(v, k+1)
		fn(v[i:k], v[k+1:end])
		i = end
		if v[i] == ',' {
			i++
		}
	}
}

// eachElement calls fn with each element of compact array v.
func eachElement(v []byte, fn func(el []byte)) {
	for i := 1; v[i] != ']'; {
		end := skipValue(v, i)
		fn(v[i:end])
		i = end
		if v[i] == ',' {
			i++
		}
	}
}

func hasElement(arr []byte, want string) bool {
	found := false
	eachElement(arr, func(el []byte) { found = found || string(el) == want })
	return found
}

// skipValue returns the index just past the compact JSON value at v[i].
func skipValue(v []byte, i int) int {
	switch v[i] {
	case '"':
		for j := i + 1; ; j++ {
			switch v[j] {
			case '\\':
				j++
			case '"':
				return j + 1
			}
		}
	case '{', '[':
		depth := 0
		for j := i; ; j++ {
			switch v[j] {
			case '"':
				j = skipValue(v, j) - 1
			case '{', '[':
				depth++
			case '}', ']':
				if depth--; depth == 0 {
					return j + 1
				}
			}
		}
	}
	j := i
	for j < len(v) && v[j] != ',' && v[j] != '}' && v[j] != ']' {
		j++
	}
	return j
}

func (r *converseRequest) outputConfig() *types.OutputConfig {
	if r.OutputConfig == nil {
		r.OutputConfig = &types.OutputConfig{}
	}
	return r.OutputConfig
}

// budgetHeadroom is added to a mapped budget for maxTokens when the client
// sent none: Bedrock rejects maxTokens at or below the budget.
const budgetHeadroom = 4096

// reasoning maps reasoning_effort and the thinking extension. Claude 4.6
// and later: adaptive thinking plus outputConfig.effort. Older Claude: a
// thinking budget. Nova: reasoningConfig. A client thinking object replaces
// butter's own; on adaptive Claude an enabled one becomes adaptive.
// Model-specific limits are left to Bedrock.
func reasoning(cr *converseRequest, m *model, req *openAIRequest) error {
	if req.ReasoningEffort == nil && req.Thinking == nil {
		return nil
	}
	if err := checkReasoning(m.family, req.ReasoningEffort, req.Thinking); err != nil {
		return err
	}
	var key string
	var value any
	if m.family == familyNova {
		key, value = novaReasoning(*req.ReasoningEffort) // checkReasoning: Nova sends no thinking
	} else {
		var err error
		if key, value, err = claudeReasoning(cr, m, req); err != nil {
			return err
		}
	}
	if key != "" {
		cr.mergeAdditionalField(key, value)
	}
	return nil
}

func checkReasoning(f family, effort *string, thinking map[string]any) error {
	if f != familyClaude && f != familyNova {
		name := "reasoning_effort"
		if effort == nil {
			name = "thinking"
		}
		return badRequest(fmt.Sprintf("%q is not supported for this model; add it to drop_params to ignore it", name))
	}
	if thinking != nil && f != familyClaude {
		return badRequest(`"thinking" is supported for Claude models only; add it to drop_params to ignore it`)
	}
	if effort == nil {
		return nil
	}
	switch e := *effort; e {
	case "minimal", "low", "medium", "high":
	case "xhigh", "max":
		if f == familyNova {
			return badRequest(fmt.Sprintf("reasoning_effort %q is not supported for Nova models", e))
		}
	case "none":
		if thinking != nil {
			return badRequest(`"thinking" cannot be sent with reasoning_effort "none"`)
		}
	default:
		return badRequest(fmt.Sprintf("reasoning_effort %q is not supported", e))
	}
	return nil
}

// effortLevel is the effort sent for a reasoning_effort: minimal has no
// effort level of its own.
func effortLevel(e string) string {
	if e == "minimal" {
		return "low"
	}
	return e
}

func novaReasoning(effort string) (string, any) {
	if effort == "none" {
		return "reasoningConfig", map[string]any{"type": "disabled"}
	}
	return "reasoningConfig", map[string]any{"type": "enabled", "maxReasoningEffort": effortLevel(effort)}
}

// claudeReasoning returns the additionalModelRequestFields entry for a
// Claude alias, or an empty key for none, and sets effort and maxTokens.
func claudeReasoning(cr *converseRequest, m *model, req *openAIRequest) (string, any, error) {
	var e string
	if req.ReasoningEffort != nil {
		e = *req.ReasoningEffort
	}
	switch {
	case req.Thinking != nil:
		if m.adaptive && e != "" {
			cr.outputConfig().Effort = aws.String(effortLevel(e))
		}
		if m.adaptive && req.Thinking["type"] == "enabled" {
			return "thinking", adaptiveThinking(req.Thinking), nil
		}
		return "thinking", toDocument(req.Thinking), nil
	case e == "none" && m.adaptive:
		return "thinking", map[string]any{"type": "disabled"}, nil
	case e == "none":
		return "", nil, nil // thinking is off by default on older Claude
	case m.adaptive:
		cr.outputConfig().Effort = aws.String(effortLevel(e))
		return "thinking", map[string]any{"type": "adaptive", "display": "summarized"}, nil
	}
	budget, err := thinkingBudget(cr, req, m.budgets.budget(e))
	if err != nil {
		return "", nil, err
	}
	return "thinking", map[string]any{"type": "enabled", "budget_tokens": budget}, nil
}

// adaptiveThinking turns an enabled thinking object into adaptive thinking,
// which Claude 4.6 and later require: the budget is dropped (effort comes
// from reasoning_effort) and display defaults to summarized.
func adaptiveThinking(t map[string]any) map[string]any {
	out := make(map[string]any, len(t)+1)
	for k, v := range t {
		if k != "budget_tokens" {
			out[k] = toDocument(v)
		}
	}
	out["type"] = "adaptive"
	if _, ok := out["display"]; !ok {
		out["display"] = "summarized"
	}
	return out
}

// thinkingBudget fits a mapped budget to maxTokens, which Bedrock needs
// above the budget. With no client value, maxTokens becomes the budget
// plus headroom. A client value at or below the budget lowers the budget
// to that value minus 1, or is a 400 when that is under the minimum.
func thinkingBudget(cr *converseRequest, req *openAIRequest, budget int32) (int32, error) {
	if req.MaxTokens == nil && req.MaxCompletionTokens == nil {
		if cr.InferenceConfig == nil {
			cr.InferenceConfig = &types.InferenceConfiguration{}
		}
		cr.InferenceConfig.MaxTokens = aws.Int32(budget + budgetHeadroom)
		return budget, nil
	}
	maxTokens := *cr.InferenceConfig.MaxTokens // set by inferenceConfig
	if maxTokens > budget {
		return budget, nil
	}
	if maxTokens-1 >= minThinkingBudget {
		return maxTokens - 1, nil
	}
	name := "max_tokens"
	if req.MaxCompletionTokens != nil {
		name = "max_completion_tokens"
	}
	return 0, badRequest(fmt.Sprintf("%s %d leaves no room for a thinking budget of %d or more (the reasoning_effort budget is %d); raise %s above %d",
		name, maxTokens, minThinkingBudget, budget, name, minThinkingBudget))
}

func optional(s string) *string {
	if s == "" {
		return nil
	}
	return aws.String(s)
}

func badRequest(msg string) error {
	return &provider.ProviderError{StatusCode: http.StatusBadRequest, Message: "bedrock: " + msg}
}

func invalidBody(err error) error {
	return badRequest(fmt.Sprintf("invalid request body: %v", err))
}

func unsupported(param string) error {
	return badRequest(fmt.Sprintf("parameter %q is not supported; add it to drop_params to ignore it", param))
}

func (r *converseRequest) converseInput(modelID string) *bedrockruntime.ConverseInput {
	return &bedrockruntime.ConverseInput{
		ModelId:                           aws.String(modelID),
		Messages:                          r.Messages,
		System:                            r.System,
		InferenceConfig:                   r.InferenceConfig,
		ToolConfig:                        r.ToolConfig,
		OutputConfig:                      r.OutputConfig,
		AdditionalModelRequestFields:      r.AdditionalModelRequestFields,
		AdditionalModelResponseFieldPaths: r.AdditionalModelResponseFieldPaths,
	}
}

func (r *converseRequest) converseStreamInput(modelID string) *bedrockruntime.ConverseStreamInput {
	return &bedrockruntime.ConverseStreamInput{
		ModelId:                           aws.String(modelID),
		Messages:                          r.Messages,
		System:                            r.System,
		InferenceConfig:                   r.InferenceConfig,
		ToolConfig:                        r.ToolConfig,
		OutputConfig:                      r.OutputConfig,
		AdditionalModelRequestFields:      r.AdditionalModelRequestFields,
		AdditionalModelResponseFieldPaths: r.AdditionalModelResponseFieldPaths,
	}
}
