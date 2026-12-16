package bedrock

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	smithydocument "github.com/aws/smithy-go/document"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/oaichat"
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

// buildConverseRequest translates an OpenAI chat body for alias m. A
// request butter cannot translate is a 400 ProviderError. oaichat parses
// the body; its params.go lists which parameters are translated, ignored
// or rejected.
func buildConverseRequest(body []byte, m *model) (*converseRequest, error) {
	var drop []string
	if m.dropParams != nil {
		drop = *m.dropParams
	}
	req, bodyPoints, err := oaichat.Parse(body, drop, m.requestPoints)
	if err != nil {
		return nil, prefixed(err)
	}
	b := requestBuilder{m: m, dropCache: m.drops("cache_control")}
	points := m.points
	if bodyPoints != nil {
		if points, err = oaichat.BodyPoints(m.cacheRules(), bodyPoints); err != nil {
			return nil, prefixed(err)
		}
	}
	if points != nil {
		// Injected markers survive drop_params: strip the client's first.
		if b.dropCache {
			req.StripCacheControl()
			b.dropCache = false
		}
		req.InjectCache(*points)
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
func (b *requestBuilder) messages(cr *converseRequest, msgs []oaichat.Message) error {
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

func (b *requestBuilder) system(cr *converseRequest, msg *oaichat.Message) error {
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

func (b *requestBuilder) userBlocks(msg *oaichat.Message) ([]types.ContentBlock, error) {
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
func (b *requestBuilder) assistantBlocks(msg *oaichat.Message) ([]types.ContentBlock, error) {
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
func (b *requestBuilder) toolResult(msg *oaichat.Message) ([]types.ContentBlock, error) {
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
func imageBlock(u *oaichat.ImageURL) (types.ContentBlock, error) {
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
func (b *requestBuilder) cachePoint(cc *oaichat.CacheControl, at cacheMarkerAt) (*types.CachePointBlock, error) {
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

// appendCachePoint appends the marker of part (or of the message, for -1)
// of the current message.
func (b *requestBuilder) appendCachePoint(blocks []types.ContentBlock, cc *oaichat.CacheControl, part int) ([]types.ContentBlock, error) {
	cp, err := b.cachePoint(cc, b.at(part))
	if err != nil || cp == nil {
		return blocks, err
	}
	return append(blocks, &types.ContentBlockMemberCachePoint{Value: *cp}), nil
}

func inferenceConfig(cr *converseRequest, req *oaichat.Request) error {
	maxTokens, hasMax, err := req.MaxTokensLimit()
	if err != nil {
		return prefixed(err)
	}
	if !hasMax && req.Temperature == nil && req.TopP == nil && len(req.Stop) == 0 {
		return nil
	}
	ic := &types.InferenceConfiguration{StopSequences: req.Stop}
	if hasMax {
		ic.MaxTokens = aws.Int32(maxTokens)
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
		Name:        aws.String(oaichat.OutputToolName),
		Description: optional(out.description),
		InputSchema: &types.ToolInputSchemaMemberJson{Value: requestRawDocument{raw: out.schema}},
	}})
	if force {
		return &types.ToolChoiceMemberTool{Value: types.SpecificToolChoice{Name: aws.String(oaichat.OutputToolName)}}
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
func (b *requestBuilder) toolConfig(cr *converseRequest, req *oaichat.Request, out *structuredFallbackTool) error {
	tools := req.Tools
	if err := req.CheckToolNames(); err != nil {
		return prefixed(err)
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

var jsonNull = []byte("null")

func (b *requestBuilder) clientTools(tc *types.ToolConfiguration, tools []oaichat.Tool) error {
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
func toolHistorySpecs(tc *types.ToolConfiguration, msgs []oaichat.Message, skipOutput bool) {
	var names []string
	for i := range msgs {
		for j := range msgs[i].ToolCalls {
			name := msgs[i].ToolCalls[j].Function.Name
			if name == "" || skipOutput && name == oaichat.OutputToolName || slices.Contains(names, name) {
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

// toolChoice maps a tool_choice to Converse auto / any / tool. none means
// the request offers no tools.
func toolChoice(raw json.RawMessage, forcedAuto bool) (choice types.ToolChoice, none bool, err error) {
	tc, err := oaichat.ParseToolChoice(raw, forcedAuto)
	if err != nil {
		return nil, false, prefixed(err)
	}
	switch tc.Kind {
	case oaichat.ToolChoiceAuto:
		return &types.ToolChoiceMemberAuto{}, false, nil
	case oaichat.ToolChoiceAny:
		return &types.ToolChoiceMemberAny{}, false, nil
	case oaichat.ToolChoiceNamed:
		return &types.ToolChoiceMemberTool{Value: types.SpecificToolChoice{Name: aws.String(tc.Name)}}, false, nil
	case oaichat.ToolChoiceNone:
		return nil, true, nil
	}
	return nil, false, nil
}

// responseFormat maps json_schema to Converse structured output, or for an
// alias on the tool path returns the output tool. text and json_object
// send nothing: Converse has no schema-less JSON mode.
func responseFormat(cr *converseRequest, m *model, rf *oaichat.ResponseFormat) (*structuredFallbackTool, error) {
	js, err := rf.Schema()
	if err != nil || js == nil {
		return nil, prefixed(err)
	}
	if m.output == outputTool {
		if err := oaichat.CheckToolSchema(js.Schema); err != nil {
			return nil, prefixed(err)
		}
		return &structuredFallbackTool{description: js.Description, schema: js.Schema}, nil
	}
	schema, err := oaichat.StrictSchema(js.Schema)
	if err != nil {
		return nil, prefixed(err)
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

func (r *converseRequest) outputConfig() *types.OutputConfig {
	if r.OutputConfig == nil {
		r.OutputConfig = &types.OutputConfig{}
	}
	return r.OutputConfig
}

// reasoning maps reasoning_effort and the thinking extension. Claude 4.6
// and later: adaptive thinking plus outputConfig.effort. Older Claude: a
// thinking budget. Nova: reasoningConfig. A client thinking object replaces
// butter's own; on adaptive Claude an enabled one becomes adaptive.
// Model-specific limits are left to Bedrock.
func reasoning(cr *converseRequest, m *model, req *oaichat.Request) error {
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
	if e := *effort; f == familyNova && (e == "xhigh" || e == "max") {
		return badRequest(fmt.Sprintf("reasoning_effort %q is not supported for Nova models", e))
	}
	return prefixed(oaichat.CheckEffort(*effort, thinking != nil))
}

func novaReasoning(effort string) (string, any) {
	if effort == "none" {
		return "reasoningConfig", map[string]any{"type": "disabled"}
	}
	return "reasoningConfig", map[string]any{"type": "enabled", "maxReasoningEffort": oaichat.EffortLevel(effort)}
}

// claudeReasoning returns the additionalModelRequestFields entry for a
// Claude alias, or an empty key for none, and sets effort and maxTokens.
func claudeReasoning(cr *converseRequest, m *model, req *oaichat.Request) (string, any, error) {
	var e string
	if req.ReasoningEffort != nil {
		e = *req.ReasoningEffort
	}
	switch {
	case req.Thinking != nil:
		if m.adaptive && e != "" {
			cr.outputConfig().Effort = aws.String(oaichat.EffortLevel(e))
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
		cr.outputConfig().Effort = aws.String(oaichat.EffortLevel(e))
		return "thinking", map[string]any{"type": "adaptive", "display": "summarized"}, nil
	}
	budget, err := thinkingBudget(cr, req, m.budgets.Budget(e))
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

// thinkingBudget fits a mapped budget to maxTokens. With no client value,
// it sets maxTokens to the budget plus headroom.
func thinkingBudget(cr *converseRequest, req *oaichat.Request, budget int32) (int32, error) {
	budget, maxTokens, err := req.FitThinkingBudget(budget)
	if err != nil {
		return 0, prefixed(err)
	}
	if req.MaxTokens == nil && req.MaxCompletionTokens == nil {
		if cr.InferenceConfig == nil {
			cr.InferenceConfig = &types.InferenceConfiguration{}
		}
		cr.InferenceConfig.MaxTokens = aws.Int32(maxTokens)
	}
	return budget, nil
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

// prefixed adds the provider prefix to an oaichat error. Call it only on
// an error from oaichat: each is new and has no prefix yet.
func prefixed(err error) error {
	if pe, ok := err.(*provider.ProviderError); ok {
		pe.Message = "bedrock: " + pe.Message
	}
	return err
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
