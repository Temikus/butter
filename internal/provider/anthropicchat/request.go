// Package anthropicchat translates OpenAI chat completions to and from the
// Anthropic Messages API, for a provider that serves Claude only in that
// format. oaichat parses and writes the OpenAI side, so it accepts and
// refuses the requests the other translating providers do. It takes plain
// values, never config or provider types.
package anthropicchat

import (
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/oaichat"
)

// RequestOptions are one alias's settings, resolved at startup. Requests
// share them and only read them.
type RequestOptions struct {
	Version string // anthropic_version
	Model   string // sent as model when not empty
	// DropParams is the alias's drop_params.
	DropParams []string
	// InjectionPoints are the alias's cache_control_injection_points, or nil.
	InjectionPoints *[]oaichat.CheckedPoint
	// RequestPoints lets the body's cache_control_injection_points replace
	// InjectionPoints.
	RequestPoints bool
	// OutputTool sends a json_schema response_format as a forced tool,
	// not output_config.format.
	OutputTool bool
	ForcedAuto bool // forced_tool_choice: auto
	// Adaptive is Claude 4.6 and later: adaptive thinking and an effort
	// level, not a thinking budget.
	Adaptive        bool
	ThinkingBudgets *oaichat.ThinkingBudgets
	// DefaultMaxTokens is max_tokens when the client sends none; it must be
	// positive. A thinking budget raises it to fit.
	DefaultMaxTokens int32
}

// CacheRules is where Claude caches: system, messages and tools, with a
// ttl. A provider checks its alias injection points against it, as
// BuildRequest checks body points. Do not modify it.
var CacheRules = oaichat.CacheRules{
	Family: "claude",
	Sites:  oaichat.CacheSitesOf(oaichat.CacheSystem, oaichat.CacheMessages, oaichat.CacheTools, oaichat.CacheTTL),
}

// BuildRequest translates an OpenAI chat body to a Messages body, with
// "stream" set when stream is true. includeUsage is
// stream_options.include_usage. A request it cannot translate is a 400
// ProviderError with no provider prefix. body is not modified.
func BuildRequest(body []byte, opts *RequestOptions, stream bool) (out []byte, includeUsage bool, err error) {
	req, bodyPoints, err := oaichat.Parse(body, opts.DropParams, opts.RequestPoints)
	if err != nil {
		return nil, false, err
	}
	w := requestWriter{dropCache: slices.Contains(opts.DropParams, "cache_control")}
	points := opts.InjectionPoints
	if bodyPoints != nil {
		if points, err = oaichat.BodyPoints(CacheRules, bodyPoints); err != nil {
			return nil, false, err
		}
	}
	if points != nil {
		// Injected markers survive drop_params: strip the client's first.
		if w.dropCache {
			req.StripCacheControl()
			w.dropCache = false
		}
		req.InjectCache(*points)
	}
	if out, err = w.build(body, req, opts, stream); err != nil {
		return nil, false, err
	}
	return out, req.StreamOptions != nil && req.StreamOptions.IncludeUsage, nil
}

// requestWriter appends the Messages body. A content block is left open
// (no closing brace) until the next one starts, so a cache marker that
// follows it can still be added to it.
type requestWriter struct {
	buf       []byte
	dropCache bool
	// toolHistory is set when the messages carry tool calls or results:
	// the request then declares tools.
	toolHistory bool
	// role is the array being written: "system", or the role of the open
	// turn; "" when none is open.
	role   string
	turns  int
	open   bool // a block is open
	marked bool // the open block has cache_control
}

func (w *requestWriter) build(body []byte, req *oaichat.Request, opts *RequestOptions, stream bool) ([]byte, error) {
	w.buf = make([]byte, 0, len(body)+256)
	w.buf = append(w.buf, `{"anthropic_version":`...)
	w.buf = oaichat.AppendJSONString(w.buf, opts.Version)
	if opts.Model != "" {
		w.buf = oaichat.AppendJSONString(append(w.buf, `,"model":`...), opts.Model)
	}
	if err := w.system(req.Messages); err != nil {
		return nil, err
	}
	if err := w.messages(req.Messages); err != nil {
		return nil, err
	}
	clientMax, hasMax, err := req.MaxTokensLimit()
	if err != nil {
		return nil, err
	}
	w.sampling(req)
	out, native, err := requestFormat(req.ResponseFormat, opts.OutputTool)
	if err != nil {
		return nil, err
	}
	if err := w.tools(req, opts.ForcedAuto, out); err != nil {
		return nil, err
	}
	thinking, err := requestReasoning(req, opts)
	if err != nil {
		return nil, err
	}
	if thinking.Thinking != nil {
		t, err := json.Marshal(thinking.Thinking)
		if err != nil {
			return nil, requestError(fmt.Sprintf("invalid %q: %v", "thinking", err))
		}
		w.buf = append(append(w.buf, `,"thinking":`...), t...)
	}
	w.outputConfig(thinking.Effort, native)
	maxTokens := int64(clientMax)
	if !hasMax {
		maxTokens = defaultMaxTokens(req, opts, thinking)
	}
	w.buf = strconv.AppendInt(append(w.buf, `,"max_tokens":`...), maxTokens, 10)
	if stream {
		w.buf = append(w.buf, `,"stream":true`...)
	}
	return append(w.buf, '}'), nil
}

// defaultMaxTokens is max_tokens when the client sent none: the alias's
// default, raised to the thinking budget plus headroom when that is more.
func defaultMaxTokens(req *oaichat.Request, opts *RequestOptions, t oaichat.ClaudeThinking) int64 {
	n := max(int64(opts.DefaultMaxTokens), int64(t.MaxTokens))
	if req.Thinking == nil || opts.Adaptive || req.Thinking["type"] != "enabled" {
		return n
	}
	// A client budget is sent as is; adaptive Claude drops it.
	if b, ok := req.Thinking["budget_tokens"].(json.Number); ok {
		if v, err := b.Int64(); err == nil && v > 0 && v < 1<<40 {
			n = max(n, v+oaichat.BudgetHeadroom)
		}
	}
	return n
}

// startBlock opens a block in the array of role, ending the open array
// first when it is another one, and leaves w.buf ready for the block.
func (w *requestWriter) startBlock(role string) {
	switch {
	case w.role != role:
		w.endArray()
		w.role = role
		if role == "system" {
			w.buf = append(w.buf, `,"system":[`...)
			break
		}
		if w.turns > 0 {
			w.buf = append(w.buf, ',')
		}
		w.turns++
		w.buf = append(w.buf, `{"role":"`...)
		w.buf = append(append(w.buf, role...), `","content":[`...)
	case w.open:
		w.buf = append(w.buf, `},`...)
	}
	w.open, w.marked = true, false
}

func (w *requestWriter) endArray() {
	if w.role == "" {
		return
	}
	if w.open {
		w.buf = append(w.buf, '}')
	}
	w.buf = append(w.buf, ']')
	if w.role != "system" {
		w.buf = append(w.buf, '}')
	}
	w.role, w.open = "", false
}

// mark adds a cache marker to the open block of role's array: the block
// a Converse cache point would follow. With no such block, or one marked
// already, the marker is dropped. A malformed marker is a 400 either way.
func (w *requestWriter) mark(role string, cc *oaichat.CacheControl) error {
	if cc == nil || w.dropCache {
		return nil
	}
	ttl, err := cc.CheckedTTL()
	if err != nil {
		return err
	}
	if w.role != role || !w.open || w.marked {
		return nil
	}
	w.buf = appendRequestCacheControl(w.buf, ttl)
	w.marked = true
	return nil
}

func appendRequestCacheControl(dst []byte, ttl string) []byte {
	dst = append(dst, `,"cache_control":{"type":"ephemeral"`...)
	if ttl != "" {
		dst = append(append(append(dst, `,"ttl":"`...), ttl...), '"')
	}
	return append(dst, '}')
}

func (w *requestWriter) textBlock(role, text string) {
	w.startBlock(role)
	w.buf = oaichat.AppendJSONString(append(w.buf, `{"type":"text","text":`...), text)
}

// system writes the system and developer messages, wherever they sit, as
// the system array.
func (w *requestWriter) system(msgs []oaichat.Message) error {
	for i := range msgs {
		msg := &msgs[i]
		if msg.Role != "system" && msg.Role != "developer" {
			continue
		}
		if msg.Content.Text != "" {
			w.textBlock("system", msg.Content.Text)
		}
		for j := range msg.Content.Parts {
			part := &msg.Content.Parts[j]
			if part.Type != "text" {
				return requestError(fmt.Sprintf("content part %q is not supported in a %s message", part.Type, msg.Role))
			}
			if part.Text != "" {
				w.textBlock("system", part.Text)
			}
			if err := w.mark("system", part.CacheControl); err != nil {
				return err
			}
		}
		if err := w.mark("system", msg.CacheControl); err != nil {
			return err
		}
	}
	w.endArray()
	return nil
}

// messages writes the turns. The Messages API needs alternating roles, so
// consecutive turns of one role are merged, and a tool message is a
// tool_result in a user turn.
func (w *requestWriter) messages(msgs []oaichat.Message) error {
	w.buf = append(w.buf, `,"messages":[`...)
	for i := range msgs {
		msg := &msgs[i]
		var err error
		switch msg.Role {
		case "system", "developer":
			continue
		case "user":
			err = w.user(msg)
		case "assistant":
			err = w.assistant(msg)
		case "tool":
			err = w.toolResult(msg)
		default:
			err = requestError(fmt.Sprintf("message role %q is not supported", msg.Role))
		}
		if err != nil {
			return err
		}
	}
	w.endArray()
	w.buf = append(w.buf, ']')
	return nil
}

func (w *requestWriter) user(msg *oaichat.Message) error {
	if msg.Content.Text != "" {
		w.textBlock("user", msg.Content.Text)
	}
	for i := range msg.Content.Parts {
		part := &msg.Content.Parts[i]
		switch part.Type {
		case "text":
			if part.Text != "" {
				w.textBlock("user", part.Text)
			}
		case "image_url":
			if err := w.image(part.ImageURL); err != nil {
				return err
			}
		default:
			return requestError(fmt.Sprintf("content part %q is not supported", part.Type))
		}
		if err := w.mark("user", part.CacheControl); err != nil {
			return err
		}
	}
	return w.mark("user", msg.CacheControl)
}

// image writes a base64 image block. The base64 text is checked as
// Bedrock's decode would, and sent without line breaks.
func (w *requestWriter) image(u *oaichat.ImageURL) error {
	mediaType, data, err := u.DataURI()
	if err != nil {
		return err
	}
	ok, lineBreaks := oaichat.Base64Text(data)
	if !ok {
		return requestError("image data is not valid base64")
	}
	w.startBlock("user")
	w.buf = append(w.buf, `{"type":"image","source":{"type":"base64","media_type":"`...)
	w.buf = append(append(w.buf, mediaType...), `","data":"`...)
	w.buf = appendRequestBase64(w.buf, data, lineBreaks)
	w.buf = append(w.buf, `"}`...)
	return nil
}

// appendRequestBase64 appends checked base64 text, which needs no JSON
// escaping, without its CR and LF bytes.
func appendRequestBase64(dst []byte, s string, lineBreaks bool) []byte {
	if !lineBreaks {
		return append(dst, s...)
	}
	for i := 0; i < len(s); i++ {
		if c := s[i]; c != '\r' && c != '\n' {
			dst = append(dst, c)
		}
	}
	return dst
}

// assistant writes reasoning sent back, then text, then tool calls.
func (w *requestWriter) assistant(msg *oaichat.Message) error {
	for i := range msg.ThinkingBlocks {
		tb := &msg.ThinkingBlocks[i]
		switch tb.Type {
		case "thinking":
			w.startBlock("assistant")
			w.buf = oaichat.AppendJSONString(append(w.buf, `{"type":"thinking","thinking":`...), tb.Thinking)
			if tb.Signature != "" {
				w.buf = oaichat.AppendJSONString(append(w.buf, `,"signature":`...), tb.Signature)
			}
		case "redacted_thinking":
			// Bedrock decodes this as base64, so both refuse what is not.
			ok, lineBreaks := oaichat.Base64Text(tb.Data)
			if !ok {
				return requestError("redacted_thinking data is not valid base64")
			}
			w.startBlock("assistant")
			w.buf = append(w.buf, `{"type":"redacted_thinking","data":"`...)
			w.buf = append(appendRequestBase64(w.buf, tb.Data, lineBreaks), '"')
		default:
			return requestError(fmt.Sprintf("thinking block type %q is not supported", tb.Type))
		}
	}
	if msg.Content.Text != "" {
		w.textBlock("assistant", msg.Content.Text)
	}
	for i := range msg.Content.Parts {
		part := &msg.Content.Parts[i]
		if part.Type != "text" {
			return requestError(fmt.Sprintf("content part %q is not supported in an assistant message", part.Type))
		}
		if part.Text != "" {
			w.textBlock("assistant", part.Text)
		}
		if err := w.mark("assistant", part.CacheControl); err != nil {
			return err
		}
	}
	for i := range msg.ToolCalls {
		tc := &msg.ToolCalls[i]
		args := tc.Function.Arguments
		if strings.TrimSpace(args) == "" {
			args = "{}"
		} else if !json.Valid([]byte(args)) {
			return requestError("tool call arguments are not valid JSON")
		}
		w.startBlock("assistant")
		w.buf = oaichat.AppendJSONString(append(w.buf, `{"type":"tool_use","id":`...), tc.ID)
		w.buf = oaichat.AppendJSONString(append(w.buf, `,"name":`...), tc.Function.Name)
		w.buf = append(append(w.buf, `,"input":`...), args...)
	}
	w.toolHistory = w.toolHistory || len(msg.ToolCalls) > 0
	return w.mark("assistant", msg.CacheControl)
}

// toolResult writes a tool message as a tool_result block. Only one
// marker counts: the last part's, else the message's.
func (w *requestWriter) toolResult(msg *oaichat.Message) error {
	w.toolHistory = true
	if msg.ToolCallID == "" {
		return requestError("a tool message needs tool_call_id")
	}
	marker := msg.CacheControl
	for i := range msg.Content.Parts {
		part := &msg.Content.Parts[i]
		if part.Type != "text" {
			return requestError(fmt.Sprintf("content part %q is not supported in a tool message", part.Type))
		}
		if part.CacheControl != nil {
			marker = part.CacheControl
		}
	}
	w.startBlock("user")
	w.buf = oaichat.AppendJSONString(append(w.buf, `{"type":"tool_result","tool_use_id":`...), msg.ToolCallID)
	// Empty text blocks are left out: the Messages API refuses them.
	n := 0
	text := func(s string) {
		if s == "" {
			return
		}
		if n == 0 {
			w.buf = append(w.buf, `,"content":[`...)
		} else {
			w.buf = append(w.buf, ',')
		}
		n++
		w.buf = oaichat.AppendJSONString(append(w.buf, `{"type":"text","text":`...), s)
		w.buf = append(w.buf, '}')
	}
	text(msg.Content.Text)
	for i := range msg.Content.Parts {
		text(msg.Content.Parts[i].Text)
	}
	if n > 0 {
		w.buf = append(w.buf, ']')
	}
	return w.mark("user", marker)
}

func (w *requestWriter) sampling(req *oaichat.Request) {
	if len(req.Stop) > 0 {
		w.buf = append(w.buf, `,"stop_sequences":[`...)
		for i, s := range req.Stop {
			if i > 0 {
				w.buf = append(w.buf, ',')
			}
			w.buf = oaichat.AppendJSONString(w.buf, s)
		}
		w.buf = append(w.buf, ']')
	}
	if req.Temperature != nil {
		w.buf = strconv.AppendFloat(append(w.buf, `,"temperature":`...), *req.Temperature, 'g', -1, 64)
	}
	if req.TopP != nil {
		w.buf = strconv.AppendFloat(append(w.buf, `,"top_p":`...), *req.TopP, 'g', -1, 64)
	}
}

// requestOutputTool is the forced tool that carries a json_schema
// response_format on the tool path.
type requestOutputTool struct {
	description string
	schema      []byte // the client's schema, as sent
}

// requestFormat maps json_schema to output_config.format (native, the
// schema made strict) or to the output tool. text and json_object send
// nothing.
func requestFormat(rf *oaichat.ResponseFormat, outputTool bool) (*requestOutputTool, []byte, error) {
	js, err := rf.Schema()
	if err != nil || js == nil {
		return nil, nil, err
	}
	if outputTool {
		if err := oaichat.CheckToolSchema(js.Schema); err != nil {
			return nil, nil, err
		}
		return &requestOutputTool{description: js.Description, schema: js.Schema}, nil, nil
	}
	schema, err := oaichat.StrictSchema(js.Schema)
	return nil, schema, err
}

var requestJSONNull = []byte("null")

// tools writes tools and tool_choice from the client's tools, the tool
// history and the output tool, as Bedrock's toolConfig does. A history
// with tool calls always declares tools: the client's (with tool_choice
// none when it asked for none), else one per name it uses.
func (w *requestWriter) tools(req *oaichat.Request, forcedAuto bool, out *requestOutputTool) error {
	if err := req.CheckToolNames(); err != nil {
		return err
	}
	var choice oaichat.ToolChoice
	sendClient, none := false, false
	if len(req.Tools) > 0 {
		var err error
		if choice, err = oaichat.ParseToolChoice(req.ToolChoice, forcedAuto); err != nil {
			return err
		}
		none = choice.Kind == oaichat.ToolChoiceNone
		sendClient = !none || w.toolHistory
	}
	fromHistory := len(req.Tools) == 0 && w.toolHistory
	if !sendClient && !fromHistory && out == nil {
		return nil
	}
	start := len(w.buf)
	w.buf = append(w.buf, `,"tools":[`...)
	n := 0
	switch {
	case sendClient:
		var err error
		if n, err = w.clientTools(req.Tools); err != nil {
			return err
		}
	case fromHistory:
		n = w.historyTools(req.Messages, out != nil)
	}
	if out != nil {
		n = w.outputTool(out, n)
		choice = requestOutputChoice(choice, !sendClient || none)
	}
	if n == 0 {
		w.buf = w.buf[:start] // a history of tool results only names no tool
		return nil
	}
	w.buf = append(w.buf, ']')
	w.toolChoice(choice)
	return nil
}

// outputTool appends the output tool after n tools and returns the count.
func (w *requestWriter) outputTool(out *requestOutputTool, n int) int {
	if n > 0 {
		w.buf = append(w.buf, ',')
	}
	w.buf = oaichat.AppendJSONString(append(w.buf, `{"name":`...), oaichat.OutputToolName)
	if out.description != "" {
		w.buf = oaichat.AppendJSONString(append(w.buf, `,"description":`...), out.description)
	}
	w.buf = append(append(append(w.buf, `,"input_schema":`...), out.schema...), '}')
	return n + 1
}

// requestOutputChoice is the tool choice beside the output tool: forced
// when there is no client tool to call, else any tool unless the client
// named one.
func requestOutputChoice(choice oaichat.ToolChoice, force bool) oaichat.ToolChoice {
	switch {
	case force:
		return oaichat.ToolChoice{Kind: oaichat.ToolChoiceNamed, Name: oaichat.OutputToolName}
	case choice.Kind != oaichat.ToolChoiceNamed:
		return oaichat.ToolChoice{Kind: oaichat.ToolChoiceAny}
	}
	return choice
}

func (w *requestWriter) toolChoice(choice oaichat.ToolChoice) {
	switch choice.Kind {
	case oaichat.ToolChoiceAuto:
		w.buf = append(w.buf, `,"tool_choice":{"type":"auto"}`...)
	case oaichat.ToolChoiceAny:
		w.buf = append(w.buf, `,"tool_choice":{"type":"any"}`...)
	case oaichat.ToolChoiceNamed:
		w.buf = oaichat.AppendJSONString(append(w.buf, `,"tool_choice":{"type":"tool","name":`...), choice.Name)
		w.buf = append(w.buf, '}')
	case oaichat.ToolChoiceNone:
		// Only with a tool history: without one no tools are sent.
		w.buf = append(w.buf, `,"tool_choice":{"type":"none"}`...)
	}
}

func (w *requestWriter) clientTools(tools []oaichat.Tool) (int, error) {
	for i := range tools {
		t := &tools[i]
		if t.Type != "function" {
			return 0, requestError(fmt.Sprintf("tool type %q is not supported", t.Type))
		}
		schema := []byte(t.Function.Parameters)
		if len(schema) == 0 || string(schema) == string(requestJSONNull) {
			schema = []byte(`{"type":"object","properties":{}}`)
		} else if !utf8.Valid(schema) {
			// The decoder copies a raw message without checking UTF-8.
			return 0, requestError(fmt.Sprintf("tools[%d].function.parameters is not valid UTF-8", i))
		}
		if i > 0 {
			w.buf = append(w.buf, ',')
		}
		w.buf = oaichat.AppendJSONString(append(w.buf, `{"name":`...), t.Function.Name)
		if t.Function.Description != "" {
			w.buf = oaichat.AppendJSONString(append(w.buf, `,"description":`...), t.Function.Description)
		}
		w.buf = append(append(w.buf, `,"input_schema":`...), schema...)
		if t.CacheControl != nil && !w.dropCache {
			ttl, err := t.CacheControl.CheckedTTL()
			if err != nil {
				return 0, err
			}
			w.buf = appendRequestCacheControl(w.buf, ttl)
		}
		w.buf = append(w.buf, '}')
	}
	return len(tools), nil
}

// historyTools writes one tool per name the assistant turns call, in
// first-use order, and returns the count. skipOutput leaves out the
// output tool's name, which is added after.
func (w *requestWriter) historyTools(msgs []oaichat.Message, skipOutput bool) int {
	var names []string
	for i := range msgs {
		for j := range msgs[i].ToolCalls {
			name := msgs[i].ToolCalls[j].Function.Name
			if name == "" || skipOutput && name == oaichat.OutputToolName || slices.Contains(names, name) {
				continue
			}
			if len(names) > 0 {
				w.buf = append(w.buf, ',')
			}
			names = append(names, name)
			w.buf = oaichat.AppendJSONString(append(w.buf, `{"name":`...), name)
			w.buf = append(w.buf, `,"input_schema":{"type":"object"}}`...)
		}
	}
	return len(names)
}

// requestReasoning maps reasoning_effort and the thinking object.
func requestReasoning(req *oaichat.Request, opts *RequestOptions) (oaichat.ClaudeThinking, error) {
	if req.ReasoningEffort == nil && req.Thinking == nil {
		return oaichat.ClaudeThinking{}, nil
	}
	if req.ReasoningEffort != nil {
		if err := oaichat.CheckEffort(*req.ReasoningEffort, req.Thinking != nil); err != nil {
			return oaichat.ClaudeThinking{}, err
		}
	}
	return req.ClaudeReasoning(opts.Adaptive, opts.ThinkingBudgets)
}

func (w *requestWriter) outputConfig(effort string, schema []byte) {
	if effort == "" && schema == nil {
		return
	}
	w.buf = append(w.buf, `,"output_config":{`...)
	if effort != "" {
		w.buf = oaichat.AppendJSONString(append(w.buf, `"effort":`...), effort)
		if schema != nil {
			w.buf = append(w.buf, ',')
		}
	}
	if schema != nil {
		w.buf = append(append(append(w.buf, `"format":{"type":"json_schema","schema":`...), schema...), '}')
	}
	w.buf = append(w.buf, '}')
}

// requestError is a 400 with no provider prefix; the caller adds its own.
func requestError(msg string) error {
	return &provider.ProviderError{StatusCode: http.StatusBadRequest, Message: msg}
}
