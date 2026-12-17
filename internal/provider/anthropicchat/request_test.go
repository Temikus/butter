package anthropicchat

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/oaichat"
)

const testVersion = "vertex-2023-10-16"

// requestAlias is the alias part of a testdata/request-*.json fixture.
type requestAlias struct {
	ID               string   `json:"id"`
	DropParams       []string `json:"drop_params"`
	StructuredOutput string   `json:"structured_output"`
}

// options resolves an alias the way a provider does at startup: the
// version rules on the ID, with structured_output overriding the path.
func (a requestAlias) options() *RequestOptions {
	return &RequestOptions{
		Version:          testVersion,
		DropParams:       a.DropParams,
		OutputTool:       a.StructuredOutput == "tool" || a.StructuredOutput == "" && !oaichat.ClaudeAtLeast(a.ID, 4, 5),
		Adaptive:         oaichat.ClaudeAtLeast(a.ID, 4, 6),
		DefaultMaxTokens: oaichat.ClaudeMaxOutput(a.ID),
	}
}

func testOptions(id string, drop ...string) *RequestOptions {
	return requestAlias{ID: id, DropParams: drop}.options()
}

const (
	adaptiveID = "claude-sonnet-4-6"
	budgetID   = "claude-haiku-4-5@20251001"
)

// TestBuildRequestFixtures: each fixture has the OpenAI input of the
// Bedrock fixture with the same name. The expected bodies are written by
// hand from the Messages API shapes on Anthropic's pages for Claude on
// Vertex AI, tool use, extended thinking, prompt caching and structured
// outputs.
func TestBuildRequestFixtures(t *testing.T) {
	files, err := filepath.Glob("testdata/request-*.json")
	if err != nil || len(files) == 0 {
		t.Fatalf("no fixtures: %v", err)
	}
	for _, file := range files {
		t.Run(strings.TrimSuffix(filepath.Base(file), ".json"), func(t *testing.T) {
			raw, err := os.ReadFile(file)
			if err != nil {
				t.Fatal(err)
			}
			var f struct {
				Alias        requestAlias    `json:"alias"`
				OpenAI       json.RawMessage `json:"openai"`
				Stream       bool            `json:"stream"`
				IncludeUsage bool            `json:"include_usage"`
				Messages     json.RawMessage `json:"messages"`
			}
			if err := json.Unmarshal(raw, &f); err != nil {
				t.Fatalf("fixture: %v", err)
			}
			out, includeUsage, err := BuildRequest(f.OpenAI, f.Alias.options(), f.Stream)
			if err != nil {
				t.Fatalf("BuildRequest: %v", err)
			}
			if includeUsage != f.IncludeUsage {
				t.Errorf("includeUsage = %v, want %v", includeUsage, f.IncludeUsage)
			}
			assertJSONEqual(t, out, f.Messages)
		})
	}
}

func assertJSONEqual(t *testing.T, got, want []byte) {
	t.Helper()
	if !json.Valid(got) {
		t.Fatalf("not valid JSON: %s", got)
	}
	g, w := decodeJSON(t, got), decodeJSON(t, want)
	if !reflect.DeepEqual(g, w) {
		var gi, wi bytes.Buffer
		_ = json.Indent(&gi, got, "", "  ")
		_ = json.Indent(&wi, want, "", "  ")
		t.Errorf("body mismatch\ngot:\n%s\nwant:\n%s", gi.String(), wi.String())
	}
}

func decodeJSON(t *testing.T, b []byte) any {
	t.Helper()
	d := json.NewDecoder(bytes.NewReader(b))
	d.UseNumber()
	var v any
	if err := d.Decode(&v); err != nil {
		t.Fatalf("%v: %s", err, b)
	}
	return v
}

func body(extra string) []byte {
	b := `{"model":"m","messages":[{"role":"user","content":"hi"}]`
	if extra != "" {
		b += "," + extra
	}
	return []byte(b + "}")
}

// build translates in for opts and returns the body decoded.
func build(t *testing.T, in []byte, opts *RequestOptions) map[string]any {
	t.Helper()
	out, _, err := BuildRequest(in, opts, false)
	if err != nil {
		t.Fatalf("BuildRequest: %v", err)
	}
	if !json.Valid(out) {
		t.Fatalf("not valid JSON: %s", out)
	}
	return decodeJSON(t, out).(map[string]any)
}

func assertBadRequest(t *testing.T, err error, want string) {
	t.Helper()
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadRequest {
		t.Fatalf("err = %v, want 400 ProviderError", err)
	}
	if !strings.Contains(pe.Message, want) {
		t.Errorf("message %q does not contain %q", pe.Message, want)
	}
}

// TestBuildRequestErrors holds a twin of each 400 in Bedrock's
// converse_request_test.go that is not about another model family, so
// failover between the two refuses the same requests.
func TestBuildRequestErrors(t *testing.T) {
	const tool = `"tools":[{"type":"function","function":{"name":"f"}}]`
	cases := []struct {
		name string
		id   string
		body string
		want string // substring of the 400 message
	}{
		{"invalid JSON", adaptiveID, `{"model":`, "invalid request body"},
		{"not an object", adaptiveID, `[1]`, "invalid request body"},
		{"no messages", adaptiveID, `{"model":"m","messages":[]}`, "messages"},
		{"unknown role", adaptiveID, `{"messages":[{"role":"function","content":"x"}]}`, `role "function"`},
		{"remote image", adaptiveID, `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}`, "remote image"},
		{"image type", adaptiveID, `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/bmp;base64,AAAA"}}]}]}`, "image/bmp"},
		{"image not base64", adaptiveID, `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png,AAAA"}}]}]}`, "base64"},
		{"image bad base64", adaptiveID, `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,***"}}]}]}`, "image data is not valid base64"},
		{"image no padding", adaptiveID, `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}}]}]}`, "image data is not valid base64"},
		{"image no image_url", adaptiveID, `{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}`, "image_url part has no image_url"},
		{"image in system", adaptiveID, `{"messages":[{"role":"system","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]},{"role":"user","content":"x"}]}`, "image_url"},
		{"image in assistant", adaptiveID, `{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":[{"type":"image_url"}]}]}`, "assistant message"},
		{"image in tool", adaptiveID, `{"messages":[{"role":"user","content":"x"},{"role":"tool","tool_call_id":"c","content":[{"type":"image_url"}]}]}`, "tool message"},
		{"unknown part", adaptiveID, `{"messages":[{"role":"user","content":[{"type":"input_audio"}]}]}`, `"input_audio"`},
		{"content number", adaptiveID, `{"messages":[{"role":"user","content":5}]}`, "content"},
		{"tool message no id", adaptiveID, `{"messages":[{"role":"user","content":"x"},{"role":"tool","content":"y"}]}`, "tool_call_id"},
		{"tool args not JSON", adaptiveID, `{"messages":[{"role":"user","content":"x"},{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{"}}]}]}`, "arguments"},
		{"thinking block type", adaptiveID, `{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y","thinking_blocks":[{"type":"other"}]}]}`, `"other"`},
		{"redacted bad base64", adaptiveID, `{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y","thinking_blocks":[{"type":"redacted_thinking","data":"***"}]}]}`, "base64"},
		{"n 2", adaptiveID, string(body(`"n":2`)), `"n"`},
		{"logprobs", adaptiveID, string(body(`"logprobs":true`)), `"logprobs"`},
		{"seed", adaptiveID, string(body(`"seed":7`)), `"seed"`},
		{"unknown param", adaptiveID, string(body(`"frequency_penalty":0.5`)), `"frequency_penalty"`},
		{"parallel_tool_calls false", adaptiveID, string(body(`"parallel_tool_calls":false`)), `"parallel_tool_calls"`},
		{"presence_penalty", adaptiveID, string(body(`"presence_penalty":-1`)), `"presence_penalty"`},
		{"presence_penalty string", adaptiveID, string(body(`"presence_penalty":"0"`)), `"presence_penalty"`},
		{"max_tokens overflow", adaptiveID, string(body(`"max_tokens":3000000000`)), "max_tokens"},
		{"max_tokens negative", adaptiveID, string(body(`"max_completion_tokens":-1`)), "max_completion_tokens"},
		{"stop type", adaptiveID, string(body(`"stop":5`)), "stop"},
		{"response_format type", adaptiveID, string(body(`"response_format":{"type":"yaml"}`)), `"yaml"`},
		{"json_schema no schema", adaptiveID, string(body(`"response_format":{"type":"json_schema","json_schema":{"name":"x"}}`)), "schema"},
		{"native schema not object", adaptiveID, string(body(`"response_format":{"type":"json_schema","json_schema":{"schema":[1]}}`)), "schema"},
		{"tool path schema array", "claude-sonnet-4@20250514", string(body(`"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"array"}}}`)), "schema"},
		{"tool path schema no type", "claude-sonnet-4@20250514", string(body(`"response_format":{"type":"json_schema","json_schema":{"schema":{"properties":{}}}}`)), "schema"},
		{"tool path schema string", "claude-sonnet-4@20250514", string(body(`"response_format":{"type":"json_schema","json_schema":{"schema":"x"}}`)), "schema"},
		{"tool type", adaptiveID, string(body(`"tools":[{"type":"web_search"}]`)), `"web_search"`},
		{"reserved tool name", adaptiveID, string(body(`"tools":[{"type":"function","function":{"name":"` + oaichat.OutputToolName + `"}}]`)), oaichat.OutputToolName},
		{"tool_choice value", adaptiveID, string(body(tool + `,"tool_choice":"sometimes"`)), "tool_choice"},
		{"tool_choice no name", adaptiveID, string(body(tool + `,"tool_choice":{"type":"function"}`)), "tool_choice"},
		{"cache type", adaptiveID, `{"messages":[{"role":"user","content":"x","cache_control":{"type":"persistent"}}]}`, "cache_control"},
		{"cache ttl", adaptiveID, `{"messages":[{"role":"user","content":"x","cache_control":{"type":"ephemeral","ttl":"2h"}}]}`, "ttl"},
		{"cache on a part with no block", adaptiveID, `{"messages":[{"role":"user","content":[{"type":"text","text":"","cache_control":{"type":"persistent"}}]}]}`, "cache_control"},
		{"tool cache ttl", adaptiveID, string(body(`"tools":[{"type":"function","function":{"name":"f"},"cache_control":{"type":"ephemeral","ttl":"1d"}}]`)), "ttl"},
		{"effort value", adaptiveID, string(body(`"reasoning_effort":"extreme"`)), `"extreme"`},
		{"thinking not object", adaptiveID, string(body(`"thinking":"on"`)), "thinking"},
		{"thinking with none", adaptiveID, string(body(`"thinking":{"type":"enabled","budget_tokens":1024},"reasoning_effort":"none"`)), "reasoning_effort"},
		{"thinking with none old", budgetID, string(body(`"thinking":{"type":"enabled","budget_tokens":1024},"reasoning_effort":"none"`)), "reasoning_effort"},
		{"effort value old", budgetID, string(body(`"reasoning_effort":"extreme"`)), `"extreme"`},
		{"budget above max_tokens", budgetID, string(body(`"reasoning_effort":"low","max_tokens":1024`)), `max_tokens 1024 leaves no room for a thinking budget of 1024 or more (the reasoning_effort budget is 1024)`},
		{"budget above max_completion_tokens", budgetID, string(body(`"reasoning_effort":"high","max_completion_tokens":500`)), `max_completion_tokens 500`},
		{"tool parameters UTF-8", adaptiveID, `{"messages":[{"role":"user","content":"q"}],"tools":[{"type":"function","function":{"name":"f"}},` +
			`{"type":"function","function":{"name":"g","parameters":{"type":"object","description":"` + "\xff" + `"}}}]}`, "tools[1].function.parameters is not valid UTF-8"},
		{"output tool schema UTF-8", "claude-sonnet-4@20250514", `{"messages":[{"role":"user","content":"q"}],"response_format":{"type":"json_schema","json_schema":{"name":"o",` +
			`"schema":{"type":"object","description":"` + "\xff" + `"}}}}`, "response_format.json_schema.schema is not valid UTF-8"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, _, err := BuildRequest([]byte(tc.body), testOptions(tc.id), false)
			assertBadRequest(t, err, tc.want)
		})
	}
}

// TestParameterClasses: ignored parameters, nulls and drop_params send
// nothing beyond the message and the default max_tokens.
func TestParameterClasses(t *testing.T) {
	cases := []struct {
		name  string
		drop  []string
		extra string
	}{
		{name: "ignored", extra: `"user":"u","metadata":{"a":"b"},"store":true,"n":1,"provider":"vertex","stream":false,"logprobs":false`},
		{name: "no-op defaults", extra: `"parallel_tool_calls":true,"frequency_penalty":0,"presence_penalty":0.0`},
		{name: "nulls are absent", extra: `"seed":null,"tools":null,"tool_choice":null,"response_format":null,"stop":null,"thinking":null,"reasoning_effort":null,"n":null,"temperature":null`},
		{name: "json_object accepted", extra: `"response_format":{"type":"json_object"}`},
		{name: "text format", extra: `"response_format":{"type":"text"}`},
		{name: "drop seed", drop: []string{"seed"}, extra: `"seed":7`},
		{name: "drop unknown", drop: []string{"frequency_penalty", "parallel_tool_calls"}, extra: `"frequency_penalty":1,"parallel_tool_calls":false`},
		{name: "drop response_format", drop: []string{"response_format"}, extra: `"response_format":{"type":"json_schema","json_schema":{"schema":{}}}`},
		{name: "drop reasoning_effort", drop: []string{"reasoning_effort"}, extra: `"reasoning_effort":"high"`},
		{name: "drop tools", drop: []string{"tools"}, extra: `"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required"`},
		{name: "tool_choice none without history", extra: `"tools":[{"type":"web_search"}],"tool_choice":"none"`},
	}
	want := `{"anthropic_version":"vertex-2023-10-16","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"max_tokens":128000}`
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			out, _, err := BuildRequest(body(tc.extra), testOptions(adaptiveID, tc.drop...), false)
			if err != nil {
				t.Fatal(err)
			}
			if string(out) != want {
				t.Errorf("body = %s\nwant   %s", out, want)
			}
		})
	}
}

func TestModelAndStream(t *testing.T) {
	opts := testOptions(adaptiveID)
	opts.Model = "claude-sonnet-4-6"
	out, _, err := BuildRequest(body(""), opts, true)
	if err != nil {
		t.Fatal(err)
	}
	want := `{"anthropic_version":"vertex-2023-10-16","model":"claude-sonnet-4-6","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"max_tokens":128000,"stream":true}`
	if string(out) != want {
		t.Errorf("body = %s\nwant   %s", out, want)
	}
}

// TestMaxTokens covers "max_tokens when the client sends none": a client
// value is sent unchanged, else the alias default, raised to fit a
// thinking budget.
func TestMaxTokens(t *testing.T) {
	cases := []struct {
		name  string
		id    string
		def   int32 // DefaultMaxTokens; 0 means the model's maximum
		extra string
		want  json.Number
	}{
		{name: "default is the model maximum", id: adaptiveID, want: "128000"},
		{name: "default for budget-form Claude", id: budgetID, want: "64000"},
		{name: "alias default", id: adaptiveID, def: 1000, want: "1000"},
		{name: "client value wins over the default", id: adaptiveID, def: 1000, extra: `"max_tokens":50`, want: "50"},
		{name: "client value above the model limit is sent", id: budgetID, extra: `"max_tokens":200000`, want: "200000"},
		{name: "max_completion_tokens wins", id: adaptiveID, extra: `"max_tokens":10,"max_completion_tokens":20`, want: "20"},
		{name: "max_completion_tokens wins in either order", id: adaptiveID, extra: `"max_completion_tokens":20,"max_tokens":10`, want: "20"},
		{name: "zero is passed on", id: adaptiveID, extra: `"max_tokens":0`, want: "0"},
		{name: "budget above the default", id: budgetID, def: 2000, extra: `"reasoning_effort":"high"`, want: "8192"},
		{name: "budget below the default", id: budgetID, extra: `"reasoning_effort":"high"`, want: "64000"},
		{name: "client budget above the default", id: budgetID, def: 2000, extra: `"thinking":{"type":"enabled","budget_tokens":30000}`, want: "34096"},
		{name: "client budget, client max", id: budgetID, extra: `"thinking":{"type":"enabled","budget_tokens":30000},"max_tokens":40000`, want: "40000"},
		{name: "adaptive drops a client budget", id: adaptiveID, def: 2000, extra: `"thinking":{"type":"enabled","budget_tokens":30000}`, want: "2000"},
		{name: "budget fitted under a client max", id: budgetID, extra: `"reasoning_effort":"high","max_tokens":3000`, want: "3000"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opts := testOptions(tc.id)
			if tc.def != 0 {
				opts.DefaultMaxTokens = tc.def
			}
			if got := build(t, body(tc.extra), opts)["max_tokens"]; got != tc.want {
				t.Errorf("max_tokens = %v, want %v", got, tc.want)
			}
		})
	}
}

// TestReasoning walks the reasoning table on both forms of Claude.
func TestReasoning(t *testing.T) {
	const adaptive = `{"type":"adaptive","display":"summarized"}`
	cases := []struct {
		id, extra        string
		thinking, output string // thinking and output_config objects; "" means none
	}{
		{adaptiveID, `"reasoning_effort":"low"`, adaptive, `{"effort":"low"}`},
		{adaptiveID, `"reasoning_effort":"minimal"`, adaptive, `{"effort":"low"}`},
		{adaptiveID, `"reasoning_effort":"max"`, adaptive, `{"effort":"max"}`},
		{adaptiveID, `"reasoning_effort":"none"`, `{"type":"disabled"}`, ""},
		{adaptiveID, `"thinking":{"type":"adaptive"}`, `{"type":"adaptive"}`, ""},
		{adaptiveID, `"thinking":{"type":"enabled","budget_tokens":2048,"display":"omitted"}`, `{"type":"adaptive","display":"omitted"}`, ""},
		{budgetID, `"reasoning_effort":"medium"`, `{"type":"enabled","budget_tokens":2048}`, ""},
		{budgetID, `"reasoning_effort":"none"`, "", ""},
		{budgetID, `"reasoning_effort":"high","thinking":{"type":"enabled","budget_tokens":2000}`, `{"type":"enabled","budget_tokens":2000}`, ""},
	}
	for _, tc := range cases {
		t.Run(tc.id+"/"+tc.extra, func(t *testing.T) {
			got := build(t, body(tc.extra), testOptions(tc.id))
			for key, want := range map[string]string{"thinking": tc.thinking, "output_config": tc.output} {
				v, ok := got[key]
				if want == "" {
					if ok {
						t.Errorf("%s = %v, want none", key, v)
					}
					continue
				}
				if !reflect.DeepEqual(v, decodeJSON(t, []byte(want))) {
					t.Errorf("%s = %v, want %s", key, v, want)
				}
			}
		})
	}
	// Configured budgets reach budget-form Claude.
	budgets, err := oaichat.BuildThinkingBudgets(map[string]int{"medium": 3000})
	if err != nil {
		t.Fatal(err)
	}
	opts := testOptions(budgetID)
	opts.ThinkingBudgets = budgets
	if got := build(t, body(`"reasoning_effort":"medium"`), opts)["thinking"]; !reflect.DeepEqual(got, decodeJSON(t, []byte(`{"type":"enabled","budget_tokens":3000}`))) {
		t.Errorf("thinking = %v", got)
	}
}

// TestToolChoice: auto / required / named / none, and forced_tool_choice.
func TestToolChoice(t *testing.T) {
	const tools = `"tools":[{"type":"function","function":{"name":"f"}}]`
	const history = `{"messages":[{"role":"user","content":"q"},` +
		`{"role":"assistant","tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":"{}"}}]},` +
		`{"role":"tool","tool_call_id":"1","content":"a"}],`
	cases := []struct {
		name       string
		in         []byte
		forcedAuto bool
		choice     string // "" means no tool_choice
		tools      int    // tools sent
	}{
		{name: "absent", in: body(tools), tools: 1},
		{name: "auto", in: body(tools + `,"tool_choice":"auto"`), choice: `{"type":"auto"}`, tools: 1},
		{name: "required", in: body(tools + `,"tool_choice":"required"`), choice: `{"type":"any"}`, tools: 1},
		{name: "named", in: body(tools + `,"tool_choice":{"type":"function","function":{"name":"f"}}`), choice: `{"type":"tool","name":"f"}`, tools: 1},
		{name: "none sends no tools", in: body(tools + `,"tool_choice":"none"`)},
		{name: "none with history", in: []byte(history + tools + `,"tool_choice":"none"}`), choice: `{"type":"none"}`, tools: 1},
		{name: "forced auto: required", in: body(tools + `,"tool_choice":"required"`), forcedAuto: true, choice: `{"type":"auto"}`, tools: 1},
		{name: "forced auto: named", in: body(tools + `,"tool_choice":{"type":"function","function":{"name":"f"}}`), forcedAuto: true, choice: `{"type":"auto"}`, tools: 1},
		{name: "tool results only name no tool", in: []byte(`{"messages":[{"role":"user","content":"q"},{"role":"tool","tool_call_id":"1","content":"a"}]}`)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opts := testOptions(adaptiveID)
			opts.ForcedAuto = tc.forcedAuto
			got := build(t, tc.in, opts)
			if n, _ := got["tools"].([]any); len(n) != tc.tools {
				t.Errorf("tools = %v, want %d", got["tools"], tc.tools)
			}
			if tc.choice == "" {
				if v, ok := got["tool_choice"]; ok {
					t.Errorf("tool_choice = %v, want none", v)
				}
				return
			}
			if !reflect.DeepEqual(got["tool_choice"], decodeJSON(t, []byte(tc.choice))) {
				t.Errorf("tool_choice = %v, want %s", got["tool_choice"], tc.choice)
			}
		})
	}
}

// TestStructuredOutputTool walks the output tool's tool choice, as Bedrock's
// TestStructuredOutputFallback does.
func TestStructuredOutputTool(t *testing.T) {
	const format = `"response_format":{"type":"json_schema","json_schema":{"name":"colour","description":"A colour",` +
		`"schema":{"type":"object","properties":{"name":{"type":"string"}}}}}`
	const clientTools = `,"tools":[{"type":"function","function":{"name":"f"}}]`
	output := `{"type":"tool","name":"` + oaichat.OutputToolName + `"}`
	history := []byte(`{"messages":[{"role":"user","content":"q"},` +
		`{"role":"assistant","tool_calls":[{"id":"1","type":"function","function":{"name":"g","arguments":"{}"}}]},` +
		`{"role":"tool","tool_call_id":"1","content":"a"}],` + format + `}`)
	cases := []struct {
		name   string
		in     []byte
		tools  []string
		choice string
	}{
		{"no client tools", body(format), []string{oaichat.OutputToolName}, output},
		{"client tools, choice absent", body(format + clientTools), []string{"f", oaichat.OutputToolName}, `{"type":"any"}`},
		{"client tools, auto", body(format + clientTools + `,"tool_choice":"auto"`), []string{"f", oaichat.OutputToolName}, `{"type":"any"}`},
		{"named function kept", body(format + clientTools + `,"tool_choice":{"type":"function","function":{"name":"f"}}`), []string{"f", oaichat.OutputToolName}, `{"type":"tool","name":"f"}`},
		{"client tools, none", body(format + clientTools + `,"tool_choice":"none"`), []string{oaichat.OutputToolName}, output},
		{"history names first", history, []string{"g", oaichat.OutputToolName}, output},
	}
	opts := requestAlias{ID: adaptiveID, StructuredOutput: "tool"}.options()
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := build(t, tc.in, opts)
			var names []string
			for _, tool := range got["tools"].([]any) {
				names = append(names, tool.(map[string]any)["name"].(string))
			}
			if !reflect.DeepEqual(names, tc.tools) {
				t.Errorf("tools = %v, want %v", names, tc.tools)
			}
			if !reflect.DeepEqual(got["tool_choice"], decodeJSON(t, []byte(tc.choice))) {
				t.Errorf("tool_choice = %v, want %s", got["tool_choice"], tc.choice)
			}
			if _, ok := got["output_config"]; ok {
				t.Error("output_config sent on the tool path")
			}
		})
	}
}

// TestRawBytesKept: tool schemas, call arguments and the output tool's
// schema reach the body as the client sent them, key order and large
// integers included.
func TestRawBytesKept(t *testing.T) {
	const schema = `{"type":"object","required":["z"],"properties":{"z":{"type":"string"},"a":{"type":"number"}}}`
	const args = `{"z":"x","a":1.50,"big":12345678901234567890}`
	in := []byte(`{"messages":[{"role":"user","content":"q"},` +
		`{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":` + quote(args) + `}}]},` +
		`{"role":"tool","tool_call_id":"c","content":"r"}],` +
		`"tools":[{"type":"function","function":{"name":"f","parameters":` + schema + `}}],` +
		`"response_format":{"type":"json_schema","json_schema":{"schema":` + schema + `}}}`)
	opts := requestAlias{ID: adaptiveID, StructuredOutput: "tool"}.options()
	out, _, err := BuildRequest(in, opts, false)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"input_schema":` + schema + `}`, `"input":` + args} {
		if !bytes.Contains(out, []byte(want)) {
			t.Errorf("body lacks %s:\n%s", want, out)
		}
	}
	if n := bytes.Count(out, []byte(schema)); n != 2 {
		t.Errorf("schema appears %d times, want 2 (client tool and output tool):\n%s", n, out)
	}
}

func quote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

// TestBase64LineBreaks: base64 that decodes with CR or LF in it is
// accepted, as Bedrock's decode accepts it, and sent without them.
func TestBase64LineBreaks(t *testing.T) {
	in := []byte(`{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpg;base64,/9j/\r\n4A=="}}]},` +
		`{"role":"assistant","content":"y","thinking_blocks":[{"type":"redacted_thinking","data":"ZW5j\ncnlwdGVk"}]}]}`)
	out, _, err := BuildRequest(in, testOptions(adaptiveID), false)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"media_type":"image/jpeg","data":"/9j/4A=="`, `"data":"ZW5jcnlwdGVk"`} {
		if !bytes.Contains(out, []byte(want)) {
			t.Errorf("body lacks %s:\n%s", want, out)
		}
	}
}

// cacheMarkers lists where the body carries cache_control, as system[i],
// messages[i].content[j] or tools[i], with "/ttl" when one is set.
func cacheMarkers(t *testing.T, got map[string]any) []string {
	t.Helper()
	var out []string
	add := func(where string, block any) {
		cc, ok := block.(map[string]any)["cache_control"].(map[string]any)
		if !ok {
			return
		}
		if ttl, ok := cc["ttl"].(string); ok {
			where += "/" + ttl
		}
		out = append(out, where)
	}
	sys, _ := got["system"].([]any)
	for i, b := range sys {
		add("system["+itoa(i)+"]", b)
	}
	msgs, _ := got["messages"].([]any)
	for i, m := range msgs {
		for j, b := range m.(map[string]any)["content"].([]any) {
			add("messages["+itoa(i)+"].content["+itoa(j)+"]", b)
		}
	}
	tools, _ := got["tools"].([]any)
	for i, b := range tools {
		add("tools["+itoa(i)+"]", b)
	}
	return out
}

// itoa covers the single-digit indexes these tests use.
func itoa(i int) string { return string(rune('0' + i)) }

func idx(i int) *int { return &i }

// TestCacheMarkers: a Converse cache point after block N is cache_control
// on block N. Cases follow Bedrock's TestCacheInjectionPoints.
func TestCacheMarkers(t *testing.T) {
	const conv = `{"role":"system","content":"s1"},` + // 0
		`{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},{"type":"text","text":""}]},` + // 1
		`{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]},` + // 2
		`{"role":"tool","tool_call_id":"c","content":"r"},` + // 3
		`{"role":"system","content":"s2"},` + // 4
		`{"role":"user","content":"q"}` // 5
	const tools = `,"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"g"}}]`
	in := func(msgs, extra string) []byte { return []byte(`{"messages":[` + msgs + `]` + extra + `}`) }
	sys := oaichat.InjectionPoint{Location: "message", Role: "system"}
	last := oaichat.InjectionPoint{Location: "message", Index: idx(-1)}
	toolPoint := oaichat.InjectionPoint{Location: "tool_config"}
	cases := []struct {
		name   string
		drop   []string
		points []oaichat.InjectionPoint
		body   []byte
		want   []string
	}{
		{name: "no points", body: in(conv, tools)},
		{name: "role system, every match", points: []oaichat.InjectionPoint{sys}, body: in(conv, tools), want: []string{"system[0]", "system[1]"}},
		// The user turn holds messages 3 and 5: the tool result, then "q".
		{name: "index -1", points: []oaichat.InjectionPoint{last}, body: in(conv, tools), want: []string{"messages[2].content[1]"}},
		{name: "array content: last image or non-empty text part", points: []oaichat.InjectionPoint{{Location: "message", Index: idx(1)}}, body: in(conv, ""),
			want: []string{"messages[0].content[1]"}},
		{name: "tool message", points: []oaichat.InjectionPoint{{Location: "message", Role: "tool"}}, body: in(conv, ""), want: []string{"messages[2].content[0]"}},
		{name: "tool_config", points: []oaichat.InjectionPoint{toolPoint}, body: in(conv, tools), want: []string{"tools[1]"}},
		{name: "control ttl", points: []oaichat.InjectionPoint{{Location: "message", Index: idx(-1), Control: &oaichat.CacheControl{Type: "ephemeral", TTL: "1h"}}}, body: in(conv, ""),
			want: []string{"messages[2].content[1]/1h"}},
		{name: "client marker wins", points: []oaichat.InjectionPoint{last},
			body: in(`{"role":"user","content":"q","cache_control":{"type":"ephemeral","ttl":"5m"}}`, ""), want: []string{"messages[0].content[0]/5m"}},
		{name: "drop_params cache_control, then injection", drop: []string{"cache_control"}, points: []oaichat.InjectionPoint{last},
			body: in(`{"role":"system","content":"s","cache_control":{"type":"persistent"}},{"role":"user","content":"q","cache_control":{"type":"ephemeral"}}`,
				`,"tools":[{"type":"function","function":{"name":"f"},"cache_control":{"type":"ephemeral"}}]`),
			want: []string{"messages[0].content[0]"}},
		{name: "drop_params cache_control alone", drop: []string{"cache_control"},
			body: in(`{"role":"system","content":"s","cache_control":{"type":"persistent"}},{"role":"user","content":"q","cache_control":{"type":"ephemeral"}}`,
				`,"tools":[{"type":"function","function":{"name":"f"},"cache_control":{"type":"ephemeral"}}]`)},
		// A part that sends no block marks the block before it, in its turn.
		{name: "marker on an empty part", body: in(`{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"","cache_control":{"type":"ephemeral"}}]}`, ""),
			want: []string{"messages[0].content[0]"}},
		{name: "marker with no block in its turn is dropped",
			body: in(`{"role":"user","content":"a"},{"role":"assistant","content":"","cache_control":{"type":"ephemeral"}},{"role":"user","content":"b"}`, "")},
		{name: "part and message marker on one block: the first wins",
			body: in(`{"role":"user","content":[{"type":"text","text":"a","cache_control":{"type":"ephemeral","ttl":"1h"}}],"cache_control":{"type":"ephemeral"}}`, ""),
			want: []string{"messages[0].content[0]/1h"}},
		{name: "assistant part marker before its tool calls",
			body: in(`{"role":"user","content":"q"},{"role":"assistant","content":[{"type":"text","text":"t","cache_control":{"type":"ephemeral"}}],"tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]}`, ""),
			want: []string{"messages[1].content[0]"}},
		{name: "tool message: the last part marker counts",
			body: in(`{"role":"user","content":"q"},{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]},`+
				`{"role":"tool","tool_call_id":"c","content":[{"type":"text","text":"a","cache_control":{"type":"ephemeral","ttl":"5m"}},{"type":"text","text":"b"}],"cache_control":{"type":"ephemeral","ttl":"1h"}}`, ""),
			want: []string{"messages[2].content[0]/5m"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opts := testOptions(adaptiveID, tc.drop...)
			if tc.points != nil {
				pts, err := oaichat.BuildPoints(requestCacheRules, tc.points, func(msg string) { t.Errorf("warning: %s", msg) })
				if err != nil {
					t.Fatal(err)
				}
				opts.InjectionPoints = pts
			}
			if got := cacheMarkers(t, build(t, tc.body, opts)); !reflect.DeepEqual(got, tc.want) {
				t.Errorf("cache markers = %v, want %v", got, tc.want)
			}
		})
	}
}

// TestRequestInjectionPoints: with request_injection_points, the body's
// points replace the alias's for that request.
func TestRequestInjectionPoints(t *testing.T) {
	const conv = `"messages":[{"role":"system","content":"s"},{"role":"user","content":"q"}],"tools":[{"type":"function","function":{"name":"f"}}]`
	in := func(points string) []byte {
		if points == "" {
			return []byte(`{` + conv + `}`)
		}
		return []byte(`{` + conv + `,"cache_control_injection_points":` + points + `}`)
	}
	alias, err := oaichat.BuildPoints(requestCacheRules, []oaichat.InjectionPoint{{Location: "message", Role: "system"}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name          string
		requestPoints bool
		points        string
		want          []string
		err           string
	}{
		{name: "no body points: alias points", requestPoints: true, want: []string{"system[0]"}},
		{name: "body replaces, not merges", requestPoints: true, points: `[{"location":"message","index":-1,"control":{"type":"ephemeral","ttl":"1h"}}]`,
			want: []string{"messages[0].content[0]/1h"}},
		{name: "empty body list clears", requestPoints: true, points: `[]`},
		{name: "null is absent", requestPoints: true, points: `null`, want: []string{"system[0]"}},
		{name: "role and tool_config", requestPoints: true, points: `[{"location":"tool_config"},{"location":"message","role":"user"}]`,
			want: []string{"messages[0].content[0]", "tools[0]"}},
		{name: "bad point", requestPoints: true, points: `[{"location":"tool_config"},{"location":"system"}]`, err: `cache_control_injection_points[1]: location "system"`},
		{name: "bad control", requestPoints: true, points: `[{"location":"message","role":"user","control":{"type":"persistent"}}]`, err: `control.type "persistent"`},
		{name: "index not an integer", requestPoints: true, points: `[{"location":"message","index":1.5}]`, err: `cache_control_injection_points`},
		{name: "off: the field is unsupported", points: `[]`, err: `"cache_control_injection_points" is not supported`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opts := testOptions(adaptiveID)
			opts.InjectionPoints, opts.RequestPoints = alias, tc.requestPoints
			out, _, err := BuildRequest(in(tc.points), opts, false)
			if tc.err != "" {
				assertBadRequest(t, err, tc.err)
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := cacheMarkers(t, decodeJSON(t, out).(map[string]any)); !reflect.DeepEqual(got, tc.want) {
				t.Errorf("cache markers = %v, want %v", got, tc.want)
			}
		})
	}
}

// TestBodyNotModified: the engine reuses the body across failover
// attempts, and options are shared by requests.
func TestBodyNotModified(t *testing.T) {
	in := append([]byte(nil), benchTools...)
	opts := testOptions(adaptiveID)
	pts, err := oaichat.BuildPoints(requestCacheRules, []oaichat.InjectionPoint{{Location: "message", Index: idx(-1)}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	opts.InjectionPoints = pts
	first, _, err := BuildRequest(in, opts, false)
	if err != nil {
		t.Fatal(err)
	}
	second, _, err := BuildRequest(in, opts, false)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(in, benchTools) || !bytes.Equal(first, second) {
		t.Error("the body or the shared options changed")
	}
}

func TestIncludeUsage(t *testing.T) {
	for extra, want := range map[string]bool{
		``: false,
		`"stream_options":{"include_usage":false}`: false,
		`"stream_options":{"include_usage":true}`:  true,
	} {
		_, got, err := BuildRequest(body(extra), testOptions(adaptiveID), true)
		if err != nil || got != want {
			t.Errorf("%s: includeUsage = %v, %v", extra, got, err)
		}
	}
}

// The benchmark bodies are Bedrock's BenchmarkBuildConverseRequest inputs.
var benchPlain = []byte(`{"model":"m","messages":[` +
	`{"role":"system","content":"You are a helpful assistant."},` +
	`{"role":"user","content":"Explain the difference between TCP and UDP in two sentences."}],` +
	`"max_tokens":512,"temperature":0.2,"stream":true,"stream_options":{"include_usage":true}}`)

var benchTools = []byte(`{"model":"m","messages":[` +
	`{"role":"system","content":[{"type":"text","text":"You are a helpful assistant with tools.","cache_control":{"type":"ephemeral"}}]},` +
	`{"role":"user","content":"What is the weather in Paris and the time in Tokyo?"},` +
	`{"role":"assistant","content":null,"tool_calls":[` +
	`{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"unit\":\"c\"}"}},` +
	`{"id":"call_2","type":"function","function":{"name":"get_time","arguments":"{\"tz\":\"Asia/Tokyo\"}"}}]},` +
	`{"role":"tool","tool_call_id":"call_1","content":"18C, cloudy"},` +
	`{"role":"tool","tool_call_id":"call_2","content":"14:00"},` +
	`{"role":"user","content":"Thanks. Anything else?","cache_control":{"type":"ephemeral"}}],` +
	`"tools":[` +
	`{"type":"function","function":{"name":"get_weather","description":"Current weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["c","f"]}},"required":["city"]}}},` +
	`{"type":"function","function":{"name":"get_time","description":"Local time","parameters":{"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]}},"cache_control":{"type":"ephemeral"}}],` +
	`"tool_choice":"auto","max_tokens":1024}`)

var benchToolsUnmarked = bytes.ReplaceAll(bytes.ReplaceAll(benchTools,
	[]byte(`,"cache_control":{"type":"ephemeral"}}`), []byte(`}`)),
	[]byte(`,"cache_control":{"type":"ephemeral"}`), nil)

var benchSchema = []byte(`{"model":"m","messages":[{"role":"user","content":"Extract the order."}],` +
	`"response_format":{"type":"json_schema","json_schema":{"name":"order","schema":{"type":"object","properties":{` +
	`"id":{"type":"string"},"customer":{"type":"object","properties":{"name":{"type":"string"},"email":{"type":"string"}},"required":["name"]},` +
	`"items":{"type":"array","items":{"type":"object","properties":{"sku":{"type":"string"},"qty":{"type":"integer"},"price":{"type":"number"}},"required":["sku","qty"]}},` +
	`"shipping":{"anyOf":[{"type":"object","properties":{"address":{"type":"string"}}},{"type":"null"}]}},` +
	`"required":["id","items"],"$defs":{"money":{"type":"object","properties":{"amount":{"type":"number"},"currency":{"type":"string"}}}}}}}}`)

// benchImage carries a 1 MiB base64 image.
var benchImage = []byte(`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"Describe it."},` +
	`{"type":"image_url","image_url":{"url":"data:image/png;base64,` + base64.StdEncoding.EncodeToString(make([]byte, 768<<10)) + `"}}]}]}`)

func TestBenchBodies(t *testing.T) {
	if bytes.Contains(benchToolsUnmarked, []byte("cache_control")) || !json.Valid(benchToolsUnmarked) {
		t.Fatalf("benchToolsUnmarked: %s", benchToolsUnmarked)
	}
	pts, err := oaichat.BuildPoints(requestCacheRules, benchThreePoints, nil)
	if err != nil {
		t.Fatal(err)
	}
	opts := testOptions(adaptiveID)
	opts.InjectionPoints = pts
	if got := cacheMarkers(t, build(t, benchToolsUnmarked, opts)); len(got) != 3 {
		t.Errorf("cache markers = %v, want 3", got)
	}
	for _, in := range [][]byte{benchPlain, benchTools, benchSchema, benchImage} {
		build(t, in, testOptions(adaptiveID))
	}
}

var benchThreePoints = []oaichat.InjectionPoint{
	{Location: "message", Role: "system"}, {Location: "message", Index: idx(-1)}, {Location: "tool_config"},
}

// BenchmarkBuildMessagesRequest runs Bedrock's BenchmarkBuildConverseRequest
// cases, plus a 1 MiB image.
func BenchmarkBuildMessagesRequest(b *testing.B) {
	three, err := oaichat.BuildPoints(requestCacheRules, benchThreePoints, nil)
	if err != nil {
		b.Fatal(err)
	}
	plain := testOptions(adaptiveID)
	requestPoints := testOptions(adaptiveID)
	requestPoints.RequestPoints = true
	threePoints := testOptions(adaptiveID)
	threePoints.InjectionPoints = three
	for _, bc := range []struct {
		name string
		in   []byte
		opts *RequestOptions
	}{
		{"plain", benchPlain, plain},
		{"tools-cache", benchTools, plain},
		{"nested-schema", benchSchema, plain},
		{"plain-request-points", benchPlain, requestPoints},
		{"tools-three-points", benchToolsUnmarked, threePoints},
		{"image-1MiB", benchImage, plain},
	} {
		b.Run(bc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(bc.in)))
			for b.Loop() {
				if _, _, err := BuildRequest(bc.in, bc.opts, true); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
