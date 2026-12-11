package bedrock

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
)

const converseOK = `{"output":{"message":{"role":"assistant","content":[{"text":"hi"}]}},"stopReason":"end_turn","usage":{"inputTokens":1,"outputTokens":1,"totalTokens":2},"metrics":{"latencyMs":1}}`

// requestFixture is one testdata/request-*.json file: an OpenAI body, the
// alias it is sent to, and the Converse body the SDK must put on the wire
// (written from the Converse API reference).
type requestFixture struct {
	Alias        ModelConfig     `json:"alias"`
	OpenAI       json.RawMessage `json:"openai"`
	IncludeUsage bool            `json:"include_usage"`
	Converse     json.RawMessage `json:"converse"`
}

func (f *requestFixture) UnmarshalJSON(b []byte) error {
	var raw struct {
		Alias struct {
			ID         string   `json:"id"`
			DropParams []string `json:"drop_params"`
		} `json:"alias"`
		OpenAI       json.RawMessage `json:"openai"`
		IncludeUsage bool            `json:"include_usage"`
		Converse     json.RawMessage `json:"converse"`
	}
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	f.Alias = ModelConfig{ID: raw.Alias.ID, DropParams: raw.Alias.DropParams}
	f.OpenAI, f.IncludeUsage, f.Converse = raw.OpenAI, raw.IncludeUsage, raw.Converse
	return nil
}

// TestBuildConverseRequestFixtures sends each fixture's translation through
// the real SDK and compares the body the mock receives.
func TestBuildConverseRequestFixtures(t *testing.T) {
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
			var f requestFixture
			if err := json.Unmarshal(raw, &f); err != nil {
				t.Fatalf("fixture: %v", err)
			}
			s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply { return bedrocktest.JSON(converseOK) })
			p := mockProvider(t, s, Config{Models: map[string]ModelConfig{"m": f.Alias}})
			m, err := p.resolveModel("m")
			if err != nil {
				t.Fatal(err)
			}
			cr, err := buildConverseRequest(f.OpenAI, m)
			if err != nil {
				t.Fatalf("buildConverseRequest: %v", err)
			}
			if cr.IncludeUsage != f.IncludeUsage {
				t.Errorf("IncludeUsage = %v, want %v", cr.IncludeUsage, f.IncludeUsage)
			}
			if _, err := converse(context.Background(), m, cr); err != nil {
				t.Fatalf("converse: %v", err)
			}
			calls := s.Calls()
			if len(calls) != 1 {
				t.Fatalf("calls = %d", len(calls))
			}
			assertJSONEqual(t, calls[0].Body, f.Converse)
		})
	}
}

func assertJSONEqual(t *testing.T, got, want []byte) {
	t.Helper()
	g, err := decodeJSON(got)
	if err != nil {
		t.Fatalf("got: %v: %s", err, got)
	}
	w, err := decodeJSON(want)
	if err != nil {
		t.Fatalf("want: %v", err)
	}
	if !reflect.DeepEqual(g, w) {
		var gi, wi bytes.Buffer
		_ = json.Indent(&gi, got, "", "  ")
		_ = json.Indent(&wi, want, "", "  ")
		t.Errorf("body mismatch\ngot:\n%s\nwant:\n%s", gi.String(), wi.String())
	}
}

func decodeJSON(b []byte) (any, error) {
	d := json.NewDecoder(bytes.NewReader(b))
	d.UseNumber()
	var v any
	err := d.Decode(&v)
	return v, err
}

// testModel resolves alias "m" with the given ID and drop_params, with no
// upstream behind it.
func testModel(t testing.TB, id string, drop ...string) *model {
	t.Helper()
	p, err := NewFromConfig(Config{
		Region: "us-east-1",
		Models: map[string]ModelConfig{"m": {ID: id, DropParams: drop}},
	})
	if err != nil {
		t.Fatal(err)
	}
	m, err := p.resolveModel("m")
	if err != nil {
		t.Fatal(err)
	}
	return m
}

const (
	claudeID = "us.anthropic.claude-sonnet-5-5"
	novaID   = "amazon.nova-2-lite-v1:0"
	otherID  = "meta.llama4-maverick-17b-instruct-v1:0"
)

func body(extra string) []byte {
	b := `{"model":"m","messages":[{"role":"user","content":"hi"}]`
	if extra != "" {
		b += "," + extra
	}
	return []byte(b + "}")
}

func TestBuildConverseRequestErrors(t *testing.T) {
	cases := []struct {
		name string
		id   string
		body string
		want string // substring of the 400 message
	}{
		{"invalid JSON", claudeID, `{"model":`, "invalid request body"},
		{"not an object", claudeID, `[1]`, "invalid request body"},
		{"no messages", claudeID, `{"model":"m","messages":[]}`, "messages"},
		{"unknown role", claudeID, `{"messages":[{"role":"function","content":"x"}]}`, `role "function"`},
		{"remote image", claudeID, `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}`, "remote image"},
		{"image type", claudeID, `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/bmp;base64,AAAA"}}]}]}`, "image/bmp"},
		{"image not base64", claudeID, `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png,AAAA"}}]}]}`, "base64"},
		{"image bad base64", claudeID, `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,***"}}]}]}`, "base64"},
		{"image in system", claudeID, `{"messages":[{"role":"system","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]},{"role":"user","content":"x"}]}`, "image_url"},
		{"unknown part", claudeID, `{"messages":[{"role":"user","content":[{"type":"input_audio"}]}]}`, `"input_audio"`},
		{"content number", claudeID, `{"messages":[{"role":"user","content":5}]}`, "content"},
		{"tool message no id", claudeID, `{"messages":[{"role":"user","content":"x"},{"role":"tool","content":"y"}]}`, "tool_call_id"},
		{"tool args not JSON", claudeID, `{"messages":[{"role":"user","content":"x"},{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{"}}]}]}`, "arguments"},
		{"thinking block type", claudeID, `{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y","thinking_blocks":[{"type":"other"}]}]}`, `"other"`},
		{"redacted bad base64", claudeID, `{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y","thinking_blocks":[{"type":"redacted_thinking","data":"***"}]}]}`, "base64"},
		{"n 2", claudeID, string(body(`"n":2`)), `"n"`},
		{"logprobs", claudeID, string(body(`"logprobs":true`)), `"logprobs"`},
		{"seed", claudeID, string(body(`"seed":7`)), `"seed"`},
		{"unknown param", claudeID, string(body(`"frequency_penalty":0.5`)), `"frequency_penalty"`},
		{"max_tokens overflow", claudeID, string(body(`"max_tokens":3000000000`)), "max_tokens"},
		{"stop type", claudeID, string(body(`"stop":5`)), "stop"},
		{"response_format type", claudeID, string(body(`"response_format":{"type":"yaml"}`)), `"yaml"`},
		{"json_schema no schema", claudeID, string(body(`"response_format":{"type":"json_schema","json_schema":{"name":"x"}}`)), "schema"},
		{"tool type", claudeID, string(body(`"tools":[{"type":"web_search"}]`)), `"web_search"`},
		{"tool_choice value", claudeID, string(body(`"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"sometimes"`)), "tool_choice"},
		{"tool_choice no name", claudeID, string(body(`"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":{"type":"function"}`)), "tool_choice"},
		{"cache type", claudeID, `{"messages":[{"role":"user","content":"x","cache_control":{"type":"persistent"}}]}`, "cache_control"},
		{"cache ttl", claudeID, `{"messages":[{"role":"user","content":"x","cache_control":{"type":"ephemeral","ttl":"2h"}}]}`, "ttl"},
		{"tool cache ttl", claudeID, string(body(`"tools":[{"type":"function","function":{"name":"f"},"cache_control":{"type":"ephemeral","ttl":"1d"}}]`)), "ttl"},
		{"effort value", claudeID, string(body(`"reasoning_effort":"extreme"`)), `"extreme"`},
		{"effort other family", otherID, string(body(`"reasoning_effort":"low"`)), "reasoning_effort"},
		{"effort xhigh nova", novaID, string(body(`"reasoning_effort":"xhigh"`)), `"xhigh"`},
		{"effort max nova", novaID, string(body(`"reasoning_effort":"max"`)), `"max"`},
		{"thinking nova", novaID, string(body(`"thinking":{"type":"enabled"}`)), "thinking"},
		{"thinking other", otherID, string(body(`"thinking":{"type":"enabled"}`)), "thinking"},
		{"thinking not object", claudeID, string(body(`"thinking":"on"`)), "thinking"},
		{"thinking with none", claudeID, string(body(`"thinking":{"type":"enabled","budget_tokens":1024},"reasoning_effort":"none"`)), "reasoning_effort"},
		{"thinking with none old", oldClaudeID, string(body(`"thinking":{"type":"enabled","budget_tokens":1024},"reasoning_effort":"none"`)), "reasoning_effort"},
		{"effort value old", oldClaudeID, string(body(`"reasoning_effort":"extreme"`)), `"extreme"`},
		{"budget above max_tokens", oldClaudeID, string(body(`"reasoning_effort":"low","max_tokens":1024`)), `max_tokens 1024 leaves no room for a thinking budget of 1024 or more (the reasoning_effort budget is 1024)`},
		{"budget above max_completion_tokens", oldClaudeID, string(body(`"reasoning_effort":"high","max_completion_tokens":500`)), `max_completion_tokens 500`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := buildConverseRequest([]byte(tc.body), testModel(t, tc.id))
			var pe *provider.ProviderError
			if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadRequest {
				t.Fatalf("err = %v, want 400 ProviderError", err)
			}
			if !strings.Contains(pe.Message, tc.want) {
				t.Errorf("message %q does not contain %q", pe.Message, tc.want)
			}
		})
	}
}

// TestParameterClasses covers the ignored class and drop_params: a dropped
// parameter is treated as if the client never sent it.
func TestParameterClasses(t *testing.T) {
	cases := []struct {
		name  string
		id    string
		drop  []string
		extra string
		check func(t *testing.T, cr *converseRequest)
	}{
		{name: "ignored", id: claudeID, extra: `"user":"u","metadata":{"a":"b"},"store":true,"n":1,"provider":"bedrock","stream":false,"logprobs":false`},
		{name: "nulls are absent", id: claudeID, extra: `"seed":null,"tools":null,"tool_choice":null,"response_format":null,"stop":null,"thinking":null,"reasoning_effort":null,"n":null,"temperature":null`},
		{name: "json_object accepted", id: claudeID, extra: `"response_format":{"type":"json_object"}`},
		{name: "text format", id: claudeID, extra: `"response_format":{"type":"text"}`},
		{name: "drop seed", id: claudeID, drop: []string{"seed"}, extra: `"seed":7`},
		{name: "drop n", id: claudeID, drop: []string{"n"}, extra: `"n":3`},
		{name: "drop logprobs", id: claudeID, drop: []string{"logprobs", "top_logprobs"}, extra: `"logprobs":true,"top_logprobs":2`},
		{name: "drop unknown", id: claudeID, drop: []string{"frequency_penalty", "parallel_tool_calls"}, extra: `"frequency_penalty":1,"parallel_tool_calls":false`},
		{name: "drop response_format", id: claudeID, drop: []string{"response_format"}, extra: `"response_format":{"type":"json_schema","json_schema":{"schema":{}}}`},
		{name: "drop reasoning_effort", id: otherID, drop: []string{"reasoning_effort"}, extra: `"reasoning_effort":"high"`},
		{name: "drop thinking", id: novaID, drop: []string{"thinking"}, extra: `"thinking":{"type":"enabled"}`},
		{name: "drop thinking keeps none valid", id: claudeID, drop: []string{"thinking"}, extra: `"thinking":{"type":"enabled"},"reasoning_effort":"none"`,
			check: func(t *testing.T, cr *converseRequest) {
				assertDocument(t, cr, `{"thinking":{"type":"disabled"}}`)
			}},
		{name: "drop temperature", id: claudeID, drop: []string{"temperature"}, extra: `"temperature":0.2,"top_p":0.5`,
			check: func(t *testing.T, cr *converseRequest) {
				ic := cr.InferenceConfig
				if ic == nil || ic.Temperature != nil || ic.TopP == nil || *ic.TopP != 0.5 {
					t.Errorf("InferenceConfig = %+v", ic)
				}
			}},
		{name: "drop tools", id: claudeID, drop: []string{"tools"}, extra: `"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required"`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cr, err := buildConverseRequest(body(tc.extra), testModel(t, tc.id, tc.drop...))
			if err != nil {
				t.Fatalf("buildConverseRequest: %v", err)
			}
			if tc.check != nil {
				tc.check(t, cr)
				return
			}
			if cr.InferenceConfig != nil || cr.ToolConfig != nil || cr.OutputConfig != nil || cr.AdditionalModelRequestFields != nil || cr.System != nil {
				t.Errorf("request carries more than the message: %+v", cr)
			}
			if len(cr.Messages) != 1 {
				t.Errorf("messages = %d", len(cr.Messages))
			}
		})
	}
}

func TestDropCacheControl(t *testing.T) {
	raw, err := os.ReadFile("testdata/request-caching.json")
	if err != nil {
		t.Fatal(err)
	}
	var f requestFixture
	if err := json.Unmarshal(raw, &f); err != nil {
		t.Fatal(err)
	}
	// A bad marker is not checked when markers are dropped.
	in := bytes.Replace(f.OpenAI, []byte(`"ttl": "5m"`), []byte(`"ttl": "2h"`), 1)
	tools := []byte(`,"tools":[{"type":"function","function":{"name":"f"},"cache_control":{"type":"ephemeral"}}]}`)
	in = append(bytes.TrimRight(in, "}\n "), tools...)
	cr, err := buildConverseRequest(in, testModel(t, claudeID, "cache_control"))
	if err != nil {
		t.Fatalf("buildConverseRequest: %v", err)
	}
	for _, b := range cr.System {
		if _, ok := b.(*types.SystemContentBlockMemberCachePoint); ok {
			t.Error("system cache point not dropped")
		}
	}
	for _, msg := range cr.Messages {
		for _, b := range msg.Content {
			if _, ok := b.(*types.ContentBlockMemberCachePoint); ok {
				t.Error("message cache point not dropped")
			}
		}
	}
	if cr.ToolConfig == nil || len(cr.ToolConfig.Tools) != 1 {
		t.Errorf("tools = %+v, want one tool and no cache point", cr.ToolConfig)
	}
}

func TestToolChoice(t *testing.T) {
	const tools = `"tools":[{"type":"function","function":{"name":"f"}}]`
	cases := []struct {
		choice string
		want   types.ToolChoice // nil: no toolChoice; noTools: no toolConfig at all
		none   bool
	}{
		{choice: ``, want: nil},
		{choice: `,"tool_choice":"auto"`, want: &types.ToolChoiceMemberAuto{}},
		{choice: `,"tool_choice":"required"`, want: &types.ToolChoiceMemberAny{}},
		{choice: `,"tool_choice":{"type":"function","function":{"name":"f"}}`, want: &types.ToolChoiceMemberTool{Value: types.SpecificToolChoice{Name: ptr("f")}}},
		{choice: `,"tool_choice":"none"`, none: true},
	}
	for _, tc := range cases {
		t.Run(tc.choice, func(t *testing.T) {
			cr, err := buildConverseRequest(body(tools+tc.choice), testModel(t, claudeID))
			if err != nil {
				t.Fatal(err)
			}
			if tc.none {
				if cr.ToolConfig != nil {
					t.Errorf("tool_choice none: ToolConfig = %+v, want nil", cr.ToolConfig)
				}
				return
			}
			if cr.ToolConfig == nil || len(cr.ToolConfig.Tools) != 1 {
				t.Fatalf("ToolConfig = %+v", cr.ToolConfig)
			}
			if !reflect.DeepEqual(cr.ToolConfig.ToolChoice, tc.want) {
				t.Errorf("ToolChoice = %#v, want %#v", cr.ToolConfig.ToolChoice, tc.want)
			}
		})
	}
}

func ptr[T any](v T) *T { return &v }

// TestToolDocumentsVerbatim: tool schemas and call arguments reach the
// wire as the client sent them, key order included.
func TestToolDocumentsVerbatim(t *testing.T) {
	const schema = `{"type":"object","required":["z"],"properties":{"z":{"type":"string"},"a":{"type":"number"}}}`
	const args = `{"z":"x","a":1.50}`
	in := []byte(`{"messages":[{"role":"user","content":"q"},` +
		`{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":` + strconvQuote(args) + `}}]},` +
		`{"role":"tool","tool_call_id":"c","content":"r"}],` +
		`"tools":[{"type":"function","function":{"name":"f","parameters":` + schema + `}}]}`)
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply { return bedrocktest.JSON(converseOK) })
	p := mockProvider(t, s, Config{Models: map[string]ModelConfig{"m": {ID: claudeID}}})
	m, _ := p.resolveModel("m")
	cr, err := buildConverseRequest(in, m)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := converse(context.Background(), m, cr); err != nil {
		t.Fatal(err)
	}
	wire := s.Calls()[0].Body
	for _, want := range []string{`"json":` + schema, `"input":` + args} {
		if !bytes.Contains(wire, []byte(want)) {
			t.Errorf("wire body lacks %s:\n%s", want, wire)
		}
	}
}

// Raw documents go to the wire as they are, so invalid UTF-8 in one is a
// 400. Arguments are a JSON string: decoding already turned bad bytes into
// U+FFFD.
func TestRawDocumentsUTF8(t *testing.T) {
	const bad = "\xff"
	t.Run("tool parameters", func(t *testing.T) {
		m := testModelCfg(t, ModelConfig{ID: claudeID})
		in := `{"messages":[{"role":"user","content":"q"}],"tools":[{"type":"function","function":{"name":"f"}},` +
			`{"type":"function","function":{"name":"g","parameters":{"type":"object","description":"` + bad + `"}}}]}`
		_, err := buildConverseRequest([]byte(in), m)
		assertBadRequest(t, err, "tools[1].function.parameters is not valid UTF-8")
	})
	t.Run("fallback schema", func(t *testing.T) {
		m := testModelCfg(t, ModelConfig{ID: "amazon.nova-2-lite-v1:0"})
		in := `{"messages":[{"role":"user","content":"q"}],"response_format":{"type":"json_schema","json_schema":{"name":"o",` +
			`"schema":{"type":"object","description":"` + bad + `"}}}}`
		_, err := buildConverseRequest([]byte(in), m)
		assertBadRequest(t, err, "response_format.json_schema.schema is not valid UTF-8")
	})
	t.Run("arguments replaced", func(t *testing.T) {
		s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply { return bedrocktest.JSON(converseOK) })
		p := mockProvider(t, s, Config{Models: map[string]ModelConfig{"m": {ID: claudeID}}})
		m, _ := p.resolveModel("m")
		in := `{"messages":[{"role":"user","content":"q"},` +
			`{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{\"a\":\"` + bad + `\"}"}}]},` +
			`{"role":"tool","tool_call_id":"c","content":"r"}]}`
		cr, err := buildConverseRequest([]byte(in), m)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := converse(context.Background(), m, cr); err != nil {
			t.Fatal(err)
		}
		if wire := s.Calls()[0].Body; !bytes.Contains(wire, []byte(`"input":{"a":"`+"�"+`"}`)) {
			t.Errorf("wire body lacks the replaced argument:\n%s", wire)
		}
	})
}

func strconvQuote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

func TestDecodeErrorNilAllocs(t *testing.T) {
	if n := testing.AllocsPerRun(100, func() { _ = decodeError("k", nil) }); n != 0 {
		t.Errorf("decodeError(nil) allocs = %v, want 0", n)
	}
}

// A truncated value is io.EOF under encoding/json v1 and
// io.ErrUnexpectedEOF under v2; both are a malformed body.
func TestDecodeErrorTruncated(t *testing.T) {
	for _, in := range []error{io.EOF, io.ErrUnexpectedEOF} {
		var pe *provider.ProviderError
		if err := decodeError("model", in); !errors.As(err, &pe) || !strings.Contains(pe.Message, "invalid request body") {
			t.Errorf("decodeError(%v) = %v, want invalid request body", in, err)
		}
	}
}

// testModelCfg resolves alias "m" from mc, in us-east-1, with no upstream.
func testModelCfg(t testing.TB, mc ModelConfig) *model {
	t.Helper()
	p, err := NewFromConfig(Config{Region: "us-east-1", Models: map[string]ModelConfig{"m": mc}})
	if err != nil {
		t.Fatal(err)
	}
	m, err := p.resolveModel("m")
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// cachePoints lists where cr carries cache points, as system[i],
// messages[i].content[j] or tools[i], with "/ttl" when one is set.
func cachePoints(cr *converseRequest) []string {
	var out []string
	add := func(where string, cp types.CachePointBlock) {
		if cp.Ttl != "" {
			where += "/" + string(cp.Ttl)
		}
		out = append(out, where)
	}
	for i, b := range cr.System {
		if cp, ok := b.(*types.SystemContentBlockMemberCachePoint); ok {
			add(fmt.Sprintf("system[%d]", i), cp.Value)
		}
	}
	for i, msg := range cr.Messages {
		for j, b := range msg.Content {
			if cp, ok := b.(*types.ContentBlockMemberCachePoint); ok {
				add(fmt.Sprintf("messages[%d].content[%d]", i, j), cp.Value)
			}
		}
	}
	if cr.ToolConfig != nil {
		for i, tool := range cr.ToolConfig.Tools {
			if cp, ok := tool.(*types.ToolMemberCachePoint); ok {
				add(fmt.Sprintf("tools[%d]", i), cp.Value)
			}
		}
	}
	return out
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

// cacheBody marks a system part, a user message (with ttl) and a tool.
const cacheBody = `{"messages":[` +
	`{"role":"system","content":[{"type":"text","text":"s","cache_control":{"type":"ephemeral"}}]},` +
	`{"role":"user","content":"u","cache_control":{"type":"ephemeral","ttl":"1h"}}],` +
	`"tools":[{"type":"function","function":{"name":"f"},"cache_control":{"type":"ephemeral"}}]}`

// TestCacheControlMode walks the family table in soft and strict mode.
func TestCacheControlMode(t *testing.T) {
	cases := []struct {
		id, mode string
		want     []string // cache points sent
		err      string   // 400 substring; empty means accepted
	}{
		{id: claudeID, mode: "soft", want: []string{"system[1]", "messages[0].content[1]/1h", "tools[1]"}},
		{id: claudeID, mode: "strict", want: []string{"system[1]", "messages[0].content[1]/1h", "tools[1]"}},
		{id: novaID, mode: "soft", want: []string{"system[1]", "messages[0].content[1]"}},
		{id: novaID, mode: "strict", err: `"messages[1].cache_control.ttl"`},
		{id: otherID, mode: "soft"},
		{id: otherID, mode: "strict", err: `"messages[0].content[0].cache_control"`},
	}
	for _, tc := range cases {
		t.Run(tc.id+"/"+tc.mode, func(t *testing.T) {
			cr, err := buildConverseRequest([]byte(cacheBody), testModelCfg(t, ModelConfig{ID: tc.id, CacheControlMode: tc.mode}))
			if tc.err != "" {
				assertBadRequest(t, err, tc.err)
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := cachePoints(cr); !reflect.DeepEqual(got, tc.want) {
				t.Errorf("cache points = %v, want %v", got, tc.want)
			}
		})
	}
	// Nova in strict mode: a tool marker alone, with no ttl anywhere.
	_, err := buildConverseRequest([]byte(`{"messages":[{"role":"user","content":"u"}],"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"g"},"cache_control":{"type":"ephemeral"}}]}`),
		testModelCfg(t, ModelConfig{ID: novaID, CacheControlMode: "strict"}))
	assertBadRequest(t, err, `"tools[1].cache_control"`)
	// A malformed marker is a 400 in soft mode too, even where it would be dropped.
	_, err = buildConverseRequest([]byte(`{"messages":[{"role":"user","content":"u","cache_control":{"type":"persistent"}}]}`), testModel(t, otherID))
	assertBadRequest(t, err, "cache_control")
}

// TestCacheControlModeUnlisted: an unlisted model takes the provider mode.
func TestCacheControlModeUnlisted(t *testing.T) {
	p, err := NewFromConfig(Config{Region: "us-east-1", AllowUnlistedModels: true, CacheControlMode: "strict"})
	if err != nil {
		t.Fatal(err)
	}
	m, err := p.resolveModel(otherID)
	if err != nil {
		t.Fatal(err)
	}
	_, err = buildConverseRequest([]byte(cacheBody), m)
	assertBadRequest(t, err, "cache_control")
}

func idx(i int) *int { return &i }

var (
	pointSystem = InjectionPoint{Location: "message", Role: "system"}
	pointLast   = InjectionPoint{Location: "message", Index: idx(-1)}
	pointTools  = InjectionPoint{Location: "tool_config"}
)

func TestCacheInjectionPoints(t *testing.T) {
	const conv = `{"role":"system","content":"s1"},` + // 0
		`{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},{"type":"text","text":""}]},` + // 1
		`{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]},` + // 2
		`{"role":"tool","tool_call_id":"c","content":"r"},` + // 3
		`{"role":"system","content":"s2"},` + // 4
		`{"role":"user","content":"q"}` // 5
	const tools = `,"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"g"}}]`
	in := func(msgs, extra string) []byte { return []byte(`{"messages":[` + msgs + `]` + extra + `}`) }
	cases := []struct {
		name   string
		id     string
		drop   []string
		points []InjectionPoint
		body   []byte
		want   []string
	}{
		{name: "no points", body: in(conv, tools)},
		{name: "role system, every match", points: []InjectionPoint{pointSystem}, body: in(conv, tools),
			want: []string{"system[1]", "system[3]"}},
		{name: "index -1", points: []InjectionPoint{pointLast}, body: in(conv, tools),
			want: []string{"messages[2].content[2]"}},
		{name: "index 0 is a system message", points: []InjectionPoint{{Location: "message", Index: idx(0)}}, body: in(conv, ""),
			want: []string{"system[1]"}},
		// Text "a", the image, then an empty text part that sends no block.
		{name: "array content: last image or non-empty text part", points: []InjectionPoint{{Location: "message", Index: idx(1)}}, body: in(conv, ""),
			want: []string{"messages[0].content[2]"}},
		{name: "only empty text parts skipped", points: []InjectionPoint{pointLast},
			body: in(`{"role":"user","content":[{"type":"text","text":""}]},{"role":"assistant","content":"x"},{"role":"user","content":[{"type":"text","text":""}]}`, "")},
		{name: "index out of range", points: []InjectionPoint{{Location: "message", Index: idx(6)}, {Location: "message", Index: idx(-7)}}, body: in(conv, "")},
		{name: "assistant with only tool_calls skipped", points: []InjectionPoint{{Location: "message", Index: idx(2)}, {Location: "message", Role: "assistant"}}, body: in(conv, "")},
		{name: "tool message", points: []InjectionPoint{{Location: "message", Role: "tool"}}, body: in(conv, ""),
			want: []string{"messages[2].content[1]"}},
		{name: "index wins over role", points: []InjectionPoint{{Location: "message", Role: "system", Index: idx(-1)}}, body: in(conv, ""),
			want: []string{"messages[2].content[2]"}},
		{name: "tool_config", points: []InjectionPoint{pointTools}, body: in(conv, tools),
			want: []string{"tools[2]"}},
		{name: "tool_config without tools", points: []InjectionPoint{pointTools}, body: in(`{"role":"user","content":"q"}`, "")},
		{name: "control ttl", points: []InjectionPoint{{Location: "message", Index: idx(-1), Control: &CacheControl{Type: "ephemeral", TTL: "1h"}}}, body: in(conv, ""),
			want: []string{"messages[2].content[2]/1h"}},
		{name: "client marker on the message wins", points: []InjectionPoint{pointLast},
			body: in(`{"role":"user","content":"q","cache_control":{"type":"ephemeral","ttl":"5m"}}`, ""),
			want: []string{"messages[0].content[1]/5m"}},
		{name: "client marker on a part wins", points: []InjectionPoint{pointLast},
			body: in(`{"role":"user","content":[{"type":"text","text":"a","cache_control":{"type":"ephemeral"}},{"type":"text","text":"b"}]}`, ""),
			want: []string{"messages[0].content[1]"}},
		{name: "client tool marker wins", points: []InjectionPoint{pointTools},
			body: in(`{"role":"user","content":"q"}`, `,"tools":[{"type":"function","function":{"name":"f"},"cache_control":{"type":"ephemeral"}},{"type":"function","function":{"name":"g"}}]`),
			want: []string{"tools[1]"}},
		{name: "cap of 4 counts client markers, config order wins",
			points: []InjectionPoint{pointTools, pointSystem, pointLast},
			body: in(`{"role":"system","content":"s","cache_control":{"type":"ephemeral"}},`+
				`{"role":"user","content":"a","cache_control":{"type":"ephemeral"}},`+
				`{"role":"assistant","content":"b"},{"role":"system","content":"s2"},{"role":"user","content":"c"}`, tools),
			want: []string{"system[1]", "system[3]", "messages[0].content[1]", "tools[2]"}},
		{name: "drop_params cache_control, then injection", drop: []string{"cache_control"}, points: []InjectionPoint{pointLast},
			body: in(`{"role":"system","content":"s","cache_control":{"type":"persistent"}},{"role":"user","content":"q","cache_control":{"type":"ephemeral"}}`,
				`,"tools":[{"type":"function","function":{"name":"f"},"cache_control":{"type":"ephemeral"}}]`),
			want: []string{"messages[0].content[1]"}},
		{name: "nova soft drops tool_config and ttl at startup", id: novaID,
			points: []InjectionPoint{pointTools, {Location: "message", Index: idx(-1), Control: &CacheControl{Type: "ephemeral", TTL: "1h"}}},
			body:   in(conv, tools),
			want:   []string{"messages[2].content[2]"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			id := tc.id
			if id == "" {
				id = claudeID
			}
			m := testModelCfg(t, ModelConfig{ID: id, DropParams: tc.drop, CacheControlInjectionPoints: tc.points})
			cr, err := buildConverseRequest(tc.body, m)
			if err != nil {
				t.Fatal(err)
			}
			if got := cachePoints(cr); !reflect.DeepEqual(got, tc.want) {
				t.Errorf("cache points = %v, want %v", got, tc.want)
			}
		})
	}
}

// TestCacheInjectionShared: an injected marker does not leak into the
// alias's shared state or the next request.
func TestCacheInjectionShared(t *testing.T) {
	m := testModelCfg(t, ModelConfig{ID: claudeID, CacheControlInjectionPoints: []InjectionPoint{pointLast}})
	for range 2 {
		cr, err := buildConverseRequest(body(""), m)
		if err != nil {
			t.Fatal(err)
		}
		if got := cachePoints(cr); !reflect.DeepEqual(got, []string{"messages[0].content[1]"}) {
			t.Errorf("cache points = %v", got)
		}
	}
}

// structuredTool is a json_schema response_format for the fallback tests.
const structuredTool = `"response_format":{"type":"json_schema","json_schema":{"name":"colour","description":"A colour","strict":true,` +
	`"schema":{"type":"object","properties":{"name":{"type":"string"}}}}}`

func TestStructuredOutputFallback(t *testing.T) {
	const clientTools = `"tools":[{"type":"function","function":{"name":"f"}}]`
	outputChoice := &types.ToolChoiceMemberTool{Value: types.SpecificToolChoice{Name: ptr(outputToolName)}}
	cases := []struct {
		name   string
		mc     ModelConfig
		extra  string
		tools  []string // tool names sent, in order
		choice types.ToolChoice
	}{
		{name: "nova default, no client tools", mc: ModelConfig{ID: novaID}, extra: structuredTool,
			tools: []string{outputToolName}, choice: outputChoice},
		{name: "claude with structured_output tool", mc: ModelConfig{ID: claudeID, StructuredOutput: "tool"}, extra: structuredTool,
			tools: []string{outputToolName}, choice: outputChoice},
		{name: "client tools, choice absent", mc: ModelConfig{ID: novaID}, extra: structuredTool + "," + clientTools,
			tools: []string{"f", outputToolName}, choice: &types.ToolChoiceMemberAny{}},
		{name: "client tools, auto", mc: ModelConfig{ID: novaID}, extra: structuredTool + "," + clientTools + `,"tool_choice":"auto"`,
			tools: []string{"f", outputToolName}, choice: &types.ToolChoiceMemberAny{}},
		{name: "client tools, required", mc: ModelConfig{ID: novaID}, extra: structuredTool + "," + clientTools + `,"tool_choice":"required"`,
			tools: []string{"f", outputToolName}, choice: &types.ToolChoiceMemberAny{}},
		{name: "named function kept", mc: ModelConfig{ID: novaID}, extra: structuredTool + "," + clientTools + `,"tool_choice":{"type":"function","function":{"name":"f"}}`,
			tools: []string{"f", outputToolName}, choice: &types.ToolChoiceMemberTool{Value: types.SpecificToolChoice{Name: ptr("f")}}},
		{name: "client tools, none", mc: ModelConfig{ID: novaID}, extra: structuredTool + "," + clientTools + `,"tool_choice":"none"`,
			tools: []string{outputToolName}, choice: outputChoice},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cr, err := buildConverseRequest(body(tc.extra), testModelCfg(t, tc.mc))
			if err != nil {
				t.Fatal(err)
			}
			if cr.OutputConfig != nil {
				t.Errorf("OutputConfig = %+v, want none", cr.OutputConfig)
			}
			if cr.ToolConfig == nil {
				t.Fatal("no ToolConfig")
			}
			if got := toolNames(cr); !reflect.DeepEqual(got, tc.tools) {
				t.Errorf("tools = %v, want %v", got, tc.tools)
			}
			if !reflect.DeepEqual(cr.ToolConfig.ToolChoice, tc.choice) {
				t.Errorf("ToolChoice = %#v, want %#v", cr.ToolConfig.ToolChoice, tc.choice)
			}
		})
	}

	t.Run("output tool spec", func(t *testing.T) {
		cr, err := buildConverseRequest(body(structuredTool), testModel(t, novaID))
		if err != nil {
			t.Fatal(err)
		}
		spec := cr.ToolConfig.Tools[0].(*types.ToolMemberToolSpec).Value
		if spec.Description == nil || *spec.Description != "A colour" {
			t.Errorf("description = %v", spec.Description)
		}
		got, _ := spec.InputSchema.(*types.ToolInputSchemaMemberJson).Value.MarshalSmithyDocument()
		// As sent: no additionalProperties rewrite on this path.
		if want := `{"type":"object","properties":{"name":{"type":"string"}}}`; string(got) != want {
			t.Errorf("schema = %s, want %s", got, want)
		}
	})
	t.Run("native path unchanged", func(t *testing.T) {
		cr, err := buildConverseRequest(body(structuredTool), testModelCfg(t, ModelConfig{ID: novaID, StructuredOutput: "native"}))
		if err != nil {
			t.Fatal(err)
		}
		if cr.ToolConfig != nil || cr.OutputConfig == nil || cr.OutputConfig.TextFormat == nil {
			t.Errorf("ToolConfig %+v, OutputConfig %+v", cr.ToolConfig, cr.OutputConfig)
		}
	})
	for name, extra := range map[string]string{
		"schema array":   `"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"array"}}}`,
		"schema no type": `"response_format":{"type":"json_schema","json_schema":{"schema":{"properties":{}}}}`,
		"schema string":  `"response_format":{"type":"json_schema","json_schema":{"schema":"x"}}`,
		"no schema":      `"response_format":{"type":"json_schema","json_schema":{"name":"x"}}`,
	} {
		t.Run(name, func(t *testing.T) {
			_, err := buildConverseRequest(body(extra), testModel(t, novaID))
			assertBadRequest(t, err, "schema")
		})
	}
	// The name is reserved on every path, so an output tool in a response
	// is never a client tool.
	for _, id := range []string{novaID, claudeID} {
		_, err := buildConverseRequest(body(`"tools":[{"type":"function","function":{"name":"`+outputToolName+`"}}]`), testModel(t, id))
		assertBadRequest(t, err, outputToolName)
	}
}

func toolNames(cr *converseRequest) []string {
	var names []string
	for _, tool := range cr.ToolConfig.Tools {
		if spec, ok := tool.(*types.ToolMemberToolSpec); ok {
			names = append(names, *spec.Value.Name)
		}
	}
	return names
}

// TestToolHistoryToolConfig: Bedrock needs toolConfig whenever the
// messages carry toolUse or toolResult blocks.
func TestToolHistoryToolConfig(t *testing.T) {
	const history = `{"role":"user","content":"q"},` +
		`{"role":"assistant","tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"2","type":"function","function":{"name":"g","arguments":"{}"}}]},` +
		`{"role":"tool","tool_call_id":"1","content":"a"},{"role":"tool","tool_call_id":"2","content":"b"},` +
		`{"role":"assistant","tool_calls":[{"id":"3","type":"function","function":{"name":"f","arguments":"{}"}}]},` +
		`{"role":"tool","tool_call_id":"3","content":"c"}`
	const clientTools = `,"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"x":{"type":"string"}}}}},{"type":"function","function":{"name":"g"}},{"type":"function","function":{"name":"h"}}]`
	in := func(msgs, extra string) []byte { return []byte(`{"messages":[` + msgs + `]` + extra + `}`) }
	cases := []struct {
		name   string
		body   []byte
		tools  []string // nil: no toolConfig
		schema string   // first tool's input schema
	}{
		{name: "none with history sends client tools, no choice", body: in(history, clientTools+`,"tool_choice":"none"`),
			tools: []string{"f", "g", "h"}, schema: `{"type":"object","properties":{"x":{"type":"string"}}}`},
		{name: "no tools: one spec per name in the history", body: in(history, ""),
			tools: []string{"f", "g"}, schema: `{"type":"object"}`},
		{name: "none without history sends nothing", body: in(`{"role":"user","content":"q"}`, clientTools+`,"tool_choice":"none"`)},
		{name: "no tools, no history", body: in(`{"role":"user","content":"q"}`, "")},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cr, err := buildConverseRequest(tc.body, testModel(t, claudeID))
			if err != nil {
				t.Fatal(err)
			}
			if tc.tools == nil {
				if cr.ToolConfig != nil {
					t.Errorf("ToolConfig = %+v, want none", cr.ToolConfig)
				}
				return
			}
			if cr.ToolConfig == nil {
				t.Fatal("no ToolConfig")
			}
			if got := toolNames(cr); !reflect.DeepEqual(got, tc.tools) {
				t.Errorf("tools = %v, want %v", got, tc.tools)
			}
			if cr.ToolConfig.ToolChoice != nil {
				t.Errorf("ToolChoice = %#v, want none", cr.ToolConfig.ToolChoice)
			}
			got, _ := cr.ToolConfig.Tools[0].(*types.ToolMemberToolSpec).Value.InputSchema.(*types.ToolInputSchemaMemberJson).Value.MarshalSmithyDocument()
			if string(got) != tc.schema {
				t.Errorf("schema = %s, want %s", got, tc.schema)
			}
		})
	}
	// With the fallback on, the history's names come before the forced
	// output tool.
	cr, err := buildConverseRequest(in(history, ","+structuredTool), testModel(t, novaID))
	if err != nil {
		t.Fatal(err)
	}
	if got := toolNames(cr); !reflect.DeepEqual(got, []string{"f", "g", outputToolName}) {
		t.Errorf("tools = %v", got)
	}
}

// TestAdaptiveThinkingObject: adaptive Claude rejects an enabled thinking
// budget, so butter sends adaptive thinking; older Claude keeps the budget.
func TestAdaptiveThinkingObject(t *testing.T) {
	cases := []struct {
		id, extra, doc, effort string
	}{
		{claudeID, `"thinking":{"type":"enabled","budget_tokens":2048}`, `{"thinking":{"type":"adaptive","display":"summarized"}}`, ""},
		{claudeID, `"thinking":{"type":"enabled","budget_tokens":2048},"reasoning_effort":"high"`, `{"thinking":{"type":"adaptive","display":"summarized"}}`, "high"},
		{claudeID, `"thinking":{"type":"enabled","budget_tokens":2048,"display":"omitted"}`, `{"thinking":{"type":"adaptive","display":"omitted"}}`, ""},
		{claudeID, `"thinking":{"type":"adaptive"}`, `{"thinking":{"type":"adaptive"}}`, ""},
		{claudeID, `"thinking":{"type":"disabled"}`, `{"thinking":{"type":"disabled"}}`, ""},
		{oldClaudeID, `"thinking":{"type":"enabled","budget_tokens":2048},"reasoning_effort":"high"`, `{"thinking":{"type":"enabled","budget_tokens":2048}}`, ""},
	}
	for _, tc := range cases {
		t.Run(tc.id+"/"+tc.extra, func(t *testing.T) {
			cr, err := buildConverseRequest(body(tc.extra), testModel(t, tc.id))
			if err != nil {
				t.Fatal(err)
			}
			assertDocument(t, cr, tc.doc)
			var got string
			if cr.OutputConfig != nil && cr.OutputConfig.Effort != nil {
				got = *cr.OutputConfig.Effort
			}
			if got != tc.effort {
				t.Errorf("effort = %q, want %q", got, tc.effort)
			}
		})
	}
}

// TestNoOpDefaults: OpenAI defaults that change nothing are accepted and
// send nothing; other values are still rejected.
func TestNoOpDefaults(t *testing.T) {
	for _, extra := range []string{`"parallel_tool_calls":true`, `"frequency_penalty":0`, `"presence_penalty":0.0`, `"frequency_penalty":-0,"presence_penalty":0e0`} {
		cr, err := buildConverseRequest(body(extra), testModel(t, claudeID))
		if err != nil {
			t.Errorf("%s: %v", extra, err)
			continue
		}
		if cr.InferenceConfig != nil || cr.ToolConfig != nil || cr.AdditionalModelRequestFields != nil {
			t.Errorf("%s: request carries more than the message: %+v", extra, cr)
		}
	}
	for extra, want := range map[string]string{
		`"parallel_tool_calls":false`: `"parallel_tool_calls"`,
		`"frequency_penalty":0.5`:     `"frequency_penalty"`,
		`"presence_penalty":-1`:       `"presence_penalty"`,
		`"presence_penalty":"0"`:      `"presence_penalty"`,
	} {
		_, err := buildConverseRequest(body(extra), testModel(t, claudeID))
		assertBadRequest(t, err, want)
	}
}

// TestForcedToolChoiceAuto: with forced_tool_choice auto, required and a
// named function are sent as auto; native (the default) maps them.
func TestForcedToolChoiceAuto(t *testing.T) {
	const tools = `"tools":[{"type":"function","function":{"name":"f"}}]`
	auto := &types.ToolChoiceMemberAuto{}
	cases := []struct {
		forced, choice string
		want           types.ToolChoice
	}{
		{"auto", `,"tool_choice":"required"`, auto},
		{"auto", `,"tool_choice":{"type":"function","function":{"name":"f"}}`, auto},
		{"auto", `,"tool_choice":"auto"`, auto},
		{"auto", ``, nil},
		{"native", `,"tool_choice":"required"`, &types.ToolChoiceMemberAny{}},
		{"native", `,"tool_choice":{"type":"function","function":{"name":"f"}}`, &types.ToolChoiceMemberTool{Value: types.SpecificToolChoice{Name: ptr("f")}}},
	}
	for _, tc := range cases {
		t.Run(tc.forced+tc.choice, func(t *testing.T) {
			cr, err := buildConverseRequest(body(tools+tc.choice), testModelCfg(t, ModelConfig{ID: claudeID, ForcedToolChoice: tc.forced}))
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(cr.ToolConfig.ToolChoice, tc.want) {
				t.Errorf("ToolChoice = %#v, want %#v", cr.ToolConfig.ToolChoice, tc.want)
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
	alias := ModelConfig{ID: claudeID, RequestInjectionPoints: true, CacheControlInjectionPoints: []InjectionPoint{pointSystem}}
	cases := []struct {
		name   string
		mc     ModelConfig
		points string
		want   []string
		err    string
	}{
		{name: "no body points: alias points", mc: alias, want: []string{"system[1]"}},
		{name: "body replaces, not merges", mc: alias, points: `[{"location":"message","index":-1,"control":{"type":"ephemeral","ttl":"1h"}}]`,
			want: []string{"messages[0].content[1]/1h"}},
		{name: "empty body list clears", mc: alias, points: `[]`},
		{name: "null is absent", mc: alias, points: `null`, want: []string{"system[1]"}},
		{name: "role and tool_config", mc: alias, points: `[{"location":"tool_config"},{"location":"message","role":"user"}]`,
			want: []string{"messages[0].content[1]", "tools[1]"}},
		{name: "bad point", mc: alias, points: `[{"location":"tool_config"},{"location":"system"}]`, err: `cache_control_injection_points[1]: location "system"`},
		{name: "bad control", mc: alias, points: `[{"location":"message","role":"user","control":{"type":"persistent"}}]`, err: `control.type "persistent"`},
		{name: "index not an integer", mc: alias, points: `[{"location":"message","index":1.5}]`, err: `cache_control_injection_points`},
		{name: "nova soft drops what it cannot cache", mc: ModelConfig{ID: novaID, RequestInjectionPoints: true},
			points: `[{"location":"tool_config"},{"location":"message","index":-1,"control":{"type":"ephemeral","ttl":"1h"}}]`,
			want:   []string{"messages[0].content[1]"}},
		{name: "nova strict rejects", mc: ModelConfig{ID: novaID, RequestInjectionPoints: true, CacheControlMode: "strict"},
			points: `[{"location":"message","role":"user"},{"location":"tool_config"}]`,
			err:    `cache_control_injection_points[1] (tool_config): the nova family cannot cache tools`},
		{name: "off: the field is unsupported", mc: ModelConfig{ID: claudeID}, points: `[]`, err: `"cache_control_injection_points" is not supported`},
		{name: "off and dropped", mc: ModelConfig{ID: claudeID, DropParams: []string{"cache_control_injection_points"}}, points: `[{"location":"tool_config"}]`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cr, err := buildConverseRequest(in(tc.points), testModelCfg(t, tc.mc))
			if tc.err != "" {
				assertBadRequest(t, err, tc.err)
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := cachePoints(cr); !reflect.DeepEqual(got, tc.want) {
				t.Errorf("cache points = %v, want %v", got, tc.want)
			}
		})
	}
}

// TestAdditionalFieldsMerge: each feature that writes
// additionalModelRequestFields adds its key; none replaces another's.
func TestAdditionalFieldsMerge(t *testing.T) {
	cr := &converseRequest{}
	cr.mergeAdditionalField("thinking", map[string]any{"type": "adaptive"})
	cr.mergeAdditionalField("top_k", 5)
	cr.finishAdditionalFields()
	assertDocument(t, cr, `{"thinking":{"type":"adaptive"},"top_k":5}`)

	empty := &converseRequest{}
	empty.finishAdditionalFields()
	if empty.AdditionalModelRequestFields != nil {
		t.Error("no fields, but a document was set")
	}
}

const oldClaudeID = "global.anthropic.claude-sonnet-4-5-20250929-v1:0"

// TestReasoningEffort walks the reasoning table cell by cell: Claude 4.6
// and later, older Claude, Nova.
func TestReasoningEffort(t *testing.T) {
	const adaptive = `{"thinking":{"type":"adaptive","display":"summarized"}}`
	budget := func(n string) string { return `{"thinking":{"type":"enabled","budget_tokens":` + n + `}}` }
	cases := []struct {
		id, extra string
		effortOut string // OutputConfig.Effort; empty means none
		doc       string // additionalModelRequestFields; empty means none
		maxTokens int32  // inferenceConfig.maxTokens; 0 means none
	}{
		{id: claudeID, extra: `"reasoning_effort":"low"`, effortOut: "low", doc: adaptive},
		{id: claudeID, extra: `"reasoning_effort":"medium"`, effortOut: "medium", doc: adaptive},
		{id: claudeID, extra: `"reasoning_effort":"high"`, effortOut: "high", doc: adaptive},
		{id: claudeID, extra: `"reasoning_effort":"xhigh"`, effortOut: "xhigh", doc: adaptive},
		{id: claudeID, extra: `"reasoning_effort":"max"`, effortOut: "max", doc: adaptive},
		{id: claudeID, extra: `"reasoning_effort":"minimal"`, effortOut: "low", doc: adaptive},
		{id: claudeID, extra: `"reasoning_effort":"none"`, doc: `{"thinking":{"type":"disabled"}}`},
		{id: claudeID, extra: `"reasoning_effort":"low","thinking":{"type":"enabled","budget_tokens":4096}`,
			effortOut: "low", doc: adaptive},
		{id: claudeID, extra: `"thinking":{"type":"adaptive"}`, doc: `{"thinking":{"type":"adaptive"}}`},

		{id: oldClaudeID, extra: `"reasoning_effort":"minimal"`, doc: budget("1024"), maxTokens: 5120},
		{id: oldClaudeID, extra: `"reasoning_effort":"low"`, doc: budget("1024"), maxTokens: 5120},
		{id: oldClaudeID, extra: `"reasoning_effort":"medium"`, doc: budget("2048"), maxTokens: 6144},
		{id: oldClaudeID, extra: `"reasoning_effort":"high"`, doc: budget("4096"), maxTokens: 8192},
		{id: oldClaudeID, extra: `"reasoning_effort":"xhigh"`, doc: budget("8192"), maxTokens: 12288},
		{id: oldClaudeID, extra: `"reasoning_effort":"max"`, doc: budget("16384"), maxTokens: 20480},
		{id: oldClaudeID, extra: `"reasoning_effort":"none"`},
		// A client max_tokens at or below the budget lowers it to max_tokens - 1.
		{id: oldClaudeID, extra: `"reasoning_effort":"high","max_tokens":3000`, doc: budget("2999"), maxTokens: 3000},
		{id: oldClaudeID, extra: `"reasoning_effort":"high","max_tokens":4096`, doc: budget("4095"), maxTokens: 4096},
		{id: oldClaudeID, extra: `"reasoning_effort":"low","max_tokens":1025`, doc: budget("1024"), maxTokens: 1025},
		{id: oldClaudeID, extra: `"reasoning_effort":"high","max_tokens":4097`, doc: budget("4096"), maxTokens: 4097},
		{id: oldClaudeID, extra: `"reasoning_effort":"high","max_completion_tokens":9000`, doc: budget("4096"), maxTokens: 9000},
		{id: oldClaudeID, extra: `"reasoning_effort":"high","thinking":{"type":"enabled","budget_tokens":2000}`, doc: budget("2000")},

		{id: novaID, extra: `"reasoning_effort":"low"`, doc: `{"reasoningConfig":{"type":"enabled","maxReasoningEffort":"low"}}`},
		{id: novaID, extra: `"reasoning_effort":"medium"`, doc: `{"reasoningConfig":{"type":"enabled","maxReasoningEffort":"medium"}}`},
		{id: novaID, extra: `"reasoning_effort":"high"`, doc: `{"reasoningConfig":{"type":"enabled","maxReasoningEffort":"high"}}`},
		{id: novaID, extra: `"reasoning_effort":"minimal"`, doc: `{"reasoningConfig":{"type":"enabled","maxReasoningEffort":"low"}}`},
		{id: novaID, extra: `"reasoning_effort":"none"`, doc: `{"reasoningConfig":{"type":"disabled"}}`},
	}
	for _, tc := range cases {
		t.Run(tc.id+"/"+tc.extra, func(t *testing.T) {
			cr, err := buildConverseRequest(body(tc.extra), testModel(t, tc.id))
			if err != nil {
				t.Fatal(err)
			}
			var got string
			if cr.OutputConfig != nil && cr.OutputConfig.Effort != nil {
				got = *cr.OutputConfig.Effort
			}
			if got != tc.effortOut {
				t.Errorf("effort = %q, want %q", got, tc.effortOut)
			}
			assertDocument(t, cr, tc.doc)
			var gotMax int32
			if cr.InferenceConfig != nil && cr.InferenceConfig.MaxTokens != nil {
				gotMax = *cr.InferenceConfig.MaxTokens
			}
			if gotMax != tc.maxTokens {
				t.Errorf("maxTokens = %d, want %d", gotMax, tc.maxTokens)
			}
		})
	}
}

// TestThinkingBudgetsConfigured: the provider's thinking_budgets reach
// the request on budget-form Claude only.
func TestThinkingBudgetsConfigured(t *testing.T) {
	p, err := NewFromConfig(Config{Region: "us-east-1", ThinkingBudgets: map[string]int{"medium": 3000},
		Models: map[string]ModelConfig{"old": {ID: oldClaudeID}, "new": {ID: claudeID}}})
	if err != nil {
		t.Fatal(err)
	}
	old, _ := p.resolveModel("old")
	cr, err := buildConverseRequest(body(`"reasoning_effort":"medium"`), old)
	if err != nil {
		t.Fatal(err)
	}
	assertDocument(t, cr, `{"thinking":{"type":"enabled","budget_tokens":3000}}`)
	if got := *cr.InferenceConfig.MaxTokens; got != 3000+budgetHeadroom {
		t.Errorf("maxTokens = %d", got)
	}
	adaptive, _ := p.resolveModel("new")
	cr, err = buildConverseRequest(body(`"reasoning_effort":"medium"`), adaptive)
	if err != nil {
		t.Fatal(err)
	}
	assertDocument(t, cr, `{"thinking":{"type":"adaptive","display":"summarized"}}`)
}

// The largest accepted budget plus headroom is exactly MaxInt32.
func TestThinkingBudgetLargest(t *testing.T) {
	p, err := NewFromConfig(Config{Region: "us-east-1", ThinkingBudgets: map[string]int{"max": math.MaxInt32 - budgetHeadroom},
		Models: map[string]ModelConfig{"old": {ID: oldClaudeID}}})
	if err != nil {
		t.Fatal(err)
	}
	m, _ := p.resolveModel("old")
	cr, err := buildConverseRequest(body(`"reasoning_effort":"max"`), m)
	if err != nil {
		t.Fatal(err)
	}
	if got := *cr.InferenceConfig.MaxTokens; got != math.MaxInt32 {
		t.Errorf("maxTokens = %d, want %d", got, math.MaxInt32)
	}
}

func assertDocument(t *testing.T, cr *converseRequest, want string) {
	t.Helper()
	if want == "" {
		if cr.AdditionalModelRequestFields != nil {
			got, _ := cr.AdditionalModelRequestFields.MarshalSmithyDocument()
			t.Errorf("additionalModelRequestFields = %s, want none", got)
		}
		return
	}
	if cr.AdditionalModelRequestFields == nil {
		t.Fatalf("additionalModelRequestFields missing, want %s", want)
	}
	got, err := cr.AdditionalModelRequestFields.MarshalSmithyDocument()
	if err != nil {
		t.Fatal(err)
	}
	assertJSONEqual(t, got, []byte(want))
}

func TestIncludeUsage(t *testing.T) {
	for extra, want := range map[string]bool{
		``: false,
		`"stream_options":{"include_usage":false}`: false,
		`"stream_options":{"include_usage":true}`:  true,
	} {
		cr, err := buildConverseRequest(body(extra), testModel(t, novaID))
		if err != nil {
			t.Fatal(err)
		}
		if cr.IncludeUsage != want {
			t.Errorf("%s: IncludeUsage = %v", extra, cr.IncludeUsage)
		}
	}
}

func TestMaxCompletionTokensWins(t *testing.T) {
	for _, extra := range []string{`"max_tokens":10,"max_completion_tokens":20`, `"max_completion_tokens":20,"max_tokens":10`} {
		cr, err := buildConverseRequest(body(extra), testModel(t, novaID))
		if err != nil {
			t.Fatal(err)
		}
		if cr.InferenceConfig == nil || cr.InferenceConfig.MaxTokens == nil || *cr.InferenceConfig.MaxTokens != 20 {
			t.Errorf("%s: InferenceConfig = %+v", extra, cr.InferenceConfig)
		}
	}
}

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

// benchToolsUnmarked is benchTools without client cache markers, for the
// injection point benchmark.
var benchToolsUnmarked = bytes.ReplaceAll(bytes.ReplaceAll(benchTools,
	[]byte(`,"cache_control":{"type":"ephemeral"}}`), []byte(`}`)),
	[]byte(`,"cache_control":{"type":"ephemeral"}`), nil)

func TestBenchToolsUnmarked(t *testing.T) {
	if bytes.Contains(benchToolsUnmarked, []byte("cache_control")) || !json.Valid(benchToolsUnmarked) {
		t.Fatalf("benchToolsUnmarked: %s", benchToolsUnmarked)
	}
	cr, err := buildConverseRequest(benchToolsUnmarked, testModelCfg(t, ModelConfig{ID: claudeID, CacheControlInjectionPoints: []InjectionPoint{
		{Location: "message", Role: "system"}, {Location: "message", Index: idx(-1)}, {Location: "tool_config"},
	}}))
	if err != nil {
		t.Fatal(err)
	}
	if got := len(cachePoints(cr)); got != 3 {
		t.Errorf("cache points = %v, want 3", cachePoints(cr))
	}
}

func TestStrictSchema(t *testing.T) {
	cases := []struct{ name, in, want string }{
		{"nested properties",
			`{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"object","properties":{"c":{"type":"integer"}}}}}`,
			`{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"object","properties":{"c":{"type":"integer"}},"additionalProperties":false}},"additionalProperties":false}`},
		{"items schema",
			`{"type":"array","items":{"type":"object","properties":{"x":{"type":"string"}}}}`,
			`{"type":"array","items":{"type":"object","properties":{"x":{"type":"string"}},"additionalProperties":false}}`},
		{"items array not walked",
			`{"type":"array","items":[{"type":"object"}]}`,
			`{"type":"array","items":[{"type":"object"}]}`},
		{"defs and definitions",
			`{"$defs":{"A":{"type":"object"}},"definitions":{"B":{"type":"object"}},"type":"object","properties":{"a":{"$ref":"#/$defs/A"}}}`,
			`{"$defs":{"A":{"type":"object","additionalProperties":false}},"definitions":{"B":{"type":"object","additionalProperties":false}},"type":"object","properties":{"a":{"$ref":"#/$defs/A"}},"additionalProperties":false}`},
		{"anyOf allOf oneOf",
			`{"anyOf":[{"type":"object"},{"type":"null"}],"allOf":[{"type":"object","additionalProperties":true}],"oneOf":[{"type":["object","null"]}]}`,
			`{"anyOf":[{"type":"object","additionalProperties":false},{"type":"null"}],"allOf":[{"type":"object","additionalProperties":true}],"oneOf":[{"type":["object","null"],"additionalProperties":false}]}`},
		{"type array without object", `{"type":["string","null"]}`, `{"type":["string","null"]}`},
		{"existing false", `{"type":"object","additionalProperties":false}`, `{"type":"object","additionalProperties":false}`},
		{"existing true", `{"type":"object","additionalProperties":true}`, `{"type":"object","additionalProperties":true}`},
		{"existing schema not walked",
			`{"type":"object","additionalProperties":{"type":"object"}}`,
			`{"type":"object","additionalProperties":{"type":"object"}}`},
		{"properties without type", `{"properties":{"a":{"type":"string"}}}`, `{"properties":{"a":{"type":"string"}}}`},
		{"other keywords not walked",
			`{"type":"object","patternProperties":{"^x":{"type":"object"}},"not":{"type":"object"},"if":{"type":"object"},"then":{"type":"object"},"else":{"type":"object"},"prefixItems":[{"type":"object"}]}`,
			`{"type":"object","patternProperties":{"^x":{"type":"object"}},"not":{"type":"object"},"if":{"type":"object"},"then":{"type":"object"},"else":{"type":"object"},"prefixItems":[{"type":"object"}],"additionalProperties":false}`},
		{"key order kept",
			`{"properties":{"z":{"type":"string"},"a":{"type":"string"}},"type":"object","required":["z","a"]}`,
			`{"properties":{"z":{"type":"string"},"a":{"type":"string"}},"type":"object","required":["z","a"],"additionalProperties":false}`},
		{"strings with brackets",
			`{"type":"object","description":"a \"}\" brace, [x] {y}","properties":{"q\"}":{"type":"object"}}}`,
			`{"type":"object","description":"a \"}\" brace, [x] {y}","properties":{"q\"}":{"type":"object","additionalProperties":false}},"additionalProperties":false}`},
		{"boolean subschema", `{"type":"object","properties":{"a":true}}`, `{"type":"object","properties":{"a":true},"additionalProperties":false}`},
		{"whitespace", "{ \"type\" : \"object\" ,\n \"properties\" : { } }", `{"type":"object","properties":{},"additionalProperties":false}`},
		{"empty object", `{}`, `{}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := strictSchema([]byte(tc.in))
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != tc.want {
				t.Errorf("got  %s\nwant %s", got, tc.want)
			}
		})
	}
	for _, in := range []string{`[1]`, `"s"`, `true`, `3`} {
		_, err := buildConverseRequest(body(`"response_format":{"type":"json_schema","json_schema":{"schema":`+in+`}}`), testModel(t, claudeID))
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadRequest || !strings.Contains(pe.Message, "schema") {
			t.Errorf("schema %s: err = %v, want 400", in, err)
		}
	}
}

// FuzzStrictSchema checks that the byte walk never panics and always
// returns valid JSON.
func FuzzStrictSchema(f *testing.F) {
	for _, s := range []string{`{}`, `{"type":"object","properties":{"a":{"type":"object"}}}`, `{"anyOf":[{"type":["object"]}],"items":{"type":"object"}}`, `{"a":"\\\"}{","properties":{"\"":true}}`} {
		f.Add([]byte(s))
	}
	f.Fuzz(func(t *testing.T, in []byte) {
		out, err := strictSchema(in)
		if err != nil {
			return
		}
		if !json.Valid(out) {
			t.Fatalf("invalid output %s for %s", out, in)
		}
	})
}

var benchSchema = []byte(`{"model":"m","messages":[{"role":"user","content":"Extract the order."}],` +
	`"response_format":{"type":"json_schema","json_schema":{"name":"order","schema":{"type":"object","properties":{` +
	`"id":{"type":"string"},"customer":{"type":"object","properties":{"name":{"type":"string"},"email":{"type":"string"}},"required":["name"]},` +
	`"items":{"type":"array","items":{"type":"object","properties":{"sku":{"type":"string"},"qty":{"type":"integer"},"price":{"type":"number"}},"required":["sku","qty"]}},` +
	`"shipping":{"anyOf":[{"type":"object","properties":{"address":{"type":"string"}}},{"type":"null"}]}},` +
	`"required":["id","items"],"$defs":{"money":{"type":"object","properties":{"amount":{"type":"number"},"currency":{"type":"string"}}}}}}}}`)

// BenchmarkBuildConverseRequest measures butter's translation only; the
// SDK's serialisation and signing are not included.
func BenchmarkBuildConverseRequest(b *testing.B) {
	threePoints := ModelConfig{ID: claudeID, CacheControlInjectionPoints: []InjectionPoint{
		{Location: "message", Role: "system"}, {Location: "message", Index: idx(-1)}, {Location: "tool_config"},
	}}
	for _, bc := range []struct {
		name string
		in   []byte
		mc   ModelConfig
	}{
		{"plain", benchPlain, ModelConfig{ID: claudeID}},
		{"tools-cache", benchTools, ModelConfig{ID: claudeID}},
		{"nested-schema", benchSchema, ModelConfig{ID: claudeID}},
		// An alias that accepts body points, on a body without them.
		{"plain-request-points", benchPlain, ModelConfig{ID: claudeID, RequestInjectionPoints: true}},
		{"tools-three-points", benchToolsUnmarked, threePoints},
	} {
		in := bc.in
		b.Run(bc.name, func(b *testing.B) {
			m := testModelCfg(b, bc.mc)
			b.ReportAllocs()
			b.SetBytes(int64(len(in)))
			for b.Loop() {
				if _, err := buildConverseRequest(in, m); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
