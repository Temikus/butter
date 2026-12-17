package oaichat

import (
	"encoding/json"
	"testing"
)

func parse(t *testing.T, extra string) (*Request, error) {
	t.Helper()
	b := `{"model":"m","messages":[{"role":"user","content":"hi"}]`
	if extra != "" {
		b += "," + extra
	}
	req, _, err := Parse([]byte(b+"}"), nil, false)
	return req, err
}

func TestParameterClasses(t *testing.T) {
	for _, extra := range []string{
		`"user":"u","metadata":{"a":"b"},"store":true,"n":1,"provider":"p","stream":false,"logprobs":false`,
		`"seed":null,"n":null,"logprobs":null,"parallel_tool_calls":null`,
		`"parallel_tool_calls":true,"frequency_penalty":0,"presence_penalty":0.0`,
	} {
		if _, err := parse(t, extra); err != nil {
			t.Errorf("%s: %v", extra, err)
		}
	}
	for extra, want := range map[string]string{
		`"n":2`:                       `parameter "n" is not supported; add it to drop_params to ignore it`,
		`"logprobs":true`:             `parameter "logprobs"`,
		`"seed":7`:                    `parameter "seed"`,
		`"parallel_tool_calls":false`: `parameter "parallel_tool_calls"`,
		`"frequency_penalty":0.5`:     `parameter "frequency_penalty"`,
		`"presence_penalty":"0"`:      `parameter "presence_penalty"`,
		`"top_logprobs":2`:            `parameter "top_logprobs"`,
	} {
		_, err := parse(t, extra)
		assertBadRequest(t, err, want)
	}
}

func TestMaxTokensLimit(t *testing.T) {
	cases := []struct {
		extra string
		n     int32
		ok    bool
		err   string
	}{
		{extra: ``},
		{extra: `"max_tokens":10`, n: 10, ok: true},
		{extra: `"max_tokens":10,"max_completion_tokens":20`, n: 20, ok: true},
		{extra: `"max_tokens":3000000000`, err: `"max_tokens" is out of range`},
		{extra: `"max_completion_tokens":-1`, err: `"max_completion_tokens" is out of range`},
	}
	for _, tc := range cases {
		req, err := parse(t, tc.extra)
		if err != nil {
			t.Fatal(err)
		}
		n, ok, err := req.MaxTokensLimit()
		if tc.err != "" {
			assertBadRequest(t, err, tc.err)
			continue
		}
		if err != nil || n != tc.n || ok != tc.ok {
			t.Errorf("%s: = %d, %v, %v", tc.extra, n, ok, err)
		}
	}
}

func TestCheckToolNames(t *testing.T) {
	if OutputToolName != "butter_structured_output" {
		t.Errorf("OutputToolName = %q", OutputToolName)
	}
	req, _ := parse(t, `"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"butter_structured_output"}}]`)
	assertBadRequest(t, req.CheckToolNames(), `tool name "butter_structured_output" is reserved`)
	req, _ = parse(t, `"tools":[{"type":"function","function":{"name":"f"}}]`)
	if err := req.CheckToolNames(); err != nil {
		t.Error(err)
	}
}

func TestParseToolChoice(t *testing.T) {
	cases := []struct {
		raw        string
		forcedAuto bool
		want       ToolChoice
		err        string
	}{
		{raw: ``, want: ToolChoice{}},
		{raw: `null`, want: ToolChoice{}},
		{raw: `"auto"`, want: ToolChoice{Kind: ToolChoiceAuto}},
		{raw: `"required"`, want: ToolChoice{Kind: ToolChoiceAny}},
		{raw: `"required"`, forcedAuto: true, want: ToolChoice{Kind: ToolChoiceAuto}},
		{raw: `"none"`, want: ToolChoice{Kind: ToolChoiceNone}},
		{raw: `"none"`, forcedAuto: true, want: ToolChoice{Kind: ToolChoiceNone}},
		{raw: `{"type":"function","function":{"name":"f"}}`, want: ToolChoice{Kind: ToolChoiceNamed, Name: "f"}},
		{raw: `{"type":"function","function":{"name":"f"}}`, forcedAuto: true, want: ToolChoice{Kind: ToolChoiceAuto}},
		{raw: `"sometimes"`, err: `tool_choice "sometimes" is not supported`},
		{raw: `{"type":"function"}`, err: `tool_choice must be "auto", "required", "none" or a named function`},
		{raw: `5`, err: `tool_choice must be`},
	}
	for _, tc := range cases {
		var raw json.RawMessage
		if tc.raw != "" {
			raw = json.RawMessage(tc.raw)
		}
		got, err := ParseToolChoice(raw, tc.forcedAuto)
		if tc.err != "" {
			assertBadRequest(t, err, tc.err)
			continue
		}
		if err != nil || got != tc.want {
			t.Errorf("%s forcedAuto=%v: = %+v, %v; want %+v", tc.raw, tc.forcedAuto, got, err, tc.want)
		}
	}
}
