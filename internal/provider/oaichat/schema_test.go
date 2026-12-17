package oaichat

import (
	"encoding/json"
	"testing"
)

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
			got, err := StrictSchema([]byte(tc.in))
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != tc.want {
				t.Errorf("got  %s\nwant %s", got, tc.want)
			}
		})
	}
}

// deepSchema nests depth levels that cycle through properties, items and
// anyOf, and returns it with StrictSchema's expected output.
func deepSchema(depth int) (in, want []byte) {
	var pre, post, wantPost []byte
	for i := range depth {
		switch i % 3 {
		case 0:
			pre = append(pre, `{"type":"object","properties":{"a":`...)
		case 1:
			pre = append(pre, `{"type":"array","items":`...)
		case 2:
			pre = append(pre, `{"anyOf":[`...)
		}
	}
	// Close the levels innermost first.
	for i := depth - 1; i >= 0; i-- {
		switch i % 3 {
		case 0:
			post = append(post, `}}`...)
			wantPost = append(wantPost, `},"additionalProperties":false}`...)
		case 1:
			post = append(post, `}`...)
			wantPost = append(wantPost, `}`...)
		case 2:
			post = append(post, `,{"type":"null"}]}`...)
			wantPost = append(wantPost, `,{"type":"null"}]}`...)
		}
	}
	leaf := `{"type":"string"}`
	in = append(append(append([]byte{}, pre...), leaf...), post...)
	want = append(append(append([]byte{}, pre...), leaf...), wantPost...)
	return in, want
}

func TestStrictSchemaDeep(t *testing.T) {
	for _, depth := range []int{1000, 5000} {
		in, want := deepSchema(depth)
		got, err := StrictSchema(in)
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != string(want) {
			t.Errorf("depth %d: output differs from expected", depth)
		}
	}
}

// benchSchema is a typical structured-output schema.
var benchSchema = []byte(`{"type":"object","properties":{` +
	`"id":{"type":"string"},"customer":{"type":"object","properties":{"name":{"type":"string"},"email":{"type":"string"}},"required":["name"]},` +
	`"items":{"type":"array","items":{"type":"object","properties":{"sku":{"type":"string"},"qty":{"type":"integer"},"price":{"type":"number"}},"required":["sku","qty"]}},` +
	`"shipping":{"anyOf":[{"type":"object","properties":{"address":{"type":"string"}}},{"type":"null"}]}},` +
	`"required":["id","items"],"$defs":{"money":{"type":"object","properties":{"amount":{"type":"number"},"currency":{"type":"string"}}}}}`)

// BenchmarkStrictSchema: ns/op on the deep cases grows with depth, not
// with depth squared.
func BenchmarkStrictSchema(b *testing.B) {
	deep1k, _ := deepSchema(1000)
	deep5k, _ := deepSchema(5000)
	for _, bc := range []struct {
		name string
		in   []byte
	}{{"typical", benchSchema}, {"depth-1000", deep1k}, {"depth-5000", deep5k}} {
		b.Run(bc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(bc.in)))
			for b.Loop() {
				if _, err := StrictSchema(bc.in); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// FuzzStrictSchema checks that the byte walk never panics and always
// returns valid JSON.
func FuzzStrictSchema(f *testing.F) {
	for _, s := range []string{`{}`, `{"type":"object","properties":{"a":{"type":"object"}}}`, `{"anyOf":[{"type":["object"]}],"items":{"type":"object"}}`, `{"a":"\\\"}{","properties":{"\"":true}}`} {
		f.Add([]byte(s))
	}
	f.Fuzz(func(t *testing.T, in []byte) {
		out, err := StrictSchema(in)
		if err != nil {
			return
		}
		if !json.Valid(out) {
			t.Fatalf("invalid output %s for %s", out, in)
		}
	})
}

func TestStrictSchemaNotObject(t *testing.T) {
	for _, in := range []string{`[1]`, `"s"`, `true`, `3`} {
		_, err := StrictSchema([]byte(in))
		assertBadRequest(t, err, "response_format json_schema schema must be a JSON object")
	}
	_, err := StrictSchema([]byte(`{"a":`))
	assertBadRequest(t, err, "invalid response_format schema")
}

func TestResponseFormatSchema(t *testing.T) {
	for in, want := range map[string]bool{
		`null`: false, `{"type":"text"}`: false, `{"type":"json_object"}`: false,
		`{"type":"json_schema","json_schema":{"name":"o","schema":{"type":"object"}}}`: true,
	} {
		var rf *ResponseFormat
		if err := json.Unmarshal([]byte(in), &rf); err != nil {
			t.Fatal(err)
		}
		js, err := rf.Schema()
		if err != nil || (js != nil) != want {
			t.Errorf("%s: schema = %v, err = %v", in, js, err)
		}
	}
	for in, want := range map[string]string{
		`{"type":"yaml"}`:                                      `response_format type "yaml" is not supported`,
		`{"type":"json_schema"}`:                               "response_format json_schema needs a schema",
		`{"type":"json_schema","json_schema":{"name":"x"}}`:    "response_format json_schema needs a schema",
		`{"type":"json_schema","json_schema":{"schema":null}}`: "response_format json_schema needs a schema",
	} {
		var rf *ResponseFormat
		if err := json.Unmarshal([]byte(in), &rf); err != nil {
			t.Fatal(err)
		}
		_, err := rf.Schema()
		assertBadRequest(t, err, want)
	}
}

func TestCheckToolSchema(t *testing.T) {
	if err := CheckToolSchema([]byte(`{"type":"object"}`)); err != nil {
		t.Error(err)
	}
	for in, want := range map[string]string{
		`[1]`:               "response_format json_schema schema must be a JSON object",
		`{"type":"array"}`:  `response_format json_schema schema must have type "object" on this model`,
		`{"properties":{}}`: `must have type "object"`,
		"{\"type\":\"object\",\"description\":\"\xff\"}": "response_format.json_schema.schema is not valid UTF-8",
	} {
		assertBadRequest(t, CheckToolSchema([]byte(in)), want)
	}
}
