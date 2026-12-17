package oaichat

import (
	"bytes"
	"encoding/json"
	"fmt"
	"unicode/utf8"
)

// Schema returns the json_schema of a response_format, or nil when rf asks
// for no schema: absent, text or json_object.
func (rf *ResponseFormat) Schema() (*JSONSchema, error) {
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
	return js, nil
}

// CheckToolSchema checks a schema for the output tool: a tool input is an
// object, so its top level must be type "object". The schema goes to the
// upstream as sent, so it must be valid UTF-8.
func CheckToolSchema(schema []byte) error {
	var top struct {
		Type json.RawMessage `json:"type"`
	}
	if schema[0] != '{' || json.Unmarshal(schema, &top) != nil {
		return badRequest("response_format json_schema schema must be a JSON object")
	}
	if string(top.Type) != `"object"` {
		return badRequest(`response_format json_schema schema must have type "object" on this model, which takes structured output as a tool call`)
	}
	if !utf8.Valid(schema) {
		return badRequest("response_format.json_schema.schema is not valid UTF-8")
	}
	return nil
}

// StrictSchema returns the schema compacted, with "additionalProperties":
// false added to each object node that lacks the key: the upstream rejects
// a schema without it. It reaches the root and nodes under properties,
// $defs, definitions, items, anyOf, allOf and oneOf; a node under any other
// keyword is left as sent. It edits the bytes so key order, which models
// tend to follow, is kept.
func StrictSchema(raw []byte) ([]byte, error) {
	var compact bytes.Buffer
	if err := json.Compact(&compact, raw); err != nil {
		return nil, badRequest(fmt.Sprintf("invalid response_format schema: %v", err))
	}
	b := compact.Bytes()
	if b[0] != '{' {
		return nil, badRequest("response_format json_schema schema must be a JSON object")
	}
	dst, _ := appendStrict(make([]byte, 0, len(b)+64), b, 0)
	return dst, nil
}

// The append functions take compact, valid JSON v and the index i of a
// value, append it to dst and return the index just past it. A walked
// value is scanned only by the walk, never first by skipValue, so each
// byte is read a bounded number of times at any depth.

// appendStrict appends the schema node at v[i]. It walks properties, $defs
// and definitions values, items as one schema, and anyOf / allOf / oneOf
// entries; nothing else.
func appendStrict(dst, v []byte, i int) ([]byte, int) {
	if v[i] != '{' {
		end := skipValue(v, i)
		return append(dst, v[i:end]...), end
	}
	isObject, hasKey := false, false
	dst = append(dst, '{')
	for i++; v[i] != '}'; {
		k := skipValue(v, i)
		key := v[i:k]
		dst = append(append(dst, key...), ':')
		i = k + 1
		switch string(key) {
		case `"properties"`, `"$defs"`, `"definitions"`:
			dst, i = appendSchemaMap(dst, v, i)
		case `"items"`:
			dst, i = appendStrict(dst, v, i)
		case `"anyOf"`, `"allOf"`, `"oneOf"`:
			dst, i = appendSchemaList(dst, v, i)
		default:
			end := skipValue(v, i)
			val := v[i:end]
			switch string(key) {
			case `"type"`:
				isObject = string(val) == `"object"` || val[0] == '[' && hasElement(val, `"object"`)
			case `"additionalProperties"`:
				hasKey = true
			}
			dst, i = append(dst, val...), end
		}
		if v[i] == ',' {
			dst, i = append(dst, ','), i+1
		}
	}
	if isObject && !hasKey {
		dst = append(dst, `,"additionalProperties":false`...)
	}
	return append(dst, '}'), i + 1
}

// appendSchemaMap appends the object at v[i], whose values are schemas.
func appendSchemaMap(dst, v []byte, i int) ([]byte, int) {
	if v[i] != '{' {
		end := skipValue(v, i)
		return append(dst, v[i:end]...), end
	}
	dst = append(dst, '{')
	for i++; v[i] != '}'; {
		k := skipValue(v, i)
		dst, i = appendStrict(append(append(dst, v[i:k]...), ':'), v, k+1)
		if v[i] == ',' {
			dst, i = append(dst, ','), i+1
		}
	}
	return append(dst, '}'), i + 1
}

// appendSchemaList appends the array at v[i], whose entries are schemas.
func appendSchemaList(dst, v []byte, i int) ([]byte, int) {
	if v[i] != '[' {
		end := skipValue(v, i)
		return append(dst, v[i:end]...), end
	}
	dst = append(dst, '[')
	for i++; v[i] != ']'; {
		dst, i = appendStrict(dst, v, i)
		if v[i] == ',' {
			dst, i = append(dst, ','), i+1
		}
	}
	return append(dst, ']'), i + 1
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
