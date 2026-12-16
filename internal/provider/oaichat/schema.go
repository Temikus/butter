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
