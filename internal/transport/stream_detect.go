package transport

import (
	"bytes"
	"encoding/json"
)

var (
	streamKey = []byte("stream")
	modelKey  = []byte("model")
)

// isStreamRequest reports whether the body sets a top-level "stream": true.
// Walks the outermost object only, skipping nested values, so a `"stream":true`
// substring inside message content can't flip a request into SSE. Allocation-free:
// a full json.Unmarshal here would blow the <50µs proxy overhead budget.
// Duplicate top-level keys resolve last-wins, matching encoding/json and the
// upstream parsers that decide whether the response is SSE.
func isStreamRequest(body []byte) bool {
	stream := false
	i := skipJSONSpace(body, 0)
	if i >= len(body) || body[i] != '{' {
		return false
	}
	i++

	for {
		i = skipJSONSpace(body, i)
		if i >= len(body) {
			return stream
		}
		switch body[i] {
		case ',':
			i++
			continue
		case '"':
		default:
			// '}' or malformed input
			return stream
		}

		keyStart := i + 1
		keyEnd := scanJSONString(body, i)
		if keyEnd < 0 {
			return stream
		}
		key := body[keyStart : keyEnd-1]

		i = skipJSONSpace(body, keyEnd)
		if i >= len(body) || body[i] != ':' {
			return stream
		}
		i = skipJSONSpace(body, i+1)

		if bytes.Equal(key, streamKey) {
			stream = bytes.HasPrefix(body[i:], []byte("true"))
		}

		i = skipJSONValue(body, i)
		if i < 0 {
			return stream
		}
	}
}

// topLevelString returns the top-level string value of key, or "" when it
// is absent or not a string. It walks the body as isStreamRequest does,
// with the same last-wins rule; isStreamRequest keeps its own loop because
// it is on the request path.
func topLevelString(body, key []byte) string {
	v := topLevelValue(body, key)
	if len(v) < 2 || v[0] != '"' || v[len(v)-1] != '"' {
		return ""
	}
	if bytes.IndexByte(v, '\\') < 0 {
		return string(v[1 : len(v)-1])
	}
	var s string
	_ = json.Unmarshal(v, &s)
	return s
}

// topLevelValue returns the raw value of the last top-level key in a JSON
// object, or nil. On malformed input it returns what it found before.
func topLevelValue(body, key []byte) []byte {
	var found []byte
	i := skipJSONSpace(body, 0)
	if i >= len(body) || body[i] != '{' {
		return nil
	}
	i++

	for {
		i = skipJSONSpace(body, i)
		if i >= len(body) {
			return found
		}
		switch body[i] {
		case ',':
			i++
			continue
		case '"':
		default:
			// '}' or malformed input
			return found
		}

		keyStart := i + 1
		keyEnd := scanJSONString(body, i)
		if keyEnd < 0 {
			return found
		}
		k := body[keyStart : keyEnd-1]

		i = skipJSONSpace(body, keyEnd)
		if i >= len(body) || body[i] != ':' {
			return found
		}
		i = skipJSONSpace(body, i+1)

		end := skipJSONValue(body, i)
		if bytes.Equal(k, key) {
			if end < 0 {
				return body[i:] // unterminated; callers check its shape
			}
			found = body[i:end]
		}
		if end < 0 {
			return found
		}
		i = end
	}
}

func skipJSONSpace(b []byte, i int) int {
	for i < len(b) {
		switch b[i] {
		case ' ', '\t', '\n', '\r':
			i++
		default:
			return i
		}
	}
	return i
}

// scanJSONString returns the index just past the closing quote of the string
// starting at i, or -1 if it is unterminated.
func scanJSONString(b []byte, i int) int {
	i++ // opening quote
	for i < len(b) {
		switch b[i] {
		case '\\':
			i += 2
			continue
		case '"':
			return i + 1
		}
		i++
	}
	return -1
}

// skipJSONValue returns the index just past the value starting at i, or -1 on
// malformed input.
func skipJSONValue(b []byte, i int) int {
	if i >= len(b) {
		return -1
	}
	switch b[i] {
	case '"':
		return scanJSONString(b, i)
	case '{', '[':
		depth := 0
		for i < len(b) {
			switch b[i] {
			case '"':
				i = scanJSONString(b, i)
				if i < 0 {
					return -1
				}
				continue
			case '{', '[':
				depth++
			case '}', ']':
				depth--
				if depth == 0 {
					return i + 1
				}
			}
			i++
		}
		return -1
	default:
		// number, true, false, null: run to the next delimiter
		for i < len(b) {
			switch b[i] {
			case ',', '}', ']', ' ', '\t', '\n', '\r':
				return i
			}
			i++
		}
		return i
	}
}
