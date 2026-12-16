package oaichat

import (
	"errors"
	"io"
	"net/http"
	"regexp"
	"strings"
	"testing"

	"github.com/temikus/butter/internal/provider"
)

// providerPrefix matches a leading "<word>: ", as a provider adds.
var providerPrefix = regexp.MustCompile(`^\w+: `)

// assertBadRequest checks for a 400 whose message contains want and has
// no provider prefix: a leading "<word>: " must be part of want.
func assertBadRequest(t *testing.T, err error, want string) {
	t.Helper()
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadRequest {
		t.Fatalf("err = %v, want 400 ProviderError", err)
	}
	if !strings.Contains(pe.Message, want) {
		t.Errorf("message %q does not contain %q", pe.Message, want)
	}
	if p := providerPrefix.FindString(pe.Message); p != "" && !strings.HasPrefix(want, p) {
		t.Errorf("message %q carries a provider prefix", pe.Message)
	}
}

func TestParse(t *testing.T) {
	req, points, err := Parse([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],`+
		`"max_tokens":10,"stop":"x","seed":null,"tools":[{"type":"function","function":{"name":"f"}}],`+
		`"stream_options":{"include_usage":true}}`), nil, false)
	if err != nil {
		t.Fatal(err)
	}
	if points != nil || len(req.Messages) != 1 || req.Messages[0].Content.Text != "hi" || *req.MaxTokens != 10 ||
		len(req.Stop) != 1 || len(req.Tools) != 1 || !req.StreamOptions.IncludeUsage {
		t.Errorf("req = %+v, points = %v", req, points)
	}
}

func TestParseDrop(t *testing.T) {
	req, _, err := Parse([]byte(`{"messages":[{"role":"user","content":"hi"}],"seed":7,"temperature":0.5}`),
		[]string{"seed", "temperature"}, false)
	if err != nil {
		t.Fatal(err)
	}
	if req.Temperature != nil {
		t.Errorf("Temperature = %v, want dropped", *req.Temperature)
	}
}

func TestParseBodyPoints(t *testing.T) {
	const in = `{"messages":[{"role":"user","content":"hi"}],"cache_control_injection_points":[{"location":"message","index":-1,"control":{"type":"ephemeral","ttl":"1h"}}]}`
	_, points, err := Parse([]byte(in), nil, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(points) != 1 || points[0].Location != "message" || *points[0].Index != -1 || points[0].Control.TTL != "1h" {
		t.Errorf("points = %+v", points)
	}
	// Without requestPoints the key is an unknown parameter.
	_, _, err = Parse([]byte(in), nil, false)
	assertBadRequest(t, err, `parameter "cache_control_injection_points" is not supported`)
	// An empty list is still a list.
	_, points, err = Parse([]byte(`{"messages":[{"role":"user","content":"hi"}],"cache_control_injection_points":[]}`), nil, true)
	if err != nil || points == nil {
		t.Errorf("empty list: points = %v, err = %v", points, err)
	}
}

func TestParseErrors(t *testing.T) {
	for in, want := range map[string]string{
		`{"model":`:                            "invalid request body",
		`[1]`:                                  "invalid request body: not a JSON object",
		`{"messages":[]}`:                      "messages must not be empty",
		`{"messages":[{"content":5}]}`:         "message content must be a string, an array or null",
		`{"messages":"x"}`:                     `invalid "messages"`,
		`{"stop":5,"messages":[{"role":"u"}]}`: `invalid "stop"`,
	} {
		_, _, err := Parse([]byte(in), nil, false)
		assertBadRequest(t, err, want)
	}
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

// Each error is new, so a caller may add its prefix in place.
func TestBadRequestNotShared(t *testing.T) {
	a, b := badRequest("x"), badRequest("x")
	if a == b {
		t.Error("badRequest returned the same error twice")
	}
}
