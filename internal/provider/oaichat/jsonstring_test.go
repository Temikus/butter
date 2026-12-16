package oaichat

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

var jsonStringCases = []string{
	"",
	"plain ascii",
	"quote \" backslash \\ slash /",
	"\n\r\t\b\f\x00\x01\x1f\x7f",
	"<html> & 'apos'",
	"unicode: h\xc3\xa9llo, \xe6\x97\xa5\xe6\x9c\xac, \xf0\x9f\xa6\x80",
	"separators \xe2\x80\xa8 \xe2\x80\xa9",
	"bad utf8 \xff\xfe end",
	"truncated \xe6\x97",
}

func TestAppendJSONString(t *testing.T) {
	for _, s := range jsonStringCases {
		checkJSONString(t, s)
	}
}

func FuzzAppendJSONString(f *testing.F) {
	for _, s := range jsonStringCases {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, s string) { checkJSONString(t, s) })
}

// checkJSONString checks that AppendJSONString writes a JSON string that
// decodes to s, with each invalid UTF-8 byte as U+FFFD, and that it leaves
// no raw control character, U+2028 or U+2029 for a JavaScript reader.
func checkJSONString(t *testing.T, s string) {
	t.Helper()
	got := AppendJSONString([]byte("x"), s)
	if got[0] != 'x' {
		t.Fatalf("AppendJSONString(%q) overwrote dst", s)
	}
	enc := got[1:]
	if fromBytes := AppendJSONString(nil, []byte(s)); !bytes.Equal(fromBytes, enc) {
		t.Errorf("AppendJSONString([]byte(%q)) = %s, string form %s", s, fromBytes, enc)
	}
	if body := AppendJSONStringBody(nil, s); !bytes.Equal(body, enc[1:len(enc)-1]) {
		t.Errorf("AppendJSONStringBody(%q) = %s, want %s unquoted", s, body, enc)
	}
	var dec string
	if err := json.Unmarshal(enc, &dec); err != nil {
		t.Fatalf("AppendJSONString(%q) = %s: %v", s, enc, err)
	}
	var want strings.Builder
	for _, r := range s {
		want.WriteRune(r)
	}
	if dec != want.String() {
		t.Errorf("AppendJSONString(%q) decodes to %q, want %q", s, dec, want.String())
	}
	for _, c := range enc {
		if c < 0x20 {
			t.Errorf("AppendJSONString(%q) = %q: raw control byte", s, enc)
		}
	}
	if bytes.Contains(enc, []byte("\xe2\x80\xa8")) || bytes.Contains(enc, []byte("\xe2\x80\xa9")) {
		t.Errorf("AppendJSONString(%q) = %q: raw U+2028 or U+2029", s, enc)
	}
}
