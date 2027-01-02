package oaichat

import (
	"encoding/base64"
	"strings"
	"testing"
)

func TestDataURI(t *testing.T) {
	ok := []struct{ url, mediaType, data string }{
		{"data:image/png;base64,iVBORw0KGgo=", "image/png", "iVBORw0KGgo="},
		{"DATA:image/png;base64,iVBORw0KGgo=", "image/png", "iVBORw0KGgo="},
		{"data:Image/PNG;base64,iVBORw0KGgo=", "image/png", "iVBORw0KGgo="},
		{"DaTa:IMAGE/JpG;base64,/9j/4A==", "image/jpeg", "/9j/4A=="},
		{"data:image/jpeg;base64,/9j/4A==", "image/jpeg", "/9j/4A=="},
		{"data:image/jpg;base64,/9j/4A==", "image/jpeg", "/9j/4A=="},
		{"data:image/gif;base64,R0lG", "image/gif", "R0lG"},
		{"data:image/webp;base64,UklG", "image/webp", "UklG"},
		{"data:image/png;base64,", "image/png", ""},
	}
	for _, tc := range ok {
		mediaType, data, err := (&ImageURL{URL: tc.url}).DataURI()
		if err != nil || mediaType != tc.mediaType || data != tc.data {
			t.Errorf("%s: = %q, %q, %v; want %q, %q", tc.url, mediaType, data, err, tc.mediaType, tc.data)
		}
	}
	bad := []struct{ url, want string }{
		{"https://example.com/a.png", "remote image URLs are not supported; send the image as a base64 data URI"},
		{"data:image/png,AAAA", "image data URI must be base64"},
		{"data:image/png;base64", "image data URI must be base64"},
		{"data:image/bmp;base64,AAAA", `image type "image/bmp" is not supported; use png, jpeg, gif or webp`},
	}
	for _, tc := range bad {
		_, _, err := (&ImageURL{URL: tc.url}).DataURI()
		assertBadRequest(t, err, tc.want)
	}
	var none *ImageURL
	_, _, err := none.DataURI()
	assertBadRequest(t, err, "image_url part has no image_url")
}

// base64Cases are checked against base64.StdEncoding.DecodeString.
var base64Cases = []string{
	"", "AAAA", "AAA=", "AA==", "iVBORw0KGgo=", "/9j/4A==", "+/+/",
	"A", "AA", "AAA", "AAAAA", "A===", "====", "AA=A", "AA==AAAA", "AAA=AAAA", "AA=", "A=AA",
	"AAAA====", "AAAAA===", "AAA==", "AA===", "AA==\n==",
	"AA\n==", "AA=\n=", "\nAAAA\r\n", "AA\rAA", "AAAA\n\n", "\n", "\r\n",
	"AA AA", "AA\tAA", "AAA-", "AAA_", "***", "AAA\x00", "AAÄA", "AB==", "AAB=",
}

func TestBase64Text(t *testing.T) {
	for _, s := range base64Cases {
		checkBase64Text(t, s)
	}
}

func FuzzBase64Text(f *testing.F) {
	for _, s := range base64Cases {
		f.Add(s)
	}
	f.Fuzz(checkBase64Text)
}

func checkBase64Text(t *testing.T, s string) {
	_, err := base64.StdEncoding.DecodeString(s)
	ok, lineBreaks := Base64Text(s)
	if ok != (err == nil) {
		t.Errorf("Base64Text(%q) = %v; DecodeString error: %v", s, ok, err)
	}
	if want := strings.ContainsAny(s, "\r\n"); ok && lineBreaks != want {
		t.Errorf("Base64Text(%q) line breaks = %v, want %v", s, lineBreaks, want)
	}
}

// BenchmarkBase64Text measures the check on a 1 MB image.
func BenchmarkBase64Text(b *testing.B) {
	s := base64.StdEncoding.EncodeToString(make([]byte, 768<<10)) // 1 MiB of text
	b.SetBytes(int64(len(s)))
	b.ReportAllocs()
	for b.Loop() {
		if ok, _ := Base64Text(s); !ok {
			b.Fatal("not valid")
		}
	}
}
