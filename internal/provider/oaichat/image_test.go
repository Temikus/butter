package oaichat

import "testing"

func TestDataURI(t *testing.T) {
	ok := []struct{ url, mediaType, data string }{
		{"data:image/png;base64,iVBORw0KGgo=", "image/png", "iVBORw0KGgo="},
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
