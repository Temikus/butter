package oaichat

import (
	"fmt"
	"strings"
)

// DataURI reads a base64 data URI image: png, jpeg (image/jpg reads as
// image/jpeg), gif or webp. data is the base64 text, not checked here.
// Remote URLs are refused.
func (u *ImageURL) DataURI() (mediaType, data string, err error) {
	if u == nil {
		return "", "", badRequest("image_url part has no image_url")
	}
	rest, ok := strings.CutPrefix(u.URL, "data:")
	if !ok {
		return "", "", badRequest("remote image URLs are not supported; send the image as a base64 data URI")
	}
	meta, data, ok := strings.Cut(rest, ",")
	mime, isBase64 := strings.CutSuffix(meta, ";base64")
	if !ok || !isBase64 {
		return "", "", badRequest("image data URI must be base64")
	}
	switch mime {
	case "image/png", "image/jpeg", "image/gif", "image/webp":
		return mime, data, nil
	case "image/jpg":
		return "image/jpeg", data, nil
	}
	return "", "", badRequest(fmt.Sprintf("image type %q is not supported; use png, jpeg, gif or webp", mime))
}
