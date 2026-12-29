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
	scheme, rest, ok := strings.Cut(u.URL, ":")
	if !ok || !strings.EqualFold(scheme, "data") {
		return "", "", badRequest("remote image URLs are not supported; send the image as a base64 data URI")
	}
	meta, data, ok := strings.Cut(rest, ",")
	mime, isBase64 := strings.CutSuffix(meta, ";base64")
	if !ok || !isBase64 {
		return "", "", badRequest("image data URI must be base64")
	}
	mediaType = strings.ToLower(mime)
	switch mediaType {
	case "image/png", "image/jpeg", "image/gif", "image/webp":
		return mediaType, data, nil
	case "image/jpg":
		return "image/jpeg", data, nil
	}
	return "", "", badRequest(fmt.Sprintf("image type %q is not supported; use png, jpeg, gif or webp", mime))
}

// base64Class sorts the bytes of standard base64 text.
var base64Class = func() (t [256]uint8) {
	for _, c := range "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/" {
		t[c] = b64Alphabet
	}
	t['='], t['\r'], t['\n'] = b64Pad, b64LineBreak, b64LineBreak
	return t
}()

const (
	b64Invalid uint8 = iota
	b64Alphabet
	b64Pad
	b64LineBreak
)

// Base64Text reports whether base64.StdEncoding.DecodeString accepts s,
// without decoding it. That function skips CR and LF, so lineBreaks
// reports whether s has any; a caller that sends s on must remove them.
func Base64Text(s string) (ok, lineBreaks bool) {
	i := 0
	for i < len(s) && base64Class[s[i]] == b64Alphabet {
		i++ // fast path: text with no padding or line breaks
	}
	if i == len(s) {
		return i%4 == 0, false
	}
	n, padAt, pad := i, 0, 0 // n counts bytes other than CR and LF
	for ; i < len(s); i++ {
		switch base64Class[s[i]] {
		case b64Alphabet:
			if pad > 0 {
				return false, lineBreaks // data after padding
			}
			n++
		case b64Pad:
			if pad == 0 {
				if n%4 < 2 {
					return false, lineBreaks
				}
				padAt = n % 4
			}
			pad++
			n++
		case b64LineBreak:
			lineBreaks = true
		default:
			return false, lineBreaks
		}
	}
	return n%4 == 0 && (pad == 0 || pad == 4-padAt), lineBreaks
}
