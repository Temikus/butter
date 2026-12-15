package bedrock

import (
	"io"
	"net/http"

	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
)

// eofSafeClient works around aws/smithy-go#719 and #751: after the SDK
// closes a request body, its WriteTo returns io.EOF, and net/http then
// closes the connection under the reply. Remove this once smithy-go's
// safeWriteToReadCloser.WriteTo returns nil there.
type eofSafeClient struct{ next bedrockruntime.HTTPClient }

func (c eofSafeClient) Do(req *http.Request) (*http.Response, error) {
	if _, ok := req.Body.(io.WriterTo); ok {
		req.Body = eofSafeBody{req.Body}
	}
	return c.next.Do(req)
}

type eofSafeBody struct{ io.ReadCloser }

func (b eofSafeBody) WriteTo(w io.Writer) (int64, error) {
	wt, ok := b.ReadCloser.(io.WriterTo)
	if !ok { // Do wraps only bodies that have WriteTo
		return io.Copy(w, b.ReadCloser)
	}
	n, err := wt.WriteTo(w)
	if err == io.EOF {
		err = nil
	}
	return n, err
}
