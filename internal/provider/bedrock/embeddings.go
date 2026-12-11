package bedrock

import (
	"context"
	"strconv"

	awsmiddleware "github.com/aws/aws-sdk-go-v2/aws/middleware"
	"github.com/aws/smithy-go/middleware"
	smithyhttp "github.com/aws/smithy-go/transport/http"

	"github.com/temikus/butter/internal/provider"
)

// Embeddings serves an OpenAI embeddings request through InvokeModel.
func (p *Provider) Embeddings(ctx context.Context, req *provider.EmbeddingRequest) (*provider.EmbeddingResponse, error) {
	_, _ = ctx, req
	return nil, notImplemented("embeddings")
}

// inputTokenCount reads the X-Amzn-Bedrock-Input-Token-Count header of an
// InvokeModel result, from its ResultMetadata.
func inputTokenCount(md middleware.Metadata) (int, bool) {
	resp, ok := awsmiddleware.GetRawResponse(md).(*smithyhttp.Response)
	if !ok || resp == nil {
		return 0, false
	}
	n, err := strconv.Atoi(resp.Header.Get("X-Amzn-Bedrock-Input-Token-Count"))
	if err != nil {
		return 0, false
	}
	return n, true
}
