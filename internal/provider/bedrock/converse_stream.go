package bedrock

import (
	"context"

	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"

	"github.com/temikus/butter/internal/provider"
)

// newConverseStream wraps a ConverseStream result of alias m as OpenAI
// chunks. includeUsage adds the final usage chunk. ctx is the request's
// context. The returned stream owns out's event stream and closes it.
func newConverseStream(ctx context.Context, out *bedrockruntime.ConverseStreamOutput, m *model, includeUsage bool) (provider.Stream, error) {
	_, _, _, _ = ctx, out, m, includeUsage
	return nil, notImplemented("chat stream translation")
}
