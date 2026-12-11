package bedrock

import "github.com/aws/aws-sdk-go-v2/service/bedrockruntime"

// translateConverseResponse builds the OpenAI chat.completion body for a
// Converse result of alias m.
func translateConverseResponse(out *bedrockruntime.ConverseOutput, m *model) ([]byte, error) {
	_, _ = out, m
	return nil, notImplemented("chat response translation")
}
