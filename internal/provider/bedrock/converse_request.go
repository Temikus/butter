package bedrock

import (
	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
)

// converseRequest holds the fields ConverseInput and ConverseStreamInput
// share, built from one OpenAI request.
type converseRequest struct {
	Messages                          []types.Message
	System                            []types.SystemContentBlock
	InferenceConfig                   *types.InferenceConfiguration
	ToolConfig                        *types.ToolConfiguration
	OutputConfig                      *types.OutputConfig
	AdditionalModelRequestFields      document.Interface
	AdditionalModelResponseFieldPaths []string
	// IncludeUsage is stream_options.include_usage: the stream ends with a
	// usage chunk.
	IncludeUsage bool
}

// buildConverseRequest translates an OpenAI chat body for alias m. A
// request butter cannot translate is a 400 ProviderError.
func buildConverseRequest(body []byte, m *model) (*converseRequest, error) {
	_, _ = body, m
	return nil, notImplemented("chat request translation")
}

func (r *converseRequest) converseInput(modelID string) *bedrockruntime.ConverseInput {
	return &bedrockruntime.ConverseInput{
		ModelId:                           aws.String(modelID),
		Messages:                          r.Messages,
		System:                            r.System,
		InferenceConfig:                   r.InferenceConfig,
		ToolConfig:                        r.ToolConfig,
		OutputConfig:                      r.OutputConfig,
		AdditionalModelRequestFields:      r.AdditionalModelRequestFields,
		AdditionalModelResponseFieldPaths: r.AdditionalModelResponseFieldPaths,
	}
}

func (r *converseRequest) converseStreamInput(modelID string) *bedrockruntime.ConverseStreamInput {
	return &bedrockruntime.ConverseStreamInput{
		ModelId:                           aws.String(modelID),
		Messages:                          r.Messages,
		System:                            r.System,
		InferenceConfig:                   r.InferenceConfig,
		ToolConfig:                        r.ToolConfig,
		OutputConfig:                      r.OutputConfig,
		AdditionalModelRequestFields:      r.AdditionalModelRequestFields,
		AdditionalModelResponseFieldPaths: r.AdditionalModelResponseFieldPaths,
	}
}
