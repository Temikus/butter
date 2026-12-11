package bedrock

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"strconv"
	"sync"
	"sync/atomic"

	"github.com/aws/aws-sdk-go-v2/aws"
	awsmiddleware "github.com/aws/aws-sdk-go-v2/aws/middleware"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/smithy-go/middleware"
	smithyhttp "github.com/aws/smithy-go/transport/http"

	"github.com/temikus/butter/internal/provider"
)

const (
	// cohereMaxInputs is Cohere Embed's texts-per-call limit on Bedrock.
	cohereMaxInputs = 96
	// titanMaxInputs caps the Titan fan-out per request; it is OpenAI's
	// own input-array limit.
	titanMaxInputs = 2048
	// titanConcurrency bounds the Titan calls one request has in flight.
	titanConcurrency = 8
)

// Embeddings serves an OpenAI embeddings request through InvokeModel:
// one call with every input for Cohere Embed, one call per input for
// Titan Text Embeddings v2.
func (p *Provider) Embeddings(ctx context.Context, req *provider.EmbeddingRequest) (*provider.EmbeddingResponse, error) {
	m, err := p.resolveModel(req.Model)
	if err != nil {
		return nil, err
	}
	call, err := buildEmbedCall(req.RawBody, m)
	if err != nil {
		return nil, err
	}
	var (
		vecs   []json.RawMessage
		tokens int
	)
	if m.family == familyTitanEmbedV2 {
		vecs, tokens, err = titanEmbed(ctx, m, call.bodies)
	} else {
		vecs, tokens, err = cohereEmbed(ctx, m, call.bodies[0], call.n)
	}
	if err != nil {
		return nil, err
	}
	body, err := appendEmbeddingsBody(m.alias, vecs, tokens, call.base64)
	if err != nil {
		return nil, embedBadGateway("%v", err)
	}
	return &provider.EmbeddingResponse{
		RawBody:    body,
		StatusCode: http.StatusOK,
		Headers:    http.Header{"Content-Type": []string{"application/json"}},
	}, nil
}

// embedCall is the InvokeModel bodies for one request: one for Cohere, one
// per input for Titan.
type embedCall struct {
	bodies [][]byte
	n      int  // inputs
	base64 bool // the client asked for base64 vectors
}

// buildEmbedCall reads input, input_type, dimensions and encoding_format
// from an OpenAI embeddings body, in one parse; other fields are ignored.
// Input strings are copied as JSON literals, without decoding.
func buildEmbedCall(raw []byte, m *model) (*embedCall, error) {
	if err := checkEmbedFamily(m); err != nil {
		return nil, err
	}
	var in struct {
		Input          json.RawMessage `json:"input"`
		InputType      json.RawMessage `json:"input_type"`
		Dimensions     json.RawMessage `json:"dimensions"`
		EncodingFormat json.RawMessage `json:"encoding_format"`
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		return nil, embedBadRequest("request body must be a JSON object")
	}
	inputs, err := embedInputs(in.Input)
	if err != nil {
		return nil, err
	}
	if err := checkEmbedCount(m, len(inputs)); err != nil {
		return nil, err
	}
	dims, err := embedDimensions(in.Dimensions, m)
	if err != nil {
		return nil, err
	}
	var format string
	if len(in.EncodingFormat) > 0 && in.EncodingFormat[0] == '"' {
		_ = json.Unmarshal(in.EncodingFormat, &format)
	}
	call := &embedCall{n: len(inputs), base64: format == "base64" && !m.drops("encoding_format")}

	if m.family == familyTitanEmbedV2 {
		call.bodies = titanBodies(inputs, dims)
		return call, nil
	}
	inputType := json.RawMessage(`"search_document"`)
	if !embedNull(in.InputType) && !m.drops("input_type") {
		if in.InputType[0] != '"' {
			return nil, embedBadRequest("input_type must be a string")
		}
		inputType = in.InputType
	}
	call.bodies = [][]byte{cohereBody(inputs, inputType, dims)}
	return call, nil
}

func checkEmbedFamily(m *model) error {
	switch m.family {
	case familyCohereEmbedV3, familyCohereEmbedV4, familyTitanEmbedV2:
		return nil
	case familyClaude, familyNova:
		return embedBadRequest("model %q is a %s model and has no embeddings", m.alias, m.family)
	}
	return embedBadRequest("model %q has no known embeddings format: set id to the foundation model ID, such as cohere.embed-v4:0 or amazon.titan-embed-text-v2:0", m.alias)
}

func checkEmbedCount(m *model, n int) error {
	if m.family == familyTitanEmbedV2 {
		if n > titanMaxInputs {
			return embedBadRequest("Titan Text Embeddings takes at most %d inputs per request", titanMaxInputs)
		}
		return nil
	}
	if n > cohereMaxInputs {
		return embedBadRequest("Cohere Embed takes at most %d inputs per request", cohereMaxInputs)
	}
	return nil
}

// embedDimensions returns the requested dimensions, or 0 when absent or
// dropped. Cohere Embed v3 has a fixed size, so it takes none.
func embedDimensions(raw json.RawMessage, m *model) (int, error) {
	if embedNull(raw) || m.drops("dimensions") {
		return 0, nil
	}
	if m.family == familyCohereEmbedV3 {
		return 0, embedBadRequest("Cohere Embed v3 does not take dimensions; list it in the alias's drop_params to ignore it")
	}
	dims := 0
	if json.Unmarshal(raw, &dims) != nil || dims <= 0 {
		return 0, embedBadRequest("dimensions must be a positive integer")
	}
	return dims, nil
}

// embedInputs returns each input string as a raw JSON literal.
func embedInputs(raw json.RawMessage) ([]json.RawMessage, error) {
	const notStrings = "input must be a string or an array of strings; Bedrock embeddings do not take token arrays"
	switch {
	case len(raw) > 0 && raw[0] == '"':
		return []json.RawMessage{raw}, nil
	case len(raw) > 0 && raw[0] == '[':
		var inputs []json.RawMessage
		if err := json.Unmarshal(raw, &inputs); err != nil {
			return nil, embedBadRequest("input is not valid JSON")
		}
		if len(inputs) == 0 {
			return nil, embedBadRequest("input must not be an empty array")
		}
		for _, s := range inputs {
			if len(s) == 0 || s[0] != '"' {
				return nil, embedBadRequest(notStrings)
			}
		}
		return inputs, nil
	default:
		return nil, embedBadRequest(notStrings)
	}
}

// cohereBody is {"texts":[...],"input_type":...,"output_dimension":N}.
// Embed v3 and v4 share it; only v4 gets output_dimension.
func cohereBody(inputs []json.RawMessage, inputType json.RawMessage, dims int) []byte {
	size := len(`{"texts":[],"input_type":,"output_dimension":}`) + len(inputType) + 20
	for _, s := range inputs {
		size += len(s) + 1
	}
	out := make([]byte, 0, size)
	out = append(out, `{"texts":[`...)
	for i, s := range inputs {
		if i > 0 {
			out = append(out, ',')
		}
		out = append(out, s...)
	}
	out = append(out, `],"input_type":`...)
	out = append(out, inputType...)
	if dims > 0 {
		out = append(out, `,"output_dimension":`...)
		out = strconv.AppendInt(out, int64(dims), 10)
	}
	return append(out, '}')
}

// titanBodies is one {"inputText":...,"dimensions":N} per input, all cut
// from one buffer.
func titanBodies(inputs []json.RawMessage, dims int) [][]byte {
	per := len(`{"inputText":,"dimensions":}`) + 20
	size := 0
	for _, s := range inputs {
		size += per + len(s)
	}
	buf := make([]byte, 0, size)
	bodies := make([][]byte, len(inputs))
	for i, s := range inputs {
		start := len(buf)
		buf = append(buf, `{"inputText":`...)
		buf = append(buf, s...)
		if dims > 0 {
			buf = append(buf, `,"dimensions":`...)
			buf = strconv.AppendInt(buf, int64(dims), 10)
		}
		buf = append(buf, '}')
		bodies[i] = buf[start:len(buf):len(buf)]
	}
	return bodies
}

func invokeEmbed(ctx context.Context, m *model, body []byte) (*bedrockruntime.InvokeModelOutput, error) {
	out, err := m.client.InvokeModel(ctx, &bedrockruntime.InvokeModelInput{
		ModelId:     aws.String(m.modelID),
		Body:        body,
		ContentType: aws.String("application/json"),
		Accept:      aws.String("application/json"),
	})
	if err != nil {
		return nil, awsError(err)
	}
	return out, nil
}

// cohereEmbed makes the one Cohere call. Cohere's body has no token count,
// so prompt tokens come from the response header (0 when absent).
func cohereEmbed(ctx context.Context, m *model, body []byte, n int) ([]json.RawMessage, int, error) {
	out, err := invokeEmbed(ctx, m, body)
	if err != nil {
		return nil, 0, err
	}
	vecs, err := cohereVectorsFrom(out.Body, n)
	if err != nil {
		return nil, 0, embedBadGateway("%v", err)
	}
	tokens, _ := inputTokenCount(out.ResultMetadata)
	return vecs, tokens, nil
}

// cohereVectorsFrom reads n float vectors from a Cohere reply. embeddings
// is an array of vectors (embeddings_floats) or, when embedding_types was
// sent, an object whose "float" key holds them (embeddings_by_type).
func cohereVectorsFrom(body []byte, n int) ([]json.RawMessage, error) {
	var r struct {
		Embeddings json.RawMessage `json:"embeddings"`
	}
	if err := json.Unmarshal(body, &r); err != nil {
		return nil, fmt.Errorf("embeddings response is not valid JSON: %v", err)
	}
	var vecs []json.RawMessage
	switch {
	case len(r.Embeddings) > 0 && r.Embeddings[0] == '[':
		// Unmarshal has validated the array; splitting it in place avoids a
		// second scan and a copy of every vector.
		vecs = splitArray(r.Embeddings, n)
	case len(r.Embeddings) > 0 && r.Embeddings[0] == '{':
		var byType struct {
			Float []json.RawMessage `json:"float"`
		}
		if err := json.Unmarshal(r.Embeddings, &byType); err != nil {
			return nil, fmt.Errorf("embeddings: %v", err)
		}
		vecs = byType.Float
	default:
		return nil, fmt.Errorf("embeddings response has no embeddings")
	}
	if len(vecs) != n {
		return nil, fmt.Errorf("embeddings response has %d vectors for %d inputs", len(vecs), n)
	}
	for i, v := range vecs {
		if len(v) == 0 || v[0] != '[' {
			return nil, fmt.Errorf("embedding %d is not an array", i)
		}
	}
	return vecs, nil
}

// splitArray returns the elements of raw, a JSON array that encoding/json
// has already validated, as subslices of raw. n sizes the result. On
// invalid input it returns some subslices but does not panic.
func splitArray(raw []byte, n int) []json.RawMessage {
	out := make([]json.RawMessage, 0, n)
	i := embedSkipSpace(raw, 0)
	if i >= len(raw) || raw[i] != '[' {
		return out
	}
	for i++; ; {
		i = embedSkipSpace(raw, i)
		if i >= len(raw) || raw[i] == ']' {
			return out
		}
		end := embedSkipValue(raw, i)
		if end <= i {
			return out
		}
		out = append(out, raw[i:end:end])
		i = embedSkipSpace(raw, end)
		if i < len(raw) && raw[i] == ',' {
			i++
		}
	}
}

func embedSkipSpace(b []byte, i int) int {
	for i < len(b) && (b[i] == ' ' || b[i] == '\t' || b[i] == '\n' || b[i] == '\r') {
		i++
	}
	return i
}

// embedSkipValue returns the index just past the value at i, or len(b) when
// the value does not end.
func embedSkipValue(b []byte, i int) int {
	switch b[i] {
	case '"':
		return embedSkipString(b, i)
	case '[', '{':
		return embedSkipContainer(b, i)
	}
	// A number, true, false or null runs to the next delimiter.
	for i < len(b) {
		switch b[i] {
		case ',', ']', '}', ' ', '\t', '\n', '\r':
			return i
		}
		i++
	}
	return i
}

// embedSkipContainer returns the index just past the array or object at i.
func embedSkipContainer(b []byte, i int) int {
	depth := 0
	for i < len(b) {
		switch b[i] {
		case '"':
			i = embedSkipString(b, i)
			continue
		case '[', '{':
			depth++
		case ']', '}':
			if depth--; depth == 0 {
				return i + 1
			}
		}
		i++
	}
	return len(b)
}

// embedSkipString returns the index just past the string that opens at i.
func embedSkipString(b []byte, i int) int {
	for i++; i < len(b); i++ {
		switch b[i] {
		case '\\':
			i++
		case '"':
			return i + 1
		}
	}
	return len(b)
}

// titanEmbed makes one call per input, at most titanConcurrency at a time,
// and keeps input order. The first failure cancels the calls in flight and
// fails the request.
func titanEmbed(ctx context.Context, m *model, bodies [][]byte) ([]json.RawMessage, int, error) {
	if len(bodies) == 1 {
		v, tokens, err := titanEmbedOne(ctx, m, bodies[0])
		if err != nil {
			return nil, 0, err
		}
		return []json.RawMessage{v}, tokens, nil
	}

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	vecs := make([]json.RawMessage, len(bodies))
	tokens := make([]int, len(bodies))
	var (
		next  atomic.Int64
		wg    sync.WaitGroup
		mu    sync.Mutex
		first error
	)
	fail := func(err error) {
		mu.Lock()
		if first == nil {
			first = err
			cancel()
		}
		mu.Unlock()
	}
	for range min(len(bodies), titanConcurrency) {
		wg.Go(func() {
			for {
				i := int(next.Add(1) - 1)
				if i >= len(bodies) {
					return
				}
				if err := ctx.Err(); err != nil {
					fail(err)
					return
				}
				v, n, err := titanEmbedOne(ctx, m, bodies[i])
				if err != nil {
					fail(err)
					return
				}
				vecs[i], tokens[i] = v, n
			}
		})
	}
	wg.Wait()
	if first != nil {
		return nil, 0, first
	}
	sum := 0
	for _, n := range tokens {
		sum += n
	}
	return vecs, sum, nil
}

// titanEmbedOne embeds one input. Tokens come from inputTextTokenCount,
// else the response header.
func titanEmbedOne(ctx context.Context, m *model, body []byte) (json.RawMessage, int, error) {
	out, err := invokeEmbed(ctx, m, body)
	if err != nil {
		return nil, 0, err
	}
	v, tokens, err := titanVectorFrom(out.Body)
	if err != nil {
		return nil, 0, embedBadGateway("%v", err)
	}
	if tokens < 0 {
		tokens, _ = inputTokenCount(out.ResultMetadata)
	}
	return v, tokens, nil
}

// titanVectorFrom reads a Titan v2 reply's float vector, from embedding or
// else embeddingsByType.float. tokens is -1 when inputTextTokenCount is absent.
func titanVectorFrom(body []byte) (json.RawMessage, int, error) {
	// embeddingsByType repeats the vector; it is decoded only when
	// embedding is absent.
	var r struct {
		Embedding           json.RawMessage `json:"embedding"`
		InputTextTokenCount *int            `json:"inputTextTokenCount"`
	}
	if err := json.Unmarshal(body, &r); err != nil {
		return nil, 0, fmt.Errorf("embeddings response is not valid JSON: %v", err)
	}
	tokens := -1
	if r.InputTextTokenCount != nil {
		tokens = *r.InputTextTokenCount
	}
	if len(r.Embedding) > 0 && r.Embedding[0] == '[' {
		return r.Embedding, tokens, nil
	}
	var byType struct {
		EmbeddingsByType struct {
			Float json.RawMessage `json:"float"`
		} `json:"embeddingsByType"`
	}
	_ = json.Unmarshal(body, &byType)
	if v := byType.EmbeddingsByType.Float; len(v) > 0 && v[0] == '[' {
		return v, tokens, nil
	}
	return nil, 0, fmt.Errorf("embeddings response has no float embedding")
}

// appendEmbeddingsBody builds the OpenAI embeddings body. Vectors are
// copied as bytes, or with b64 encoded as OpenAI does.
func appendEmbeddingsBody(alias string, vecs []json.RawMessage, tokens int, b64 bool) ([]byte, error) {
	name, err := json.Marshal(alias)
	if err != nil {
		return nil, err
	}
	size := len(`{"object":"list","data":[],"model":,"usage":{"prompt_tokens":,"total_tokens":}}`) + len(name) + 40
	for _, v := range vecs {
		size += len(`{"object":"embedding","index":,"embedding":},`) + 10 + len(v)
	}
	out := make([]byte, 0, size)
	out = append(out, `{"object":"list","data":[`...)
	var enc base64Vectors
	for i, v := range vecs {
		if i > 0 {
			out = append(out, ',')
		}
		out = append(out, `{"object":"embedding","index":`...)
		out = strconv.AppendInt(out, int64(i), 10)
		out = append(out, `,"embedding":`...)
		if b64 {
			if out, err = enc.append(out, v); err != nil {
				return nil, fmt.Errorf("embedding %d: %v", i, err)
			}
		} else {
			out = append(out, v...)
		}
		out = append(out, '}')
	}
	out = append(out, `],"model":`...)
	out = append(out, name...)
	out = append(out, `,"usage":{"prompt_tokens":`...)
	out = strconv.AppendInt(out, int64(tokens), 10)
	out = append(out, `,"total_tokens":`...)
	out = strconv.AppendInt(out, int64(tokens), 10)
	return append(out, `}}`...), nil
}

// base64Vectors encodes vectors for encoding_format base64, reusing its
// buffers from one vector to the next.
type base64Vectors struct {
	fs  []float32
	buf []byte
}

// append appends values as a JSON string holding base64 of little-endian
// float32, the bytes OpenAI returns for encoding_format base64.
func (e *base64Vectors) append(out []byte, values json.RawMessage) ([]byte, error) {
	// One float per comma, plus one: sized once, so Unmarshal does not grow it.
	if n := bytes.Count(values, []byte{','}) + 1; cap(e.fs) < n {
		e.fs = make([]float32, 0, n)
	}
	fs := e.fs[:0]
	if err := json.Unmarshal(values, &fs); err != nil {
		return nil, fmt.Errorf("not a float array: %v", err)
	}
	e.fs = fs
	if cap(e.buf) < 4*len(fs) {
		e.buf = make([]byte, 4*len(fs))
	}
	buf := e.buf[:4*len(fs)]
	for i, f := range fs {
		binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(f))
	}
	out = append(out, '"')
	out = base64.StdEncoding.AppendEncode(out, buf)
	return append(out, '"'), nil
}

func embedNull(raw json.RawMessage) bool {
	return len(raw) == 0 || string(raw) == "null"
}

func embedBadRequest(format string, args ...any) error {
	return &provider.ProviderError{StatusCode: http.StatusBadRequest, Message: "bedrock: " + fmt.Sprintf(format, args...)}
}

func embedBadGateway(format string, args ...any) error {
	return &provider.ProviderError{StatusCode: http.StatusBadGateway, Message: "bedrock: " + fmt.Sprintf(format, args...)}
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
