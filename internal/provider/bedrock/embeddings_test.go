package bedrock

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
)

// Fixtures follow the InvokeModel bodies in the Bedrock user guide's
// model-parameters pages for Cohere Embed v3, Cohere Embed v4 and Titan
// Text Embeddings; vectors are shortened to 4 values.
func embedFixture(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

var embedModels = map[string]ModelConfig{
	"cohere-v3": {ID: "cohere.embed-english-v3"},
	"cohere-v4": {ID: "cohere.embed-v4:0"},
	"titan":     {ID: "amazon.titan-embed-text-v2:0"},
	"claude":    {ID: "us.anthropic.claude-sonnet-5-5"},
	"nova":      {ID: "amazon.nova-2-lite-v1:0"},
	"other":     {ID: "meta.llama4-maverick-17b-instruct-v1:0"},
	"cohere-v4-drop": {
		ID:         "cohere.embed-v4:0",
		DropParams: []string{"encoding_format", "dimensions", "input_type"},
	},
	"cohere-v3-drop": {ID: "cohere.embed-multilingual-v3", DropParams: []string{"dimensions"}},
	"cohere-v4-west": {ID: "cohere.embed-v4:0", InferenceProfile: testProfileARN, Region: "us-west-2"},
}

// replyWithTokens is a fixture reply carrying the input-token-count header.
func replyWithTokens(body []byte, tokens int) bedrocktest.Reply {
	return bedrocktest.Reply{
		Body:   body,
		Header: http.Header{"X-Amzn-Bedrock-Input-Token-Count": {strconv.Itoa(tokens)}},
	}
}

type embedOut struct {
	Object string `json:"object"`
	Model  string `json:"model"`
	Data   []struct {
		Object    string          `json:"object"`
		Index     int             `json:"index"`
		Embedding json.RawMessage `json:"embedding"`
	} `json:"data"`
	Usage struct {
		PromptTokens int `json:"prompt_tokens"`
		TotalTokens  int `json:"total_tokens"`
	} `json:"usage"`
}

func embed(t *testing.T, p *Provider, body string) embedOut {
	t.Helper()
	var req struct {
		Model string `json:"model"`
	}
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatal(err)
	}
	resp, err := p.Embeddings(context.Background(), &provider.EmbeddingRequest{Model: req.Model, RawBody: []byte(body)})
	if err != nil {
		t.Fatalf("Embeddings: %v", err)
	}
	if resp.StatusCode != http.StatusOK || resp.Headers.Get("Content-Type") != "application/json" {
		t.Errorf("status %d, headers %v", resp.StatusCode, resp.Headers)
	}
	var out embedOut
	if err := json.Unmarshal(resp.RawBody, &out); err != nil {
		t.Fatalf("response is not JSON: %v\n%s", err, resp.RawBody)
	}
	if out.Object != "list" || out.Model != req.Model {
		t.Errorf("object %q, model %q; want list, %q", out.Object, out.Model, req.Model)
	}
	for i, d := range out.Data {
		if d.Object != "embedding" || d.Index != i {
			t.Errorf("data[%d]: object %q, index %d", i, d.Object, d.Index)
		}
	}
	if out.Usage.TotalTokens != out.Usage.PromptTokens {
		t.Errorf("total_tokens %d != prompt_tokens %d", out.Usage.TotalTokens, out.Usage.PromptTokens)
	}
	return out
}

func embedFloats(t *testing.T, raw json.RawMessage) []float64 {
	t.Helper()
	var f []float64
	if err := json.Unmarshal(raw, &f); err != nil {
		t.Fatalf("embedding %s is not a float array: %v", raw, err)
	}
	return f
}

// cohereVectors reads the float vectors of a Cohere fixture, in either
// response shape.
func cohereVectors(t *testing.T, body []byte) [][]float64 {
	t.Helper()
	var r struct {
		Embeddings json.RawMessage `json:"embeddings"`
	}
	if err := json.Unmarshal(body, &r); err != nil {
		t.Fatal(err)
	}
	var v [][]float64
	if r.Embeddings[0] == '{' {
		var byType struct {
			Float [][]float64 `json:"float"`
		}
		if err := json.Unmarshal(r.Embeddings, &byType); err != nil {
			t.Fatal(err)
		}
		return byType.Float
	}
	if err := json.Unmarshal(r.Embeddings, &v); err != nil {
		t.Fatal(err)
	}
	return v
}

func embedFloatsEqual(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func onlyEmbedCall(t *testing.T, s *bedrocktest.Server) bedrocktest.Call {
	t.Helper()
	c := s.Calls()
	if len(c) != 1 {
		t.Fatalf("upstream calls = %d, want 1", len(c))
	}
	return c[0]
}

func TestEmbeddingsCohere(t *testing.T) {
	tests := []struct {
		name, body, reqFixture, respFixture, modelID string
	}{
		{
			name:        "v4 with input_type and dimensions",
			body:        `{"model":"cohere-v4","input":["hello world","this is a test"],"input_type":"search_query","dimensions":256,"user":"u1"}`,
			reqFixture:  "embed-cohere-v4-request.json",
			respFixture: "embed-cohere-v4-response.json",
			modelID:     "cohere.embed-v4:0",
		},
		{
			name:        "v4 embeddings_by_type reply",
			body:        `{"model":"cohere-v4","input":["hello world","this is a test"],"input_type":"search_query","dimensions":256}`,
			reqFixture:  "embed-cohere-v4-request.json",
			respFixture: "embed-cohere-v4-response-by-type.json",
			modelID:     "cohere.embed-v4:0",
		},
		{
			name:        "v3 default input_type",
			body:        `{"model":"cohere-v3","input":["hello world","this is a test"],"encoding_format":"float"}`,
			reqFixture:  "embed-cohere-v3-request.json",
			respFixture: "embed-cohere-v3-response.json",
			modelID:     "cohere.embed-english-v3",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			reply := embedFixture(t, tt.respFixture)
			s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply { return replyWithTokens(reply, 7) })
			p := mockProvider(t, s, Config{Models: embedModels})
			out := embed(t, p, tt.body)

			c := onlyEmbedCall(t, s)
			if c.Operation != bedrocktest.OpInvokeModel || c.ModelID != tt.modelID || c.Region != "us-east-1" {
				t.Errorf("call = %s %q in %q", c.Operation, c.ModelID, c.Region)
			}
			if want := bytes.TrimSpace(embedFixture(t, tt.reqFixture)); !bytes.Equal(c.Body, want) {
				t.Errorf("upstream body\n got %s\nwant %s", c.Body, want)
			}
			if ct := c.Header.Get("Content-Type"); ct != "application/json" {
				t.Errorf("Content-Type %q", ct)
			}
			want := cohereVectors(t, reply)
			if len(out.Data) != len(want) {
				t.Fatalf("%d embeddings, want %d", len(out.Data), len(want))
			}
			for i, d := range out.Data {
				if got := embedFloats(t, d.Embedding); !embedFloatsEqual(got, want[i]) {
					t.Errorf("data[%d] = %v, want %v", i, got, want[i])
				}
			}
			if out.Usage.PromptTokens != 7 {
				t.Errorf("prompt_tokens %d, want 7 from the header", out.Usage.PromptTokens)
			}
		})
	}
}

func TestEmbeddingsCohereStringInputNoHeader(t *testing.T) {
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.JSON(`{"id":"x","embeddings":[[1.5,-2]],"response_type":"embeddings_floats","texts":["hi"]}`)
	})
	p := mockProvider(t, s, Config{Models: embedModels})
	out := embed(t, p, `{"model":"cohere-v4","input":"hi"}`)
	if want := `{"texts":["hi"],"input_type":"search_document"}`; string(onlyEmbedCall(t, s).Body) != want {
		t.Errorf("upstream body %s, want %s", onlyEmbedCall(t, s).Body, want)
	}
	if len(out.Data) != 1 || !embedFloatsEqual(embedFloats(t, out.Data[0].Embedding), []float64{1.5, -2}) {
		t.Errorf("data = %+v", out.Data)
	}
	if out.Usage.PromptTokens != 0 {
		t.Errorf("prompt_tokens %d without a header, want 0", out.Usage.PromptTokens)
	}
}

// decodeBase64Vector reads the OpenAI base64 form: little-endian float32.
func decodeBase64Vector(t *testing.T, raw json.RawMessage) []float32 {
	t.Helper()
	var s string
	if err := json.Unmarshal(raw, &s); err != nil {
		t.Fatalf("embedding %s is not a string: %v", raw, err)
	}
	b, err := base64.StdEncoding.DecodeString(s)
	if err != nil || len(b)%4 != 0 {
		t.Fatalf("embedding %q: %v, %d bytes", s, err, len(b))
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

func TestEmbeddingsBase64(t *testing.T) {
	cohere := embedFixture(t, "embed-cohere-v4-response.json")
	titan := embedFixture(t, "embed-titan-v2-response.json")
	s := bedrocktest.New(t, func(c bedrocktest.Call) bedrocktest.Reply {
		if strings.HasPrefix(c.ModelID, "amazon.") {
			return bedrocktest.Reply{Body: titan}
		}
		return replyWithTokens(cohere, 4)
	})
	p := mockProvider(t, s, Config{Models: embedModels})

	out := embed(t, p, `{"model":"cohere-v4","input":["a","b"],"encoding_format":"base64"}`)
	want := cohereVectors(t, cohere)
	for i, d := range out.Data {
		got := decodeBase64Vector(t, d.Embedding)
		if len(got) != len(want[i]) {
			t.Fatalf("data[%d]: %d values, want %d", i, len(got), len(want[i]))
		}
		for j := range got {
			if got[j] != float32(want[i][j]) {
				t.Errorf("data[%d][%d] = %v, want %v", i, j, got[j], float32(want[i][j]))
			}
		}
	}

	out = embed(t, p, `{"model":"titan","input":"a","encoding_format":"base64"}`)
	if got := decodeBase64Vector(t, out.Data[0].Embedding); len(got) != 4 || got[1] != float32(-0.0456) {
		t.Errorf("titan base64 = %v", got)
	}
}

func TestEmbeddingsDropParams(t *testing.T) {
	reply := embedFixture(t, "embed-cohere-v4-response.json")
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply { return bedrocktest.Reply{Body: reply} })
	p := mockProvider(t, s, Config{Models: embedModels})

	out := embed(t, p, `{"model":"cohere-v4-drop","input":["a","b"],"input_type":"search_query","dimensions":256,"encoding_format":"base64"}`)
	if want := `{"texts":["a","b"],"input_type":"search_document"}`; string(onlyEmbedCall(t, s).Body) != want {
		t.Errorf("upstream body %s, want %s", onlyEmbedCall(t, s).Body, want)
	}
	for i, d := range out.Data {
		if d.Embedding[0] != '[' {
			t.Errorf("data[%d] = %s, want a float array with encoding_format dropped", i, d.Embedding)
		}
	}

	// v3 has no output_dimension: dimensions is a 400 unless dropped.
	s2 := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.Reply{Body: embedFixture(t, "embed-cohere-v3-response.json")}
	})
	p2 := mockProvider(t, s2, Config{Models: embedModels})
	embed(t, p2, `{"model":"cohere-v3-drop","input":["a","b"],"dimensions":256}`)
	if want := `{"texts":["a","b"],"input_type":"search_document"}`; string(onlyEmbedCall(t, s2).Body) != want {
		t.Errorf("upstream body %s, want %s", onlyEmbedCall(t, s2).Body, want)
	}
}

// Provider-level drop_params apply to an alias that sets none.
func TestEmbeddingsProviderDropParams(t *testing.T) {
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.Reply{Body: embedFixture(t, "embed-cohere-v3-response.json")}
	})
	p := mockProvider(t, s, Config{Models: embedModels, DropParams: []string{"dimensions"}})
	embed(t, p, `{"model":"cohere-v3","input":["a","b"],"dimensions":256}`)
	if want := `{"texts":["a","b"],"input_type":"search_document"}`; string(onlyEmbedCall(t, s).Body) != want {
		t.Errorf("upstream body %s, want %s", onlyEmbedCall(t, s).Body, want)
	}
}

func TestEmbeddingsBadRequests(t *testing.T) {
	many := func(n int) string {
		in := make([]string, n)
		for i := range in {
			in[i] = `"x"`
		}
		return "[" + strings.Join(in, ",") + "]"
	}
	tests := []struct {
		name, body, want string
	}{
		{"not JSON", `{"model":"cohere-v4",`, "JSON object"},
		{"no input", `{"model":"cohere-v4"}`, "input must be"},
		{"null input", `{"model":"cohere-v4","input":null}`, "input must be"},
		{"number input", `{"model":"cohere-v4","input":3}`, "input must be"},
		{"token array", `{"model":"cohere-v4","input":[1,2,3]}`, "token arrays"},
		{"token arrays", `{"model":"titan","input":[[1,2],[3]]}`, "token arrays"},
		{"mixed array", `{"model":"cohere-v4","input":["a",1]}`, "token arrays"},
		{"empty array", `{"model":"cohere-v4","input":[]}`, "empty"},
		{"cohere over 96", `{"model":"cohere-v4","input":` + many(97) + `}`, "at most 96"},
		{"titan over limit", `{"model":"titan","input":` + many(titanMaxInputs+1) + `}`, fmt.Sprintf("at most %d", titanMaxInputs)},
		{"dimensions zero", `{"model":"cohere-v4","input":"a","dimensions":0}`, "dimensions"},
		{"dimensions string", `{"model":"titan","input":"a","dimensions":"256"}`, "dimensions"},
		{"dimensions on v3", `{"model":"cohere-v3","input":"a","dimensions":256}`, "drop_params"},
		{"input_type not string", `{"model":"cohere-v4","input":"a","input_type":1}`, "input_type"},
		{"claude alias", `{"model":"claude","input":"a"}`, "no embeddings"},
		{"nova alias", `{"model":"nova","input":"a"}`, "no embeddings"},
		{"unknown family", `{"model":"other","input":"a"}`, "set id"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := bedrocktest.New(t, nil)
			p := mockProvider(t, s, Config{Models: embedModels})
			var req struct {
				Model string `json:"model"`
			}
			_ = json.Unmarshal([]byte(tt.body), &req)
			if req.Model == "" {
				req.Model = "cohere-v4"
			}
			_, err := p.Embeddings(context.Background(), &provider.EmbeddingRequest{Model: req.Model, RawBody: []byte(tt.body)})
			var pe *provider.ProviderError
			if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadRequest || !strings.Contains(pe.Message, tt.want) {
				t.Fatalf("err = %v, want a 400 containing %q", err, tt.want)
			}
			if n := len(s.Calls()); n != 0 {
				t.Errorf("upstream calls = %d, want 0", n)
			}
		})
	}
}

func TestEmbeddingsUnlistedModel(t *testing.T) {
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.Reply{Body: embedFixture(t, "embed-cohere-v4-response.json")}
	})
	p := mockProvider(t, s, Config{})
	_, err := p.Embeddings(context.Background(), &provider.EmbeddingRequest{Model: "cohere.embed-v4:0", RawBody: []byte(`{"input":["a","b"]}`)})
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusNotFound {
		t.Fatalf("err = %v, want 404", err)
	}

	p = mockProvider(t, s, Config{AllowUnlistedModels: true})
	out := embed(t, p, `{"model":"cohere.embed-v4:0","input":["a","b"]}`)
	if len(out.Data) != 2 || onlyEmbedCall(t, s).ModelID != "cohere.embed-v4:0" {
		t.Errorf("data %d, call %+v", len(out.Data), onlyEmbedCall(t, s))
	}
}

func TestEmbeddingsInferenceProfileAndRegion(t *testing.T) {
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.Reply{Body: embedFixture(t, "embed-cohere-v4-response.json")}
	})
	p := mockProvider(t, s, Config{Models: embedModels})
	embed(t, p, `{"model":"cohere-v4-west","input":["a","b"],"dimensions":512}`)
	c := onlyEmbedCall(t, s)
	if c.ModelID != testProfileARN || c.Region != "us-west-2" {
		t.Errorf("call %q in %q, want the profile ARN in us-west-2", c.ModelID, c.Region)
	}
	// The family comes from id, so the v4 format is used with an opaque ARN.
	if !strings.Contains(string(c.Body), `"output_dimension":512`) {
		t.Errorf("body %s", c.Body)
	}
}

func TestEmbeddingsUpstreamErrors(t *testing.T) {
	tests := []struct {
		name   string
		reply  bedrocktest.Reply
		status int
	}{
		{"throttled", bedrocktest.Error(http.StatusTooManyRequests, "ThrottlingException", "slow down"), http.StatusTooManyRequests},
		{"validation", bedrocktest.Error(http.StatusBadRequest, "ValidationException", "bad"), http.StatusBadRequest},
		{"count mismatch", bedrocktest.JSON(`{"embeddings":[[1]]}`), http.StatusBadGateway},
		{"no embeddings", bedrocktest.JSON(`{"id":"x"}`), http.StatusBadGateway},
		{"not JSON", bedrocktest.JSON(`nope`), http.StatusBadGateway},
		{"vector not array", bedrocktest.JSON(`{"embeddings":[1,2]}`), http.StatusBadGateway},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply { return tt.reply })
			p := mockProvider(t, s, Config{Models: embedModels})
			_, err := p.Embeddings(context.Background(), &provider.EmbeddingRequest{Model: "cohere-v4", RawBody: []byte(`{"input":["a","b"]}`)})
			var pe *provider.ProviderError
			if !errors.As(err, &pe) || pe.StatusCode != tt.status {
				t.Fatalf("err = %v, want %d", err, tt.status)
			}
		})
	}
}

// titanReply answers each Titan call with a vector that encodes its input
// ("in7" -> [7, 0.5]) and len(input) tokens, so order and sums can be checked.
func titanReply(c bedrocktest.Call) bedrocktest.Reply {
	var in struct {
		InputText string `json:"inputText"`
	}
	if err := json.Unmarshal(c.Body, &in); err != nil {
		return bedrocktest.Error(http.StatusBadRequest, "ValidationException", "bad body")
	}
	n, _ := strconv.Atoi(strings.TrimPrefix(in.InputText, "in"))
	return bedrocktest.JSON(fmt.Sprintf(`{"embedding":[%d,0.5],"inputTextTokenCount":%d,"embeddingsByType":{"float":[%d,0.5]}}`, n, len(in.InputText), n))
}

func titanInputs(n int) (string, int) {
	in := make([]string, n)
	tokens := 0
	for i := range in {
		s := "in" + strconv.Itoa(i)
		in[i] = strconv.Quote(s)
		tokens += len(s)
	}
	return "[" + strings.Join(in, ",") + "]", tokens
}

func TestEmbeddingsTitan(t *testing.T) {
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		return bedrocktest.Reply{Body: embedFixture(t, "embed-titan-v2-response.json")}
	})
	p := mockProvider(t, s, Config{Models: embedModels})
	out := embed(t, p, `{"model":"titan","input":"hello world","dimensions":256,"input_type":"search_query"}`)
	c := onlyEmbedCall(t, s)
	if c.ModelID != "amazon.titan-embed-text-v2:0" {
		t.Errorf("modelId %q", c.ModelID)
	}
	if want := bytes.TrimSpace(embedFixture(t, "embed-titan-v2-request.json")); !bytes.Equal(c.Body, want) {
		t.Errorf("upstream body\n got %s\nwant %s", c.Body, want)
	}
	if len(out.Data) != 1 || !embedFloatsEqual(embedFloats(t, out.Data[0].Embedding), []float64{0.0123, -0.0456, 0.0789, -0.0012}) {
		t.Errorf("data = %+v", out.Data)
	}
	if out.Usage.PromptTokens != 3 {
		t.Errorf("prompt_tokens %d, want 3 from inputTextTokenCount", out.Usage.PromptTokens)
	}
}

// Without inputTextTokenCount (or an embedding field), the header and
// embeddingsByType are used.
func TestEmbeddingsTitanFallbacks(t *testing.T) {
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply {
		return replyWithTokens([]byte(`{"embeddingsByType":{"float":[0.25,-1]}}`), 5)
	})
	p := mockProvider(t, s, Config{Models: embedModels})
	out := embed(t, p, `{"model":"titan","input":["a","b"]}`)
	if len(out.Data) != 2 || !embedFloatsEqual(embedFloats(t, out.Data[1].Embedding), []float64{0.25, -1}) {
		t.Errorf("data = %+v", out.Data)
	}
	if out.Usage.PromptTokens != 10 {
		t.Errorf("prompt_tokens %d, want 10 from two headers", out.Usage.PromptTokens)
	}

	s.SetHandler(func(bedrocktest.Call) bedrocktest.Reply { return bedrocktest.JSON(`{"inputTextTokenCount":1}`) })
	_, err := p.Embeddings(context.Background(), &provider.EmbeddingRequest{Model: "titan", RawBody: []byte(`{"input":"a"}`)})
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadGateway {
		t.Errorf("no vector: err = %v, want 502", err)
	}
}

// Titan takes one input per call: butter fans out with at most
// titanConcurrency calls in flight and keeps input order.
func TestEmbeddingsTitanFanOut(t *testing.T) {
	const n = 3*titanConcurrency + 1
	var (
		inFlight, maxInFlight atomic.Int32
		full                  = make(chan struct{})
		once                  sync.Once
	)
	s := bedrocktest.New(t, func(c bedrocktest.Call) bedrocktest.Reply {
		cur := inFlight.Add(1)
		defer inFlight.Add(-1)
		for {
			old := maxInFlight.Load()
			if cur <= old || maxInFlight.CompareAndSwap(old, cur) {
				break
			}
		}
		// Hold the first calls until the bound is reached, so the test
		// shows the fan-out reaches it.
		if cur == titanConcurrency {
			once.Do(func() { close(full) })
		}
		select {
		case <-full:
		case <-time.After(5 * time.Second):
			return bedrocktest.Error(http.StatusInternalServerError, "InternalServerException", "bound never reached")
		}
		return titanReply(c)
	})
	p := mockProvider(t, s, Config{Models: embedModels})
	input, tokens := titanInputs(n)
	out := embed(t, p, `{"model":"titan","input":`+input+`,"dimensions":512}`)

	if got := len(s.Calls()); got != n {
		t.Errorf("upstream calls = %d, want %d", got, n)
	}
	for _, c := range s.Calls() {
		if !strings.HasSuffix(string(c.Body), `,"dimensions":512}`) {
			t.Errorf("body %s", c.Body)
		}
	}
	if m := maxInFlight.Load(); m != titanConcurrency {
		t.Errorf("max calls in flight = %d, want %d", m, titanConcurrency)
	}
	if len(out.Data) != n {
		t.Fatalf("%d embeddings, want %d", len(out.Data), n)
	}
	for i, d := range out.Data {
		if got := embedFloats(t, d.Embedding); !embedFloatsEqual(got, []float64{float64(i), 0.5}) {
			t.Errorf("data[%d] = %v: out of order", i, got)
		}
	}
	if out.Usage.PromptTokens != tokens {
		t.Errorf("prompt_tokens %d, want %d", out.Usage.PromptTokens, tokens)
	}
}

// One failed Titan call fails the request with that call's status. It
// cancels the calls in flight and starts no more.
func TestEmbeddingsTitanFailure(t *testing.T) {
	const n = 4 * titanConcurrency
	release := make(chan struct{})
	s := bedrocktest.New(t, func(c bedrocktest.Call) bedrocktest.Reply {
		if strings.Contains(string(c.Body), `"in3"`) {
			return bedrocktest.Error(http.StatusTooManyRequests, "ThrottlingException", "slow down")
		}
		// Other calls hang, so only cancellation can end them.
		select {
		case <-release:
		case <-time.After(5 * time.Second):
		}
		return titanReply(c)
	})
	t.Cleanup(func() { close(release) }) // runs before the server closes
	p := mockProvider(t, s, Config{Models: embedModels})
	input, _ := titanInputs(n)
	start := time.Now()
	resp, err := p.Embeddings(context.Background(), &provider.EmbeddingRequest{Model: "titan", RawBody: []byte(`{"input":` + input + `}`)})
	// The hung calls end only when cancelled, or after 5 s.
	if d := time.Since(start); d > 2*time.Second {
		t.Errorf("Embeddings took %v: the failure did not cancel the calls in flight", d)
	}
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusTooManyRequests || !strings.Contains(pe.Message, "slow down") {
		t.Fatalf("resp %v, err = %v, want the 429", resp, err)
	}
	if got := len(s.Calls()); got > titanConcurrency {
		t.Errorf("upstream calls = %d, want at most %d: the failure did not stop the fan-out", got, titanConcurrency)
	}
}

func TestEmbeddingsTitanCanceled(t *testing.T) {
	s := bedrocktest.New(t, titanReply)
	p := mockProvider(t, s, Config{Models: embedModels})
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	input, _ := titanInputs(titanConcurrency + 2)
	_, err := p.Embeddings(ctx, &provider.EmbeddingRequest{Model: "titan", RawBody: []byte(`{"input":` + input + `}`)})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if got := len(s.Calls()); got != 0 {
		t.Errorf("upstream calls = %d, want 0", got)
	}
}

var splitArrayCases = []string{
	`[]`,
	` [ ] `,
	`[[1,2],[3]]`,
	"[ [1, 2] ,\n\t[3e-2, -4.5E+1] ]",
	`[ [1, 2] , ["a]b", "c\"]"] ,[3]]`,
	`[[[1,[2]],{"k":"]}"}],[],{"a":[1,{}]}]`,
	`[1, "x", true, null, -0.5, {"a":"[,]"}]`,
	`["\\", "\\\"", "]"]`,
}

func TestSplitArray(t *testing.T) {
	for _, c := range splitArrayCases {
		checkSplitArray(t, []byte(c))
	}
	got := splitArray([]byte(`[ [1, 2] , ["a]b", "c\"]"] ,[3]]`), 0)
	if len(got) != 3 || string(got[1]) != `["a]b", "c\"]"]` {
		t.Errorf("split = %q", got)
	}
}

// FuzzSplitArray checks splitArray against encoding/json on valid arrays,
// and that it does not panic on anything else.
func FuzzSplitArray(f *testing.F) {
	for _, c := range splitArrayCases {
		f.Add([]byte(c))
	}
	f.Fuzz(func(t *testing.T, raw []byte) {
		_ = splitArray(raw, 0)
		checkSplitArray(t, raw)
	})
}

func checkSplitArray(t *testing.T, raw []byte) {
	t.Helper()
	var want []json.RawMessage
	if json.Unmarshal(raw, &want) != nil {
		return // splitArray takes only valid arrays
	}
	got := splitArray(raw, len(want))
	if len(got) != len(want) {
		t.Fatalf("splitArray(%q) = %d elements %q, want %d", raw, len(got), got, len(want))
	}
	for i := range want {
		if !bytes.Equal(got[i], want[i]) {
			t.Errorf("splitArray(%q)[%d] = %q, want %q", raw, i, got[i], want[i])
		}
	}
}

// ─── Benchmarks ──────────────────────────────────────────────────────────────
//
// Butter's own translation cost, without the SDK's signing and transport.

func BenchmarkEmbeddingsTranslation(b *testing.B) {
	p, err := NewFromConfig(Config{Region: "us-east-1", Models: embedModels})
	if err != nil {
		b.Fatal(err)
	}
	cohere, _ := p.resolveModel("cohere-v4")
	titan, _ := p.resolveModel("titan")
	cohereReq := []byte(`{"model":"cohere-v4","input":["hello world","this is a test"],"input_type":"search_query","dimensions":256}`)
	titanIn, _ := titanInputs(8)
	titanReq := []byte(`{"model":"titan","input":` + titanIn + `,"dimensions":256}`)

	vec := make([]string, 1024)
	for i := range vec {
		vec[i] = strconv.FormatFloat(float64(i)/1024-0.5, 'f', 6, 64)
	}
	v := "[" + strings.Join(vec, ",") + "]"
	cohereResp := []byte(`{"id":"x","embeddings":[` + v + `,` + v + `],"response_type":"embeddings_floats","texts":["a","b"]}`)
	titanResp := []byte(`{"embedding":` + v + `,"inputTextTokenCount":3,"embeddingsByType":{"float":` + v + `}}`)

	b.Run("cohere-request", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := buildEmbedCall(cohereReq, cohere); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("titan-request-8", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := buildEmbedCall(titanReq, titan); err != nil {
				b.Fatal(err)
			}
		}
	})
	for _, b64 := range []bool{false, true} {
		name := "cohere-response"
		if b64 {
			name += "-base64"
		}
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				vecs, err := cohereVectorsFrom(cohereResp, 2)
				if err != nil {
					b.Fatal(err)
				}
				if _, err := appendEmbeddingsBody("cohere-v4", vecs, 4, b64); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
	b.Run("titan-response", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, _, err := titanVectorFrom(titanResp); err != nil {
				b.Fatal(err)
			}
		}
	})
}
