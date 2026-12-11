//go:build integration

package integration

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/temikus/butter/internal/provider/bedrock"
	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
)

// /v1/embeddings on Bedrock: the real provider and AWS SDK against the
// bedrocktest mock, with app keys on.

const bedrockTestdata = "../../internal/provider/bedrock/testdata"

func bedrockFixture(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(bedrockTestdata, name))
	if err != nil {
		t.Fatalf("reading bedrock fixture: %v", err)
	}
	return b
}

var bedrockEmbedModels = map[string]bedrock.ModelConfig{
	// The profile ARN is in us-west-2; the provider default is us-east-1.
	"cohere-embed": {ID: "cohere.embed-v4:0", InferenceProfile: bedrockProfileARN, Region: "us-west-2"},
	"cohere-embed-plain": {
		ID:         "cohere.embed-v4:0",
		DropParams: []string{"encoding_format", "dimensions"},
	},
	"titan-embed": {ID: "amazon.titan-embed-text-v2:0"},
}

// bedrockEmbedMock answers Cohere calls with the v4 fixture and 9 input
// tokens, and each Titan call with a vector holding its input's number
// ("t2" -> [2, 0.5]) and len(input) tokens.
func bedrockEmbedMock(t testing.TB) *bedrocktest.Server {
	cohere := bedrockFixture(t, "embed-cohere-v4-response.json")
	return bedrocktest.New(t, func(c bedrocktest.Call) bedrocktest.Reply {
		if c.Operation != bedrocktest.OpInvokeModel {
			return bedrocktest.Error(http.StatusBadRequest, "ValidationException", "unexpected "+c.Operation)
		}
		if !strings.HasPrefix(c.ModelID, "amazon.titan") {
			return bedrocktest.Reply{
				Body:   cohere,
				Header: http.Header{"X-Amzn-Bedrock-Input-Token-Count": {"9"}},
			}
		}
		var in struct {
			InputText string `json:"inputText"`
		}
		if err := json.Unmarshal(c.Body, &in); err != nil {
			return bedrocktest.Error(http.StatusBadRequest, "ValidationException", "bad body")
		}
		n, _ := strconv.Atoi(strings.TrimPrefix(in.InputText, "t"))
		return bedrocktest.JSON(fmt.Sprintf(`{"embedding":[%d,0.5],"inputTextTokenCount":%d,"embeddingsByType":{"float":[%d,0.5]}}`, n, len(in.InputText), n))
	})
}

func bedrockEmbedServer(t testing.TB, mock *bedrocktest.Server) string {
	t.Helper()
	butter := newServerCfg().
		withBedrock(bedrock.Config{AWS: mock.AWSConfig("us-east-1"), Models: bedrockEmbedModels}).
		withDefault("bedrock").
		withAppKeys(false).
		build(t)
	return butter.URL
}

type bedrockEmbedResponse struct {
	Object string `json:"object"`
	Model  string `json:"model"`
	Data   []struct {
		Index     int             `json:"index"`
		Embedding json.RawMessage `json:"embedding"`
	} `json:"data"`
	Usage struct {
		PromptTokens int `json:"prompt_tokens"`
	} `json:"usage"`
}

func decodeBedrockEmbed(t *testing.T, body []byte, alias string, n int) bedrockEmbedResponse {
	t.Helper()
	var got bedrockEmbedResponse
	if err := json.Unmarshal(body, &got); err != nil {
		t.Fatalf("decoding %s: %v", body, err)
	}
	if got.Object != "list" || got.Model != alias || len(got.Data) != n {
		t.Fatalf("response object %q, model %q, %d items; want list, %q, %d", got.Object, got.Model, len(got.Data), alias, n)
	}
	for i, d := range got.Data {
		if d.Index != i {
			t.Errorf("data[%d].index = %d", i, d.Index)
		}
	}
	return got
}

func TestBedrockEmbeddings_CohereV4(t *testing.T) {
	mock := bedrockEmbedMock(t)
	url := bedrockEmbedServer(t, mock)
	key := vendKey(t, url)

	status, body := post(t, url+"/v1/embeddings",
		`{"model":"cohere-embed","input":["hello world","this is a test"],"input_type":"search_query","dimensions":256}`,
		http.Header{"X-Butter-App-Key": {key}})
	if status != http.StatusOK {
		t.Fatalf("status %d: %s", status, body)
	}

	c := onlyBedrockCall(t, mock)
	if c.Operation != bedrocktest.OpInvokeModel || c.ModelID != bedrockProfileARN || c.Region != "us-west-2" {
		t.Errorf("call = %s %q in %q, want InvokeModel on the profile ARN in us-west-2", c.Operation, c.ModelID, c.Region)
	}
	if want := bytes.TrimSpace(bedrockFixture(t, "embed-cohere-v4-request.json")); !bytes.Equal(c.Body, want) {
		t.Errorf("upstream body\n got %s\nwant %s", c.Body, want)
	}

	var fixture struct {
		Embeddings [][]float64 `json:"embeddings"`
	}
	if err := json.Unmarshal(bedrockFixture(t, "embed-cohere-v4-response.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	got := decodeBedrockEmbed(t, body, "cohere-embed", 2)
	for i, d := range got.Data {
		var v []float64
		if err := json.Unmarshal(d.Embedding, &v); err != nil {
			t.Fatalf("data[%d]: %v", i, err)
		}
		if fmt.Sprint(v) != fmt.Sprint(fixture.Embeddings[i]) {
			t.Errorf("data[%d] = %v, want %v", i, v, fixture.Embeddings[i])
		}
	}
	if got.Usage.PromptTokens != 9 {
		t.Errorf("prompt_tokens %d, want 9 from the token-count header", got.Usage.PromptTokens)
	}
	waitForUsage(t, url, key, modelUsage("cohere-embed", 9, 0))
}

// An alias's drop_params remove dimensions and encoding_format.
func TestBedrockEmbeddings_DropParams(t *testing.T) {
	mock := bedrockEmbedMock(t)
	url := bedrockEmbedServer(t, mock)

	status, body := post(t, url+"/v1/embeddings",
		`{"model":"cohere-embed-plain","input":["a","b"],"dimensions":256,"encoding_format":"base64"}`, nil)
	if status != http.StatusOK {
		t.Fatalf("status %d: %s", status, body)
	}
	c := onlyBedrockCall(t, mock)
	if want := `{"texts":["a","b"],"input_type":"search_document"}`; string(c.Body) != want {
		t.Errorf("upstream body %s, want %s", c.Body, want)
	}
	if c.ModelID != "cohere.embed-v4:0" || c.Region != "us-east-1" {
		t.Errorf("call %q in %q", c.ModelID, c.Region)
	}
	for i, d := range decodeBedrockEmbed(t, body, "cohere-embed-plain", 2).Data {
		if d.Embedding[0] != '[' {
			t.Errorf("data[%d] = %s, want floats", i, d.Embedding)
		}
	}
}

func TestBedrockEmbeddings_TitanV2(t *testing.T) {
	mock := bedrockEmbedMock(t)
	url := bedrockEmbedServer(t, mock)
	key := vendKey(t, url)

	const n = 12
	inputs := make([]string, n)
	tokens := 0
	for i := range inputs {
		s := "t" + strconv.Itoa(i)
		inputs[i] = strconv.Quote(s)
		tokens += len(s)
	}
	status, body := post(t, url+"/v1/embeddings",
		`{"model":"titan-embed","input":[`+strings.Join(inputs, ",")+`],"dimensions":512,"encoding_format":"base64"}`,
		http.Header{"X-Butter-App-Key": {key}})
	if status != http.StatusOK {
		t.Fatalf("status %d: %s", status, body)
	}

	calls := mock.Calls()
	if len(calls) != n {
		t.Fatalf("bedrock calls = %d, want one per input (%d)", len(calls), n)
	}
	seen := map[string]bool{}
	for _, c := range calls {
		if c.ModelID != "amazon.titan-embed-text-v2:0" || c.Region != "us-east-1" {
			t.Errorf("call %q in %q", c.ModelID, c.Region)
		}
		seen[string(c.Body)] = true
	}
	for _, in := range inputs {
		if b := `{"inputText":` + in + `,"dimensions":512}`; !seen[b] {
			t.Errorf("no call with body %s", b)
		}
	}

	got := decodeBedrockEmbed(t, body, "titan-embed", n)
	for i, d := range got.Data {
		var s string
		if err := json.Unmarshal(d.Embedding, &s); err != nil {
			t.Fatalf("data[%d] = %s, want a base64 string", i, d.Embedding)
		}
		raw, err := base64.StdEncoding.DecodeString(s)
		if err != nil || len(raw) != 8 {
			t.Fatalf("data[%d]: %v, %d bytes", i, err, len(raw))
		}
		v0 := math.Float32frombits(binary.LittleEndian.Uint32(raw))
		v1 := math.Float32frombits(binary.LittleEndian.Uint32(raw[4:]))
		if v0 != float32(i) || v1 != 0.5 {
			t.Errorf("data[%d] = [%v %v], want [%d 0.5] in input order", i, v0, v1, i)
		}
	}
	if got.Usage.PromptTokens != tokens {
		t.Errorf("prompt_tokens %d, want %d (sum of inputTextTokenCount)", got.Usage.PromptTokens, tokens)
	}
	waitForUsage(t, url, key, modelUsage("titan-embed", int64(tokens), 0))
}

// With Bedrock unreachable the SDK error has status 0. Butter must answer
// 502 with an error body, not drop the connection.
func TestBedrockUnreachable(t *testing.T) {
	mock := bedrocktest.New(t, nil)
	url := bedrockEmbedServer(t, mock)
	mock.Close()

	for path, body := range map[string]string{
		"/v1/embeddings": `{"model":"titan-embed","input":"x"}`,
		"/v1/messages":   `{"model":"claude-x-1","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`,
	} {
		status, resp := post(t, url+path, body, nil)
		if status != http.StatusBadGateway || !strings.Contains(string(resp), `"error"`) {
			t.Errorf("%s: status %d: %s, want 502 with an error body", path, status, resp)
		}
	}
}

// An unreachable Bedrock fails over like any 502.
func TestBedrockUnreachableFailover(t *testing.T) {
	mock := bedrocktest.New(t, nil)
	openai := mockOpenAI(t, openAIEmbeddingsSuccess)
	anthropic := mockAnthropic(t, anthropicSuccess)
	butter := newServerCfg().
		withBedrock(bedrock.Config{AWS: mock.AWSConfig("us-east-1"), Models: bedrockEmbedModels}).
		withProvider("openai", openai.URL).
		withProvider("anthropic", anthropic.URL).
		withModel("titan-embed", "bedrock", "openai").
		withModel("claude-x-1", "bedrock", "anthropic").
		withFailover().
		build(t)
	mock.Close()

	for path, body := range map[string]string{
		"/v1/embeddings": `{"model":"titan-embed","input":"x"}`,
		"/v1/messages":   `{"model":"claude-x-1","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`,
	} {
		if status, resp := post(t, butter.URL+path, body, nil); status != http.StatusOK {
			t.Errorf("%s: status %d: %s, want the second provider's 200", path, status, resp)
		}
	}
}

// ─── Benchmarks ──────────────────────────────────────────────────────────────
//
// Whole requests through Butter to the mock Bedrock, mirroring BenchmarkVertexEmbeddings:
//   go test -tags integration -run '^$' -bench BedrockEmbeddings -benchmem ./tests/integration/

// The replies carry 1024-dimension vectors, the models' default size, so
// the translation cost shows. Vector sizes differ from BenchmarkVertexEmbeddings;
// do not compare the two.
func BenchmarkBedrockEmbeddings(b *testing.B) {
	vec := benchVector(1024)
	cohere := []byte(`{"id":"x","embeddings":[` + vec + `,` + vec + `],"response_type":"embeddings_floats","texts":["hello","world"]}`)
	titan := []byte(`{"embedding":` + vec + `,"inputTextTokenCount":1,"embeddingsByType":{"float":` + vec + `}}`)
	mock := bedrocktest.New(b, func(c bedrocktest.Call) bedrocktest.Reply {
		if strings.HasPrefix(c.ModelID, "amazon.titan") {
			return bedrocktest.Reply{Body: titan}
		}
		return bedrocktest.Reply{Body: cohere, Header: http.Header{"X-Amzn-Bedrock-Input-Token-Count": {"2"}}}
	})
	mock.StopLogging()
	awsCfg := mock.AWSConfig("us-east-1")
	// Titan sends one call per input. With the default 2 idle connections
	// per host the loop runs out of ephemeral ports.
	awsCfg.HTTPClient = &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 64}}
	butter := newServerCfg().
		withBedrock(bedrock.Config{AWS: awsCfg, Models: map[string]bedrock.ModelConfig{
			"cohere": {ID: "cohere.embed-v4:0"},
			"titan":  {ID: "amazon.titan-embed-text-v2:0"},
		}}).
		withDefault("bedrock").
		build(b)
	client := butter.Client()
	url := butter.URL + "/v1/embeddings"
	titanInputs := strings.TrimSuffix(strings.Repeat(`"hello",`, 8), ",")

	for _, bc := range []struct{ name, payload string }{
		{"cohere-2", `{"model":"cohere","input":["hello","world"]}`},
		{"titan-8", `{"model":"titan","input":[` + titanInputs + `]}`},
	} {
		b.Run(bc.name, func(b *testing.B) {
			payload := []byte(bc.payload)
			b.ReportAllocs()
			for b.Loop() {
				resp, err := client.Post(url, "application/json", bytes.NewReader(payload))
				if err != nil {
					b.Fatal(err)
				}
				_, _ = io.Copy(io.Discard, resp.Body)
				_ = resp.Body.Close()
				if resp.StatusCode != http.StatusOK {
					b.Fatalf("status %d", resp.StatusCode)
				}
			}
		})
	}
}

// benchVector is a JSON array of n six-decimal floats.
func benchVector(n int) string {
	parts := make([]string, n)
	for i := range parts {
		parts[i] = strconv.FormatFloat(float64(i)/float64(n)-0.5, 'f', 6, 64)
	}
	return "[" + strings.Join(parts, ",") + "]"
}
