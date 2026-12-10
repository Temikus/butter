package vertex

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
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/temikus/butter/internal/provider"
)

var embedModels = map[string]ModelConfig{
	"embed":        {ID: "text-embedding-005"},
	"embed-gemini": {ID: "gemini-embedding-001", Region: "global"},
	"embed-nodims": {ID: "text-embedding-005", DropParams: []string{"dimensions"}},
	"claude":       {ID: "claude-haiku-4-5@20251001"},
}

func embedReq(model, body string) *provider.EmbeddingRequest {
	return &provider.EmbeddingRequest{Model: model, RawBody: []byte(body)}
}

// predictReply builds a :predict body with one prediction per values entry.
func predictReply(values []string, tokens []int) []byte {
	preds := make([]string, len(values))
	for i := range values {
		preds[i] = fmt.Sprintf(`{"embeddings":{"statistics":{"token_count":%d,"truncated":false},"values":%s}}`, tokens[i], values[i])
	}
	return []byte(`{"predictions":[` + strings.Join(preds, ",") + `],"metadata":{"billableCharacterCount":10}}`)
}

type openAIEmbeddings struct {
	Object string `json:"object"`
	Model  string `json:"model"`
	Data   []struct {
		Object    string    `json:"object"`
		Index     int       `json:"index"`
		Embedding []float64 `json:"embedding"`
	} `json:"data"`
	Usage struct {
		PromptTokens int `json:"prompt_tokens"`
		TotalTokens  int `json:"total_tokens"`
	} `json:"usage"`
}

func decodeEmbeddings(t testing.TB, b []byte) openAIEmbeddings {
	t.Helper()
	var out openAIEmbeddings
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatalf("response is not OpenAI embeddings JSON: %v: %s", err, b)
	}
	return out
}

func TestEmbeddingsStringInput(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", predictReply([]string{"[0.5,-0.25]"}, []int{3}))
	p := geminiProvider(t, up, embedModels)

	resp, err := p.Embeddings(context.Background(), embedReq("embed", `{"model":"embed","input":"hello \"world\""}`))
	if err != nil {
		t.Fatalf("Embeddings: %v", err)
	}
	r, body := up.last(t)
	if want := "/v1/projects/test-project/locations/us-central1/publishers/google/models/text-embedding-005:predict"; r.URL.Path != want {
		t.Errorf("path = %s, want %s", r.URL.Path, want)
	}
	if r.Method != http.MethodPost {
		t.Errorf("method = %s", r.Method)
	}
	if got := r.Header.Get("Authorization"); got != "Bearer tok-1" {
		t.Errorf("Authorization = %q", got)
	}
	jsonEqual(t, body, `{"instances":[{"content":"hello \"world\""}]}`)

	if resp.StatusCode != http.StatusOK {
		t.Errorf("status = %d", resp.StatusCode)
	}
	jsonEqual(t, resp.RawBody, `{"object":"list","model":"embed","data":[{"object":"embedding","index":0,"embedding":[0.5,-0.25]}],"usage":{"prompt_tokens":3,"total_tokens":3}}`)
}

func TestEmbeddingsAliasDropsDimensions(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", predictReply([]string{"[0.5]"}, []int{1}))
	p := geminiProvider(t, up, embedModels)

	if _, err := p.Embeddings(context.Background(), embedReq("embed-nodims", `{"model":"embed-nodims","input":"a","dimensions":64}`)); err != nil {
		t.Fatalf("Embeddings: %v", err)
	}
	_, body := up.last(t)
	jsonEqual(t, body, `{"instances":[{"content":"a"}]}`)
}

// TestEmbeddingsArrayOneCall uses a live T0 body: 2 inputs, 256 dimensions.
func TestEmbeddingsArrayOneCall(t *testing.T) {
	reply := fixture(t, "embed-gemini-embedding-001.json")
	up := newChatUpstream(t, http.StatusOK, "application/json", reply)
	p := geminiProvider(t, up, embedModels)

	resp, err := p.Embeddings(context.Background(), embedReq("embed-gemini", `{"model":"embed-gemini","input":["Hello","World"],"dimensions":256}`))
	if err != nil {
		t.Fatalf("Embeddings: %v", err)
	}
	if n := up.calls(); n != 1 {
		t.Errorf("upstream calls = %d, want 1", n)
	}
	r, body := up.last(t)
	if want := "/v1/projects/test-project/locations/global/publishers/google/models/gemini-embedding-001:predict"; r.URL.Path != want {
		t.Errorf("path = %s, want %s", r.URL.Path, want)
	}
	jsonEqual(t, body, `{"instances":[{"content":"Hello"},{"content":"World"}],"parameters":{"outputDimensionality":256}}`)

	var src struct {
		Predictions []struct {
			Embeddings struct {
				Values []float64 `json:"values"`
			} `json:"embeddings"`
		} `json:"predictions"`
	}
	if err := json.Unmarshal(reply, &src); err != nil {
		t.Fatal(err)
	}
	got := decodeEmbeddings(t, resp.RawBody)
	if got.Object != "list" || got.Model != "embed-gemini" {
		t.Errorf("object/model = %q/%q", got.Object, got.Model)
	}
	if len(got.Data) != 2 {
		t.Fatalf("data has %d entries, want 2", len(got.Data))
	}
	for i, d := range got.Data {
		if d.Object != "embedding" || d.Index != i {
			t.Errorf("data[%d] object/index = %q/%d", i, d.Object, d.Index)
		}
		if len(d.Embedding) != 256 || !reflect.DeepEqual(d.Embedding, src.Predictions[i].Embeddings.Values) {
			t.Errorf("data[%d].embedding differs from prediction %d (len %d)", i, i, len(d.Embedding))
		}
	}
	if got.Usage.PromptTokens != 2 || got.Usage.TotalTokens != 2 {
		t.Errorf("usage = %+v, want 2/2", got.Usage)
	}
}

// Values are copied as raw bytes, so Google's digits reach the client unchanged.
func TestEmbeddingsValuesRelayedExactly(t *testing.T) {
	values := `[-0.034301675856113434,0.0022711690980941057,1e-7]`
	up := newChatUpstream(t, http.StatusOK, "application/json", predictReply([]string{values}, []int{1}))
	p := geminiProvider(t, up, embedModels)
	resp, err := p.Embeddings(context.Background(), embedReq("embed", `{"model":"embed","input":"x"}`))
	if err != nil {
		t.Fatalf("Embeddings: %v", err)
	}
	if !bytes.Contains(resp.RawBody, []byte(`"embedding":`+values)) {
		t.Errorf("values changed: %s", resp.RawBody)
	}
}

func TestEmbeddingsIndexOrderAndUsageSum(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json",
		predictReply([]string{"[1]", "[2]", "[3]"}, []int{3, 4, 5}))
	p := geminiProvider(t, up, embedModels)
	resp, err := p.Embeddings(context.Background(), embedReq("embed", `{"model":"embed","input":["a","b","c"]}`))
	if err != nil {
		t.Fatalf("Embeddings: %v", err)
	}
	got := decodeEmbeddings(t, resp.RawBody)
	if len(got.Data) != 3 {
		t.Fatalf("data has %d entries", len(got.Data))
	}
	for i, d := range got.Data {
		if d.Index != i || len(d.Embedding) != 1 || d.Embedding[0] != float64(i+1) {
			t.Errorf("data[%d] = %+v", i, d)
		}
	}
	if got.Usage.PromptTokens != 12 || got.Usage.TotalTokens != 12 {
		t.Errorf("usage = %+v, want 12/12", got.Usage)
	}
}

func TestBuildPredictBody(t *testing.T) {
	plain := &model{}
	noDims := &model{dropParams: []string{"dimensions"}}
	noFormat := &model{dropParams: []string{"encoding_format"}}
	cases := []struct {
		name   string
		m      *model
		in     string
		want   string
		n      int
		base64 bool
	}{
		{"string", plain, `{"model":"m","input":"hi"}`, `{"instances":[{"content":"hi"}]}`, 1, false},
		{"array", plain, `{"model":"m","input":["a","b"]}`, `{"instances":[{"content":"a"},{"content":"b"}]}`, 2, false},
		{"unicode escapes kept", plain, `{"input":"café \n"}`, `{"instances":[{"content":"café \n"}]}`, 1, false},
		{"dimensions", plain, `{"input":"a","dimensions":64}`, `{"instances":[{"content":"a"}],"parameters":{"outputDimensionality":64}}`, 1, false},
		{"null dimensions", plain, `{"input":"a","dimensions":null}`, `{"instances":[{"content":"a"}]}`, 1, false},
		{"float format and user dropped", plain, `{"input":"a","encoding_format":"float","user":"u-1","extra":{"x":1}}`, `{"instances":[{"content":"a"}]}`, 1, false},
		{"base64 format not sent upstream", plain, `{"input":"a","encoding_format":"base64"}`, `{"instances":[{"content":"a"}]}`, 1, true},
		{"escaped base64 format", plain, `{"input":"a","encoding_format":"base64"}`, `{"instances":[{"content":"a"}]}`, 1, true},
		{"non-string format ignored", plain, `{"input":"a","encoding_format":7}`, `{"instances":[{"content":"a"}]}`, 1, false},
		{"base64 format in drop_params", noFormat, `{"input":"a","encoding_format":"base64"}`, `{"instances":[{"content":"a"}]}`, 1, false},
		{"dimensions in drop_params", noDims, `{"input":"a","dimensions":64}`, `{"instances":[{"content":"a"}]}`, 1, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := buildPredictBody([]byte(tc.in), tc.m)
			if err != nil {
				t.Fatalf("err = %v", err)
			}
			if got.n != tc.n {
				t.Errorf("n = %d, want %d", got.n, tc.n)
			}
			if got.base64 != tc.base64 {
				t.Errorf("base64 = %v, want %v", got.base64, tc.base64)
			}
			jsonEqual(t, got.body, tc.want)
		})
	}
}

// With encoding_format base64, each vector is base64 of little-endian
// float32, as OpenAI returns it and as the OpenAI SDKs decode it.
func TestEmbeddingsBase64(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json",
		predictReply([]string{"[0.5,-0.25,1e-7]", "[-0.034301675856113434]"}, []int{1, 2}))
	p := geminiProvider(t, up, embedModels)

	resp, err := p.Embeddings(context.Background(), embedReq("embed", `{"model":"embed","input":["a","b"],"encoding_format":"base64"}`))
	if err != nil {
		t.Fatalf("Embeddings: %v", err)
	}
	var got struct {
		Data []struct {
			Index     int    `json:"index"`
			Embedding string `json:"embedding"`
		} `json:"data"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(resp.RawBody, &got); err != nil {
		t.Fatalf("embedding is not a string: %v: %s", err, resp.RawBody)
	}
	want := [][]float32{{0.5, -0.25, 1e-7}, {-0.034301675856113434}}
	if len(got.Data) != len(want) {
		t.Fatalf("data has %d entries, want %d", len(got.Data), len(want))
	}
	for i, d := range got.Data {
		raw, err := base64.StdEncoding.DecodeString(d.Embedding)
		if err != nil {
			t.Fatalf("data[%d]: not base64: %v", i, err)
		}
		if len(raw) != 4*len(want[i]) {
			t.Fatalf("data[%d]: %d bytes, want %d", i, len(raw), 4*len(want[i]))
		}
		for j, w := range want[i] {
			if f := math.Float32frombits(binary.LittleEndian.Uint32(raw[4*j:])); f != w {
				t.Errorf("data[%d][%d] = %v, want %v", i, j, f, w)
			}
		}
		if d.Index != i {
			t.Errorf("data[%d].index = %d", i, d.Index)
		}
	}
	if got.Usage.PromptTokens != 3 {
		t.Errorf("prompt_tokens = %d, want 3", got.Usage.PromptTokens)
	}
}

func TestEmbeddingsBase64BadValues502(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", []byte(`{"predictions":[{"embeddings":{"values":["x"]}}]}`))
	p := geminiProvider(t, up, embedModels)
	_, err := p.Embeddings(context.Background(), embedReq("embed", `{"model":"embed","input":"a","encoding_format":"base64"}`))
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadGateway {
		t.Errorf("err = %v, want ProviderError 502", err)
	}
}

func TestEmbeddingsRejectsShapesVertexCannotTake(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", predictReply([]string{"[1]"}, []int{1}))
	p := geminiProvider(t, up, embedModels)
	for _, body := range []string{
		`not json`,
		`[]`,
		`{"model":"embed"}`,
		`{"model":"embed","input":null}`,
		`{"model":"embed","input":42}`,
		`{"model":"embed","input":[]}`,
		`{"model":"embed","input":[1,2,3]}`,
		`{"model":"embed","input":[[1,2],[3]]}`,
		`{"model":"embed","input":["a",1]}`,
		`{"model":"embed","input":["a",null]}`,
		`{"model":"embed","input":{"text":"a"}}`,
		`{"model":"embed","input":"a","dimensions":"64"}`,
		`{"model":"embed","input":"a","dimensions":0}`,
		`{"model":"embed","input":"a","dimensions":-1}`,
		`{"model":"embed","input":"a","dimensions":1.5}`,
	} {
		_, err := p.Embeddings(context.Background(), embedReq("embed", body))
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadRequest {
			t.Errorf("body %s: err = %v, want ProviderError 400", body, err)
		}
	}
	if n := up.calls(); n != 0 {
		t.Errorf("upstream called %d times", n)
	}
}

func TestEmbeddingsClaudeModel400(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", predictReply([]string{"[1]"}, []int{1}))
	p := geminiProvider(t, up, embedModels)
	_, err := p.Embeddings(context.Background(), embedReq("claude", `{"model":"claude","input":"a"}`))
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadRequest {
		t.Errorf("err = %v, want ProviderError 400", err)
	}
	if n := up.calls(); n != 0 {
		t.Errorf("upstream called %d times", n)
	}
}

func TestEmbeddingsUnlistedModel404(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", predictReply([]string{"[1]"}, []int{1}))
	p := geminiProvider(t, up, embedModels)
	_, err := p.Embeddings(context.Background(), embedReq("other-model", `{"model":"other-model","input":"a"}`))
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusNotFound {
		t.Errorf("err = %v, want ProviderError 404", err)
	}
	if n := up.calls(); n != 0 {
		t.Errorf("upstream called %d times", n)
	}
}

func TestEmbeddingsNoToken503(t *testing.T) {
	up := newChatUpstream(t, http.StatusOK, "application/json", predictReply([]string{"[1]"}, []int{1}))
	ts := newTokenServer(t)
	ts.status.Store(http.StatusInternalServerError)
	cfg := baseConfig(t, ts)
	cfg.BaseURL = up.URL
	cfg.Models = embedModels
	p := newTestProvider(t, cfg)
	_, err := p.Embeddings(context.Background(), embedReq("embed", `{"model":"embed","input":"a"}`))
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusServiceUnavailable {
		t.Errorf("err = %v, want ProviderError 503", err)
	}
	if n := up.calls(); n != 0 {
		t.Errorf("upstream called %d times", n)
	}
}

func TestEmbeddingsUpstreamError(t *testing.T) {
	notFound := fixture(t, "embed-not-found.json")
	for _, tc := range []struct {
		status int
		reply  []byte
		want   int
	}{
		{http.StatusNotFound, notFound, http.StatusNotFound},
		{http.StatusTooManyRequests, []byte(`{"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}`), http.StatusTooManyRequests},
		{http.StatusInternalServerError, []byte(`{"error":{"code":500}}`), http.StatusInternalServerError},
		{http.StatusMultipleChoices, []byte(`{}`), http.StatusBadGateway},
	} {
		up := newChatUpstream(t, tc.status, "application/json", tc.reply)
		p := geminiProvider(t, up, embedModels)
		_, err := p.Embeddings(context.Background(), embedReq("embed", `{"model":"embed","input":"a"}`))
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != tc.want {
			t.Errorf("upstream %d: err = %v, want ProviderError %d", tc.status, err, tc.want)
			continue
		}
		if tc.status == http.StatusNotFound && !strings.Contains(pe.Message, "NOT_FOUND") {
			t.Errorf("message %q lacks the upstream body", pe.Message)
		}
	}
}

func TestEmbeddingsBadUpstreamBody502(t *testing.T) {
	for name, reply := range map[string][]byte{
		"not json":         []byte(`<html>`),
		"count mismatch":   predictReply([]string{"[1]"}, []int{1}),
		"values not array": []byte(`{"predictions":[{"embeddings":{"values":"x"}},{"embeddings":{"values":[1]}}]}`),
		"no values":        []byte(`{"predictions":[{"embeddings":{}},{"embeddings":{"values":[1]}}]}`),
	} {
		up := newChatUpstream(t, http.StatusOK, "application/json", reply)
		p := geminiProvider(t, up, embedModels)
		_, err := p.Embeddings(context.Background(), embedReq("embed", `{"model":"embed","input":["a","b"]}`))
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadGateway {
			t.Errorf("%s: err = %v, want ProviderError 502", name, err)
		}
	}
}

func TestEmbeddingsTokenNotInTransportError(t *testing.T) {
	dead := httptest.NewServer(http.NotFoundHandler())
	ts := newTokenServer(t)
	cfg := baseConfig(t, ts)
	cfg.BaseURL = dead.URL
	cfg.Models = embedModels
	dead.Close()
	p := newTestProvider(t, cfg)
	tok, err := p.tokens.token()
	if err != nil {
		t.Fatal(err)
	}
	_, err = p.Embeddings(context.Background(), embedReq("embed", `{"model":"embed","input":"a"}`))
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusBadGateway {
		t.Fatalf("err = %v, want ProviderError 502", err)
	}
	if strings.Contains(err.Error(), tok.raw) {
		t.Errorf("error %q contains the token", err)
	}
}

// BenchmarkEmbeddingsTranslate prices both translations around the
// upstream call. "live" is the T0 body: 2 inputs, 256 dimensions.
func BenchmarkEmbeddingsTranslate(b *testing.B) {
	m := &model{dropParams: []string{"encoding_format"}}
	req := []byte(`{"model":"embed-gemini","input":["Hello","World"],"dimensions":256,"encoding_format":"float"}`)
	b.Run(fmt.Sprintf("request/2in_%dB", len(req)), func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(req)))
		for b.Loop() {
			if _, err := buildPredictBody(req, m); err != nil {
				b.Fatal(err)
			}
		}
	})

	live := fixture(b, "embed-gemini-embedding-001.json")
	vals := make([]string, 16)
	toks := make([]int, 16)
	for i := range vals {
		vals[i] = "[" + strings.Repeat("-0.034301675856113434,", 767) + "0.022381164133548737]"
		toks[i] = 8
	}
	batch := predictReply(vals, toks)
	for _, tc := range []struct {
		name   string
		body   []byte
		n      int
		base64 bool
	}{
		{"live_2x256", live, 2, false},
		{"batch_16x768", batch, 16, false},
		{"batch_16x768_base64", batch, 16, true},
	} {
		b.Run(fmt.Sprintf("response/%s_%dB", tc.name, len(tc.body)), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(tc.body)))
			for b.Loop() {
				if _, err := translatePredictResponse(tc.body, "embed-gemini", tc.n, tc.base64); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
