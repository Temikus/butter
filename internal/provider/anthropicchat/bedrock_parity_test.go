package anthropicchat_test

import (
	"context"
	"encoding/json"
	"io"
	"os"
	"regexp"
	"strings"
	"testing"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/anthropicchat"
	"github.com/temikus/butter/internal/provider/bedrock"
	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
)

// Each Bedrock Converse fixture with a Claude equivalent here must give
// the same OpenAI body or chunks, after id and created are removed. The
// Bedrock side runs through the real provider and SDK against its mock.

// parityIDs maps the made-up IDs of the Bedrock fixtures to those here.
var parityIDs = strings.NewReplacer(
	"tooluse_1", "toolu_test_01", "tooluse_2", "toolu_test_02",
	"tooluse_o", "toolu_test_o", "tooluse_w", "toolu_test_w",
	"sig-one", "sig-test-1", "sig-two", "sig-test-2",
)

// parityRequest offers a client tool, so Bedrock keeps its raw body and
// tool arguments keep their bytes on both sides.
const parityRequest = `{"model":"claude","messages":[{"role":"user","content":"hi"}],` +
	`"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}]`

var parityVolatile = regexp.MustCompile(`"id":"chatcmpl-[^"]*","object":"([a-z.]+)","created":[0-9]+`)

func parityNormalize(s string) string {
	return parityVolatile.ReplaceAllString(s, `"object":"$1"`)
}

func parityFile(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func parityBedrock(t *testing.T, rep bedrocktest.Reply) *bedrock.Provider {
	t.Helper()
	s := bedrocktest.New(t, func(bedrocktest.Call) bedrocktest.Reply { return rep })
	p, err := bedrock.NewFromConfig(bedrock.Config{AWS: s.AWSConfig("us-east-1"), Models: map[string]bedrock.ModelConfig{
		"claude": {ID: "us.anthropic.claude-sonnet-5-5"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

var parityPairs = []struct{ bedrock, here string }{
	{"text", "text"},
	{"tool-use", "tool-use"},
	{"reasoning", "thinking"},
	{"output-tool", "output-tool"},
	{"output-tool-client-tool", "output-tool-client-tool"},
}

func TestBedrockParityResponse(t *testing.T) {
	for _, pair := range parityPairs {
		t.Run(pair.here, func(t *testing.T) {
			rep := bedrocktest.JSON(parityIDs.Replace(parityFile(t, "../bedrock/testdata/response-"+pair.bedrock+".json")))
			resp, err := parityBedrock(t, rep).ChatCompletion(context.Background(),
				&provider.ChatRequest{Model: "claude", RawBody: []byte(parityRequest + "}")})
			if err != nil {
				t.Fatalf("bedrock: %v", err)
			}
			got, err := anthropicchat.TranslateResponse([]byte(parityFile(t, "testdata/response-"+pair.here+".json")), "claude")
			if err != nil {
				t.Fatal(err)
			}
			if g, w := parityNormalize(string(got)), parityNormalize(string(resp.RawBody)); g != w {
				t.Errorf("body differs from Bedrock's:\n  got     %s\n  bedrock %s", g, w)
			}
		})
	}
}

func TestBedrockParityStream(t *testing.T) {
	streams := map[string]string{"tool-use": "tool", "reasoning": "thinking"}
	for _, pair := range parityPairs {
		here := pair.here
		if s, ok := streams[pair.bedrock]; ok {
			here = s
		}
		t.Run(here, func(t *testing.T) {
			var raw []struct {
				Type    string          `json:"type"`
				Payload json.RawMessage `json:"payload"`
			}
			if err := json.Unmarshal([]byte(parityIDs.Replace(parityFile(t, "../bedrock/testdata/stream-"+pair.bedrock+".json"))), &raw); err != nil {
				t.Fatal(err)
			}
			evs := make([]bedrocktest.StreamEvent, len(raw))
			for i, r := range raw {
				evs[i] = bedrocktest.Event(r.Type, string(r.Payload))
			}
			bst, err := parityBedrock(t, bedrocktest.Stream(evs...)).ChatCompletionStream(context.Background(),
				&provider.ChatRequest{Model: "claude", Stream: true,
					RawBody: []byte(parityRequest + `,"stream":true,"stream_options":{"include_usage":true}}`)})
			if err != nil {
				t.Fatalf("bedrock: %v", err)
			}
			body := io.NopCloser(strings.NewReader(parityFile(t, "testdata/stream-"+here+".sse")))
			ast := anthropicchat.NewStream(context.Background(), body, "claude", true)
			want, got := parityChunks(t, bst), parityChunks(t, ast)
			if len(got) != len(want) {
				t.Fatalf("%d chunks, Bedrock %d:\n  %s\nbedrock\n  %s", len(got), len(want), strings.Join(got, "\n  "), strings.Join(want, "\n  "))
			}
			for i := range got {
				if got[i] != want[i] {
					t.Errorf("chunk %d:\n  got     %s\n  bedrock %s", i, got[i], want[i])
				}
			}
		})
	}
}

func parityChunks(t *testing.T, st provider.Stream) []string {
	t.Helper()
	defer st.Close()
	var out []string
	for {
		c, err := st.Next()
		if err == io.EOF {
			return out
		}
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		out = append(out, parityNormalize(string(c)))
	}
}
