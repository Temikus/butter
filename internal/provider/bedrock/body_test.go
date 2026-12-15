package bedrock

import (
	"context"
	"io"
	"net"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"

	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
)

// slowConn holds each Write for a while after sending it, and reads the
// reply in small, paced pieces. Then the reply comes back, and is still
// being read, when net/http finishes writing the request.
type slowConn struct{ net.Conn }

func (c slowConn) Write(p []byte) (int, error) {
	n, err := c.Conn.Write(p)
	time.Sleep(10 * time.Millisecond)
	return n, err
}

func (c slowConn) Read(p []byte) (int, error) {
	time.Sleep(time.Millisecond)
	return c.Conn.Read(p[:min(len(p), 512)])
}

func slowClient() *http.Client {
	var d net.Dialer
	return &http.Client{Transport: &http.Transport{
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			c, err := d.DialContext(ctx, network, addr)
			if err != nil {
				return nil, err
			}
			return slowConn{c}, nil
		},
	}}
}

type okClient struct{ resp *http.Response }

func (c okClient) Do(*http.Request) (*http.Response, error) { return c.resp, nil }

// The shim's own cost per call, without the network.
func BenchmarkEOFSafeClient(b *testing.B) {
	c := eofSafeClient{okClient{&http.Response{StatusCode: http.StatusOK}}}
	req, _ := http.NewRequest(http.MethodPost, "http://bedrock.invalid/", nil)
	body := io.NopCloser(strings.NewReader(`{}`))
	b.ReportAllocs()
	for b.Loop() {
		req.Body = body
		if _, err := c.Do(req); err != nil {
			b.Fatal(err)
		}
	}
}

// The SDK closes the request body as soon as the reply headers arrive.
// net/http must not take that as a write error and close the connection
// under the reply body, for every operation.
func TestRequestBodyClosedUnderReply(t *testing.T) {
	text := strings.Repeat("a", 16<<10)
	s := bedrocktest.New(t, func(c bedrocktest.Call) bedrocktest.Reply {
		switch c.Operation {
		case bedrocktest.OpInvokeModel:
			return bedrocktest.JSON(`{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"text","text":"` + text + `"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":1}}`)
		case bedrocktest.OpInvokeModelWithResponseStream:
			return bedrocktest.Stream(
				bedrocktest.Chunk(`{"type":"content_block_delta","delta":{"type":"text_delta","text":"`+text+`"}}`),
				bedrocktest.Chunk(`{"type":"message_stop"}`),
			)
		case bedrocktest.OpConverse:
			return bedrocktest.JSON(`{"output":{"message":{"role":"assistant","content":[{"text":"` + text + `"}]}},"stopReason":"end_turn","usage":{"inputTokens":3,"outputTokens":1,"totalTokens":4},"metrics":{"latencyMs":1}}`)
		case bedrocktest.OpConverseStream:
			return bedrocktest.Stream(
				bedrocktest.Event("contentBlockDelta", `{"contentBlockIndex":0,"delta":{"text":"`+text+`"}}`),
				bedrocktest.Event("messageStop", `{"stopReason":"end_turn"}`),
			)
		}
		return bedrocktest.Error(http.StatusBadRequest, "ValidationException", "unexpected")
	})
	cfg := s.AWSConfig("us-east-1")
	cfg.HTTPClient = slowClient()
	p, err := NewFromConfig(Config{AWS: cfg, Models: map[string]ModelConfig{"nova": {ID: "amazon.nova-2-lite-v1:0"}}})
	if err != nil {
		t.Fatal(err)
	}
	m, _ := p.resolveModel("nova")
	cr := &converseRequest{Messages: []types.Message{{
		Role:    types.ConversationRoleUser,
		Content: []types.ContentBlock{&types.ContentBlockMemberText{Value: "hello"}},
	}}}
	messages := func(stream bool) func() error {
		body := `{"model":"claude-x-1","max_tokens":8,"messages":[]}`
		if stream {
			body = `{"model":"claude-x-1","stream":true,"max_tokens":8,"messages":[]}`
		}
		return func() error {
			resp, err := p.HandleAnthropicNative(context.Background(), []byte(body), nil)
			if err != nil {
				return err
			}
			defer func() { _ = resp.Body.Close() }()
			_, err = io.Copy(io.Discard, resp.Body)
			return err
		}
	}

	for name, call := range map[string]func() error{
		"InvokeModel":                   messages(false),
		"InvokeModelWithResponseStream": messages(true),
		"Converse":                      func() error { _, err := converse(context.Background(), m, cr); return err },
		"ConverseStream": func() error {
			out, err := converseStream(context.Background(), m, cr)
			if err != nil {
				return err
			}
			es := out.GetStream()
			for range es.Events() {
			}
			_ = es.Close()
			return es.Err()
		},
	} {
		t.Run(name, func(t *testing.T) {
			if err := call(); err != nil {
				t.Fatal(err)
			}
		})
	}
}
