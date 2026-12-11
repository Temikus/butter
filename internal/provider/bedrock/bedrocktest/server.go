// Package bedrocktest is a mock Bedrock Runtime API for tests. Point the
// real AWS SDK at it with AWSConfig: it records each call and replies from
// a handler the test sets, including binary event-stream replies.
package bedrocktest

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/smithy-go/eventstream"
)

// Operations, as the Bedrock Runtime API names them.
const (
	OpConverse                      = "Converse"
	OpConverseStream                = "ConverseStream"
	OpInvokeModel                   = "InvokeModel"
	OpInvokeModelWithResponseStream = "InvokeModelWithResponseStream"
)

// operations maps the last path segment of /model/{modelId}/<op>.
var operations = map[string]string{
	"converse":                    OpConverse,
	"converse-stream":             OpConverseStream,
	"invoke":                      OpInvokeModel,
	"invoke-with-response-stream": OpInvokeModelWithResponseStream,
}

// Call is one request the server received.
type Call struct {
	Operation string // one of the Op constants; empty for an unknown path
	ModelID   string // unescaped modelId path parameter
	Region    string // from the SigV4 credential scope
	Header    http.Header
	Body      []byte
}

// Reply is what the server sends for one call.
type Reply struct {
	Status int // 0 means 200
	Header http.Header
	Body   []byte
	// Events, when non-nil, replaces Body with an event-stream body.
	Events []StreamEvent
	// Stall, when set, sends the headers and Body (or Events), then holds
	// the response open until the client leaves or StallLimit passes.
	Stall bool
}

// StallLimit ends a stalled reply that no client timeout ended, so a test
// that should have timed out fails instead of hanging.
const StallLimit = 10 * time.Second

// StreamEvent is one event-stream message.
type StreamEvent struct {
	Type      string // event type, or exception type when Exception is set
	Exception bool
	Payload   []byte // JSON
}

// Handler builds the reply for a call.
type Handler func(Call) Reply

// Server is the mock. A nil handler answers every call with a 500.
type Server struct {
	*httptest.Server
	mu      sync.Mutex
	handler Handler
	calls   []Call
	noLog   bool
}

// New starts a server that is closed when the test ends.
func New(t testing.TB, h Handler) *Server {
	t.Helper()
	s := &Server{handler: h}
	s.Server = httptest.NewServer(http.HandlerFunc(s.serve))
	t.Cleanup(s.Close)
	return s
}

// SetHandler replaces the handler for later calls.
func (s *Server) SetHandler(h Handler) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.handler = h
}

// Calls returns a copy of the calls recorded so far.
func (s *Server) Calls() []Call {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]Call, len(s.calls))
	for i, c := range s.calls {
		out[i] = c.clone()
	}
	return out
}

func (c Call) clone() Call {
	c.Header = c.Header.Clone()
	c.Body = bytes.Clone(c.Body)
	return c
}

// StopLogging stops recording calls, so benchmarks do not grow memory.
func (s *Server) StopLogging() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.noLog = true
}

// AWSConfig is an SDK config for region that sends every call to s, signs
// with dummy credentials and does not retry.
func (s *Server) AWSConfig(region string) aws.Config {
	return aws.Config{
		Region:       region,
		BaseEndpoint: aws.String(s.URL),
		HTTPClient:   s.Client(),
		Credentials: aws.CredentialsProviderFunc(func(context.Context) (aws.Credentials, error) {
			return aws.Credentials{AccessKeyID: "test", SecretAccessKey: "test"}, nil
		}),
		RetryMaxAttempts: 1,
	}
}

func (s *Server) serve(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	c := Call{Header: r.Header.Clone(), Body: body, Region: signingRegion(r.Header.Get("Authorization"))}
	c.Operation, c.ModelID = parsePath(r.URL.EscapedPath())

	s.mu.Lock()
	if !s.noLog {
		s.calls = append(s.calls, c.clone()) // the handler gets c and may change it
	}
	h := s.handler
	s.mu.Unlock()

	var rep Reply
	switch {
	case c.Operation == "" || r.Method != http.MethodPost:
		rep = Error(http.StatusNotFound, "UnknownOperationException", "bedrocktest: no operation at "+r.URL.Path)
	case h == nil:
		rep = Error(http.StatusInternalServerError, "InternalServerException", "bedrocktest: no handler set")
	default:
		rep = h(c)
	}
	write(w, rep)
	if rep.Stall {
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		select {
		case <-r.Context().Done():
		case <-time.After(StallLimit):
		}
	}
}

// parsePath reads /model/{modelId}/<op>. The SDK escapes "/" and ":" in
// the model ID, so split the escaped path.
func parsePath(escaped string) (op, modelID string) {
	rest, ok := strings.CutPrefix(escaped, "/model/")
	if !ok {
		return "", ""
	}
	i := strings.LastIndexByte(rest, '/')
	if i < 0 {
		return "", ""
	}
	id, err := url.PathUnescape(rest[:i])
	if err != nil {
		return "", ""
	}
	return operations[rest[i+1:]], id
}

// signingRegion reads the region from "Credential=AKID/date/region/service/aws4_request".
func signingRegion(auth string) string {
	_, cred, ok := strings.Cut(auth, "Credential=")
	if !ok {
		return ""
	}
	cred, _, _ = strings.Cut(cred, ",")
	parts := strings.Split(cred, "/")
	if len(parts) < 3 {
		return ""
	}
	return parts[2]
}

func write(w http.ResponseWriter, rep Reply) {
	for k, vs := range rep.Header {
		for _, v := range vs {
			w.Header().Add(k, v)
		}
	}
	status := rep.Status
	if status == 0 {
		status = http.StatusOK
	}
	if rep.Events == nil {
		if w.Header().Get("Content-Type") == "" {
			w.Header().Set("Content-Type", "application/json")
		}
		w.WriteHeader(status)
		_, _ = w.Write(rep.Body)
		return
	}

	w.Header().Set("Content-Type", "application/vnd.amazon.eventstream")
	w.WriteHeader(status)
	f, _ := w.(http.Flusher)
	enc := eventstream.NewEncoder()
	var buf bytes.Buffer
	for _, ev := range rep.Events {
		buf.Reset()
		if err := enc.Encode(&buf, message(ev)); err != nil {
			panic(fmt.Sprintf("bedrocktest: encoding event %q: %v", ev.Type, err))
		}
		if _, err := w.Write(buf.Bytes()); err != nil {
			return // client went away
		}
		if f != nil {
			f.Flush()
		}
	}
}

func message(ev StreamEvent) eventstream.Message {
	var h eventstream.Headers
	if ev.Exception {
		h.Set(eventstream.MessageTypeHeader, eventstream.StringValue(eventstream.ExceptionMessageType))
		h.Set(eventstream.ExceptionTypeHeader, eventstream.StringValue(ev.Type))
	} else {
		h.Set(eventstream.MessageTypeHeader, eventstream.StringValue(eventstream.EventMessageType))
		h.Set(eventstream.EventTypeHeader, eventstream.StringValue(ev.Type))
	}
	h.Set(eventstream.ContentTypeHeader, eventstream.StringValue("application/json"))
	return eventstream.Message{Headers: h, Payload: ev.Payload}
}

// JSON is a 200 reply with a JSON body.
func JSON(body string) Reply {
	return Reply{Body: []byte(body)}
}

// Error is an AWS JSON error reply, for example
// Error(429, "ThrottlingException", "Too many requests").
func Error(status int, errType, msg string) Reply {
	b, _ := json.Marshal(map[string]string{"message": msg})
	return Reply{
		Status: status,
		Header: http.Header{"X-Amzn-Errortype": {errType}},
		Body:   b,
	}
}

// Stream is a 200 event-stream reply.
func Stream(events ...StreamEvent) Reply {
	return Reply{Events: append([]StreamEvent{}, events...)}
}

// Event is an event of type typ (for ConverseStream: messageStart,
// contentBlockDelta, metadata and so on) with a JSON payload.
func Event(typ, payload string) StreamEvent {
	return StreamEvent{Type: typ, Payload: []byte(payload)}
}

// Exception is a mid-stream error event; typ is the stream's member name,
// such as throttlingException.
func Exception(typ, msg string) StreamEvent {
	b, _ := json.Marshal(map[string]string{"message": msg})
	return StreamEvent{Type: typ, Exception: true, Payload: b}
}

// Chunk is an InvokeModelWithResponseStream chunk carrying payload.
func Chunk(payload string) StreamEvent {
	b, _ := json.Marshal(map[string]string{"bytes": base64.StdEncoding.EncodeToString([]byte(payload))})
	return StreamEvent{Type: "chunk", Payload: b}
}
