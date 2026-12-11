//go:build integration

package integration

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/temikus/butter/internal/provider/bedrock"
	"github.com/temikus/butter/internal/provider/bedrock/bedrocktest"
)

// Prompt caching on Bedrock chat: injection points and cache_control_mode,
// through the real provider and AWS SDK against the bedrocktest mock.

func bedrockCacheServer(t *testing.T, models map[string]bedrock.ModelConfig) (*httptest.Server, *bedrocktest.Server) {
	t.Helper()
	mock := bedrockChatMock(t, string(bedrockFixture(t, "response-text.json")), nil)
	butter := newServerCfg().
		withBedrock(bedrock.Config{AWS: mock.AWSConfig("us-east-1"), Region: "us-east-1", Models: models}).
		withDefault("bedrock").
		build(t)
	return butter, mock
}

// A request with no cache_control gets the alias's markers: one after the
// system prompt, one after the last message.
func TestBedrockCache_InjectionPointsOnly(t *testing.T) {
	last := -1
	butter, mock := bedrockCacheServer(t, map[string]bedrock.ModelConfig{
		"claude": {ID: "us.anthropic.claude-sonnet-5-5", CacheControlInjectionPoints: []bedrock.InjectionPoint{
			{Location: "message", Role: "system"},
			{Location: "message", Index: &last, Control: &bedrock.CacheControl{Type: "ephemeral", TTL: "1h"}},
		}},
	})
	status, raw := post(t, butter.URL+"/v1/chat/completions",
		`{"model":"claude","messages":[{"role":"system","content":"Long rules."},{"role":"user","content":"hi"},{"role":"assistant","content":"hello"},{"role":"user","content":"again"}]}`, nil)
	if status != http.StatusOK {
		t.Fatalf("status %d: %s", status, raw)
	}
	req := bedrockChatDecode(t, onlyBedrockCall(t, mock).Body)
	bedrockChatEqual(t, "converse system", req["system"], `[{"text":"Long rules."},{"cachePoint":{"type":"default"}}]`)
	bedrockChatEqual(t, "converse messages", req["messages"], `[`+
		`{"role":"user","content":[{"text":"hi"}]},`+
		`{"role":"assistant","content":[{"text":"hello"}]},`+
		`{"role":"user","content":[{"text":"again"},{"cachePoint":{"type":"default","ttl":"1h"}}]}]`)
}

// Nova cannot cache tools: soft mode drops the marker and the request goes
// through; strict mode answers 400 naming the marker, with no upstream call.
func TestBedrockCache_NovaToolMarker(t *testing.T) {
	const body = `{"model":"%s","messages":[{"role":"user","content":"hi"}],` +
		`"tools":[{"type":"function","function":{"name":"f"},"cache_control":{"type":"ephemeral"}}]}`
	butter, mock := bedrockCacheServer(t, map[string]bedrock.ModelConfig{
		"nova-soft":   {ID: "amazon.nova-2-lite-v1:0"},
		"nova-strict": {ID: "amazon.nova-2-lite-v1:0", CacheControlMode: "strict"},
	})

	status, raw := post(t, butter.URL+"/v1/chat/completions", strings.Replace(body, "%s", "nova-soft", 1), nil)
	if status != http.StatusOK {
		t.Fatalf("soft: status %d: %s", status, raw)
	}
	req := bedrockChatDecode(t, onlyBedrockCall(t, mock).Body)
	bedrockChatEqual(t, "soft: converse toolConfig", req["toolConfig"], `{"tools":[{"toolSpec":{"name":"f","inputSchema":{"json":{"type":"object","properties":{}}}}}]}`)

	status, raw = post(t, butter.URL+"/v1/chat/completions", strings.Replace(body, "%s", "nova-strict", 1), nil)
	if status != http.StatusBadRequest || !strings.Contains(string(raw), `tools[0].cache_control`) {
		t.Fatalf("strict: status %d: %s", status, raw)
	}
	if n := len(mock.Calls()); n != 1 {
		t.Errorf("Bedrock calls = %d, want 1: the strict request must not reach it", n)
	}
}
