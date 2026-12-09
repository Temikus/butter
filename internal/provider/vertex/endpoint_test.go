package vertex

import (
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/temikus/butter/internal/provider"
)

func TestUpstreamError(t *testing.T) {
	tests := []struct {
		status, wantStatus int
		body               string
		wantLen            int
	}{
		{http.StatusTooManyRequests, http.StatusTooManyRequests, `{"error":"quota"}`, len(`{"error":"quota"}`)},
		{http.StatusFound, http.StatusBadGateway, "moved", len("moved")},
		{http.StatusInternalServerError, http.StatusInternalServerError, strings.Repeat("x", maxErrorBody+10), maxErrorBody},
	}
	for _, tt := range tests {
		resp := &http.Response{StatusCode: tt.status, Body: io.NopCloser(strings.NewReader(tt.body))}
		var pe *provider.ProviderError
		if !errors.As(upstreamError(resp), &pe) {
			t.Fatalf("status %d: not a ProviderError", tt.status)
		}
		if pe.StatusCode != tt.wantStatus || len(pe.Message) != tt.wantLen || !strings.HasPrefix(tt.body, pe.Message) {
			t.Errorf("status %d: got %d with %d-byte message, want %d with %d bytes", tt.status, pe.StatusCode, len(pe.Message), tt.wantStatus, tt.wantLen)
		}
	}
}

func TestLocationBaseURL(t *testing.T) {
	tests := []struct {
		name, baseURL, loc, want string
	}{
		{"global", "", "global", "https://aiplatform.googleapis.com/v1/projects/p-1/locations/global"},
		{"us multi-region", "", "us", "https://aiplatform.us.rep.googleapis.com/v1/projects/p-1/locations/us"},
		{"eu multi-region", "", "eu", "https://aiplatform.eu.rep.googleapis.com/v1/projects/p-1/locations/eu"},
		{"region", "", "us-east5", "https://us-east5-aiplatform.googleapis.com/v1/projects/p-1/locations/us-east5"},
		{"base_url override", "http://127.0.0.1:9999/", "us-east5", "http://127.0.0.1:9999/v1/projects/p-1/locations/us-east5"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := locationBaseURL(tt.baseURL, "p-1", tt.loc); got != tt.want {
				t.Errorf("got %q, want %q", got, tt.want)
			}
		})
	}
}

func TestValidLocation(t *testing.T) {
	for _, ok := range []string{"global", "us", "eu", "us-central1", "europe-west1"} {
		if !validLocation(ok) {
			t.Errorf("validLocation(%q) = false", ok)
		}
	}
	for _, bad := range []string{"", "US", "a.b", "a/b", "evil.com#", "-us", "us-"} {
		if validLocation(bad) {
			t.Errorf("validLocation(%q) = true", bad)
		}
	}
}

func TestLocationsSharedAndCompatBase(t *testing.T) {
	ts := newTokenServer(t)
	cfg := baseConfig(t, ts)
	cfg.BaseURL = "http://vertex.test"
	cfg.Region = "global"
	cfg.Models = map[string]ModelConfig{
		"a": {ID: "gemini-3.5-flash"},
		"b": {ID: "gemini-2.5-flash-lite", Region: "us-central1"},
		"c": {ID: "claude-sonnet-4-6", Region: "us-central1"},
	}
	p := newTestProvider(t, cfg)

	if len(p.locations) != 2 {
		t.Fatalf("locations = %d, want 2", len(p.locations))
	}
	if p.models["b"].loc != p.models["c"].loc {
		t.Error("aliases in one region do not share a location")
	}
	if p.models["a"].loc != p.defaultLoc {
		t.Error("alias without region does not use the provider default")
	}
	loc := p.locations["us-central1"]
	if loc.compat == nil {
		t.Fatal("location has no openaicompat provider")
	}
	if got, want := loc.compatBaseURL(), "http://vertex.test/v1/projects/test-project/locations/us-central1/endpoints/openapi"; got != want {
		t.Errorf("compat base = %q, want %q", got, want)
	}
	if got, want := p.models["c"].publisherURL("rawPredict"), "http://vertex.test/v1/projects/test-project/locations/us-central1/publishers/anthropic/models/claude-sonnet-4-6:rawPredict"; got != want {
		t.Errorf("publisherURL = %q, want %q", got, want)
	}
}
