package vertex

import (
	"encoding/json"
	"errors"
	"net/http"
	"slices"
	"testing"

	"github.com/temikus/butter/internal/provider"
)

// unsafeModelNames could change the request URL if placed in a path.
var unsafeModelNames = []string{
	"", "/x", "x/", "/", ".", "..", "google/.", "google/..", "../x",
	"google/../../..",
	"google/../../../../projects/other-proj/locations/us-central1/publishers/google/models/gemini",
	"anthropic/x:rawPredict?alt=sse#",
	"google/x/../../y",
	"a b", "x%2fy", "x?y", "x#y", "x:y", "x\\y",
}

func TestSplitPublisher(t *testing.T) {
	tests := []struct{ in, pub, id string }{
		{"gemini-3.5-flash", "google", "gemini-3.5-flash"},
		{"claude-sonnet-4-6", "anthropic", "claude-sonnet-4-6"},
		{"anthropic/claude-sonnet-5", "anthropic", "claude-sonnet-5"},
		{"google/gemini-2.5-pro", "google", "gemini-2.5-pro"},
		{"meta/llama-4", "meta", "llama-4"},
		{"text-embedding-005", "google", "text-embedding-005"},
		{"claude-sonnet-4-6@20250514", "anthropic", "claude-sonnet-4-6@20250514"},
		{"anthropic/claude-sonnet-4-6@20250514", "anthropic", "claude-sonnet-4-6@20250514"},
		{"Model_v1.2", "google", "Model_v1.2"},
	}
	for _, tt := range tests {
		pub, id, ok := splitPublisher(tt.in)
		if !ok || pub != tt.pub || id != tt.id {
			t.Errorf("splitPublisher(%q) = %q, %q, %v; want %q, %q", tt.in, pub, id, ok, tt.pub, tt.id)
		}
	}
	for _, bad := range unsafeModelNames {
		if _, _, ok := splitPublisher(bad); ok {
			t.Errorf("splitPublisher(%q) ok", bad)
		}
	}
}

func TestResolveModelAliasesAndOverrides(t *testing.T) {
	ts := newTokenServer(t)
	cfg := baseConfig(t, ts)
	cfg.Region = "us"
	cfg.SafetySettings = json.RawMessage(`[{"category":"HARM_CATEGORY_HARASSMENT","method":"SEVERITY","threshold":"BLOCK_LOW_AND_ABOVE"}]`)
	cfg.DropParams = []string{"encoding_format"}
	cfg.Models = map[string]ModelConfig{
		"inherit": {ID: "gemini-3.5-flash"},
		"override": {
			ID:                 "gemini-2.5-flash-lite",
			Region:             "us-central1",
			SafetySettings:     json.RawMessage(`[{"category":"HARM_CATEGORY_HATE_SPEECH","threshold":"BLOCK_NONE"}]`),
			SafetySettingsMode: SafetyModeEnforce,
			DropParams:         []string{"logit_bias"},
		},
		"cleared":  {ID: "gemini-3.5-flash", SafetySettings: json.RawMessage(`[]`), DropParams: []string{}},
		"claude":   {ID: "claude-sonnet-4-6", Region: "us-east5"},
		"explicit": {ID: "anthropic/claude-sonnet-5", Region: "global"},
	}
	p := newTestProvider(t, cfg)

	m, err := p.resolveModel("inherit")
	if err != nil {
		t.Fatal(err)
	}
	if m.alias != "inherit" || m.publisher != "google" || m.id != "gemini-3.5-flash" || m.loc.name != "us" || m.unlisted {
		t.Errorf("inherit = %+v", m)
	}
	if string(m.safety) != string(cfg.SafetySettings) || m.safetyMode != SafetyModeDefault {
		t.Errorf("inherit safety = %s / %q", m.safety, m.safetyMode)
	}
	if !slices.Equal(m.dropParams, []string{"encoding_format"}) {
		t.Errorf("inherit dropParams = %v", m.dropParams)
	}

	m, _ = p.resolveModel("override")
	if m.loc.name != "us-central1" || m.safetyMode != SafetyModeEnforce ||
		string(m.safety) != `[{"category":"HARM_CATEGORY_HATE_SPEECH","threshold":"BLOCK_NONE"}]` ||
		!slices.Equal(m.dropParams, []string{"logit_bias"}) {
		t.Errorf("override did not replace provider values: %+v", m)
	}

	m, _ = p.resolveModel("cleared")
	if m.safety != nil || len(m.dropParams) != 0 {
		t.Errorf("explicit empty values did not replace provider values: safety=%s drop=%v", m.safety, m.dropParams)
	}

	m, _ = p.resolveModel("claude")
	if m.publisher != "anthropic" || m.id != "claude-sonnet-4-6" || m.loc.name != "us-east5" {
		t.Errorf("claude = %+v", m)
	}
	m, _ = p.resolveModel("explicit")
	if m.publisher != "anthropic" || m.id != "claude-sonnet-5" || m.loc.name != "global" {
		t.Errorf("explicit = %+v", m)
	}
}

func TestResolveModelUnlisted(t *testing.T) {
	ts := newTokenServer(t)

	t.Run("refused", func(t *testing.T) {
		p := newTestProvider(t, baseConfig(t, ts))
		before := ts.hits.Load()
		_, err := p.resolveModel("gemini-2.5-pro")
		var pe *provider.ProviderError
		if !errors.As(err, &pe) || pe.StatusCode != http.StatusNotFound {
			t.Fatalf("err = %v, want ProviderError 404", err)
		}
		if ts.hits.Load() != before {
			t.Error("unlisted lookup made an upstream call")
		}
	})

	t.Run("allowed", func(t *testing.T) {
		cfg := baseConfig(t, ts)
		cfg.AllowUnlistedModels = true
		cfg.DropParams = []string{"encoding_format"}
		p := newTestProvider(t, cfg)

		m, err := p.resolveModel("claude-haiku-4-5-20251001")
		if err != nil {
			t.Fatal(err)
		}
		if !m.unlisted || m.publisher != "anthropic" || m.id != "claude-haiku-4-5-20251001" || m.loc != p.defaultLoc {
			t.Errorf("unlisted = %+v", m)
		}
		if !slices.Equal(m.dropParams, []string{"encoding_format"}) || m.safetyMode != SafetyModeDefault {
			t.Errorf("unlisted did not take provider defaults: %+v", m)
		}

		m, _ = p.resolveModel("meta/llama-4")
		if m.publisher != "meta" || m.id != "llama-4" {
			t.Errorf("unlisted publisher form = %+v", m)
		}

		// Listed names still resolve to their alias.
		m, _ = p.resolveModel("gemini-flash")
		if m.unlisted || m.id != "gemini-3.5-flash" {
			t.Errorf("listed alias = %+v", m)
		}

		for _, name := range unsafeModelNames {
			_, err = p.resolveModel(name)
			var pe *provider.ProviderError
			if !errors.As(err, &pe) || pe.StatusCode != http.StatusNotFound {
				t.Errorf("unlisted name %q: err = %v, want 404", name, err)
			}
		}
	})
}

func TestEmptySafetySettingsResolveToNil(t *testing.T) {
	ts := newTokenServer(t)
	for _, raw := range []string{`[]`, `null`, ` [ ] `} {
		t.Run(raw, func(t *testing.T) {
			cfg := baseConfig(t, ts)
			cfg.AllowUnlistedModels = true
			cfg.SafetySettings = json.RawMessage(raw)
			cfg.Models = map[string]ModelConfig{
				"inherit": {ID: "gemini-3.5-flash"},
				"alias":   {ID: "gemini-3.5-flash", SafetySettings: json.RawMessage(raw)},
			}
			p := newTestProvider(t, cfg)
			for _, name := range []string{"inherit", "alias", "unlisted-gemini"} {
				m, err := p.resolveModel(name)
				if err != nil {
					t.Fatal(err)
				}
				if m.safety != nil {
					t.Errorf("%s: safety = %q, want nil", name, m.safety)
				}
			}
		})
	}

	// An alias's empty value still replaces non-empty provider settings.
	cfg := baseConfig(t, ts)
	cfg.SafetySettings = json.RawMessage(`[{"category":"X","threshold":"Y"}]`)
	cfg.Models = map[string]ModelConfig{"a": {ID: "g", SafetySettings: json.RawMessage(`null`)}}
	p := newTestProvider(t, cfg)
	if m, _ := p.resolveModel("a"); m.safety != nil {
		t.Errorf("alias null did not clear provider settings: %q", m.safety)
	}
}

func BenchmarkResolveModel(b *testing.B) {
	ts := newTokenServer(b)
	p := newTestProvider(b, baseConfig(b, ts))
	b.ReportAllocs()
	for b.Loop() {
		if _, err := p.resolveModel("gemini-flash"); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkResolveModelUnlisted prices a name not in models under
// allow_unlisted_models: a per-request copy of the provider defaults.
func BenchmarkResolveModelUnlisted(b *testing.B) {
	ts := newTokenServer(b)
	cfg := baseConfig(b, ts)
	cfg.AllowUnlistedModels = true
	p := newTestProvider(b, cfg)
	b.ReportAllocs()
	for b.Loop() {
		if _, err := p.resolveModel("gemini-2.5-pro"); err != nil {
			b.Fatal(err)
		}
	}
}
