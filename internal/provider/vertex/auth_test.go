package vertex

import (
	"errors"
	"net/http"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/temikus/butter/internal/provider"
)

func writeFile(path string, data []byte) error {
	return os.WriteFile(path, data, 0o600)
}

func TestTokenCachedAcrossCalls(t *testing.T) {
	ts := newTokenServer(t)
	p := newTestProvider(t, baseConfig(t, ts))

	for range 100 {
		tok, err := p.tokens.token()
		if err != nil {
			t.Fatalf("token: %v", err)
		}
		if tok.raw != "tok-1" || tok.header != "Bearer tok-1" {
			t.Fatalf("token = %q / %q", tok.raw, tok.header)
		}
	}
	if n := ts.hits.Load(); n != 1 {
		t.Fatalf("token endpoint hits = %d, want 1", n)
	}
}

func TestTokenRefreshBeforeExpiry(t *testing.T) {
	ts := newTokenServer(t)
	ts.expiresIn.Store(2) // refresh at 1s, valid until 1.5s
	p := newTestProvider(t, baseConfig(t, ts))

	start := time.Now()
	var last string
	for time.Since(start) < 3*time.Second {
		tok, err := p.tokens.token()
		if err != nil {
			t.Fatalf("token at %v: %v (a valid token must be served throughout)", time.Since(start), err)
		}
		last = tok.raw
		if ts.hits.Load() >= 3 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if ts.hits.Load() < 3 || last == "tok-1" {
		t.Fatalf("hits = %d, last token %q: want proactive refreshes", ts.hits.Load(), last)
	}
}

func TestTokenSingleFetchUnderConcurrentLoad(t *testing.T) {
	ts := newTokenServer(t)
	ts.delay.Store(int64(200 * time.Millisecond))
	ts.status.Store(http.StatusInternalServerError)
	p := newTestProvider(t, baseConfig(t, ts)) // initial fetch fails
	if n := ts.hits.Load(); n != 1 {
		t.Fatalf("hits after New = %d, want 1", n)
	}
	ts.status.Store(0)

	// Many callers with no valid token all wake the refresher; it must fetch once
	// per backoff step, not once per caller.
	var wg sync.WaitGroup
	for range 64 {
		wg.Go(func() {
			for range 50 {
				_, _ = p.tokens.token()
			}
		})
	}
	wg.Wait()
	waitFor(t, func() bool { _, err := p.tokens.token(); return err == nil })
	if n := ts.hits.Load(); n != 2 {
		t.Fatalf("hits = %d, want 2 (initial failure + one retry)", n)
	}
}

func TestTokenDueRefreshCollapses(t *testing.T) {
	ts := newTokenServer(t)
	p := newTestProvider(t, baseConfig(t, ts))

	// Make the current token due for refresh but still valid.
	tok, _ := p.tokens.token()
	p.tokens.cur.Store(newAccessToken(tok.raw, time.Now().Add(2*time.Minute), time.Now().Add(-time.Hour)))
	ts.delay.Store(int64(100 * time.Millisecond))

	var wg sync.WaitGroup
	for range 64 {
		wg.Go(func() {
			for range 50 {
				if _, err := p.tokens.token(); err != nil {
					t.Errorf("token blocked or failed while still valid: %v", err)
					return
				}
			}
		})
	}
	wg.Wait()
	waitFor(t, func() bool { t2, _ := p.tokens.token(); return t2 != nil && t2.raw == "tok-2" })
	if n := ts.hits.Load(); n != 2 {
		t.Fatalf("hits = %d, want 2", n)
	}
}

func TestToken503WhenEndpointFails(t *testing.T) {
	ts := newTokenServer(t)
	ts.status.Store(http.StatusInternalServerError)
	p := newTestProvider(t, baseConfig(t, ts)) // not fatal

	_, err := p.tokens.token()
	var pe *provider.ProviderError
	if !errors.As(err, &pe) || pe.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("err = %v, want ProviderError 503", err)
	}

	// Retried in the background; recovers without a restart.
	ts.status.Store(0)
	waitFor(t, func() bool { _, err := p.tokens.token(); return err == nil })
}

func TestTokenRotatedFilePickedUp(t *testing.T) {
	ts1 := newTokenServer(t)
	ts2 := newTokenServer(t)
	cfg := baseConfig(t, ts1)
	p := newTestProvider(t, cfg)
	if _, err := p.tokens.token(); err != nil {
		t.Fatal(err)
	}

	// Rotate the key file to one whose token_uri is ts2, then force a refresh.
	if err := writeFile(cfg.CredentialsFile, testSA(t, ts2.URL)); err != nil {
		t.Fatal(err)
	}
	tok, _ := p.tokens.token()
	p.tokens.cur.Store(newAccessToken(tok.raw, time.Now().Add(2*time.Minute), time.Now().Add(-time.Hour)))
	_, _ = p.tokens.token()

	waitFor(t, func() bool { return ts2.hits.Load() == 1 })
}

func TestCredentialsEnvJSONAndPath(t *testing.T) {
	ts := newTokenServer(t)

	t.Run("json", func(t *testing.T) {
		t.Setenv("BUTTER_VERTEX_TEST_SA", "  "+string(testSA(t, ts.URL)))
		cfg := baseConfig(t, ts)
		cfg.CredentialsFile = ""
		cfg.CredentialsEnv = "BUTTER_VERTEX_TEST_SA"
		p := newTestProvider(t, cfg)
		if _, err := p.tokens.token(); err != nil {
			t.Fatalf("token: %v", err)
		}
	})
	t.Run("path", func(t *testing.T) {
		t.Setenv("BUTTER_VERTEX_TEST_SA", writeSA(t, ts.URL))
		cfg := baseConfig(t, ts)
		cfg.CredentialsFile = ""
		cfg.CredentialsEnv = "BUTTER_VERTEX_TEST_SA"
		p := newTestProvider(t, cfg)
		if _, err := p.tokens.token(); err != nil {
			t.Fatalf("token: %v", err)
		}
	})
}

func TestCloseStopsRefresher(t *testing.T) {
	ts := newTokenServer(t)
	p, err := New(baseConfig(t, ts), nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Close(); err != nil {
		t.Fatal(err)
	}
	if err := p.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	select {
	case <-p.tokens.done:
	default:
		t.Fatal("refresher goroutine still running after Close")
	}
}

func TestNewAccessTokenTiming(t *testing.T) {
	now := time.Now()
	tests := []struct {
		name          string
		expiry        time.Time
		wantRefreshAt time.Time
		wantValidTo   time.Time
	}{
		{"one hour", now.Add(time.Hour), now.Add(55 * time.Minute), now.Add(time.Hour - 10*time.Second)},
		{"short", now.Add(2 * time.Second), now.Add(time.Second), now.Add(1500 * time.Millisecond)},
		{"zero expiry means one hour", time.Time{}, now.Add(55 * time.Minute), now.Add(time.Hour - 10*time.Second)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tok := newAccessToken("x", tt.expiry, now)
			if !tok.refreshAt.Equal(tt.wantRefreshAt) {
				t.Errorf("refreshAt = %v, want %v", tok.refreshAt.Sub(now), tt.wantRefreshAt.Sub(now))
			}
			if !tok.validUntil.Equal(tt.wantValidTo) {
				t.Errorf("validUntil = %v, want %v", tok.validUntil.Sub(now), tt.wantValidTo.Sub(now))
			}
		})
	}
}

func BenchmarkTokenRead(b *testing.B) {
	ts := newTokenServer(b)
	p := newTestProvider(b, baseConfig(b, ts))
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if _, err := p.tokens.token(); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkTokenReadParallel(b *testing.B) {
	ts := newTokenServer(b)
	p := newTestProvider(b, baseConfig(b, ts))
	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			if _, err := p.tokens.token(); err != nil {
				b.Error(err)
				return
			}
		}
	})
}
