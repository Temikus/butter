package vertex

import (
	"context"
	"crypto/rsa"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/oauth2"
	"golang.org/x/oauth2/google"

	"github.com/temikus/butter/internal/provider"
)

const (
	tokenScope = "https://www.googleapis.com/auth/cloud-platform" //nolint:gosec // G101: OAuth scope URL, not a credential. #nosec G101

	// refreshMargin is how long before expiry a token is replaced.
	refreshMargin = 5 * time.Minute
	// expirySkew stops a token being sent in its last seconds of life.
	expirySkew = 10 * time.Second
	// defaultLifetime applies when the token endpoint omits expires_in.
	defaultLifetime = time.Hour

	// fetchTimeout bounds one token request. oauth2's JWT source does not
	// attach a context to its HTTP request, so this is a client Timeout.
	fetchTimeout = 10 * time.Second
	retryMin     = time.Second
	retryMax     = time.Minute
)

// accessToken is immutable once stored.
type accessToken struct {
	raw        string // the OAuth access token
	header     string // "Bearer " + raw
	refreshAt  time.Time
	validUntil time.Time
}

// newAccessToken computes refresh and validity times from the token's expiry.
// Short-lived tokens refresh at half their lifetime.
func newAccessToken(raw string, expiry, now time.Time) *accessToken {
	if expiry.IsZero() {
		expiry = now.Add(defaultLifetime)
	}
	lifetime := expiry.Sub(now)
	margin := min(refreshMargin, lifetime/2)
	skew := min(expirySkew, lifetime/4)
	return &accessToken{
		raw:        raw,
		header:     "Bearer " + raw,
		refreshAt:  expiry.Add(-margin),
		validUntil: expiry.Add(-skew),
	}
}

// tokenSource keeps a service-account access token fresh in one background
// goroutine. Reads are a single atomic load.
type tokenSource struct {
	cur        atomic.Pointer[accessToken]
	kick       chan struct{}
	load       func() ([]byte, error)
	client     *http.Client
	logger     *slog.Logger
	name       string
	errNoToken *provider.ProviderError

	cancel    context.CancelFunc
	done      chan struct{}
	closeOnce sync.Once
}

// newTokenSource makes one synchronous fetch, then starts the refresher.
// A failed first fetch is logged and retried, not returned.
func newTokenSource(name string, load func() ([]byte, error), client *http.Client, logger *slog.Logger) *tokenSource {
	var transport http.RoundTripper
	if client != nil {
		transport = client.Transport
	}
	ts := &tokenSource{
		kick:   make(chan struct{}, 1),
		load:   load,
		client: &http.Client{Transport: transport, Timeout: fetchTimeout},
		logger: logger,
		name:   name,
		errNoToken: &provider.ProviderError{
			StatusCode: http.StatusServiceUnavailable,
			Message:    fmt.Sprintf("vertex provider %q: no valid access token", name),
		},
		done: make(chan struct{}),
	}
	ctx, cancel := context.WithCancel(context.Background()) //nolint:gosec // G118: stored in ts.cancel and called by Close. #nosec G118
	ts.cancel = cancel
	ok := ts.refresh(ctx)
	go ts.run(ctx, ok)
	return ts
}

// token returns the current token, or a 503 ProviderError when none is valid.
// It never blocks: a due or missing token wakes the refresher.
func (ts *tokenSource) token() (*accessToken, error) {
	t := ts.cur.Load()
	if t == nil {
		ts.wake()
		return nil, ts.errNoToken
	}
	now := time.Now()
	if !now.Before(t.refreshAt) {
		ts.wake()
		if !now.Before(t.validUntil) {
			return nil, ts.errNoToken
		}
	}
	return t, nil
}

func (ts *tokenSource) wake() {
	select {
	case ts.kick <- struct{}{}:
	default:
	}
}

// due reports whether the stored token is missing or past its refresh time.
func (ts *tokenSource) due() bool {
	t := ts.cur.Load()
	return t == nil || !time.Now().Before(t.refreshAt)
}

func (ts *tokenSource) run(ctx context.Context, lastOK bool) {
	defer close(ts.done)
	backoff := retryMin
	for {
		var wait time.Duration
		if lastOK {
			backoff = retryMin
			wait = time.Until(ts.cur.Load().refreshAt)
		} else {
			wait = backoff
			backoff = min(backoff*2, retryMax)
		}
		// After a failure, wakes are ignored so request load cannot drive
		// fetches faster than the backoff.
		if !ts.sleep(ctx, wait, lastOK) {
			return
		}
		lastOK = ts.refresh(ctx)
	}
}

// sleep waits for d, or for a wake while the token is due. It returns false
// once ctx is done.
func (ts *tokenSource) sleep(ctx context.Context, d time.Duration, wakeable bool) bool {
	timer := time.NewTimer(d)
	defer timer.Stop()
	var kick chan struct{}
	if wakeable {
		kick = ts.kick
	}
	for {
		select {
		case <-ctx.Done():
			return false
		case <-timer.C:
			return true
		case <-kick:
			if ts.due() {
				return true
			}
		}
	}
}

// refresh fetches and stores a new token. It reports success.
func (ts *tokenSource) refresh(ctx context.Context) bool {
	if ctx.Err() != nil {
		return false
	}
	t, err := ts.fetch(ctx)
	if err != nil {
		if ctx.Err() == nil {
			ts.logger.Warn("vertex token fetch failed", "provider", ts.name, "error", err)
		}
		return false
	}
	ts.cur.Store(t)
	ts.logger.Debug("vertex token refreshed", "provider", ts.name, "refresh_at", t.refreshAt)
	return true
}

// fetch loads the credentials again (a rotated file is picked up) and
// requests a token. A new Credentials per call skips oauth2's own cache,
// which would return the old token until 10s before expiry.
func (ts *tokenSource) fetch(ctx context.Context) (*accessToken, error) {
	data, err := ts.load()
	if err != nil {
		return nil, err
	}
	ctx = context.WithValue(ctx, oauth2.HTTPClient, ts.client)
	creds, err := google.CredentialsFromJSONWithType(ctx, data, google.ServiceAccount, tokenScope)
	if err != nil {
		return nil, fmt.Errorf("loading credentials: %w", err)
	}
	tok, err := creds.TokenSource.Token()
	if err != nil {
		return nil, fmt.Errorf("fetching token: %w", err)
	}
	if tok.AccessToken == "" {
		return nil, errors.New("token endpoint returned an empty access token")
	}
	return newAccessToken(tok.AccessToken, tok.Expiry, time.Now()), nil
}

// close stops the refresher and waits for it. Safe to call more than once.
func (ts *tokenSource) close() {
	ts.closeOnce.Do(ts.cancel)
	<-ts.done
}

// credentialLoader returns a function that reads service-account JSON from
// exactly one of env (a variable holding JSON or a path) or file. A path is
// re-read on every call; JSON from the environment is read once.
func credentialLoader(env, file string) (func() ([]byte, error), error) {
	switch {
	case env != "" && file != "":
		return nil, errors.New("set only one of credentials_env and credentials_file")
	case env == "" && file == "":
		return nil, errors.New("credentials_env or credentials_file is required")
	case file != "":
		return fileLoader(file), nil
	}
	v := strings.TrimSpace(os.Getenv(env))
	if v == "" {
		return nil, fmt.Errorf("credentials_env: environment variable %q is unset or empty", env)
	}
	if strings.HasPrefix(v, "{") {
		data := []byte(v)
		return func() ([]byte, error) { return data, nil }, nil
	}
	return fileLoader(v), nil
}

func fileLoader(path string) func() ([]byte, error) {
	return func() ([]byte, error) {
		data, err := os.ReadFile(path) //nolint:gosec // G304: path comes from operator config.
		if err != nil {
			return nil, fmt.Errorf("reading credentials file: %w", err)
		}
		return data, nil
	}
}

// validateServiceAccount checks the JSON is a usable service-account key
// without contacting the token endpoint. Errors never include the JSON.
func validateServiceAccount(data []byte) error {
	if _, err := google.CredentialsFromJSONWithType(context.Background(), data, google.ServiceAccount, tokenScope); err != nil {
		return fmt.Errorf("credentials: %w", err)
	}
	var f struct {
		ClientEmail string `json:"client_email"`
		PrivateKey  string `json:"private_key"`
	}
	if err := json.Unmarshal(data, &f); err != nil {
		return fmt.Errorf("credentials: %w", err)
	}
	if f.ClientEmail == "" {
		return errors.New("credentials: client_email is missing")
	}
	if !validPrivateKey([]byte(f.PrivateKey)) {
		return errors.New("credentials: private key is not a PEM, PKCS#1 or PKCS#8 RSA key")
	}
	return nil
}

// validPrivateKey accepts the same encodings as oauth2's JWT signer.
func validPrivateKey(key []byte) bool {
	if block, _ := pem.Decode(key); block != nil {
		key = block.Bytes
	}
	if _, err := x509.ParsePKCS1PrivateKey(key); err == nil {
		return true
	}
	k, err := x509.ParsePKCS8PrivateKey(key)
	if err != nil {
		return false
	}
	_, ok := k.(*rsa.PrivateKey)
	return ok
}
