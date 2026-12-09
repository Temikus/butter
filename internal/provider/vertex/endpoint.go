package vertex

import (
	"io"
	"net/http"
	"net/url"
	"strings"

	"github.com/temikus/butter/internal/provider"
	"github.com/temikus/butter/internal/provider/openaicompat"
)

// location is one Vertex location of the provider's project. Aliases in the
// same location share it.
type location struct {
	name    string
	baseURL string // {scheme}://{host}/v1/projects/{project}/locations/{name}
	// compat sends OpenAI-format chat to this location's
	// /endpoints/openapi base; the caller passes the token as APIKey.
	compat *openaicompat.Provider
}

func newLocation(providerName, baseURL, project, name string, client *http.Client) *location {
	l := &location{name: name, baseURL: locationBaseURL(baseURL, project, name)}
	l.compat = openaicompat.New(providerName, l.compatBaseURL(), client)
	return l
}

func (l *location) compatBaseURL() string {
	return l.baseURL + "/endpoints/openapi"
}

// host maps a location to its Vertex API host.
func host(loc string) string {
	switch loc {
	case "global":
		return "aiplatform.googleapis.com"
	case "us", "eu":
		return "aiplatform." + loc + ".rep.googleapis.com"
	}
	return loc + "-aiplatform.googleapis.com"
}

// locationBaseURL builds the project/location prefix. A non-empty baseURL
// replaces the scheme and host.
func locationBaseURL(baseURL, project, loc string) string {
	origin := "https://" + host(loc)
	if baseURL != "" {
		origin = strings.TrimRight(baseURL, "/")
	}
	return origin + "/v1/projects/" + url.PathEscape(project) + "/locations/" + loc
}

// validLocation accepts lowercase letters, digits and inner hyphens, so a
// location cannot change the host it is placed in.
func validLocation(loc string) bool {
	if loc == "" || loc[0] == '-' || loc[len(loc)-1] == '-' {
		return false
	}
	for i := 0; i < len(loc); i++ {
		c := loc[i]
		if (c < 'a' || c > 'z') && (c < '0' || c > '9') && c != '-' {
			return false
		}
	}
	return true
}

// publisherURL returns the model's publisher endpoint for action, e.g.
// "rawPredict", "streamRawPredict" or "predict".
func (m *model) publisherURL(action string) string {
	return m.loc.baseURL + "/publishers/" + m.publisher + "/models/" + m.id + ":" + action
}

// maxErrorBody caps how much of an upstream error body is kept.
const maxErrorBody = 64 << 10

// upstreamError turns a non-2xx response into a ProviderError carrying its
// status and up to maxErrorBody of its body. A status below 400 becomes
// 502. The caller closes the body.
func upstreamError(resp *http.Response) error {
	msg, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
	status := resp.StatusCode
	if status < 400 {
		status = http.StatusBadGateway
	}
	return &provider.ProviderError{StatusCode: status, Message: string(msg)}
}

// predictURL returns the rawPredict URL, or streamRawPredict when stream is
// true, from the precomputed copy when there is one.
func (m *model) predictURL(stream bool) string {
	url, action := "", "rawPredict"
	if stream {
		action = "streamRawPredict"
	}
	if m.pre != nil {
		url = m.pre.rawPredictURL
		if stream {
			url = m.pre.streamRawPredictURL
		}
	}
	if url == "" {
		url = m.publisherURL(action)
	}
	return url
}
