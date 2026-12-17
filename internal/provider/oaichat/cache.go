package oaichat

import (
	"errors"
	"fmt"
	"slices"
)

// CacheControl is a cache marker: on a message, part or tool in a request,
// or in an injection point, where nil means {type: ephemeral}.
type CacheControl struct {
	Type string `json:"type"` // "ephemeral"
	TTL  string `json:"ttl"`  // "", "5m" or "1h"
}

// CheckedTTL checks a client marker and returns its ttl: "", "5m" or "1h".
func (cc *CacheControl) CheckedTTL() (string, error) {
	if cc.Type != "ephemeral" {
		return "", badRequest(fmt.Sprintf("cache_control type %q is not supported; use \"ephemeral\"", cc.Type))
	}
	switch cc.TTL {
	case "", "5m", "1h":
		return cc.TTL, nil
	}
	return "", badRequest(fmt.Sprintf("cache_control ttl %q is not supported; use \"5m\" or \"1h\"", cc.TTL))
}

// CacheSite is where a cache marker sits, or CacheTTL for its ttl.
type CacheSite uint8

const (
	CacheSystem CacheSite = iota
	CacheMessages
	CacheTools
	CacheTTL
)

func (s CacheSite) String() string {
	switch s {
	case CacheSystem:
		return "system"
	case CacheMessages:
		return "messages"
	case CacheTools:
		return "tools"
	}
	return "ttl"
}

// CacheSites is a set of sites a model family can cache.
type CacheSites uint8

// CacheSitesOf returns the set holding sites.
func CacheSitesOf(sites ...CacheSite) CacheSites {
	var s CacheSites
	for _, site := range sites {
		s |= 1 << site
	}
	return s
}

func (s CacheSites) Has(site CacheSite) bool { return s&(1<<site) != 0 }

// CacheRules is what one alias's model can cache, resolved at startup.
type CacheRules struct {
	Family string // named in errors: "the <family> family cannot ..."
	Sites  CacheSites
	// Strict rejects a point the family cannot take; otherwise it is left
	// out (or its ttl removed), with a warning.
	Strict bool
}

// InjectionPoint is a cache marker butter adds to each chat request.
type InjectionPoint struct {
	Location string // "message" or "tool_config"
	Role     string // message points: every message with this role
	Index    *int   // message points: this position; wins over Role
	Control  *CacheControl
}

// PointLocation is where a checked injection point puts its marker.
type PointLocation uint8

const (
	PointMessageIndex PointLocation = iota // the message at Index
	PointMessageRole                       // every message with Role
	PointToolConfig                        // the last tool
)

// CheckedPoint is a checked InjectionPoint: the family can take it, and
// its ttl when set, so the request path does no capability check.
type CheckedPoint struct {
	Location PointLocation
	Index    int    // PointMessageIndex; negative counts from the end
	Role     string // PointMessageRole
	TTL      string // "", "5m" or "1h"
}

var pointRoles = []string{"system", "developer", "user", "assistant", "tool"}

// checkPoint validates ip and returns where it sits.
func checkPoint(ip InjectionPoint) (CheckedPoint, CacheSite, error) {
	var pt CheckedPoint
	if c := ip.Control; c != nil {
		if c.Type != "ephemeral" {
			return pt, 0, fmt.Errorf(`control.type %q is not "ephemeral"`, c.Type)
		}
		if c.TTL != "" && c.TTL != "5m" && c.TTL != "1h" {
			return pt, 0, fmt.Errorf(`control.ttl %q is not one of "5m", "1h"`, c.TTL)
		}
		pt.TTL = c.TTL
	}
	switch ip.Location {
	case "tool_config":
		pt.Location = PointToolConfig
		return pt, CacheTools, nil
	case "message":
	default:
		return pt, 0, fmt.Errorf(`location %q is not one of "message", "tool_config"`, ip.Location)
	}
	if ip.Role != "" && !slices.Contains(pointRoles, ip.Role) {
		return pt, 0, fmt.Errorf(`role %q is not one of "system", "developer", "user", "assistant", "tool"`, ip.Role)
	}
	switch {
	case ip.Index != nil:
		// An index may land on a system message too; every family in the
		// table caches system and messages alike.
		pt.Location, pt.Index = PointMessageIndex, *ip.Index
		return pt, CacheMessages, nil
	case ip.Role == "":
		return pt, 0, errors.New("a message point needs role or index")
	case ip.Role == "system" || ip.Role == "developer":
		pt.Location, pt.Role = PointMessageRole, ip.Role
		return pt, CacheSystem, nil
	}
	pt.Location, pt.Role = PointMessageRole, ip.Role
	return pt, CacheMessages, nil
}

// BuildPoints checks an alias's points against its rules. In soft mode a
// point (or ttl) the family cannot take is left out, with a warning. The
// result is nil when no point is left.
func BuildPoints(rules CacheRules, points []InjectionPoint, warn func(string)) (*[]CheckedPoint, error) {
	var out []CheckedPoint
	for i, ip := range points {
		pt, site, err := checkPoint(ip)
		if err != nil {
			return nil, fmt.Errorf("cache_control_injection_points[%d]: %w", i, err)
		}
		name := fmt.Sprintf("cache_control_injection_points[%d] (%s)", i, ip.Location)
		if !rules.Sites.Has(site) {
			if rules.Strict {
				return nil, fmt.Errorf("%s: the %s family cannot cache %v, and cache_control_mode is strict", name, rules.Family, site)
			}
			warn(fmt.Sprintf("%s: the %s family cannot cache %v; point dropped", name, rules.Family, site))
			continue
		}
		if pt.TTL != "" && !rules.Sites.Has(CacheTTL) {
			if rules.Strict {
				return nil, fmt.Errorf("%s: the %s family cannot take a cache ttl, and cache_control_mode is strict", name, rules.Family)
			}
			warn(fmt.Sprintf("%s: the %s family cannot take a cache ttl; ttl dropped", name, rules.Family))
			pt.TTL = ""
		}
		out = append(out, pt)
	}
	if len(out) == 0 {
		return nil, nil
	}
	return &out, nil
}

// BodyPoint is one cache_control_injection_points entry in a request body;
// it has the config key's shape.
type BodyPoint struct {
	Location string        `json:"location"`
	Role     string        `json:"role"`
	Index    *int          `json:"index"`
	Control  *CacheControl `json:"control"`
}

// BodyPoints checks a body's cache_control_injection_points by the startup
// rules: a malformed point, or in strict mode one the family cannot take,
// is a 400; soft mode drops it.
func BodyPoints(rules CacheRules, body []BodyPoint) (*[]CheckedPoint, error) {
	points := make([]InjectionPoint, len(body))
	for i, bp := range body {
		points[i] = InjectionPoint{Location: bp.Location, Role: bp.Role, Index: bp.Index}
		if c := bp.Control; c != nil {
			points[i].Control = &CacheControl{Type: c.Type, TTL: c.TTL}
		}
	}
	out, err := BuildPoints(rules, points, func(string) {})
	if err != nil {
		return nil, badRequest(err.Error())
	}
	return out, nil
}

// cacheInjectMax caps the markers in one request, the client's included.
const cacheInjectMax = 4

// Injected markers, one per ttl. Translation only reads them, so requests
// share them.
var (
	cacheInjectDefault = CacheControl{Type: "ephemeral"}
	cacheInject5m      = CacheControl{Type: "ephemeral", TTL: "5m"}
	cacheInject1h      = CacheControl{Type: "ephemeral", TTL: "1h"}
)

func cacheInjectMarker(ttl string) *CacheControl {
	switch ttl {
	case "5m":
		return &cacheInject5m
	case "1h":
		return &cacheInject1h
	}
	return &cacheInjectDefault
}

// StripCacheControl removes every client marker, for an alias that drops
// cache_control but injects its own.
func (r *Request) StripCacheControl() {
	for i := range r.Messages {
		msg := &r.Messages[i]
		msg.CacheControl = nil
		for j := range msg.Content.Parts {
			msg.Content.Parts[j].CacheControl = nil
		}
	}
	for i := range r.Tools {
		r.Tools[i].CacheControl = nil
	}
}

// InjectCache adds markers at points, in order, until the request holds
// cacheInjectMax. A message or tool list the client already marked is
// skipped, so the client's marker and ttl win. The markers are shared:
// do not modify one.
func (r *Request) InjectCache(points []CheckedPoint) {
	n := r.cacheMarkers()
	for i := range points {
		if n >= cacheInjectMax {
			return
		}
		n = r.injectPoint(&points[i], n)
	}
}

// injectPoint adds the markers for one point to a request holding n and
// returns the new count.
func (r *Request) injectPoint(pt *CheckedPoint, n int) int {
	cc := cacheInjectMarker(pt.TTL)
	switch pt.Location {
	case PointMessageIndex:
		j := pt.Index
		if j < 0 {
			j += len(r.Messages)
		}
		if j >= 0 && j < len(r.Messages) && injectMessage(&r.Messages[j], cc) {
			n++
		}
	case PointMessageRole:
		for j := range r.Messages {
			if n >= cacheInjectMax {
				break
			}
			if r.Messages[j].Role == pt.Role && injectMessage(&r.Messages[j], cc) {
				n++
			}
		}
	case PointToolConfig:
		if len(r.Tools) > 0 && !slices.ContainsFunc(r.Tools, func(t Tool) bool { return t.CacheControl != nil }) {
			r.Tools[len(r.Tools)-1].CacheControl = cc
			n++
		}
	}
	return n
}

// cacheMarkers counts the markers a request already carries.
func (r *Request) cacheMarkers() int {
	n := 0
	for i := range r.Messages {
		msg := &r.Messages[i]
		if msg.CacheControl != nil {
			n++
		}
		for j := range msg.Content.Parts {
			if msg.Content.Parts[j].CacheControl != nil {
				n++
			}
		}
	}
	for i := range r.Tools {
		if r.Tools[i].CacheControl != nil {
			n++
		}
	}
	return n
}

// injectMessage marks msg: string content on the message, array content
// on its last image or non-empty text part (an empty one sends no block).
// It reports false, changing nothing, for a message already marked or with
// neither.
func injectMessage(msg *Message, cc *CacheControl) bool {
	if msg.CacheControl != nil {
		return false
	}
	last := -1
	for j := range msg.Content.Parts {
		part := &msg.Content.Parts[j]
		if part.CacheControl != nil {
			return false
		}
		if part.Type == "text" && part.Text != "" || part.Type == "image_url" {
			last = j
		}
	}
	switch {
	case last >= 0:
		msg.Content.Parts[last].CacheControl = cc
	case len(msg.Content.Parts) == 0 && msg.Content.Text != "":
		msg.CacheControl = cc
	default:
		return false
	}
	return true
}
