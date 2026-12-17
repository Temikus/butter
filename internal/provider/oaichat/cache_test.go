package oaichat

import (
	"slices"
	"strings"
	"testing"
)

var (
	allSites  = CacheSitesOf(CacheSystem, CacheMessages, CacheTools, CacheTTL)
	claudeish = CacheRules{Family: "claude", Sites: allSites}
	noTools   = CacheRules{Family: "nova", Sites: CacheSitesOf(CacheSystem, CacheMessages)}
)

func idx(i int) *int { return &i }

func TestCacheSites(t *testing.T) {
	s := CacheSitesOf(CacheSystem, CacheTools)
	got := []bool{s.Has(CacheSystem), s.Has(CacheMessages), s.Has(CacheTools), s.Has(CacheTTL)}
	if !slices.Equal(got, []bool{true, false, true, false}) {
		t.Errorf("Has = %v", got)
	}
	if CacheSites(0).Has(CacheSystem) {
		t.Error("empty set has system")
	}
	names := []string{CacheSystem.String(), CacheMessages.String(), CacheTools.String(), CacheTTL.String()}
	if !slices.Equal(names, []string{"system", "messages", "tools", "ttl"}) {
		t.Errorf("names = %v", names)
	}
}

func TestBuildPoints(t *testing.T) {
	points := []InjectionPoint{
		{Location: "message", Role: "system"},
		{Location: "tool_config"},
		{Location: "message", Index: idx(-1), Control: &CacheControl{Type: "ephemeral", TTL: "1h"}},
		{Location: "message", Role: "user", Index: idx(2)},
	}
	out, err := BuildPoints(claudeish, points, func(msg string) { t.Errorf("warning: %s", msg) })
	if err != nil {
		t.Fatal(err)
	}
	want := []CheckedPoint{
		{Location: PointMessageRole, Role: "system"},
		{Location: PointToolConfig},
		{Location: PointMessageIndex, Index: -1, TTL: "1h"},
		{Location: PointMessageIndex, Index: 2},
	}
	if !slices.Equal(*out, want) {
		t.Errorf("points = %+v", *out)
	}

	// Soft: the tools point is dropped and the ttl removed, with warnings.
	var warns []string
	out, err = BuildPoints(noTools, points, func(msg string) { warns = append(warns, msg) })
	if err != nil {
		t.Fatal(err)
	}
	want = []CheckedPoint{{Location: PointMessageRole, Role: "system"}, {Location: PointMessageIndex, Index: -1}, {Location: PointMessageIndex, Index: 2}}
	if !slices.Equal(*out, want) {
		t.Errorf("soft points = %+v", *out)
	}
	if !slices.Equal(warns, []string{
		"cache_control_injection_points[1] (tool_config): the nova family cannot cache tools; point dropped",
		"cache_control_injection_points[2] (message): the nova family cannot take a cache ttl; ttl dropped",
	}) {
		t.Errorf("warnings = %q", warns)
	}

	// Nothing left is nil.
	if out, err := BuildPoints(noTools, []InjectionPoint{{Location: "tool_config"}}, func(string) {}); out != nil || err != nil {
		t.Errorf("= %v, %v; want nil, nil", out, err)
	}
}

func TestBuildPointsErrors(t *testing.T) {
	strict := noTools
	strict.Strict = true
	cases := []struct {
		rules CacheRules
		point InjectionPoint
		want  string
	}{
		{claudeish, InjectionPoint{Location: "system"}, `cache_control_injection_points[0]: location "system" is not one of "message", "tool_config"`},
		{claudeish, InjectionPoint{Location: "message"}, `cache_control_injection_points[0]: a message point needs role or index`},
		{claudeish, InjectionPoint{Location: "message", Role: "function"}, `role "function" is not one of "system", "developer", "user", "assistant", "tool"`},
		{claudeish, InjectionPoint{Location: "message", Role: "user", Control: &CacheControl{TTL: "5m"}}, `control.type "" is not "ephemeral"`},
		{claudeish, InjectionPoint{Location: "message", Role: "user", Control: &CacheControl{Type: "ephemeral", TTL: "10m"}}, `control.ttl "10m" is not one of "5m", "1h"`},
		{strict, InjectionPoint{Location: "tool_config"}, `cache_control_injection_points[0] (tool_config): the nova family cannot cache tools, and cache_control_mode is strict`},
		{strict, InjectionPoint{Location: "message", Role: "user", Control: &CacheControl{Type: "ephemeral", TTL: "5m"}}, `cache_control_injection_points[0] (message): the nova family cannot take a cache ttl, and cache_control_mode is strict`},
		{CacheRules{Family: "other", Strict: true}, InjectionPoint{Location: "message", Role: "developer"}, `the other family cannot cache system, and cache_control_mode is strict`},
	}
	for _, tc := range cases {
		_, err := BuildPoints(tc.rules, []InjectionPoint{tc.point}, func(string) {})
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%+v: err = %v, want %q", tc.point, err, tc.want)
		}
	}
}

func TestBodyPoints(t *testing.T) {
	out, err := BodyPoints(claudeish, []BodyPoint{{Location: "message", Index: idx(0), Control: &CacheControl{Type: "ephemeral", TTL: "5m"}}})
	if err != nil || len(*out) != 1 || (*out)[0] != (CheckedPoint{Location: PointMessageIndex, TTL: "5m"}) {
		t.Errorf("= %v, %v", out, err)
	}
	_, err = BodyPoints(claudeish, []BodyPoint{{Location: "nowhere"}})
	assertBadRequest(t, err, `cache_control_injection_points[0]: location "nowhere" is not one of`)
	if out, err := BodyPoints(claudeish, []BodyPoint{}); out != nil || err != nil {
		t.Errorf("empty: = %v, %v", out, err)
	}
}

// markers lists where req carries markers, as m<i>, m<i>.p<j> or t<i>,
// with "/ttl" when one is set.
func markers(req *Request) []string {
	var out []string
	add := func(where string, cc *CacheControl) {
		if cc == nil {
			return
		}
		if cc.TTL != "" {
			where += "/" + cc.TTL
		}
		out = append(out, where)
	}
	for i, msg := range req.Messages {
		add("m"+string(rune('0'+i)), msg.CacheControl)
		for j, p := range msg.Content.Parts {
			add("m"+string(rune('0'+i))+".p"+string(rune('0'+j)), p.CacheControl)
		}
	}
	for i, tool := range req.Tools {
		add("t"+string(rune('0'+i)), tool.CacheControl)
	}
	return out
}

func TestInjectCache(t *testing.T) {
	const conv = `{"messages":[{"role":"system","content":"s"},{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":""}]},` +
		`{"role":"assistant","content":"b"},{"role":"user","content":"c"}],"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"g"}}]}`
	sys := CheckedPoint{Location: PointMessageRole, Role: "system"}
	user := CheckedPoint{Location: PointMessageRole, Role: "user"}
	last1h := CheckedPoint{Location: PointMessageIndex, Index: -1, TTL: "1h"}
	tools := CheckedPoint{Location: PointToolConfig, TTL: "5m"}
	cases := []struct {
		name   string
		body   string
		points []CheckedPoint
		want   []string
	}{
		{"role and last", conv, []CheckedPoint{sys, last1h}, []string{"m0", "m3/1h"}},
		{"every user, last non-empty part", conv, []CheckedPoint{user}, []string{"m1.p0", "m3"}},
		{"tools", conv, []CheckedPoint{tools}, []string{"t1/5m"}},
		{"index out of range", conv, []CheckedPoint{{Location: PointMessageIndex, Index: 9}, {Location: PointMessageIndex, Index: -9}}, nil},
		{"cap of four", conv, []CheckedPoint{tools, sys, user, last1h, {Location: PointMessageRole, Role: "assistant"}}, []string{"m0", "m1.p0", "m3", "t1/5m"}},
		{"client message marker wins",
			`{"messages":[{"role":"user","content":"c","cache_control":{"type":"ephemeral"}}]}`, []CheckedPoint{last1h}, []string{"m0"}},
		{"client tool marker wins",
			`{"messages":[{"role":"user","content":"c"}],"tools":[{"type":"function","function":{"name":"f"},"cache_control":{"type":"ephemeral"}},{"type":"function","function":{"name":"g"}}]}`,
			[]CheckedPoint{tools}, []string{"t0"}},
		{"client markers count toward the cap",
			`{"messages":[{"role":"user","content":[{"type":"text","text":"a","cache_control":{"type":"ephemeral"}},{"type":"text","text":"b","cache_control":{"type":"ephemeral"}},{"type":"text","text":"c","cache_control":{"type":"ephemeral"}},{"type":"text","text":"d","cache_control":{"type":"ephemeral"}}]},{"role":"user","content":"e"}]}`,
			[]CheckedPoint{last1h}, []string{"m0.p0", "m0.p1", "m0.p2", "m0.p3"}},
		{"image part is a site",
			`{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}},{"type":"text","text":""}]}]}`,
			[]CheckedPoint{last1h}, []string{"m0.p0/1h"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req, _, err := Parse([]byte(tc.body), nil, false)
			if err != nil {
				t.Fatal(err)
			}
			req.InjectCache(tc.points)
			if got := markers(req); !slices.Equal(got, tc.want) {
				t.Errorf("markers = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestStripCacheControl(t *testing.T) {
	req, _, err := Parse([]byte(`{"messages":[{"role":"user","content":[{"type":"text","text":"a","cache_control":{"type":"ephemeral"}}],"cache_control":{"type":"ephemeral"}}],`+
		`"tools":[{"type":"function","function":{"name":"f"},"cache_control":{"type":"ephemeral"}}]}`), nil, false)
	if err != nil {
		t.Fatal(err)
	}
	req.StripCacheControl()
	if got := markers(req); got != nil {
		t.Errorf("markers = %v", got)
	}
}

func TestCheckedTTL(t *testing.T) {
	for _, ttl := range []string{"", "5m", "1h"} {
		if got, err := (&CacheControl{Type: "ephemeral", TTL: ttl}).CheckedTTL(); got != ttl || err != nil {
			t.Errorf("ttl %q: = %q, %v", ttl, got, err)
		}
	}
	_, err := (&CacheControl{Type: "persistent"}).CheckedTTL()
	assertBadRequest(t, err, `cache_control type "persistent" is not supported; use "ephemeral"`)
	_, err = (&CacheControl{Type: "ephemeral", TTL: "2h"}).CheckedTTL()
	assertBadRequest(t, err, `cache_control ttl "2h" is not supported; use "5m" or "1h"`)
}
