package anthropicchat

import (
	"errors"
	"io"
	"strings"
	"testing"
)

type sseTestEvent struct{ event, data string }

// sseReadAll reads every event from body with a read buffer of size bytes.
func sseReadAll(body string, size int) ([]sseTestEvent, error) {
	r := newSSEReader(strings.NewReader(body), size)
	var evs []sseTestEvent
	for {
		ev, data, err := r.next()
		if err != nil {
			return evs, err
		}
		evs = append(evs, sseTestEvent{string(ev), string(data)})
	}
}

func TestSSEReader(t *testing.T) {
	long := strings.Repeat("x", 100)
	for _, tc := range []struct {
		name string
		body string
		want []sseTestEvent
		err  error
	}{
		{"events", "event: a\ndata: {\"x\":1}\n\nevent: b\ndata: 2\n\n",
			[]sseTestEvent{{"a", `{"x":1}`}, {"b", "2"}}, io.EOF},
		{"CRLF and no space", "event:a\r\ndata:1\r\n\r\n", []sseTestEvent{{"a", "1"}}, io.EOF},
		{"data only", "data: 1\n\ndata: 2\n\n", []sseTestEvent{{"", "1"}, {"", "2"}}, io.EOF},
		{"lines joined", "data: a\ndata: b\n\n", []sseTestEvent{{"", "a\nb"}}, io.EOF},
		{"comments and other fields", ": keepalive\nid: 7\nretry: 10\ndata: 1\n\n", []sseTestEvent{{"", "1"}}, io.EOF},
		{"no data is skipped", "event: a\n\nevent: b\ndata: 1\n\n", []sseTestEvent{{"b", "1"}}, io.EOF},
		{"extra blank lines", "\n\ndata: 1\n\n\n", []sseTestEvent{{"", "1"}}, io.EOF},
		{"empty", "", nil, io.EOF},
		{"cut in a line", "data: 1\n\ndata: {\"x\"", []sseTestEvent{{"", "1"}}, io.ErrUnexpectedEOF},
		{"cut before the blank line", "data: 1\n\ndata: 2\n", []sseTestEvent{{"", "1"}}, io.ErrUnexpectedEOF},
		{"line longer than the buffer", "event: a\ndata: " + long + "\n\ndata: 2\n\n",
			[]sseTestEvent{{"a", long}, {"", "2"}}, io.EOF},
	} {
		got, err := sseReadAll(tc.body, 16)
		if !errors.Is(err, tc.err) {
			t.Errorf("%s: err = %v, want %v", tc.name, err, tc.err)
		}
		if len(got) != len(tc.want) {
			t.Errorf("%s: events = %q, want %q", tc.name, got, tc.want)
			continue
		}
		for i := range got {
			if got[i] != tc.want[i] {
				t.Errorf("%s: event %d = %q, want %q", tc.name, i, got[i], tc.want[i])
			}
		}
	}
}

// After the first long event the reader's buffers are big enough: reading
// allocates nothing.
func TestSSEReaderAllocs(t *testing.T) {
	ev := "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"" +
		strings.Repeat("x", 200) + "\"}}\n\n"
	body := strings.NewReader("")
	r := newSSEReader(body, 64)
	read := func() {
		body.Reset(ev)
		r.r.Reset(body)
		if _, _, err := r.next(); err != nil {
			t.Fatal(err)
		}
	}
	read()
	if n := testing.AllocsPerRun(100, read); n != 0 {
		t.Errorf("%v allocs per event, want 0", n)
	}
}
