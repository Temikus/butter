package anthropicchat

import (
	"bufio"
	"bytes"
	"errors"
	"io"
)

// sseReader reads server-sent events. It keeps its buffers between
// events, so reading allocates only while an event is larger than any
// before it.
type sseReader struct {
	r     *bufio.Reader
	event []byte // the event field of the event being read
	data  []byte // its data lines, joined by '\n'
	long  []byte // a line longer than r's buffer
}

func newSSEReader(r io.Reader, size int) *sseReader {
	return &sseReader{r: bufio.NewReaderSize(r, size)}
}

// next returns the next event's name and data, both valid until the next
// call. An event with no data is skipped, as the SSE spec says. The error
// is io.EOF at a clean end and io.ErrUnexpectedEOF when the body ends
// inside an event.
func (s *sseReader) next() (event, data []byte, err error) {
	s.event, s.data = s.event[:0], s.data[:0]
	inEvent := false
	for {
		line, err := s.line()
		if err != nil {
			if err == io.EOF && (inEvent || len(line) > 0) {
				err = io.ErrUnexpectedEOF
			}
			return nil, nil, err
		}
		if len(line) == 0 {
			if len(s.data) > 0 {
				return s.event, s.data, nil
			}
			s.event, inEvent = s.event[:0], false
			continue
		}
		inEvent = true
		field, value, _ := bytes.Cut(line, []byte{':'})
		value = bytes.TrimPrefix(value, []byte{' '})
		switch string(field) {
		case "event":
			s.event = append(s.event[:0], value...)
		case "data":
			if len(s.data) > 0 {
				s.data = append(s.data, '\n')
			}
			s.data = append(s.data, value...)
		}
		// Comments (an empty field) and other fields are ignored.
	}
}

// line returns the next line without its line end (LF or CRLF), valid
// until the next call. At the end of the body it returns any partial line
// with io.EOF.
func (s *sseReader) line() ([]byte, error) {
	b, err := s.r.ReadSlice('\n')
	if errors.Is(err, bufio.ErrBufferFull) {
		s.long = append(s.long[:0], b...)
		for errors.Is(err, bufio.ErrBufferFull) {
			b, err = s.r.ReadSlice('\n')
			s.long = append(s.long, b...)
		}
		b = s.long
	}
	if err != nil {
		return b, err
	}
	b = b[:len(b)-1]
	if n := len(b); n > 0 && b[n-1] == '\r' {
		b = b[:n-1]
	}
	return b, nil
}
