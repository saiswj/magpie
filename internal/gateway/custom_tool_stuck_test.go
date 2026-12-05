package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/yetone/magpie/internal/provider"
)

// stuckSpace is white space as a model writes it, a piece at a time.
const stuckSpace = " \n\t      "

// spaces is n bytes of stuckSpace's white space.
func spaces(n int) string {
	return strings.Repeat(stuckSpace, n/len(stuckSpace)+1)[:n]
}

// A custom tool's input that stopped at a quote, with white space alone
// after it, is stuck once stuckMost bytes of it follow the quote, or what
// a quote that ends the input is followed by (the object's end, a comma, a
// comma and a key of any length, a key opened and not closed), and not a
// byte before. What was given is the input before the quote, the input the
// arguments' end would make it.
func TestCustomInputStuck(t *testing.T) {
	for _, c := range []struct{ args, after, want string }{
		{`{"input":"run({cmd: "`, "", "run({cmd: "},
		{`{"input":"run({cmd: "`, "}", "run({cmd: "},
		{`{"input":"run({cmd: "`, ",", "run({cmd: "},
		{`{"input":"run({cmd: "`, `, "next"`, "run({cmd: "},
		{`{"input":"run({cmd: "`, `, "` + strings.Repeat("k", 2*stuckMost) + `"`, "run({cmd: "},
		{`{"input":"run({cmd: "`, `, "`, "run({cmd: "},
		{`{"input":"run({cmd: "`, `, "next`, "run({cmd: "},
		{`{"path":"a.go","input":"x = "`, "", "x = "},
		{`"a lone "`, "", "a lone "},
	} {
		for _, size := range []int{1, 7, 64, stuckMost} {
			var s customStream
			var got strings.Builder
			feed := func(text string) {
				for i := 0; i < len(text); i += size {
					got.WriteString(s.feed(text[i:min(i+size, len(text))]))
				}
			}
			feed(c.args + c.after)
			feed(spaces(stuckMost - 1))
			if s.stuck() {
				t.Fatalf("%.60s%.60s in pieces of %d: stuck with %d bytes of white space", c.args, c.after, size, stuckMost-1)
			}
			feed(" ")
			if !s.stuck() {
				t.Fatalf("%.60s%.60s in pieces of %d: not stuck with %d bytes of white space", c.args, c.after, size, stuckMost)
			}
			if got.String() != c.want {
				t.Errorf("%.60s%.60s in pieces of %d: gave %q, want %q", c.args, c.after, size, got.String(), c.want)
			}
			if rest := s.finish(); rest != "" {
				t.Errorf("%.60s%.60s in pieces of %d: the end gave %q more", c.args, c.after, size, rest)
			}
			if in := customInput(c.args + c.after + spaces(stuckMost)); in != c.want {
				t.Errorf("%.60s%.60s: customInput %q, want %q", c.args, c.after, in, c.want)
			}
		}
	}
}

// What isn't a quote white space alone goes on from isn't stuck: white
// space in the input, a quote the input goes on from after it, the input
// ended, another string, an input that isn't a string, a long run after a
// quote and a comma that is the input's own text, a long key.
func TestCustomInputNotStuck(t *testing.T) {
	long := spaces(4 * stuckMost)
	run := strings.Repeat("x", 4*stuckMost)
	for _, c := range []struct{ args, want string }{
		{`{"input":"print("a", "` + run + `")"}`, `print("a", "` + run + `")`},
		{`{"input":"a", "` + run + `": 1}`, "a"},
		{`{"input":"a` + long + `b"}`, "a" + long + "b"},
		{`{"input":"a "` + spaces(stuckMost-1) + `b"}`, `a "` + spaces(stuckMost-1) + "b"},
		{`{"input":"a"}` + "\n", "a"},
		{`{"path":"x"` + long + `,"input":"a"}`, "a"},
		{`{"input":5` + long + `}`, ""},
		{`"lone "` + spaces(stuckMost-1) + `x"`, `lone "` + spaces(stuckMost-1) + "x"},
	} {
		for _, size := range []int{1, 8, 100} {
			var s customStream
			var got strings.Builder
			for i := 0; i < len(c.args); i += size {
				got.WriteString(s.feed(c.args[i:min(i+size, len(c.args))]))
				if s.stuck() {
					t.Fatalf("%.40q… in pieces of %d: stuck at byte %d", c.args, size, i+size)
				}
			}
			got.WriteString(s.finish())
			if got.String() != c.want {
				t.Errorf("%.40q… in pieces of %d: %.40q…, want %.40q…", c.args, size, got.String(), c.want)
			}
		}
	}
}

// stuckUpstream is an upstream whose call's arguments go on after a quote
// as white space alone, a piece a millisecond, as Devin's did: what the
// arguments end with comes after space bytes of it, then the reply's end
// and its usage. It says how much white space it wrote and whether it was
// hung up on first. It speaks Chat, or Anthropic's Messages.
type stuckUpstream struct {
	proto provider.Protocol
	name  string // the tool called
	args  string // the arguments, up to and with the quote
	space int    // the white space after it
	end   string // the arguments' end, after the white space
	wrote int    // the white space written
	cut   bool   // hung up on before the arguments' end
	done  chan struct{}
}

func (u *stuckUpstream) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	defer close(u.done)
	io.ReadAll(r.Body)
	w.Header().Set("Content-Type", "text/event-stream")
	f := w.(http.Flusher)
	q := func(s string) string { b, _ := json.Marshal(s); return string(b) }
	var head, tail string
	var args func(string) string
	if u.proto == provider.Anthropic {
		event := func(name, data string) string { return "event: " + name + "\ndata: " + data + "\n\n" }
		args = func(s string) string {
			return event("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":`+q(s)+`}}`)
		}
		head = event("message_start", `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m1","content":[],"usage":{"input_tokens":10,"output_tokens":1}}}`) +
			event("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"`+u.name+`","input":{}}}`)
		tail = event("content_block_stop", `{"type":"content_block_stop","index":0}`) +
			event("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":5}}`) +
			event("message_stop", `{"type":"message_stop"}`)
	} else {
		args = func(s string) string {
			return sse(`data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":` + q(s) + `}}]}}]}`)
		}
		head = sse(`data: {"id":"c1","model":"m1","choices":[{"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_2","type":"function","function":{"name":"` + u.name + `","arguments":""}}]}}]}`)
		tail = sse(`data: {"id":"c1","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
			`data: {"id":"c1","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5}}`,
			`data: [DONE]`)
	}
	io.WriteString(w, head+args(u.args))
	f.Flush()
	for u.wrote < u.space {
		select {
		case <-r.Context().Done():
			u.cut = true
			return
		case <-time.After(time.Millisecond):
		}
		n := min(len(stuckSpace), u.space-u.wrote)
		io.WriteString(w, args(stuckSpace[:n]))
		f.Flush()
		u.wrote += n
	}
	io.WriteString(w, args(u.end)+tail)
	f.Flush()
}

// A custom tool's call whose input stopped at a quote, its arguments going
// on as white space alone, ends there with the reply, its input the input
// before the quote, as the arguments' end would have ended it, and the
// reply completed with what usage the upstream said by then; the upstream
// is hung up on, so it writes no more of what the account pays for. Codex
// in code mode saw exec stop mid-call while the model behind the Devin
// plugin wrote white space for a minute and more, till it gave up on the
// reply. An Anthropic upstream's reply that hasn't said its end isn't one
// cut short (errEndedShort) when the call was stuck. A function's call
// isn't read so, nor is a custom tool's whose input goes on: both end with
// the upstream's reply.
func TestCustomToolStuckEndsTheReply(t *testing.T) {
	const prefix = "const r = await tools.exec_command({cmd: "
	for _, c := range []struct {
		name      string
		up        stuckUpstream
		cut       bool
		input     string // the custom tool's input
		arguments string // the function's arguments
		usage     float64
	}{
		{name: "stuck", up: stuckUpstream{name: "exec", args: `{"input":"` + prefix + `"`, space: 32 * stuckMost, end: "}"},
			cut: true, input: prefix},
		{name: "stuck, anthropic", up: stuckUpstream{proto: provider.Anthropic, name: "exec", args: `{"input":"` + prefix + `"`, space: 32 * stuckMost, end: "}"},
			cut: true, input: prefix, usage: 10},
		{name: "goes on", up: stuckUpstream{name: "exec", args: `{"input":"` + prefix + `"`, space: stuckMost - 8, end: `ls"})"}`},
			input: prefix + `"` + spaces(stuckMost-8) + `ls"})`, usage: 10},
		{name: "function", up: stuckUpstream{name: "wait", args: `{"cell_id":"1"`, space: 2 * stuckMost, end: "}"},
			arguments: `{"cell_id":"1"` + spaces(2*stuckMost) + "}", usage: 10},
	} {
		t.Run(c.name, func(t *testing.T) {
			up := c.up
			up.done = make(chan struct{})
			noRests()
			t.Cleanup(noRests)
			t.Setenv("XDG_CONFIG_HOME", t.TempDir())
			t.Setenv("XDG_CACHE_HOME", t.TempDir())
			srv := httptest.NewServer(&up)
			t.Cleanup(srv.Close)
			p := provider.Provider{ID: "fake", Name: "Fake", Key: "k", Chat: srv.URL + "/v1", Models: []string{"m1"}}
			if up.proto == provider.Anthropic {
				p.Chat, p.Anthropic = "", srv.URL
			}
			if err := provider.Save(p); err != nil {
				t.Fatal(err)
			}
			code, body := post(t, "/v1/responses", codeModeRequest)
			select {
			case <-up.done:
			case <-time.After(30 * time.Second):
				t.Fatal("the upstream never ended")
			}
			if code != 200 {
				t.Fatalf("status %d: %s", code, body)
			}
			if up.cut != c.cut {
				t.Fatalf("hung up on %v after %d bytes of white space, want %v", up.cut, up.wrote, c.cut)
			}
			if c.cut && up.wrote >= 4*stuckMost {
				t.Errorf("hung up on after %d bytes of white space", up.wrote)
			}
			var deltas strings.Builder
			var done, item, arguments any
			var completed map[string]any
			for _, e := range events(body) {
				switch e["type"] {
				case "response.custom_tool_call_input.delta":
					d, _ := e["delta"].(string)
					deltas.WriteString(d)
				case "response.custom_tool_call_input.done":
					done = e["input"]
				case "response.output_item.done":
					it, _ := e["item"].(map[string]any)
					switch it["type"] {
					case "custom_tool_call":
						item = it["input"]
					case "function_call":
						arguments = it["arguments"]
					}
				case "response.completed":
					completed, _ = e["response"].(map[string]any)
				case "response.failed", "response.incomplete":
					t.Errorf("%v", e)
				}
			}
			if completed == nil || completed["status"] != "completed" {
				t.Fatalf("no response.completed: %s", body)
			}
			if c.input != "" && (deltas.String() != c.input || done != c.input || item != c.input) {
				t.Errorf("deltas %q, done %q, item %q, want %q", deltas.String(), done, item, c.input)
			}
			if c.arguments != "" && (arguments != c.arguments || item != nil) {
				t.Errorf("arguments %q, custom input %q, want arguments %q", arguments, item, c.arguments)
			}
			usage, _ := completed["usage"].(map[string]any)
			if in, _ := usage["input_tokens"].(float64); in != c.usage {
				t.Errorf("usage %v, want input_tokens %v", usage, c.usage)
			}
		})
	}
}
