package gateway

import (
	"bufio"
	"encoding/json"
	"fmt"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/yetone/magpie/internal/provider"
)

// sequentialHeader and sequentialArgs are chunks in the shape the Devin
// plugin writes them: a frame that names a tool at the next index, its id
// and name with empty arguments, and a piece of arguments at the latest.
func sequentialHeader(index int, id, name string) string {
	return fmt.Sprintf(`{"id":"x","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":%d,"id":%q,"type":"function","function":{"name":%q,"arguments":""}}]},"finish_reason":null}]}`, index, id, name)
}

func sequentialArgs(index int, args string) string {
	b, _ := json.Marshal(args)
	return fmt.Sprintf(`{"id":"x","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":%d,"function":{"arguments":%s}}]},"finish_reason":null}]}`, index, b)
}

const sequentialStop = `{"id":"x","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`

// sequentialReply is three calls, the first one's arguments never whole
// JSON (a model's unescaped quote in a string), each call's fragments
// before the next call's, as the Devin plugin gives them.
var sequentialReply = []string{
	sequentialHeader(0, "call_a", "exec"),
	sequentialArgs(0, `{"input":"echo "hi"}`),
	sequentialHeader(1, "call_b", "exec"),
	sequentialArgs(1, `{"input":"ls`),
	sequentialArgs(1, ` -la"}`),
	sequentialHeader(2, "call_c", "read"),
	sequentialArgs(2, `{"p":1}`),
	sequentialStop,
}

// sequentialCalls reads the calls out of a reply's events, "id name args".
func sequentialCallsOf(events []Event) (calls []string, stop string) {
	for _, ev := range events {
		switch ev.Kind {
		case KToolStart:
			calls = append(calls, ev.ID+" "+ev.Name+" ")
		case KToolArgs:
			calls[len(calls)-1] += ev.Text
		case KStop:
			stop = ev.Stop
		}
	}
	return calls, stop
}

const sequentialWant = `call_a exec {"input":"echo "hi"} | call_b exec {"input":"ls -la"} | call_c read {"p":1}`

// In a stream that gives its calls one after another, the next call's
// start ends the open one: it and its arguments are given as they come,
// though the open call's arguments are not whole JSON. Held to the reply's
// end, the client heard nothing of them however long they took, and
// stopped waiting (an agent's stream cut after 40 to 60 silent seconds).
func TestSequentialCallsGivenAsTheyCome(t *testing.T) {
	d := chatDecoder{past: true, sequential: true}
	var got []Event
	for i, c := range sequentialReply {
		n := len(got)
		if err := d.decode(c, func(ev Event) { got = append(got, ev) }); err != nil {
			t.Fatal(err)
		}
		fresh := got[n:]
		switch i {
		case 2, 5:
			if len(fresh) != 1 || fresh[0].Kind != KToolStart {
				t.Fatalf("chunk %d: the next call's start was not given as it came: %+v", i, fresh)
			}
		case 3, 4, 6:
			if len(fresh) != 1 || fresh[0].Kind != KToolArgs {
				t.Fatalf("chunk %d: the call's arguments were not given as they came: %+v", i, fresh)
			}
		}
	}
	calls, stop := sequentialCallsOf(got)
	if strings.Join(calls, " | ") != sequentialWant || stop != "tool" {
		t.Fatalf("calls %q, stop %q", calls, stop)
	}
}

// Only the Devin plugin's stream is read so: any other upstream's call
// that starts while the open call's arguments are not whole is still held
// to the reply's end, where it may be one whose fragments come by turns
// with the open call's (TestInterleavedToolCalls). Both give the same
// calls; only when the second and third reach the client differs.
func TestSequentialCallsOnlyFromTheDevinPlugin(t *testing.T) {
	cases := []struct {
		name       string
		p          provider.Provider
		sequential bool
	}{
		{"the Devin plugin", provider.PluginForTest("devin-account", "devin"), true},
		{"another plugin", provider.PluginForTest("cursor-account", "cursor"), false},
		{"no plugin", provider.Provider{ID: "relay"}, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			dec := decoderFor(c.p, provider.Chat, nil)
			var got []Event
			for i, chunk := range sequentialReply {
				n := len(got)
				if err := dec(chunk, func(ev Event) { got = append(got, ev) }); err != nil {
					t.Fatal(err)
				}
				if i == 2 {
					given := len(got) > n && got[n].Kind == KToolStart && got[n].ID == "call_b"
					if given != c.sequential {
						t.Fatalf("the second call given at its start: %v, want %v (%+v)", given, c.sequential, got[n:])
					}
				}
			}
			calls, stop := sequentialCallsOf(got)
			if strings.Join(calls, " | ") != sequentialWant || stop != "tool" {
				t.Fatalf("calls %q, stop %q", calls, stop)
			}
		})
	}
}

// A Responses client of the Devin plugin sees the first call's item done
// and the second's added when the second call starts, and the reply's
// three function_call items whole, in order, each with its own arguments.
func TestSequentialCallsToResponses(t *testing.T) {
	rec := httptest.NewRecorder()
	enc := &responsesEncoder{w: newSSEWriter(rec), model: "m"}
	dec := decoderFor(provider.PluginForTest("devin-account", "devin"), provider.Chat, nil)
	events := func() []map[string]any {
		var out []map[string]any
		sc := bufio.NewScanner(strings.NewReader(rec.Body.String()))
		sc.Buffer(make([]byte, 0, 1<<16), 1<<20)
		for sc.Scan() {
			if data, ok := strings.CutPrefix(sc.Text(), "data: "); ok {
				var m map[string]any
				if json.Unmarshal([]byte(data), &m) == nil {
					out = append(out, m)
				}
			}
		}
		return out
	}
	callItems := func(out []map[string]any, typ string) (ids []string) {
		for _, ev := range out {
			if ev["type"] != typ {
				continue
			}
			if it, _ := ev["item"].(map[string]any); it["type"] == "function_call" {
				id := it["call_id"].(string)
				if typ == "response.output_item.done" {
					id += "=" + it["arguments"].(string)
				}
				ids = append(ids, id)
			}
		}
		return ids
	}
	for i, c := range sequentialReply {
		if err := dec(c, enc.event); err != nil {
			t.Fatal(err)
		}
		if i == 2 {
			out := events()
			if added := callItems(out, "response.output_item.added"); strings.Join(added, ",") != "call_a,call_b" {
				t.Fatalf("items added when the second call started: %q", added)
			}
			if done := callItems(out, "response.output_item.done"); strings.Join(done, " ") != `call_a={"input":"echo "hi"}` {
				t.Fatalf("items done when the second call started: %q", done)
			}
		}
	}
	enc.finish()
	out := events()
	if added := callItems(out, "response.output_item.added"); strings.Join(added, ",") != "call_a,call_b,call_c" {
		t.Fatalf("items added: %q", added)
	}
	done := callItems(out, "response.output_item.done")
	if strings.Join(done, " ") != `call_a={"input":"echo "hi"} call_b={"input":"ls -la"} call_c={"p":1}` {
		t.Fatalf("items done: %q", done)
	}
}
