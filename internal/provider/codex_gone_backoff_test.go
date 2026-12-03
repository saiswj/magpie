package provider

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"
)

// codexGoneWorld is a Codex sign-in whose refresh token the token endpoint
// refuses for good until takes is set; posts counts what was posted to it,
// and the hold reads its clock.
type codexGoneWorld struct {
	t         *testing.T
	home, dir string
	posts     atomic.Int32
	takes     atomic.Bool // the token endpoint takes the refresh token
	now       time.Time
}

func newCodexGoneWorld(t *testing.T) *codexGoneWorld {
	t.Helper()
	w := &codexGoneWorld{t: t, home: signIn(t), now: time.Now()}
	w.dir = filepath.Join(w.home, ".codex")
	resetRevoked()
	t.Cleanup(resetRevoked)
	rememberLogins(true)
	t.Cleanup(func() { codexWasGone.Store(false) })
	t.Cleanup(func() { forgetCodexGoneTry(w.dir) })
	oldNow := codexGoneNow
	codexGoneNow = func() time.Time { return w.now }
	t.Cleanup(func() { codexGoneNow = oldNow })
	usage := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		rw.WriteHeader(401)
		rw.Write([]byte(`{"error":{"message":"Encountered invalidated oauth token for user, failing request","type":null,"code":"token_revoked","param":null},"status":401}`))
	}))
	t.Cleanup(usage.Close)
	refresh := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		w.posts.Add(1)
		if w.takes.Load() {
			json.NewEncoder(rw).Encode(map[string]string{
				"access_token":  fakeJWT(map[string]any{"exp": float64(time.Now().Add(time.Hour).Unix()), "n": "fresh"}),
				"refresh_token": "r-after",
			})
			return
		}
		rw.WriteHeader(401)
		rw.Write([]byte(`{"error":{"message":"Your refresh token has been invalidated.","code":"refresh_token_invalidated"}}`))
	}))
	t.Cleanup(refresh.Close)
	oldBase, oldURL := CodexBase, codexTokenURL
	CodexBase, codexTokenURL = usage.URL+"/backend-api/codex", refresh.URL
	t.Cleanup(func() { CodexBase, codexTokenURL = oldBase, oldURL })
	return w
}

func (w *codexGoneWorld) later(d time.Duration) { w.now = w.now.Add(d) }

// read is the usage read of the account, which the backend turns away.
func (w *codexGoneWorld) read() {
	w.t.Helper()
	loginUsageCache.Lock()
	loginUsageCache.m = nil
	loginUsageCache.Unlock()
	LoginUsage(context.Background(), "codex")
}

// expire leaves the sign-in with an access token past its exp and the same
// refresh token: the model list's way in.
func (w *codexGoneWorld) expire() {
	w.t.Helper()
	writeFile(w.t, filepath.Join(w.dir, "auth.json"), map[string]any{
		"auth_mode": "chatgpt",
		"tokens": map[string]any{
			"id_token":      fakeJWT(map[string]any{"email": "me@example.com", "https://api.openai.com/auth": map[string]any{"chatgpt_plan_type": "pro", "chatgpt_account_id": "acct-1"}}),
			"access_token":  fakeJWT(map[string]any{"exp": float64(time.Now().Add(-time.Hour).Unix())}),
			"refresh_token": "r", "account_id": "acct-1",
		},
	})
}

// fromList asks for a token as the model list does, with no stale token.
func (w *codexGoneWorld) fromList(ctx context.Context) error {
	w.t.Helper()
	_, _, err := codexToken(ctx, w.dir)
	return err
}

func (w *codexGoneWorld) accessToken() string {
	w.t.Helper()
	b, err := os.ReadFile(filepath.Join(w.dir, "auth.json"))
	if err != nil {
		w.t.Fatal(err)
	}
	var a codexAuth
	if err := json.Unmarshal(b, &a); err != nil {
		w.t.Fatal(err)
	}
	return a.Tokens.AccessToken
}

// refused says err is the refusal of the sign-in gone, told as before.
func (w *codexGoneWorld) refused(err error) {
	w.t.Helper()
	if !errors.As(err, new(refreshRefused)) || !errors.As(err, new(codexRefreshGoneError)) {
		w.t.Fatalf("a token asked of the sign-in gone: %v, want its refusal", err)
	}
	if want := "Codex is signed out (token refresh failed); sign in to this account again"; err.Error() != want {
		w.t.Fatalf("told %q, want %q as before", err.Error(), want)
	}
}

func (w *codexGoneWorld) gone() bool {
	w.t.Helper()
	auth, _ := os.ReadFile(filepath.Join(w.dir, "auth.json"))
	g, _ := CodexSignInGone(w.dir, auth)
	return g
}

// codexGoneTrying says a refusal of dir's refresh token is still held.
func codexGoneTrying(dir string) bool {
	codexGoneTries.Lock()
	defer codexGoneTries.Unlock()
	_, ok := codexGoneTries.m[filepath.Clean(dir)]
	return ok
}

// A refresh token OpenAI refused for good is held after each refusal, a
// minute at first and twice as long each time after, up to an hour; while
// it is held, whatever asks for a token (the usage read, a request, the
// model list on an expired access token) is told the refusal as it was,
// without a post. Before, each of them posted the same refused token
// again: the model list, asked every newFetchRetry while it had none,
// about once a minute for as long as the gateway served. A request given
// up before its turn costs no turn, and a sign-in made again (another
// refresh token) isn't held; a refresh that goes through clears the
// record and the hold.
func TestCodexGoneSignInBacksOff(t *testing.T) {
	w := newCodexGoneWorld(t)

	w.read() // the usage read is turned away, its refresh refused for good
	if n := w.posts.Load(); n != 1 {
		t.Fatalf("first read: %d refreshes, want 1", n)
	}
	if !w.gone() {
		t.Fatal("refused for good, yet not on the record")
	}

	w.expire()
	for i := 0; i < 3; i++ {
		w.refused(w.fromList(context.Background()))
	}
	w.read()
	_, _, err := codexTokenRenewing(context.Background(), w.dir, w.accessToken())
	w.refused(err)
	if n := w.posts.Load(); n != 1 {
		t.Fatalf("within the first hold, a sign-in refused for good was posted to the token endpoint %d more times", n-1)
	}

	// each hold twice the one before, up to codexGoneRetry
	want := int32(1)
	hold := codexGoneRetryFirst
	for i := 0; i < 10; i++ {
		w.later(hold - time.Second)
		w.refused(w.fromList(context.Background()))
		if n := w.posts.Load(); n != want {
			t.Fatalf("posted a second before a hold of %s was over (%d refreshes, want %d)", hold, n, want)
		}
		w.later(time.Second)
		w.refused(w.fromList(context.Background()))
		want++
		if n := w.posts.Load(); n != want {
			t.Fatalf("not posted once a hold of %s was over (%d refreshes, want %d)", hold, n, want)
		}
		hold = min(2*hold, codexGoneRetry)
	}
	if hold != codexGoneRetry {
		t.Fatalf("the hold reached %s, want it capped at %s", hold, codexGoneRetry)
	}

	// a request given up before its turn posts nothing and costs no turn
	w.later(hold)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := w.fromList(ctx); err == nil || errors.As(err, new(codexRefreshGoneError)) {
		t.Fatalf("a request given up: %v, want its own context's error", err)
	}
	if n := w.posts.Load(); n != want {
		t.Fatalf("a request given up posted (%d refreshes, want %d)", n, want)
	}
	w.refused(w.fromList(context.Background()))
	want++
	if n := w.posts.Load(); n != want {
		t.Fatalf("the turn a given-up request left: %d refreshes, want %d", n, want)
	}

	// signed in again: another refresh token, which the hold doesn't name;
	// a refresh that goes through clears the record and the hold
	codexSignIn(t, w.home, "me@example.com", "r-new")
	w.takes.Store(true)
	tok, _, err := codexTokenRenewing(context.Background(), w.dir, w.accessToken())
	if err != nil || tok == "" {
		t.Fatalf("the sign-in made again: %q %v", tok, err)
	}
	want++
	if n := w.posts.Load(); n != want {
		t.Fatalf("the sign-in made again: %d refreshes, want %d", n, want)
	}
	if w.gone() {
		t.Fatal("still on the record after a refresh that went through")
	}
	if codexGoneTrying(w.dir) {
		t.Fatal("still held after a refresh that went through")
	}
}

// A coded 401 that was a hiccup heals (#8468): once its hold is over, the
// same refresh token is posted again, once, and when the token endpoint
// takes it the record and the hold are cleared.
func TestCodexGoneSignInHealsAfterItsHold(t *testing.T) {
	w := newCodexGoneWorld(t)
	w.expire()
	w.refused(w.fromList(context.Background()))
	w.refused(w.fromList(context.Background()))
	if n := w.posts.Load(); n != 1 {
		t.Fatalf("refused, then held: %d refreshes, want 1", n)
	}
	if !w.gone() {
		t.Fatal("refused for good, yet not on the record")
	}
	w.later(codexGoneRetryFirst)
	w.takes.Store(true)
	if err := w.fromList(context.Background()); err != nil {
		t.Fatalf("the same token, taken once its hold was over: %v", err)
	}
	if n := w.posts.Load(); n != 2 {
		t.Fatalf("the same token, taken once its hold was over: %d refreshes, want 2", n)
	}
	if w.gone() || codexGoneTrying(w.dir) {
		t.Fatalf("taken, yet gone %v held %v", w.gone(), codexGoneTrying(w.dir))
	}
}

// The hold doesn't wait on the record: one that no longer reads still
// holds the refused token.
func TestCodexGoneHoldNeedsNoRecord(t *testing.T) {
	w := newCodexGoneWorld(t)
	w.expire()
	w.refused(w.fromList(context.Background()))
	if n := w.posts.Load(); n != 1 {
		t.Fatalf("first ask: %d refreshes, want 1", n)
	}
	if err := os.WriteFile(codexGonePath(), []byte("{cut off"), 0o600); err != nil {
		t.Fatal(err)
	}
	auth, _ := os.ReadFile(filepath.Join(w.dir, "auth.json"))
	if _, known := CodexSignInGone(w.dir, auth); known {
		t.Fatal("a record cut off still reads")
	}
	w.refused(w.fromList(context.Background()))
	if n := w.posts.Load(); n != 1 {
		t.Fatalf("with the record unread, the refused token was posted %d more times", n-1)
	}
}
