package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"

	"thinkscale/internal/ledger"
)

func TestConcurrentReservations(t *testing.T) {
	database, observer, schema := testDatabase(t)
	first := startCoordinator(t, database)
	second := startCoordinator(t, database)
	locker, err := pgx.Connect(t.Context(), database)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { locker.Close(context.Background()) })
	clients := []*coordinatorProcess{first, second}
	for i := 0; i < 20; i++ {
		batchID := fmt.Sprintf("race-%d", i)
		createBatch(t, first, batchID, "a", "b")

		tx, err := locker.Begin(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if _, err := tx.Exec(t.Context(), "SELECT id FROM batches WHERE id = $1 FOR UPDATE", batchID); err != nil {
			t.Fatal(err)
		}
		start := make(chan struct{})
		results := make(chan response, 2)
		for clientIndex, task := range []string{"a", "b"} {
			go func(client *coordinatorProcess, task string) {
				<-start
				results <- client.request(http.MethodPost, "/batches/"+batchID+"/attempts", reservation(task, 600))
			}(clients[clientIndex], task)
		}
		close(start)
		waitErr := waitForContenders(t.Context(), observer, schema)
		if err := tx.Commit(t.Context()); err != nil {
			t.Fatal(err)
		}
		if waitErr != nil {
			t.Fatal(waitErr)
		}
		successes, rejections := 0, 0
		for range clients {
			result := <-results
			switch result.status {
			case http.StatusCreated:
				successes++
			case http.StatusConflict:
				var body map[string]string
				requireResponse(t, result, http.StatusConflict, &body)
				if body["code"] != "insufficient_tokens" {
					t.Fatalf("expected budget rejection, got %s", result.body)
				}
				rejections++
			default:
				t.Fatalf("unexpected reservation response %d: %s (%v)", result.status, result.body, result.err)
			}
		}
		state := snapshot(t, first, batchID)
		if successes != 1 || rejections != 1 || state.ReservedTokens != 600 ||
			state.AvailableTokens != 400 || len(state.Attempts) != 1 || len(state.Jobs) != 1 || len(state.Events) != 2 {
			t.Fatalf("overspend or inconsistent ledger: %d successes, %d rejections, %+v", successes, rejections, state)
		}
	}
	t.Log("20 races across two coordinator processes: one reservation and one budget rejection in each race")
}

func TestBalancesSurviveProcessRestart(t *testing.T) {
	database, _, _ := testDatabase(t)
	first := startCoordinator(t, database)
	createBatch(t, first, "restart", "outstanding", "unknown", "completed")
	createBatch(t, first, "restart", "completed", "outstanding", "unknown")
	for _, spec := range []ledger.Reservation{
		reservation("outstanding", 600), reservation("unknown", 200), reservation("completed", 150),
	} {
		requireResponse(t, first.request(http.MethodPost, "/batches/restart/attempts", spec), http.StatusCreated, nil)
	}
	requireResponse(t, first.request(http.MethodPost, "/batches/restart/attempts", reservation("outstanding", 600)),
		http.StatusCreated, nil)
	requireResponse(t, first.request(http.MethodPost, "/batches/restart/attempts", reservation("outstanding", 601)),
		http.StatusConflict, nil)
	settle(t, first, "restart", "unknown", ledger.Settlement{State: ledger.Conservative})
	paid := int64(100)
	settle(t, first, "restart", "completed", ledger.Settlement{State: ledger.Confirmed, UsageTokens: &paid})
	before := snapshot(t, first, "restart")
	if before.ReservedTokens != 600 || before.ConfirmedTokens != 100 || before.ConservativeTokens != 200 ||
		before.AvailableTokens != 100 || len(before.Jobs) != 3 || len(before.Events) != 6 {
		t.Fatalf("unexpected balances before restart: %+v", before)
	}

	first.kill()
	restarted := startCoordinator(t, database)
	after := snapshot(t, restarted, "restart")
	if !reflect.DeepEqual(before, after) {
		t.Fatalf("snapshot changed across process restart:\nbefore %+v\nafter %+v", before, after)
	}
	path := "/batches/restart/attempts/outstanding/settlement"
	excess := int64(601)
	requireResponse(t, restarted.request(http.MethodPost, path,
		ledger.Settlement{State: ledger.Confirmed, UsageTokens: &excess}), http.StatusBadRequest, nil)
	if unchanged := snapshot(t, restarted, "restart"); !reflect.DeepEqual(after, unchanged) {
		t.Fatalf("an oversized receipt changed the ledger: %+v", unchanged)
	}
	settle(t, restarted, "restart", "outstanding", ledger.Settlement{State: ledger.Conservative})
	chargedFull := snapshot(t, restarted, "restart")
	if chargedFull.AvailableTokens != 100 || chargedFull.ReservedTokens != 0 || chargedFull.ConservativeTokens != 800 {
		t.Fatalf("conservative charge changed available capacity: %+v", chargedFull)
	}
	used := int64(250)
	receipt := ledger.Settlement{State: ledger.Confirmed, UsageTokens: &used}
	settle(t, restarted, "restart", "outstanding", receipt)
	settle(t, restarted, "restart", "outstanding", receipt)
	settle(t, restarted, "restart", "outstanding", ledger.Settlement{State: ledger.Conservative})
	conflicting := int64(251)
	requireResponse(t, restarted.request(http.MethodPost, path,
		ledger.Settlement{State: ledger.Confirmed, UsageTokens: &conflicting}), http.StatusConflict, nil)
	final := snapshot(t, restarted, "restart")
	if final.ReservedTokens != 0 || final.ConfirmedTokens != 350 || final.ConservativeTokens != 200 ||
		final.AvailableTokens != 450 || len(final.Events) != 8 || !reflect.DeepEqual(before.Jobs, final.Jobs) {
		t.Fatalf("late receipt did not settle exactly once: %+v", final)
	}
	t.Log("SIGKILL and restart preserved balances, attempts, jobs, and events; duplicate late receipt released 350 tokens once")
}

func TestReservationRollsBackWhenEventInsertFails(t *testing.T) {
	database, _, _ := testDatabase(t)
	client := startCoordinator(t, database)
	createBatch(t, client, "rollback", "test/algebra/1.json")
	conn, err := pgx.Connect(t.Context(), database)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { conn.Close(context.Background()) })
	if _, err := conn.Exec(t.Context(), "ALTER TABLE events ADD CONSTRAINT injected_failure CHECK (kind <> 'attempt_reserved')"); err != nil {
		t.Fatal(err)
	}
	before := snapshot(t, client, "rollback")
	path := "/batches/rollback/attempts"
	spec := reservation("test/algebra/1.json", 600)
	requireResponse(t, client.request(http.MethodPost, path, spec), http.StatusInternalServerError, nil)
	after := snapshot(t, client, "rollback")
	if !reflect.DeepEqual(before, after) {
		t.Fatalf("failed event insertion left partial state: %+v", after)
	}
	if _, err := conn.Exec(t.Context(), "ALTER TABLE events DROP CONSTRAINT injected_failure"); err != nil {
		t.Fatal(err)
	}
	requireResponse(t, client.request(http.MethodPost, path, spec), http.StatusCreated, nil)
	used := int64(250)
	requireResponse(t, client.request(http.MethodPost, path+"/"+url.PathEscape(spec.ID)+"/settlement",
		ledger.Settlement{State: ledger.Confirmed, UsageTokens: &used}), http.StatusOK, nil)
}

func TestCoordinatorProcess(t *testing.T) {
	if os.Getenv("THINKSCALE_TEST_CHILD") != "1" {
		return
	}
	if err := run(context.Background(), "127.0.0.1:0", "127.0.0.1:0", os.Getenv("THINKSCALE_TEST_CHILD_DATABASE_URL")); err != nil {
		t.Fatal(err)
	}
}

func testDatabase(t *testing.T) (string, *pgx.Conn, string) {
	t.Helper()
	databaseURL := os.Getenv("THINKSCALE_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("set THINKSCALE_TEST_DATABASE_URL to run PostgreSQL integration tests")
	}
	parsed, err := url.Parse(databaseURL)
	if err != nil || (parsed.Scheme != "postgres" && parsed.Scheme != "postgresql") {
		t.Fatal("THINKSCALE_TEST_DATABASE_URL must be a PostgreSQL URL")
	}
	admin, err := pgx.Connect(t.Context(), databaseURL)
	if err != nil {
		t.Fatal(err)
	}
	var suffix [8]byte
	if _, err := rand.Read(suffix[:]); err != nil {
		t.Fatal(err)
	}
	schema := "phase3_" + hex.EncodeToString(suffix[:])
	quoted := pgx.Identifier{schema}.Sanitize()
	if _, err := admin.Exec(t.Context(), "CREATE SCHEMA "+quoted); err != nil {
		admin.Close(context.Background())
		t.Fatal(err)
	}
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if _, err := admin.Exec(ctx, "DROP SCHEMA "+quoted+" CASCADE"); err != nil {
			t.Errorf("remove test schema: %v", err)
		}
		admin.Close(ctx)
	})
	query := parsed.Query()
	query.Set("search_path", schema)
	query.Set("application_name", schema)
	parsed.RawQuery = query.Encode()
	return parsed.String(), admin, schema
}

func waitForContenders(ctx context.Context, conn *pgx.Conn, application string) error {
	ctx, cancel := context.WithTimeout(ctx, 4*time.Second)
	defer cancel()
	for {
		var count int
		err := conn.QueryRow(ctx, `
			SELECT count(*) FROM pg_stat_activity WHERE application_name = $1
				AND wait_event_type = 'Lock' AND query LIKE 'SELECT%FROM batches%FOR UPDATE'`, application).Scan(&count)
		if err != nil {
			return fmt.Errorf("wait for both reservation transactions to block: %w", err)
		}
		if count == 2 {
			return nil
		}
		select {
		case <-ctx.Done():
			return fmt.Errorf("only %d reservation transactions blocked: %w", count, ctx.Err())
		case <-time.After(5 * time.Millisecond):
		}
	}
}

type coordinatorProcess struct {
	cmd         *exec.Cmd
	base        string
	grpcAddress string
	http        *http.Client
}

func startCoordinator(t *testing.T, database string, environment ...string) *coordinatorProcess {
	t.Helper()
	cmd := exec.Command(os.Args[0], "-test.run=^TestCoordinatorProcess$")
	cmd.Env = append(os.Environ(), "THINKSCALE_TEST_CHILD=1", "THINKSCALE_TEST_CHILD_DATABASE_URL="+database)
	cmd.Env = append(cmd.Env, environment...)
	cmd.Stderr = os.Stderr
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	process := &coordinatorProcess{cmd: cmd, http: &http.Client{Timeout: 10 * time.Second}}
	t.Cleanup(process.kill)
	started := make(chan [2]string, 1)
	go func() {
		scanner := bufio.NewScanner(stdout)
		var lines [2]string
		for i := range lines {
			if scanner.Scan() {
				lines[i] = scanner.Text()
			}
		}
		started <- lines
	}()
	select {
	case lines := <-started:
		if !strings.HasPrefix(lines[0], "listening http://127.0.0.1:") || !strings.HasPrefix(lines[1], "grpc 127.0.0.1:") {
			t.Fatalf("coordinator failed to start: %q", lines)
		}
		process.base = strings.TrimPrefix(lines[0], "listening ")
		process.grpcAddress = strings.TrimPrefix(lines[1], "grpc ")
	case <-time.After(12 * time.Second):
		t.Fatal("timed out starting coordinator")
	}
	return process
}

func (p *coordinatorProcess) kill() {
	killProcess(p.cmd)
	p.http.CloseIdleConnections()
}

func killProcess(cmd *exec.Cmd) {
	if cmd.ProcessState == nil {
		cmd.Process.Kill()
		cmd.Wait()
	}
}

type response struct {
	status int
	body   []byte
	err    error
}

func (p *coordinatorProcess) request(method, path string, payload any) response {
	var body io.Reader
	if payload != nil {
		encoded, err := json.Marshal(payload)
		if err != nil {
			return response{err: err}
		}
		body = bytes.NewReader(encoded)
	}
	request, err := http.NewRequest(method, p.base+path, body)
	if err != nil {
		return response{err: err}
	}
	reply, err := p.http.Do(request)
	if err != nil {
		return response{err: err}
	}
	defer reply.Body.Close()
	content, err := io.ReadAll(reply.Body)
	return response{status: reply.StatusCode, body: content, err: err}
}

func requireResponse(t *testing.T, reply response, want int, decodeInto any) {
	t.Helper()
	if reply.err != nil || reply.status != want {
		t.Fatalf("got status %d, want %d: %s (%v)", reply.status, want, reply.body, reply.err)
	}
	if decodeInto != nil {
		if err := json.Unmarshal(reply.body, decodeInto); err != nil {
			t.Fatal(err)
		}
	}
}

func createBatch(t *testing.T, p *coordinatorProcess, id string, tasks ...string) {
	t.Helper()
	spec := ledger.BatchSpec{ID: id, Policy: "round_robin", TokenCap: 1000}
	for _, task := range tasks {
		spec.Tasks = append(spec.Tasks, ledger.TaskSpec{ID: task, Input: json.RawMessage(`{}`)})
	}
	requireResponse(t, p.request(http.MethodPost, "/batches", spec), http.StatusCreated, nil)
}

func reservation(task string, bound int64) ledger.Reservation {
	return ledger.Reservation{
		ID: task, TaskID: task, Request: json.RawMessage(`{"prompt":"test"}`),
		InputTokens: 100, GenerationLimit: bound - 100,
	}
}

func snapshot(t *testing.T, p *coordinatorProcess, id string) ledger.Snapshot {
	t.Helper()
	var state ledger.Snapshot
	requireResponse(t, p.request(http.MethodGet, "/batches/"+id, nil), http.StatusOK, &state)
	return state
}

func settle(t *testing.T, p *coordinatorProcess, batch, attempt string, settlement ledger.Settlement) {
	t.Helper()
	path := "/batches/" + batch + "/attempts/" + attempt + "/settlement"
	requireResponse(t, p.request(http.MethodPost, path, settlement), http.StatusOK, nil)
}
