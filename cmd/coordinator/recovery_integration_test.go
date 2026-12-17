package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/protobuf/proto"

	"thinkscale/internal/ledger"
	workerpb "thinkscale/thinkscale/rpc"
)

func TestWorkerDeathBeforeGrantReclaimsReservation(t *testing.T) {
	database, _, _ := testDatabase(t)
	process := startCoordinator(t, database)
	worker := connectWorker(t, process)
	createWorkerBatch(t, process, 11, 1, "a")
	recordPreparation(t, worker, claim(t, worker, "preparer", "prepare"))
	child, stale := startFaultWorker(t, process, "")
	killProcess(child)
	expireLease(t, database, stale)

	current := claim(t, worker, "replacement", "inference")
	if current.Lease.JobId != stale.JobId || current.Lease.Generation != stale.Generation+1 {
		t.Fatalf("replacement did not reclaim the original reservation: %v", current)
	}
	_, err := worker.BeginInference(t.Context(), stale)
	requireCode(t, err, codes.FailedPrecondition)
	grantInference(t, worker, current)
	sendUsage(t, worker, current.Lease, 2)
	complete(t, worker, candidate(current.Lease, "4"))
	complete(t, worker, verdict(claim(t, worker, "replacement", "verify").Lease, "pass"))

	final := checkedSnapshot(t, process)
	if final.State != "complete" || final.ConfirmedTokens != 5 || len(final.Attempts) != 1 ||
		countEvents(final, "dispatch_granted") != 1 || countEvents(final, "attempt_conservative") != 0 {
		t.Fatalf("a death before the grant was charged twice: %+v", final)
	}
}

func TestRecoveryAfterBackendAcceptance(t *testing.T) {
	database, _, _ := testDatabase(t)
	first := startCoordinator(t, database)
	worker := connectWorker(t, first)
	spec := ledger.BatchSpec{ID: "worker-batch", Policy: "round_robin", TokenCap: 1000, GenerationLimit: 500,
		MaxAttempts: 2, Model: workerModel, Workload: workerWorkload,
		Tasks: []ledger.TaskSpec{{ID: "a", Input: json.RawMessage(`{"problem":"2 + 2"}`)}}}
	requireResponse(t, first.request(http.MethodPost, "/batches", spec), http.StatusCreated, nil)
	prepared := &workerpb.PreparedRequest{Model: workerModel, TokenIds: make([]uint32, 100), GenerationLimit: 500, Seed: 71}
	prepare := claim(t, worker, "preparer", "prepare")
	complete(t, worker, &workerpb.Completion{Lease: prepare.Lease, Result: &workerpb.Completion_Prepared{Prepared: prepared}})

	backend := newDelayedBackend(t)
	child, lease := startFaultWorker(t, first, backend.URL)
	select {
	case request := <-backend.accepted:
		if !proto.Equal(request.Lease, lease) || !proto.Equal(request.Request, prepared) {
			t.Fatalf("backend accepted a request other than the frozen grant: %v", request)
		}
	case <-time.After(6 * time.Second):
		t.Fatal("backend did not accept the worker's request")
	}
	killProcess(child)
	first.kill()
	second := startCoordinator(t, database)
	worker = connectWorker(t, second)
	beforeExpiry := checkedSnapshot(t, second)
	if beforeExpiry.AvailableTokens != 400 || beforeExpiry.ReservedTokens != 600 || beforeExpiry.ConfirmedTokens != 0 {
		t.Fatalf("coordinator restart lost an in-flight reservation: %+v", beforeExpiry)
	}
	reply, err := worker.BeginInference(t.Context(), lease)
	if err != nil || reply.GetGranted() {
		t.Fatalf("restarted coordinator granted an already accepted request: %v, %v", reply, err)
	}

	expireLease(t, database, lease)
	charged := waitSnapshot(t, second, func(s ledger.Snapshot) bool { return s.ConservativeTokens == 600 })
	if charged.AvailableTokens != 400 || charged.ReservedTokens != 0 || countEvents(charged, "inference_expired") != 1 ||
		charged.Tasks[0].State != "ready" || charged.Tasks[0].Outcome == nil || *charged.Tasks[0].Outcome != "inference_lost" {
		t.Fatalf("expired dispatch did not preserve its exposure or queue a retry: %+v", charged)
	}

	receipt := backend.receipt(t)
	for range 2 {
		if _, err := worker.ReportUsage(t.Context(), receipt); err != nil {
			t.Fatal(err)
		}
	}
	_, err = worker.CompleteWork(t.Context(), candidate(lease, "4"))
	requireCode(t, err, codes.FailedPrecondition)
	final := checkedSnapshot(t, second)
	if final.AvailableTokens != 750 || final.ConfirmedTokens != 250 || final.ConservativeTokens != 0 ||
		final.ReservedTokens != 0 || countEvents(final, "attempt_confirmed") != 1 || backend.calls.Load() != 1 ||
		final.Attempts[0].Candidate != nil || final.Tasks[0].State != "ready" ||
		final.Tasks[0].Outcome == nil || *final.Tasks[0].Outcome != "inference_lost" {
		t.Fatalf("late usage did not release exactly 350 tokens while fencing the stale result: %+v", final)
	}
	retry := claim(t, worker, "replacement", "prepare")
	if retry.AttemptNumber != 2 || retry.GetPrepare().GetPreviousOutcome() != "inference_lost" {
		t.Fatalf("retry was not a separate attempt: %v", retry)
	}
	complete(t, worker, &workerpb.Completion{Lease: retry.Lease, Result: &workerpb.Completion_Prepared{Prepared: prepared}})
	next := claim(t, worker, "replacement", "inference")
	if next.AttemptId == final.Attempts[0].ID || checkedSnapshot(t, second).ReservedTokens != 600 {
		t.Fatalf("replacement tried to reuse the grant: %v", next)
	}
	t.Log("after worker death and coordinator restart, 400 tokens available; after 250-token receipt twice, 750 available")
}

func TestRecoveryAfterUsageBeforeCandidate(t *testing.T) {
	database, _, _ := testDatabase(t)
	first := startCoordinator(t, database)
	second := startCoordinator(t, database)
	worker := connectWorker(t, first)
	createWorkerBatch(t, first, 11, 1, "a")
	recordPreparation(t, worker, claim(t, worker, "worker", "prepare"))
	job := claim(t, worker, "worker", "inference")
	grantInference(t, worker, job)
	sendUsage(t, worker, job.Lease, 2)
	expireLease(t, database, job.Lease)
	result := waitSnapshot(t, second, func(s ledger.Snapshot) bool { return s.State == "complete" })
	if result.ConfirmedTokens != 5 || result.ConservativeTokens != 0 || countEvents(result, "inference_expired") != 1 ||
		result.Tasks[0].State != "failed" || result.Tasks[0].Outcome == nil || *result.Tasks[0].Outcome != "inference_lost" {
		t.Fatalf("recovery charged confirmed usage again or left work stuck: %+v", result)
	}
}

func TestCancelAndPassingVerdict(t *testing.T) {
	for _, order := range []string{"cancel-first", "verdict-first", "race"} {
		t.Run(order, func(t *testing.T) {
			database, _, _ := testDatabase(t)
			first := startCoordinator(t, database)
			second := startCoordinator(t, database)
			worker := connectWorker(t, first)
			createWorkerBatch(t, first, 11, 1, "a")
			recordPreparation(t, worker, claim(t, worker, "worker", "prepare"))
			job := claim(t, worker, "worker", "inference")
			grantInference(t, worker, job)
			sendUsage(t, worker, job.Lease, 2)
			complete(t, worker, candidate(job.Lease, "4"))
			verify := claim(t, worker, "worker", "verify")
			cancel := func() response { return cancelTask(second, "a") }
			pass := func() error {
				_, err := worker.CompleteWork(t.Context(), verdict(verify.Lease, "pass"))
				return err
			}
			var canceled response
			var passErr error
			switch order {
			case "cancel-first":
				canceled, passErr = cancel(), pass()
			case "verdict-first":
				passErr, canceled = pass(), cancel()
			case "race":
				start := make(chan struct{})
				cancelDone, passDone := make(chan response, 1), make(chan error, 1)
				go func() { <-start; cancelDone <- cancel() }()
				go func() { <-start; passDone <- pass() }()
				close(start)
				canceled, passErr = <-cancelDone, <-passDone
			}
			final := checkedSnapshot(t, first)
			if final.ConfirmedTokens != 5 || final.ConservativeTokens != 0 || final.State != "complete" {
				t.Fatalf("competing terminal transitions changed the charge: %+v", final)
			}
			switch final.Tasks[0].State {
			case "canceled":
				requireResponse(t, canceled, http.StatusOK, nil)
				requireCode(t, passErr, codes.FailedPrecondition)
				requireResponse(t, cancel(), http.StatusOK, nil)
				if order == "verdict-first" || countEvents(final, "attempt_verified") != 0 || countEvents(final, "task_canceled") != 1 {
					t.Fatalf("cancellation replaced a committed verdict: %+v", final)
				}
			case "verified":
				requireResponse(t, canceled, http.StatusConflict, nil)
				requireCode(t, passErr, codes.OK)
				if order == "cancel-first" || countEvents(final, "attempt_verified") != 1 || countEvents(final, "task_canceled") != 0 {
					t.Fatalf("passing verdict replaced a committed cancellation: %+v", final)
				}
			default:
				t.Fatalf("neither terminal transition committed: %+v", final)
			}
		})
	}
}

func TestCancelAccountingDependsOnGrant(t *testing.T) {
	for _, dispatched := range []bool{false, true} {
		t.Run(fmt.Sprintf("dispatched=%t", dispatched), func(t *testing.T) {
			database, _, _ := testDatabase(t)
			process := startCoordinator(t, database)
			worker := connectWorker(t, process)
			createWorkerBatch(t, process, 11, 1, "a")
			recordPreparation(t, worker, claim(t, worker, "worker", "prepare"))
			inference := claim(t, worker, "worker", "inference")
			if dispatched {
				grantInference(t, worker, inference)
			}
			requireResponse(t, cancelTask(process, "a"), http.StatusOK, nil)
			_, err := worker.Heartbeat(t.Context(), inference.Lease)
			requireCode(t, err, codes.FailedPrecondition)
			_, err = worker.BeginInference(t.Context(), inference.Lease)
			requireCode(t, err, codes.FailedPrecondition)
			state := checkedSnapshot(t, process)
			if state.ReservedTokens != 0 || state.Tasks[0].State != "canceled" {
				t.Fatalf("task retained active work after cancellation: %+v", state)
			}
			if dispatched {
				if state.ConservativeTokens != 11 || state.AvailableTokens != 0 {
					t.Fatalf("cancellation refunded an ambiguous dispatch: %+v", state)
				}
				sendUsage(t, worker, inference.Lease, 2)
				late := checkedSnapshot(t, process)
				if late.Tasks[0].State != "canceled" || late.ConfirmedTokens != 5 || late.AvailableTokens != 6 {
					t.Fatalf("late accounting overwrote cancellation: %+v", late)
				}
			} else {
				_, err := worker.ReportUsage(t.Context(), usage(inference.Lease, 2))
				requireCode(t, err, codes.FailedPrecondition)
				if state.AvailableTokens != 11 || state.Attempts[0].AccountingState != ledger.Released {
					t.Fatalf("undispatched cancellation did not release its reservation: %+v", state)
				}
			}
		})
	}
}

func cancelTask(process *coordinatorProcess, task string) response {
	return process.request(http.MethodPost, "/batches/worker-batch/tasks/"+task+"/cancel", nil)
}

func waitSnapshot(t *testing.T, process *coordinatorProcess, ready func(ledger.Snapshot) bool) ledger.Snapshot {
	t.Helper()
	deadline := time.Now().Add(6 * time.Second)
	for {
		state := checkedSnapshot(t, process)
		if ready(state) {
			return state
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for recovery: %+v", state)
		}
		time.Sleep(50 * time.Millisecond)
	}
}

func checkedSnapshot(t *testing.T, process *coordinatorProcess) ledger.Snapshot {
	t.Helper()
	current := snapshot(t, process, "worker-batch")
	// Replay accounting events and check each committed transition, then compare
	// the reconstructed buckets with the same repeatable-read snapshot.
	type exposure struct {
		reserved, conservative int64
	}
	attempts := make(map[string]exposure)
	var reserved, conservative, confirmed int64
	for _, event := range current.Events {
		if event.AttemptID != nil {
			id := *event.AttemptID
			old := attempts[id]
			switch event.Kind {
			case "attempt_reserved":
				reserved += event.Tokens
				attempts[id] = exposure{reserved: event.Tokens}
			case "attempt_conservative":
				reserved -= old.reserved
				conservative += event.Tokens
				attempts[id] = exposure{conservative: event.Tokens}
			case "attempt_confirmed":
				reserved -= old.reserved
				conservative -= old.conservative
				confirmed += event.Tokens
				delete(attempts, id)
			case "attempt_released":
				reserved -= old.reserved
				delete(attempts, id)
			}
		}
		if reserved < 0 || conservative < 0 || confirmed < 0 || reserved+conservative+confirmed > current.TokenCap {
			t.Fatalf("shared cap invariant failed after %+v: %d reserved, %d conservative, %d confirmed",
				event, reserved, conservative, confirmed)
		}
	}
	if reserved != current.ReservedTokens || conservative != current.ConservativeTokens || confirmed != current.ConfirmedTokens ||
		current.AvailableTokens != current.TokenCap-reserved-conservative-confirmed {
		t.Fatalf("audit totals disagree with the snapshot: %+v", current)
	}
	return current
}

type backendRequest struct {
	Lease   *workerpb.Lease
	Request *workerpb.PreparedRequest
}

type delayedBackend struct {
	URL      string
	accepted chan backendRequest
	finish   func()
	calls    atomic.Int64
}

func newDelayedBackend(t *testing.T) *delayedBackend {
	t.Helper()
	gate, done := make(chan struct{}), make(chan struct{})
	backend := &delayedBackend{accepted: make(chan backendRequest, 1), finish: sync.OnceFunc(func() { close(gate) })}
	var receipt workerpb.UsageReceipt
	mux := http.NewServeMux()
	mux.HandleFunc("POST /infer", func(w http.ResponseWriter, r *http.Request) {
		var request backendRequest
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil || request.Lease == nil || request.Request == nil {
			http.Error(w, "invalid request", http.StatusBadRequest)
			return
		}
		if backend.calls.Add(1) != 1 {
			http.Error(w, "request sent more than once", http.StatusConflict)
			return
		}
		backend.accepted <- request
		// Acceptance outlives the caller. A worker death must not stop the fake backend from recording its usage.
		<-gate
		receipt = workerpb.UsageReceipt{DispatchLease: request.Lease, InputTokens: uint32(len(request.Request.TokenIds)), GeneratedTokens: 150}
		close(done)
		json.NewEncoder(w).Encode(&receipt)
	})
	mux.HandleFunc("GET /receipt", func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-done:
			json.NewEncoder(w).Encode(&receipt)
		case <-r.Context().Done():
		}
	})
	server := httptest.NewServer(mux)
	backend.URL = server.URL
	t.Cleanup(server.Close)
	t.Cleanup(backend.finish)
	return backend
}

func (b *delayedBackend) receipt(t *testing.T) *workerpb.UsageReceipt {
	t.Helper()
	b.finish()
	client := &http.Client{Timeout: 5 * time.Second}
	defer client.CloseIdleConnections()
	response, err := client.Get(b.URL + "/receipt")
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		t.Fatalf("backend receipt HTTP status %d", response.StatusCode)
	}
	var receipt workerpb.UsageReceipt
	if err := json.NewDecoder(response.Body).Decode(&receipt); err != nil {
		t.Fatal(err)
	}
	return &receipt
}

func startFaultWorker(t *testing.T, process *coordinatorProcess, backendURL string) (*exec.Cmd, *workerpb.Lease) {
	t.Helper()
	cmd := exec.Command(os.Args[0], "-test.run=^TestFaultWorkerProcess$")
	cmd.Env = append(os.Environ(), "THINKSCALE_TEST_FAULT_WORKER="+process.grpcAddress, "THINKSCALE_TEST_BACKEND_URL="+backendURL)
	cmd.Stderr = os.Stderr
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { killProcess(cmd) })
	leases := make(chan *workerpb.Lease, 1)
	go func() {
		var lease workerpb.Lease
		if err := json.NewDecoder(stdout).Decode(&lease); err != nil {
			leases <- nil
			return
		}
		leases <- &lease
	}()
	select {
	case lease := <-leases:
		if lease == nil {
			t.Fatal("fault worker exited before claiming inference")
		}
		return cmd, lease
	case <-time.After(6 * time.Second):
		t.Fatal("timed out waiting for fault worker to claim inference")
		return nil, nil
	}
}

func TestFaultWorkerProcess(t *testing.T) {
	address := os.Getenv("THINKSCALE_TEST_FAULT_WORKER")
	if address == "" {
		return
	}
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	conn, err := grpc.NewClient(address, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	worker := workerpb.NewWorkerProtocolClient(conn)
	reply, err := worker.ClaimWork(ctx, &workerpb.ClaimRequest{WorkerId: "fault-worker", Workload: workerWorkload, Model: workerModel})
	if err != nil || reply.GetWork().GetInference() == nil {
		t.Fatalf("fault worker failed to claim inference: %v, %v", reply, err)
	}
	lease := reply.GetWork().GetLease()
	if err := json.NewEncoder(os.Stdout).Encode(lease); err != nil {
		t.Fatal(err)
	}
	url := os.Getenv("THINKSCALE_TEST_BACKEND_URL")
	if url == "" {
		<-ctx.Done()
		return
	}
	grant, err := worker.BeginInference(ctx, lease)
	if err != nil || !grant.GetGranted() {
		t.Fatalf("fault worker could not dispatch: %v, %v", grant, err)
	}
	request, err := json.Marshal(backendRequest{Lease: lease, Request: grant.GetRequest()})
	if err != nil {
		t.Fatal(err)
	}
	call, err := http.NewRequestWithContext(ctx, http.MethodPost, url+"/infer", bytes.NewReader(request))
	if err != nil {
		t.Fatal(err)
	}
	response, err := http.DefaultClient.Do(call)
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		t.Fatalf("test backend returned HTTP %d", response.StatusCode)
	}
}
