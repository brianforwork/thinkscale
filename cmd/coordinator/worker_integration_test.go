package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"

	"thinkscale/internal/ledger"
	workerpb "thinkscale/thinkscale/rpc"
)

const (
	workerModel    = "test-model@revision"
	workerWorkload = "math"
	workerLimit    = 8
)

func TestConcurrentClaimsWhileBatchLocked(t *testing.T) {
	database, _, _ := testDatabase(t)
	first, second := startCoordinator(t, database), startCoordinator(t, database)
	clients := []workerpb.WorkerProtocolClient{connectWorker(t, first), connectWorker(t, second)}
	const workers = 8
	const cap = 11
	tasks := make([]string, workers)
	for i := range tasks {
		tasks[i] = fmt.Sprintf("task-%d", i)
	}
	createWorkerBatch(t, first, cap, 1, tasks...)

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	locker, err := pgx.Connect(ctx, database)
	if err != nil {
		t.Fatal(err)
	}
	defer locker.Close(context.Background())
	tx, err := locker.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback(context.Background())
	if _, err := tx.Exec(ctx, "SELECT id FROM batches WHERE id = 'worker-batch' FOR UPDATE"); err != nil {
		t.Fatal(err)
	}
	type result struct {
		work *workerpb.Work
		err  error
	}
	start := make(chan struct{})
	results := make(chan result, workers)
	for i := range workers {
		go func() {
			<-start
			reply, err := clients[i%len(clients)].ClaimWork(ctx, &workerpb.ClaimRequest{
				WorkerId: fmt.Sprintf("worker-%d", i), Workload: workerWorkload, Model: workerModel,
			})
			results <- result{reply.GetWork(), err}
		}()
	}
	close(start)
	claimed := make(map[int64]*workerpb.Work)
	for range workers {
		result := <-results
		if result.err != nil {
			t.Fatal(result.err)
		}
		if work := result.work; work != nil {
			if work.GetPrepare() == nil || claimed[work.GetLease().GetJobId()] != nil {
				t.Fatalf("unexpected or duplicate claim: %v", work)
			}
			claimed[work.GetLease().GetJobId()] = work
		}
	}
	if len(claimed) != workers {
		t.Fatalf("claimed %d of %d queued jobs while only the batch row was locked", len(claimed), workers)
	}
	if err := tx.Commit(ctx); err != nil {
		t.Fatal(err)
	}
	for _, work := range claimed {
		recordPreparation(t, clients[0], work)
	}
	state := snapshot(t, second, "worker-batch")
	if state.ReservedTokens != cap || state.AvailableTokens != 0 || state.ConfirmedTokens != 0 ||
		len(state.Attempts) != 1 || countEvents(state, "dispatch_granted") != 0 {
		t.Fatalf("concurrent claims bypassed admission: %+v", state.Balance)
	}
	t.Logf("all %d workers leased distinct jobs under a held batch lock; only one %d-token reservation fit", workers, cap)
}

func TestDispatchGrantSurvivesLostReplyAndRestart(t *testing.T) {
	database, _, _ := testDatabase(t)
	first := startCoordinator(t, database)
	createWorkerBatch(t, first, 20, 1, "a")
	dropped := false
	discardGrant := grpc.WithUnaryInterceptor(func(ctx context.Context, method string, req, reply any, conn *grpc.ClientConn,
		invoke grpc.UnaryInvoker, options ...grpc.CallOption) error {
		if method != workerpb.WorkerProtocol_BeginInference_FullMethodName {
			return invoke(ctx, method, req, reply, conn, options...)
		}
		var discarded workerpb.DispatchGrant
		if err := invoke(ctx, method, req, &discarded, conn, options...); err != nil {
			return err
		}
		dropped = discarded.GetGranted()
		return status.Error(codes.Unavailable, "simulated lost grant response")
	})
	worker := connectWorker(t, first, discardGrant)
	recordPreparation(t, worker, claim(t, worker, "worker-a", "prepare"))
	inference := claim(t, worker, "worker-a", "inference")
	_, err := worker.BeginInference(t.Context(), inference.Lease)
	requireCode(t, err, codes.Unavailable)
	if !dropped {
		t.Fatal("the interceptor did not discard a committed grant")
	}

	first.kill()
	second := startCoordinator(t, database)
	worker = connectWorker(t, second)
	retry, err := worker.BeginInference(t.Context(), inference.Lease)
	if err != nil || retry.GetGranted() || retry.GetRequest() != nil {
		t.Fatalf("retry returned a usable grant: %v, %v", retry, err)
	}
	state := snapshot(t, second, "worker-batch")
	if state.ReservedTokens != 11 || state.ConfirmedTokens != 0 || countEvents(state, "dispatch_granted") != 1 {
		t.Fatalf("lost reply released or repeated a grant: %+v", state)
	}
}

func TestLeaseExpiryFencesResultsButAllowsLateUsage(t *testing.T) {
	database, _, _ := testDatabase(t)
	process := startCoordinator(t, database)
	worker := connectWorker(t, process)
	createWorkerBatch(t, process, 20, 1, "a")
	recordPreparation(t, worker, claim(t, worker, "worker-a", "prepare"))
	stale := claim(t, worker, "worker-a", "inference")
	expireLease(t, database, stale.Lease)
	_, err := worker.Heartbeat(t.Context(), stale.Lease)
	requireCode(t, err, codes.FailedPrecondition)
	_, err = worker.BeginInference(t.Context(), stale.Lease)
	requireCode(t, err, codes.FailedPrecondition)
	active := claim(t, worker, "worker-b", "inference")
	if active.Lease.JobId != stale.Lease.JobId || active.Lease.Generation != stale.Lease.Generation+1 {
		t.Fatalf("claim did not fence the previous lease: %v, %v", stale.Lease, active.Lease)
	}
	if _, err := worker.Heartbeat(t.Context(), active.Lease); err != nil {
		t.Fatal(err)
	}
	grantInference(t, worker, active)
	expireLease(t, database, active.Lease)
	claim(t, worker, "worker-c", "")
	_, err = worker.ReportUsage(t.Context(), usage(stale.Lease, 2))
	requireCode(t, err, codes.FailedPrecondition)
	sendUsage(t, worker, active.Lease, 2)
	sendUsage(t, worker, active.Lease, 2)
	_, err = worker.ReportUsage(t.Context(), usage(active.Lease, 3))
	requireCode(t, err, codes.FailedPrecondition)
	_, err = worker.CompleteWork(t.Context(), candidate(active.Lease, "stale"))
	requireCode(t, err, codes.FailedPrecondition)
	state := snapshot(t, process, "worker-batch")
	if state.ConfirmedTokens != 5 || state.ReservedTokens != 0 || state.AvailableTokens != 15 ||
		len(state.Attempts) != 1 || state.Attempts[0].Candidate != nil || countEvents(state, "attempt_confirmed") != 1 {
		t.Fatalf("late receipt and stale candidate caused inconsistent state: %+v", state)
	}
}

func TestVerificationReclaimsPersistedCandidateUnderSharedCap(t *testing.T) {
	database, _, _ := testDatabase(t)
	process := startCoordinator(t, database)
	worker := connectWorker(t, process)
	createWorkerBatch(t, process, 15, 2, "a", "b")
	recordPreparation(t, worker, claim(t, worker, "worker-a", "prepare"))
	inference := claim(t, worker, "worker-a", "inference")
	grantInference(t, worker, inference)
	recordPreparation(t, worker, claim(t, worker, "worker-a", "prepare"))
	claim(t, worker, "worker-a", "")
	if state := snapshot(t, process, "worker-batch"); state.ReservedTokens != 11 || state.AvailableTokens != 4 {
		t.Fatalf("second attempt reserved before it could fit: %+v", state)
	}
	_, err := worker.CompleteWork(t.Context(), candidate(inference.Lease, "answer-a"))
	requireCode(t, err, codes.FailedPrecondition)
	sendUsage(t, worker, inference.Lease, 1)
	result := candidate(inference.Lease, "answer-a")
	complete(t, worker, result)
	complete(t, worker, result)

	verification := claim(t, worker, "worker-a", "verify")
	expireLease(t, database, verification.Lease)
	_, err = worker.CompleteWork(t.Context(), verdict(verification.Lease, "pass"))
	requireCode(t, err, codes.FailedPrecondition)
	retry := claim(t, worker, "worker-b", "verify")
	if retry.AttemptId != inference.AttemptId || retry.GetVerify().GetCandidate() != "answer-a" ||
		retry.Lease.Generation != verification.Lease.Generation+1 {
		t.Fatalf("verification retried without the stored candidate: %v", retry)
	}
	complete(t, worker, verdict(retry.Lease, "pass"))
	next := claim(t, worker, "worker-b", "inference")
	if next.TaskId != "b" {
		t.Fatalf("settlement should admit the second task: %v", next)
	}
	grantInference(t, worker, next)
	sendUsage(t, worker, next.Lease, 1)
	complete(t, worker, candidate(next.Lease, "answer-b"))
	complete(t, worker, verdict(claim(t, worker, "worker-b", "verify").Lease, "incorrect"))
	prepareRetry := claim(t, worker, "worker-a", "prepare")
	if prepareRetry.AttemptNumber != 2 || prepareRetry.GetPrepare().GetPreviousOutcome() != "incorrect" {
		t.Fatalf("new attempt did not receive verifier outcome: %v", prepareRetry)
	}
	recordPreparation(t, worker, prepareRetry)
	final := snapshot(t, process, "worker-batch")
	if final.State != "complete" || final.ConfirmedTokens != 8 || final.AvailableTokens != 7 ||
		len(final.Attempts) != 2 || countEvents(final, "dispatch_granted") != 2 ||
		final.Tasks[1].Outcome == nil || *final.Tasks[1].Outcome != "budget_exhausted" {
		t.Fatalf("unexpected final batch: %+v", final)
	}
}

func TestBackendOverrunBlocksNewGrants(t *testing.T) {
	database, _, _ := testDatabase(t)
	process := startCoordinator(t, database)
	worker := connectWorker(t, process)
	createWorkerBatch(t, process, 22, 1, "a", "b")
	recordPreparation(t, worker, claim(t, worker, "worker-a", "prepare"))
	first := claim(t, worker, "worker-a", "inference")
	grantInference(t, worker, first)
	recordPreparation(t, worker, claim(t, worker, "worker-b", "prepare"))
	second := claim(t, worker, "worker-b", "inference")
	for range 2 {
		_, err := worker.ReportUsage(t.Context(), usage(first.Lease, workerLimit+1))
		requireCode(t, err, codes.FailedPrecondition)
	}
	_, err := worker.BeginInference(t.Context(), second.Lease)
	requireCode(t, err, codes.FailedPrecondition)
	claim(t, worker, "worker-c", "")
	final := snapshot(t, process, "worker-batch")
	fault := final.Attempts[0]
	if final.State != "blocked" || final.ReservedTokens != 22 || final.ConfirmedTokens != 0 ||
		!fault.AccountingFault || fault.BackendGeneratedTokens == nil || *fault.BackendGeneratedTokens != workerLimit+1 ||
		countEvents(final, "backend_usage_violation") != 1 || countEvents(final, "dispatch_granted") != 1 {
		t.Fatalf("cap violation did not quarantine the batch: %+v", final)
	}
}

func connectWorker(t *testing.T, process *coordinatorProcess, opts ...grpc.DialOption) workerpb.WorkerProtocolClient {
	t.Helper()
	conn, err := grpc.NewClient(process.grpcAddress, append(opts, grpc.WithTransportCredentials(insecure.NewCredentials()))...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { conn.Close() })
	return workerpb.NewWorkerProtocolClient(conn)
}

func createWorkerBatch(t *testing.T, process *coordinatorProcess, cap, maxAttempts int64, keys ...string) {
	t.Helper()
	spec := ledger.BatchSpec{ID: "worker-batch", Policy: "round_robin", TokenCap: cap, Workload: workerWorkload,
		Model: workerModel, GenerationLimit: workerLimit, MaxAttempts: maxAttempts}
	for _, key := range keys {
		spec.Tasks = append(spec.Tasks, ledger.TaskSpec{ID: key, Input: json.RawMessage(`{"problem":"2 + 2"}`)})
	}
	requireResponse(t, process.request(http.MethodPost, "/batches", spec), http.StatusCreated, nil)
}

func claim(t *testing.T, worker workerpb.WorkerProtocolClient, id, want string) *workerpb.Work {
	t.Helper()
	reply, err := worker.ClaimWork(t.Context(), &workerpb.ClaimRequest{WorkerId: id, Workload: workerWorkload, Model: workerModel})
	if err != nil {
		t.Fatal(err)
	}
	work := reply.GetWork()
	got := ""
	switch work.GetPhase().(type) {
	case *workerpb.Work_Prepare:
		got = "prepare"
	case *workerpb.Work_Inference:
		got = "inference"
	case *workerpb.Work_Verify:
		got = "verify"
	}
	if got != want || (work != nil && work.GetLease().GetWorkerId() != id) {
		t.Fatalf("claim got %v, expected %q for worker %q", work, want, id)
	}
	return work
}

func prepared() *workerpb.PreparedRequest {
	return &workerpb.PreparedRequest{Model: workerModel, TokenIds: []uint32{31, 0, 11}, GenerationLimit: workerLimit, Seed: 13}
}

func recordPreparation(t *testing.T, worker workerpb.WorkerProtocolClient, job *workerpb.Work) {
	t.Helper()
	complete(t, worker, &workerpb.Completion{Lease: job.Lease, Result: &workerpb.Completion_Prepared{Prepared: prepared()}})
}

func grantInference(t *testing.T, worker workerpb.WorkerProtocolClient, job *workerpb.Work) {
	t.Helper()
	grant, err := worker.BeginInference(t.Context(), job.Lease)
	if err != nil || !grant.GetGranted() || !proto.Equal(grant.GetRequest(), prepared()) {
		t.Fatalf("grant did not return the frozen request: %v, %v", grant, err)
	}
}

func complete(t *testing.T, worker workerpb.WorkerProtocolClient, result *workerpb.Completion) {
	t.Helper()
	if _, err := worker.CompleteWork(t.Context(), result); err != nil {
		t.Fatal(err)
	}
}

func candidate(lease *workerpb.Lease, text string) *workerpb.Completion {
	return &workerpb.Completion{Lease: lease, Result: &workerpb.Completion_Candidate{Candidate: text}}
}

func verdict(lease *workerpb.Lease, outcome string) *workerpb.Completion {
	return &workerpb.Completion{Lease: lease, Result: &workerpb.Completion_Verification{
		Verification: &workerpb.Verification{Outcome: outcome}}}
}

func usage(lease *workerpb.Lease, generated uint32) *workerpb.UsageReceipt {
	return &workerpb.UsageReceipt{DispatchLease: lease, InputTokens: 3, GeneratedTokens: generated}
}

func sendUsage(t *testing.T, worker workerpb.WorkerProtocolClient, lease *workerpb.Lease, generated uint32) {
	t.Helper()
	if _, err := worker.ReportUsage(t.Context(), usage(lease, generated)); err != nil {
		t.Fatal(err)
	}
}

func expireLease(t *testing.T, database string, lease *workerpb.Lease) {
	t.Helper()
	conn, err := pgx.Connect(t.Context(), database)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close(t.Context())
	tag, err := conn.Exec(t.Context(), "UPDATE jobs SET lease_until = clock_timestamp() - interval '1 second' WHERE id = $1", lease.JobId)
	if err != nil || tag.RowsAffected() != 1 {
		t.Fatalf("expire worker lease: %v, %v", tag, err)
	}
}

func requireCode(t *testing.T, err error, expected codes.Code) {
	t.Helper()
	if status.Code(err) != expected {
		t.Fatalf("expected %s, got %v", expected, err)
	}
}

func countEvents(state ledger.Snapshot, kind string) int {
	count := 0
	for _, event := range state.Events {
		if event.Kind == kind {
			count++
		}
	}
	return count
}
