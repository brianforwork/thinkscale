package main

import (
	"encoding/json"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"testing"

	"thinkscale/internal/ledger"
	workerpb "thinkscale/thinkscale/rpc"
)

func TestLearnedRankingPreservesReservationAndSurvivesRestart(t *testing.T) {
	database, _, _ := testDatabase(t)
	bundle := filepath.Join(t.TempDir(), "scheduler.json")
	raw := []byte(`{
		"schema_version": 1, "workload": "math", "model": "test-model@revision",
		"generation_limit": 8, "max_attempts": 4,
		"features": ["attempt_fraction","prompt_to_generation_limit","previous_incorrect","previous_unparseable"],
		"prior": {"pooled": {"pass_probability": 0.5, "generated_tokens": 2}},
		"cheapest_first": {"pooled": {"observations": 1, "generated_tokens": 2}},
		"success": {"intercept": -5, "weights": [0,12,0,0]},
		"cost": {"intercept": 2, "weights": [0,0,0,0]}
	}`)
	if err := os.WriteFile(bundle, raw, 0600); err != nil {
		t.Fatal(err)
	}
	first := startCoordinator(t, database, "THINKSCALE_SCHEDULER_BUNDLE="+bundle)
	worker := connectWorker(t, first)
	spec := ledger.BatchSpec{
		ID: "worker-batch", Policy: "learned", Workload: workerWorkload, Model: workerModel,
		TokenCap: 14, GenerationLimit: workerLimit, MaxAttempts: 1,
		Tasks: []ledger.TaskSpec{
			{ID: "unaffordable", Input: json.RawMessage(`{}`)},
			{ID: "second-choice", Input: json.RawMessage(`{}`)},
			{ID: "first-choice", Input: json.RawMessage(`{}`)},
		},
	}
	requireResponse(t, first.request(http.MethodPost, "/batches", spec), http.StatusCreated, nil)
	costs := map[string]int{"unaffordable": 7, "first-choice": 3, "second-choice": 1}
	for range len(costs) {
		prepare := claim(t, worker, "preparer", "prepare")
		request := &workerpb.PreparedRequest{Model: workerModel, TokenIds: make([]uint32, costs[prepare.TaskId]), GenerationLimit: workerLimit}
		complete(t, worker, &workerpb.Completion{Lease: prepare.Lease, Result: &workerpb.Completion_Prepared{Prepared: request}})
	}
	inference := claim(t, worker, "native-a", "inference")
	if inference.TaskId != "first-choice" {
		t.Fatalf("expected the highest affordable ranked job, got %s", inference.TaskId)
	}
	claim(t, worker, "native-b", "")
	state := checkedSnapshot(t, first)
	wantProbability := 1 / (1 + math.Exp(0.5))
	if state.ReservedTokens != 11 || state.InferenceSlots != 1 || len(state.PolicyVersion) != 64 ||
		countEvents(state, "admission_blocked") != 1 {
		t.Fatalf("expected full bound, one slot and durable policy identity: %+v", state)
	}
	checkRankedEvent(t, state, inference.AttemptId, 11, 5, wantProbability)

	first.kill()
	second := startCoordinator(t, database, "THINKSCALE_SCHEDULER_BUNDLE=")
	requireResponse(t, second.request(http.MethodPost, "/batches", spec), http.StatusCreated, nil)
	worker = connectWorker(t, second)
	grant, err := worker.BeginInference(t.Context(), inference.Lease)
	if err != nil || !grant.GetGranted() || len(grant.GetRequest().GetTokenIds()) != 3 {
		t.Fatalf("restart lost existing grant eligibility: %v, %v", grant, err)
	}
	sendUsage(t, worker, inference.Lease, 1)
	if settled := checkedSnapshot(t, second); settled.ReservedTokens != 9 {
		t.Fatalf("inference slot did not reopen at settlement: %+v", settled)
	}
	complete(t, worker, candidate(inference.Lease, "4"))
	complete(t, worker, verdict(claim(t, worker, "native-b", "verify").Lease, "pass"))
	next := claim(t, worker, "native-b", "inference")
	if next.TaskId != "second-choice" {
		t.Fatalf("restart did not use the pinned scheduler artifact: %v", next)
	}
	state = checkedSnapshot(t, second)
	checkRankedEvent(t, state, next.AttemptId, 9, 3, 1/(1+math.Exp(3.5)))
	if state.ConfirmedTokens != 4 || state.ReservedTokens != 9 {
		t.Fatalf("ranking changed the ledger's accounting: %+v", state)
	}
}

func checkRankedEvent(t *testing.T, state ledger.Snapshot, attempt string, bound int64, expectedCost, probability float64) {
	t.Helper()
	for _, event := range state.Events {
		if event.Kind != "attempt_ranked" || event.AttemptID == nil || *event.AttemptID != attempt {
			continue
		}
		var decision struct {
			Policy          string  `json:"policy"`
			Version         string  `json:"policy_version"`
			ExpectedCost    float64 `json:"expected_tokens"`
			PassProbability float64 `json:"pass_probability"`
			Score           float64 `json:"score"`
		}
		if err := json.Unmarshal(event.Details, &decision); err != nil {
			t.Fatal(err)
		}
		if event.Tokens != bound || decision.Policy != "learned" || decision.Version != state.PolicyVersion ||
			decision.ExpectedCost != expectedCost || math.Abs(decision.PassProbability-probability) > 1e-12 ||
			math.Abs(decision.Score-probability/expectedCost) > 1e-12 {
			t.Fatalf("incorrect persisted scheduling decision: %+v", decision)
		}
		return
	}
	t.Fatal("missing ranked admission event")
}
