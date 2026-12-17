package main

import (
	"encoding/json"
	"math"
	"net/http"
	"strconv"
	"strings"
	"testing"

	"thinkscale/internal/ledger"
)

func TestMetricsReportReservationsAcrossBatches(t *testing.T) {
	database, _, _ := testDatabase(t)
	coordinator := startCoordinator(t, database)
	for _, id := range []string{"one", "two"} {
		batch := ledger.BatchSpec{ID: id, Policy: "round_robin", TokenCap: math.MaxInt64,
			Tasks: []ledger.TaskSpec{{ID: "task", Input: json.RawMessage(`{}`)}}}
		requireResponse(t, coordinator.request(http.MethodPost, "/batches", batch), http.StatusCreated, nil)
		spec := ledger.Reservation{ID: "attempt", TaskID: "task", Request: json.RawMessage(`{}`),
			GenerationLimit: math.MaxInt64}
		requireResponse(t, coordinator.request(http.MethodPost, "/batches/"+id+"/attempts", spec), http.StatusCreated, nil)
	}
	result := coordinator.request(http.MethodGet, "/metrics", nil)
	requireResponse(t, result, http.StatusOK, nil)
	samples := make(map[string]float64)
	for _, line := range strings.Split(string(result.body), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 || fields[0] == "#" {
			continue
		}
		if value, err := strconv.ParseFloat(fields[1], 64); err == nil {
			samples[fields[0]] = value
		}
	}
	if samples["thinkscale_queue_depth"] != 2 || samples["thinkscale_outstanding_reserved_tokens"] != 2*float64(math.MaxInt64) {
		t.Fatalf("incorrect aggregate reservation metrics: %s", result.body)
	}
}
