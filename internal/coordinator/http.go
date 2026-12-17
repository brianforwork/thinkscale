package coordinator

import (
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"net/url"

	"go.opentelemetry.io/otel/propagation"

	"thinkscale/internal/ledger"
	"thinkscale/internal/observe"
)

func Handler(store *ledger.Store) http.Handler {
	mux := http.NewServeMux()
	mux.Handle("GET /metrics", observe.MetricsHandler(store.Metrics))
	mux.HandleFunc("GET /readyz", func(w http.ResponseWriter, r *http.Request) {
		if err := store.Ping(r.Context()); err != nil {
			http.Error(w, "database unavailable", http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("POST /batches", func(w http.ResponseWriter, r *http.Request) {
		spec, ok := decode[ledger.BatchSpec](w, r)
		if !ok {
			return
		}
		ctx := observe.Extract(r.Context(), propagation.HeaderCarrier(r.Header))
		if err := store.CreateBatch(ctx, spec); err != nil {
			writeError(w, err)
			return
		}
		w.Header().Set("Location", "/batches/"+url.PathEscape(spec.ID))
		writeJSON(w, http.StatusCreated, map[string]string{"id": spec.ID})
	})
	mux.HandleFunc("GET /batches/{batch}", func(w http.ResponseWriter, r *http.Request) {
		batch, err := store.Snapshot(r.Context(), r.PathValue("batch"))
		if err != nil {
			writeError(w, err)
			return
		}
		writeJSON(w, http.StatusOK, batch)
	})
	mux.HandleFunc("POST /batches/{batch}/tasks/{task}/cancel", func(w http.ResponseWriter, r *http.Request) {
		if err := store.CancelTask(r.Context(), r.PathValue("batch"), r.PathValue("task")); err != nil {
			writeError(w, err)
			return
		}
		writeJSON(w, http.StatusOK, map[string]string{"state": "canceled"})
	})
	mux.HandleFunc("POST /batches/{batch}/attempts", func(w http.ResponseWriter, r *http.Request) {
		reservation, ok := decode[ledger.Reservation](w, r)
		if !ok {
			return
		}
		attempt, err := store.Reserve(r.Context(), r.PathValue("batch"), reservation)
		if err != nil {
			writeError(w, err)
			return
		}
		writeJSON(w, http.StatusCreated, attempt)
	})
	mux.HandleFunc("POST /batches/{batch}/attempts/{attempt}/settlement", func(w http.ResponseWriter, r *http.Request) {
		settlement, ok := decode[ledger.Settlement](w, r)
		if !ok {
			return
		}
		attempt, err := store.Settle(r.Context(), r.PathValue("batch"), r.PathValue("attempt"), settlement)
		if err != nil {
			writeError(w, err)
			return
		}
		writeJSON(w, http.StatusOK, attempt)
	})
	return mux
}

func decode[T any](w http.ResponseWriter, r *http.Request) (T, bool) {
	var body T
	decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&body); err != nil {
		writeError(w, ledger.ErrInvalid)
		return body, false
	}
	if err := decoder.Decode(new(json.RawMessage)); !errors.Is(err, io.EOF) {
		writeError(w, ledger.ErrInvalid)
		return body, false
	}
	return body, true
}

func writeError(w http.ResponseWriter, err error) {
	status, code := http.StatusInternalServerError, "internal"
	message := err.Error()
	switch {
	case errors.Is(err, ledger.ErrInvalid):
		status, code = http.StatusBadRequest, "invalid_request"
	case errors.Is(err, ledger.ErrNotFound):
		status, code = http.StatusNotFound, "not_found"
	case errors.Is(err, ledger.ErrInsufficient):
		status, code = http.StatusConflict, "insufficient_tokens"
	case errors.Is(err, ledger.ErrConflict):
		status, code = http.StatusConflict, "conflict"
	case databaseUnavailable(err):
		status, code = http.StatusServiceUnavailable, "unavailable"
		message = "ledger connection unavailable"
	default:
		log.Printf("coordinator: %v", err)
		message = "ledger operation failed"
	}
	writeJSON(w, status, map[string]string{"code": code, "message": message})
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(value); err != nil {
		log.Printf("coordinator response: %v", err)
	}
}
