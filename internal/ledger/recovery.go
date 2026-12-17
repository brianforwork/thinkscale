package ledger

import (
	"context"
	"errors"
	"fmt"

	"github.com/jackc/pgx/v5"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"

	"thinkscale/internal/observe"
)

const lostInference = "inference_lost"

const expiredDispatch = `
	j.kind = 'inference' AND j.state = 'leased' AND j.lease_until <= clock_timestamp()
	AND a.dispatch_worker IS NOT NULL`

// ReconcileExpired resolves expired dispatches in one batch. Workers reclaim
// pre-dispatch and verification jobs through the normal claim path.
func (s *Store) ReconcileExpired(ctx context.Context) (bool, error) {
	var jobs []expiredJob
	var span trace.Span
	err := pgx.BeginTxFunc(ctx, s.db, pgx.TxOptions{IsoLevel: pgx.ReadCommitted}, func(tx pgx.Tx) error {
		batch, err := scanBatch(tx.QueryRow(ctx, "SELECT "+batchFields+` FROM batches b
			WHERE b.state IN ('open', 'blocked') AND EXISTS (
				SELECT 1 FROM jobs j JOIN attempts a ON (a.batch_id, a.id) = (j.batch_id, j.attempt_id)
				WHERE j.batch_id = b.id AND `+expiredDispatch+`)
			ORDER BY b.id LIMIT 1 FOR UPDATE OF b SKIP LOCKED`))
		if errors.Is(err, ErrNotFound) {
			return nil
		}
		if err != nil {
			return err
		}
		jobs, err = readRows(ctx, tx, `
			SELECT j.id, j.task_id, j.attempt_id, j.attempt_number, j.worker_id,
			       GREATEST(0, EXTRACT(EPOCH FROM clock_timestamp() - j.lease_until))::float8 AS delay
			FROM jobs j JOIN attempts a ON (a.batch_id, a.id) = (j.batch_id, j.attempt_id)
			WHERE j.batch_id = $1 AND `+expiredDispatch+` ORDER BY j.id`, batch.ID, pgx.RowToStructByName[expiredJob])
		if err != nil {
			return err
		}
		if len(jobs) == 0 {
			return nil
		}
		ctx, span = observe.Start(observe.BatchContext(ctx, batch.traceParent, batch.traceState), "inference.recovery", batch.ID)
		for _, job := range jobs {
			if err := reconcileDispatch(ctx, tx, &batch, job); err != nil {
				return err
			}
			span.AddEvent("worker.lease_expired", trace.WithAttributes(
				attribute.String("thinkscale.worker.id", job.WorkerID),
				attribute.String("thinkscale.attempt.id", job.AttemptID),
				attribute.Float64("thinkscale.recovery.delay_seconds", job.Delay)))
		}
		return advanceManaged(ctx, tx, &batch)
	})
	observe.Finish(span, err)
	if err == nil {
		for _, job := range jobs {
			observe.ObserveRecovery(job.Delay)
		}
	}
	return len(jobs) > 0 && err == nil, err
}

type expiredJob struct {
	ID            int64   `db:"id"`
	TaskID        string  `db:"task_id"`
	AttemptID     string  `db:"attempt_id"`
	AttemptNumber int64   `db:"attempt_number"`
	WorkerID      string  `db:"worker_id"`
	Delay         float64 `db:"delay"`
}

func reconcileDispatch(ctx context.Context, tx pgx.Tx, batch *Snapshot, job expiredJob) error {
	if err := retireAttempt(ctx, tx, batch, job.AttemptID, lostInference); err != nil {
		return err
	}
	if _, err := tx.Exec(ctx, "UPDATE jobs SET state = 'canceled' WHERE id = $1", job.ID); err != nil {
		return err
	}
	state := "failed"
	if batch.State == "open" && job.AttemptNumber < batch.MaxAttempts {
		state = "ready"
		if err := queueJob(ctx, tx, batch.ID, job.TaskID, nil, "prepare", job.AttemptNumber+1, lostInference, ""); err != nil {
			return err
		}
	}
	tag, err := tx.Exec(ctx, `UPDATE tasks SET state = $4, outcome = $5, current_attempt_id = NULL
		WHERE batch_id = $1 AND id = $2 AND current_attempt_id = $3`, batch.ID, job.TaskID, job.AttemptID, state, lostInference)
	if err != nil {
		return err
	}
	if tag.RowsAffected() != 1 {
		return errors.New("expired inference is not the current attempt")
	}
	return appendEvent(ctx, tx, batch.ID, &job.AttemptID, "inference_expired", 0)
}

func (s *Store) CancelTask(ctx context.Context, batchID, taskID string) error {
	if !validKey(batchID) || !validKey(taskID) {
		return ErrInvalid
	}
	return pgx.BeginTxFunc(ctx, s.db, pgx.TxOptions{IsoLevel: pgx.ReadCommitted}, func(tx pgx.Tx) error {
		batch, err := lockBatch(ctx, tx, batchID)
		if err != nil {
			return err
		}
		if batch.Workload == "" {
			return fmt.Errorf("%w: task cancellation requires a managed batch", ErrConflict)
		}
		var state string
		var attemptID *string
		if err := tx.QueryRow(ctx, "SELECT state, current_attempt_id FROM tasks WHERE batch_id = $1 AND id = $2",
			batchID, taskID).Scan(&state, &attemptID); err != nil {
			return notFound(err, "task")
		}
		switch state {
		case "canceled":
			return nil
		case "ready", "active":
			// Cancellation and a verdict serialize on the batch lock.
		default:
			return fmt.Errorf("%w: task is %s", ErrConflict, state)
		}
		if attemptID != nil {
			if err := retireAttempt(ctx, tx, &batch, *attemptID, "canceled"); err != nil {
				return err
			}
		}
		if _, err := tx.Exec(ctx, `UPDATE jobs SET state = 'canceled'
			WHERE batch_id = $1 AND task_id = $2 AND state IN ('queued', 'leased')`, batchID, taskID); err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `UPDATE tasks SET state = 'canceled', outcome = 'canceled', current_attempt_id = NULL
			WHERE batch_id = $1 AND id = $2`, batchID, taskID); err != nil {
			return err
		}
		if err := appendEvent(ctx, tx, batchID, attemptID, "task_canceled", 0); err != nil {
			return err
		}
		return advanceManaged(ctx, tx, &batch)
	})
}

// retireAttempt ends publishing authority. The existence of a durable grant
// determines whether the reservation can safely be released.
func retireAttempt(ctx context.Context, tx pgx.Tx, batch *Snapshot, attemptID, outcome string) error {
	var dispatched bool
	if err := tx.QueryRow(ctx, `UPDATE attempts SET outcome = $3 WHERE batch_id = $1 AND id = $2
		RETURNING dispatch_worker IS NOT NULL`, batch.ID, attemptID, outcome).Scan(&dispatched); err != nil {
		return err
	}
	attempt, err := scanAttempt(tx.QueryRow(ctx, "SELECT "+attemptFields+" FROM attempts WHERE batch_id = $1 AND id = $2",
		batch.ID, attemptID))
	if err != nil || attempt.AccountingState != Reserved {
		return err
	}
	state := Released
	if dispatched {
		state = Conservative
	}
	return settleLocked(ctx, tx, batch, &attempt, Settlement{State: state})
}
