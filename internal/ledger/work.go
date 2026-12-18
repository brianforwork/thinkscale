package ledger

import (
	"context"
	"encoding/json"
	"errors"

	"github.com/jackc/pgx/v5"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"

	"thinkscale/internal/observe"
)

const leaseSeconds = 45

type Lease struct {
	JobID      int64
	Generation int64
	Worker     string
}

type Work struct {
	Lease
	BatchID         string
	TaskID          string
	AttemptID       *string
	AttemptNumber   int64
	Kind            string
	TaskJSON        json.RawMessage
	Candidate       *string
	PreviousOutcome string
	Feedback        string
	GenerationLimit int64
}

type PreparedRequest struct {
	Model           string   `json:"model"`
	TokenIDs        []uint32 `json:"token_ids"`
	GenerationLimit uint32   `json:"generation_limit"`
	Seed            uint32   `json:"seed"`
}

type Verdict struct {
	Outcome  string `json:"outcome"`
	Feedback string `json:"feedback"`
}

type Completion struct {
	Prepared  *PreparedRequest `json:"prepared,omitempty"`
	Candidate *string          `json:"candidate,omitempty"`
	Verdict   *Verdict         `json:"verdict,omitempty"`
}

const claimable = `
	j.state IN ('queued', 'leased') AND (j.state = 'queued' OR j.lease_until <= clock_timestamp())
	AND (j.kind <> 'inference' OR EXISTS (
		SELECT 1 FROM attempts a WHERE (a.batch_id, a.id) = (j.batch_id, j.attempt_id)
		AND a.dispatch_worker IS NULL AND a.accounting_state = 'reserved'
	))`

func (s *Store) ClaimWork(ctx context.Context, worker, workload, model, backend string) (*Work, error) {
	backend = inferenceBackend(backend)
	if !validKey(worker) || !validKey(workload) || !validKey(model) || backend == "" {
		return nil, ErrInvalid
	}
	var work *Work
	err := pgx.BeginTxFunc(ctx, s.db, pgx.TxOptions{IsoLevel: pgx.ReadCommitted}, func(tx pgx.Tx) error {
		var job Work
		// Claiming changes only the lease. Lock the job so a reservation or settlement
		// on the batch does not make the whole work queue appear empty.
		err := tx.QueryRow(ctx, `
			SELECT j.id FROM batches b JOIN jobs j ON j.batch_id = b.id
			WHERE b.state = 'open' AND b.workload = $1 AND b.model = $2 AND b.backend = $3
			AND `+claimable+`
			ORDER BY b.id, CASE j.kind WHEN 'verify' THEN 0 WHEN 'inference' THEN 1 ELSE 2 END, j.id
			LIMIT 1 FOR UPDATE OF j SKIP LOCKED`, workload, model, backend).Scan(&job.JobID)
		if errors.Is(err, pgx.ErrNoRows) {
			return nil
		}
		if err != nil {
			return err
		}
		// Recheck in a fresh snapshot after locking. A dispatch may have committed
		// between the first snapshot and acquiring the job lock.
		err = tx.QueryRow(ctx, `
			UPDATE jobs j SET state = 'leased', worker_id = $2, lease_generation = j.lease_generation + 1,
			    lease_until = clock_timestamp() + make_interval(secs => $3)
			FROM batches b, tasks t
			WHERE j.id = $1 AND b.id = j.batch_id AND b.state = 'open'
			AND (t.batch_id, t.id) = (j.batch_id, j.task_id) AND `+claimable+`
			RETURNING j.batch_id, j.worker_id, j.lease_generation, j.task_id, j.attempt_id, j.attempt_number,
			          j.kind, t.input, (SELECT a.candidate FROM attempts a WHERE (a.batch_id, a.id) = (j.batch_id, j.attempt_id)),
			          j.previous_outcome, j.feedback, b.generation_limit`, job.JobID, worker, float64(leaseSeconds)).Scan(
			&job.BatchID, &job.Worker, &job.Generation, &job.TaskID, &job.AttemptID, &job.AttemptNumber,
			&job.Kind, &job.TaskJSON, &job.Candidate, &job.PreviousOutcome, &job.Feedback, &job.GenerationLimit)
		if errors.Is(err, pgx.ErrNoRows) {
			return nil
		}
		if err != nil {
			return err
		}
		work = &job
		return nil
	})
	if err != nil {
		return nil, err
	}
	return work, nil
}

func (s *Store) Heartbeat(ctx context.Context, lease Lease) error {
	return s.withJob(ctx, lease, "", func(ctx context.Context, tx pgx.Tx, batch *Snapshot, job leasedJob) error {
		if !job.current(lease) {
			return ErrStaleLease
		}
		_, err := tx.Exec(ctx, "UPDATE jobs SET lease_until = clock_timestamp() + make_interval(secs => $2) WHERE id = $1",
			lease.JobID, float64(leaseSeconds))
		return err
	})
}

func (s *Store) BeginInference(ctx context.Context, lease Lease) (*PreparedRequest, error) {
	var grant *PreparedRequest
	err := s.withJob(ctx, lease, "inference.dispatch", func(ctx context.Context, tx pgx.Tx, batch *Snapshot, job leasedJob) error {
		span := trace.SpanFromContext(ctx)
		span.SetAttributes(attribute.Bool("thinkscale.dispatch.granted", false))
		if !job.current(lease) {
			return ErrStaleLease
		}
		if job.kind != "inference" || batch.State != "open" || !job.activeAttempt {
			return ErrConflict
		}
		var request json.RawMessage
		var reservedInput int64
		err := tx.QueryRow(ctx, `
			UPDATE attempts SET dispatch_worker = $3, dispatch_generation = $4
			WHERE batch_id = $1 AND id = $2 AND dispatch_worker IS NULL AND accounting_state = 'reserved'
			RETURNING request, input_tokens`, batch.ID, job.attemptID, lease.Worker, lease.Generation).Scan(&request, &reservedInput)
		if errors.Is(err, pgx.ErrNoRows) {
			// A replay of the RPC never returns a grant, even to the same worker.
			return nil
		}
		if err != nil {
			return err
		}
		var prepared PreparedRequest
		if err := json.Unmarshal(request, &prepared); err != nil {
			return err
		}
		if prepared.Model != batch.Model || int64(prepared.GenerationLimit) != batch.GenerationLimit ||
			len(prepared.TokenIDs) == 0 || int64(len(prepared.TokenIDs)) != reservedInput {
			return errors.New("stored request does not match the batch")
		}
		if err := appendEvent(ctx, tx, batch.ID, job.attemptID, "dispatch_granted", int64(len(prepared.TokenIDs))+batch.GenerationLimit); err != nil {
			return err
		}
		span.SetAttributes(attribute.Bool("thinkscale.dispatch.granted", true),
			attribute.Int64("thinkscale.token.bound", reservedInput+batch.GenerationLimit))
		grant = &prepared
		return nil
	})
	if err != nil {
		return nil, err
	}
	return grant, nil
}

type leasedJob struct {
	kind, taskID, state string
	attemptID, worker   *string
	number, generation  int64
	leaseValid          bool
	activeAttempt       bool
}

func (j leasedJob) ownedBy(lease Lease) bool {
	return j.worker != nil && *j.worker == lease.Worker && j.generation == lease.Generation
}

func (j leasedJob) current(lease Lease) bool {
	return j.state == "leased" && j.leaseValid && j.ownedBy(lease)
}

func (s *Store) withJob(ctx context.Context, lease Lease, operation string, action func(context.Context, pgx.Tx, *Snapshot, leasedJob) error) error {
	if lease.JobID <= 0 || lease.Generation <= 0 || !validKey(lease.Worker) {
		return ErrInvalid
	}
	var span trace.Span
	err := pgx.BeginTxFunc(ctx, s.db, pgx.TxOptions{IsoLevel: pgx.ReadCommitted}, func(tx pgx.Tx) error {
		// Lease consumers lock the batch before the job. Claim transactions lock only jobs.
		var batchID string
		if err := tx.QueryRow(ctx, "SELECT batch_id FROM jobs WHERE id = $1", lease.JobID).Scan(&batchID); err != nil {
			return notFound(err, "job")
		}
		batch, err := lockBatch(ctx, tx, batchID)
		if err != nil {
			return err
		}
		var job leasedJob
		err = tx.QueryRow(ctx, `
			SELECT j.kind, j.task_id, j.attempt_id, j.state, j.worker_id, j.attempt_number, j.lease_generation,
			       COALESCE(j.lease_until > clock_timestamp(), false),
			       COALESCE(t.state = 'active' AND t.current_attempt_id = j.attempt_id, false)
			FROM jobs j JOIN tasks t ON (t.batch_id, t.id) = (j.batch_id, j.task_id)
			WHERE j.id = $1 FOR UPDATE OF j`,
			lease.JobID).Scan(&job.kind, &job.taskID, &job.attemptID, &job.state, &job.worker, &job.number,
			&job.generation, &job.leaseValid, &job.activeAttempt)
		if err != nil {
			return err
		}
		workCtx := ctx
		if operation != "" {
			attrs := []attribute.KeyValue{
				attribute.String("thinkscale.task.id", job.taskID),
				attribute.Int64("thinkscale.job.id", lease.JobID),
				attribute.String("thinkscale.worker.id", lease.Worker),
			}
			if job.attemptID != nil {
				attrs = append(attrs, attribute.String("thinkscale.attempt.id", *job.attemptID))
			}
			workCtx, span = observe.Start(observe.BatchContext(ctx, batch.traceParent, batch.traceState), operation, batch.ID, attrs...)
		}
		return action(workCtx, tx, &batch, job)
	})
	observe.Finish(span, err)
	return err
}

func queueJob(ctx context.Context, tx pgx.Tx, batchID, taskID string, attemptID *string, kind string, number int64, outcome, feedback string) error {
	_, err := tx.Exec(ctx, `
		INSERT INTO jobs (batch_id, task_id, attempt_id, kind, attempt_number, previous_outcome, feedback)
		VALUES ($1, $2, $3, $4, $5, $6, $7)`, batchID, taskID, attemptID, kind, number, outcome, feedback)
	return err
}
