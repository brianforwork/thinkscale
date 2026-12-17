package ledger

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"time"

	"github.com/jackc/pgx/v5"
	"thinkscale/internal/observe"
	"thinkscale/internal/scheduler"
)

func (s *Store) CompleteWork(ctx context.Context, lease Lease, completion Completion) error {
	payload, err := json.Marshal(completion)
	if err != nil {
		return err
	}
	operation := "work.prepare"
	if completion.Verdict != nil {
		operation = "work.verify"
	} else if completion.Candidate != nil {
		operation = "work.candidate"
	}
	return s.withJob(ctx, lease, operation, func(ctx context.Context, tx pgx.Tx, batch *Snapshot, job leasedJob) error {
		if job.state == "finished" && job.ownedBy(lease) {
			var same bool
			if err := tx.QueryRow(ctx, "SELECT completion = $2::jsonb FROM jobs WHERE id = $1", lease.JobID, payload).Scan(&same); err != nil {
				return err
			}
			if same {
				return nil
			}
			return ErrConflict
		}
		if !job.current(lease) || (job.kind != "prepare" && !job.activeAttempt) {
			return ErrStaleLease
		}
		var inputCount *int64
		switch job.kind {
		case "prepare":
			request := completion.Prepared
			if request == nil || request.Model != batch.Model || int64(request.GenerationLimit) != batch.GenerationLimit ||
				len(request.TokenIDs) == 0 || completion.Candidate != nil || completion.Verdict != nil {
				return fmt.Errorf("%w: invalid prepared request", ErrInvalid)
			}
			count := int64(len(request.TokenIDs))
			inputCount = &count
		case "inference":
			if completion.Candidate == nil || completion.Prepared != nil || completion.Verdict != nil {
				return ErrInvalid
			}
			tag, err := tx.Exec(ctx, `
				UPDATE attempts SET candidate = $3 WHERE batch_id = $1 AND id = $2 AND candidate IS NULL
				  AND accounting_state = 'confirmed' AND dispatch_worker = $4 AND dispatch_generation = $5`,
				batch.ID, job.attemptID, completion.Candidate, lease.Worker, lease.Generation)
			if err != nil {
				return err
			}
			if tag.RowsAffected() == 0 {
				return fmt.Errorf("%w: candidate requires a settled dispatch from this lease", ErrConflict)
			}
			if err := queueJob(ctx, tx, batch.ID, job.taskID, job.attemptID, "verify", job.number, "", ""); err != nil {
				return err
			}
			if err := appendEvent(ctx, tx, batch.ID, job.attemptID, "candidate_stored", 0); err != nil {
				return err
			}
		case "verify":
			if completion.Verdict == nil || completion.Prepared != nil || completion.Candidate != nil {
				return ErrInvalid
			}
			if err := finishVerification(ctx, tx, *batch, job, *completion.Verdict); err != nil {
				return err
			}
		}
		if _, err := tx.Exec(ctx, `
			UPDATE jobs SET state = 'finished', completion = $2, prepared_input_tokens = $3,
				prepared_at = CASE WHEN $3::bigint IS NULL THEN NULL ELSE clock_timestamp() END
			WHERE id = $1`,
			lease.JobID, payload, inputCount); err != nil {
			return err
		}
		return advanceManaged(ctx, tx, batch)
	})
}

func finishVerification(ctx context.Context, tx pgx.Tx, batch Snapshot, job leasedJob, verdict Verdict) error {
	var state string
	switch verdict.Outcome {
	case "pass":
		state = "verified"
	case "incorrect", "unparseable":
		state = "failed"
		if job.number < batch.MaxAttempts && batch.State == "open" {
			state = "ready"
			if err := queueJob(ctx, tx, batch.ID, job.taskID, nil, "prepare", job.number+1, verdict.Outcome, verdict.Feedback); err != nil {
				return err
			}
		}
	case "verifier_error":
		state = "failed"
	default:
		return fmt.Errorf("%w: invalid verifier outcome", ErrInvalid)
	}
	if _, err := tx.Exec(ctx, "UPDATE attempts SET outcome = $3, feedback = $4 WHERE batch_id = $1 AND id = $2",
		batch.ID, job.attemptID, verdict.Outcome, verdict.Feedback); err != nil {
		return err
	}
	if _, err := tx.Exec(ctx, "UPDATE tasks SET state = $3, outcome = $4, current_attempt_id = NULL WHERE batch_id = $1 AND id = $2",
		batch.ID, job.taskID, state, verdict.Outcome); err != nil {
		return err
	}
	return appendEvent(ctx, tx, batch.ID, job.attemptID, "attempt_verified", 0)
}

type preparedJob struct {
	ID            int64           `db:"id"`
	TaskID        string          `db:"task_id"`
	AttemptNumber int64           `db:"attempt_number"`
	Request       json.RawMessage `db:"request"`
	InputTokens   int64           `db:"prepared_input_tokens"`
	Previous      string          `db:"previous_outcome"`
	PreparedAt    time.Time       `db:"prepared_at"`
}

func advanceManaged(ctx context.Context, tx pgx.Tx, batch *Snapshot) error {
	if batch.State != "open" {
		return nil
	}
	defer observe.ObserveScheduler(time.Now())
	slots := batch.InferenceSlots
	if slots > 0 {
		var initialPending bool
		var occupied int64
		err := tx.QueryRow(ctx, `
			SELECT count(*) FILTER (WHERE j.kind = 'inference' AND a.accounting_state = 'reserved'),
			       COALESCE(bool_or(j.kind = 'prepare' AND j.attempt_number = 1), false)
			FROM jobs j LEFT JOIN attempts a ON (a.batch_id, a.id) = (j.batch_id, j.attempt_id)
			WHERE j.batch_id = $1 AND j.state IN ('queued', 'leased')`, batch.ID).Scan(&occupied, &initialPending)
		if err != nil {
			return err
		}
		if initialPending || occupied >= slots {
			return nil
		}
		slots -= occupied
	}
	jobs, err := readRows(ctx, tx, `
		SELECT j.id, j.task_id, j.attempt_number, j.completion -> 'prepared' AS request,
		       j.prepared_input_tokens, j.previous_outcome, COALESCE(j.prepared_at, 'epoch'::timestamptz) AS prepared_at
		FROM jobs j JOIN tasks t ON (t.batch_id, t.id) = (j.batch_id, j.task_id)
		WHERE j.batch_id = $1 AND j.kind = 'prepare' AND j.state = 'finished' AND j.attempt_id IS NULL
		  AND t.state = 'ready'
		ORDER BY j.attempt_number, j.id`, batch.ID, pgx.RowToStructByName[preparedJob])
	if err != nil {
		return err
	}
	decisions := make(map[int64]scheduler.Decision)
	if batch.Scheduler != nil {
		for _, job := range jobs {
			decisions[job.ID] = batch.Scheduler.Rank(batch.Policy, job.AttemptNumber, job.InputTokens, job.Previous)
		}
		sort.SliceStable(jobs, func(i, j int) bool {
			first, second := jobs[i], jobs[j]
			left, right := decisions[first.ID].Score, decisions[second.ID].Score
			if left != right {
				return left > right
			}
			if !first.PreparedAt.Equal(second.PreparedAt) {
				return first.PreparedAt.Before(second.PreparedAt)
			}
			return first.TaskID < second.TaskID
		})
	}
	if batch.InferenceSlots == 0 {
		slots = int64(len(jobs))
	}
	if batch.InferenceSlots > 0 && len(jobs) > 0 {
		highestBound := jobs[0].InputTokens + batch.GenerationLimit
		if highestBound > batch.AvailableTokens {
			if err := appendEvent(ctx, tx, batch.ID, nil, "admission_blocked", highestBound); err != nil {
				return err
			}
		}
	}
	for _, job := range jobs {
		if slots == 0 {
			break
		}
		if job.InputTokens+batch.GenerationLimit > batch.AvailableTokens {
			continue
		}
		spec := Reservation{ID: fmt.Sprintf("job-%d", job.ID), TaskID: job.TaskID, Request: job.Request,
			InputTokens: job.InputTokens, GenerationLimit: batch.GenerationLimit}
		if _, err := reserveLocked(ctx, tx, batch, spec, job.AttemptNumber); err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, "UPDATE jobs SET attempt_id = $2 WHERE id = $1", job.ID, spec.ID); err != nil {
			return err
		}
		slots--
		if decision, ranked := decisions[job.ID]; ranked {
			details := struct {
				Policy  string `json:"policy"`
				Version string `json:"policy_version"`
				scheduler.Decision
			}{batch.Policy, batch.PolicyVersion, decision}
			if _, err := tx.Exec(ctx, `INSERT INTO events (batch_id, attempt_id, kind, tokens, details)
				VALUES ($1, $2, 'attempt_ranked', $3, $4)`,
				batch.ID, spec.ID, job.InputTokens+batch.GenerationLimit, details); err != nil {
				return err
			}
		}
	}

	var pending bool
	err = tx.QueryRow(ctx, `
		SELECT EXISTS (SELECT 1 FROM tasks WHERE batch_id = $1 AND state = 'active')
		OR EXISTS (SELECT 1 FROM jobs WHERE batch_id = $1 AND kind = 'prepare' AND state IN ('queued','leased'))`,
		batch.ID).Scan(&pending)
	if err != nil || pending {
		return err
	}
	// All remaining ready tasks have prepared requests that cannot fit the settled balance.
	if _, err := tx.Exec(ctx, "UPDATE tasks SET state = 'failed', outcome = 'budget_exhausted' WHERE batch_id = $1 AND state = 'ready'",
		batch.ID); err != nil {
		return err
	}
	if _, err := tx.Exec(ctx, "UPDATE batches SET state = 'complete' WHERE id = $1", batch.ID); err != nil {
		return err
	}
	return appendEvent(ctx, tx, batch.ID, nil, "batch_completed", batch.ConfirmedTokens+batch.ConservativeTokens)
}
