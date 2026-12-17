package ledger

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"

	"thinkscale/internal/observe"
	"thinkscale/internal/scheduler"
)

const batchFields = "id, policy, state, token_cap, reserved_tokens, confirmed_tokens, conservative_tokens, workload, model, generation_limit, max_attempts, inference_slots, policy_version, scheduler_artifact, trace_parent, trace_state, backend"
const attemptFields = "id, task_id, request, input_tokens, generation_limit, token_bound, accounting_state, usage_tokens, candidate, outcome, backend_input_tokens, backend_generated_tokens, accounting_fault"

type Store struct {
	db            *pgxpool.Pool
	ranker        *scheduler.Artifact
	rankerVersion string
}

func Open(ctx context.Context, connectionString, schedulerPath string) (*Store, error) {
	ranker, version, err := scheduler.Load(schedulerPath)
	if err != nil {
		return nil, fmt.Errorf("load scheduler artifact: %w", err)
	}
	db, err := pgxpool.New(ctx, connectionString)
	if err != nil {
		return nil, err
	}
	if err := db.Ping(ctx); err != nil {
		db.Close()
		return nil, err
	}
	return &Store{db: db, ranker: ranker, rankerVersion: version}, nil
}

func (s *Store) Close() {
	s.db.Close()
}

func (s *Store) Ping(ctx context.Context) error { return s.db.Ping(ctx) }

func (s *Store) CreateBatch(ctx context.Context, spec BatchSpec) (err error) {
	if !validKey(spec.ID) || !validKey(spec.Policy) || spec.TokenCap <= 0 || len(spec.Tasks) == 0 {
		return fmt.Errorf("%w: batch ID, policy, positive cap, and tasks are required", ErrInvalid)
	}
	if spec.Workload == "" {
		if spec.Model != "" || spec.Backend != "" || spec.GenerationLimit != 0 || spec.MaxAttempts != 0 || spec.InferenceSlots != 0 {
			return fmt.Errorf("%w: worker settings require a workload", ErrInvalid)
		}
	} else if !validKey(spec.Workload) || !validKey(spec.Model) || spec.GenerationLimit <= 0 ||
		spec.GenerationLimit > math.MaxUint32 || spec.MaxAttempts <= 0 || spec.MaxAttempts > math.MaxUint32 {
		return fmt.Errorf("%w: a managed batch needs a workload, model, generation limit, and attempt limit", ErrInvalid)
	}
	spec.Backend = inferenceBackend(spec.Backend)
	if spec.Backend == "" {
		return fmt.Errorf("%w: unknown inference backend", ErrInvalid)
	}
	ranked := spec.Workload != "" && spec.Policy != scheduler.RoundRobin
	if spec.InferenceSlots < 0 || spec.InferenceSlots > math.MaxUint32 || (ranked && !scheduler.Known(spec.Policy)) {
		return fmt.Errorf("%w: unknown scheduling policy or invalid inference slot count", ErrInvalid)
	}
	if ranked && spec.InferenceSlots == 0 {
		spec.InferenceSlots = 1
	}
	inputs := make(map[string]json.RawMessage, len(spec.Tasks))
	for _, task := range spec.Tasks {
		if _, duplicate := inputs[task.ID]; duplicate || !validKey(task.ID) || !json.Valid(task.Input) {
			return fmt.Errorf("%w: task IDs must be unique and each task needs JSON input", ErrInvalid)
		}
		inputs[task.ID] = task.Input
	}
	encodedInputs, err := json.Marshal(inputs)
	if err != nil {
		return err
	}
	ctx, span := observe.Start(ctx, "batch.admission", spec.ID, attribute.Int64("thinkscale.token.cap", spec.TokenCap))
	defer func() { observe.Finish(span, err) }()
	traceParent, traceState := observe.Carrier(ctx)
	return pgx.BeginTxFunc(ctx, s.db, pgx.TxOptions{IsoLevel: pgx.ReadCommitted}, func(tx pgx.Tx) error {
		var artifact *scheduler.Artifact
		var version string
		if ranked {
			artifact, version = s.ranker, s.rankerVersion
		}
		tag, err := tx.Exec(ctx,
			`INSERT INTO batches (id, policy, token_cap, workload, model, generation_limit, max_attempts,
			                      inference_slots, policy_version, scheduler_artifact, trace_parent, trace_state, backend)
			 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13) ON CONFLICT DO NOTHING`,
			spec.ID, spec.Policy, spec.TokenCap, spec.Workload, spec.Model, spec.GenerationLimit, spec.MaxAttempts,
			spec.InferenceSlots, version, artifact, traceParent, traceState, spec.Backend)
		if err != nil {
			return err
		}
		if tag.RowsAffected() == 0 {
			var matches bool
			err := tx.QueryRow(ctx, `
				SELECT token_cap = $2 AND policy = $3 AND workload = $5 AND model = $6
					AND generation_limit = $7 AND max_attempts = $8 AND inference_slots = $9 AND backend = $10
					AND (SELECT jsonb_object_agg(id, input) FROM tasks WHERE batch_id = $1) = $4::jsonb
				FROM batches WHERE id = $1`, spec.ID, spec.TokenCap, spec.Policy, encodedInputs,
				spec.Workload, spec.Model, spec.GenerationLimit, spec.MaxAttempts, spec.InferenceSlots, spec.Backend).Scan(&matches)
			if err != nil {
				return err
			}
			if !matches {
				return fmt.Errorf("%w: batch ID already has a different specification", ErrConflict)
			}
			return nil
		}
		if ranked && !artifact.Supports(spec.Workload, spec.Model, spec.GenerationLimit, spec.MaxAttempts) {
			return fmt.Errorf("%w: no compatible scheduler artifact is configured for this batch", ErrInvalid)
		}
		for _, task := range spec.Tasks {
			if _, err := tx.Exec(ctx, "INSERT INTO tasks (batch_id, id, input) VALUES ($1, $2, $3)", spec.ID, task.ID, task.Input); err != nil {
				return err
			}
			if spec.Workload != "" {
				if err := queueJob(ctx, tx, spec.ID, task.ID, nil, "prepare", 1, "", ""); err != nil {
					return err
				}
			}
		}
		return appendEvent(ctx, tx, spec.ID, nil, "batch_created", spec.TokenCap)
	})
}

func (s *Store) Reserve(ctx context.Context, batchID string, spec Reservation) (Attempt, error) {
	if err := validateReservation(batchID, spec); err != nil {
		return Attempt{}, err
	}
	var result Attempt
	err := pgx.BeginTxFunc(ctx, s.db, pgx.TxOptions{IsoLevel: pgx.ReadCommitted}, func(tx pgx.Tx) error {
		batch, err := lockBatch(ctx, tx, batchID)
		if err != nil {
			return err
		}
		if batch.Workload != "" {
			return fmt.Errorf("%w: managed reservations use the worker protocol", ErrConflict)
		}
		existing, err := scanAttempt(tx.QueryRow(ctx,
			"SELECT "+attemptFields+" FROM attempts WHERE batch_id = $1 AND id = $2", batchID, spec.ID))
		switch {
		case err == nil:
			var sameRequest bool
			err := tx.QueryRow(ctx, "SELECT request = $3::jsonb FROM attempts WHERE batch_id = $1 AND id = $2",
				batchID, spec.ID, spec.Request).Scan(&sameRequest)
			if err != nil {
				return err
			}
			if !sameRequest || existing.TaskID != spec.TaskID || existing.InputTokens != spec.InputTokens || existing.GenerationLimit != spec.GenerationLimit {
				return fmt.Errorf("%w: attempt ID already has a different reservation", ErrConflict)
			}
			result = existing
			return nil
		case !errors.Is(err, pgx.ErrNoRows):
			return err
		}

		result, err = reserveLocked(ctx, tx, &batch, spec, 1)
		return err
	})
	if err != nil {
		return Attempt{}, err
	}
	return result, nil
}

func reserveLocked(ctx context.Context, tx pgx.Tx, batch *Snapshot, spec Reservation, number int64) (Attempt, error) {
	if batch.State != "open" {
		return Attempt{}, fmt.Errorf("%w: batch is %s", ErrConflict, batch.State)
	}
	var taskState string
	if err := tx.QueryRow(ctx, "SELECT state FROM tasks WHERE batch_id = $1 AND id = $2", batch.ID, spec.TaskID).Scan(&taskState); err != nil {
		return Attempt{}, notFound(err, "task")
	}
	if taskState != "ready" {
		return Attempt{}, fmt.Errorf("%w: task is %s", ErrConflict, taskState)
	}
	bound := spec.InputTokens + spec.GenerationLimit
	if bound > batch.AvailableTokens {
		return Attempt{}, ErrInsufficient
	}
	result, err := scanAttempt(tx.QueryRow(ctx, `
		INSERT INTO attempts (batch_id, task_id, id, request, input_tokens, generation_limit)
		VALUES ($1, $2, $3, $4, $5, $6) RETURNING `+attemptFields,
		batch.ID, spec.TaskID, spec.ID, spec.Request, spec.InputTokens, spec.GenerationLimit))
	if err != nil {
		return Attempt{}, err
	}
	batch.ReservedTokens += bound
	batch.updateAvailable()
	if err := saveBalance(ctx, tx, *batch); err != nil {
		return Attempt{}, err
	}
	if _, err := tx.Exec(ctx, "UPDATE tasks SET state = 'active', current_attempt_id = $3 WHERE batch_id = $1 AND id = $2",
		batch.ID, spec.TaskID, spec.ID); err != nil {
		return Attempt{}, err
	}
	if err := queueJob(ctx, tx, batch.ID, spec.TaskID, &spec.ID, "inference", number, "", ""); err != nil {
		return Attempt{}, err
	}
	return result, appendEvent(ctx, tx, batch.ID, &spec.ID, "attempt_reserved", bound)
}

func (s *Store) Settle(ctx context.Context, batchID, attemptID string, settlement Settlement) (Attempt, error) {
	if !validKey(batchID) || !validKey(attemptID) {
		return Attempt{}, fmt.Errorf("%w: batch and attempt IDs are required", ErrInvalid)
	}
	switch settlement.State {
	case Confirmed:
		if settlement.UsageTokens == nil || *settlement.UsageTokens < 0 {
			return Attempt{}, fmt.Errorf("%w: confirmed settlement requires nonnegative usage", ErrInvalid)
		}
	case Conservative:
		if settlement.UsageTokens != nil {
			return Attempt{}, fmt.Errorf("%w: conservative settlement uses the full reservation", ErrInvalid)
		}
	default:
		return Attempt{}, fmt.Errorf("%w: invalid settlement state", ErrInvalid)
	}

	var result Attempt
	err := pgx.BeginTxFunc(ctx, s.db, pgx.TxOptions{IsoLevel: pgx.ReadCommitted}, func(tx pgx.Tx) error {
		batch, err := lockBatch(ctx, tx, batchID)
		if err != nil {
			return err
		}
		if batch.Workload != "" {
			return fmt.Errorf("%w: managed usage uses the worker protocol", ErrConflict)
		}
		result, err = scanAttempt(tx.QueryRow(ctx,
			"SELECT "+attemptFields+" FROM attempts WHERE batch_id = $1 AND id = $2", batchID, attemptID))
		if err != nil {
			return notFound(err, "attempt")
		}
		return settleLocked(ctx, tx, &batch, &result, settlement)
	})
	if err != nil {
		return Attempt{}, err
	}
	return result, nil
}

func settleLocked(ctx context.Context, tx pgx.Tx, batch *Snapshot, result *Attempt, settlement Settlement) error {
	if settlement.UsageTokens != nil && *settlement.UsageTokens > result.TokenBound {
		return fmt.Errorf("%w: reported usage exceeds reserved bound", ErrInvalid)
	}
	if result.AccountingState == Confirmed {
		if settlement.UsageTokens != nil && *settlement.UsageTokens != *result.UsageTokens {
			return fmt.Errorf("%w: attempt already has different confirmed usage", ErrConflict)
		}
		return nil
	}
	if result.AccountingState == Conservative && settlement.State == Conservative {
		return nil
	}
	if result.AccountingState == Released {
		return ErrConflict
	}
	if result.AccountingState == Reserved {
		batch.ReservedTokens -= result.TokenBound
	} else {
		batch.ConservativeTokens -= result.TokenBound
	}
	tokens := result.TokenBound
	if settlement.State == Confirmed {
		tokens = *settlement.UsageTokens
		batch.ConfirmedTokens += tokens
	} else if settlement.State == Conservative {
		batch.ConservativeTokens += tokens
	}
	batch.updateAvailable()
	if err := saveBalance(ctx, tx, *batch); err != nil {
		return err
	}
	// Settlement affects the ledger only. Execution state has its own lifecycle.
	if _, err := tx.Exec(ctx, `
			UPDATE attempts SET accounting_state = $3, usage_tokens = $4 WHERE batch_id = $1 AND id = $2`,
		batch.ID, result.ID, settlement.State, settlement.UsageTokens); err != nil {
		return err
	}
	result.AccountingState = settlement.State
	result.UsageTokens = settlement.UsageTokens
	return appendEvent(ctx, tx, batch.ID, &result.ID, "attempt_"+settlement.State, tokens)
}

func validateReservation(batchID string, spec Reservation) error {
	request := bytes.TrimSpace(spec.Request)
	if !validKey(batchID) || !validKey(spec.ID) || !validKey(spec.TaskID) {
		return fmt.Errorf("%w: batch, task, and attempt IDs are required", ErrInvalid)
	}
	if len(request) == 0 || request[0] != '{' || !json.Valid(request) {
		return fmt.Errorf("%w: prepared request must be a JSON object", ErrInvalid)
	}
	if spec.InputTokens < 0 || spec.GenerationLimit <= 0 || spec.InputTokens > math.MaxInt64-spec.GenerationLimit {
		return fmt.Errorf("%w: invalid token bound", ErrInvalid)
	}
	return nil
}

func validKey(value string) bool {
	return strings.TrimSpace(value) != "" && !strings.ContainsRune(value, 0)
}

func inferenceBackend(value string) string {
	switch value {
	case "", "mlx":
		return "mlx"
	case "vllm":
		return "vllm"
	default:
		return ""
	}
}

func lockBatch(ctx context.Context, tx pgx.Tx, id string) (Snapshot, error) {
	// The batch row is acquired before mutating any task, attempt, job, or event.
	return scanBatch(tx.QueryRow(ctx, "SELECT "+batchFields+" FROM batches WHERE id = $1 FOR UPDATE", id))
}

func scanBatch(row pgx.Row) (Snapshot, error) {
	var batch Snapshot
	err := row.Scan(&batch.ID, &batch.Policy, &batch.State, &batch.TokenCap, &batch.ReservedTokens, &batch.ConfirmedTokens,
		&batch.ConservativeTokens, &batch.Workload, &batch.Model, &batch.GenerationLimit, &batch.MaxAttempts,
		&batch.InferenceSlots, &batch.PolicyVersion, &batch.Scheduler, &batch.traceParent, &batch.traceState, &batch.Backend)
	if batch.traceParent != "" {
		ctx := observe.BatchContext(context.Background(), batch.traceParent, batch.traceState)
		if id := trace.SpanContextFromContext(ctx).TraceID(); id.IsValid() {
			batch.TraceID = id.String()
		}
	}
	batch.updateAvailable()
	return batch, notFound(err, "batch")
}

func (s *Store) Metrics(ctx context.Context) (queued int64, reserved float64, err error) {
	err = s.db.QueryRow(ctx, `SELECT
		(SELECT count(*) FROM jobs WHERE state = 'queued'),
		(SELECT COALESCE(sum(reserved_tokens), 0)::double precision FROM batches)`).Scan(&queued, &reserved)
	return
}

func scanAttempt(row pgx.Row) (Attempt, error) {
	var attempt Attempt
	err := row.Scan(&attempt.ID, &attempt.TaskID, &attempt.Request, &attempt.InputTokens, &attempt.GenerationLimit, &attempt.TokenBound,
		&attempt.AccountingState, &attempt.UsageTokens, &attempt.Candidate, &attempt.Outcome, &attempt.BackendInputTokens,
		&attempt.BackendGeneratedTokens, &attempt.AccountingFault)
	return attempt, err
}

func saveBalance(ctx context.Context, tx pgx.Tx, batch Snapshot) error {
	_, err := tx.Exec(ctx, `
		UPDATE batches SET reserved_tokens = $2, confirmed_tokens = $3, conservative_tokens = $4 WHERE id = $1`,
		batch.ID, batch.ReservedTokens, batch.ConfirmedTokens, batch.ConservativeTokens)
	return err
}

func appendEvent(ctx context.Context, tx pgx.Tx, batchID string, attemptID *string, kind string, tokens int64) error {
	_, err := tx.Exec(ctx, "INSERT INTO events (batch_id, attempt_id, kind, tokens) VALUES ($1, $2, $3, $4)", batchID, attemptID, kind, tokens)
	return err
}

func notFound(err error, entity string) error {
	if errors.Is(err, pgx.ErrNoRows) {
		return fmt.Errorf("%w: %s", ErrNotFound, entity)
	}
	return err
}
