package ledger

import (
	"context"
	"fmt"

	"github.com/jackc/pgx/v5"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
)

func (s *Store) ReportUsage(ctx context.Context, lease Lease, inputTokens, generatedTokens uint32, contractViolation bool) error {
	input, generated := int64(inputTokens), int64(generatedTokens)
	var accountingFault bool
	err := s.withJob(ctx, lease, "usage.settlement", func(ctx context.Context, tx pgx.Tx, batch *Snapshot, job leasedJob) error {
		span := trace.SpanFromContext(ctx)
		span.SetAttributes(attribute.Int64("thinkscale.token.reported", input+generated))
		if job.kind != "inference" {
			return ErrConflict
		}
		var authorized bool
		err := tx.QueryRow(ctx, `
			SELECT COALESCE(dispatch_worker = $3 AND dispatch_generation = $4, false)
			FROM attempts WHERE batch_id = $1 AND id = $2`,
			batch.ID, job.attemptID, lease.Worker, lease.Generation).Scan(&authorized)
		if err != nil {
			return err
		}
		if !authorized {
			return ErrStaleLease
		}
		// The committed dispatch identity authorizes usage even after its work lease expires.
		attempt, err := scanAttempt(tx.QueryRow(ctx, "SELECT "+attemptFields+" FROM attempts WHERE batch_id = $1 AND id = $2",
			batch.ID, job.attemptID))
		if err != nil {
			return err
		}
		if attempt.BackendInputTokens != nil {
			if *attempt.BackendInputTokens != input || *attempt.BackendGeneratedTokens != generated {
				return fmt.Errorf("%w: incompatible terminal usage report", ErrConflict)
			}
			accountingFault = attempt.AccountingFault
			span.SetAttributes(attribute.Bool("thinkscale.usage.duplicate", true))
			return nil
		}
		accountingFault = contractViolation || input != attempt.InputTokens || generated > attempt.GenerationLimit
		span.SetAttributes(attribute.Bool("thinkscale.usage.accounting_fault", accountingFault))
		if _, err := tx.Exec(ctx, `
			UPDATE attempts SET backend_input_tokens = $3, backend_generated_tokens = $4, accounting_fault = $5
			WHERE batch_id = $1 AND id = $2`, batch.ID, attempt.ID, input, generated, accountingFault); err != nil {
			return err
		}
		usage := input + generated
		if accountingFault {
			if _, err := tx.Exec(ctx, "UPDATE batches SET state = 'blocked' WHERE id = $1", batch.ID); err != nil {
				return err
			}
			return appendEvent(ctx, tx, batch.ID, &attempt.ID, "backend_usage_violation", usage)
		}
		if err := settleLocked(ctx, tx, batch, &attempt, Settlement{State: Confirmed, UsageTokens: &usage}); err != nil {
			return err
		}
		return advanceManaged(ctx, tx, batch)
	})
	if err == nil && accountingFault {
		return ErrBackendUsage
	}
	return err
}
