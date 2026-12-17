package ledger

import (
	"context"

	"github.com/jackc/pgx/v5"
)

func (s *Store) Snapshot(ctx context.Context, batchID string) (Snapshot, error) {
	var result Snapshot
	err := pgx.BeginTxFunc(ctx, s.db, pgx.TxOptions{
		IsoLevel:   pgx.RepeatableRead,
		AccessMode: pgx.ReadOnly,
	}, func(tx pgx.Tx) error {
		var err error
		result, err = scanBatch(tx.QueryRow(ctx, "SELECT "+batchFields+" FROM batches WHERE id = $1", batchID))
		if err != nil {
			return err
		}
		result.Tasks, err = readRows(ctx, tx,
			"SELECT id, input, state, current_attempt_id, outcome FROM tasks WHERE batch_id = $1 ORDER BY id",
			batchID, pgx.RowToStructByName[Task])
		if err != nil {
			return err
		}
		result.Attempts, err = readRows(ctx, tx,
			"SELECT "+attemptFields+" FROM attempts WHERE batch_id = $1 ORDER BY id",
			batchID, func(row pgx.CollectableRow) (Attempt, error) { return scanAttempt(row) })
		if err != nil {
			return err
		}
		result.Jobs, err = readRows(ctx, tx,
			"SELECT id, task_id, attempt_id, attempt_number, lease_generation, kind, state FROM jobs WHERE batch_id = $1 ORDER BY id",
			batchID, pgx.RowToStructByName[Job])
		if err != nil {
			return err
		}
		result.Events, err = readRows(ctx, tx,
			"SELECT id, attempt_id, kind, tokens, created_at, details FROM events WHERE batch_id = $1 ORDER BY id",
			batchID, pgx.RowToStructByName[Event])
		return err
	})
	if err != nil {
		return Snapshot{}, err
	}
	return result, nil
}

func readRows[T any](ctx context.Context, tx pgx.Tx, query, batchID string, scan pgx.RowToFunc[T]) ([]T, error) {
	rows, err := tx.Query(ctx, query, batchID)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, scan)
}
