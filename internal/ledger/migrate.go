package ledger

import (
	"context"
	"embed"
	"fmt"

	"github.com/jackc/pgx/v5"
)

//go:embed migrations/*.sql
var migrations embed.FS

func (s *Store) Migrate(ctx context.Context) error {
	files, err := migrations.ReadDir("migrations")
	if err != nil {
		return err
	}
	return pgx.BeginTxFunc(ctx, s.db, pgx.TxOptions{IsoLevel: pgx.ReadCommitted}, func(tx pgx.Tx) error {
		// Serialize startup migrations across coordinator processes.
		if _, err := tx.Exec(ctx, "SELECT pg_advisory_xact_lock(219784861743189)"); err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, "CREATE TABLE IF NOT EXISTS thinkscale_migrations (name text PRIMARY KEY)"); err != nil {
			return err
		}
		for _, file := range files {
			var applied bool
			if err := tx.QueryRow(ctx, "SELECT EXISTS (SELECT 1 FROM thinkscale_migrations WHERE name = $1)", file.Name()).Scan(&applied); err != nil {
				return err
			}
			if applied {
				continue
			}
			script, err := migrations.ReadFile("migrations/" + file.Name())
			if err != nil {
				return err
			}
			if _, err := tx.Exec(ctx, string(script)); err != nil {
				return fmt.Errorf("apply %s: %w", file.Name(), err)
			}
			if _, err := tx.Exec(ctx, "INSERT INTO thinkscale_migrations (name) VALUES ($1)", file.Name()); err != nil {
				return err
			}
		}
		return nil
	})
}
