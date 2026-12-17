package eventstream

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

const Version = 1

type Event struct {
	Version int             `json:"schema_version"`
	ID      string          `json:"event_id"`
	Data    json.RawMessage `json:"data"`
}

type Store struct {
	DB *pgxpool.Pool
}

type Publish func(ctx context.Context, batchID string, event Event) error

// RelayOne holds a relay-only lock until the broker acknowledges the oldest
// pending event. A crash after acknowledgement can redeliver the same ID.
func (s Store) RelayOne(ctx context.Context, publish Publish) (bool, error) {
	var sent bool
	err := pgx.BeginFunc(ctx, s.DB, func(tx pgx.Tx) error {
		var locked bool
		if err := tx.QueryRow(ctx, `SELECT pg_try_advisory_xact_lock(
			hashtextextended('thinkscale-outbox:' || current_schema(), 0))`).Scan(&locked); err != nil || !locked {
			return err
		}
		var sequence int64
		var batchID string
		event := Event{Version: Version}
		err := tx.QueryRow(ctx, `
			SELECT sequence, event_id::text, payload->>'batch_id', payload
			FROM event_outbox WHERE published_at IS NULL ORDER BY sequence LIMIT 1`).
			Scan(&sequence, &event.ID, &batchID, &event.Data)
		if errors.Is(err, pgx.ErrNoRows) {
			return nil
		}
		if err != nil {
			return err
		}
		if err := publish(ctx, batchID, event); err != nil {
			return fmt.Errorf("publish event %s: %w", event.ID, err)
		}
		_, err = tx.Exec(ctx, "UPDATE event_outbox SET published_at = clock_timestamp() WHERE sequence = $1", sequence)
		sent = err == nil
		return err
	})
	return sent && err == nil, err
}

// Save writes one durable trace record per event ID, before the consumer commits
// its Kafka offset. Conflicting content under the same ID is an error.
func (s Store) Save(ctx context.Context, key string, envelope []byte) error {
	var event Event
	var route struct {
		BatchID  string `json:"batch_id"`
		Sequence int64  `json:"sequence"`
	}
	if err := json.Unmarshal(envelope, &event); err != nil {
		return err
	}
	if event.Version != Version || event.ID == "" || json.Unmarshal(event.Data, &route) != nil ||
		route.BatchID == "" || route.BatchID != key || route.Sequence <= 0 {
		return errors.New("invalid execution event")
	}
	result, err := s.DB.Exec(ctx, `
		INSERT INTO trace_records (event_id, sequence, batch_id, envelope) VALUES ($1, $2, $3, $4::jsonb)
		ON CONFLICT (event_id) DO NOTHING`, event.ID, route.Sequence, route.BatchID, envelope)
	if err != nil {
		return err
	}
	if result.RowsAffected() != 0 {
		return nil
	}
	var same bool
	if err := s.DB.QueryRow(ctx, "SELECT envelope = $2::jsonb FROM trace_records WHERE event_id = $1",
		event.ID, envelope).Scan(&same); err != nil {
		return err
	}
	if !same {
		return fmt.Errorf("execution event %s was redelivered with different content", event.ID)
	}
	return nil
}

func (s Store) Export(ctx context.Context, batchID string, out io.Writer) error {
	rows, err := s.DB.Query(ctx, `
		SELECT envelope FROM trace_records WHERE ($1 = '' OR batch_id = $1) ORDER BY sequence, event_id`, batchID)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var data json.RawMessage
		if err := rows.Scan(&data); err != nil {
			return err
		}
		if _, err := out.Write(append(data, '\n')); err != nil {
			return err
		}
	}
	return rows.Err()
}
