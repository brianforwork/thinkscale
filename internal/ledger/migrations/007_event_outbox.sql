CREATE TABLE event_outbox (
    sequence bigint PRIMARY KEY REFERENCES events (id),
    event_id uuid NOT NULL DEFAULT gen_random_uuid() UNIQUE,
    payload jsonb NOT NULL,
    published_at timestamptz
);

CREATE INDEX event_outbox_pending ON event_outbox (sequence) WHERE published_at IS NULL;

CREATE TABLE trace_records (
    event_id uuid PRIMARY KEY,
    sequence bigint NOT NULL,
    batch_id text NOT NULL,
    envelope jsonb NOT NULL
);

CREATE INDEX trace_records_batch ON trace_records (batch_id, sequence, event_id);

CREATE FUNCTION event_trace_payload(e events, historical boolean)
RETURNS jsonb LANGUAGE sql STABLE AS $$
    SELECT jsonb_strip_nulls(jsonb_build_object(
        'sequence', e.id, 'batch_id', e.batch_id, 'attempt_id', e.attempt_id,
        'event', e.kind, 'event_tokens', e.tokens, 'created_at', e.created_at, 'details', e.details,
        'policy', b.policy, 'policy_version', NULLIF(b.policy_version, ''),
        'backend', b.backend, 'model', NULLIF(b.model, ''), 'token_cap', b.token_cap,
        'trace_id', NULLIF(split_part(b.trace_parent, '-', 2), ''),
        'task_id', a.task_id, 'attempt_number', j.attempt_number,
        'prepared_input_tokens', a.input_tokens, 'generation_limit', a.generation_limit,
        'reservation_bound', a.token_bound,
        'outcome', CASE WHEN NOT historical THEN a.outcome END,
        'backend_input_tokens', CASE WHEN NOT historical THEN a.backend_input_tokens END,
        'backend_generated_tokens', CASE WHEN NOT historical THEN a.backend_generated_tokens END,
        'historical_backfill', CASE WHEN historical THEN true END
    ))
    FROM batches b
    LEFT JOIN attempts a ON (a.batch_id, a.id) = (e.batch_id, e.attempt_id)
    LEFT JOIN jobs j ON (j.batch_id, j.attempt_id) = (a.batch_id, a.id) AND j.kind = 'inference'
    WHERE b.id = e.batch_id
$$;

INSERT INTO event_outbox (sequence, payload)
    SELECT e.id, event_trace_payload(e, true) FROM events e;

CREATE FUNCTION enqueue_event_outbox() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO event_outbox (sequence, payload) VALUES (NEW.id, event_trace_payload(NEW, false));
    RETURN NEW;
END;
$$;

CREATE TRIGGER events_outbox AFTER INSERT ON events
    FOR EACH ROW EXECUTE FUNCTION enqueue_event_outbox();
