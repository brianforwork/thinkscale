ALTER TABLE batches
    ADD COLUMN trace_parent text NOT NULL DEFAULT '',
    ADD COLUMN trace_state text NOT NULL DEFAULT '';
