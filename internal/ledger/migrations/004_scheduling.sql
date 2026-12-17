ALTER TABLE batches
    ADD COLUMN inference_slots bigint NOT NULL DEFAULT 0 CHECK (inference_slots BETWEEN 0 AND 4294967295),
    ADD COLUMN policy_version text NOT NULL DEFAULT '',
    ADD COLUMN scheduler_artifact jsonb;

ALTER TABLE jobs ADD COLUMN prepared_at timestamptz;
ALTER TABLE events ADD COLUMN details jsonb;
