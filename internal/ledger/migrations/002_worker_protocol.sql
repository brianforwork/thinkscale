ALTER TABLE batches
    DROP CONSTRAINT batches_state_check,
    ADD CHECK (state IN ('open', 'complete', 'canceled', 'blocked')),
    ADD COLUMN workload text NOT NULL DEFAULT '',
    ADD COLUMN model text NOT NULL DEFAULT '',
    ADD COLUMN generation_limit bigint NOT NULL DEFAULT 0 CHECK (generation_limit BETWEEN 0 AND 4294967295),
    ADD COLUMN max_attempts bigint NOT NULL DEFAULT 0 CHECK (max_attempts BETWEEN 0 AND 4294967295),
    ADD CHECK (
        (workload = '' AND model = '' AND generation_limit = 0 AND max_attempts = 0)
        OR (workload <> '' AND model <> '' AND generation_limit > 0 AND max_attempts > 0)
    );

ALTER TABLE tasks ADD COLUMN outcome text;

ALTER TABLE attempts
    ADD COLUMN candidate text,
    ADD COLUMN outcome text,
    ADD COLUMN feedback text NOT NULL DEFAULT '',
    ADD COLUMN dispatch_worker text,
    ADD COLUMN dispatch_generation bigint,
    ADD COLUMN backend_input_tokens bigint,
    ADD COLUMN backend_generated_tokens bigint,
    ADD COLUMN accounting_fault boolean NOT NULL DEFAULT false,
    ADD CHECK ((dispatch_worker IS NULL) = (dispatch_generation IS NULL)),
    ADD CHECK ((backend_input_tokens IS NULL) = (backend_generated_tokens IS NULL));

ALTER TABLE jobs
    ALTER COLUMN attempt_id DROP NOT NULL,
    ADD COLUMN task_id text,
    ADD COLUMN attempt_number bigint NOT NULL DEFAULT 1 CHECK (attempt_number BETWEEN 1 AND 4294967295),
    ADD COLUMN worker_id text,
    ADD COLUMN lease_generation bigint NOT NULL DEFAULT 0 CHECK (lease_generation >= 0),
    ADD COLUMN lease_until timestamptz,
    ADD COLUMN completion jsonb,
    ADD COLUMN prepared_input_tokens bigint,
    ADD COLUMN previous_outcome text NOT NULL DEFAULT '',
    ADD COLUMN feedback text NOT NULL DEFAULT '';

UPDATE jobs AS j SET task_id = a.task_id
FROM attempts AS a WHERE (a.batch_id, a.id) = (j.batch_id, j.attempt_id);

ALTER TABLE jobs
    ALTER COLUMN task_id SET NOT NULL,
    ADD FOREIGN KEY (batch_id, task_id) REFERENCES tasks (batch_id, id),
    ADD FOREIGN KEY (batch_id, task_id, attempt_id) REFERENCES attempts (batch_id, task_id, id),
    ADD UNIQUE (batch_id, task_id, attempt_number, kind),
    ADD CHECK (kind IN ('prepare', 'inference', 'verify')),
    ADD CHECK (kind = 'prepare' OR attempt_id IS NOT NULL),
    ADD CHECK (state <> 'leased' OR (worker_id IS NOT NULL AND lease_until IS NOT NULL));

CREATE INDEX jobs_claimable ON jobs (batch_id, id) WHERE state IN ('queued', 'leased');
