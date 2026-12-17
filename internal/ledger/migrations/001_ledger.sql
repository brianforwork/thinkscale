CREATE TABLE batches (
    id text PRIMARY KEY,
    policy text NOT NULL,
    state text NOT NULL DEFAULT 'open' CHECK (state IN ('open', 'complete', 'canceled')),
    token_cap bigint NOT NULL CHECK (token_cap > 0),
    reserved_tokens bigint NOT NULL DEFAULT 0 CHECK (reserved_tokens >= 0),
    confirmed_tokens bigint NOT NULL DEFAULT 0 CHECK (confirmed_tokens >= 0),
    conservative_tokens bigint NOT NULL DEFAULT 0 CHECK (conservative_tokens >= 0),
    CHECK (reserved_tokens::numeric + confirmed_tokens + conservative_tokens <= token_cap)
);

CREATE TABLE tasks (
    batch_id text NOT NULL REFERENCES batches (id),
    id text NOT NULL,
    input jsonb NOT NULL,
    state text NOT NULL DEFAULT 'ready' CHECK (state IN ('ready', 'active', 'verified', 'failed', 'canceled')),
    current_attempt_id text,
    PRIMARY KEY (batch_id, id),
    CHECK ((state = 'active') = (current_attempt_id IS NOT NULL))
);

CREATE TABLE attempts (
    batch_id text NOT NULL,
    task_id text NOT NULL,
    id text NOT NULL,
    request jsonb NOT NULL CHECK (jsonb_typeof(request) = 'object'),
    input_tokens bigint NOT NULL CHECK (input_tokens >= 0),
    generation_limit bigint NOT NULL CHECK (generation_limit > 0),
    token_bound bigint GENERATED ALWAYS AS (input_tokens + generation_limit) STORED,
    accounting_state text NOT NULL DEFAULT 'reserved'
        CHECK (accounting_state IN ('reserved', 'conservative', 'confirmed')),
    usage_tokens bigint CHECK (usage_tokens >= 0 AND usage_tokens <= token_bound),
    PRIMARY KEY (batch_id, id),
    UNIQUE (batch_id, task_id, id),
    FOREIGN KEY (batch_id, task_id) REFERENCES tasks (batch_id, id),
    CHECK ((accounting_state = 'confirmed') = (usage_tokens IS NOT NULL))
);

ALTER TABLE tasks ADD FOREIGN KEY (batch_id, id, current_attempt_id)
    REFERENCES attempts (batch_id, task_id, id);

CREATE TABLE jobs (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_id text NOT NULL,
    attempt_id text NOT NULL,
    kind text NOT NULL,
    state text NOT NULL DEFAULT 'queued' CHECK (state IN ('queued', 'leased', 'finished', 'canceled')),
    UNIQUE (batch_id, attempt_id, kind),
    FOREIGN KEY (batch_id, attempt_id) REFERENCES attempts (batch_id, id)
);

CREATE TABLE events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_id text NOT NULL REFERENCES batches (id),
    attempt_id text,
    kind text NOT NULL,
    tokens bigint NOT NULL CHECK (tokens >= 0),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    FOREIGN KEY (batch_id, attempt_id) REFERENCES attempts (batch_id, id)
);
CREATE INDEX events_batch_id_id ON events (batch_id, id);
