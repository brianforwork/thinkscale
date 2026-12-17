ALTER TABLE batches ADD COLUMN backend text NOT NULL DEFAULT 'mlx' CHECK (backend IN ('mlx', 'vllm'));
CREATE INDEX batches_open_route ON batches (workload, model, backend, id) WHERE state = 'open' AND workload <> '';
