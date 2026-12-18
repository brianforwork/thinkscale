# Architecture and failure model

thinkscale runs independently verifiable tasks against one token cap per batch. The Python SDK submits work over HTTP. Go coordinators share authoritative state in PostgreSQL and lease work to Python workers over gRPC. Workers prepare exact prompt token counts, run inference through MLX or vLLM, and verify candidates with Math-Verify. The worker route includes the workload, model revision, and backend.

## Scheduling and accounting

1. Workers prepare eligible tasks and report exact input lengths before admission.
2. The scheduler chooses among compatible prepared tasks. The learned policy predicts pass probability and expected token cost from dispatch-time features and ranks by their ratio. Round-robin, cheapest-first, and the hand-written heuristic are available for comparison.
3. In one transaction, the coordinator locks the batch, reserves `input tokens + maximum generated tokens`, and records the job and audit event. A worker needs a persisted, fenced dispatch grant to start generation.
4. Confirmed usage reconciles the reservation. A candidate can be stored before verification so a replacement worker can verify it without regenerating it.

Claiming work locks the selected job row and records its lease. Workers can claim other jobs while a reservation or settlement holds the batch row. Lease consumers acquire the batch lock before the job lock and check the lease generation while both are held. The batch lock serializes token changes across coordinators.

The ledger maintains `available + reserved + confirmed + conservative = cap`, with nonnegative balances. Admission cannot spend a token held in any of the latter three buckets. Subject to a trusted worker, exact input tokenization, and a backend that honors the generation bound, this also bounds actual inference tokens across concurrent workers and process crashes. The ledger quarantines a batch on a backend accounting fault or overrun. A backend that ignores the grant limit can already have consumed extra tokens before detection.

## Recovery

| Failure | Persisted behavior |
| --- | --- |
| Coordinator dies after a commit or replies late | Another coordinator reads the same committed state. Redelivery of the same grant or receipt preserves its accounting effect. |
| Worker loses its lease before a dispatch grant | Its reservation is reclaimed and the work can be reassigned. |
| Worker loses its lease after a dispatch grant | The maximum charge becomes conservative spend. Available budget stays held until a valid receipt confirms a lower charge. |
| Expired worker returns a candidate | The stale result is fenced out. A valid late usage receipt can reconcile the original grant once, including when the receipt itself is retried. |
| PostgreSQL becomes unavailable | The coordinator cannot issue new durable grants while the database is unavailable. An already granted attempt is still bounded by its reservation. |
| Kafka becomes unavailable or the relay dies after acknowledgement | Committed events remain in the PostgreSQL outbox until the relay advances. Delivery is at least once. The trace sink records each event UUID once before committing its consumer offset. |

The Docker and kind setup supplies PostgreSQL, a coordinator, and workers. OpenTelemetry carries execution traces and Prometheus scrapes the ledger and scheduler metrics. PostgreSQL durability and backup policy are deployment responsibilities. The local services use trusted endpoints and bind to loopback in the quickstart.
