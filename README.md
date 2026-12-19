# thinkscale

**thinkscale runs a batch of AI tasks across multiple workers under one shared token budget.** Give it a set of math problems and a token cap. It picks which problems to attempt, checks the answers, and retries when there’s budget left. If a worker crashes, the coordinator remembers which tokens were already spent or reserved so the batch can continue safely.

## Architecture

```mermaid
flowchart TD
    accTitle: thinkscale architecture with vLLM
    accDescr: The Python SDK submits batches to the Go coordinator. The coordinator reserves tokens in PostgreSQL. Kubernetes workers claim jobs over gRPC and call vLLM for inference.
    sdk["Python SDK"]

    subgraph kube [Kubernetes]
        coordinator["Go coordinator"]
        ledger[("PostgreSQL<br/>Token ledger")]
        workers["Python workers"]
        coordinator -->|Reserve and settle| ledger
        coordinator <-->|gRPC| workers
    end

    sdk -->|Submit batch| coordinator
    workers <-->|Inference and usage| vllm["vLLM"]
```

The coordinator reserves tokens before a worker can start inference. The worker calls vLLM, then reports usage and results back to the coordinator. [Architecture and failure model](docs/architecture.md)

## Kubernetes before and after

Adding workers initially made the batch slower. The claim query skipped the entire batch whenever PostgreSQL locked its budget row, so workers went idle even with jobs queued. Moving claims to individual job rows let workers claim available jobs while budget updates continued to use the batch lock.

| Worker pods | Verified tasks/s before | Verified tasks/s after | p95 time to dispatch before | p95 time to dispatch after |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 49.93 | 55.20 | 9.54 s | 8.69 s |
| 2 | 27.39 | 66.46 | 17.81 s | 6.57 s |
| 4 | 30.08 | **82.46** | 16.09 s | **5.83 s** |
| 8 | 21.65 | 74.97 | 22.52 s | 6.32 s |

At eight workers, throughput rose **3.46×** and p95 dispatch latency fell **72%**. Each row shows medians from three 500-task batches on a local kind cluster. The test used a deterministic inference fixture to measure orchestration. Dispatch latency includes time spent in the queue. All **8,000 tasks** in the post-fix load and recovery runs verified within a **132,000-token cap per batch**. [Benchmark method and reproduction steps](benchmarks/README.md#kubernetes-load-and-recovery-benchmark)

## Quickstart

![Worker-crash demo showing 400 tokens available after lease expiry and 750 after the late receipt is counted once](docs/media/worker-crash.gif)

*Animated from a verified demo run with the 45-second lease shown in compressed time.*

The quick demo runs two math tasks, then kills a worker mid-attempt to show how the token ledger recovers. In a 1,000-token batch, the available balance holds at **400** when the worker dies. The late usage receipt brings it to **750**. Sending that receipt again leaves the balance at **750**, and a replacement worker verifies another task.

Run it with Go 1.26 or later, Python 3.12, and Docker. The demo uses a fixture backend and takes about a minute after setup, including the 45-second lease expiry.

```sh
git clone https://github.com/brianforwork/thinkscale.git
cd thinkscale
python3.12 -m venv .venv
.venv/bin/python -m pip install -r deploy/worker-requirements.txt
mkdir -p .go-cache/bin
go build -o .go-cache/bin/thinkscale-coordinator ./cmd/coordinator

docker run --rm -d --name thinkscale-quickstart --publish 127.0.0.1::5432 \
  -e POSTGRES_USER=thinkscale -e POSTGRES_PASSWORD=thinkscale-local \
  -e POSTGRES_DB=thinkscale postgres:18-alpine
until docker exec thinkscale-quickstart pg_isready -h 127.0.0.1 -U thinkscale -d thinkscale; do sleep 1; done
thinkscale_pg="$(docker port thinkscale-quickstart 5432/tcp)"
export DATABASE_URL="postgres://thinkscale:thinkscale-local@$thinkscale_pg/thinkscale?sslmode=disable"

.venv/bin/python -m demo.run --output runs/release-demo
```

The demo also replays 48 held-out benchmark runs and shows the learned scheduler picking the shorter task first. Results and logs go to `runs/release-demo`. Choose a new output directory on each run. Stop the demo database with `docker stop thinkscale-quickstart` when you’re finished.

### Run live inference on Apple Silicon

To run a live Qwen batch on Apple Silicon, keep the database running and install the native MLX requirements. The first asset download needs network access.

```sh
.venv/bin/python -m pip install -r thinkscale/requirements.txt
.venv/bin/python -m calibration.assets
caffeinate -i .venv/bin/python -m demo.run --mlx --output runs/release-mlx
```

### Reproduce the benchmark or run CI checks locally

Run the replay by itself or the same Go and Python tests used in CI. The test role needs permission to create schemas. The Kafka command starts the local broker used by the acknowledgement-crash test.

```sh
python3.12 -m benchmarks.check --output runs/heldout-replay
.venv/bin/python -m pip install -r phase6/requirements.txt
docker compose -p thinkscale-quickstart -f deploy/phase9/kafka.yaml up -d
until docker compose -p thinkscale-quickstart -f deploy/phase9/kafka.yaml exec -T kafka \
  /opt/kafka/bin/kafka-topics.sh --bootstrap-server 127.0.0.1:19092 --list; do sleep 2; done
THINKSCALE_TEST_DATABASE_URL="$DATABASE_URL" THINKSCALE_TEST_KAFKA_BROKERS=127.0.0.1:19092 \
  go test -race -count=1 -v ./...
.venv/bin/python -m unittest discover -s tests -v

docker compose -p thinkscale-quickstart -f deploy/phase9/kafka.yaml down --volumes
docker stop thinkscale-quickstart
```

[Benchmark inputs and results](benchmarks/README.md) · [CI workflow](.github/workflows/ci.yml)

## Run the calibration pilot

Use Python 3.12 on an Apple Silicon Mac with Metal access. Install the pinned calibration dependencies and download the pinned public model and dataset revisions.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r calibration/requirements.txt
HF_HOME="$PWD/.calibration-cache" .venv/bin/python -m calibration.assets
```

Run the verifier, token accounting checks, and the 24-problem calibration.

```sh
HF_HOME="$PWD/.calibration-cache" HF_HUB_OFFLINE=1 \
  .venv/bin/python -m calibration.run --output runs/phase1-pilot
```

Use a new output directory for each run to preserve the previous results. The default limit is 768 generated tokens per attempt and three attempts per problem. Add `--preflight-only` to run the verifier and Metal accounting checks by themselves, or `--max-tokens N` to test a different generation limit. The selection, prompts, and seeds are deterministic. The budget meter counts prepared input token IDs and the generated tokens reported by MLX, including a sampled end-of-sequence token.

Each completed run writes `manifest.json`, `preflight.json`, `attempts.jsonl`, and `summary.json`. The summary includes retry yield, generation-limit stops, timing, and a trace-collection estimate. The runner exits with a failure status when the acceptance checks fail.

## Collect and replay Phase 2 traces

Freeze the development and held-out batches and their shared token caps using the calibration traces. Each split excludes the calibration problems. The token caps are 75%, 100%, and 150% of the calibration batch's measured first-attempt cost, rounded down to whole tokens.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m phase2.plan \
  --calibration runs/phase1-pilot --output runs/phase2/plan.json

HF_HUB_OFFLINE=1 .venv/bin/python -m phase2.collect \
  --plan runs/phase2/plan.json --output runs/phase2/collection
```

Collection uses the native MLX backend and retains up to four sequential attempts per problem. Each completed attempt is appended to its batch trace. Add `--resume` with the same plan and output directory to continue an interrupted collection.

```sh
.venv/bin/python -m phase2.replay --plan runs/phase2/plan.json \
  --collection runs/phase2/collection --output runs/phase2/replay
.venv/bin/python -m unittest discover -s tests -v
```

Replay uses one simulated inference slot. Initial prompts are ready at batch start, and retries become ready after the recorded verification and preparation delays. Both policies admit against the same hard reservation. Round-robin prefers the fewest prior attempts and then the frozen batch order. Cheapest-first uses the exact input count plus the mean generated count for that attempt number from calibration, with a pooled fallback. The results include a per-batch comparison, a hindsight upper bound, and a ledger event log. Simulated timing is useful for comparing scheduling behavior. Hardware throughput is measured during live collection.

## Run the Go coordinator

Use Go 1.26 or later and a PostgreSQL database. The following starts a local test database and the coordinator with automatic ledger migrations.

```sh
docker run --rm --detach --name thinkscale-postgres \
  --publish 127.0.0.1:5432:5432 --env POSTGRES_USER=thinkscale \
  --env POSTGRES_PASSWORD=thinkscale-test --env POSTGRES_DB=thinkscale postgres:18-alpine

export DATABASE_URL='postgres://thinkscale:thinkscale-test@127.0.0.1:5432/thinkscale?sslmode=disable'
go run ./cmd/coordinator
```

The local HTTP service listens on `127.0.0.1:8080` by default. Set `THINKSCALE_HTTP_ADDR` to use a different address. These endpoints accept prepared requests and usage reports from a trusted local caller.

```sh
curl -fsS http://127.0.0.1:8080/batches \
  --json '{"id":"demo","policy":"round_robin","token_cap":1000,"tasks":[{"id":"math","input":{"problem":"2 + 2"}}]}'

curl -fsS http://127.0.0.1:8080/batches/demo/attempts \
  --json '{"id":"first","task_id":"math","request":{"prompt":"2 + 2"},"input_tokens":100,"generation_limit":500}'

curl -fsS http://127.0.0.1:8080/batches/demo/attempts/first/settlement \
  --json '{"state":"conservative"}'

curl -fsS http://127.0.0.1:8080/batches/demo/attempts/first/settlement \
  --json '{"state":"confirmed","usage_tokens":250}'

curl -fsS http://127.0.0.1:8080/batches/demo
```

The reservation bound is input tokens plus the generation limit. One transaction locks the batch, checks its available tokens, and persists the reservation, queued job, task state, and audit event. Conservative settlement charges the full bound. A later confirmed receipt can replace that charge, and submitting that same receipt again has no additional effect. The snapshot shows all three accounting buckets and the committed jobs and events. Keep the same database when restarting the coordinator to recover that state.

Run the integration tests against a database where the test role can create and remove its own schemas.

```sh
THINKSCALE_TEST_DATABASE_URL="$DATABASE_URL" go test -race -count=1 -v ./...
```

The suite forces two coordinator processes to compete on the same locked batch, kills and restarts a coordinator with committed work, and injects an audit-event failure to check transaction rollback.

## Run a math batch through the Python SDK

Keep the coordinator and PostgreSQL running. The worker protocol listens on `127.0.0.1:50051` by default. Set `THINKSCALE_GRPC_ADDR` on the coordinator and pass `--address` to the worker to use another address. Both listeners are for trusted local clients.

```sh
.venv/bin/python -m pip install -r thinkscale/requirements.txt
HF_HOME="$PWD/.calibration-cache" HF_HUB_OFFLINE=1 \
  .venv/bin/python -m thinkscale.worker --worker-id mlx-a
```

Start another worker with a different ID to share work. Submit a batch from another terminal.

```python
from thinkscale import Client

batch = Client().submit(
    {
        "sum": {"problem": "Compute 13 + 29.", "answer": "42"},
        "product": {"problem": "Compute 7 times 8.", "answer": "56"},
    },
    token_cap=1700,
)
state = batch.wait(timeout=120)
print(state["state"], state["confirmed_tokens"], state["tasks"])
```

The worker's preparation callback builds the prompt from the problem and prior verifier outcome. Math-Verify uses the reference answer in the verification callback. The worker sends the exact token IDs it will pass to MLX. The coordinator reserves prompt tokens plus the generation limit before returning a single dispatch grant. Workers send usage independently of candidate text. The coordinator persists an accepted candidate before it queues verification, so a reclaimed verification job can reuse that candidate.

Claims expire after 45 seconds and workers request a lease renewal every 10 seconds. An expired pre-dispatch claim can be reclaimed with a new generation. Once a dispatch grant commits, that attempt cannot issue another grant, even when the worker never receives the reply. The coordinator checks for expired dispatches at startup and about once a second. It charges the full bound for an expired dispatch with unknown usage and marks the attempt `inference_lost`. A new attempt needs room for a new reservation. If usage was already confirmed, recovery leaves that charge in place.

A late terminal receipt from the original dispatch identity replaces the conservative charge with confirmed usage exactly once. The receipt changes accounting even after the batch has finished. Expired leases cannot publish results or revive completed tasks. During a PostgreSQL outage the coordinator returns an unavailable status and issues no new grants through the interrupted connection.

Call `batch.cancel_task(task_id)` to cancel a queued or active task. Repeating a successful cancellation is safe. Cancellation and a terminal verifier verdict serialize in PostgreSQL, so whichever commits first determines the task's outcome. Cancellation releases an undispatched reservation and retains the full charge for an ambiguous dispatch. An in-flight backend can still report its terminal usage.

The ledger guarantees that reserved, confirmed, and conservatively charged tokens together stay within the configured cap. The bound on actual model work depends on the backend honoring the granted prompt and generation limit. An invalid receipt records the raw counts and blocks new grants for that batch.

The Go integration suite exercises discarded grant replies across coordinator restart, lease fencing, late and repeated receipts, verifier reclaim, shared-cap admission, and backend overrun. Regenerate the bindings after changing the worker protocol.

```sh
go install google.golang.org/protobuf/cmd/protoc-gen-go@v1.36.11
go install google.golang.org/grpc/cmd/protoc-gen-go-grpc@v1.6.0
# Make the installed Go generators visible on PATH.
protoc -I . --go_out=paths=source_relative:. --go-grpc_out=paths=source_relative:. thinkscale/rpc/worker.proto
.venv/bin/python -m pip install grpcio-tools==1.86.0
.venv/bin/python -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. thinkscale/rpc/worker.proto
```

## Reproduce the crash-recovery demo

```sh
THINKSCALE_TEST_DATABASE_URL="$DATABASE_URL" \
  go test -race -count=1 -v ./cmd/coordinator -run '^TestRecoveryAfterBackendAcceptance$'
```

The demo reserves 600 tokens against a 1,000-token cap. A test backend accepts the frozen request and holds the receipt while the test kills the worker and restarts the coordinator. The test expires the lease in PostgreSQL to speed up recovery. The coordinator still shows 400 tokens available after moving the full bound to a conservative charge. The backend then returns a late receipt for 250 tokens. Submitting it twice leaves 750 tokens available, and the expired lease cannot publish a candidate. The test checks the cap after every recorded accounting transition.

## Train and check adaptive scheduling

```sh
.venv/bin/python -m pip install -r phase6/requirements.txt
HF_HUB_OFFLINE=1 .venv/bin/python -m phase6.plan \
  --frozen-plan runs/phase2/plan.json --output runs/phase6/plan.json
HF_HUB_OFFLINE=1 .venv/bin/python -m phase2.collect \
  --plan runs/phase6/plan.json --output runs/phase6/collection
.venv/bin/python -m phase6.train \
  --plan runs/phase2/plan.json --collection runs/phase2/collection \
  --expansion-plan runs/phase6/plan.json --expansion-collection runs/phase6/collection \
  --output runs/phase6/evaluation
```

The expansion excludes every calibration, development, and held-out problem from the Phase 2 plan. To collect another block, pass `--after` with each existing expansion plan in order and use a separate output path for the new plan and collection. Repeat the paired `--expansion-plan` and `--expansion-collection` arguments when training on both blocks.

Each validation fold trains on other development batches, keeping all attempts for a problem together. The classifier sees attempt number, the prepared input token count, and the previous verifier outcome. The cost regressor predicts the generated tokens under the pinned generation limit. The report includes probability calibration, generated-token error, matched-cap replay results for the two predictors independently and together, and learning curves. The training command reads only development traces.

To try learned scheduling with native workers, set `THINKSCALE_SCHEDULER_BUNDLE` to the `scheduler.json` from your training output, then start the coordinator. Submit a math batch with `policy="learned", inference_slots=1`. The coordinator stores the artifact and its SHA-256 version with the batch. It ranks eligible attempts by estimated verified solves per expected token and reserves the full prompt-plus-generation bound in PostgreSQL. A ranked admission records its probability, expected cost, and reservation. A retry after infrastructure failure uses the attempt-number estimate.

For matched live comparisons, set `inference_slots=1` on every batch and vary `policy` between `round_robin`, `cheapest_first`, `heuristic`, and `learned`. With explicit slots the coordinator prepares the initial cohort before dispatch and applies the same slot limit to each policy. The default batch policy remains `round_robin`.

## Evaluate on held-out problems

Freeze the study against the original Phase 2 plan, held-out traces, and final Phase 6 scheduler. The eight live problems come from the frozen batch order. Their shared cap is the original primary cap scaled from 24 to eight tasks.

```sh
bundle=runs/phase6/evaluation-144/scheduler.json
manifest=runs/phase7/manifest.json
.venv/bin/python -m phase7.study freeze --plan runs/phase2/plan.json \
  --bundle "$bundle" --collection runs/phase2/collection --manifest "$manifest"
.venv/bin/python -m phase7.study replay --plan runs/phase2/plan.json \
  --bundle "$bundle" --collection runs/phase2/collection --manifest "$manifest" \
  --output runs/phase7/replay
```

With `DATABASE_URL` set, build the coordinator and run the live benchmark on an Apple Silicon Mac. The benchmark warms one worker and runs the four policies serially on that worker. Idle sleep is disabled during measurement so a host sleep cannot invalidate the comparison by expiring a worker lease.

```sh
go build -o .go-cache/bin/thinkscale-coordinator ./cmd/coordinator
caffeinate -i env HF_HUB_OFFLINE=1 .venv/bin/python -m phase7.live \
  --bundle "$bundle" --manifest "$manifest" --coordinator .go-cache/bin/thinkscale-coordinator \
  --output runs/phase7/live
.venv/bin/python -m phase7.decision --manifest "$manifest" \
  --replay runs/phase7/replay/summary.json --live runs/phase7/live/summary.json \
  --output runs/phase7/decision.json
```

The replay report includes the hindsight upper bound, first-attempt coverage, and paired solve differences with descriptive 95% bootstrap intervals over four batches. The live report includes measured batch latency, first-attempt coverage, and ledger events. A blocked admission records a scheduler evaluation where the highest-ranked eligible request's full bound exceeds the available balance. The live blocking count includes repeated evaluations. Each report uses the frozen policy, cohort, and cap for that measurement.

## Deploy and observe on kind

Use Docker, kubectl, and kind v0.33.0. The stack uses a PostgreSQL StatefulSet with a local persistent volume, one Go coordinator, a Python worker deployment, Prometheus, and Jaeger. The default math backend for this deployment is a deterministic fixture with a controllable receipt. All services are cluster-local and the database credentials are for this local cluster.

```sh
mkdir -p .go-cache
kind create cluster --name thinkscale-phase8 --kubeconfig .go-cache/phase8.kubeconfig \
  --image kindest/node:v1.35.8@sha256:07b2536e30b803ed61d1677a79df6115f798ce64c80f9e22f6ed45afd09323c0
docker build -f deploy/coordinator.Dockerfile -t thinkscale-coordinator:phase8 .
docker build -f deploy/worker.Dockerfile -t thinkscale-worker:phase8 .
kind load docker-image --name thinkscale-phase8 thinkscale-coordinator:phase8 thinkscale-worker:phase8
kubectl --kubeconfig .go-cache/phase8.kubeconfig apply -k deploy/kind
kubectl --kubeconfig .go-cache/phase8.kubeconfig -n thinkscale rollout status deployment/coordinator --timeout=120s
.venv/bin/python -m phase8.demo --kubeconfig .go-cache/phase8.kubeconfig --output runs/phase8/verification
```

The demo first verifies a normal batch. Then it holds a receipt outside the worker, deletes the specific pod that sent the request, and waits for the real lease expiry. It checks the token cap from the recorded ledger events, delivers the original receipt twice, and submits another batch for the replacement pod. The coordinator saves the batch's W3C trace context with the ledger so admission, dispatch, lease expiry, verification, and settlement can be correlated after worker loss. The demo saves the fault trace, intermediate ledger states, and observed Prometheus values.

To inspect the services from the Mac, run each port-forward in a separate terminal.

```sh
kubectl --kubeconfig .go-cache/phase8.kubeconfig -n thinkscale port-forward service/jaeger 16686:16686
kubectl --kubeconfig .go-cache/phase8.kubeconfig -n thinkscale port-forward service/prometheus 9090:9090
```

Jaeger takes the trace ID from the batch snapshot or `runs/phase8/verification/summary.json`. Prometheus scrapes the coordinator's `/metrics` endpoint. `thinkscale_queue_depth` counts queued jobs, and `thinkscale_outstanding_reserved_tokens` counts reserved tokens across batches. `thinkscale_scheduler_duration_seconds` measures scheduler evaluation time including database calls. `thinkscale_recovery_delay_seconds` measures the interval from the expired lease deadline to detection for a reconciled dispatch. PostgreSQL owns the durable state. Jaeger stores this local cluster's traces in memory, and the demo exports the trace as JSON.

### Run real Qwen inference from a worker pod

The Linux worker container prepares and verifies work. Its backend bridge tokenizes and runs Qwen on the Mac through native MLX and Metal. Docker Desktop provides `host.docker.internal` to reach that bridge. Keep the bridge running in its own terminal.

```sh
umask 077
.venv/bin/python -c 'import secrets; print(secrets.token_hex(32), end="")' > .go-cache/phase8-mlx.token
THINKSCALE_BACKEND_TOKEN="$(cat .go-cache/phase8-mlx.token)" HF_HUB_OFFLINE=1 \
  caffeinate -i .venv/bin/python -m thinkscale.backend_http --port 8091
```

In another terminal, create the Secret and apply the MLX worker deployment. Use the checked-in cached-model setup before this test. The protocol sends exact token IDs and a hard output limit, and reports the resulting terminal usage to the coordinator.

```sh
kubectl --kubeconfig .go-cache/phase8.kubeconfig -n thinkscale create secret generic mlx-backend \
  --from-file=token=.go-cache/phase8-mlx.token --dry-run=client -o yaml |
  kubectl --kubeconfig .go-cache/phase8.kubeconfig apply -f -
kubectl --kubeconfig .go-cache/phase8.kubeconfig apply -f deploy/kind/metal-worker.yaml
.venv/bin/python -m phase8.demo --mlx --kubeconfig .go-cache/phase8.kubeconfig --output runs/phase8/native
```

## Select vLLM and stream execution events

Workers claim jobs by workload, model and backend. The SDK defaults to `backend="mlx"`. Submit a new batch with `backend="vllm"` to route it to the vLLM worker. The worker gets exact prompt IDs from vLLM's `/tokenize` endpoint, sends those IDs and the hard output limit to `/v1/completions`, and checks returned token IDs against the terminal usage receipt. A backend contract violation quarantines the batch. An ambiguous dispatch follows the lease and conservative accounting rules.

The reference endpoint was tested with [vLLM-Metal 0.35.0](https://github.com/vllm-project/vllm-metal/releases/tag/v0.35.0) and vLLM 0.35.0 on Apple Silicon with macOS 15.6.1. Start it with the pinned cached Qwen checkpoint and use its full model revision as the served alias. The tested process used one sequence, an eager engine, and a 2,048-token context.

```sh
phase9_model_path="$(.venv/bin/python -c 'from calibration.assets import assets; print(assets()[0])')"
phase9_model_name="$(.venv/bin/python -c 'from thinkscale.client import DEFAULT_MODEL; print(DEFAULT_MODEL)')"
HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 caffeinate -i vllm serve "$phase9_model_path" \
  --served-model-name "$phase9_model_name" --host 127.0.0.1 --port 8092 \
  --max-model-len 2048 --gpu-memory-utilization 0.45 --max-num-seqs 1 --enforce-eager --generation-config vllm
```

With the coordinator running, start a worker or use the automated verification below.

```sh
.venv/bin/python -m thinkscale.worker --backend vllm --backend-url http://127.0.0.1:8092
```

For the Docker Desktop cluster, rebuild and load the current coordinator and worker images using the kind instructions above. Roll the coordinator to apply the schema migration, then apply `deploy/kind/vllm-worker.yaml`. The pod reaches the Mac endpoint at `host.docker.internal:8092`. For an authenticated endpoint, create the `vllm-backend` Secret in the `thinkscale` namespace with a `token` key.

The ledger inserts an outbox entry in the same transaction as each execution event. The relay publishes events to one Kafka topic with the batch ID as the key. Each event has its own stable UUID. The consumer writes the execution trace to PostgreSQL before committing the Kafka offset. A relay crash after the broker acknowledgement can redeliver an event, and the trace sink stores one record per event UUID. Export produces ordered JSONL ledger events for the chosen batch. Historical events backfilled during migration retain their original event data and omit mutable verdict and usage fields.

Run the local broker and create the one execution topic.

```sh
docker compose -p thinkscale-phase9 -f deploy/phase9/kafka.yaml up -d
docker compose -p thinkscale-phase9 -f deploy/phase9/kafka.yaml exec -T kafka \
  /opt/kafka/bin/kafka-topics.sh --bootstrap-server 127.0.0.1:19092 \
  --create --if-not-exists --topic thinkscale.execution.v1 --partitions 1 --replication-factor 1
export KAFKA_BROKERS=127.0.0.1:19092
go run ./cmd/eventstream -mode relay
```

With the same `DATABASE_URL` and `KAFKA_BROKERS` in another terminal, start the consumer. Export completed records using the batch ID from the SDK or coordinator snapshot.

```sh
go run ./cmd/eventstream -mode consume
go run ./cmd/eventstream -mode export -batch "$batch_id" > execution.jsonl
```

The verification tool expects a disposable PostgreSQL database and the local broker above. It checks exact prompt IDs, one-token and four-token limits, counted EOS, and a verified vLLM batch. It then stops Kafka, completes another batch, restarts the broker, and checks that replayed ledger events match the batch and stay within its cap.

```sh
go build -o .go-cache/bin/thinkscale-coordinator ./cmd/coordinator
go build -o .go-cache/bin/thinkscale-eventstream ./cmd/eventstream
caffeinate -i .venv/bin/python -m phase9.verify --output runs/phase9/verification
THINKSCALE_TEST_DATABASE_URL="$DATABASE_URL" THINKSCALE_TEST_KAFKA_BROKERS="$KAFKA_BROKERS" \
  go test -race -count=1 -v ./...
```
