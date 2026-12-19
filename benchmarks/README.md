# Held-out scheduler benchmark

From the repository root with Python 3.12, reproduce the scheduler study without a running inference backend.

```sh
python3.12 -m benchmarks.check --output runs/heldout-replay
```

The checker runs four policies against four held-out MATH-500 batches of 24 problems at three shared token caps. It verifies SHA-256 hashes of the 48-run summary and event log. Use a new output directory for each run.

The bundle comes from the pinned [MATH-500 dataset](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be) and [4-bit Qwen2.5-Math-1.5B-Instruct checkpoint](https://huggingface.co/mlx-community/Qwen2.5-Math-1.5B-Instruct-4bit/tree/ab004e134e47042c3db99d1721371626b520ac73) used by the native MLX collector. The slim traces retain problem identifiers, recorded outcomes, token charges, and timings. `heldout/scheduler.json` contains the frozen success and cost coefficients, and `heldout/training-evaluation.json` records the grouped validation results from 144 separate development problems. The event log matches the original study byte for byte. The summary records the hash of the bundled trace manifest.

The learned model scored 0.171 Brier and 127.1 generated-token mean absolute error on development validation, compared with 0.178 and 128.0 for the heuristic. At the primary held-out cap, all four policies solved 61 of 96 problems. Round-robin solved 70 at the largest cap and remains the default. The replay reproduces scheduling and accounting results from recorded attempts. The live demo exercises the runtime separately.

## Compare per-attempt generation limits on MLX

The budgeted MLX prototype uses the same one-slot workload and token cap for two policies. Fixed 768 grants up to 768 generated tokens for every admitted task. The adaptive policy grants 512 tokens for MATH-500 levels 1–3 and prefers 768 for levels 4–5, with a 512-token fallback when the larger reservation would exceed the remaining budget. The dataset supplies the difficulty level at dispatch. Both policies reserve exact input tokens plus the selected limit and charge measured input and output tokens on settlement. Each problem can receive one attempt per policy.

With the [native MLX setup](../docs/guide.md#run-live-inference-on-apple-silicon) dependencies and assets installed, provide the Phase 2 plan and both Phase 6 expansion plans from trace collection. The experiment freezes a new 24-problem cohort that excludes all problems listed in those plans and the calibration cohort. Pick a new output directory for each run.

```sh
HF_HUB_OFFLINE=1 caffeinate -i .venv/bin/python -m experiments.adaptive_limits \
  --frozen-plan runs/phase2/plan.json \
  --expansion-plan runs/phase6/plan.json \
  --expansion-plan runs/phase6/plan-more.json \
  --output runs/mlx-adaptive-budget
```

`summary.json` records verified solves, charged tokens, and budget-blocked tasks for each policy. The per-policy JSONL files record reservations and settlements, and `manifest.json` records the cohort and evaluation settings.

### Train and evaluate a generation-limit predictor

`experiments.limit_training_data` builds first-attempt labels from prior development and evaluation traces. It replays earlier verified attempts at 512 tokens when their 768-token runs reached the shorter limit and a matched receipt is missing. A positive label means the problem verified at 768 and failed to verify at 512.

Install the pinned `phase6/requirements.txt` dependencies to fit the predictor. It uses difficulty, subject, the prepared prompt token count, and counts of numeric and LaTeX features. The decision threshold targets 90% recall on scores from leave-one-batch-out development validation. The fitted weights and threshold are frozen before the live comparison.

```sh
mkdir -p runs/mlx-limit-predictor
HF_HUB_OFFLINE=1 caffeinate -i .venv/bin/python -m experiments.limit_training_data \
  --development-collection runs/phase2/collection \
  --development-collection runs/phase6/collection \
  --development-collection runs/phase6/collection-more \
  --pilot runs/mlx-attempt-limits/raw --previous runs/mlx-adaptive-budget \
  --output runs/mlx-limit-predictor/training-labels.jsonl
HF_HUB_OFFLINE=1 .venv/bin/python -m experiments.limit_predictor train \
  --labels runs/mlx-limit-predictor/training-labels.jsonl \
  --output runs/mlx-limit-predictor/predictor.json
HF_HUB_OFFLINE=1 caffeinate -i .venv/bin/python -m experiments.limit_predictor evaluate \
  --predictor runs/mlx-limit-predictor/predictor.json \
  --previous-manifest runs/mlx-adaptive-budget/manifest.json \
  --frozen-plan runs/phase2/plan.json \
  --expansion-plan runs/phase6/plan.json --expansion-plan runs/phase6/plan-more.json \
  --output runs/mlx-limit-predictor/evaluation
```

The evaluation excludes the training IDs and the entire previous evaluation cohort, then compares the learned policy with fixed 768 under the previous batch cap. Reservation events record the predictor score, preferred limit, and the limit actually granted.

## Kubernetes load and recovery benchmark

Build and deploy the fixture stack using the [kind instructions](../docs/guide.md#deploy-and-observe-on-kind). Use that cluster’s kubeconfig in both commands. The example uses `.go-cache/load-test/kubeconfig`. The fault run uses a disposable cluster and force-deletes a live worker and the coordinator during separate batches.

```sh
caffeinate -i .venv/bin/python -m phase8.load sweep \
  --kubeconfig .go-cache/load-test/kubeconfig --output runs/kubernetes-load/sweep
caffeinate -i .venv/bin/python -m phase8.load faults \
  --kubeconfig .go-cache/load-test/kubeconfig --output runs/kubernetes-load/faults
```

The sweep warms each worker count and then runs three 500-task batches at 1, 2, 4, and 8 worker replicas. Each batch uses round-robin with a fixed 768-token generation limit and a shared 132,000-token cap. The deterministic fixture returns 100 input and 150 generated tokens for the test problem. This measures orchestration throughput on the configured cluster.

Throughput is verified tasks divided by the time between the ledger’s batch creation and completion events. The main p95 starts at batch creation and ends at each task’s first dispatch grant. The summary also measures reservation-to-grant p95 to show how much wait occurs after admission. The fault runs use four workers. They check lease expiry, safe retry, duplicate late receipt settlement, and preservation of a live reservation and dispatch grant after coordinator restart. Each run saves the original ledger events and token balances.

In the local kind sweep, moving lease claims from the batch row to individual job rows raised eight-worker median throughput from 21.65 to 74.97 verified tasks per second and reduced p95 enqueue-to-dispatch latency from 22.52 to 6.32 seconds. Four workers had the highest median at 82.46 tasks per second. Each median comes from three 500-task runs with the deterministic fixture. All 8,000 tasks in the post-fix sweep and fault drills verified within their shared caps.
