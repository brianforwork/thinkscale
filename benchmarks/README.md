# Held-out scheduler benchmark

From the repository root with Python 3.12, reproduce the scheduler study without a running inference backend.

```sh
python3.12 -m benchmarks.check --output runs/heldout-replay
```

The checker runs four policies against four held-out MATH-500 batches of 24 problems at three shared token caps. It verifies SHA-256 hashes of the 48-run summary and event log. Use a new output directory for each run.

The bundle comes from the pinned [MATH-500 dataset](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be) and [4-bit Qwen2.5-Math-1.5B-Instruct checkpoint](https://huggingface.co/mlx-community/Qwen2.5-Math-1.5B-Instruct-4bit/tree/ab004e134e47042c3db99d1721371626b520ac73) used by the native MLX collector. The slim traces retain problem identifiers, recorded outcomes, token charges, and timings. `heldout/scheduler.json` contains the frozen success and cost coefficients, and `heldout/training-evaluation.json` records the grouped validation results from 144 separate development problems. The event log matches the original study byte for byte. The summary records the hash of the bundled trace manifest.

The learned model scored 0.171 Brier and 127.1 generated-token mean absolute error on development validation, compared with 0.178 and 128.0 for the heuristic. At the primary held-out cap, all four policies solved 61 of 96 problems. Round-robin solved 70 at the largest cap and remains the default. The replay reproduces scheduling and accounting results from recorded attempts. The live demo exercises the runtime separately.
