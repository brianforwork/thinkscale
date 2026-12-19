# thinkscale

[![CI on main](https://github.com/brianforwork/thinkscale/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/brianforwork/thinkscale/actions/workflows/ci.yml?query=branch%3Amain)

**thinkscale runs AI tasks across multiple workers under one shared token budget.** It picks which tasks to try, checks the answers, and retries when the budget allows. The token ledger keeps the budget consistent through worker crashes.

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

A lock on the batch’s token ledger made queued jobs look unavailable. Moving lease claims to individual job rows let workers claim jobs while budget updates held the batch lock.

| Worker pods | Verified tasks/s before | Verified tasks/s after | p95 time to dispatch before | p95 time to dispatch after |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 49.93 | 55.20 | 9.54 s | 8.69 s |
| 2 | 27.39 | 66.46 | 17.81 s | 6.57 s |
| 4 | 30.08 | **82.46** | 16.09 s | **5.83 s** |
| 8 | 21.65 | 74.97 | 22.52 s | 6.32 s |

At eight workers, throughput rose **3.46×** and p95 dispatch latency fell **72%**. Each row shows medians from three 500-task batches on local kind with a deterministic inference fixture. Dispatch latency includes queue time. All **8,000 tasks** in the post-fix load and recovery runs verified under a **132,000-token cap per batch**. [Benchmark method and reproduction steps](benchmarks/README.md#kubernetes-load-and-recovery-benchmark)

## Quickstart

![Worker-crash demo showing 400 tokens available after lease expiry and 750 after the late receipt is counted once](docs/media/worker-crash.gif)

*Animated from a verified demo run with the 45-second lease shown in compressed time.*

The worker crashes with **400 tokens** available. The late receipt brings the balance to **750**, and sending the receipt again leaves it at **750**. A replacement worker then verifies another task.

[Run the demo locally](docs/guide.md#quickstart) · [Deploy on Kubernetes](docs/guide.md#deploy-and-observe-on-kind) · [Benchmarks](benchmarks/README.md)
