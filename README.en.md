# Nano-DeepInfer

[简体中文](README.md) · **English**

**LLM inference and performance analysis on Ascend 910C** · Python 3.10+ · PyTorch · CANN · [Apache-2.0](LICENSE)

[Quick start](#quick-start) · [Scheduling](#how-much-prefill-fits-in-a-step) · [Profiling](#from-request-to-device-kernel) · [Experiments](docs/new_job/README.md) · [Final validation](docs/new_job/final_validation/final_report.md) · [Origins](#origins)

When long prompts arrive during generation, how much work should the engine admit before delivering the next token? Nano-DeepInfer explores that question with Qwen3.5-0.8B weights, a scheduler based on [DeepInfer](https://github.com/deepseek-ai/DeepInfer)'s execution model, reproducible trace replay and separate CPU/NPU profiling runs.

## Results

![Latency, throughput and memory across scheduling, batching, KV formats and model precision](docs/assets/nano-performance.svg)

Each panel is a separate experiment. Bars start at zero and scale to each column's maximum. Batch scaling uses medians of five runs. The other panels use three.

| Experiment | Observation | Trade-off and scope |
| --- | --- | --- |
| [Chunked Prefill](docs/new_job/chunked_prefill/bench-002c/README.md) | Capping prefill at 64 tokens per step cut the resident request's p95 inter-token latency by **41.5%**, from 345.0 to 201.8 ms. | Synthetic mixed load. Total output fell from 27.80 to 27.03 tokens/s and new requests waited longer for their first token. |
| [INT8 KV cache](docs/new_job/public_benchmarks/bench-004b/README.md) | Per-head quantization reduced total cache storage by **53.5%**, from 68.02 to 31.64 MiB, at 2,048 input tokens. | One request, FP32 compute, forced continuation. Peak process allocation fell only 1.14%. Decode fell from 30.07 to 28.27 tokens/s. |
| [Synchronous batching](docs/new_job/profiling_optimization/prof-002/README.md) | With 64 input and 65 output tokens per request, increasing the batch from 1 to 3 raised aggregate steady decode from 29.82 to 52.50 tokens/s. | Per-request p95 inter-token latency rose from 33.68 to 57.62 ms. |
| [Model precision](docs/new_job/profiling_optimization/prof-004/README.md) | BF16 and FP16 each reduced peak process allocation by about 48.5% for one request with 128 input and 65 output tokens. | First-series FP32, BF16 and FP16 decode rates were 30.96, 26.58 and 25.81 tokens/s. Each dtype ran in its own process without interleaving. |

## How much prefill fits in a step?

Two 96-token prompts arrive while one request is decoding. The step has a budget of 128 tokens. The [per-step records](docs/new_job/chunked_prefill/bench-002c/results/2026-12-17/formal-groups3-candidate.json) show how each policy spends that budget.

| Policy | Decode | Prompt A | Prompt B | Resident p95 ITL |
| --- | ---: | ---: | ---: | ---: |
| Whole prompts | 1 | 96 | waits | 274.4 ms |
| Chunked, fill remaining budget | 1 | 96 | 31 | 345.0 ms |
| Chunked, cap prefill at 64 | 1 | 64 | waits | 201.8 ms |

Inter-token latency (ITL) measures the time between deliveries. The p95 column covers the resident request's full generation. Capping prefill reduced stalls but raised time to first token (TTFT) for the first A request from 347.4 to 393.5 ms. The cap is optional and applies to FIFO with chunking enabled.

### Replay with Azure arrival traces

The [Azure experiments](docs/new_job/public_benchmarks/2026-12-17_bench002b_analysis.md) use recorded arrival times and lengths from Code and Conversation, with seeded synthetic token IDs. The primary windows filter prompts to at most 192 tokens and outputs to at most 32. Three repeats across 84 configurations produced 32,256 request instances, including repeated replays.

In the high-load Code window, round robin required 909 forward calls versus FIFO's 872. Throughput fell from 24.20 to 21.92 tokens/s with a budget of 16, concurrency 3 and 512 slots. Neither policy encountered KV admission stalls. At a budget of 32, round robin overtook FIFO, but both fell short of FIFO at 16.

[Per-configuration CSV](docs/new_job/public_benchmarks/results/2026-12-16/bench002b/summary.csv) · [Budget vs p95 ITL](docs/new_job/public_benchmarks/results/2026-12-16/bench002b/budget-p95-itl.svg) · [Admission waits](docs/new_job/public_benchmarks/results/2026-12-16/bench002b/admission-wait.svg)

## From request to device kernel

![The scheduler plans a batch, the runner generates tokens, and unfinished requests return to the scheduler. Benchmark and profiling runs are separate.](docs/assets/nano-architecture.svg)

- The [scheduler](minideepinfer/batch_engine.py) records admission decisions so that a full cache can be distinguished from a request actually waiting for KV space, concurrency or budget.
- [Replay](minideepinfer/benchmark_arrivals_time.py) and [metrics](benchmarks/metrics.py) track scheduled arrivals, deliveries and final status. SLO goodput counts successful completions meeting both latency thresholds per second.
- In the [device trace](docs/new_job/profiling_optimization/prof-003/README.md), MatMul, Mul and ReduceSum accounted for 31.75%, 24.22% and 10.46% of cumulative device task time. Full tracing added about 53% to elapsed time in the short run, so performance runs disable profiling. Readback differences fell within run-to-run variation. The longest device gaps still need correlation with host events.

## Quick start

### CPU demo

Python 3.10+ is sufficient. The demo uses arithmetic to exercise request termination and slot recovery.

```bash
git clone https://github.com/Dashener2/nano-deepinfer.git
cd nano-deepinfer
python -m minideepinfer
```

Look for `Free slots: 8/8`. See the [engine](minideepinfer/engine.py), [batching guide](docs/BATCHING.md) and [request walkthrough](docs/WALKTHROUGH.md).

### Ascend replay

Use a Linux environment with compatible CANN, torch_npu, PyTorch and Transformers versions. Follow the [device setup notes](docs/new_job/ascend_baseline/README.md), set the local weights path and confirm the logical device number. This command runs four policies on one frozen window.

```bash
export MODEL_DIR=/path/to/Qwen3.5-0.8B
export OMP_NUM_THREADS=1
python -B -m benchmarks.public_bench --model "$MODEL_DIR" \
  --workload docs/new_job/public_benchmarks/results/2026-12-16/workloads/azure-code-high-128.json \
  --dataset code --load high --device npu:0 --repeats 3 \
  --capacity 512 --max-num-seqs 3 --token-budget 16 \
  --output outputs/code-high.json
```

Steady decode spans the first to last token delivery. Replay also includes arrivals, queueing and drain time. Both measurements describe offline engine behavior. HTTP latency requires a separate serving benchmark.

### Offline checks

Run from the root of a full clone. Generating the two overview figures requires only the Python standard library. Precision checks also verify source hashes against historical Git commits.

```bash
python scripts/render_nano_overview.py
python -m unittest tests.test_prof_precision_report
```

[Chunk traces](docs/new_job/chunked_prefill/bench-002c/) · [Operator hotspots](docs/new_job/profiling_optimization/prof-003/top-ops.svg) · [BF16 divergence](docs/new_job/profiling_optimization/prof-004/results/2026-12-17/divergence.json)

## More experiments

- [LongBench v1 subset](docs/new_job/public_benchmarks/bench-004/BENCH-004-report.md) covers 80 English and Chinese retrieval and QA samples across three cache formats. CPU quality results include truncation and evidence loss. Device performance is reported separately.
- [Prefill/decode disaggregation](docs/new_job/pd_disaggregation/README.md) covers process handoff, cancellation and admission rejection. [MoE and EPLB](docs/new_job/moe_eplb/README.md) use synthetic routing and HCCL communication experiments without a full large-scale MoE checkpoint.

## Origins

Nano-DeepInfer started from [mini-deepinfer at f6d8acc](https://github.com/AkiYangDev/mini-deepinfer/tree/f6d8acc) and retains its `minideepinfer` package name, core engine, model execution and teaching materials. The extensions here focus on scheduling, reproducible benchmarks, Ascend profiling, quantization and distributed inference experiments. See the [development record](docs/new_job/README.md) and [DeepInfer source map](docs/SOURCE_MAP.md).

[Learning path](docs/LEARNING_PATH.md) · [Earlier English guide](https://github.com/Dashener2/nano-deepinfer/blob/7619be7/README.en.md) · [Third-party references](docs/REFERENCES.md) · [License](LICENSE)
