# Nano-DeepInfer

[简体中文](README.md) · **English**

**LLM inference and performance analysis on Ascend 910C** · Python 3.10+ · PyTorch · CANN · [Apache-2.0](LICENSE)

[Quick start](#quick-start) · [Expert parallelism](#expert-parallelism) · [Scheduling](#how-much-prefill-fits-in-a-step) · [Profiling](#from-request-to-device-kernel) · [Experiments](docs/new_job/README.md) · [Dense validation](docs/new_job/final_validation/final_report.md) · [Origins](#origins)

Nano-DeepInfer runs pretrained dense and mixture-of-experts models on Ascend NPUs. The engine follows [DeepInfer](https://github.com/deepseek-ai/DeepInfer)'s execution model. A shared scheduler and model runner handle request admission, KV state, prefill and decode.

| Workload | Result | Comparison |
| --- | --- | --- |
| Qwen1.5-MoE-A2.7B · BF16 | **2.05–2.43×** output throughput across five short workloads | Optimized vs original two-NPU expert parallelism (EP). All 25 pairs produced identical sequences. |
| Qwen3.5-0.8B · FP32 | **64.9% higher steady decode throughput** at concurrency 3. P95 inter-token latency fell from 76.99 to 46.71 ms. | Per-request vs batched GatedDeltaNet on one NPU. Batched decode stayed below 50 ms p95 in all five trials. |

## Expert parallelism

![Original and optimized two-NPU throughput for five workloads. A separate single-NPU comparison shows gains for mixed and prefill-heavy batches.](docs/assets/nano-moe.svg)

On a batch of four 64-token prompts generating eight tokens each, median throughput rose from **13.93 to 33.90 output tokens/s**. The two versions alternated on the same NPUs with fixed expert placement. After two warm-up pairs, the optimized path won all five measured pairs in each workload. Each ratio is the median of within-pair ratios. The [raw runs](docs/new_job/moe_eplb/qwen15/round10/moe050/overall.json) and [trial summary](docs/new_job/moe_eplb/qwen15/round10/moe050/summary.csv) separate free generation from forced replay.

**What changed inside each layer?** The router selects four of 60 experts. Each rank owns 30 experts per layer, its own requests and KV cache, and a copy of attention and the shared expert. [HCCL All-to-All](minideepinfer/models/qwen2_moe.py) dispatches tokens and returns expert outputs. Sharding cuts [BF16 weight storage](docs/new_job/moe_eplb/qwen15/EP_REPORT.md) from 28.63 GB to 16.17 GB per NPU (**43.5% less**). Together the NPUs hold 32.35 GB.

1. **Route on the NPU.** Look up expert destinations on device and pack tokens in stable order.
2. **Group once.** Sort by source rank and expert, then slice contiguous rows. In the [four-step trace](docs/new_job/moe_eplb/qwen15/round10/moe050/events.csv), the two ranks recorded 2,983 → 0 calls to `aten::nonzero` and 8,048 → 1,694 to `aten::item`. These are API counts.
3. **Batch the projections.** Use [grouped matrix multiplication](docs/new_job/moe_eplb/qwen15/round10/moe048/README.md) for gate, up and down projections on validated shapes. Other shapes fall back to per-expert execution.

**When does EP beat one NPU?** In a [separate comparison](docs/new_job/moe_eplb/qwen15/round10/moe050/reference-corrected.json), optimized EP led by 12.9% on mixed-length prompts and 21.1% on prefill-heavy input. One NPU was faster in the other three cases. Across the uniform and decode-heavy batches, three requests diverged when batch shapes changed. Preserving the [source batch shape](docs/new_job/moe_eplb/qwen15/round09/moe043/README.md) restored agreement. Both models shared device 0 during this comparison, which limits peak-memory comparisons.

[Final validation and reproduction](docs/new_job/moe_eplb/qwen15/round10/README.md) · [Per-stage timings](docs/new_job/moe_eplb/qwen15/round10/moe050/stages.svg) · [Replica policies](docs/new_job/moe_eplb/qwen15/round10/moe050/policies.json)

## Qwen3.5-0.8B results

![Latency, throughput and memory across scheduling, batching, KV formats and model precision](docs/assets/nano-performance.svg)

**With three concurrent requests, steady decode rose from 39.13 to 64.51 tokens/s.** [GatedDeltaNet](minideepinfer/models/qwen3_5.py) stacks independent convolution histories and recurrent states, updates them in a batch and writes each state back to its request. The optional path requires one token per request and warm states throughout the batch. Cold states and longer chunks use the reference path.

Each request had 8 input and 65 output tokens. The three-request rate counts 192 tokens between first and last delivery. Decode and mixed runs report five-trial medians. Percentage changes use the median of paired changes. The separate cache and precision tests use three runs each.

| Experiment | Observation | Trade-off and scope |
| --- | --- | --- |
| [Batched GDN](docs/new_job/chunked_prefill/bench-002h/summary.json) | Steady decode throughput rose by **0.86%, 32.19% and 64.89%** at concurrency 1, 2 and 3. | Excludes prefill. At concurrency 3, the median paired reduction in p95 ITL was 39.40%. |
| [INT8 KV cache](docs/new_job/public_benchmarks/bench-004b/README.md) | Per-head quantization reduced total cache storage by **53.5%**, from 68.02 to 31.64 MiB, at 2,048 input tokens. | One request, FP32 compute, forced continuation. Peak process allocation fell only 1.14%. Decode fell from 30.07 to 28.27 tokens/s. |
| [Synchronous batching](docs/new_job/profiling_optimization/prof-002/README.md) | With 64 input and 65 output tokens per request, increasing the batch from 1 to 3 raised aggregate steady decode from 29.82 to 52.50 tokens/s. | Per-request p95 inter-token latency rose from 33.68 to 57.62 ms. |
| [Model precision](docs/new_job/profiling_optimization/prof-004/README.md) | BF16 and FP16 each reduced peak process allocation by about 48.5% for one request with 128 input and 65 output tokens. | First-series FP32, BF16 and FP16 decode rates were 30.96, 26.58 and 25.81 tokens/s. Each dtype ran in its own process without interleaving. |

## How much prefill fits in a step?

**FIFO remains the default.** [BENCH-002H](docs/new_job/chunked_prefill/bench-002h/) starts with one resident request (8 in, 40 out) and adds two requests (96 in, 8 out each) at steps 2, 12 and 22. Each step allows 128 tokens and up to three requests. G0 runs GDN per request and G1 enables batching. FIFO can chunk prompts to fill the remaining budget. OFF disables chunking. Deadline uses recent delivery times and measured step costs to size each prompt chunk.

| Configuration | Resident p95 ITL | Total tokens/s | Median arrival TTFT | Arrivals meeting both targets |
| --- | ---: | ---: | ---: | ---: |
| G0 · FIFO | 532.03 ms | 18.65 | 0.69 s | 30/30 |
| G1 · FIFO | 531.23 ms | 21.38 | 0.69 s | 30/30 |
| G1 · OFF | 420.57 ms | 21.59 | 0.62 s | 30/30 |
| G1 · cap16 | 133.81 ms | 16.92 | 1.50 s | 25/30 |
| G1 · Deadline | **49.88 ms** | 13.64 | 3.81 s | **0/30** |

Each trial uses 39 resident intervals for p95. Throughput includes the time to drain all 88 outputs. The 30 arrivals across five trials must each meet both targets for a hit, time to first token (TTFT) ≤ 2 s and end-to-end latency ≤ 10 s.

**Who waits longer?** Against G0 FIFO, G1 Deadline cut resident p95 by 90.61% and total throughput by 26.82% in paired comparisons. Only three of five trials met the 50 ms resident target. Just 32 of 576 incoming prompt tokens were processed before the resident finished (median). Both intervals above 50 ms in each trial coincided with cold GDN fallback at steps 2 and 6. No new request met both targets, so goodput was zero. Wall-clock and stress tests covered G0 only.

[Step traces](docs/new_job/chunked_prefill/bench-002h/formal.jsonl.gz) · [Seven scenarios](docs/new_job/chunked_prefill/bench-002h/summary.json) · [Run protocol](docs/GPT_suggestions/01_chunked_prefill/2026-12-22_09.md) · [Earlier cap64 study](docs/new_job/chunked_prefill/bench-002c/README.md)

### Replay with Azure arrival traces

The [Azure experiments](docs/new_job/public_benchmarks/2026-12-17_bench002b_analysis.md) use recorded arrival times and lengths from Code and Conversation, with seeded synthetic token IDs. The primary windows filter prompts to at most 192 tokens and outputs to at most 32. Three repeats across 84 configurations produced 32,256 request instances, including repeated replays.

In the high-load Code window, round robin required 909 forward calls versus FIFO's 872. Throughput fell from 24.20 to 21.92 tokens/s with a budget of 16, concurrency 3 and 512 slots. Neither policy encountered KV admission stalls. At a budget of 32, round robin overtook FIFO, but both fell short of FIFO at 16.

[Per-configuration CSV](docs/new_job/public_benchmarks/results/2026-12-16/bench002b/summary.csv) · [Budget vs p95 ITL](docs/new_job/public_benchmarks/results/2026-12-16/bench002b/budget-p95-itl.svg) · [Admission waits](docs/new_job/public_benchmarks/results/2026-12-16/bench002b/admission-wait.svg)

## From request to device kernel

![Request lifecycle, two-rank HCCL dispatch and return, separate benchmark and profiling runs](docs/assets/nano-architecture.svg)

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

### Single-device MoE generation

Use the original Base checkpoint with its eight local safetensors shards. See the [two-rank commands](docs/new_job/moe_eplb/qwen15/EP_REPORT.md) for HCCL validation.

```bash
python -B -m minideepinfer.generate --model /path/to/Qwen1.5-MoE-A2.7B \
  --device npu:0 --dtype bfloat16 --raw --prompt 'The capital of France is' \
  --max-new-tokens 16
```

The original EP path remains the default. For the optimized configuration, set these variables for both ranks before the [two-rank run](docs/new_job/moe_eplb/qwen15/EP_REPORT.md). Use a fresh output directory to preserve the archive. The [paired benchmarks](benchmarks/qwen15_final10.py) select their own flags.

```bash
export QWEN15_EP_VECTOR=1
export QWEN15_EP_SEGMENTS=1
export QWEN15_EP_GMM=1
```

### Offline checks

[CPU regression](docs/GPT_suggestions/01_chunked_prefill/bench-002h-cpu/README.md) ran 410 tests with two optional skips and no failures or errors. The verifier replays 198 records including warmups and checks the archived summary without an NPU.

Run from the root of a full clone. Generating the overview figures requires only the Python standard library. Precision checks also verify source hashes against historical Git commits.

```bash
python -B -m benchmarks.verify_002h --revision 0d5e3aefc1dafb62aa50499574355c26bd43b95e
python scripts/render_nano_overview.py
python -m unittest tests.test_prof_precision_report
```

[Chunk traces](docs/new_job/chunked_prefill/bench-002c/) · [Operator hotspots](docs/new_job/profiling_optimization/prof-003/top-ops.svg) · [BF16 divergence](docs/new_job/profiling_optimization/prof-004/results/2026-12-17/divergence.json)

## More experiments

- [LongBench v1 subset](docs/new_job/public_benchmarks/bench-004/BENCH-004-report.md) covers 80 English and Chinese retrieval and QA samples across three cache formats. CPU quality results include truncation and evidence loss. Device performance is reported separately.
- [Prefill/decode disaggregation](docs/new_job/pd_disaggregation/PROCESS_1P1D.md) transfers KV and recurrent state through host memory. The tests cover process handoff, cancellation and capacity rejection. [Early MoE experiments](docs/new_job/moe_eplb/README.md) use synthetic routing to study placement.

## Origins

Nano-DeepInfer started from [mini-deepinfer at f6d8acc](https://github.com/AkiYangDev/mini-deepinfer/tree/f6d8acc) and retains its `minideepinfer` package name, core engine, model execution and teaching materials. The extensions here focus on scheduling, reproducible benchmarks, Ascend profiling, quantization and distributed inference experiments. See the [development record](docs/new_job/README.md) and [DeepInfer source map](docs/SOURCE_MAP.md).

[Learning path](docs/LEARNING_PATH.md) · [Earlier English guide](https://github.com/Dashener2/nano-deepinfer/blob/7619be7/README.en.md) · [Third-party references](docs/REFERENCES.md) · [License](LICENSE)
