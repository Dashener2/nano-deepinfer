# BENCH-002C：有效 Chunked Prefill 对照

## 首份有效结果

受控负载：固定 synthetic token IDs，已有 decode 请求（8 prompt token、30 output token），第 2 个逻辑轮同时注入两个 96-token prompt；capacity=512、max_num_seqs=3、token_budget=128、FP32、greedy、EOS disabled、单张 Ascend 910C（逻辑 `npu:1`）。

- 开启分块：`longB` 实际被切成 31 + 65 token，`partial_prefill_rounds=[2]`，`partial_chunk_sizes=[31]`。
- 关闭分块：同一 `longB` 等待一轮后整段 96 token 执行，没有 partial prefill，也不被拒绝。
- 三次重复均输出一致、`clean=True`、`lengths_ok=True`；宽松预算 512 的 on/off 负对照没有 partial prefill。

| 配置 | longA TTFT ms（中位） | longB TTFT ms（中位） | 既有 Decode p95 / max ITL ms | Token tok/s | Forward 次数 | Mixed rounds |
|---|---:|---:|---:|---:|---:|---:|
| 开启分块 | 355.7 | 560.6 | 145.1 / 355.7 | 28.32 | 30 | 2 |
| 关闭分块 | 267.6 | 546.5 | 182.2 / 278.9 | 28.67 | 30 | 2 |

结论：这次对照证明分块真实发生；在该小型可控负载上，分块没有改善新请求 TTFT，反而让既有 Decode 的最大 ITL 从约 279ms 增至 356ms，因此保留为负结果，不把分块写成吞吐优化。

## 逐轮轨迹

- 开启：round 2 同时执行 `decode 1 + longA 96 + longB 31`（其中 `longB` 为 partial），round 3 执行 `longB 65` 剩余部分。
- 关闭：round 2 只执行 `decode 1 + longA 96`，`longB` 保持在等待队列；round 3 才执行 `longB 96`。

原始报告：[smoke-budget128.json](results/2026-12-17/smoke-budget128.json)。
