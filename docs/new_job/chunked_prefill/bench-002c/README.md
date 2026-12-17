# BENCH-002C：有效 Chunked Prefill 对照与延迟权衡

## 简历事实陈述

在 Ascend 910C 单卡上构造“常驻 Decode + 多个 96-token Prompt”可控负载，证明 Chunked Prefill 实际产生 31+65 token 分块，并量化其对 Decode ITL 与新请求 TTFT 的负面权衡，同时验证一个 prefilling token cap 候选改动的正负效应。

## 面试回答

**问题**：怎样证明 Chunked Prefill 真的发生，而不是只改了配置？**方法**：固定 synthetic token IDs 和逻辑轮注入，先让一个短请求持续 Decode，再在第 2/12/22 轮各注入两个 96-token Prompt；总预算 128、并发 3、容量 512 不变，分别比较关闭/开启/候选 cap。**数据**：开启时三个 `g*B` 都被切成 31+65，关闭时三个请求完整排队后执行且无 partial；开启的 Decode p95/max ITL 为 345.0/347.8ms，关闭为 274.4/279.7ms，候选 cap64 为 201.8/204.6ms，但候选将 `g0A/g0B` TTFT 抬到 393.5/595.4ms、Token throughput 降至 27.03tok/s，因此不采纳。**局限**：逻辑轮注入和 synthetic token 仅证明引擎调度机制，不是 HTTP 到达或生产 P99；样本数和模型规模有限。

## 方法与复现

- 模型：Qwen3.5-0.8B、FP32、greedy、EOS disabled。
- 设备：单张 Ascend 910C，逻辑 `npu:1`（容器 `npu-eval`）；CANN 9.0.0、torch_npu 2.10.0。
- 负载：短 Decode prompt 8 token、输出 40 token；三组 96-token Prompt，分别在第 2/12/22 逻辑轮同时注入；长请求输出 8 token。
- 固定条件：capacity=512、max_num_seqs=3、token_budget=128；每配置 3 次交替重复，预热后计时；关闭分块时整段 prompt 仍在预算内，不会被拒绝。
- 负对照：token_budget=512，开启/关闭均无 partial prefill。
- 所有输入是固定 seed 的 synthetic token IDs；逻辑轮注入用于机制对照，不代表真实请求到达时间。

## 正式结果（3 组注入 × 3 次交替重复）

| 模式 | partial rounds | chunk sizes | Forward | Mixed rounds | Decode p95/max ITL ms | g0A / g0B TTFT ms | Token tok/s | Budget util |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 关闭分块（baseline） | 0 | — | 40 | 6 | 274.4 / 279.7 | 270.5 / 550.2 | 27.93 | 0.130 |
| 开启分块 | 3 | 31,31,31 | 40 | 6 | 345.0 / 347.8 | 347.4 / 550.8 | 27.80 | 0.130 |
| cap=64 候选 | 6 | 64,32 ×3 | 40 | 9 | 201.8 / 204.6 | 393.5 / 595.4 | 27.03 | 0.130 |

三次重复的输出 token 与 baseline 一致；所有 trial `clean=True`、`lengths_ok=True`；关闭侧没有被拒绝，开启侧 partial 真实发生。候选 cap64 的 3 次重复范围：Token throughput 26.85～27.42tok/s；Decode p95 ITL 中位数 201.8ms。

## 逐轮并排轨迹（首组，round 2）

- 关闭：`decode 1 + g0A prefill 96`，`g0B` waiting=1；round 3 才执行 `g0B prefill 96`。
- 开启：`decode 1 + g0A prefill 96 + g0B prefill 31 (last_prompt_chunk=False)`；round 3 执行 `g0B prefill 65`。
- 候选：round 2 `decode 1 + g0A prefill 64 (partial)`；round 3 `g0A prefill 32 + g0B prefill 32 (partial)`，之后补余量。

因此开启分块确实把 `g0B` 的部分计算移入第 2 轮，但同轮的前向负担也阻塞了常驻 Decode，最大 ITL 从约 280ms 增至约 348ms；候选 cap64 以增加 partial rounds、TTFT 和吞吐代价换取 Decode 尾延迟改善，属于负总体收益，保留不采纳。

## 验证

```bash
# 可控时钟与分块机制回归
python3 -m unittest tests.test_bench_002c

# 正式实机对照（容器 npu-eval，模型路径按实际挂载）
python3 -B -m benchmarks.bench_002c --model /tmp/pd-qwen-model --device npu:1 \
  --repeats 3 --capacity 512 --max-num-seqs 3 --token-budget 128 --groups 3 \
  --candidate-cap 64 --output docs/new_job/chunked_prefill/bench-002c/results/2026-12-17/formal-groups3-candidate.json
```

原始结果：[smoke-budget128.json](results/2026-12-17/smoke-budget128.json)（首份最小有效结果）和 [formal-groups3-candidate.json](results/2026-12-17/formal-groups3-candidate.json)（正式结果）。性能图：[bench002c-latency.svg](results/2026-12-17/bench002c-latency.svg)。

局限：离线单设备、合成 token、逻辑轮注入、无 HTTP/生产 P99；只测试一个候选 cap，不外推到真实请求到达或大规模服务。


## 收尾修复：prefill_token_limit 兼容性

协调复现发现：`chunked_prefill=False`、`token_budget=128`、`prefill_token_limit=64`、96-token prompt 时，请求会提交但永远 WAITING。根因是 cap 被当成关闭分块路径的准入预算，既不允许整段 96 token，也没有显式失败。

已修复为构造期显式校验：

- `prefill_token_limit=None` 保持所有原有行为；
- cap 只允许 `chunked_prefill=True`；
- cap 目前只允许 FIFO；
- `admit_first`、`round_robin`、backfill 与 cap 组合显式拒绝；
- cap 不得超过总 token budget；
- 新增非法配置、请求生命周期和资源回收回归测试。

有效 BENCH-002C 配置仍为 chunked FIFO + cap64，P95 ITL 改善约 41.5%，同时 TTFT 和吞吐出现代价。cap64 不设置为通用默认值。
