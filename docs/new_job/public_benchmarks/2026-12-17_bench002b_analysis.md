# BENCH-002B 调度性能归因与参数敏感性报告

日期：2026-12-17；实验运行：2026-12-16～2026-12-17。基线提交：`13f6ed8`；原始报告环境提交：`aedf5ee5a00cd952a8ef656922f3092aa79b213e`。本轮只完成 BENCH-002B，未运行 BENCH-003/004/005。

## 1. 目的与环境

使用真实 Qwen3.5-0.8B 权重、FP32、greedy、EOS disabled、单张 Ascend 910C（逻辑 `npu:0`、物理设备 2，CANN 9.0.0、torch_npu 2.10.0、Python 3.11），在离线引擎回放中比较调度策略并解释退化。所有指标是离线引擎 replay，不是 HTTP 服务端延迟。

固定条件：capacity=512、max_num_seqs=3、token_budget=16、chunked_prefill=true；消融每次只改一项。每个 workload 128 请求，三次重复，正反顺序交替。

## 2. 数据和 workload

- Azure LLM Inference Trace 2024，Code/Conversation，CC-BY；原始 CSV 不提交 Git。源 SHA-256：Code `71de5c55cbc35f8f1ed0b6b7806b4cd1e9764b0058469725a6aac98023a1448f`，Conversation `a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941`。
- 原始轨迹只有时间、ContextTokens、GeneratedTokens，没有 prompt 文本；输入用固定 seed 生成 synthetic token IDs，不能冒充真实文本推理。
- 主窗口限制 context<=192、generated<=32；Code high 过滤 context 1801 条、generated 15 条，Conversation high 过滤 context 17104 条、generated 583 条，均返回 128 条，未针对策略删请求。
- workload JSON/CSV 在 [workloads](results/2026-12-16/workloads/)，修复前后与原始清单在 [before-after.csv](results/2026-12-16/bench002b/before-after.csv)、[raw-manifest.json](results/2026-12-16/bench002b/raw-manifest.json)。

## 3. 三项统计修复

### BENCH-002B-01 重复实验汇总

旧 `unified_summary` 直接取 `rows[0]`，遗漏后续重复；现在对每次重复计算请求/间隔分布，再对跨重复的同名统计量给出中位数、最小值、最大值和有效 `runs`，并保留每次 trials。旧 24 组、72 次原始数据按清单 SHA 校验，无缺失、重复、失败或输出不一致。修复前 JSON 首重复 TTFT 与修正后中位数在 20/24 组不同；首轮 Markdown 表头已用跨重复中位数，所以 24/24 总体 TTFT/p95 未变；短/长请求合并样本口径在 21/16 组变化。例 Code high FIFO：旧 JSON 16099.2 ms、旧数据修正 15689.99 ms；新实机复测 14904.8 ms 属运行波动。

### BENCH-002B-02 SLO Goodput

新口径只统计 `finish == "length"` 且 TTFT<=2000 ms、E2E<=10000 ms 的成功请求，无有效时长返回 null，并统一输出提交/完成/拒绝/取消/失败/达标数量。旧历史数据 128/128 都是成功 `length`，所以 24 组旧值未变；回归用失败、取消、拒绝、无首 token 和边界值验证新口径，断言达标数≤完成数≤提交数。

### BENCH-002B-03 KV 准入阻塞

旧 `free_slots == 0` 保留为独立 `full_rounds`；新入口通过 `decision_observer` 记录每次准入检查的 reason、required、available、free_sequences、budget 和轮号，区分 KV 不足、并发满、预算不足和永久超限。历史报告没有 admission_events，旧 `kv_blocked` 不能恢复为实际阻塞（标为不可恢复）；新数据全部 `admission_observable=true`。例如 Conversation high FIFO base：轮末满载 10 轮，实际 KV 阻塞 228 轮；Code high base FIFO：轮末满载 0，实际 KV 0，但有 450 轮并发阻塞和 349 轮预算阻塞。

## 4. 基准高载四策略（base: budget=16, concurrency=3, capacity=512）

### Code high

| 策略 | Token tok/s | SLO goodput req/s | TTFT median/p95 ms | TPOT ms | ITL p95 ms | 每请求最大 ITL p95 ms | Budget util | KV/并发/预算阻塞轮 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fifo | 24.20 | 0.358 | 14904.8/20540.8 | 70.1 | 83.3 | 84.2 | 0.797 | 0/449/349 |
| admit_first | 23.63 | 0.334 | 15694.8/21874.0 | 72.1 | 86.4 | 92.5 | 0.797 | 0/793/0 |
| round_robin | 21.92 | 0.265 | 18070.8/26755.6 | 73.9 | 84.8 | 85.8 | 0.765 | 0/832/0 |
| round_robin_backfill | 22.29 | 0.270 | 17385.1/25699.4 | 72.5 | 85.9 | 87.1 | 0.792 | 0/804/0 |

### Conversation high

| 策略 | Token tok/s | SLO goodput req/s | TTFT median/p95 ms | TPOT ms | ITL p95 ms | 每请求最大 ITL p95 ms | Budget util | KV/并发/预算阻塞轮 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fifo | 20.45 | 0.038 | 24094.5/53263.7 | 72.1 | 85.2 | 86.8 | 0.800 | 228/446/807 |
| admit_first | 20.38 | 0.038 | 24182.8/53597.1 | 73.1 | 85.3 | 86.6 | 0.800 | 627/837/0 |
| round_robin | 18.71 | 0.026 | 29365.5/62660.0 | 64.1 | 85.0 | 86.1 | 0.747 | 702/879/0 |
| round_robin_backfill | 18.86 | 0.026 | 28736.5/62113.9 | 65.1 | 85.9 | 87.8 | 0.760 | 695/857/0 |

## 5. 单变量消融

### Code high：Token Budget

| 预算 | 策略 | Token tok/s | TTFT median ms | p95 ITL ms | SLO goodput | Budget util | 并发/预算阻塞轮 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | fifo | 24.20 | 14904.8 | 83.3 | 0.358 | 0.797 | 449/349 |
| 16 | round_robin | 21.92 | 18070.8 | 84.8 | 0.265 | 0.765 | 832/0 |
| 32 | fifo | 18.79 | 23301.3 | 203.6 | 0.139 | 0.559 | 522/71 |
| 32 | round_robin | 19.55 | 21924.5 | 201.4 | 0.145 | 0.544 | 605/0 |
| 64 | fifo | 20.87 | 19387.8 | 322.4 | 0.211 | 0.319 | 494/13 |
| 64 | round_robin | 20.67 | 19650.2 | 322.5 | 0.209 | 0.315 | 517/0 |
| 128 | fifo | 21.59 | 17990.3 | 544.3 | 0.218 | 0.168 | 481/1 |
| 128 | round_robin | 21.60 | 18093.8 | 485.1 | 0.218 | 0.167 | 485/0 |

### Conversation high：Token Budget

| 预算 | 策略 | Token tok/s | TTFT median ms | p95 ITL ms | SLO goodput | Budget util | 并发/预算阻塞轮 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | fifo | 20.45 | 24094.5 | 85.2 | 0.038 | 0.800 | 446/807 |
| 16 | round_robin | 18.71 | 29365.5 | 85.0 | 0.026 | 0.747 | 879/0 |
| 32 | fifo | 15.85 | 38779.1 | 201.1 | 0.022 | 0.544 | 500/294 |
| 32 | round_robin | 16.32 | 36541.3 | 201.0 | 0.023 | 0.523 | 636/0 |
| 64 | fifo | 17.85 | 31149.2 | 321.6 | 0.025 | 0.323 | 510/94 |
| 64 | round_robin | 17.52 | 32622.5 | 321.3 | 0.024 | 0.317 | 545/0 |
| 128 | fifo | 18.81 | 28389.4 | 553.2 | 0.035 | 0.174 | 503/38 |
| 128 | round_robin | 18.74 | 28644.9 | 549.0 | 0.035 | 0.173 | 512/0 |

### Code high：并发、KV Capacity

| 配置 | 策略 | Token tok/s | TTFT median ms | p95 ITL ms | SLO goodput | KV/并发/预算阻塞轮 |
|---|---|---:|---:|---:|---:|---:|
| concurrency=3 | fifo | 24.20 | 14904.8 | 83.3 | 0.358 | 0/449/349 |
| concurrency=3 | round_robin | 21.92 | 18070.8 | 84.8 | 0.265 | 0/832/0 |
| concurrency=4 | fifo | 24.60 | 14429.2 | 94.2 | 0.397 | 6/196/493 |
| concurrency=4 | round_robin | 21.38 | 19016.0 | 94.4 | 0.187 | 143/584/0 |
| concurrency=8 | fifo | 24.71 | 14449.2 | 111.4 | 0.415 | 27/0/639 |
| concurrency=8 | round_robin | 19.89 | 20750.4 | 116.9 | 0.201 | 699/28/0 |
| capacity=1024 | fifo | 23.95 | 15226.8 | 84.0 | 0.351 | 0/451/349 |
| capacity=1024 | round_robin | 21.83 | 18431.5 | 84.8 | 0.261 | 0/833/0 |
| capacity=2048 | fifo | 23.93 | 15234.5 | 84.1 | 0.354 | 0/451/349 |
| capacity=2048 | round_robin | 22.00 | 18005.6 | 83.9 | 0.266 | 0/832/0 |

### Conversation high：并发、KV Capacity

| 配置 | 策略 | Token tok/s | TTFT median ms | p95 ITL ms | SLO goodput | KV/并发/预算阻塞轮 |
|---|---|---:|---:|---:|---:|---:|
| concurrency=3 | fifo | 20.45 | 24094.5 | 85.2 | 0.038 | 228/446/807 |
| concurrency=3 | round_robin | 18.71 | 29365.5 | 85.0 | 0.026 | 702/879/0 |
| concurrency=4 | fifo | 20.63 | 23582.0 | 85.2 | 0.038 | 284/61/1114 |
| concurrency=4 | round_robin | 18.74 | 29216.6 | 93.2 | 0.026 | 1440/129/0 |
| concurrency=8 | fifo | 20.62 | 23423.9 | 111.0 | 0.038 | 291/0/1144 |
| concurrency=8 | round_robin | 18.68 | 29281.8 | 109.4 | 0.026 | 1552/0/0 |
| capacity=1024 | fifo | 21.01 | 22980.1 | 85.3 | 0.039 | 0/740/570 |
| capacity=1024 | round_robin | 18.87 | 28306.7 | 85.2 | 0.035 | 0/1424/0 |
| capacity=2048 | fifo | 21.08 | 22961.6 | 85.3 | 0.039 | 0/740/570 |
| capacity=2048 | round_robin | 18.81 | 28215.8 | 85.4 | 0.035 | 0/1424/0 |

### Chunked Prefill 开/关配对（budget=192）

该配对没有形成有效的分块对照：Code on/off 都 forward=506，on 仅 1 个 partial prefill；Conversation 也只有少量 partial 且总 forward 850/891，差异与波动同量级。因此本维度标为**无有效对照**，不用于策略优劣结论。

## 6. 独立窗口复核

| 数据/窗口 | 策略 | Token tok/s | TTFT median/p95 ms | p95 ITL ms | SLO goodput | KV/并发/预算阻塞轮 |
|---|---|---:|---:|---:|---:|---:|
| code w0 | fifo | 24.20 | 14904.8/20540.8 | 83.3 | 0.358 | 0/449/349 |
| code w0 | round_robin | 21.92 | 18070.8/26755.6 | 84.8 | 0.265 | 0/832/0 |
| code w1 | fifo | 16.01 | 924.1/5307.5 | 88.7 | 1.354 | 0/146/292 |
| code w1 | round_robin | 15.41 | 1134.3/7980.8 | 88.4 | 1.057 | 0/416/0 |
| code w2 | fifo | 21.18 | 12193.9/30845.7 | 89.4 | 0.189 | 0/492/383 |
| code w2 | round_robin | 19.28 | 14872.1/37795.1 | 89.2 | 0.111 | 39/888/0 |
| conversation w0 | fifo | 20.45 | 24094.5/53263.7 | 85.2 | 0.038 | 228/446/807 |
| conversation w0 | round_robin | 18.71 | 29365.5/62660.0 | 85.0 | 0.026 | 702/879/0 |
| conversation w1 | fifo | 20.03 | 28505.5/58630.9 | 89.8 | 0.036 | 159/493/797 |
| conversation w1 | round_robin | 18.21 | 33749.8/69165.0 | 89.5 | 0.033 | 538/1016/0 |
| conversation w2 | fifo | 19.74 | 30622.2/56033.8 | 90.0 | 0.037 | 143/514/757 |
| conversation w2 | round_robin | 18.39 | 34638.7/64109.3 | 89.5 | 0.025 | 607/874/0 |

新增窗口源行号：Code w1 77559–80217、w2 154442–155921；Conversation w1 91164–109014、w2 187800–206197。各窗口 128 请求，均 clean/length 通过。

## 7. 退化归因证据

1. 同 workload/权重/输入/输出长度下，Code high FIFO→RR 的 `forward_calls` 872→909（+4.2%），Conversation 1535→1644（+7.1%）；总 prefill/decode token 不变。
2. 独立 profile：Code host `forward_batch` 提交 wall 61.11s→66.52s，sync 0.70s→0.80s；Conversation 106.38s→114.79s，sync 1.25s→1.32s。调度器总 `schedule_ms` 仅 28.7/36.1ms（Code）、53.2/62.3ms（Conversation），不是 9% 级差异来源。这里的 forward wall 包含框架/PyTorch/NPU 操作提交阻塞，不能冒充纯设备计算时间。
3. Code high base FIFO KV/并发/预算阻塞为 0/450/349 轮，RR 为 0/832/0；Conversation high FIFO 为 228/446/807 轮，RR 为 702/879/0。RR 的 decode-first + 轮转 prefill share 改变预算切分和准入时机，增加 forward/同步次数，未减少总 token。
4. 预算 32 出现相对反转：Code high FIFO 18.79 vs RR 19.55，Conversation 15.85 vs 16.32；但都低于预算 16 FIFO（约 24.2/20.4），且 p95 ITL 从约 84ms 升到约 201ms。预算 64/128 继续升到约 322/544ms，说明大 prefill chunk 延迟 decode，预算与策略交互。
5. Capacity 512→1024/2048：Code 无改善（KV 阻塞 0）；Conversation 消除 KV 阻塞并提高 FIFO 约 20.4→21.0，但 RR 仍低于 FIFO。并发 3→4/8 提高 Code FIFO 吞吐但使 RR 更差并增加 KV 阻塞。

### 典型退化案例

Code high base：FIFO vs RR 在相同输入分片上，TTFT 中位 14905→18071ms，p95 20541→26756ms，Token throughput 24.20→21.92 tok/s；输出全同且资源 clean。RR forward_calls 增加和 profile wall 增加是支持证据；scheduler CPU 很小，KV 阻塞数不能解释全部差距，精确设备执行拆分仍需 PROF 任务。

### 回填案例

Conversation high base：RR+backfill 相比 RR 改善 TTFT/p95 和预算利用率，但吞吐仍低于 FIFO；Code high b32：RR/backfill 相对 FIFO 有小幅相对改善，但两者都显著低于预算 16 FIFO，属于局部相对改善、绝对退化。两类结果均保留。

## 7.1 扩展策略矩阵（extend）

### Code high

| 配置 | 策略 | Token tok/s | TTFT median ms | p95 ITL ms | SLO goodput | Budget util |
|---|---|---:|---:|---:|---:|---:|
| b32 | admit_first | 18.88 | 23318.0 | 201.4 | 0.140 | 0.559 |
| b32 | round_robin_backfill | 19.32 | 22597.7 | 202.2 | 0.143 | 0.552 |
| base | admit_first | 23.63 | 15694.8 | 86.4 | 0.334 | 0.797 |
| base | round_robin_backfill | 22.29 | 17385.1 | 85.9 | 0.270 | 0.792 |
| c8 | admit_first | 24.58 | 14652.5 | 112.9 | 0.413 | 0.927 |
| c8 | round_robin_backfill | 21.07 | 19379.2 | 121.5 | 0.213 | 0.919 |

### Code medium

| 配置 | 策略 | Token tok/s | TTFT median ms | p95 ITL ms | SLO goodput | Budget util |
|---|---|---:|---:|---:|---:|---:|
| b32 | fifo | 17.84 | 3703.0 | 201.0 | 0.372 | 0.523 |
| b32 | admit_first | 17.76 | 3995.2 | 201.5 | 0.370 | 0.523 |
| b32 | round_robin | 18.10 | 3122.1 | 202.3 | 0.462 | 0.503 |
| b32 | round_robin_backfill | 18.10 | 3211.5 | 202.0 | 0.463 | 0.512 |
| base | fifo | 18.41 | 1154.1 | 84.9 | 1.139 | 0.641 |
| base | admit_first | 18.41 | 1117.1 | 84.4 | 1.139 | 0.640 |
| base | round_robin | 18.34 | 2029.2 | 85.9 | 0.777 | 0.677 |
| base | round_robin_backfill | 18.41 | 1578.7 | 85.8 | 0.916 | 0.661 |
| c8 | fifo | 18.41 | 1053.1 | 103.0 | 1.124 | 0.672 |
| c8 | admit_first | 18.42 | 949.0 | 100.3 | 1.152 | 0.661 |
| c8 | round_robin | 18.27 | 3987.8 | 120.4 | 0.527 | 0.755 |
| c8 | round_robin_backfill | 18.40 | 2302.9 | 121.0 | 0.718 | 0.764 |

### Conversation high

| 配置 | 策略 | Token tok/s | TTFT median ms | p95 ITL ms | SLO goodput | Budget util |
|---|---|---:|---:|---:|---:|---:|
| b32 | admit_first | 15.74 | 39332.6 | 202.2 | 0.022 | 0.544 |
| b32 | round_robin_backfill | 16.17 | 36744.1 | 201.1 | 0.022 | 0.530 |
| base | admit_first | 20.38 | 24182.8 | 85.3 | 0.038 | 0.800 |
| base | round_robin_backfill | 18.86 | 28736.5 | 85.9 | 0.026 | 0.760 |
| k2048 | admit_first | 20.65 | 23971.1 | 87.7 | 0.038 | 0.901 |
| k2048 | round_robin_backfill | 19.06 | 27382.3 | 86.4 | 0.035 | 0.854 |

### Conversation medium

| 配置 | 策略 | Token tok/s | TTFT median ms | p95 ITL ms | SLO goodput | Budget util |
|---|---|---:|---:|---:|---:|---:|
| b32 | fifo | 15.81 | 12837.7 | 201.1 | 0.044 | 0.543 |
| b32 | admit_first | 15.81 | 12939.4 | 201.0 | 0.044 | 0.543 |
| b32 | round_robin | 16.20 | 11102.4 | 200.7 | 0.052 | 0.523 |
| b32 | round_robin_backfill | 16.24 | 11147.2 | 200.6 | 0.060 | 0.530 |
| base | fifo | 19.39 | 3864.2 | 84.4 | 0.393 | 0.727 |
| base | admit_first | 19.32 | 4195.2 | 85.3 | 0.374 | 0.727 |
| base | round_robin | 17.94 | 7220.1 | 86.5 | 0.257 | 0.716 |
| base | round_robin_backfill | 18.35 | 5927.0 | 85.7 | 0.310 | 0.711 |
| k2048 | fifo | 19.85 | 3204.3 | 85.8 | 0.439 | 0.802 |
| k2048 | admit_first | 19.77 | 3336.4 | 86.1 | 0.428 | 0.802 |
| k2048 | round_robin | 18.14 | 5812.2 | 86.4 | 0.258 | 0.789 |
| k2048 | round_robin_backfill | 18.73 | 4817.7 | 86.1 | 0.319 | 0.795 |

### Profile（单独 profiling，非正式吞吐表）

| 数据 | 策略 | forward calls | forward_batch wall 合计 ms | sync 合计 ms | scheduler 合计 ms | 峰值 allocated MB |
|---|---|---:|---:|---:|---:|---:|
| code high | fifo | 872 | 61113.9 | 701.7 | 32.8 | 3204.9 |
| code high | round_robin | 909 | 66523.7 | 798.4 | 38.9 | 3192.5 |
| conversation high | fifo | 1535 | 106384.5 | 1246.4 | 60.7 | 3217.5 |
| conversation high | round_robin | 1644 | 114785.1 | 1322.9 | 73.1 | 3192.4 |

profile 记录的 `forward_batch` wall 包含框架/PyTorch/NPU 操作提交阻塞，`sync` 只是剩余显式等待；它不是纯设备计算时间。

## 8. 推荐与 BENCH-003 条件

- 推荐默认：FIFO、token_budget=16、max_num_seqs=3；Conversation 高载可将 KV capacity 提到 1024，Code 512 即可。不要把 RR/backfill 设为高负载默认。
- BENCH-003 前保持同一 workload、指标和基线；当前 metrics 可离线复算、配对与窗口复核可复现，已具备 BENCH-003 的基线与测量条件。完整 1P3D/2P2D/3P1D/4 共置仍需把 arrivals replay 接入 `verify_pd_process_topology`/`verify_pd_4colocated` 的真实服务入口；本轮未运行 BENCH-003/004/005。

## 9. 产物与复现

- [summary.json](results/2026-12-16/bench002b/summary.json)、[summary.csv](results/2026-12-16/bench002b/summary.csv)、[raw-manifest.json](results/2026-12-16/bench002b/raw-manifest.json)、[before-after.csv](results/2026-12-16/bench002b/before-after.csv)
- 图表：[budget-p95-itl.svg](results/2026-12-16/bench002b/budget-p95-itl.svg)、[budget-slo-goodput.svg](results/2026-12-16/bench002b/budget-slo-goodput.svg)、[budget-throughput.svg](results/2026-12-16/bench002b/budget-throughput.svg)、[admission-wait.svg](results/2026-12-16/bench002b/admission-wait.svg)
- 原始逐次报告：`outputs/bench002b/`（252 trial，由 manifest 绑定 SHA；大日志不提交 Git）。
- 复现：`python3 -m benchmarks.azure_trace ...`；`bash benchmarks/replay.sh`；`python3 -m benchmarks.reaggregate_public ...`。

## 10. 局限

离线单设备、合成 token IDs、无 HTTP、无生产 p99；3 次重复不足以证明长期尾部稳定；Chunked Prefill 开/关配对无有效分块对照；未运行 BENCH-003/004/005、真实 HCCL、动态迁移或 397B。
