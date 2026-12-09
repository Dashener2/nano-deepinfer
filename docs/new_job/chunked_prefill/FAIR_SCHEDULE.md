# 第二阶段：固定时间到达与公平 prefill

[返回混合调度](README.md) · [第二轮收尾](HARDENING.md) · [第三轮收尾](THIRD_ROUND.md) · [工作目录](../README.md) · [源码映射](../../SOURCE_MAP.md)

第一阶段保留了逻辑轮次观测，但它不能直接比较在线策略：不同 token 预算会改变每轮时长，同一个“到达轮次”不代表同一个外部到达负载。这一阶段按 GPT 建议补上三件事：

- **SCHED-001**：固定时间到达基准，记录计划到达、入队、准入、首 token 和完成时间；
- **SCHED-002**：可切换的 `round_robin` prefill 策略，默认仍是原 FIFO；
- **SCHED-003**：同一份 workload 对照原策略，报告收益和负收益。

## SCHED-001：时间驱动基准

新增 [benchmark_arrivals_time.py](../../../minideepinfer/benchmark_arrivals_time.py)。它和第一阶段的 `benchmark_schedule.py` 分开，原逻辑轮次示例和历史报告不动。

每个请求记录：

- `scheduled_arrival_ms`：相对试验起点的计划到达；
- `enqueue_ms`：真正调用 `engine.submit()` 相对计划到达的延迟；
- `admit_ms` / `queue_wait_ms`：获得执行资源的时间与排队等待；
- `ttft_ms`：从**计划到达**到首 token 提交；
- `e2e_ms`、逐 token `itl_ms`、`max_itl_ms`；
- `wait_rounds`：从入队到首次被调度经历的轮数；
- `max_stall_rounds`：准入后连续未出现在计划中的最大轮数。

同步 engine 不能在一轮中间插入请求，所以长 step 内到达的请求只会在 step 结束后入队；但它的 TTFT 从原计划时间算，等待不会被排除。空闲时用 `sleep` 等到下一次计划到达，避免把 idle 时间压缩掉。测试用可控时钟验证：100 ms 的 step 中 50 ms 到达的请求，入队延迟是 50 ms，TTFT 包含这段等待。

固定 workload 保存在 [`workloads/2026-12-07.json`](workloads/2026-12-07.json)，包含 prompt token ID、输出上限和到达毫秒。所有策略共用同一份文件。

| 请求 | prompt token | 输出上限 | 计划到达 |
| --- | ---: | ---: | ---: |
| B | 12 | 24 | 0 ms |
| A | 160 | 12 | 200 ms |
| C | 16 | 20 | 450 ms |
| D | 8 | 16 | 800 ms |
| E | 96 | 12 | 1100 ms |

## SCHED-002：公平 prefill 是 opt-in

[`BatchEngine`](../../../minideepinfer/batch_engine.py) 新增 `prefill_policy`：

- `fifo`：默认，保持原行为，历史测试和报告不受影响；
- `round_robin`：先给每个已有 decode 1 个 token；在消耗 prefill 预算前，先接纳可放入容量和并发位的等待请求；剩余预算按轮转起点均分，每个 prefill 每步有一个上限。

`round_robin` 仍遵守：最大 KV 预留、FIFO 队头容量检查、分块位置连续、中间块不采样、EOS/取消/异常回收。它**不承诺绝不饥饿**；容量不足或队头放不下时仍会等待。测试覆盖等待请求提前准入、两请求轮转、decode 优先、非法策略和回收。

## SCHED-003：同一负载上的实机对照

主设置：Qwen3.5-0.8B，FP32 greedy，单 Ascend，容量 512，并发上限 3，token 预算 16，3 次重复；四个策略共用同一份到达表。结果取中位数；数值 logits 仍未运行（`numerical_logits=not_run`），只比较不同策略的输出 token。

| 请求 | FIFO | admit_first | round_robin | round_robin + backfill |
| --- | ---: | ---: | ---: | ---: |
| B（短） | 58.2 ms | 60.2 ms | 68.5 ms | 66.0 ms |
| A（长） | 874.8 ms | 896.2 ms | 1217.1 ms | 1158.8 ms |
| C（短） | 703.2 ms | 726.5 ms | **298.5 ms** | 301.4 ms |
| D（短） | 750.3 ms | 778.5 ms | 1060.8 ms | 952.5 ms |
| E（长） | 1321.0 ms | 1255.2 ms | 1603.5 ms | 1419.2 ms |

汇总：

| 指标 | FIFO | admit_first | round_robin | round_robin + backfill |
| --- | ---: | ---: | ---: | ---: |
| 短请求 TTFT 中位 / 最大 | 703.2 / 1042.0 | 726.5 / 1060.5 | **298.5** / 1090.3 | 301.4 / 1102.1 ms |
| 长请求 TTFT 中位 / 最大 | 1114.3 / 1577.5 | 1131.4 / 1579.7 | 1294.4 / 1646.3 | 1301.5 / 1657.0 ms |
| 输出吞吐 | 29.5 tok/s | 29.9 tok/s | 26.7 tok/s | 28.8 tok/s |
| forward 次数 | 46 | 46 | 47 | 47 |
| 调度 CPU 时间（中位） | 0.97 ms | 1.15 ms | 1.18 ms | 1.16 ms |
| 每请求最大 ITL 的 p95 | 183.9 ms | 107.5 ms | 102.1 ms | 103.9 ms |

消融结论：

- **提前准入本身不够**：`admit_first` 把 C 的准入等待降到 0，但 C 的 `admit_to_execute_ms` 约 546 ms，TTFT 仍是 727 ms；A 仍按原顺序吃掉 prefill 预算，C 进入后没有获得有效计算。
- **预算共享是主要收益来源**：`round_robin` 把 C 降到 299 ms，但 A/E 变慢约 39%/21%，D 变慢 41%，吞吐下降约 10%；短请求最大 TTFT 反而变差。
- **回填没有稳定收益**：`round_robin_backfill` 的 C 为 301 ms，D/E 比纯轮转好，但长请求和吞吐仍差于 FIFO；预算用满不等于整体更优。
- 调度 CPU 时间约 1 ms，但每轮多了轮转、准入和回填逻辑；没有 profiler，不能把吞吐差异精确归因到某一环节。

### 敏感性：并发位和容量

| 设置 | 短请求 TTFT 中位/最大（FIFO → RR → RR+backfill） | 长请求 TTFT 中位/最大（FIFO → RR → RR+backfill） | 吞吐（FIFO → RR → RR+backfill） |
| --- | --- | --- | --- |
| 容量 512，并发 3，3 次 | 703.2/1042.0 → **298.5**/1090.3 → 301.4/1102.1 ms | 1114.3/1577.5 → 1294.4/1646.3 → 1301.5/1657.0 ms | 29.5 → 26.7 → 28.8 tok/s |
| 容量 512，并发 4，2 次 | 493.8/791.7 → **184.8**/261.5 → 219.5/285.5 ms | 1064.7/1369.7 → 1357.3/1435.3 → 1283.6/1361.1 ms | 29.9 → 29.4 → 29.8 tok/s |
| 容量 256，并发 3，2 次 | 665.1/808.8 → **285.8**/761.6 → 309.0/774.2 ms | 979.6/1124.6 → 1127.0/1266.0 → 1130.8/1261.8 ms | 31.8 → 30.9 → 30.9 tok/s |

并发 4 时 RR/RR+回填的短请求最大延迟明显改善；并发 3 时 D 被 C 占位，说明瓶颈同时在并发位，不只是 token 预算。容量 256 的趋势类似，长请求仍付出等待代价。

### 128 请求扩展

用同一生成器产生 128 个长短混合请求，到达跨度 6 s，2 次重复。真实 NPU 结果：

| 指标 | FIFO | round_robin |
| --- | ---: | ---: |
| 短请求 TTFT 中位 / p95 / 最大 | 21157 / 35821 / 37142 ms | 22907 / 38650 / 39879 ms |
| 长请求 TTFT 中位 / p95 / 最大 | 19467 / 37290 / 38890 ms | 21133 / 41315 / 41903 ms |
| 总 p95 TTFT | 36083 ms | 39202 ms |
| 输出吞吐 | 22.98 tok/s | 21.40 tok/s |
| 每请求最大 ITL 的 p95 | 92.85 ms | **87.42 ms** |
| forward 次数 | 620 | 627 |
| 调度 CPU 时间（中位） | 15.63 ms | 19.80 ms |

这是明显的负结果：128 个请求在约 6 s 内集中到达，试验约 45–47 s 完成，观察的是积压与排空，不是稳定低负载吞吐。在这个高排队负载下，round_robin 没有降低 TTFT，反而让中位/p95 和吞吐更差，只有每请求最大 ITL 的 p95 稍好。5 请求小负载的短请求收益不能外推到过载场景；到达率、并发位、容量和服务速率会改变结论。128 请求仍未报告 p99。

## 报告时效

2026-12-09 已用当前源码补跑主设置、并发 4、容量 256、四策略消融和 128 请求扩展；报告在 [`results/2026-12-09/`](results/2026-12-09/)，源码 hash 已校验。2026-12-07 的 NPU 报告保留为历史数据，不再作为当前源码验收证据。

## 复现

```bash
# 固定 workload 已保存在仓库；也可用 --workload-out 重新生成
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 \
bash scripts/run-local-npu.sh -m minideepinfer.benchmark_arrivals_time \
  --model /model --device npu:0 --repeats 3 \
  --policies fifo,round_robin --capacity 512 --max-num-seqs 3 \
  --token-budget 16 --workload-out /outputs/workload.json \
  --output /outputs/arrivals-time.json

# 并发位敏感性
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 \
bash scripts/run-local-npu.sh -m minideepinfer.benchmark_arrivals_time \
  --model /model --device npu:0 --repeats 2 \
  --policies fifo,round_robin --capacity 512 --max-num-seqs 4 \
  --token-budget 16 --workload /outputs/workload.json \
  --output /outputs/arrivals-time-seq4.json
```

原始报告：

- [`results/2026-12-09/arrivals-ablation-npu.json`](results/2026-12-09/arrivals-ablation-npu.json)（四策略主设置，3 次）
- [`results/2026-12-09/arrivals-seq4-npu.json`](results/2026-12-09/arrivals-seq4-npu.json)（并发 4，2 次）
- [`results/2026-12-09/arrivals-cap256-npu.json`](results/2026-12-09/arrivals-cap256-npu.json)（容量 256，2 次）
- [`results/2026-12-09/arrivals-scale128-npu.json`](results/2026-12-09/arrivals-scale128-npu.json)（128 请求，2 次）
- [`workloads/2026-12-07.json`](workloads/2026-12-07.json) 与 [`workloads/2026-12-09-scale128.json`](workloads/2026-12-09-scale128.json)（固定到达表）

## 面试复盘

**问：为什么不能直接用第一阶段的轮次到达？** 不同预算改变每轮耗时，相同轮次不是相同时间负载；固定时间基准才能让策略面对相同外部到达，并把长 step 内的等待计入 TTFT。

**问：公平策略做了什么？** decode 仍先拿 1 token；在花 prefill 预算前先接纳可放入的等待请求；剩余预算按轮转起点分给正在 prefill 的请求。默认 FIFO 不变，公平策略是 opt-in。

**问：为什么 C 变快但 D 变慢？** C 提前占住第三个并发位，D 到达时没有位置；容量/并发位不足时，调度策略不能凭空创造资源。并发 4 的对照里 C 和 D 的最大 TTFT 都改善，说明瓶颈识别比“公平”标签更重要。

**问：这算优化成功吗？** 只能算机制验证和首轮权衡：C 大幅改善，A/E 和 D 付出代价，吞吐略降，最大短请求 TTFT 不稳定。简历应写“构建固定时间基准、实现 opt-in 公平策略并量化取舍”，不能写“消除了饥饿”或“全面降低延迟”。

## 剩余问题

- 增加等待保护/自适应 share，避免 C 提前准入后挤压 D；需要真实等待分布和 SLO 门槛。
- 在更大请求量（≥100）上报告 p95/p99，并做预热、交替和独立重复。
- 对代表性批次补完整 logits 数值对照（当前 `numerical_logits=not_run`）。
- 显式记录容量不足的等待原因，分别统计并发位阻塞和 KV 容量阻塞。
- 评估调度 CPU 开销与 trace 开销的分离；本轮 `schedule_ms` 约 1 ms，但没有 profiler。
