# 第二阶段：固定时间到达与公平 prefill

[返回混合调度](README.md) · [第二轮收尾](HARDENING.md) · [工作目录](../README.md) · [源码映射](../../SOURCE_MAP.md)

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

## SCHED-003：同一负载上的首轮结果

主设置：Qwen3.5-0.8B，FP32 greedy，单 Ascend，容量 512，并发上限 3，token 预算 16，3 次重复。结果取中位数；数值 logits **未运行**（`numerical_logits=not_run`），只比较不同策略的输出 token。

| 请求 | FIFO TTFT | round_robin TTFT | 变化 | FIFO 等待轮数 | RR 等待轮数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B（短） | 59.5 ms | 59.2 ms | 基本不变 | 0 | 0 |
| A（长） | 885.9 ms | 1087.2 ms | **+23%** | 0 | 0 |
| C（短） | 715.8 ms | 293.6 ms | **-59%** | 7 | 0 |
| D（短） | 771.0 ms | 833.8 ms | **+8%** | 10 | 10 |
| E（长） | 1236.8 ms | 1339.2 ms | **+8%** | 10 | 13 |

汇总：

| 指标 | FIFO | round_robin |
| --- | ---: | ---: |
| 短请求 TTFT 中位数 / 最大 | 715.8 / 898.0 ms | **293.6** / 1065.5 ms |
| 长请求 TTFT 中位数 / 最大 | 1088.2 / 1374.0 ms | 1267.5 / 1538.5 ms |
| 输出吞吐 | 30.4 tok/s | 29.7 tok/s |
| 最大 ITL | 98.2 ms | 100.6 ms |
| forward 次数 | 46 | 48 |
| 调度 CPU 时间（中位） | 0.92 ms | 1.07 ms |

结论是**有条件的收益，不是全面改善**：

- C 在 A 的长 prefill 尚未完成时到达。FIFO 要等 A 完成 prompt 后才准入 C（7 个等待轮），round_robin 让 C 立即进入并轮转，因此 C 的 TTFT 从 716 ms 降到 294 ms。
- 代价被 A、D、E 承担：A 的 prefill 预算被分走，TTFT 增加 23%；C 提前占住并发位，使 D 变慢 8%；E 也更晚。短请求的**最大** TTFT 反而变差，说明不能只看中位数。
- 吞吐下降约 2.3%，forward 从 46 增到 48；调度 CPU 时间仍约 1 ms，但每轮多了轮转和等待准入逻辑。
- 这次没有证明严格上界；`max_stall_rounds` 在准入后为 0，但等待队列的 `wait_rounds` 仍受并发位和容量影响。

### 敏感性：并发位和容量

| 设置 | 短请求 TTFT 中位/最大（FIFO → RR） | 长请求 TTFT 中位/最大（FIFO → RR） | 吞吐（FIFO → RR） |
| --- | --- | --- | --- |
| 容量 512，并发 3，3 次 | 715.8/898.0 → **293.6**/1065.5 ms | 1088.2/1374.0 → 1267.5/1538.5 ms | 30.4 → 29.7 tok/s |
| 容量 512，并发 4，2 次 | 428.1/712.4 → **217.0**/**309.9** ms | 994.9/1163.4 → 1221.6/1275.9 ms | 31.4 → 31.0 tok/s |
| 容量 256，并发 3，2 次 | 701.1/819.3 → **280.9**/842.3 ms | 1027.6/1232.4 → 1215.6/1354.2 ms | 30.6 → 29.6 tok/s |

并发位从 3 增到 4 后，短请求中位和最大 TTFT 都明显改善；并发 3 时 D 被 C 占位，说明瓶颈同时在并发位，而不只是 token 预算。容量 256 时趋势类似，长请求仍付出等待代价。

样本只有 5 个请求、2–3 次重复，**不报告 p95/p99**；这些结果说明机制和取舍，不足以给 SLO 达标吞吐或生产结论。

## 报告时效

SCHED-004/005 修改了 `batch_engine.py` 和 `benchmark_arrivals_time.py`，因此本页保留的 2026-12-07 NPU 报告是历史行为数据，源码 hash 已不匹配当前 HEAD；当前源码只由 synthetic CPU 报告和单元测试验证。真实 NPU 复跑因设备占用暂未完成，详见 [第二轮收尾](HARDENING.md)。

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

- [`results/2026-12-07/arrivals-time-npu.json`](results/2026-12-07/arrivals-time-npu.json)（主设置，3 次）
- [`results/2026-12-07/arrivals-time-seq4-npu.json`](results/2026-12-07/arrivals-time-seq4-npu.json)（并发 4，2 次）
- [`results/2026-12-07/arrivals-time-cap256-npu.json`](results/2026-12-07/arrivals-time-cap256-npu.json)（容量 256，2 次）
- [`workloads/2026-12-07.json`](workloads/2026-12-07.json)（固定到达表）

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
