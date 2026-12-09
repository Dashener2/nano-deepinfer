# 第二轮收尾：接口修正、回填、消融与入口

[返回混合调度](README.md) · [第一轮公平调度](FAIR_SCHEDULE.md) · [第三轮收尾](THIRD_ROUND.md) · [工作目录](../README.md)

这一轮对应 GPT 建议 SCHED-004～SCHED-008，目标是把第一轮的公平调度从“能跑的实验”收紧为可冻结的接口和验收边界。代码、测试和真实 NPU 补跑均已完成；synthetic 只保留为 CPU 驱动验证，不作为实机性能结论。

## SCHED-004：配置语义与三态验收

- `round_robin` / `admit_first` 与非分块模式组合现在会在构造时直接报错，不再静默把整段 prompt 切成 chunk。
- `--prefill-backfill` 只允许和 `round_robin` 一起使用。
- `benchmark_arrivals_time.compare_outputs()` 在没有 FIFO 基线时返回 `None`；JSON 和终端显示 `not_run`，不再把“未检查”写成 `True`。
- 回归：`tests/test_fair_schedule.py` 中非分块组合、回填开关、`tests/test_arrivals_time.py` 的三态比较均有覆盖。

复现 004-A：

```text
cache_capacity=64, max_num_seqs=2, token_budget=8,
chunked_prefill=False, prefill_policy=round_robin
两个长度 8、max_new=1 的 prompt
修复前：A=input4 partial, B=input4 partial
修复后：构造阶段报 ValueError("non-fifo prefill policies require chunked_prefill")
```

## SCHED-005：剩余预算回填是 opt-in

`BatchEngine(..., prefill_policy="round_robin", prefill_backfill=True)` 和基准策略标签 `round_robin_backfill` 已实现：

1. 先按轮转和 `share` 计算每个 prefill 的首次分配；
2. 对仍有未处理 prompt 的请求，用未使用的 share 继续回填；
3. 每个请求在一批里仍然只有一个 `Step`；总输入不超过预算；
4. 回填可能拉长单轮，不能仅凭“预算用满”判定优化。

单元复现（无模型）：A 剩 1 token、B 剩 100 token、预算 16。

- 不回填：A=1、B=8，合计 9，剩余 7；
- 回填：A=1、B=15，合计 16。

覆盖测试：`test_backfill_uses_unused_budget_without_duplicate_steps`。真实 NPU 主设置中，回填相对纯轮转把 C 的 TTFT 从 298.5 变为 301.4 ms，但 D/E 和吞吐更好（D 1060.8→952.5 ms，E 1603.5→1419.2 ms，吞吐 26.7→28.8 tok/s）。回填不是单向优化，见 [实机对照](FAIR_SCHEDULE.md#sched-003同一负载上的实机对照)。

## SCHED-006：消融接口

基准现在支持四种策略标签，共用同一份 arrival workload：

| 标签 | 准入 | 预算分配 |
| --- | --- | --- |
| `fifo` | 原 FIFO | 原顺序，先到先吃 |
| `admit_first` | 等待请求提前准入 | 原顺序 |
| `round_robin` | 等待请求提前准入 | 均分 + 轮转 |
| `round_robin_backfill` | 等待请求提前准入 | 均分 + 轮转 + 回填 |

命令：

```bash
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 \
bash scripts/run-local-npu.sh -m minideepinfer.benchmark_arrivals_time \
  --model /model --device npu:0 --repeats 3 \
  --policies fifo,admit_first,round_robin,round_robin_backfill \
  --capacity 512 --max-num-seqs 3 --token-budget 16 \
  --workload /outputs/workload.json --output /outputs/arrivals-ablation.json
```

`admit_first` 只改变准入，不改变 prefill 分配顺序，用于把“C 提前准入”和“预算共享”的贡献拆开。真实 NPU 主设置 3 次重复：

| 策略 | C TTFT | A TTFT | 短请求中位/最大 | 吞吐 |
| --- | ---: | ---: | ---: | ---: |
| fifo | 703.2 ms | 874.8 ms | 703.2/1042.0 ms | 29.5 tok/s |
| admit_first | 726.5 ms | 896.2 ms | 726.5/1060.5 ms | 29.9 tok/s |
| round_robin | **298.5 ms** | 1217.1 ms | **298.5**/1090.3 ms | 26.7 tok/s |
| round_robin_backfill | 301.4 ms | 1158.8 ms | 301.4/1102.1 ms | 28.8 tok/s |

结论：只提前准入没有改善 C（703→727 ms），主要收益来自预算共享；共享又让 A/E 变慢。`admit_first` 的 C 在准入后还等了约 546 ms 才首次执行，说明准入与执行必须分开计时。完整报告：[arrivals-ablation-npu.json](results/2026-12-09/arrivals-ablation-npu.json)。

## SCHED-007：生命周期与数值回归

新增：

- `tests/test_fair_schedule.py`：取消、EOS、容量/并发位、malformed runner、回填、准入-only；共 8 项；
- `tests/test_arrivals_time.py`：可控时钟、三态输出、回填标签、p95 插值；共 5 项；
- `tests/test_fair_deferred.py`：RR + deferred launch/finish、槽位和线性状态回收；
- `tests/test_fair_logits.py`：RR 混合批次每一步与独立 full-prefix Qwen2 logits 对照，覆盖 prefill/decode；
- `tests/test_generate_policy.py`：CLI 策略参数与不支持路径拒绝。

完整测试集当前 294 项，285 通过；9 项仍在 `test_qwen3_5`，原因是本机 Transformers 版本不满足项目固定的 5.12.1 参考实现。没有放宽这些断言；需要在匹配环境复跑或保留为已知环境限制，而不是宣称与调度改动无关。

## SCHED-008-A：生成入口

`generate.py` 新增：

```text
--prefill-policy {fifo,admit_first,round_robin,round_robin_backfill}
```

- 仅 batch 文本路径生效；`--pipeline`、`--single`、`--speculative` 会被明确拒绝。
- 非 `fifo` 策略必须同时开启 `--chunked-prefill`，否则参数解析阶段报错。
- `round_robin_backfill` 映射到引擎的 `round_robin + prefill_backfill=True`。

真实权重 NPU smoke（`round_robin_backfill`，两个 prompt）：

```text
req-0: What is 1 plus 1? Answer briefly.
2

[eos; 2 output tokens; free KV slots 256/256]

req-1: What is a KV cache? Answer in one sentence.
A KV cache is a memory structure that

[length; 8 output tokens; free KV slots 256/256]
```

## SCHED-008-B：扩大评测入口

`benchmark_arrivals_time` 新增：

- `--scale-requests/--scale-seed/--scale-span-ms` 生成混合长短、可控到达的 workload；
- `--synthetic` 使用 tiny random Qwen3.5 在 CPU 上验证驱动和 p95 统计，不需要 NPU；
- summary 增加 `p95_ttft_ms`、`p95_short/long_ttft_ms`、`p95_per_request_max_itl_ms`、`sample_requests`。

真实 Qwen3.5-0.8B、128 请求、2 次重复（同一生成器，到达跨度 6 s）：

| 指标 | FIFO | round_robin |
| --- | ---: | ---: |
| 短请求 TTFT 中位/p95/最大 | 21157/35821/37142 ms | 22907/38650/39879 ms |
| 长请求 TTFT 中位/p95/最大 | 19467/37290/38890 ms | 21133/41315/41903 ms |
| 总 p95 TTFT | 36083 ms | 39202 ms |
| 吞吐 | 22.98 tok/s | 21.40 tok/s |
| 每请求最大 ITL 的 p95 | 92.85 ms | **87.42 ms** |

这是一个负结果：128 请求在约 6 s 内集中到达，试验约 45–47 s 完成，观察的是积压与排空，不是稳态低负载。在这个高排队负载下，round_robin 没有降低 TTFT，也没有提升吞吐，只有每请求最大 ITL 的 p95 稍好。5 请求小负载的短请求收益不能外推到过载场景。

报告：
- [synthetic 128](../chunked_prefill/results/2026-12-07/arrivals-time-synth-128.json)
- [synthetic 主负载](../chunked_prefill/results/2026-12-07/arrivals-time-synth-main.json)
- [synthetic workload](workloads/2026-12-07-synth-128.json)

## 报告时效说明

2026-12-09 已用当前源码补跑主设置、四策略消融、并发 4、容量 256、第一阶段预算报告和 128 请求扩展；报告在 [`results/2026-12-09/`](results/2026-12-09/) 与 [`results/2026-12-09/schedule-npu.json`](results/2026-12-09/schedule-npu.json)，源码 hash 已校验。2026-12-07 的 NPU 报告保留为历史数据，不再作为当前源码验收证据；synthetic 报告与当前源码匹配，仅用于 CPU 驱动验证。

## 当前完成度

- SCHED-004、SCHED-005、SCHED-006、SCHED-007、SCHED-008-A/B 均完成代码、测试和真实 NPU 补跑；
- 2026-12-09 的主设置、消融、并发 4、容量 256、第一阶段预算和 128 请求报告均匹配当前源码；
- 9 项 `test_qwen3_5` 仍受本机 Transformers 版本限制，未放宽断言；
- 可以冻结为“固定时间基准 + 可切换公平策略 + 已知收益/负收益边界”，但不能写成“全面降低延迟”或“消除饥饿”。

## 面试复盘

**问：这一轮最重要的修复是什么？** 不是新的调度优化，而是“未检查即通过”和“非分块模式静默分块”。前者会污染验收，后者会让命令行参数的实际行为和名字不一致。

**问：回填一定更好吗？** 不一定。它减少未用预算，但可能延长单轮并恶化其他请求的 ITL；必须同负载报告 TTFT、ITL、forward 和吞吐。

**问：公平策略能消除饥饿吗？** 不能。准入、预算、并发位和 KV 容量是不同问题；本轮只拆分并记录它们，没有证明严格上界。
