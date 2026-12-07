# 第二轮收尾：接口修正、回填、消融与入口

[返回混合调度](README.md) · [第一轮公平调度](FAIR_SCHEDULE.md) · [工作目录](../README.md)

这一轮对应 GPT 建议 SCHED-004～SCHED-008，目标是把第一轮的公平调度从“能跑的实验”收紧为可冻结的接口和验收边界。代码和测试已完成；真实 NPU 第二轮性能复跑受设备占用影响，单独标注 `not_run`，没有用 synthetic 结果替代实机结论。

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

覆盖测试：`test_backfill_uses_unused_budget_without_duplicate_steps`。真实 NPU 的 TTFT/ITL/吞吐对照因设备占用暂未运行，不给出性能结论。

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

`admit_first` 只改变准入，不改变 prefill 分配顺序，用于把“C 提前准入”和“预算共享”的贡献拆开。真实 NPU 消融报告：`not_run`（设备被其他训练任务占用），不伪造数字。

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

真实权重 CPU smoke（不是 NPU 性能数据）：

```text
$ ... -m minideepinfer.generate --model /model --device cpu --dtype float32 \
    --prompt 'What is 1 plus 1? Answer briefly.' --max-new-tokens 2 \
    --cache-capacity 64 --max-batched-tokens 8 --chunked-prefill \
    --prefill-policy round_robin
2

[eos; 2 output tokens; free KV slots 64/64]
```

## SCHED-008-B：扩大评测入口

`benchmark_arrivals_time` 新增：

- `--scale-requests/--scale-seed/--scale-span-ms` 生成混合长短、可控到达的 workload；
- `--synthetic` 使用 tiny random Qwen3.5 在 CPU 上验证驱动和 p95 统计，不需要 NPU；
- summary 增加 `p95_ttft_ms`、`p95_short/long_ttft_ms`、`p95_max_itl_ms`、`sample_requests`。

synthetic 128 请求 × 2 次重复（**不是实机性能结论**）：FIFO 短请求 TTFT 中位/p95/最大 100.5/238.8/312.6 ms，RR 101.2/297.6/363.4 ms；FIFO 长请求 127.4/250.9/308.1 ms，RR 213.4/391.7/426.9 ms；吞吐约 168 tok/s。它只证明驱动、p95 和策略切换可扩展到 128 请求；真实 Qwen3.5-0.8B NPU 扩展报告 `not_run`，因为 16 张芯片正被其他用户的多卡训练占用。

报告：
- [synthetic 128](../chunked_prefill/results/2026-12-07/arrivals-time-synth-128.json)
- [synthetic 主负载](../chunked_prefill/results/2026-12-07/arrivals-time-synth-main.json)
- [synthetic workload](workloads/2026-12-07-synth-128.json)

## 报告时效说明

`arrivals-time-npu.json`、`arrivals-time-seq4-npu.json`、`arrivals-time-cap256-npu.json` 和第一阶段的 `schedule-npu.json` 生成于 SCHED-004/005 修改之前；它们的 `source_sha256` 现在与 `batch_engine.py` / `benchmark_arrivals_time.py` 不匹配。保留它们作为历史对照，不把它们当作当前源码的验收证据。`arrivals-time-synth-main.json` 和 `arrivals-time-synth-128.json` 与当前源码匹配，但只是 CPU tiny-random 驱动验证。

真实 NPU 复跑因设备被其他用户训练任务占用而 `not_run`；设备释放后应重跑主设置、消融、第一轮调度报告和 128 请求扩展，再更新本页和反馈。

## 当前完成度

- SCHED-004、SCHED-005（代码/测试）、SCHED-006（实现）、SCHED-007、SCHED-008-A：完成；
- SCHED-005/006/008-B 的真实 NPU 性能对照：`not_run`，原因是设备被其他任务占用；
- 第一轮真实 NPU 报告仍然有效于当时的代码，但本轮修改了 `batch_engine.py`，冻结前必须用当前源码重跑并更新报告；
- 因此现在可以冻结“接口与测试”，不能冻结“最终实机数据”。

## 面试复盘

**问：这一轮最重要的修复是什么？** 不是新的调度优化，而是“未检查即通过”和“非分块模式静默分块”。前者会污染验收，后者会让命令行参数的实际行为和名字不一致。

**问：回填一定更好吗？** 不一定。它减少未用预算，但可能延长单轮并恶化其他请求的 ITL；必须同负载报告 TTFT、ITL、forward 和吞吐。

**问：公平策略能消除饥饿吗？** 不能。准入、预算、并发位和 KV 容量是不同问题；本轮只拆分并记录它们，没有证明严格上界。
