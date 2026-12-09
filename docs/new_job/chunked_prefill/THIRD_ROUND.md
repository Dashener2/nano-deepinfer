# 第三轮：入口生效、事件计时与真实 logits 收尾

[返回混合调度](README.md) · [第二轮收尾](HARDENING.md) · [工作目录](../README.md)

对应 GPT 第三轮 SCHED-009～SCHED-012。目标是修掉“命令行接受但引擎没收到”的入口问题，把准入和首次执行拆开计时，补实际 Qwen3.5 logits，并统一文档口径。

## SCHED-009：生成入口真正传递策略

此前 `generate.parse_args()` 接受 `--prefill-policy`，但 `run_generation()` 构造 `BatchEngine` 时没有传 `prefill_policy` / `prefill_backfill`；真实 smoke 只能证明“能生成”，不能证明新策略生效。

修复：

- 新增 [schedule_policy.py](../../../minideepinfer/schedule_policy.py) 作为唯一标签映射：
  - `round_robin_backfill` → `round_robin + prefill_backfill=True`；
  - 其他标签原样传 `prefill_policy`，回填关闭。
- [generate.py](../../../minideepinfer/generate.py) 的 `run_generation()` 使用该映射，并只在 FIFO、单 prompt、非分块时走旧的 `Engine`；其他情况进入 `BatchEngine`。
- 非 FIFO smoke 会打印 `prefill_policy=<label>`，便于确认实际配置。
- [test_generate_policy.py](../../../tests/test_generate_policy.py) 不再只测解析：用无张量 runner 实际调用 `run_generation()`，断言引擎参数和第一步计划：
  - `round_robin`：两个长度 8 的 prompt 首批 `2+2`；
  - `admit_first`：首批只有 A 的 4 个 token；
  - `round_robin_backfill`：A=1、B=100 时首批 `1+3`。

真实 NPU smoke（`round_robin_backfill`）：

```text
prefill_policy=round_robin_backfill

req-0: What is 1 plus 1? Answer briefly.
2

[eos; 2 output tokens; free KV slots 256/256]

req-1: What is a KV cache? Answer in one sentence.
 A KV cache is a memory structure that

[length; 8 output tokens; free KV slots 256/256]
```

## SCHED-010：准入、首次执行和首 token 分开

`drive_time()` 之前把请求第一次出现在 `run_batch()` 当成“准入”，会把 `admit_first` 下“已准入但没获预算”的等待误归为队列等待。

现在 `BatchEngine` 提供 `admission_observer`，在真正 reserve 槽位、状态转为 RUNNING 时报告 `admit`；基准在 `run_batch` 首次看到请求时记录 `first_execute`。报告分别给出：

- `enqueue_ms`、`admit_ms`、`queue_wait_ms`（准入前等待）；
- `admit_to_execute_ms`、`admit_to_execute_rounds`（准入后等待执行）；
- `ttft_ms` 仍从计划到达算，不因拆分而改变；
- `wait_rounds` 到准入为止，`max_stall_rounds` 仍从首次执行开始统计，并新增单独的准入后等待指标。

可控时钟测试：A 长 12、B 长 8、预算 4、step 100 ms。`admit_first` 下 B 在 0 ms 获得资源、300 ms 首次执行；FIFO 下 B 的等待归入准入前。真实主设置也体现了差异：FIFO 的 C 队列等待约 464.8 ms；`admit_first` 的 C 队列等待接近 0，但准入后等待约 546.3 ms。

等待原因分类（并发位 / KV 容量 / 队头 / 预算）**尚未实现**，本轮只拆了时间线，不声称已完成原因分类。

## SCHED-011：真实 Qwen3.5 logits

新增 [verify_fair_logits.py](../../../minideepinfer/verify_fair_logits.py)，用真实 Qwen3.5-0.8B、FP32、两个请求、分块 RR 和 RR+回填；每一步都对照一个独立 full-prefix 冷缓存 forward。

结果：

| 策略 | 步数 | 最大绝对差 | allclose | 输出 | 回收 |
| --- | ---: | ---: | --- | --- | --- |
| round_robin | 6 | 3.05176e-05 | True | A `[11,279,1558]`，B `[321,279,6937]` | 槽位/状态清空 |
| round_robin_backfill | 6 | 3.05176e-05 | True | 同上 | 槽位/状态清空 |

阈值 `atol=1e-4, rtol=2e-4`；报告：[fair-logits-npu.json](results/2026-12-09/fair-logits-npu.json)。

`test_fair_logits.py` 仍保留 CPU tiny Qwen2 的精确逐步对照；真实 Qwen3.5 检查由上面的脚本单独运行，正式计时和数值检查分开。

`test_qwen3_5` 的 9 项失败仍未关闭：当前环境 Transformers 5.5.3，项目固定参考要求 5.12.1。已在同一环境、`4312d3b` 的独立 worktree 复跑 `tests.test_qwen3_5`，结果同样是 **12 项中 5 failures + 4 errors**；这不是本轮调度修改新增的回归，但仍属于“参考环境受限”，没有放宽断言。

## SCHED-012：文档与指标口径

- [HARDENING.md](HARDENING.md) 的当前报告链接改为 [`results/2026-12-09/schedule-npu.json`](results/2026-12-09/schedule-npu.json)；2026-12-05/07 报告保留为历史。
- `p95_max_itl_ms` 改名为 `p95_per_request_max_itl_ms`，文档写明它是“每请求最大 ITL 的 p95”，不是所有 token 间隔混合后的 p95。
- 128 请求说明改为：约 6 s 集中到达、试验约 45–47 s，观察积压与排空，不是稳态低负载吞吐。
- 阶段状态区分“入口已接入”“数值回归完成”“阻塞原因已分类”；当前阻塞原因分类仍未完成。

## 当前结论

可以冻结为：

> 固定时间到达基准 + 可切换公平策略 + 入口真实生效 + 真实 Qwen3.5 logits 回归 + 已知收益/负收益边界。

仍需保留的边界：

- 高排队 128 请求下公平策略是负收益；
- 等待原因分类、p99、匹配 Transformers 5.12.1 的环境仍未完成；
- 回填/准入策略不是默认；FIFO 仍是默认。
