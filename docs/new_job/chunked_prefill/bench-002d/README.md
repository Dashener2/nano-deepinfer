# BENCH-002D SLO-001～004 最终报告

## 结论

本轮在当前 `b90a457` 主线、Qwen3.5-0.8B、FP32、单卡 Ascend 910C、greedy、禁用 EOS、CPU 单线程环境完成了 SLO-001～004。常驻 Decode 的 P95 ITL **没有达到 50.0 ms**。最低稳定配置是 Deadline 动态策略，5 次正式重复的 P95 ITL 为 60.10～63.18 ms，中位数 60.10 ms，最差间隔 69.61 ms。

历史 BENCH-002C 的 274 ms A 基线来自不同代码状态和运行环境，本轮不混用。当前版本重新测得 A 为 419.12 ms P95 ITL 中位数。所有结果使用本轮同卡、同权重、同 7 请求负载和同一计时口径。

## SLO-001 固定负载

负载严格复用 BENCH-002C。一个 8 输入、40 输出 Token 的常驻 Decode 请求在逻辑轮 0 注入。第 2、12、22 轮分别同时注入两个 96 输入、8 输出 Token 请求。总计 7 请求，584 输入 Token，88 输出 Token，预算 128，并发 3，KV 容量 512。每种配置独立初始化模型运行器、BatchEngine、KV 和请求。

| 配置 | 常驻 Decode P95 中位数 / 最差 ms | 最大 ITL 最差 ms | 吞吐 tok/s | 相对 A 损失 | 新请求 TTFT P95 ms | Goodput |
|---|---:|---:|---:|---:|---:|---:|
| A，关闭分块 | 419.12 / 423.19 | 436.24 | 19.14 | 0% | 827.28 | 35/35 |
| cap64 | 321.39 / 324.11 | 326.69 | 17.43 | 8.98% | 954.14 | 35/35 |
| cap1 | 62.88 / 65.31 | 69.79 | 3.11 | 83.77% | 26,764.86 | 5/35 |
| Deadline，cap1 上限 | 60.10 / 63.18 | 69.61 | 3.17 | 83.42% | 26,241.66 | 5/35 |

Goodput 按 TTFT ≤2 s 且 E2E ≤10 s 计算。所有请求输出长度、终态和 KV 回收均正确。cap1 和 Deadline 没有丢请求，但新请求等待显著增加，不能作为合格 SLO 方案。

原始结果见 [formal-A.json](formal-A.json)、[formal-cap64.json](formal-cap64.json)、[formal-cap1.json](formal-cap1.json)、[formal-deadline.json](formal-deadline.json)。第一次误用入口参数导致的四份 `slo004-*.json` 也保留，最终报告只使用显式 `--mode` 生成的 `formal-*.json`。

![P95 ITL 和吞吐](slo002d-summary.svg)

## SLO-002 分块预算扫描

预算固定 128，扫描 Prefill 上限 1、2、4、8、16、24、32、48、64，并保留 A 和无限额分块。[slo001-scan.json](slo001-scan.json) 保存完整原始数据。

| 上限 | Decode P95 中位数 ms | 吞吐 tok/s |
|---:|---:|---:|
| A | 444.39 | 17.93 |
| cap1 | 63.41 | 3.10 |
| cap2 | 67.79 | 5.37 |
| cap4 | 91.60 | 8.71 |
| cap8 | 108.63 | 12.53 |
| cap16 | 140.73 | 15.94 |
| cap24 | 169.14 | 17.21 |
| cap32 | 200.63 | 17.35 |
| cap48 | 261.42 | 17.61 |
| cap64 | 319.39 | 17.74 |
| 无限额分块 | 557.79 | 17.85 |

静态扫描没有找到合格点。cap1 最接近目标，但仍高于 50 ms，且吞吐下降约 84%。

## SLO-003 Deadline、动态预算与防饥饿

新增 `prefill_policy="deadline"`，默认路径和 FIFO 语义保持不变。策略先安排 Decode，再依据最近一次真实提交后的单调时钟、50 ms 目标、2 ms 安全余量和保守的 32 ms Decode 预测决定 Prefill 预算。连续让步最多 4 轮，超限后强制提交 1 个 Prefill Token，并在 `decision_observer` 记录 `deadline_fit`、`deadline_wait` 或 `forced_fairness`。

CPU 可控时钟测试覆盖了 Deadline 边界、预算不足、有限公平推进、空闲回退和资源回收。真实压力测试使用 6 组持续注入，Deadline P95 ITL 为 63.58 ms，吞吐 2.40 tok/s，说明新请求持续推进，但 SLO 仍未达标。

瓶颈证据是单次混合前向的固定设备执行开销。Deadline 将 Prefill 限制到 1 Token 后，常驻 Decode 的 39 个实际相邻间隔仍集中在约 60 ms，超 50 ms 的间隔不是少数异常值。继续收紧调度只能推高 TTFT 和吞吐损失，无法消除单次前向的固定成本。本轮没有修改精度、计时口径或删除正确性检查。

## SLO-004 正式验收

- A、cap64、cap1、Deadline 均各预热 2 次，正式 5 次。
- 每次重新初始化请求、KV、模型运行器和自适应状态。
- 每次记录常驻 Decode 的 39 个相邻间隔，并使用 `benchmarks.metrics.percentile` 的线性插值。
- 没有任何正式配置满足 5/5 次 P95 ≤50 ms。
- A 和 cap64 保持 35/35 Goodput。cap1 和 Deadline 只有 5/35 请求同时满足 TTFT≤2 s、E2E≤10 s。
- 所有模式均 `clean=true`、`lengths_ok=true`，输出 Token 数和终态正确。

未参与调参的 6 组压力测试也未达到 50 ms。当前最接近目标的 Pareto 点是 Deadline。当前吞吐最高的正确配置是 A，但其 P95 ITL 最差。cap64 是折中点，P95 仍远超目标，吞吐损失约 8.98%。

## 推荐与剩余问题

不建议合并 Deadline 作为默认策略。它没有满足 SLO，且吞吐损失约 83.4%，新请求 TTFT P95 超过 26 秒。cap64 也不满足目标，不能声称是合格折中。建议保留 Deadline 作为实验开关和防饥饿参考实现，下一轮若继续优化，应直接减少混合前向的设备固定开销或实现 Decode 与 Prefill 的硬件/执行流隔离。本轮没有扩展到多卡、其他模型或精度变更。

## 复现命令

```bash
set -eu
R=docs/new_job/chunked_prefill/bench-002d
PY=/usr/local/python3.11.15/bin/python3
MODEL=/workspace/round10_models/Qwen3.5-0.8B
$PY -B -m unittest tests.test_bench_002c
$PY -B -m benchmarks.bench_002d --model "$MODEL" --device npu:1 --output "$R/formal-A.json" --repeats 5 --mode A
$PY -B -m benchmarks.bench_002d --model "$MODEL" --device npu:1 --output "$R/formal-cap64.json" --repeats 5 --mode cap64
$PY -B -m benchmarks.bench_002d --model "$MODEL" --device npu:1 --output "$R/formal-cap1.json" --repeats 5 --mode cap1
$PY -B -m benchmarks.bench_002d --model "$MODEL" --device npu:1 --output "$R/formal-deadline.json" --repeats 5 --mode deadline
$PY -B -m benchmarks.report_002d
```
