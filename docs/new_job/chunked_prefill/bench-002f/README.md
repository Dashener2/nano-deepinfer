# BENCH-002F 最终收尾报告

## 总结

本轮保留 `feat/bench-002d@8a4c7f7`，合入 `nano/main@30f7e8d`，完成 SLO-011～016。最重要结论是，三请求纯 Decode 的 GDN 批量递推收益真实存在，但混合负载只有在 cap1/修复后 Deadline 下才能接近或达到 50 ms，吞吐代价约 83%。GDN 与静态分块、Deadline 的联合结果已分别测量，未把不同配置的最佳数字拼成一个方案。

## 结论表

|任务|状态|结论|
|---|---|---|
|SLO-011|PARTIAL|新入口和模式断言、纯 Decode 测试完成，完整 CPU 仍保留主线 Qwen3.5/Profiler 失败|
|SLO-012|PASS|无 Decode 时 Deadline 允许正预算，有限公平推进和尾部排空测试通过|
|SLO-013|PASS|三请求纯 Decode 独立 5 对，G1 P95 中位数 48.61 ms|
|SLO-014|PASS|G0/G1 × A/cap64/cap1/Deadline 联合消融完成|
|SLO-015|PARTIAL|G1+Deadline P95 48.36 ms，但吞吐 3.26 tok/s，损失约 83%|
|SLO-016|PARTIAL|真实 Qwen3.5 线性注意力投影子模块 Graph 捕获成功，整模型状态边界暂不捕获|

## SLO-013 纯 Decode 独立配对

固定三条不同 8 Token Prompt，同时完成 Prefill，每条生成 65 Token。每条请求独立记录 64 个 Decode ITL，预热两次，正式 AB/BA 五对。

|路径|P95 中位数|最差 P95|吞吐 tok/s|5 次达标|
|---|---:|---:|---:|---:|
|G0 原始递推|79.61 ms|81.30 ms|36.59|0/5|
|G1 批量 GDN|48.61 ms|49.47 ms|59.15|5/5|

G1 相对 G0 的纯 Decode 吞吐提升约 **61.7%**。三条请求的输出 Token 与 G0 一致，所有运行 clean 且 KV/线性状态回收通过。这是独立纯 Decode 结果，不能直接宣称混合负载同幅度提升。

原始记录见 [bench-002f-pure.json](bench-002f-pure.json)。

## SLO-014/015 混合联合消融

同一 BENCH-002C 主负载，固定 7 请求、584 输入、88 输出，FP32，单卡 910C，预热两次，正式五次。

|执行/调度|P95 ITL 中位数|吞吐 tok/s|结论|
|---|---:|---:|---|
|G0 + A|约 415 ms|18.95|原始混合基线|
|G1 + A|449.02 ms|20.18|吞吐略高，延迟退化|
|G1 + cap64|309.37 ms|20.91|吞吐较高，延迟仍差|
|G1 + cap1|47.35 ms|3.25|接近目标，吞吐损失约 83%|
|G1 + Deadline|48.36 ms|3.26|达到方向目标，吞吐损失约 83%|

G1 在主负载中真正命中批量 GDN 的纯 Decode 轮。Prefill 混合轮和冷状态会回退原路径。G1+Deadline 是本轮最接近 50 ms 的混合配置，但新请求 TTFT 和 Goodput 代价很大，因此不建议默认启用。

## SLO-012 Deadline 修复

修复前的预算公式会将正常预算计算为零。现在 Decode 已被安排后，不再重复扣除 Decode 预测成本。无活动 Decode 时使用有效总 Prefill 预算，连续等待请求按等待轮数推进，达到上限后强制公平推进。

CPU 可控时钟覆盖无 Decode、正预算、预算不足、多个期限、取消、恢复和资源回收。真实运行中 Deadline 仍主要命中小块预算，结果与 cap1 接近。该修复解决了逻辑错误，但没有消除混合前向固定成本。

## SLO-016 Graph 捕获

静态简单张量和真实模型子模块均完成探测。

- Ascend `NPUGraph` 静态张量 A→B 重放正确，约 0.73 ms
- 真实 Qwen3.5 `layers.0.linear_attn.in_proj_qkv` 使用真实权重和真实设备捕获成功
- A→B 输入更新后的重放与 Eager 输出一致
- 完整 ModelRunner 暂不捕获，原因是 KV 写入地址、GDN `linear_states`、请求取消、槽位复用均为动态状态

真实子模块证据见 [bench-002f-graph-real.json](bench-002f-graph-real.json)。没有把子模块捕获结果写成整模加速。

## SLO-011 回归

BENCH-002C 调度相关测试为 7/7 通过。完整 CPU 回归为 402 项，396 项通过，5 项失败，9 项错误，2 项跳过。残留失败仍集中在主线已有的 Qwen3.5 参考适配和 Profiler 审计路径，本轮保留完整日志，没有删除测试或放宽容差。

[bench-002f-cpu-final.txt](bench-002f-cpu-final.txt)

## 最终建议

- 推荐合并 GDN 批量递推作为独立可选开关，它在纯 Decode 有稳定收益，但混合负载需要配合调度评估。
- 不推荐默认启用 G1+Deadline，因为 P95 虽接近 50 ms，吞吐损失约 83%，新请求等待代价过大。
- G1+cap64 是更均衡的吞吐方案，但 P95 仍约 309 ms，不能称为 SLO 方案。
- 完整 ModelRunner Graph 需要围绕动态 KV 和线性状态建立更小的状态安全捕获边界。

## 复现命令

```bash
set -eu
R=docs/new_job/chunked_prefill
MODEL=/workspace/round10_models/Qwen3.5-0.8B
PY=/usr/local/python3.11.15/bin/python3
$PY -B -m unittest tests.test_bench_002c tests.test_bench_002f
$PY -B -m benchmarks.bench_002f --model "$MODEL" --device npu:1 --output "$R/bench-002f-pure.json" --repeats 5 --warmup 2
$PY -B -m benchmarks.bench_002d --model "$MODEL" --device npu:1 --output "$R/bench-002f-g1-A.json" --repeats 5 --mode A
QWEN35_GDN_BATCHED=1 $PY -B -m benchmarks.bench_002d --model "$MODEL" --device npu:1 --output "$R/bench-002f-g1-cap64.json" --repeats 5 --mode cap64
QWEN35_GDN_BATCHED=1 $PY -B -m benchmarks.bench_002d --model "$MODEL" --device npu:1 --output "$R/bench-002f-g1-cap1.json" --repeats 5 --mode cap1
QWEN35_GDN_BATCHED=1 $PY -B -m benchmarks.bench_002d --model "$MODEL" --device npu:1 --output "$R/bench-002f-g1-deadline.json" --repeats 5 --mode deadline
$PY -B -m benchmarks.bench_002e_graph --model "$MODEL" --device npu:1 --output "$R/bench-002f-graph-real.json"
```
