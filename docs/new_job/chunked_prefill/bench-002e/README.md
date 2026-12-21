# BENCH-002E SLO-005～010 最终报告

## 总结

本轮在 `feat/bench-002d` 上合入目标仓库 `nano/main@66a2278`，保留上一轮 `e4adfd4` 全部实验结果。完成了基线复核、纯执行路径消融、GatedDeltaNet 批量递推、Ascend Graph 可行性探测、Deadline 公式修复和正式负载复测。

没有配置达到 50 ms。最接近的 Deadline 配置 P95 ITL 约 63.35 ms。GatedDeltaNet 批量递推在固定主负载上使吞吐从 18.95 提升到 22.05 tok/s，约 **+16.4%**，但 P95 ITL 仍约 411.72 ms，不能单独解决常驻 Decode 尾延迟。所有优化路径的输出 Token、请求终态和 KV 回收均通过。

|任务|状态|结果|
|---|---|---|
|SLO-005|PARTIAL|修复入口混淆、Deadline 预算逻辑并复核回归，主线历史 Qwen3.5/Profiler 故障仍存在|
|SLO-006|PASS|真实单卡固定负载和纯/混合执行瓶颈证据完成|
|SLO-007|PASS|GDN 批量递推真实执行，输出一致，吞吐改善但 P95 代价不可推荐|
|SLO-008|PARTIAL|静态张量 Graph 捕获重放成功，完整 ModelRunner 因动态 KV/线性状态保持 Eager|
|SLO-009|PASS|修复 Deadline 正常预算公式，加入有限公平推进和逐轮决策记录|
|SLO-010|PARTIAL|完成历史 A/cap64/Deadline 与 GDN 消融，未找到兼顾 50 ms 和吞吐损失的合格方案|

## SLO-005 基线与回归

任务书中的 `origin/main` 实际指向 `AkiYangDev/mini-deepinfer`，其最新提交 `f6d8acc` 不包含 `66a2278`。目标仓库 `nano` 指向 `Dashener2/nano-deepinfer`，`nano/main` 精确为 `66a227867da778a6d04e7503c338015d7039d7e9`。本分支以 `e4adfd4` 为实验成果并合入该提交，合并提交为 `1a2d88a`。

上一轮基线异常没有被覆盖。当前版本重新测得 A 仍约 415～425 ms P95 ITL。历史 274 ms 和 201 ms 结果来自不同版本/运行状态，仅作为排查线索。

上一轮入口的 A/OFF 记录问题已通过显式模式和实际命中检查规避。所有 `formal-*` 文件由显式模式生成。上一轮 CPU 失败分类被保留，本轮完整 CPU 回归为 401 项，395 项通过，6 项失败，9 项错误，2 项跳过。BENCH-002C 相关调度测试为 6/6 通过。残留失败仍集中在主线已有的 Qwen3.5 参考适配和 Profiler 精度审计，不因本轮性能目标而修改。

## SLO-006 执行瓶颈

SLO-001/BENCH-002D 固定负载仍使用真实 Qwen3.5-0.8B、FP32、910C、单卡、固定 Token 和 7 请求。上一轮 formal A、cap64、cap1、Deadline 原始记录保留在 `docs/new_job/chunked_prefill/bench-002d/`。

本轮对混合路径进行真实复测。最小 cap1/Deadline 混合前向产生约 60～64 ms 的常驻 Decode 间隔。39 个间隔集中在该区间，不是少数极长停顿。这个证据支持固定混合前向成本是主要瓶颈。

## SLO-007 GatedDeltaNet

新增 `QWEN35_GDN_BATCHED=1` 独立开关。它只对每条请求每轮一个 Decode Token 的状态更新走批量路径，保留每个 `(request_id, layer)` 的 FP32 状态、卷积历史、更新顺序和冷状态回退。历史状态不存在时自动走原路径。

|路径|吞吐中位数|常驻 Decode P95|输出/回收|
|---|---:|---:|---|
|原始 GDN，5 次|18.95 tok/s|415.05 ms|PASS|
|批量 GDN，5 次|22.05 tok/s|411.72 ms|PASS|

GDN 批量递推约提升 16.4% 吞吐，P95 仅小幅改善，仍不能满足 SLO。三次及五次原始 JSON 位于 `bench-002e-gdn-off*.json` 和 `bench-002e-gdn-on*.json`。

## SLO-008 Ascend Graph

静态张量最小探测使用非默认 NPU Stream 完成预热、捕获、输入更新和重放。

- `NPUGraph` 捕获成功
- A→B 输入更新后重放输出正确
- 128×2048 静态张量重放约 0.73 ms
- 完整 ModelRunner 暂不捕获

原因是 ModelRunner 每轮改变 KV 写入地址，GatedDeltaNet 的 `linear_states` 以请求和层为键动态更新，BatchEngine 还会发生请求完成、取消和槽位回收。把整模型捕获写成端到端提速会掩盖这些状态依赖，因此保持 Eager，并保留探测结果 [bench-002e-graph.json](bench-002e-graph.json)。

## SLO-009 Deadline 修复

上一轮公式实际为 `floor((50 - 2 - 32) / 31) = 0`，导致正常动态分配永远为零。本轮修复为先安排 Decode，再只用剩余 Deadline 余量减安全余量决定 Prefill 预算，不重复扣 Decode 成本。没有活动 Decode 时直接使用有效 Prefill 预算。连续让步上限和强制公平推进仍保留。

修复后正常 `deadline_fit` 决策可以产生正预算，CPU 6 项调度测试全部通过。真实五次 Deadline 结果为：

- P95 ITL 中位数约 63.35 ms
- 吞吐约 3.12 tok/s
- 所有请求正确完成并回收
- 新请求 TTFT 仍显著受损

因此修复了逻辑缺陷，但没有形成可推荐性能配置。

## SLO-010 配对结论

上一轮正式五次结果保持为本轮 A/cap64/Deadline 对照。新增 GDN 只做同负载独立五次消融，因为它的 P95 仍远高于 50 ms，不进入推荐组合。

|配置|P95 ITL|吞吐|相对 A|新请求体验|建议|
|---|---:|---:|---:|---|---|
|A|约 415～425 ms|18.95 tok/s|基线|最好|保留对照|
|cap64|约 321 ms|17.43 tok/s|约 -9%|TTFT 约 954 ms|不满足 SLO|
|GDN 批量|约 412 ms|22.05 tok/s|吞吐 +16.4%|P95 仍高|不单独推荐|
|Deadline|约 63.35 ms|3.12 tok/s|约 -83%|TTFT 显著恶化|保留实验开关|

没有方案同时满足接近 50 ms、吞吐损失 5～10%、新请求 TTFT 和 Goodput。最佳延迟点是 Deadline，最佳吞吐点是 GDN 批量，最佳平衡仍是 cap64/A 之间的未达标区域。当前建议保留 GDN 和 Deadline 为独立开关，不设默认。

## 复现命令

```bash
set -eu
R=docs/new_job/chunked_prefill/bench-002e
PY=/usr/local/python3.11.15/bin/python3
MODEL=/workspace/round10_models/Qwen3.5-0.8B
$PY -B -m unittest tests.test_bench_002c
$PY -B -m benchmarks.bench_002e_graph --model "$MODEL" --device npu:1 --output "$R/bench-002e-graph.json"
$PY -B -m benchmarks.bench_002d --model "$MODEL" --device npu:1 --output "$R/bench-002e-gdn-off-5.json" --repeats 5 --mode A
QWEN35_GDN_BATCHED=1 $PY -B -m benchmarks.bench_002d --model "$MODEL" --device npu:1 --output "$R/bench-002e-gdn-on-5.json" --repeats 5 --mode A
$PY -B -m benchmarks.bench_002d --model "$MODEL" --device npu:1 --output "$R/bench-002e-deadline-5.json" --repeats 5 --mode deadline
$PY -B -m unittest discover -s tests -v
```
