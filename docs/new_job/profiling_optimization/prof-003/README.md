# PROF-003：CPU–NPU 等待、阶段计时与算子热点归因

**简历事实陈述**：在 Ascend 910C 上使用 Qwen3.5-0.8B FP32 对单请求 Decode 和混合调度回放做 PROF-003 时间线归因，修正采集计时口径，量化 Matmul/逐元素算子热点与设备间隙，并用关闭采集的最小 A/B 验证同步回读路径没有可冒称的加速。

## 问题

`PROF-001` 旧报告把 timeline 模式的 prefill 阶段时间与 light 模式的总墙钟混写，导致阶段和看起来超过总耗时。同时需要回答：Qwen3.5 单请求 Decode 和混合回放中，设备计算、算子热点、主机调度/输入准备/同步回读分别占多少；`ModelRunner` 的 `.item()`、`.tolist()` 与显式同步是否值得优化。本轮不进入融合 kernel、图模式、PD 或新数据集。

## 方法与环境

- 设备：共享 `npu-eval` 容器，`ASCEND_RT_VISIBLE_DEVICES=4`，容器内逻辑 `npu:0`，实际物理 NPU 4（共享环境诊断性实测；独立 `nano-prof-infra` ACL 仍为 `507899 Resource_Busy`，保留现场未修改）。
- 模型：`/tmp/pd-qwen-model`，Qwen3.5-0.8B，FP32、greedy、EOS 关闭，单请求/短混合窗口。
- 软件：Python 3.11.15、torch 2.10.0+cpu、torch_npu 2.10.0、CANN 9.0.0。
- 模式：`off`（默认无事件）、`light`（命中 request/round 的 host monotonic 阶段事件）、`timeline`（Ascend profiler + Chrome trace）。
- 原始文件：`/home/daizijian/shener/experiment_outputs/nano-prof-infra/prof003/`；大 trace 不入 Git，清单/哈希见本目录 `raw-manifest.json` 和 `prof-001/device-summary.json`。

## 计时矛盾修正

13 token prompt、8 token output 的旧运行：off/light/timeline 墙钟为 535.95/573.25/1317.92 ms。真实事件数为 1 prefill + 7 decode + 1 commit；light 阶段和 572.97 ms、timeline 阶段和 796.95 ms。旧 Markdown 把 timeline 的 prefill 433.78 ms 与 light 的 573.25 ms 混用，现撤回该数字；timeline 阶段和与墙钟的差值包含 profiler 启动/停止、同步和导出解析，不是模型阶段耗时。

## 128-token Prompt / 65-token 输出的重复采集

先真实执行一次 `ModelRunner` 预热（warmup 1），再交替重复 off/light/timeline 3 次；每模式 66 个阶段事件（1 prefill + 64 decode + 1 commit），全部输出 65 token 完全一致，`clean=true`。

| 模式 | 墙钟中位（范围）ms | 相对 off | 阶段和/并集中位 ms | 预热中位 ms |
|---|---:|---:|---:|---:|
| off | 2526.88 (2505.73–2608.94) | — | 0 / 0 | 285.64 |
| light | 2570.59 (2515.15–2583.47) | +1.73% | 2569.49 / 2569.49 | 296.72 |
| timeline | 3875.99 (3810.62–3943.17) | +53.39% | 3369.22 / 3369.22 | 299.32 |

light 的阶段区间互不重叠，区间并集等于阶段和，并小于墙钟；timeline 墙钟与阶段和相差约 506.77 ms，属于采集/导出开销。重复运行使用不同随机/进程调度波动，正式性能数字只取 off 组。详细逐次值在 `results.json`。

## 混合调度短窗口

固定冻结 Azure Code 高载 workload 的前 6 条请求（workload SHA `e2a5c748...`），容量 512、并发 3、预算 16、chunked prefill，使用 `drive_time` 记录真实轮次：

| 策略 | 请求数 | 轮数 | prefill/decode 轮数 | 混合轮 | 墙钟 ms | 阶段和 ms | 最大单轮 ms | clean |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| FIFO | 6 | 42 | 42 | 25 | 3212.79 | 3207.72 | 330.14 | true |
| round_robin | 6 | 49 | 49 | 19 | 3499.84 | 3493.47 | 325.36 | true |

两策略完成相同 408 prefill token、71 decode token，FIFO 少 7 个调度轮且墙钟约低 8.2%。这可与 BENCH-002B 中高载 round_robin 退化的方向交叉验证。另有 4 请求 FIFO timeline 时间线（`mixed-code-fifo-timeline.json`）保存了 41 个 `run_batch` 阶段和 422 MB trace，用于事件关联；其导出/解析不计入正式性能结果。

## 设备热点与等待证据

从 `timeline` 128/65 trace 的 `op_summary` 汇总（总任务时长 833,811.95 us；这是设备任务累计，不是墙钟）：

| 排名 | 设备算子 | 次数 | 累计 us | 占累计任务时长 |
|---:|---|---:|---:|---:|
| 1 | `aclnnMatmul_MatMulCommon_MatMulV2` | 12,716 | 264,776.35 | 31.75% |
| 2 | `aclnnMul_MulAiCore_Mul` | 41,556 | 201,951.48 | 24.22% |
| 3 | `aclnnReduceSum_ReduceSumOpAiCore_ReduceSum` | 9,360 | 87,221.78 | 10.46% |
| 4 | `aclnnMul_SliceAiCore_Slice` | 11,160 | 50,365.17 | 6.04% |
| 5 | `aclnnAdd_AddAiCore_Add` | 12,432 | 39,380.07 | 4.72% |
| 6 | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 5,372 | 23,391.87 | 2.81% |
| 7 | `aclnnPowTensorScalar_PowsAiCore_Pows` | 7,820 | 18,914.90 | 2.27% |
| 8 | `aclnnAdds_AddAiCore_Add` | 13,192 | 16,519.48 | 1.98% |
| 9 | `aclnnMatmul_TransposeAiCore_Transpose` | 840 | 13,375.20 | 1.60% |
| 10 | `aclnnCat_ConcatD_ConcatD` | 2,924 | 12,691.06 | 1.52% |

CPU trace 事件约 2.43M；CPU 侧累计较靠前的 `aten::mul`、`aten::add`、`empty_tensor`、`aten::linear`、`aten::matmul` 等存在嵌套/重叠，不能相加为墙钟。设备任务最大间隙约 57.70 ms、次大 25.21 ms（`aclnnMul → aclnnMatmul`、`aclnnCat → aclnnMul`）；`op_summary` 没有 request/round 字段，不能直接把其时间与 host 阶段时间相减，只能定位“设备任务之间出现长主机等待间隙”，下一步需在带 round 的事件时间线中补映射。可确认的代码路径包括：

- `minideepinfer/model_runner.py:175`：单步采样 `argmax().item()`；
- `minideepinfer/model_runner.py:215`：`run_batch` 使用 `torch.stack(...).argmax(-1).tolist()` 回读批量 token；
- `minideepinfer/model_runner.py:218`：`run_batch` 的 `finally` 显式 `synchronize()`；
- `minideepinfer/benchmark_arrivals_time.py`：`drive_time` 在 `run_batch` 边界观测调度、准入、首 token 与提交。

## 最小单变量验证：`.item()` vs `.tolist()` 路径

关闭 Profiling，固定 128/65、同一模型与输入、每模式 3 次、真实预热；两种路径都保留必要的设备同步，只改变 Decode token 回读接口：`item` 使用 `forward_batch` 后 `.argmax().item()` + 显式同步；`run_batch` 使用 `runner.run_batch` 的 `tolist()` 回读。输出 token 完全一致，`clean=true`。中位墙钟 `item=2567.49 ms`、`run_batch=2519.43 ms`；差异约 1.9%，落在重复波动范围，不能宣称加速。当前证据更支持“显式同步/主设备边界等待是待定位成本；单纯替换 `.item()`/`.tolist()` 不足以证明优化收益”。

## 结论与优化空间

1. **主要计算热点**：Matmul、Mul、ReduceSum、Slice、Add 合计占设备任务累计的大头，说明小批量 Decode 的逐层小算子和中间张量搬运是设备侧主要成本；本轮不实现算子融合/图模式，只提出下一轮候选。
2. **主机边界**：批处理路径每轮 `run_batch` 末尾显式同步并回读 token；单步路径每步 `.item()` 后同步。时间线有 57.7 ms 级设备间隙，但 op summary 无 round 关联，不能精确归因所有间隙。
3. **调度**：混合短窗口中 FIFO 比 round_robin 少 7 轮、墙钟低约 8.2%；和 BENCH-002B 的高载退化方向一致，但此处只有一个 6 请求窗口，不能外推。
4. **采集代价**：light 几乎不改变墙钟；timeline 增加约 53% 墙钟及数分钟导出解析（3 次运行），不适合作为正式性能测量。
5. **下一步**：优先做带 round 的 CPU/NPU 对齐事件（需要事件级时间同步或明确的 host-side submit timestamp）与单请求 Decode 的算子融合候选；不在本轮实现。

## 复现命令

```bash
# 环境：npu-eval，物理 4；容器内逻辑 npu:0
docker cp . npu-eval:/tmp/prof-work
docker exec -e ASCEND_RT_VISIBLE_DEVICES=4 -e OMP_NUM_THREADS=1   -e PYTHONPATH=/tmp/prof-work -w /tmp/prof-work npu-eval   python3 -B -m benchmarks.profiling.real_smoke --model /tmp/pd-qwen-model   --device npu:0 --mode light --prompt-tokens 128 --max-new-tokens 65   --warmup 1 --output /tmp/prof-results-128/light.json
docker exec -e ASCEND_RT_VISIBLE_DEVICES=4 -e OMP_NUM_THREADS=1   -e PYTHONPATH=/tmp/prof-work -w /tmp/prof-work npu-eval   python3 -B -m benchmarks.profiling.mixed_smoke --model /tmp/pd-qwen-model   --device npu:0 --workload docs/new_job/public_benchmarks/results/2026-12-16/workloads/azure-code-high-128.json   --policy fifo --count 6 --output /tmp/prof-mixed-fifo.json
```
