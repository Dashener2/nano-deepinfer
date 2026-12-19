# Nano-DeepInfer

**简体中文** · [English](README.en.md)

**面向 Ascend 910C 的大模型推理与性能分析项目** · Python 3.10+ · PyTorch · CANN · [Apache-2.0](LICENSE)

[快速开始](#快速开始) · [专家并行](#双卡专家并行) · [调度实验](#每轮应该给-prefill-多少预算) · [性能分析](#从请求追到设备算子) · [实验档案](docs/new_job/README.md) · [Dense 验收](docs/new_job/final_validation/final_report.md) · [代码来源](#代码来源)

Nano-DeepInfer 是面向昇腾 910C 的推理引擎，参照 [DeepInfer](https://github.com/deepseek-ai/DeepInfer) 的执行架构，用同一套调度器和模型执行接口运行两种预训练模型。

| 模型 | 研究问题 | 实测取舍 |
| --- | --- | --- |
| Qwen3.5-0.8B | 两次 Decode 之间可以插入多少 Prefill 工作？ | 在合成混合负载下，每轮 Prefill 上限设为 64 个 token，常驻请求 P95 ITL **缩短 41.5%**，总吞吐下降 2.8%。 |
| Qwen1.5-MoE-A2.7B | 把专家分到两张 NPU 上能节省多少空间？ | **每卡权重占用降低 43.5%**。三组短负载中，双卡全局吞吐均低于单卡。 |

## 双卡专家并行

模型共 24 层，每层从 60 个路由专家中为每个 token 选择 4 个。固定分片时，Rank 0 持有专家 0～29，Rank 1 持有专家 30～59。两侧各自保留 Attention 和门控共享专家，独立管理请求与 KV Cache。引擎通过 [HCCL All-to-All](minideepinfer/models/qwen2_moe.py) 将 token 发往专家所在设备，再将结果送回原设备加权合并。

![双卡每卡权重占用 16.17 GB，两卡合计 32.35 GB。三组短负载中单卡吞吐均较高。](docs/assets/nano-moe.svg)

[权重清单](docs/new_job/moe_eplb/qwen15/ep.json)显示，单卡完整权重占 28.63 GB，分片后每卡占 16.17 GB。由于部分参数需要复制，两卡合计占 32.35 GB。这里只统计 BF16 权重。吞吐图按场景对照[单卡 3 次中位数](docs/new_job/moe_eplb/qwen15/round07/moe031/single.json)和[双卡 1 次记录](docs/new_job/moe_eplb/qwen15/round07/moe031/ep.json)，样本量不足以估算稳定的加速比。

**正确性范围**　在 [MOE-030](docs/new_job/moe_eplb/qwen15/EP_REPORT.md) 的两个固定前缀上，双卡与单卡 logits 完全一致。没有本地请求的 Rank 仍完成了 374 次远程专家调用。后续扩大到 32 个请求时，[固定分片](docs/new_job/moe_eplb/qwen15/round08/moe038/fixed-1.json)和[加载副本后固定路由](docs/new_job/moe_eplb/qwen15/round08/moe038/replica-fixed.json)生成的序列彼此相同，但均有 4 条与单卡参考分叉。原因待定位，副本策略仍处于实验阶段。

## Qwen3.5-0.8B 实验结果

![调度、批量、缓存格式及计算精度的延迟、吞吐与内存对照](docs/assets/nano-performance.svg)

每组使用独立的实验条件。图中每列从零起算，按该列最大值缩放。批量实验取 5 次中位数，其他三组取 3 次。

| 实验 | 主要结果 | 代价与适用范围 |
| --- | --- | --- |
| [Chunked Prefill 上限](docs/new_job/chunked_prefill/bench-002c/README.md) | 每轮 Prefill 上限设为 64，常驻请求的 P95 token 间隔从 345.0 降至 201.8 ms，**缩短 41.5%** | 合成混合负载，三次中位数。总吞吐从 27.80 降至 27.03 tok/s，新请求首 token 更晚 |
| [INT8 KV 缓存](docs/new_job/public_benchmarks/bench-004b/README.md) | 2048 token、并发 1，按头量化使总缓存从 68.02 降至 31.64 MiB，**节省 53.5%** | FP32 计算、固定后续输入。进程峰值 allocated 仅降 1.14%，Decode 从 30.07 降至 28.27 tok/s |
| [同步批处理](docs/new_job/profiling_optimization/prof-002/README.md) | 输入 64、输出 65，批量从 1 增到 3，稳态总吞吐从 29.82 增到 52.50 tok/s | 单请求 P95 token 间隔由 33.68 增至 57.62 ms |
| [低精度推理](docs/new_job/profiling_optimization/prof-004/README.md) | 单请求输入 128、输出 65，BF16 和 FP16 的进程峰值 allocated 均比 FP32 低约 48.5% | 首批稳态吞吐 FP32 / BF16 / FP16 分别为 30.96 / 26.58 / 25.81 tok/s。各精度分进程测量，未逐次交替 |

## 每轮应该给 Prefill 多少预算？

固定每轮总预算 128。一个请求正在逐 token 生成，此时同时加入两个长度为 96 的提示词 A、B。[逐轮记录](docs/new_job/chunked_prefill/bench-002c/results/2026-12-17/formal-groups3-candidate.json)显示，分块策略改变了在这一轮等待计算完成的时间。

| 同一轮的工作 | Decode | A 的 Prefill | B 的 Prefill | 常驻请求 P95 ITL |
| --- | ---: | ---: | ---: | ---: |
| 整段准入 | 1 | 96 | 等待 | 274.4 ms |
| 分块，使用剩余预算 | 1 | 96 | 31 | 345.0 ms |
| 分块，Prefill 上限 64 | 1 | 64 | 等待 | 201.8 ms |

ITL 是相邻两次 token 交付之间的时间，表中 P95 取整段生成的间隔分布。限制每轮 Prefill 可以减少已有请求的停顿，但首组 A 的首 token 延迟（TTFT）从 347.4 增至 393.5 ms。这个上限适合作为延迟敏感场景的候选配置，尚未设为通用默认值。

### 用公开到达轨迹复核调度行为

[Azure 轨迹实验](docs/new_job/public_benchmarks/2026-12-17_bench002b_analysis.md)保留 Code 与 Conversation 的到达时间和长度信息，用固定种子生成 token IDs。主窗口筛选了上下文不超过 192、生成长度不超过 32 的请求。84 组配置各重复 3 次，共 32,256 个请求实例，包含同一负载的多次回放。

固定总预算 16、并发上限 3、缓存容量 512，在 Code 高载主窗口中，轮转调度比 FIFO 多执行了 37 次前向计算（872 → 909），吞吐从 24.20 降至 21.92 tok/s。此时两者都没有 KV 准入阻塞。把预算改成 32 后，轮转吞吐反超 FIFO，但两者均低于原来的 FIFO。这组结果说明选择策略时还需要同时指定预算与负载。

[逐组 CSV](docs/new_job/public_benchmarks/results/2026-12-16/bench002b/summary.csv) · [预算与 P95 ITL](docs/new_job/public_benchmarks/results/2026-12-16/bench002b/budget-p95-itl.svg) · [准入等待](docs/new_job/public_benchmarks/results/2026-12-16/bench002b/admission-wait.svg)

## 从请求追到设备算子

![请求调度与回收、双卡专家派发与返回、独立计时与性能采集](docs/assets/nano-architecture.svg)

- [调度器](minideepinfer/batch_engine.py)记录准入决策，区分并发已满、KV 不足和预算不足。仅看轮末空闲槽位无法判断哪个请求被阻塞。
- [时间回放](minideepinfer/benchmark_arrivals_time.py)与[指标计算](benchmarks/metrics.py)将计划到达、实际交付及终态联系起来。达标吞吐只统计在指定延迟门槛内成功完成的请求。
- [设备时间线](docs/new_job/profiling_optimization/prof-003/README.md)中 MatMul、Mul 和 ReduceSum 分别占累计设备任务时长的 31.75%、24.22% 和 10.46%。完整采集使短用例墙钟时间增加约 53%，因此正式计时关闭采集。回读路径的差异落在重复波动内，最长设备间隙仍需逐轮关联。

## 快速开始

### CPU 演示

只需 Python 3.10+。演示使用数字运算模拟采样，检查请求终止和缓存回收。

```bash
git clone https://github.com/Dashener2/nano-deepinfer.git
cd nano-deepinfer
python -m minideepinfer
```

最后应看到 `Free slots: 8/8`。接着可阅读 [Engine](minideepinfer/engine.py)、[批处理教程](docs/BATCHING.md)和[请求状态示例](docs/WALKTHROUGH.md)。

### Ascend 单设备回放

在已配置匹配的 CANN、torch_npu、PyTorch 和 Transformers 的 Linux 环境中运行。先按[单卡环境说明](docs/new_job/ascend_baseline/README.md)准备本地权重，替换模型目录，核实当前进程可见的设备号。以下只执行一个冻结窗口的四策略对照。

```bash
export MODEL_DIR=/path/to/Qwen3.5-0.8B
export OMP_NUM_THREADS=1
python -B -m benchmarks.public_bench --model "$MODEL_DIR" \
  --workload docs/new_job/public_benchmarks/results/2026-12-16/workloads/azure-code-high-128.json \
  --dataset code --load high --device npu:0 --repeats 3 \
  --capacity 512 --max-num-seqs 3 --token-budget 16 \
  --output outputs/code-high.json
```

单请求稳态 Decode 只计首个到最后一个 token 的交付窗口。混合回放包含到达、排队和排空。两者分母不同，均为离线引擎测量，不能外推 HTTP 服务延迟。

### MoE 单卡生成

使用 Base 模型原始权重目录，包含 8 个 safetensors 分片和分词器。双卡 HCCL 验证见[复现命令](docs/new_job/moe_eplb/qwen15/EP_REPORT.md)。

```bash
python -B -m minideepinfer.generate --model /path/to/Qwen1.5-MoE-A2.7B \
  --device npu:0 --dtype bfloat16 --raw --prompt 'The capital of France is' \
  --max-new-tokens 16
```

### 离线复核

使用完整 Git 历史克隆，在仓库根目录运行。图表脚本只依赖 Python 标准库，精度报告还会核对历史提交中的源码哈希。

```bash
python scripts/render_nano_overview.py
python -m unittest tests.test_prof_precision_report
```

[分块逐轮记录](docs/new_job/chunked_prefill/bench-002c/) · [算子热点图](docs/new_job/profiling_optimization/prof-003/top-ops.svg) · [固定前缀的数值分叉](docs/new_job/profiling_optimization/prof-004/results/2026-12-17/divergence.json)

## 更多实验

- [LongBench v1 子集](docs/new_job/public_benchmarks/bench-004/BENCH-004-report.md)覆盖中英文检索和问答，80 个样本、三种缓存格式。CPU 质量评测和 NPU 性能实验分别报告，保留截断与证据丢失统计。
- [PD 分离](docs/new_job/pd_disaggregation/PROCESS_1P1D.md)通过主机中转 KV 和递推状态，验证进程间交接、请求取消与容量拒绝。[早期 MoE 实验](docs/new_job/moe_eplb/README.md)使用合成路由研究专家放置。

## 代码来源

Nano-DeepInfer 从 [mini-deepinfer 的 f6d8acc 版本](https://github.com/AkiYangDev/mini-deepinfer/tree/f6d8acc)起步，沿用 `minideepinfer` 包名及基础引擎、模型执行和教学材料。本仓库的扩展集中在混合调度策略、可复现评测、Ascend 性能分析、量化与分布式实验。具体实现可按[项目开发记录](docs/new_job/README.md)与[DeepInfer 源码映射](docs/SOURCE_MAP.md)对照。

[上游教学路径](docs/LEARNING_PATH.md) · [原版首页与运行示例](https://github.com/Dashener2/nano-deepinfer/blob/7619be7/README.md) · [来源与第三方说明](docs/REFERENCES.md) · [许可证](LICENSE)
