# 低比特 KV Cache：INT8 全注意力 KV 的收益与边界

[返回实验目录](../README.md) · [上一项：PD 分离](../pd_disaggregation/README.md) · [下一项：MoE/EPLB](../moe_eplb/README.md) · [源码映射](../../SOURCE_MAP.md)

目标是先做一条完整、可验证的 INT8 KV 路径，而不是直接追极限压缩：写入时对称量化，读取时反量化，然后对照 FP32 的 logits、输出 token、实际缓存字节和 decode 时延。

## 实现

改动集中在 [tensor_cache.py](../../../minideepinfer/tensor_cache.py)：

- 仅量化**完整注意力层**的 K/V。Qwen3.5 的 6 个 full-attention 层使用 INT8；18 个线性注意力层的卷积窗口和递推矩阵仍为 FP32。
- 按“每 token、每 KV head”计算对称 scale：`scale = max(|x|) / 127`，存 `int8` 值和 FP32 scale。
- 写入时 K 已完成 RoPE；读取时 `int8 -> dtype` 后乘 scale，再进入 attention。
- K/V 各有一份 scale；存储从 4 字节/元素降到约 1.03 字节/元素（含 scale 开销）。
- [hybrid_cache.py](../../../minideepinfer/hybrid_cache.py) 和 [model_runner.py](../../../minideepinfer/model_runner.py) 增加 `quantize_kv` 开关，默认关闭，原路径不变。
- [benchmark_kv_quant.py](../../../minideepinfer/benchmark_kv_quant.py) 对照 FP32/INT8 的固定 logits、生成输出、缓存字节和耗时。

## 实测结果

Qwen3.5-0.8B，单 Ascend，FP32，prompt 128 token，输出 24 token，容量 256，3 次重复，greedy，关闭 EOS。

| 指标 | FP32 | INT8 | 变化 |
| --- | ---: | ---: | ---: |
| 完整注意力 KV 分配 | 6,291,456 B | 1,597,440 B | **3.94× 更小** |
| 加上线性注意力状态的总活跃缓存 | 26,492,928 B | 21,798,912 B | **1.22× 更小** |
| 固定 prompt 的 logits 最大绝对差 | — | 0.1503 | 平均 0.0234 |
| 固定 prompt 的 top-1 一致率 | — | 100% | — |
| 24 token 输出 | 基准 | 与 FP32 完全一致 | 3 次重复均一致 |
| 端到端耗时（含 prefill+24 decode） | 1072.1 ms | 1116.5 ms | **+4.1%** |

关键结论：**“KV 缩小 3.94×”不等于“总缓存缩小 3.94×”**。这个 128 token 负载下，Qwen3.5 的 18 层递推状态约 20.2 MB，远大于 6 层 KV 的 6.0 MB；只量化 KV 后，总缓存只降到 1.22×。更长的 prompt 会提高 KV 占比，收益才会接近 KV 本身的压缩比。

INT8 不是免费加速：每步都要量化写入和反量化读取，本次端到端反而慢约 4%。如果目标是吞吐，需要融合反量化 kernel、按 group 调整 scale，或把递推状态也做成低比特表示；这些尚未实现。

## 长上下文扫描与 group-wise 量化

上面的 1.22× 来自 128 token 的短负载。为了看收益随上下文怎样变化，新增 [kv_group.py](../../../minideepinfer/kv_group.py)（每 token、每 head、每 32 个 channel 一个 scale）和 [benchmark_kv_long.py](../../../minideepinfer/benchmark_kv_long.py)，对照：

- `fp32`：原始 FP32；
- `int8_head`：每个 token/head 一个 scale（前面的 3.94× 方案）；
- `int8_group`：每 32 个 channel 一个 scale（group-wise，理论 KV 压缩 3.56×）。

| context | FP32 总缓存 | head INT8 总缓存 | group32 总缓存 | head 总缓存压缩 | group32 总缓存压缩 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 22.45 MiB | 20.07 MiB | 20.16 MiB | 1.12× | 1.11× |
| 512 | 31.45 MiB | 22.36 MiB | 22.69 MiB | 1.41× | 1.39× |
| 2048 | 67.45 MiB | 31.50 MiB | 32.82 MiB | 2.14× | 2.06× |
| 4096 | 115.36 MiB | 43.66 MiB | 46.29 MiB | **2.64×** | **2.49×** |

全注意力 KV 单独看，head INT8 始终是 3.94×，group32 是 3.56×；总缓存收益随上下文增长，是因为约 20.2 MiB 的线性注意力状态基本不变，而 KV 随 token 线性增长。到 4096 token 时，总缓存已经接近 KV 的压缩比；更长的上下文会继续靠近 3.94×。

注意：顶部 128 token 结果使用容量 256，长上下文表按 `context + max_new_tokens` 分配容量，因此两者的总缓存基线和 1.22×/1.12× 不可直接比较；看趋势时应使用同一张表内的数据。

group-wise 的 logits 误差更低（相同 context 下约为 head 方案的 0.6 倍）：

| context | head 最大绝对差 | group32 最大绝对差 | 输出 token |
| ---: | ---: | ---: | --- |
| 128 | 0.2065 | 0.1245 | 两者都与 FP32 完全一致 |
| 512 | 0.1332 | 0.0797 | 完全一致 |
| 2048 | 0.1093 | 0.0634 | 完全一致 |
| 4096 | 0.1040 | 0.0645 | 完全一致 |

代价是 group scale 更多：KV 只压缩 3.56× 而不是 3.94×，总缓存也略高。4096 token 的实测耗时（1 次重复）三者约 13.7–13.9 s，差异小于 1%，不能说明量化加速或减速；短上下文 128/512/2048 的 2 次中位数也在 1% 左右波动。

复现：

```bash
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 \
bash scripts/run-local-npu.sh -m minideepinfer.benchmark_kv_long \
  --model /model --device npu:0 --contexts 128,512,2048 \
  --repeats 2 --max-new-tokens 8 --output /outputs/kv-long.json

# 4096 token 单独跑一次，降低总耗时
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 \
bash scripts/run-local-npu.sh -m minideepinfer.benchmark_kv_long \
  --model /model --device npu:0 --contexts 4096 \
  --repeats 1 --max-new-tokens 4 --output /outputs/kv-long-4096.json
```

原始报告：[`kv-long-npu.json`](results/2026-12-05/kv-long-npu.json)（128/512/2048，2 次）和 [`kv-long-4096-npu.json`](results/2026-12-05/kv-long-4096-npu.json)（4096，1 次）。

## 任务质量与 profile（2026-12-13）

质量评测已补到可判定的检索完成任务：在 16 token 预算下，两个档案条目续写任务在 `int8_head` 和 `int8_group` 下共 4 个样本，编号 `4084`、`889` 全部命中，FP32/INT8 答案一致率 100%。温度 0.7、top-k 20、top-p 0.9、seed 2026 的采样输出也与 FP32 相同。[质量报告](results/2026-12-13/quality-handoff-v3.json)

此前“问答式 + 8 token”的检索测试中，FP32 和 INT8 都未命中；该结果保留为模型/提示长度限制，不能归因于量化。[历史报告](results/2026-12-13/quality-handoff.json)

新的 profile 每个格式使用独立子进程，先清理 allocator，再在创建 cache 前记录基线；每个 context 重复 3 次，`read_sync_ms`/`write_sync_ms` 在设备同步后计时。2048 token 的 cache 字节为 FP32 50.5 MB、per-head INT8 12.8 MB、group32 14.2 MB。同步后的缓存读写中位数显示 INT8 写路径更慢，不能据此宣称量化加速。[profile 报告](results/2026-12-13/profile-npu.json)

FP8 probe 已改为分别记录 `npu_copy_passed` 和 `npu_fp32_conversion_passed`。当前两者组合是 copy 通过、conversion 失败、attention 未调用；只能写成兼容性探测，不能写成硬件不支持或 FP8 已完成。[FP8 报告](results/2026-12-13/fp8-probe-npu.json)

## 正确性边界

2026-12-12 的 KV-003 profile 记录了 FP32、per-head INT8 和 group32 INT8 的 K/V cache bytes、linear state bytes、写入/读取累计时间、量化/反量化时间，以及 Ascend framework 的 allocated/reserved/max memory。结果是缓存分配和 eager cache 路径剖析，不是整卡峰值显存或融合 kernel benchmark。[profile 报告](results/2026-12-12/profile-npu.json)

KV-004 的 FP8 探测显示 `torch.float8_e4m3fn` 和 `torch.float8_e5m2` 可在 CPU storage 并转换回 FP32，但当前 torch_npu/CANN 的 NPU device conversion 失败，native FP8 attention 未实现。FP8 保留为后续平台支持项，不能把 CPU storage probe 写成硬件 FP8 执行。[FP8 probe](results/2026-12-12/fp8-probe-npu.json)

2026-12-12 在 Qwen3.5-0.8B 的中文、英文、代码和档案检索四个 prompt 上，每个 prompt 检查了 8 个固定 FP32 前缀位置。head INT8 和 group32 的 top-1 都匹配 31/32，自由生成都在检索样本的第一个 token 出现分歧。两种模式的最大 logits 绝对误差分别为 0.6721 和 0.2193，最大 KL 分别为 0.00189 和 0.00054 nats。任务答案质量尚待评测。[逐位置结果](results/2026-12-12/quality-handoff.json)

量化 PD 帧携带 INT8 K/V、FP32 K/V scale、逻辑层号和 group size，线性状态保留 FP32。双 NPU 独立进程 1P1D 已分别以 `--kv-format int8_head` 和 `--kv-format int8_group` 验证三个请求的同格式接续、release ACK 与清理。[head 报告](results/2026-12-12/process-int8_head.json) · [group32 报告](results/2026-12-12/process-int8_group.json)

- 长上下文扫描仍是单一 prompt 和贪心输出；每个 context 只测一个固定语料，top-1/输出一致不等于任务质量或采样质量。
- 2026-12-13 的检索完成任务已通过；问答式检索仍有模型限制，更大任务集和代码任务未覆盖。
- 固定 logits 最大差 0.1503，是 FP32 logits 尺度下的偏差；没有做概率分布、困惑度或任务指标。
- 输出完全一致可能对贪心较宽容；采样、长上下文、BF16 和更大模型需要重新测。
- scale 按每 token、每 head 一个标量，遇到强离群通道时精度会下降；group-wise 或 per-channel 方案是后续方向。
- 只量化注意力 KV；卷积窗口、递推矩阵、MLP 权重均未量化。

## 复现

```bash
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 \
bash scripts/run-local-npu.sh -m minideepinfer.benchmark_kv_quant \
  --model /model --device npu:0 --repeats 3 \
  --output /outputs/kv-quant.json
```

原始报告：[`results/2026-12-05/kv-quant-npu.json`](results/2026-12-05/kv-quant-npu.json)，保存逐次输出、首处分歧、固定 logits 指标、字节拆分和源码 SHA。

## 面试复盘

**问：量化放在哪一层？** 在 KV cache 的 `write` 做对称量化，`read` 反量化；模型计算仍是 FP32。这样最小改动就能验证存储格式和误差，但每步多出量化/反量化开销。

**问：为什么只量化 full-attention 层？** 线性和卷积状态是 Qwen3.5 的递推状态，不是按 token 追加的 KV；量化方式、误差传播和读取路径都不同，先把范围限定在标准 KV。

**问：为什么总缓存只小 1.22×，而 4096 token 能到 2.64×？** 短 prompt 下约 20.2 MiB 的 18 层递推状态占主导；KV 随 token 线性增长，所以上下文越长，总收益越接近 KV 本身的 3.94×。报告把两者分开计量，避免用 KV 的压缩比冒充总内存收益。

**问：为什么 INT8 更慢？** 反量化是额外算子，且当前是 Python/eager 路径；没有融合 kernel。这里报告真实观测，不假设低比特一定更快。

**问：group-wise 值得吗？** 相同 context 下 logits 误差约为 per-head 的一半，但 KV 压缩从 3.94× 降到 3.56×；如果精度优先，可以选 group32；如果内存优先，per-head 更激进。没有任务指标前不宣布哪一个更好。

## 局限

单模型、单请求、FP32 eager；上下文最长测到 4096 token，但每个长度只有一个固定 prompt、贪心输出；没有多 prompt 质量集、采样、BF16 或生产并发；缓存字节是分配量而非峰值显存；时延包含 prefill 和 Python 开销，未做 profiler。
