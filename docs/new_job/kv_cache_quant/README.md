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

## 正确性边界

- 只测了一个 128 token prompt 和 24 个输出；top-1 与输出一致只说明这个负载，不等于所有语料/长上下文都不受影响。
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

**问：为什么总缓存只小 1.22×？** 短 prompt 下 18 层递推状态占主导。报告把 KV 和线性状态分开计量，避免拿 KV 的 3.94× 冒充总内存收益。

**问：为什么 INT8 更慢？** 反量化是额外算子，且当前是 Python/eager 路径；没有融合 kernel。这里报告真实观测，不假设低比特一定更快。

**问：下一步怎么提升？** group-wise scale、per-channel 量化、量化递推状态、融合 dequant attention，以及在长上下文和多 prompt 上重测精度与 P99。

## 局限

单模型、单请求、FP32 eager、短上下文；没有多 prompt 质量集、长上下文、采样、BF16 或生产并发；缓存字节是分配量而非峰值显存；时延包含 prefill 和 Python 开销，未做 profiler。
