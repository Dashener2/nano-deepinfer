# QUANT-001～004 量化选型第一轮报告

## 结论

**建议暂缓进入整模 Dynamic W8A8 适配。** 在 Ascend 910C、Qwen3.5-0.8B 真实权重和真实 FFN 输入上，原生 INT8 路径确实执行，但在 `gate_proj`、`up_proj`、`down_proj` 的 M=1～512 全部 33 个真实形状格中没有出现对 BF16 的正向完整耗时交叉点。所有 NV 路径的 BF16/候选完整耗时比中位数均小于 1；W8A8 完整路径还包含每轮激活量化，慢于 W8A8 核心。原生 W8A16/W8A8 与对齐参考的计算和输出 cast 在冻结容差内通过，但 22 个 `down_proj` W8A8 格子在相对 BF16 的预先固定推荐阈值下余弦不通过，且全部量化路径性能不通过推荐条件。

## 环境与协议

- 冻结实现与测试提交：`56e50469caa0698f3f1e8dce6f7f5749c1555b59`；原始 JSON 内记录各测量源码文件的 SHA-256。
- 模型：`/workspace/round10_models/Qwen3.5-0.8B`，原始 BF16 权重，FP32 递推状态保留，greedy，EOS 关闭，CPU 单线程，`OMP_NUM_THREADS=1`、`torch.set_num_threads(1)`，KV 不量化，GDN 批量开关固定关闭。
- 设备：单张 Ascend 910C，逻辑 `npu:1`；真实执行记录见 `results/quant001-probe.json` 与 `results/quant002-baseline.json` 的环境字段。
- 源码与权重摘要：各原始 JSON 保存 `source_sha256`、配置和 `*.safetensors` SHA-256；权重和原始捕获激活不入库，捕获激活留在服务器 `/tmp/quant_round01_inputs/layer0_ffn_inputs.pt`。
- 所有正式路径均先独立预热 2 次，正式至少 5 组轮换或 AB/BA 交替；Profiling 与诊断采集不进入正式计时。

## QUANT-001 算子能力与真实执行路径

| 路径 | 状态 | 分类 | 真实设备事件 |
|---|---|---|---|
| `npu_dynamic_quant` | PASS | 原生 per-token INT8 激活量化 | `aclnnDynamicQuantV2_DynamicQuant` |
| `npu_quant_matmul` | PASS | 原生 INT8×INT8 矩阵乘，BF16 输出恢复 | `aclnnQuantMatmulV5_QuantBatchMatmulV3` |
| `npu_weight_quant_batchmatmul` | PASS | 原生权重量化后解量化矩阵乘，不是 INT8×INT8 | `aclnnWeightQuantBatchMatmulV2` |
| 显式反量化 BF16 GEMM | PASS | 仅数值对照，不计原生量化加速 | `aclnnMatmul_MatMulCommon` |
| 错误布局/scale/输入 dtype | EXPECTED_REJECTION | 负对照被拒绝 | 错误码/异常已记录 |

- `npu_quant_matmul` 实际要求 `x1=[M,K]` INT8，权重为 `wq[N,K].transpose(0,1)` 的 `[K,N]` 视图，`scale[N]` FP32、`pertoken_scale[M]` FP32、`output_dtype=torch.bfloat16`。
- `npu_weight_quant_batchmatmul` 实际要求 BF16 激活 `[M,K]`、INT8 权重 `[K,N]` 视图、BF16 per-channel `antiquant_scale[N]`，输出 BF16。
- 轴颠倒与错误 scale 对照误差被显著放大；错误布局、错误 scale dtype 和错误输入 dtype 均被明确拒绝。非对齐形状 `M=1,K=17,N=13` 与 `M=3,K=33,N=19` 实际执行成功，不填零。
- 原始短 trace 保存在服务器 `/tmp/quant_round01_traces/`，JSON 中记录路径、大小与 SHA-256。

## QUANT-002 浮点基线与逐层热点

![FP32/BF16 baseline](quant002-baselines.svg)

| 场景 | FP32 ITL P95 中位 ms | BF16 ITL P95 中位 ms | FP32 稳态 tok/s | BF16 稳态 tok/s | FP32 TTFT ms | BF16 TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| single128 | 45.36 | 54.51 | 22.19 | 18.42 | 508.91 | 515.74 |
| batch3_128 | 77.33 | 94.70 | 38.91 | 31.81 | 1474.85 | 1491.18 |
| single2048 | 47.12 | 56.58 | 21.29 | 17.79 | 8141.10 | 8317.36 |

- 三个场景均有完整预热与 5 组 AB/BA 正式记录；FP32 和 BF16 分别对照独立同精度单请求参考。
- **BF16 `batch3_128` 复现历史已知自由生成首 Token 分叉**：第一条差异位置为 0，原始输出及分叉字段保存在 `results/quant002-baseline.json`，未将该项标为输出一致。其余 FP32/BF16 场景输出一致，所有请求终态、KV 和线性状态回收通过。
- 逐层 Linear 清单共 187 个模块：72 个 FFN 投影、114 个注意力/GDN 投影、1 个 tied `lm_head`；BF16 唯一线性权重存储 1,503,789,056 字节，FP32 3,007,578,112 字节，模型唯一参数 752,393,024。逐层 CSV 见 `results/quant002-layers.csv`。
- 设备时间线中 `MatMulCommon` 设备事件与 187 个线性模块调用顺序精确匹配（Prefill 187/187；Decode 8 步 1496/1496），未把 Python hook 耗时当成设备耗时。Prefill FP32 设备事件并集 170.93 ms，Decode 8 步并集 77.11 ms；事件间间隙与逐元素/归约分类见 `results/quant002-profile-*.json`。设备事件并集不直接相加为墙钟，也不与捕获开销混用。

## QUANT-003 BF16/W8A16/W8A8 微基准

![Crossover](quant003-crossover.svg)

- 覆盖 3 个真实 FFN 投影 × M=(1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512) 共 33 格，每格 5 路径，均完成 2 次预热和 5 组轮换正式记录，0 失败；M=3 已包含。
- 权重按投影只量化/打包一次并在全部 M 复用，prepack 含 FP32 权重拷贝、INT8 权重和 BF16/FP32 scale；激活量化在计时外预计算 W8A8 核心，`W8A8_full` 计时内包含 `npu_dynamic_quant` 与 `npu_quant_matmul`。
- 完整路径相对 BF16 的逐对 BF16/候选完整耗时比中位数均小于 1：W8A16 约 0.78–0.86，W8A8 核心约 0.62–0.67，W8A8 完整约 0.34–0.40。没有连续两个 M 点满足“中位数 >1 且至少 4/5 胜”的候选交叉点，交叉点列表为空；负结果保留。
- 数值上所有路径有限且形状/dtype 匹配；与 BF16 最大绝对误差：W8A16 ≤0.0333，W8A8 核心/完整 ≤0.0704。按预先固定的 `max_abs ≤0.25` 且 `cosine ≥0.999` 判定，有 22 个 `down_proj` W8A8 核心/完整格子余弦略低于 0.999（0.9957–0.9989，最大绝对误差仅 0.019），原始数据全部保留并从性能推荐排除；这些格子本身也全部慢于 BF16，不改变最终负结论。逐次与配对数据见 `results/quant003-bench.json`、`results/quant003-results.csv`、`results/quant003-paired.csv`。
- 真实执行 M 覆盖：单请求 Decode M=1、三并发 Decode M=3、128 输入 Prefill/2048 分块 Prefill 的 Linear M=128；三并发同步 Prefill 的 M=384 不在预设扫描点，不做外推。M>128 输入为真实行循环拼接的合成形状样本，已在原始 JSON 标记，不用于数值质量结论。

## QUANT-004 CPU 伪量化参考与误差分解

- 手算小矩阵与 10 组边界样本（全零、极小值、大离群值、正负半格、截断边界、非方阵、不同通道量级、非连续、M=1/3/128）均通过 CPU 断言；对称零点 0，`s=max(absmax,eps)/127`，`eps=1e-6`，round-half-to-even，clip ±127，全零行 q=0。
- 独立 `INT32(Xq) @ INT32(Wq).T` 累加路径与伪量化浮点路径一致；错误权重量化轴、NaN/Inf、错误 scale 长度和错误 dtype 全部触发断言/异常。
- NPU 与 CPU 编码在半格处有极少数 8-bit 舍入差异（最大 mismatch fraction 0.000326，scale 最大绝对差约 `7.5e-9`）；对齐参考使用 NPU 返回的激活编码/尺度后，W8A16 和 W8A8 计算误差均满足冻结容差：W8A16 最大绝对误差 ≤0.03125、W8A8 ≤0.0078125（真实投影样本），余弦 ≥0.99996。真实投影的 FP32/BF16/W8A16/W8A8 分解见 `results/quant004-reference.json` 与 `results/quant004-error-breakdown.csv`。
- 原始误差差异保留；本轮不能从算子误差推出整模任务质量。

## 独立复算与回归

```bash
python3 -B -m benchmarks.quantization.verify --results docs/new_job/quantization/round01/results
python3 -B -m benchmarks.quantization.verify --results docs/new_job/quantization/round01/results --self-test-corruptions
```

独立复算器从原始 JSON 重算 P95、TTFT、吞吐、配对比值、完整 33×5 矩阵、预热次数、模型输出状态和参考数值，校验失败以非零退出。篡改副本演示拒绝了缺失 M=3、错误预热、伪造原生命中、错误吞吐分母和篡改尺度五类证据。CPU 测试记录见 `logs/`：新增量化测试 7/7 通过；在 `/tmp/tf5121-venv`（Python 3.11.15、Transformers 5.12.1、torch 2.10.0+cpu、torch_npu 2.10.0）并传入容器可见 Git 元数据后，相关模型回归 38/38 通过，完整 CPU 回归 417 项全部通过，2 项因缺少 LongBench/PD_MODEL 数据跳过，退出码 0。默认解释器使用 Transformers 5.5.3 时相关 Qwen3.5 测试出现既有 5 failures/4 errors，已单独保留日志用于环境对照；量化测量脚本不导入 transformers，使用同一 Python/torch/torch_npu/CANN 执行。未修改根 README、历史档案或模型前向默认行为。
