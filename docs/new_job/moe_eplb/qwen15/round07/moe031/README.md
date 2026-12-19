# MOE-031 公平单卡/双卡 EP 工作量性能基线

## 固定条件

- 模型：`/workspace/models/qwen1.5-moe-a2.7b-base`
- Python 3.11.15、torch 2.10.0+cpu、torch_npu 2.10.0、CANN 9.0.0、Transformers 5.12.1
- BF16、贪心、EOS disabled、相同请求 Token ID、相同输出步数
- 单卡使用 `npu:0`，EP 使用 `npu:0,npu:1`
- 每个配置先预热 1 次，再交替执行 3 次。计时以 `torch.npu.synchronize` 后的 perf_counter 墙钟为准，包含调度、HCCL 和每轮同步，不启用 profiler，不包含模型加载。
- 单卡每个 case 的总 KV 容量与 EP 各 Rank 的本地 KV 容量均按 manifest 配置，EP 报告验证全局输入 Token、`24 × Top-4` 专家调用数守恒。

输入、Token ID、请求归属、预算和清单哈希在 [manifest.json](manifest.json)。单卡原始测量在 [single.json](single.json)，EP 原始测量在 [ep.json](ep.json)。

## 复现命令

```bash
set -eu
export OMP_NUM_THREADS=4
PY=/tmp/tf5121-venv/bin/python
MODEL=/workspace/models/qwen1.5-moe-a2.7b-base
MANIFEST=docs/new_job/moe_eplb/qwen15/round07/moe031/manifest.json
OUT=docs/new_job/moe_eplb/qwen15/round07/moe031

"$PY" -B -m benchmarks.qwen15_round07   --model "$MODEL" --manifest "$MANIFEST"   --output "$OUT/single.json" --reference-file /tmp/moe031_reference.pt --repeats 3

"$PY" -B -m minideepinfer.verify_qwen15_moe_ep ep --benchmark   --cases "$MANIFEST" --model "$MODEL"   --reference-file /tmp/moe031_reference.pt   --output "$OUT/ep.json" --devices npu:0,npu:1 --timeout 900
```

## 工作量

| 场景 | 单卡请求 | EP Rank 归属 | Prefill/Decode 目标 | 全局专家调用守恒 |
|---|---|---|---|---|
| single_request | 1 × 64 / 32 | rank0 1 条，rank1 空 | 1 条自然语言 | PASS |
| uniform_batch | 4 × 64 / 32 | 两 Rank 各 2 条 | 自然语言 2 条、代码 2 条 | PASS，36,480 / 36,480 |
| nonuniform_batch | 32/64/128/256 / 16 | 两 Rank 各 2 条 | 自然语言与代码混合 | PASS，51,840 / 51,840 |

## 配对结果

| 场景 | 单卡全局 tok/s 中位数 | EP 全局 tok/s | EP / 单卡 | 单卡 TTFT P50 ms | EP TTFT P50 ms | 单卡 ITL P95 ms | EP ITL P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| single_request | 19.025 | 6.388 | 33.6% | 174.99 | 938.86 | 49.27 | 135.63 |
| uniform_batch | 62.391 | 24.290 | 38.9% | 202.85 | 599.74 | 61.48 | 156.30 |
| nonuniform_batch | 39.848 | 19.200 | 48.2% | 212.34 | 408.15 | 92.73 | 178.42 |

EP 是本轮三组公平对照中的负优化。单卡与 EP 的测量清单和全局工作量一致，差异保留给 MOE-032 Profiling 分析。EP 每组结果的 `passed` 为 true，输出 token ID 与对应单卡参考一致，KV 资源回收通过。

## 范围

该基线冻结为 MOE-032～035 的共同对照。短序列结果包含模型已经加载后的同步、元数据计数交换和 HCCL 固定开销，不外推为生产吞吐。下一项只采集分阶段 Profiling，不改变本基线执行路径。
