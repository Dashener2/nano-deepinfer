# MOE-034 真实 Router 热点与 Rank 负载分析

## 复现命令

```bash
set -eu
export OMP_NUM_THREADS=4
PY=/tmp/tf5121-venv/bin/python
MODEL=/workspace/models/qwen1.5-moe-a2.7b-base
REF=/tmp/moe031_reference.pt

for split in calibration holdout; do
  "$PY" -B -m minideepinfer.verify_qwen15_moe_ep ep --benchmark \
    --cases docs/new_job/moe_eplb/qwen15/round07/moe034-$split.json \
    --model "$MODEL" --reference-file "$REF" \
    --output docs/new_job/moe_eplb/qwen15/round07/moe034-$split-ep.json \
    --devices npu:0,npu:1 --timeout 900
 done
```

`QWEN15_EP_ROUTE_ANALYSIS=1` 开启真实 Router 计数。原始结果：

- [校准集 manifest](../moe034-calibration.json)
- [校准集 EP 原始 JSON](../moe034-calibration-ep.json)
- [留出集 manifest](../moe034-holdout.json)
- [留出集 EP 原始 JSON](../moe034-holdout-ep.json)

校准集与留出集使用互不重复的请求组合。EPLB 选择没有在本项发生，留出集不参与任何映射或副本策略调参。

## 数据范围与计数守恒

- 校准集包含 `single_request`、`uniform_batch`、`nonuniform_batch` 三组，全部真实生成通过。
- 留出集包含 `holdout_natural_code` 和 `holdout_uniform` 两组，全部真实生成通过。
- 计数按 `(case, rank, layer_id, expert_id)` 保存于原始 JSON 的 `route_counts_by_rank_layer` 和 `route_counts_by_layer`，没有跨层合并。
- 每个 case 的全局专家调用数仍等于 `输入 Token × 24 层 × Top-4`，输出、KV 回收和超时清理通过。

## 校准集热点

按每层 60 个逻辑专家的调用次数计算最大/平均倍率：

| Case | 热点层 | 最大调用 | 该层平均 | 最大/平均 |
|---|---:|---:|---:|---:|
| single_request | 14 | 60 | 6.33 | 9.47x |
| single_request | 12 | 59 | 6.33 | 9.32x |
| uniform_batch | 14 | 152 | 25.33 | 6.00x |
| uniform_batch | 12 | 128 | 25.33 | 5.05x |
| nonuniform_batch | 14 | 167 | 36.00 | 4.64x |
| nonuniform_batch | 4 | 150 | 36.00 | 4.17x |

热点并非同编号专家跨层的总和。第 14 层在三个校准 case 中都最忙，layer 12 在 single/uniform 中明显偏热，nonuniform 的第二热点转到 layer 4。

## 留出集检查

| Case | 第一热点层 | 最大调用 | 层平均 | 最大/平均 |
|---|---:|---:|---:|---:|
| holdout_natural_code | 4 | 138 | 36.00 | 3.83x |
| holdout_natural_code | 14 | 137 | 36.00 | 3.81x |
| holdout_uniform | 14 | 126 | 21.07 | 5.98x |
| holdout_uniform | 12 | 104 | 21.07 | 4.94x |

layer 14/12 的热点在留出集保留，`holdout_natural_code` 的第一热点变为 layer 4。该变化保留在报告中，不能用校准集的单一热点预测所有输入。

## Rank 负载与结论

原始 JSON 同时记录每轮 Rank 发送/接收、最慢 Rank 墙钟、payload、metadata、峰值显存和专家调用分布。两 Rank 的实际工作量守恒，空 Rank 与单侧结束路径仍按固定通信顺序参与。热点分布足以支持静态 EPLB 的真实权重副本候选，但需要按 `(layer_id, expert_id)` 规划，不能按跨层逻辑专家总计直接迁移。

本项只分析真实 Router 输出，不改变映射，不宣称性能收益。MOE-035 将只使用校准集选择副本预算和候选，使用本留出集判断收益与显存成本。
