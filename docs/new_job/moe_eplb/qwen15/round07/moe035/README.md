# MOE-035 真实预训练权重静态 EPLB 消融

## 校准与留出

- 校准集：[moe034-calibration-ep.json](../moe034-calibration-ep.json)，只用于按 `(layer_id, expert_id)` 选择每层一个真实热点专家。
- 留出集：[moe034-holdout-ep.json](../moe034-holdout-ep.json)，不参与副本选择，用于最终消融判断。
- 映射：[moe035-placement.json](../moe035-placement.json)，24 层各增加 1 个真实同源专家副本，总副本预算 24。每个副本从官方 8 分片权重实际加载并记录在 EP loader 的权重身份中。
- 三路保持相同留出请求、相同总副本集合、相同 BF16、TP=1、BatchEngine 和超时/资源清理检查。

## 复现命令

```bash
set -eu
export OMP_NUM_THREADS=4
PY=/tmp/tf5121-venv/bin/python
MODEL=/workspace/models/qwen1.5-moe-a2.7b-base
CASES=docs/new_job/moe_eplb/qwen15/round07/moe034-holdout.json
REF=/tmp/moe031_reference.pt
OUT=docs/new_job/moe_eplb/qwen15/round07/moe035

# 原始固定分片
"$PY" -B -m minideepinfer.verify_qwen15_moe_ep ep --benchmark --cases "$CASES" \
  --model "$MODEL" --reference-file "$REF" --output "$OUT/fixed.json" \
  --devices npu:0,npu:1 --timeout 900

# 同一副本集合的目标 Rank 轮转
"$PY" -B -m minideepinfer.verify_qwen15_moe_ep ep --benchmark --cases "$CASES" \
  --placement "$OUT/moe035-placement.json" --route-policy round_robin \
  --model "$MODEL" --reference-file "$REF" --output "$OUT/round_robin.json" \
  --devices npu:0,npu:1 --timeout 900

# 同一副本集合的静态本地优先
"$PY" -B -m minideepinfer.verify_qwen15_moe_ep ep --benchmark --cases "$CASES" \
  --placement "$OUT/moe035-placement.json" --route-policy static_local \
  --model "$MODEL" --reference-file "$REF" --output "$OUT/static_local.json" \
  --devices npu:0,npu:1 --timeout 900
```

## 留出集结果

| 策略 | holdout_natural_code 最慢 Rank s | tok/s | holdout_uniform 最慢 Rank s | tok/s | 输出/资源 |
|---|---:|---:|---:|---:|---|
| fixed | 4.319 | 14.817 | 2.749 | 23.283 | PASS |
| round_robin | 4.034 | 15.864 | 2.685 | 23.838 | PASS |
| static_local | 4.365 | 14.663 | 3.021 | 21.183 | PASS |

三种策略的全局专家调用分别为 `51,840/51,840` 和 `30,336/30,336`，生成 token、逐层 logits、KV 回收和 watchdog 检查均通过。相对 fixed，round_robin 在两个留出 case 上分别约改善 6.6% 和 2.3%；static_local 分别变慢约 1.0% 和 9.0%。这些是一次留出复测结果，未重复大规模次数，保留为本轮实际观察值。

额外副本预算为每层 1 个专家。每 rank 的实际权重、专家字节、峰值 allocated 和通信统计在三个原始 JSON 的 `rank_models`、`cases` 和 `communication` 字段中。该报告没有把逻辑 payload 当作链路实测流量，也没有把单层规划收益外推到生产服务。

## 结论

在真实预训练权重和未参与选择的留出集上，round_robin 比 fixed 有小幅正向结果，static_local 负优化。建议暂不将静态本地优先设为默认。round_robin 只有两组短样本留出证据，后续若需要产品决策应增加交替重复和更多留出负载。EPLB 范围限同机双卡静态副本，未扩展在线迁移、TP、PP 或四卡。
