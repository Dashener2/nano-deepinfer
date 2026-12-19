# MOE-038 真正 Round Robin 与公平对照

## 已完成

- 将原 `(token_id + position) % len(targets)` 改为按 `(layer_id, expert_id)` 维护独立的轮转游标。
- 校准集/留出集独立性由 MOE-037 manifest 和自动泄漏检查保证。
- 32 条留出请求的统一工作量入口已建立，单卡与 EP 使用相同请求、预算和输出长度。

## 结果状态

本项 **PARTIAL**。第一轮 32 请求交替测量发现真实副本轮转路径仍有 4 条生成序列分叉。分叉来自 EP Rank0 请求，单卡同批次对 Rank1 所属 16 条请求无分叉。该结果表明副本目标改变后还有权重/路由归属语义需要修复，当前数据不作为性能结论。

保留的失败原始记录位于 `fixed-1.json`，包含完整请求 token、期望/实际输出、通信量和专家计数。由于正确性未满足，未继续把这次测量扩展成五次并列统计，也没有选择性汇报任何性能收益。

## 复现入口

```bash
PY=/tmp/tf5121-venv/bin/python
MODEL=/workspace/models/qwen1.5-moe-a2.7b-base
CASES=docs/new_job/moe_eplb/qwen15/round08/moe038-cases.json
REF=/tmp/moe038_reference.pt
$PY -B -m minideepinfer.verify_qwen15_moe_ep ep --benchmark \
  --cases "$CASES" --model "$MODEL" --reference-file "$REF" \
  --output docs/new_job/moe_eplb/qwen15/round08/moe038/fixed-1.json \
  --devices npu:0,npu:1 --timeout 900
```

五次公平性能数据暂不宣称。MOE-038 的实际阻塞是副本执行路径生成不一致，需要在继续性能消融前修复并复测。
