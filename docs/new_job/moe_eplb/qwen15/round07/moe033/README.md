# MOE-033 同步与专家执行优化

## 优化开关

- 默认 off：保留第六轮原始路径。
- `QWEN15_EP_COMPACT_METADATA=1`：按目标 Rank 对 token 行稳定排序后构造元数据，保持 `[token, topk, expert, source]` 语义并在返回时恢复原位置。
- `QWEN15_EP_EXPERT_MASK=1`：每个通信批次只建立一次 `expert_id -> positions`，避免同一批次的重复 `nonzero`。没有修改路由概率、Top-4、专家计算或共享专家。
- 两个开关可组合。所有路径保留原有元数据校验、空收发处理、反向合并和资源清理。

CPU/Gloo 小模型 `tests.test_qwen2_moe_ep` 在 off、compact、mask、both 四种组合下均通过。真实权重四种路径在同一个 MOE-031 manifest 上均通过层、logits、生成和 watchdog 检查。

## 复现命令

```bash
set -eu
export OMP_NUM_THREADS=4
PY=/tmp/tf5121-venv/bin/python
MODEL=/workspace/models/qwen1.5-moe-a2.7b-base
CASES=docs/new_job/moe_eplb/qwen15/round07/moe031/manifest.json
REF=/tmp/moe031_reference.pt
OUT=docs/new_job/moe_eplb/qwen15/round07/moe033

# OFF
"$PY" -B -m minideepinfer.verify_qwen15_moe_ep ep --benchmark --cases "$CASES" \
  --model "$MODEL" --reference-file "$REF" --output "$OUT/off.json" \
  --devices npu:0,npu:1 --timeout 900

# COMPACT
QWEN15_EP_COMPACT_METADATA=1 "$PY" -B -m minideepinfer.verify_qwen15_moe_ep ep --benchmark --cases "$CASES" \
  --model "$MODEL" --reference-file "$REF" --output "$OUT/compact.json" \
  --devices npu:0,npu:1 --timeout 900

# MASK
QWEN15_EP_EXPERT_MASK=1 "$PY" -B -m minideepinfer.verify_qwen15_moe_ep ep --benchmark --cases "$CASES" \
  --model "$MODEL" --reference-file "$REF" --output "$OUT/mask.json" \
  --devices npu:0,npu:1 --timeout 900

# BOTH
QWEN15_EP_COMPACT_METADATA=1 QWEN15_EP_EXPERT_MASK=1 "$PY" -B -m minideepinfer.verify_qwen15_moe_ep ep --benchmark --cases "$CASES" \
  --model "$MODEL" --reference-file "$REF" --output "$OUT/both.json" \
  --devices npu:0,npu:1 --timeout 900
```

每种路径另做 3 次同清单配对复测，文件为 `off-1..3.json`、`compact-1..3.json`、`mask-1..3.json` 和 `both-1..3.json`。

## 中位数结果（最慢 Rank 墙钟）

| 路径 | single_request 秒 | uniform_batch 秒 | nonuniform_batch 秒 | 结论 |
|---|---:|---:|---:|---|
| off | 5.275 | 5.609 | 3.313 | 原始对照 |
| compact | 5.164 | 5.644 | 3.378 | 无稳定收益，混批略慢 |
| mask | 5.305 | 5.939 | 3.390 | 无稳定收益，混批略慢 |
| both | 5.777 | 5.396 | 3.280 | 非均匀混批较快，单请求变慢，波动较大 |

各路径均保持 `passed=true`，输出 token ID、逐层 logits、资源回收和超时清理通过。组合路径在非均匀混批的中位数比 off 低约 1.0%，但 3 次结果为 `3.280/3.216/3.999` 秒，单请求为 `5.777/4.987/5.829` 秒。该样本不支持将组合优化设为默认路径。

## 结论

MOE-032 定位的 `nonzero`/元数据构造和专家索引扫描已具备独立实验开关。当前服务器两张 NPU 的真实权重配对结果没有稳定端到端收益，保留 off 作为默认路径。后续 MOE-034/035 可在同一开关与基线下分析逐层专家热点和真实静态 EPLB，不依赖未经证实的性能改善。
