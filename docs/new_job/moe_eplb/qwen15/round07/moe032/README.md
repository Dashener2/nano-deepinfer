# MOE-032 分阶段 Profiling

## 复现命令

```bash
set -eu
export OMP_NUM_THREADS=4
PY=/tmp/tf5121-venv/bin/python
MODEL=/workspace/models/qwen1.5-moe-a2.7b-base
MANIFEST=docs/new_job/moe_eplb/qwen15/round07/moe031/manifest.json
REF=/tmp/moe031_reference.pt
OUT=docs/new_job/moe_eplb/qwen15/round07/moe032

# off：不启用阶段计时
$PY -B -m minideepinfer.verify_qwen15_moe_ep ep --benchmark --cases "$MANIFEST" \
  --model "$MODEL" --reference-file "$REF" --output "$OUT/off.json" \
  --devices npu:0,npu:1 --timeout 900

# light：阶段 perf_counter + NPU synchronize
QWEN15_EP_STAGE_TIMING=1 QWEN15_EP_STAGE_SYNC=1 \
$PY -B -m minideepinfer.verify_qwen15_moe_ep ep --benchmark --stage-timing --stage-sync \
  --cases "$MANIFEST" --model "$MODEL" --reference-file "$REF" --output "$OUT/light.json" \
  --devices npu:0,npu:1 --timeout 900

# timeline：独立 Ascend Profiler 采集，不与正式计时混用
QWEN15_EP_PROFILE=timeline QWEN15_EP_TRACE=/tmp/moe032-timeline-rank-{rank}.json \
$PY -B -m minideepinfer.verify_qwen15_moe_ep ep --benchmark \
  --cases "$MANIFEST" --model "$MODEL" --reference-file "$REF" --output "$OUT/timeline.json" \
  --devices npu:0,npu:1 --timeout 900
```

三种模式均通过相同正确性检查，使用 MOE-031 `nonuniform_batch` 等同一 manifest。off/light 的正式数据在 [off.json](off.json) 和 [light.json](light.json)，timeline 元数据在 [timeline.json](timeline.json)。

## 端到端开销

| 场景 | off 最大 Rank 秒 | light 最大 Rank 秒 | timeline 最大 Rank 秒 |
|---|---:|---:|---:|
| single_request | 5.304 | 6.225 | 6.269 |
| uniform_batch | 5.437 | 7.078 | 7.504 |
| nonuniform_batch | 3.472 | 4.314 | 5.042 |

light 阶段同步计时引入额外设备同步，timeline 还包含 profiler 采集和 CANN 解析，二者只用于定位阶段开销。

## 阶段热点

轻量同步模式的累计阶段时间来自两 Rank、全部 24 层与所有正式 case 的 `perf_counter` 区间。以 `nonuniform_batch` 为例：

- Router：123.6ms
- Pack：1480.4ms
- Count exchange：634.3ms
- Forward dispatch：345.3ms
- Expert：2916.8ms
- Return exchange：712.3ms
- Combine：284.5ms
- Total model-stage intervals：7556.1ms

`uniform_batch` 的累计 `expert` 为 2886.2ms，`pack` 为 2908.6ms，`count_exchange` 为 1334.6ms。`single_request` 的累计 `count_exchange` 为 3794.8ms，明显高于其它阶段，说明单本地请求和另一 Rank 空本地请求时，计数通信固定成本占比更高。

阶段计时没有把区间直接相加作为端到端耗时。端到端比较继续使用两 Rank 最慢墙钟和 NPU 同步后的 MOE-031 口径。

## Timeline 证据

- Rank0 trace：`/tmp/moe032-timeline-rank-0.json`，`1,172,931,403` bytes，SHA-256 `6d23b96b4f3e0d8a715cdfecbb8c504cf5ece494b709154a20588e07b2bd240b`
- Rank1 trace：`/tmp/moe032-timeline-rank-1.json`，`950,954,067` bytes，SHA-256 `13be2672e9be92b5cb24bb47da180bc766240366e2934cf538bb8061089244c3`

CANN 输出了 `Stop profiler while current state is RECORD` 和长时间解析提示。trace 保留在服务器用于复查，未提交 Git。正式性能数字没有使用 timeline 运行结果。

## 优先级判断

MOE-033 应优先检查计数交换和 pack 路径中的同步与 Python 标量回读，再检查逐专家执行和返回交换。当前阶段实现默认关闭，off 路径源码和输出保持原样。下一步优化必须保留 off 对照，先验证数值、生成序列、资源回收，再比较端到端墙钟。
