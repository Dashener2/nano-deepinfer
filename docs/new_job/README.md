# nano-deepinfer 工作记录

本目录保存我们在 mini-deepinfer 上新增的实验、代码说明、结果和面试复盘，与上游原有教学文档分开维护。上游的课程和源码映射仍然留在 `docs/` 根目录；这里只记录我们做了哪些工作、怎样复现、结果是什么，以及还有哪些局限。

项目起点是 [mini-deepinfer](https://github.com/AkiYangDev/mini-deepinfer/tree/f6d8acc) 的 `f6d8acc`。原框架和教学实现的对应关系见 [源码映射](../SOURCE_MAP.md)。

## 工作目录

每项工作独立一个子目录，目录内保存该工作的 README 和 `results/<日期>/` 原始报告。后续新增工作继续按这个结构追加，不覆盖旧结果。

| 工作 | 状态 | 目录 | 一句话结果 |
| --- | --- | --- | --- |
| Ascend 单卡基线与常驻多轮对话 | 已完成 | [ascend_baseline](ascend_baseline/README.md) | Qwen3.5-0.8B 真实权重跑通；51 次跨轮前向对照，最大误差 `5.15e-5` |
| Chunked Prefill 混合调度 | 已完成 | [chunked_prefill](chunked_prefill/README.md) | 预算 8→512：decode 最大停顿 68.8→435.8 ms，长请求 TTFT 1382.8→435.8 ms |
| PD 分离 | 待开始 | `pd_disaggregation/` | 计划先在单机 1P1D 上明确 K/V、卷积窗口、递推状态和待处理 token 的所有权 |
| 低比特 KV Cache | 待开始 | `kv_cache_quant/` | 计划从全注意力层 INT8 K/V 起步，对照字节数、logits 误差和 decode 时延 |
| MoE / EPLB | 待开始 | `moe_eplb/` | 计划先用小型 MoE 验证路由与聚合，再用偏斜负载观察专家分布和尾延迟 |

## 阅读与面试顺序

1. 先看 [单卡基线](ascend_baseline/README.md)：容器怎样访问 Ascend、模型怎样常驻、为什么多轮对话下一轮仍要重新 prefill 历史。
2. 再看 [混合调度实验](chunked_prefill/README.md)：token 预算怎样改变每轮 prefill/decode 计划，以及 TTFT、ITL、吞吐之间怎样权衡。
3. 后续每项工作都保留“上游起点、改动入口、复现命令、实测结果、局限、面试追问”六部分。

## 记录约定

- 只在本目录新增文档；上游 `docs/*.md` 保持原样，避免和自己的实验记录混在一起。
- 原始机器报告放在对应工作的 `results/<日期>/`，JSON 内保留源码 SHA、配置 SHA、设备、负载和逐轮轨迹。
- 性能结论和正确性结论分开写；没有 profiler 时不把耗时差归因到某个具体算子。
- 文档中的命令都从仓库根目录执行；路径使用 `MODEL_DIR` 等环境变量，不写死个人目录。

## 快速入口

```bash
# 单卡基线：多轮聊天
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 bash scripts/run-local-npu.sh chat

# 混合调度：CPU 逻辑检查与 Ascend 实测
python -m minideepinfer.benchmark_schedule --device cpu --repeats 3 \
  --output outputs/schedule-cpu.json
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 bash scripts/run-local-npu.sh \
  -m minideepinfer.benchmark_schedule --model /model --device npu:0 \
  --repeats 3 --output /outputs/schedule-npu.json
```
