# nano-deepinfer 工作记录

本目录保存我们在 mini-deepinfer 上新增的实验、代码说明、结果和面试复盘，与上游原有教学文档分开维护。上游的课程和源码映射仍然留在 `docs/` 根目录；这里只记录我们做了哪些工作、怎样复现、结果是什么，以及还有哪些局限。

项目起点是 [mini-deepinfer](https://github.com/AkiYangDev/mini-deepinfer/tree/f6d8acc) 的 `f6d8acc`。原框架和教学实现的对应关系见 [源码映射](../SOURCE_MAP.md)。

## 工作目录

每项工作独立一个子目录，目录内保存该工作的 README 和 `results/<日期>/` 原始报告。后续新增工作继续按这个结构追加，不覆盖旧结果。

| 工作 | 状态 | 目录 | 一句话结果 |
| --- | --- | --- | --- |
| Ascend 单卡基线与常驻多轮对话 | 已完成 | [ascend_baseline](ascend_baseline/README.md) | Qwen3.5-0.8B 真实权重跑通；51 次跨轮前向对照，最大误差 `5.15e-5` |
| Chunked Prefill 混合调度 | 已完成 | [chunked_prefill](chunked_prefill/README.md) | 预算 8→512 decode 最大停顿 75.5→474.9 ms；四策略消融 C 703→299 ms，但长请求与吞吐有代价；入口/事件计时/真实 logits 已在 THIRD_ROUND 收尾 |
| PD 分离 | 已验证 | [多进程与路由](pd_disaggregation/PROCESS_1P1D.md) | 主机中转 KV 与递推状态，覆盖 1P1D、2P1D、2P2D、1P3D、3P1D |
| 低比特 KV Cache | 已完成 | [kv_cache_quant](kv_cache_quant/README.md) | INT8 全注意力 KV 缩小 3.94×；128 token 总缓存 1.22×，4096 token 到 2.64×；输出一致 |
| MoE / EPLB | 早期原型 | [合成实验](moe_eplb/README.md) | 最多 8 Rank 主机中转，双 Rank HCCL，512 专家仅做负载规划 |
| Qwen1.5-MoE-A2.7B | 真实权重验收 | [单卡](moe_eplb/qwen15/README.md) · [双卡](moe_eplb/qwen15/EP_REPORT.md) · [数值定位](moe_eplb/qwen15/round09/moe043/README.md) | 固定分片时每卡 BF16 权重减少 43.5%，同来源批次通过数值对照 |
| 双卡 EP 优化 | 最终配对实验 | [第十轮](moe_eplb/qwen15/round10/README.md) | 五种短负载中，优化组合的吞吐达到原双卡 EP 的 2.05～2.43 倍 |
| 公开负载基准 | BENCH-001/002 已完成 | [public_benchmarks](public_benchmarks/README.md) | Azure 轨迹转换、Code/Conversation 三档负载、四策略单设备对照；不含 HTTP 服务延迟 |

以上均为单机离线实验。Dense 调度与 PD 验证使用 Qwen3.5-0.8B，双卡专家并行使用 Qwen1.5-MoE-A2.7B。历轮记录保留当时的失败样本与测量范围，最终 MoE 结果以第十轮配对实验为准。

## 阅读与面试顺序

1. 先看 [单卡基线](ascend_baseline/README.md)：容器怎样访问 Ascend、模型怎样常驻、为什么多轮对话下一轮仍要重新 prefill 历史。
2. 再看 [混合调度实验](chunked_prefill/README.md)：token 预算怎样改变每轮 prefill/decode 计划，以及 TTFT、ITL、吞吐之间怎样权衡。
3. 然后看 [PD 分离](pd_disaggregation/README.md)：交接清单、状态大小、首步 logits 一致性和同卡对照。
4. 接着看 [INT8 KV](kv_cache_quant/README.md)：为什么 KV 缩小 3.94× 但总缓存只缩小 1.22×。
5. 看 [公开负载基准](public_benchmarks/README.md)：Azure 到达轨迹、Chunked Prefill 四策略和负载退化。
6. 最后看 [MoE/EPLB](moe_eplb/README.md)：路由、专家并行和热点副本重映射。
6. 后续每项工作都保留“上游起点、改动入口、复现命令、实测结果、局限、面试追问”六部分。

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

# PD：双卡 1P1D 与同卡对照
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID_P=8 NPU_ID_D=6 \
bash scripts/run-pd-local.sh --repeats 2 --output /outputs/pd.json
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 bash scripts/run-local-npu.sh \
  -m minideepinfer.verify_pd --model /model --p-device npu:0 --d-device npu:0 \
  --repeats 2 --output /outputs/pd-same-device.json

# INT8 KV 与 MoE/EPLB
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 bash scripts/run-local-npu.sh \
  -m minideepinfer.benchmark_kv_quant --model /model --device npu:0 \
  --repeats 3 --output /outputs/kv-quant.json
python -m minideepinfer.moe_eplb --device cpu --seeds 2026,2027,2028 \
  --tokens 4096 --output outputs/moe-eplb.json
```
