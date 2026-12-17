# PROF-004 FP32/BF16/FP16 对照

## 实验环境

- Agent C worktree `feat/prof-002`
- FP32/BF16/FP16 首批代码提交 `a0487e8`
- NPU 物理 6，逻辑 `npu:0`，Ascend910_9382
- CANN 9.0.0、torch_npu 2.10.0、PyTorch 2.10.0+cpu、Python 3.11.15
- Qwen3.5-0.8B，模型只读路径 `/home/daizijian/shared_models/Qwen3.5-0.8B`
- FP32/greedy/EOS disabled，capacity 512，token budget 256，profiling off
- 每组 3 次 warmup、3 次正式测量，固定 token IDs，独立 Engine 参考输出

专属容器直接初始化仍返回 `aclInit 507899 Resource_Busy`。正式测量使用宿主机独立 Python/CANN 运行库路径，ACL 查询确认 `npu:0 -> physical 6`。没有修改其他 Agent 容器。

## 首组 FP32/BF16 单请求 Decode

输入 128，输出 65，稳态窗口从首 token 到末 token，E2E 窗口从 prefill 开始到末 token。

| dtype | steady tok/s | TPOT ms | ITL p95 ms | E2E tok/s | model allocated | peak allocated | incremental peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 31.57 | 31.68 | 33.01 | 26.81 | 2870.31 MiB | 3042.70 MiB | 172.40 MiB |
| BF16 | 24.24 | 41.26 | 38.39 | 20.48 | 1471.57 MiB | 1566.75 MiB | 94.88 MiB |

BF16 相对 FP32 稳态 Decode 慢约 23.2%，但模型常驻显存约降低 48.7%。这是本次真实配对结果，未预设低精度加速。

BF16 固定前缀 logits 最大绝对差为 0.1473，Top1 一致，NaN/Inf 为 0。单请求 65 token 输出和资源释放通过。

## FP16 与 Prefill/Batch3

FP16 Decode、Prefill 256、Batch3 均可运行并通过资源清理。固定前缀 logits 最大绝对差为 0.0236，Top1 一致，NaN/Inf 为 0。FP16 Batch3 的稳态吞吐约 45.78 tok/s。

BF16 Batch3 出现数值边界：第三个请求第 26 个 token 与独立单请求参考分叉。该组保留为 `execution_passed=null/invalid`，没有被计入正向性能结论。

## 报告和复现

机器可读结果在 [results/2026-12-17](results/2026-12-17)。基础测量实现与报告工具在 `benchmarks/prof_baseline.py`、`benchmarks/prof_precision.py`、`benchmarks/prof_baseline_report.py`。

```bash
bash benchmarks/prof_baseline_host.sh -m benchmarks.prof_baseline \
  --model /home/daizijian/shared_models/Qwen3.5-0.8B --device npu:0 \
  --dtype float32 --only decode --repeats 3 --warmups 3 \
  --output /outputs/prof004-float32-decode.json
```

输入、权重、软件和源代码 hash 保存在每份 JSON。性能测量关闭 profiling。固定前缀 logits 对照单独运行，不计入正式性能计时。

## 边界

本轮没有把 BF16 批量数值分叉隐藏为通过，也没有把 FP16 的可运行性写成全面质量等价。混合 Azure 回放、HTTP 延迟、图模式、算子融合和 PROF-003 时间线不在本轮。
