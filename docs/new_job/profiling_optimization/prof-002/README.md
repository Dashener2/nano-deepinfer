# PROF-002 单设备性能基线（Agent C）

状态：独立单设备基线已完成；专属容器直接初始化仍受 `aclInit 507899 Resource_Busy` 阻塞，正式测量使用同一物理 NPU 6 的独立宿主机运行库路径。未修改或停止其他 Agent 容器。

## 环境与复现

- 分支：`feat/prof-002`；正式测量代码提交：`7267bbe818093224f261f290d74055e002710d2e`（工作区无改动）。
- 模型：只读共享 `/home/daizijian/shared_models/Qwen3.5-0.8B`；config SHA-256 `b90b86f3...b4204`；safetensors SHA-256 `04b1c301...f4696`。
- Ascend 910C，物理 NPU 6；`ASCEND_RT_VISIBLE_DEVICES=6`，容器内/运行库逻辑设备 `npu:0`，ACL 查询确认 physical=6。硬件名称 `Ascend910_9382`，CANN 9.0.0，torch_npu 2.10.0，PyTorch 2.10.0+cpu，Python 3.11.15，单线程。
- dtype FP32、greedy、EOS disabled、capacity=512、token budget=256、profiling off。
- 每配置 3 次预热（连续 3 次相对范围 <= 0.10 即可），正式 5 次，交替顺序。独立参考由单独 `ModelRunner + Engine` 生成；正式请求要求 `finish == length`、输出完全一致、free slots 回 512、allocated 回模型基线。
- 复现命令：

```bash
cd /home/daizijian/shener/deepinfer/nano-prof-baseline
bash benchmarks/prof_baseline_host.sh -m benchmarks.prof_baseline \
  --model /home/daizijian/shared_models/Qwen3.5-0.8B --device npu:0 \
  --repeats 5 --warmups 3 \
  --output /home/daizijian/experiment_outputs/nano-prof-baseline/formal.json

python3 -B -m benchmarks.prof_baseline_report \
  docs/new_job/profiling_optimization/prof-002/formal.json
```

`prof_baseline_host.sh` 使用 C 输出目录中的独立 Python/CANN 运行库与宿主机驱动；它显式限制 `ASCEND_RT_VISIBLE_DEVICES=6`，不会使用其他卡。`nano-prof-baseline` 容器本身已验证只读模型挂载和 `/work` 导入，但直接 `aclInit` 在物理 6 上返回 `507899 Resource_Busy`；这是环境限制，未通过修改其他容器绕过。

## 指标定义

- Prefill：从提交首 token 求解开始到同步完成；`ttft_ms` 与 `e2e_ms` 定义相同，包含这一单次 prefill 的模型执行和 host 调度/同步。
- 单请求 Decode：`ttft_ms` 为首 token 前 prefill；`steady_decode_ms` 为首次到末次交付期间；`decode_tps=(输出数-1)/steady_decode_s`；`e2e_tps` 为全部实际输出 token 除以首 token 前开始到末次交付的墙钟时间；`tpot_ms` 为稳态平均交付间隔；`itl_*` 为 64 个间隔。
- 批量 Decode：`decode_tps=batch*(输出数-1)/统一首末交付窗口`，`e2e_tps=batch*输出数/墙钟`；每请求 ITL 与最大 ITL 均保留，不用单请求吞吐相加。
- 显存：`model_bytes` 为模型基础 allocated；`peak_bytes` 为 `npu.max_memory_allocated`；`incremental_peak_bytes=peak_bytes-model_bytes`；`after_release_bytes` 为请求释放后的 allocated；`kv_allocated_bytes` 为完整 512-slot KV cache 逻辑分配量，`kv_used_bytes` 按实际预留 slots 折算。`peak_reserved_bytes` 只作为 allocator 统计，不是整卡峰值。

## 结果（5 次中位数，min–max 见 JSON/CSV）

| 用例 | Prefill/首 token | Steady Decode | ITL p95 | E2E吞吐 | 增量峰值显存 |
|---|---:|---:|---:|---:|---:|
| Prefill 32 | 112.9 ms, 283.7 input tok/s | N/A | N/A | 8.86 tok/s | 80.5 MiB |
| Prefill 128 | 352.2 ms, 363.6 input tok/s | N/A | N/A | 2.84 tok/s | 172.4 MiB |
| Prefill 256 | 670.5 ms, 381.9 input tok/s | N/A | N/A | 1.49 tok/s | 296.1 MiB |
| Decode 128→65 | TTFT 352.7 ms | 29.88 tok/s, TPOT 33.47 ms | 33.70 ms | 26.05 tok/s | 172.4 MiB |
| Batch1 64→65 | TTFT 189.1 ms | 29.82 tok/s, TPOT 33.53 ms | 33.68 ms | 27.85 tok/s | 110.8 MiB |
| Batch2 64→65 | TTFT 361.6 ms | 44.34 tok/s, TPOT 45.11 ms | 45.41 ms | 40.01 tok/s | 210.5 MiB |
| Batch3 64→65 | TTFT 527.9 ms | 52.50 tok/s, TPOT 57.14 ms | 57.62 ms | 46.58 tok/s | 308.5 MiB |

所有 35 次正式 trial 均 `valid=True`：输出与独立参考逐 token 一致、请求 `finish=length`、free slots 恢复 512、release 后 allocated 回到 `3,009,733,632 B`。`prefill.svg` 和 `batch.svg` 展示输入长度与 Prefill 时间、活跃批量与稳态吞吐/ITL 的对照。

## 结论与限制

- 单请求稳态 Decode 约 29.9 tok/s；批量 2/3 的稳态总吞吐约 44.3/52.5 tok/s，但每请求 ITL p95 同时上升至 45.4/57.6 ms。吞吐提升配置降低了单请求尾延迟，二者不能混为一个结论。
- 本结果只覆盖单设备 Qwen3.5-0.8B FP32 greedy、固定合成 token IDs、同步 BatchEngine 和关闭 profiling；不能外推 HTTP 服务 P99、真实文本质量或整模型 production throughput。
- 混合 Azure 回放的 A/B 指标与采集接口未在本分支合并，因此本报告未将其作为已验收数据；该部分是协调端集成后的待复测项。
- 专属容器直接执行仍受 ACL 资源映射错误影响；正式测量路径与容器挂载、模型目录和设备号已记录，环境限制不应当被隐藏。
