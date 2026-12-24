# PD 高速互联传输专项反馈

## 结论

在 Ascend910C 服务器上确认物理 2→3 为 SIO、物理 2→4 为 HCCS_SW；未发现 UB/灵衢 UB，报告不宣称 UB。新增 HCCL P2P 连续 Buffer 数据面，在真实 Qwen3.5-0.8B FP32/INT8 head/INT8 group 状态交接中通过逐项状态、首步 logits、输出和资源回收验证。

## 任务状态

- PD-TRANSPORT-001：PASS，硬件拓扑、驱动/CANN/torch_npu/HCCL 和映射已归档。
- PD-TRANSPORT-002：PASS，SIO/HCCS_SW 4 KiB～256 MiB 各 25 次稳态测量。
- PD-TRANSPORT-003：PASS，descriptor、预分配 slab、Buffer 复用和生命周期租约已实现。
- PD-TRANSPORT-004：PASS，Host staging 与 `hccl_p2p` 可切换，控制面/数据面分离，异步 Send/Recv、Event、源端 ACK 释放已验证。
- PD-TRANSPORT-005：PASS，FP32、INT8 head、INT8 group 真实状态恢复和取消/故障现场完成。
- PD-TRANSPORT-006：PARTIAL，真实长上下文和 mixed 端到端完成；P2P 明显降低交接窗口，但尚未接入原有 `pd_process.py` 默认 coordinator。

## 关键数字

- SIO 20 MiB P2P：P50 0.378 ms，P95 0.459 ms，约 55.50 GB/s。
- HCCS_SW 20 MiB P2P：P50 0.439 ms，P95 0.578 ms，约 47.80 GB/s。
- FP32 96 Token 完整交接：Host staging 约119.5 ms，P2P 约2.5 ms。
- FP32 2048 Token：Host staging 约529.9 ms，P2P约4.9 ms。
- FP32 4096 Token：Host staging 约926.1 ms，P2P约6.4 ms。

## 限制

P2P HCCL 实现和真实验证已经完成，但默认 PD coordinator 仍使用既有 host staging；故障场景为有界退出和资源状态验证，不宣称故障后会话可继续服务。混合请求中 P2P 尾延迟受 Decode 并发和恢复同步影响，不能用 Microbenchmark 带宽直接替代端到端性能。
