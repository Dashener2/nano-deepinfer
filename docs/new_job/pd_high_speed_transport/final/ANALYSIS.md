# 高速互联最终更新（当前分支源码绑定）

- 当前 PD Goodput 分支源码 SHA：`3d06ce628cb0f3061fd08c7469af3e8601f589cd`
- 高速互联 raw 与本文件均由当前 SHA 重新生成；上一版 `41557b5` 的 `pd_direct.py` raw 不再被复用。
- `verify_pd_final.py` 已修复：正式性能聚合只接受 `warmup=false` 的五轮数据；两轮 warmup 仅用于启动/communicator readiness，不进入 P50/P95/吞吐/Goodput。回归测试见 `tests/test_verify_pd_final.py`，两个 warmup 污染负例均通过。

## 验收

- Correctness：54/54，2,596 状态检查，最大 logit error 0.0。
- Formal performance：27 case × 5 formal groups/backend；每 case 的正式请求数为 5/15（不含两轮 warmup）。
- Cancel：9/9；Fault：9/9；Topology：1P1D/1P2D/2P1D/2P2D 均通过。
- 独立验收：`verifier.txt` = `PASS`（不带 `--allow-partial`）；`verifier-selftest.txt` 负例拒绝；CPU 回归测试通过。

## Formal metrics after warmup fix

- FP32 mixed：HCCL P2P handoff P50/P95 `3.064/4.273 ms`，Host staging `106.193/163.576 ms`；P2P formal Goodput `28.20 tok/s` vs Host `24.74 tok/s`。
- INT8 head 2048：HCCL P2P handoff P50/P95 `6.140/7.953 ms`；Host `156.777/166.232 ms`。
- INT8 group32 4096：HCCL P2P handoff P50/P95 `6.411/6.538 ms`；Host `~197/250 ms` 量级（完整表见 `README.md`/`metrics.json`）。
- SIO/HCCS_SW formal microbenchmark 与带宽重新从当前 raw 生成；SIO/HCCS_SW 是实际拓扑链路，未将其描述为 UB。

## 碎片化 KV 与通信证据

- `fragmentation.json`：真实 Ascend 910C NPU 上使用非连续偶数槽位恢复 96-token FP32 状态，38/38 张量状态检查通过，资源 clean，restore 约 `1.53 ms`。
- `communication-profile.json`：只聚合 `warmup=false` 的 HCCL P2P raw，包含 launch/wait/event、send launch、transfer、restore、handoff P50/P95/P99；逻辑 0→1 是物理 2→3 SIO，逻辑 0→2 是物理 2→4 HCCS_SW。无 UB 证据，因此报告不宣称 UB。
