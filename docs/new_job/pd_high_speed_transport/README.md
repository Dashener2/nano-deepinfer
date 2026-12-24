# PD 高速互联传输最终专项报告

## 结论

在本机实际可用的 Ascend910C 环境中，拓扑探测显示：相邻封装设备为 **SIO**，跨相邻封装设备为 **HCCS_SW**；未探测到可宣称的 UB/灵衢 UB 直连能力，因此本报告不写 UB。

本轮实现并验证了独立的 `hccl_p2p` 数据面：状态描述符、FP32/INT8 连续 Buffer、HCCL P2P Send/Recv、Stream/Event 生命周期和源端 ACK 释放。原有 `host_staging` 保持为基线。真实 Qwen3.5-0.8B 交接中，HCCL P2P 将约 22 MiB 状态的完整交接窗口从约 119～127 ms 降至约 2.5～3.1 ms；长上下文 2048/4096 仍保持约 4.5～17.6 ms，而 Host staging 为约 155～926 ms。状态正确性、首步 logits、逐 Token 输出、INT8 head/group、取消和故障回收均有独立证据。

## 交付与提交

|阶段|提交|
|---|---|
|HCCL P2P microbenchmark 和 direct buffer transport|`88cc579`|
|独立 PD Session、状态租约、Host/P2P E2E|`fc76bc9`|
|本报告与原始真机数据|待本报告提交|

代码冻结在 `fc76bc9` 后重跑了 96 Token、mixed 和长上下文全部正式数据。早期 `88cc579` 的旧版本结果保留在 `initial-partial.json`，本报告只使用最终源码版本结果：`e2e-96.json`、`e2e-mixed.json`、`e2e-long.json`。

## 硬件与互联能力

- 物理 Ascend910：0～15，共 16 个芯片；容器独立实验映射物理 2/3/4/5 到逻辑 npu:0/1/2/3。
- 逻辑 0→1：物理 2→3，`SIO`。
- 逻辑 0→2：物理 2→4，`HCCS_SW`。
- `torch_npu=2.10.0`、PyTorch `2.10.0+cpu`、CANN `9.0.0`、Python `3.11.15`。
- HCCL 可用；直连实验未使用 UB，原因是拓扑工具没有显示 UB/灵衢 UB。
- 原容器仅映射物理 0/1 且有其他进程；独立容器 `nano-pd-link` 映射物理 2/3/4/5，实验时未发现本实验以外的 NPU 进程。

拓扑原始证据：[mapping.txt](mapping.txt)、[topology.txt](topology.txt)、[before.txt](before.txt)。

## Microbenchmark

每个消息规模预热 3 次、正式 25 次，Host staging 与 HCCL P2P 交替。表中带宽为有效 payload / P50 交接时间，物理协议开销未计入。

### SIO：物理 2→3

|消息|Host staging P50/P95 ms|Host GB/s|HCCL P2P P50/P95 ms|HCCL GB/s|
|---:|---:|---:|---:|---:|
|16 MiB|36.53/46.37|0.46|0.35/0.61|48.33|
|20 MiB|34.46/46.27|0.61|0.38/0.46|55.50|
|256 MiB|951.68/1013.48|0.28|2.14/2.83|125.46|

### HCCS_SW：物理 2→4

|消息|Host staging P50/P95 ms|Host GB/s|HCCL P2P P50/P95 ms|HCCL GB/s|
|---:|---:|---:|---:|---:|
|16 MiB|33.02/39.46|0.51|0.38/0.66|43.70|
|20 MiB|39.62/45.79|0.53|0.44/0.58|47.80|
|256 MiB|862.14/893.36|0.31|2.56/2.85|105.04|

完整 4 KiB～256 MiB 原始数据：[sio.json](sio.json)、[hccs.json](hccs.json)、[micro-summary.csv](micro-summary.csv)。

## 状态布局和实现

`pd_transport.py` 的直接 Buffer 包含：

- 6 个 full-attention 层 K/V；
- 18 层 GatedDeltaNet Conv History；
- 18 层 FP32 Recurrent State；
- INT8 head/group 格式下的 K/V Scale；
- 逻辑层、类别、dtype、shape、offset 组成的设备 descriptor。

P/D 两端独立按模型配置和 prompt length 构造 Layout，状态只在设备 Buffer 中打包与恢复。Python 控制面只传 reservation ticket、handoff ID、shape/size 等轻量元数据。Direct Buffer 在 P2P 完成和 D 恢复前不释放；D 恢复后通过 ACK 触发源端 lease 释放。异常会 poison session，不在 in-flight Buffer 上静默复用。

现有 `pd_state.py`/`pd_codec.py` 的 CPU staging 路径保留，作为正确性和性能基线。Direct 不是默认 PD 路径，必须显式使用新实验入口。

## 真实状态交接结果

正式 E2E 使用最终源码 `fc76bc9`，每种格式分别记录 Host staging/HCCL P2P，预热两次、正式五组 AB/BA。每种格式的每个长度均校验状态、首步 logits、输出和资源清理。

### 96 Token 交接窗口

|格式|Host staging P50 handoff|HCCL P2P P50 handoff|HCCL P95|状态/输出|
|---|---:|---:|---:|---|
|FP32|约119.5 ms|约2.5 ms|约3.1 ms|PASS|
|INT8 head|约118.4 ms|约3.1 ms|约4.1 ms|PASS|
|INT8 group32|约114.4 ms|约3.0 ms|约3.2 ms|PASS|

### 长上下文交接窗口

|格式/长度|Host staging P50|HCCL P2P P50|
|---|---:|---:|
|FP32 / 2048|约529.9 ms|约4.9 ms|
|FP32 / 4096|约926.1 ms|约6.4 ms|
|INT8 head / 2048|约186.6 ms|约10.4 ms|
|INT8 head / 4096|约296.9 ms|约17.6 ms|
|INT8 group32 / 2048|约160.5 ms|约10.3 ms|
|INT8 group32 / 4096|约320.8 ms|约17.4 ms|

这里的 handoff 窗口包含导出/打包、设备传输等待、D 端恢复和同步；不是单纯链路带宽。20 MiB Microbenchmark 的 HCCL P2P 有效带宽为 SIO 55.50 GB/s、HCCS_SW 47.80 GB/s；真实 FP32 96 Token 状态约 22.56 MiB，完整交接约 2.5～3.1 ms。

原始 E2E：[e2e-96.json](e2e-96.json)、[e2e-long.json](e2e-long.json)、[e2e-mixed.json](e2e-mixed.json)、[e2e-summary.csv](e2e-summary.csv)、[report-metrics.json](report-metrics.json)。

## 正确性与异常

- 96 Token、mixed 负载、FP32、INT8 head、INT8 group 的 Host/P2P 状态恢复通过；D 端逐项比较 6 full KV 层、18 Conv History、18 Recurrent State。
- 首步 logits 与独立本地参考比较，最大差为 0 或低于现有 FP32 对照误差；输出 Token、终态和资源清理通过。
- `e2e-check.json` 保留正确性专门运行，覆盖 12 组格式/后端/负载组合。
- `e2e-cancel.json` 记录 P2P 传输期间取消，资源清理为 clean。
- `e2e-fault.json` 记录 Worker 故障注入，两个 Worker 被有界终止，未将故障写成 PASS。
- 新增 `tests.test_pd_transport` 与已有 PD codec/runtime/tests 共 24 项通过。

## 运行和复现

```bash
set -eu
R=docs/new_job/pd_high_speed_transport
bash "$R/run.sh" -m benchmarks.pd_link --devices npu:0,npu:1 \
  --output /tmp/pd-sio.json
bash "$R/run.sh" -m benchmarks.pd_link --devices npu:0,npu:2 \
  --output /tmp/pd-hccs.json
bash "$R/run.sh" -m benchmarks.pd_handoff --mode check \
  --lengths 96,mixed --formats fp32,int8_head,int8_group \
  --output /tmp/pd-check.json
bash "$R/run.sh" -m benchmarks.pd_handoff --mode pair \
  --lengths 32,64,96,128,512,1024,2048,4096 \
  --formats fp32,int8_head,int8_group --output /tmp/pd-long.json
python3 -B -m benchmarks.report_pd_high_speed_transport
```

## 最终判断

**PD-TRANSPORT-001/002/004/005/006：已形成真实可复核证据。** 目标状态通过 HCCL P2P 设备 Buffer 直接搬运，实际链路为 SIO/HCCS_SW，不是 UB。

完整状态交接相比 Host staging 降低约一个数量级，96 Token FP32 从约 119.5 ms 降到约 2.5 ms，4096 Token FP32 从约 926 ms 降到约 6.4 ms。混合请求的 P2P P95 有 20～76 ms 尾部，主要来自并发 Decode、HCCL stream 等待和状态恢复，不等同于 Microbenchmark 带宽。

**PD-TRANSPORT-003/生命周期实现已完成；PD-TRANSPORT-005 的多格式和异常证据已完成。** 当前限制是新后端尚未接入原有 `pd_process.py` 默认生产 coordinator，且取消/故障测试已证明有界回收但不代表故障后会话可继续服务。建议后续在独立审查后，将 `HCCLChannel` 接到生产 coordinator，保留 Host staging fallback 但显式报告 backend，不能静默回退。
