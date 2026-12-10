# PD 分离：把 prefill 和 decode 拆给两个 worker

[返回实验目录](../README.md) · [M0/M1 多请求 1P1D](M0_M1.md) · [线程版收尾](HARDENING.md) · [独立进程 1P1D](PROCESS_1P1D.md) · [上一项：混合调度](../chunked_prefill/README.md) · [下一项：INT8 KV](../kv_cache_quant/README.md) · [源码映射](../../SOURCE_MAP.md)

M0/M1 的多请求异步版本见 [M0_M1.md](M0_M1.md)；本页保留单请求状态交接原型。

目标是在单机双卡上做一个可验证的 1P1D 原型：P 负责把 prompt 算成 KV 和递推状态，并产生第一个 token；D 导入这些状态后继续 decode。重点不是吞吐，而是**交接清单和正确性**：哪些张量必须传、传错会怎样、首步 logits 是否一致。

## 实现边界

- 单进程、单请求、FP32、greedy；P 和 D 各加载一份 Qwen3.5-0.8B。
- 容器把两张物理卡映射成 `npu:0` 和 `npu:1`；P 在 `npu:0` 分块 prefill，D 在 `npu:1` decode。
- 状态通过 `to("cpu")` 暂存后复制到 D，是主机中转，不是 RDMA/NVLink；没有后台线程或多请求并发。
- 这是教学原型，不是生产 PD 服务，也不据此声称加速。

## 交接清单

Qwen3.5 是混合架构，24 层中 6 层完整注意力、18 层线性注意力。只传 attention KV 不够，D 还必须拿到卷积窗口和 delta-rule 递推状态。

| 状态 | 来源 | 本次大小（96 token prompt） |
| --- | --- | ---: |
| 6 层完整注意力 K/V | `cache.keys/values` 的 prompt 槽位 | 2,359,296 B |
| 18 层递推矩阵 | `cache.linear_states[(rid, layer)][1]` | 18,874,368 B |
| 18 层卷积窗口 | `cache.linear_states[(rid, layer)][0]` | 1,327,104 B |
| **合计** | 48 个张量 | **22,560,768 B（约 21.5 MiB）** |

这个负载下**递推状态比 prompt KV 大得多**。短上下文 PD 的瓶颈可能在状态拷贝，而不是 attention KV；更长的 prompt 会改变比例。

## 正确性检查

实机：Qwen3.5-0.8B，FP32，prompt 96 token，输出 24 token，容量 256，prefill 预算 32，重复 2 次。

| 检查 | 结果 |
| --- | --- |
| PD 与单卡输出 | 24 个 token 完全一致（2 次重复） |
| D 首步 decode logits 与单卡 | 最大绝对差 `0.0` |
| 状态张量 | 6 个完整层 + 18 个线性层全部交接 |
| 结束回收 | 两个 runner 的前缀、线性状态和槽位均清空 |

实现过程中先出现过“token 从第 3 个开始偏离”。原因是导入用了 `cache.keys[layer][list(slots)].copy_(...)`：高级索引返回副本，`copy_` 没有写回缓存。改成 `index_copy_` 后，首步 logits 和后续 token 都完全对齐。这条 bug 也写进了 `tests/test_pd.py`，防止以后回归。

## 时间分解

同设备对照把“设备性能差异”从“交接开销”里分离出来：P 和 D 都放在 `npu:0`，仍执行导出、主机中转和导入。

| 运行方式 | prefill | 导出 | 传输 | 导入 | decode | 总计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 双卡 PD（npu:0 → npu:1） | 633.1 ms | 8.1 ms | 8.8 ms | 1.1 ms | 726.0 ms | 1380.8 ms |
| 同卡对照（npu:0 → npu:0） | 312.3 ms | 6.7 ms | 7.6 ms | 1.2 ms | 733.0 ms | 1064.2 ms |
| 同卡单 runner 基线 | — | — | — | — | — | 1045.5 ms |
| 同卡 D 上单 runner 基线 | — | — | — | — | — | 1048.1 ms |

- 同卡对照的 PD 比单 runner 多 **16–19 ms（约 1.5%）**，其中纯传输约 7.6 ms；这是本环境能干净归因的交接成本。
- 双卡时 P（物理 8）的 prefill 明显慢于 D（物理 6），所以 PD 总时间落在 local-P 和 local-D 之间。**不能把双卡总时间差当作 PD 的收益或损失**；需要 profiler 或同型号同负载设备才能比较计算吞吐。
- 重新排序/重叠传输、把 decode 与下一请求的 prefill 重叠，都是后续工作。

## 复现

仓库根目录执行。设备编号按机器空闲情况设置：

```bash
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID_P=8 NPU_ID_D=6 \
bash scripts/run-pd-local.sh --repeats 2 --output /outputs/pd.json

# 同卡对照：只映射一张卡，两个 runner 都放在 npu:0
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 \
bash scripts/run-local-npu.sh -m minideepinfer.verify_pd \
  --model /model --p-device npu:0 --d-device npu:0 --repeats 2 \
  --output /outputs/pd-same-device.json
```

原始报告在 [`results/2026-12-05/`](results/2026-12-05/)：`pd-npu.json` 是双卡，`pd-same-device-npu.json` 是同卡对照。报告保存逐次时间、状态字节、层数、token、首步 logits 误差和源码 SHA。

## 面试复盘

**问：PD 分离要传什么？** 完整注意力的 K/V、线性注意力的卷积窗口和递推矩阵，以及请求的已缓存位置和待消费 token。少了递推状态，D 的 logits 会从第一步就错。

**问：第一个 token 由 P 采样，D 需要它的 KV 吗？** 本次 P 只把第一个 token 当“待输入”交给 D；D 在第一次 decode 时写入它的 KV，再预测第二个 token。因此交接的 KV 只覆盖 prompt，位置从 `len(prompt)` 继续。

**问：怎么证明交接正确？** 不仅比较最终文本，还比较 D 首步 logits 与同卡路径，最大差为 0；同时检查状态张量已写回、槽位和线性状态最终清空。

**问：为什么同卡也要测？** 双卡设备性能不同，总时间差不能直接归因给 PD。同卡对照把导出/传输/导入单独隔离出来，得到约 1.5% 的交接开销。

**问：下一步做什么？** 多请求异步 PD、传输与 decode 重叠、分页/分块传输、真实 RDMA，以及把 397B MoE 的专家状态和分层缓存纳入交接清单。

## 局限

单请求、FP32 eager、主机中转、同进程；没有网络协议、重试、超时、压缩或并发；没有 profiler；设备型号/频率差异会影响总时间。状态大小按本次 96 token 负载计算，不能直接外推到长上下文或 BF16。
