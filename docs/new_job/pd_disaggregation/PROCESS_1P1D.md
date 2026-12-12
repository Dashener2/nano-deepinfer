# 独立进程 1P1D 原型（PD-025～PD-028）

[返回 PD](README.md) · [线程版收尾](HARDENING.md) · [工作目录](../README.md)

独立进程 1P1D 已在双 NPU 验证正常多请求、取消、容量拒绝后恢复，以及六类进程故障和取消确认的五种事件顺序。跨会话恢复检查见[第十二轮反馈](../../GPT_suggestions/02_pd_disaggregation/2026-12-12_feedback_01.md)。

## 协议（PD-025）

新增 [pd_codec.py](../../../minideepinfer/pd_codec.py)：

- 元数据信封：协议版本、请求/handoff ID、模型身份、状态格式、prompt/位置/输出预算、EOS、首 token、tensor 数量、payload 长度和 SHA-256。
- 张量描述符：类别（KV/linear）、层、K/V/history/recurrent、shape、FP32 dtype、offset/size。
- payload 是一段连续 FP32 字节；解码校验长度、checksum、descriptor 重复、shape/字节数、层集合完整性。
- 截断、额外尾字节、版本/checksum 错误、重复 descriptor 均拒绝。

模型身份 `model_identity()` 现在包含 config hash、safetensors index hash 和分片文件名/大小；P/D ready 握手必须与父进程身份一致。

## 进程与生命周期（PD-026）

新增 [pd_process.py](../../../minideepinfer/pd_process.py) 和 [verify_pd_process.py](../../../minideepinfer/verify_pd_process.py)：

- 协调端用 `multiprocessing` spawn 两个独立子进程；P 进程设备 `npu:0`，D 进程 `npu:1`；TP=1，只占 2 chip。
- 每个子进程加载自己的模型，发送 `ready`（PID、device、model_id、protocol、capacity）；父端等 P/D 都 ready 后才接受请求。
- 请求、状态帧、ACK、取消、释放和故障都通过显式消息；状态经 codec 编码后走主机队列，不共享可变缓存/Python 对象。
- 父端等待超时会 terminate 两个子进程；启动失败不进入 pending。
- 正常结束时 stop→drain→worker status；退出后父端检查 PID/退出状态并单独运行本地参考。

## 实机正常结果

环境：Qwen3.5-0.8B、FP32、P/D 两个独立 PID、主机中转。报告：[pd-process-npu.json](results/2026-12-10/pd-process-npu.json)。

- P PID `11380`，D PID `11381`；启动/加载约 **7788.6 ms**，与稳定服务时间分开。
- A/B/C 全部 finished，输出与独立本地参考一致；D 首步 logits 最大差 `0 / 1.717e-05 / 0`。
- D 最大 batch=2；P(B) 与 D(A) 主机函数区间最大重叠约 **65.5 ms**。
- `service_elapsed_ms=2206.0 ms` 不含参考；`reference_ms=4406.9 ms` 单独记录。
- 三个请求 `release_ack=True`，P/D 前缀、线性状态和槽位清空。
- 进程版 transfer/import 明显高于线程版（例如 A transfer 171 ms、import 92 ms），说明 IPC/拷贝成本真实存在，不宣称进程版更快。

取消：[pd-process-cancel-npu.json](results/2026-12-10/pd-process-cancel-npu.json)。B 在 900 ms 取消，A/C 成功完成，资源清空；P/D 仍是不同 PID。

容量/背压：[pd-process-capacity-npu.json](results/2026-12-10/pd-process-capacity-npu.json)。4 个 200-token 请求、输出 32、容量 512、在途 4；`reserve_rejections=4`，最终四个请求全部完成、输出匹配参考，D batch=2，资源清空。该报告补上了独立进程的 reject→恢复路径。

## 首轮故障注入记录

已加入 `--corrupt-state`、`--fault-worker`/`--fault-after-ms` 和 watchdog，实机得到 3 个有界失败报告：

| 场景 | 报告 | 观察 |
| --- | --- | --- |
| D 收到损坏状态帧 | [pd-process-corrupt-npu.json](results/2026-12-10/pd-process-corrupt-npu.json) | decode health=failed，3 请求 failed，进程以错误码退出，clean_decode=False |
| D 空闲/准 decode 时被 terminate | [pd-process-kill-d-npu.json](results/2026-12-10/pd-process-kill-d-npu.json) | decode health=failed，worker_fault=True，父端有界退出 |
| P prefill 时被 terminate | [pd-process-kill-p-npu.json](results/2026-12-10/pd-process-kill-p-npu.json) | prefill health=failed，请求 failed，clean_prefill=False |

后续验证按阶段注入 ready 前退出、ready 后空闲 D 退出、状态帧损坏、P 导出后退出、D 导入后且 P release 前退出，以及父进程异常退出。父异常场景由独立的 Linux subreaper 等待两个被收养的 Worker 并取得退出码。[原始报告](results/2026-12-11/)

## 未运行/边界

- 容量压力复测触发 4 次拒绝，四个请求最终完成。
- 未做多 P/D、RDMA、跨机网络、张量并行；设备时间线仍是主机 Worker 区间，不是同步 NPU 事件时间线。
- 故障后会话终止。强制退出侧的设备缓存回收情况记为 `unknown`，下次使用前需检查设备。

## 1P2D 控制面起步

`pd_router.py` 和 `pd_topology.py` 已加入容量感知路由器与固定拓扑模型。当前控制面验证覆盖 1P2D、2P1D、2P2D、1P3D 和 4 共置：

- 选择有足够 free slots 的健康 D，按已用容量选择目标；
- 容量不足的 D 被过滤，不会收到 reserve；
- D 失败后隔离该目标，受影响请求可切换到另一健康 D；
- 重复故障通知幂等，释放后容量恢复。
- 2P1D 的多 P 发送方选择、2P2D 的 P/D 组合、1P3D 的多 D 容量过滤和 4 共置的四个发送目标。

这些测试尚未把多 Worker 拓扑接入独立进程 coordinator，因此不能写成“1P2D/2P1D/2P2D 已完成”。`verify_pd_topology` 在当前 2 设备环境中将五种拓扑的端到端状态明确记录为 `not_run`，但控制面均通过。下一阶段接入多个 `ProcessProxy`，保留 host-staged、无 RDMA 和 `resource_confidence=unknown` 的报告字段。

`RoutedDecodeProxy` 已把多个真实 `ProcessProxy` 的生命周期和请求绑定到容量路由器。事件转发会给 failed/worker_failed 加上具体 D 名称，无目标容量会转成正常 `reserved(ok=False)` 事件。fake proxy 已验证 reserve/import/release/cancel、容量拒绝和失败切换，多 D 实机入口已通过 2P1D、2P2D、1P3D 和 3P1D。

多 D 实机入口现已通过 2P1D、2P2D、1P3D 和 3P1D。统一字段与 4 共置基线见[pd-topology-comparison-npu.json](results/2026-12-12/pd-topology-comparison-npu.json)。所有请求输出匹配参考，所有参与进程 clean 并退出。4 共置使用四个独立的同设备 P/D 基线，时延不能直接解释为多进程 PD 吞吐提升。

第十三轮补充了真实 1P2D 容量与 failover 报告。容量报告记录 `decode-0/decode-1` 各自路由、1 次唯一 `route_rejected`、释放后的后续路由和所有请求完成。failover 报告记录 D0 终止后 A 切到 D1，`fault_control_ok=True`，故障 D 的总体 cleanup 仍保持 false/unknown。

## 命令

```bash
# 本机已有容器（两个逻辑设备）
docker exec -e OMP_NUM_THREADS=1 -w /workspace/deepinfer/mini-deepinfer \
  flagos-op-ascend-daizijian python3 -B -m minideepinfer.verify_pd_process \
  --model /model --p-device npu:0 --d-device npu:1 \
  --capacity 512 --budget 32 --max-inflight 2 \
  --output /workspace/deepinfer/mini-deepinfer/outputs/pd-process.json

# 取消
... --cancel B --cancel-after-ms 900 --output /outputs/pd-process-cancel.json

# codec / 线程边界回归
python -m unittest tests.test_pd_codec tests.test_pd_runtime tests.test_pd -v
```

测试：`test_pd_codec` 1 项、`test_pd_runtime` 17 项、`test_pd` 2 项通过；完整 316 项、307 通过，9 项 `test_qwen3_5` 环境失败。

## 面试复盘

**问：独立进程和线程版差别是什么？** 进程边界强制状态序列化和 IPC；本版用显式 metadata+FP32 payload，而不是共享 Python Request。代价是启动约 6.3 s、transfer/import 增加。

**问：如何证明是两个进程？** 报告记录不同 PID、ready 中的 device/model_id 和各自退出状态；不是“两个 Worker 在同一个进程”。

**如何复测进程退出？** 在双 NPU 容器内运行 `PD_MODEL=/model OMP_NUM_THREADS=1 python3 -B -m unittest tests.test_pd_process_matrix`。设置 `PD_REPORT_DIR` 可保留各场景的原始 JSON，请使用新的结果目录。
