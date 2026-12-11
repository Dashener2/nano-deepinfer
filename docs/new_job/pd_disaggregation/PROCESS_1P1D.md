# 独立进程 1P1D 原型（PD-025～PD-028）

[返回 PD](README.md) · [线程版收尾](HARDENING.md) · [工作目录](../README.md)

本页记录线程版冻结后的独立进程迁移。当前完成 **正常多请求和取消 smoke**；进程故障矩阵、进程容量拒绝和进程级性能结论仍按未运行处理。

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

- P PID `880`，D PID `881`；启动/加载约 **6158.2 ms**，与稳定服务时间分开。
- A/B/C 全部 finished，输出与独立本地参考一致；D 首步 logits 最大差 `0 / 1.717e-05 / 0`。
- D 最大 batch=2；P(B) 与 D(A) 主机函数区间最大重叠约 **148.8 ms**。
- `service_elapsed_ms=1927.6 ms` 不含参考；`reference_ms=3455.1 ms` 单独记录。
- 三个请求 `release_ack=True`，P/D 前缀、线性状态和槽位清空。
- 进程版 transfer/import 明显高于线程版（例如 A transfer 171 ms、import 92 ms），说明 IPC/拷贝成本真实存在，不宣称进程版更快。

取消：[pd-process-cancel-npu.json](results/2026-12-10/pd-process-cancel-npu.json)。B 在 900 ms 取消，A/C 成功完成，资源清空；P/D 仍是不同 PID。

容量/背压：[pd-process-capacity-npu.json](results/2026-12-10/pd-process-capacity-npu.json)。4 个 200-token 请求、输出 32、容量 512、在途 4；`reserve_rejections=18`，最终四个请求全部完成、输出匹配参考，D batch=2，资源清空。该报告补上了独立进程的 reject→恢复路径。

## 未运行/边界

- PD-027 的启动未 ready、P/D 各阶段崩溃、部分导入后子进程退出、父进程崩溃/孤儿资源测试尚未实现。
- 进程版 D 容量压力已形成确定性 reject（18 次），但只验证“拒绝后重试完成”，没有测量背压对入口延迟的细节。
- 未做多 P/D、RDMA、跨机网络、张量并行；设备时间线仍是主机 Worker 区间，不是同步 NPU 事件时间线。
- 进程版只验证正常与取消；不能据此宣称故障可恢复或性能提升。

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

测试：`test_pd_codec` 1 项、`test_pd_runtime` 16 项、`test_pd` 2 项通过；完整 315 项、306 通过，9 项 `test_qwen3_5` 环境失败。

## 面试复盘

**问：独立进程和线程版差别是什么？** 进程边界强制状态序列化和 IPC；本版用显式 metadata+FP32 payload，而不是共享 Python Request。代价是启动约 6.3 s、transfer/import 增加。

**问：如何证明是两个进程？** 报告记录不同 PID、ready 中的 device/model_id 和各自退出状态；不是“两个 Worker 在同一个进程”。

**问：能宣称多进程 PD 已完成吗？** 不能完整宣称：正常/取消 smoke 完成，但 PD-027 故障矩阵、进程容量拒绝和进程级性能矩阵未运行。

## 下一步

先补 PD-027：启动失败、P/D 各阶段崩溃、部分导入退出、父崩溃/孤儿资源；再补进程容量压力与可比较性能。之后才考虑 1P2D/2P1D/2P2D。
