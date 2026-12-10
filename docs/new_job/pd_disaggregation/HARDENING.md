# PD 第三轮收尾：验收、预算与时间口径

[返回 PD](README.md) · [M0/M1](M0_M1.md) · [工作目录](../README.md)

对应 GPT 建议 PD-008～PD-013。M0/M1 的实现保留，本页只记录修正与证据。

## PD-008：失败不再被空列表汇总成通过

`PDCoordinator._report()` 现在分别计算：

- `expected_terminals` 与每个请求实际终态；
- `unexpected_failures`、`finished_count`、`cancelled_count`、`failed_count`；
- `outputs_match_reference`（只有在有 finished 请求时才是 bool，否则 `null`）；
- `numerical_logits_checked`（只有实际比较过 D 首步 logits 才是 bool，无 D 路径为 `null/not_applicable`）；
- 资源清理、`workers_stopped`、未结束请求。

总体 `passed` 只有在预期终态全部匹配、没有意外 failed、输出/数值没有被判为 False、两侧清理且 Worker 已退出时才为真。全部失败、部分失败、全部预期取消、max_new=1/EOS 和 runner 异常都有 CPU 测试。故障注入测试可以断言“请求 failed 且清理正确”，但报告的 `passed` 仍为 False。

## PD-009：字节预算与背压

- 新增 `estimate_state_bytes()`，在 P 导出前按模型配置估算 staging 大小。
- 协调端以每个请求的 `accounted_bytes` 唯一记账：提交时用估算值，P 导出后用实际值，D import 后归零；held 状态不再重复加自身，修复“40 MiB 被算成 80 MiB”的死锁。
- 单请求估算超过 `max_inflight_bytes` 时明确 failed，不静默等待。
- D reserve 失败时保留状态并重试；`reserve_rejections` 单独记录。
- 真实容量压力报告 [pd-multi-capacity-npu.json](results/2026-12-09/pd-multi-capacity-npu.json)：3 个 200-token prompt、输出 32、容量 512、在途 3；`reserve_rejections=5`，最终三个请求都完成，输出与参考一致，D batch=2，资源清空。峰值 staging 50,233,344 B。
- 该预算约束的是主机交接 staging；D 自己的 KV/递推缓存和 P 源缓存有各自生命周期，不能混在同一个计数器里。

## PD-010：停止、异常和取消

- `stop()` 现在返回 Worker 是否真正退出；`join` 超时、Worker 仍存活时 `workers_stopped=False`，不继续跑本地参考或宣称清理成功。
- `PrefillWorker` 导出异常和 `DecodeWorker` forward 异常在释放前显式 `synchronize()`；不再只凭 Python 异常假设设备已完成。
- 终态事件幂等：已 cancelled/failed 的请求忽略迟到的 decoded/imported；取消会清理 held、accounted bytes、源状态和目标槽位。
- CPU 覆盖：D runner 异常、取消、capacity/duplicate reserve、max_new=1/EOS、模型身份/层集合/形状拒绝。真实报告覆盖取消（B 900 ms）和容量 reject→恢复。
- 初版允许的边界：取消触发仍由协调端时间/用例控制；传输中取消的实机阶段覆盖尚未做，保留为未运行项。

## PD-011：时间口径

报告新增/拆分：

- `p_prefill_ms`：P prefill；
- `export_ms`：P 导出；
- `transfer_ms`：从导出结束到 D import 完成，包含主机队列/等待；
- `import_ms`：D import；
- `p_first_token_ms`：P 采样首 token（相对试验起点）；
- `d_first_decode_ms`：D 首次 decode 采样（相对试验起点）；
- `first_delivery_ms`、`e2e_ms`、`itl_ms`：从协调端实际收到/交付事件计时；
- `service_elapsed_ms`：PD 服务开始到 drain，不含本地参考；`reference_ms` 单独记录；
- `overlap_scope` 明确写为“host-side worker function intervals; not a synchronized NPU device timeline”。

`DecodeWorker` 在 `forward_batch()` 后显式同步，再记录 device-end 和 sample；协调端收到 decoded/imported 事件时才记录交付。当前 94.1 ms 等重叠数字仍只能说明主机侧函数区间有交集，不能当作精确 NPU 设备并行时间线；报告没有把参考验证时间算进 PD 服务吞吐。

## PD-012：边界测试与测试组织

- 非连续 D 槽位测试现在继续在 D 上做一次 decode，并与独立参考首步 logits 对照，不再只检查前缀存在。
- 状态层集合、形状、dtype、请求/交接身份、模型身份不匹配会明确拒绝。
- `PdBoundary*` 测试加依赖 skip；`unittest.main()` 移到所有测试类之后。
- `tests/test_pd_runtime.py` 8 项通过；`tests/test_pd.py` 2 项通过。真实报告记录 finished/cancelled/failed、数值比较数和资源清理，不用单个 `passed` 覆盖所有维度。

## PD-013：阶段命名

当前准确状态是：

```text
已完成：双设备、多请求、同进程双线程、主机中转的状态交接原型
本轮：修正验收/预算/清理/时间口径
下一阶段：独立进程 1P1D
再之后：1P2D / 2P1D → 2P2D → 固定设备预算配比
```

不是“独立进程 Worker 已验收”，也不是多 P/D 或 RDMA 版本。

## 证据

- 主报告：[pd-multi-npu.json](results/2026-12-09/pd-multi-npu.json)
- 取消：[pd-multi-cancel-npu.json](results/2026-12-09/pd-multi-cancel-npu.json)
- 容量/背压：[pd-multi-capacity-npu.json](results/2026-12-09/pd-multi-capacity-npu.json)
- 原单请求：[results/2026-12-05/pd-npu.json](results/2026-12-05/pd-npu.json)（保留）

## 未运行与下一步

- 真实传输阶段取消、迟到 ACK、Worker 进程崩溃、p99、长期稳定性未覆盖；CPU 只覆盖合成故障。
- 跨进程序列化、共享缓冲所有权、进程存活检查与退出握手是下一阶段。
- 多 P/D 和固定 4 设备配比留给 M2/M3。
