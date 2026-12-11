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
- 真实容量压力报告 [pd-multi-capacity-npu.json](results/2026-12-09/pd-multi-capacity-npu.json)：3 个 200-token prompt、输出 32、容量 512、在途 3；`reserve_rejections=7`，最终三个请求都完成，输出与参考一致，D batch=2，资源清空。峰值 staging 50,233,344 B。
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
- `tests/test_pd_runtime.py` 14 项通过；`tests/test_pd.py` 2 项通过。真实报告记录 finished/cancelled/failed、数值比较数和资源清理，不用单个 `passed` 覆盖所有维度。

## PD-013：阶段命名

当前准确状态是：

```text
已完成：双设备、多请求、同进程双线程、主机中转的状态交接原型
本轮：修正验收/预算/清理/时间口径
下一阶段：独立进程 1P1D
再之后：1P2D / 2P1D → 2P2D → 固定设备预算配比
```

不是“独立进程 Worker 已验收”，也不是多 P/D 或 RDMA 版本。

## 第四轮：取消确认、安全释放和额度（PD-014～017）

### PD-014：取消命令与确认分离

- P/D 的 `cancelled` 消息带 source（prefill/decode）；协调端为每个请求记录 `cancel_pending`/`cancel_acks`。
- 协调端只在预期两侧都确认后完成取消；确认分支不再调用 `decode.cancel`，避免 cancel→确认→cancel 循环。
- 已 finished 的请求收到迟到取消确认不会改回 cancelled；failed 根因保留，取消确认只清理状态。
- CPU 测试覆盖全取消、取消后另一个请求继续、预算取消；真实取消报告 2 finished + 1 cancelled，资源清空。

### PD-015：同步失败不归还槽位

- P 导出/P prefill 和 D forward 异常分为“同步成功”和“同步失败”：
  - 同步成功：按确认范围 release，报告 failed，可继续；
  - 同步失败：Worker 标记 unsafe，停止接收后续请求，不 release 未确认资源，保留原始计算错误和同步错误。
- `stop()` 只有在线程真正退出时报告 stopped；unsafe 资源存在时 `clean_prefill/clean_decode=False`，不伪造空闲。
- CPU 注入 forward 失败、forward+sync 双失败均覆盖；正常实机报告 clean。

### PD-016：额度在持有者确认释放后归还

- 取消进入 `cancelling`，不立即从 `outstanding` 删除；P/D 两侧确认后才把 `accounted_bytes` 归零、释放 held/源状态并结束请求。
- 预算测试覆盖“单状态小于预算、两个状态总和超过预算”和“取消一个后另一个继续推进”；额度不在 ACK 前复用。
- 容量压力报告 `reserve_rejections=7`，三个请求最终完成、输出匹配参考、资源清空。
- `max_inflight_bytes` 是主机 staging 的预算账面值；D 缓存和 P 源缓存所有权分别记录。

### PD-017：导入前协议校验

- `import_state` 在修改目标缓存前校验：KV 层集合/长度/head layout/dtype、卷积窗口 channels/window、递推矩阵 value-head/key/value-dim、request/handoff 身份、first token/输出预算/EOS 元数据。
- 测试扰动卷积 shape、KV 长度、handoff ID 和模型身份，导入均明确失败；有效的非连续 D 槽位继续 decode 并与参考 logits 对照。
- 真实报告仍通过；单请求/多请求都使用同一协议。

当前 `tests/test_pd_runtime.py` 14 项通过；完整测试集 312 项、303 通过，9 项是 `test_qwen3_5` 的参考环境失败。

## 第五轮：取消状态机与 release ACK（PD-018～021）

- **PD-018**：取消请求先从 `pending` 移除，准入只接受 `queued`；计划到达前取消不会再次 submit。新增可控 CPU 用例覆盖到达前取消。
- **PD-019**：加入集中式事件守卫 `_event_allowed()`：`cancelling` 只接受取消/失败确认，迟到 prefilled/reserved/imported/decoded/finished 不恢复调度、不交付 token；已终止请求的迟到确认幂等。额度只在双方确认后归零。
- **PD-020**：P 的 release 命令现在返回 `released` 确认；D import ACK 后协调端保留 held/staging 额度，直到 P release ACK 才清零。主报告每个 D 路径请求 `release_ack=True`；`outstanding` 在 release 确认前不会收敛。
- **PD-021**：导入异常区分校验失败与复制失败；校验失败可直接释放，复制异常先同步，同步失败则隔离资源。测试入口移到文件末尾，边界类均有依赖 skip。
- 当前 `tests/test_pd_runtime.py` 14 项通过；完整测试集 312 项、303 通过，9 项是 `test_qwen3_5` 的环境失败。
- 真实主报告 3/3 finished，输出/logits 对齐，D batch=2，主机区间最大重叠约 108.0 ms；取消 B 后 A/C 完成；容量压力 `reserve_rejections=7` 后全部完成并清理。

## 第六轮：导入元数据、部分写入和 release ACK 预算（PD-022～023）

- **PD-022**：`import_state` 在写缓存前比较 state 与 reservation 的 `max_new_tokens`、`eos_token_id`，并校验 EOS 类型/范围、prompt/prefix/position、first token 和 handoff；错误报告字段级不一致，不做部分写入。测试分别扰动 prompt 长度、max_new、EOS、first token、handoff。
- **PD-023A**：新增真实“首个 KV 写入成功、第二次复制失败”的注入测试；`torch.Tensor.index_copy_` 第二调用抛错后验证 `_prefixes` 未设置。导入同步失败路径已在 Worker 测试中覆盖，sync 成功才清理，sync 失败保持 unsafe。
- **PD-023B**：增加 P release 可控 gate：D import 后 P 暂停发送 `released`，新请求因 staging 额度被背压；放行 P 后新请求推进，最终 `release_ack=True`、`outstanding=[]`。测试覆盖 ACK 前额度不复用。
- **PD-023C**：`_event_allowed` 表断言 `cancelling` 下 prefilled/reserved/imported/decoded/finished 全部被隔离；迟到 imported 不交付、不改额度，双方取消确认后才释放。
- 当前 `tests/test_pd_runtime.py` 14 项通过；完整测试集 312 项、303 通过，9 项是 `test_qwen3_5` 的环境失败。

真实主报告：A/B/C 完成，输出/logits 对齐，D batch=2，主机区间最大重叠约 150.1 ms，三个请求 `release_ack=True`；取消 smoke B cancelled/A/C finished；容量压力 `reserve_rejections=7` 后三个请求全部完成并清理。

线程版现在可以冻结为“双设备、多请求、同进程双线程、主机中转，取消/迟到事件/容量背压/释放确认已验证”的原型。独立进程 1P1D 仍按 PD-024 单独推进。

## 第八轮：独立进程 retry/unsafe/容量（PD-029～032）

- **PD-029**：统一 `_can_reserve()`，held 重试和终态重试在 `cancelling/cancelled/failed/finished`、cancel pending、已有 reserve 或 unsafe Worker 时都拒绝新 reserve；新增取消后 retry 守卫测试。
- **PD-030**：P/D Worker unsafe 后拒绝新的 submit/reserve/import，停止 decode，但保留未确认资源和进程以响应关闭/故障收敛；测试验证 A unsafe 后 B reserve 返回 rejected。
- **PD-031**：子进程运行期异常写入 events 的 `worker_failed`；父端 watchdog 监控 PID 退出。目前是通道和失败收敛代码，六项故障矩阵尚未逐项实机运行。
- **PD-032**：进程版容量压力稳定触发 `reserve_rejections=18`，四个请求最终完成并清理；报告与线程版容量证据分开。
- 测试：`test_pd_runtime` 16 项、`test_pd_codec` 1 项、`test_pd` 2 项通过；完整 315 项、306 通过，9 项环境失败。
- 独立进程正常：P/D PIDs 880/881，D batch=2，主机区间最大重叠约 148.8 ms；取消和容量报告通过。
- 故障矩阵（ready 前退出、import 后 D 崩溃、P export 后退出、父崩溃/孤儿资源）仍未运行；不能宣称进程故障恢复完成。

## 证据

- 主报告：[pd-multi-npu.json](results/2026-12-09/pd-multi-npu.json)
- 取消：[pd-multi-cancel-npu.json](results/2026-12-09/pd-multi-cancel-npu.json)
- 容量/背压：[pd-multi-capacity-npu.json](results/2026-12-09/pd-multi-capacity-npu.json)
- 原单请求：[results/2026-12-05/pd-npu.json](results/2026-12-05/pd-npu.json)（保留）

## 未运行与下一步

- 真实传输阶段取消、迟到 ACK、Worker 进程崩溃、p99、长期稳定性未覆盖；CPU 只覆盖合成故障。
- 跨进程序列化、共享缓冲所有权、进程存活检查与退出握手是下一阶段。
- 多 P/D 和固定 4 设备配比留给 M2/M3。
