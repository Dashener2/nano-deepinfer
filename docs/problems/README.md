# 项目问题与迭代归档

本目录记录四大部分的生产化审计、发现的问题、修复、验证命令和剩余边界。每次迭代按日期建立记录；记录中的“通过”只对应实际运行过的测试或报告。第一轮记录见 [基线审计](2026-12-14_baseline.md) 和 [问题修复](2026-12-14_iteration-01.md)。

最新记录：[第二轮审计](2026-12-15_iteration-02.md) · [第三轮复核：AUDIT-011～014](2026-12-15_iteration-03.md) · [服务器执行任务书](../GPT_suggestions/04_moe_eplb/2026-12-15_05.md)

## 四部分

| 部分 | 入口 | 当前可信结论 | 主要生产边界 |
| --- | --- | --- | --- |
| Chunked Prefill / 调度 | `minideepinfer/batch_engine.py`、`stopping_pipeline.py` | 调度、取消、背压和公平性有 CPU/NPU smoke | 没有服务端 P99、真实并发压测和长期运行泄漏证据 |
| PD 分离 | `minideepinfer/pd_runtime.py`、`pd_process.py` | 多拓扑 toy/进程 EP、状态协议、故障收敛和容量路由已验证 | host-staged；无 HCCL/RDMA；动态拓扑尚未接入线上服务 |
| KV 量化 | `tensor_cache.py`、`kv_group.py`、`pd_state.py` | per-head/group INT8 KV、PD 接续、质量 guardrail 和 profile 已有证据 | 任务集有限；FP8 device conversion 和融合 kernel 未完成 |
| MoE/EPLB | `moe_eplb.py`、`verify_moe_ep.py` | 最多 8 rank toy EP、静态 EPLB、版本化控制原型已验证 | host queues；非 HCCL All-to-All；非 397B；controller 未接入 Worker |

## 优先级

1. 共享正确性和资源生命周期：异常路径、重复 release、版本/状态一致性、长运行泄漏。
2. 可观察性和报告真实性：计时边界、错误码、状态终态、失败退出码。
3. 生产接口：配置校验、取消/超时、背压、容量和故障隔离。
4. 性能：只有在正确性、清理和指标口径稳定后，才运行大规模 profiling。

## 记录格式

每份迭代记录包含：问题、影响、复现、根因、修复、验证、提交、剩余风险。
