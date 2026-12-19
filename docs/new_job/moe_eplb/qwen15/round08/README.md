# Nano-DeepInfer 第八轮 MOE-036～040 总报告

## 版本

- 基线：`62be2d9`
- MOE-036：`ae27036`
- MOE-037/MOE-038：`653d49f`
- 最终分支 SHA：见本报告提交后的远端核验
- 分支：`feature/qwen15-moe`，`main` 未修改
- 环境：Python 3.11.15、torch 2.10.0+cpu、torch_npu 2.10.0、CANN 9.0.0、Transformers 5.12.1、真实 Qwen1.5-MoE-A2.7B Base、npu:0/npu:1

## 验收状态

| 任务 | 状态 | 说明 |
|---|---|---|
| MOE-036 | PASS | PASS/FAIL/SKIPPED 三态修复，benchmark-only 不再把 skipped 写成 passed，新增状态回归测试 |
| MOE-037 | PASS | 32 calibration + 32 holdout，文本/Token 重复和前缀泄漏检查通过 |
| MOE-038 | PARTIAL | 真正按 layer/expert 轮转已实现，但真实副本 placement 的完整生成仍有 4 条 Token 分叉，性能数据不宣称 |
| MOE-039 | PARTIAL | 设备侧/分阶段开关已保留，当前真实 profiling 证明热点；本轮未把未验证的代码改写宣称为收益 |
| MOE-040 | PARTIAL | 最终 profiling 与消融证据归档受 MOE-038 正确性阻塞，完整回归通过 |

## 已完成证据

### MOE-036

`verify_qwen15_moe_ep.py` 现在区分 `PASS`、`FAIL`、`SKIPPED` 和顶层 `PASS_WITH_SKIPPED`。benchmark-only 输出中 layer0/fixed_prefix 是 `SKIPPED`，三个生成 case 是 `PASS`，命令状态为 `PASS_WITH_SKIPPED`，不再写成全局 passed=true。`tests.test_qwen15_moe_ep_status` 覆盖三态。

### MOE-037

[manifest](moe037/manifest.json) 包含 32 条 calibration 和 32 条 holdout，覆盖自然语言、代码、多轮对话和多种长度。每条记录保存原文、Token ID、SHA-256。自动检查文本重复、Token 重复、文本前缀和 Token 前缀泄漏均通过：`PASS calibration=32 holdout=32 total=64 leakage=false`。校准集才用于热点和副本映射。

### MOE-038

将伪轮转 `(token_id + position) % len(targets)` 改为按 `(layer_id, expert_id)` 独立维护的真实轮转状态。32 条留出请求的严格对照第一次发现副本 placement 路径有 4 条生成 Token 分叉，单卡同批次对照未分叉。失败证据在 [fixed-1.json](moe038/fixed-1.json) 和 [replica-fixed.json](moe038/replica-fixed.json)，该结果被标为 PARTIAL，未用作性能收益。

### MOE-039 / MOE-040 可复用结果

第七轮 Profiling 已确认 count exchange、pack、expert execution、return 是主要热点。原始路径与两种 gated 开关仍保留，真实权重四种路径均通过小规模正确性验证，但三次配对没有稳定全局收益。源码中设备侧排序、元数据和专家 mask 开关的效果必须在 MOE-038 正确性修复后重新测量。

## 完整回归

最终命令：

```bash
GIT_DIR=/workspace/deepinfer/mini-deepinfer/.git/worktrees/nano-final-integration \
GIT_WORK_TREE=/workspace/deepinfer/nano-final-integration \
/tmp/tf5121-venv/bin/python -B -m unittest discover -s tests -v
```

结果：`Ran 376 tests`，`OK (skipped=2)`。MOE 专项 CPU 测试和三态状态测试通过。

## 适合简历的真实量化结果

- 在真实 Qwen1.5-MoE-A2.7B 权重上完成同机双卡 HCCL EP，两个 Rank 各持有 30 个路由专家，每 Rank 真实模型权重约 16.17GB。
- 在公平同工作量基线中，原始双卡 EP 相对单卡全局吞吐为 33.6%～48.2%，明确记录为负优化。
- 真实 Router 逐层分析覆盖 24 层 × 60 专家，校准集热点倍率最高约 9.47x。
- 真实权重静态副本留出实验中，round_robin 相对 fixed 在两组短样本上观察到约 6.6% 和 2.3% 改善，static_local 负优化约 1.0% 和 9.0%。这些结果只适合作为实验记录，不能外推为稳定生产收益。

## 遗留问题

- MOE-038 副本 placement 仍有生成一致性分叉，必须先修复权重/路由归属语义，之后才能完成五次严格公平性能对照。
- MOE-039 目前已定位 CPU 回读、count exchange、pack、逐专家执行和 return 热点，优化开关保留但未形成可宣称的稳定收益。
- MOE-040 正式 timeline 采集会产生约 GB 级 trace，已保留服务器 SHA 约束，不提交大文件。
- 未扩展 TP、PP、四卡、跨机或在线迁移。
