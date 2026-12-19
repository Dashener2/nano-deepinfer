# Nano-DeepInfer 最终收尾报告（FIX-001、FIX-002、FINAL-001）

## 最终状态

**PARTIAL**。完整 CPU 回归和默认真实权重 NPU 路径通过。FIX-001 已修复状态与退出码语义。FIX-002 已原样复现 round08 分叉样本并保留首差记录，但没有在不放宽容差的前提下证明副本 placement 正确，因此带副本路径保持未验收。没有新增功能研发，没有修改根目录 README、`docs/assets` 或 `scripts/render_nano_overview.py`。

- 基线：`b93d9e41195b479eb36655c4f01d3390aba63713`
- 分支：`feature/qwen15-moe`
- 权重：`/workspace/models/qwen1.5-moe-a2.7b-base`
- Python 3.11.15、torch 2.10.0+cpu、torch_npu 2.10.0、CANN 9.0.0、Transformers 5.12.1
- 设备：`npu:0,npu:1`

## FIX-001 状态语义与退出码

`verify_qwen15_moe_ep.py` 现在区分：

- `PASS`：必测项通过，两个 Rank 有结果，进程和清理正常
- `FAIL`：必测项失败、Rank 缺失、进程异常、输出/资源不一致或清理失败
- `SKIPPED`：benchmark-only 明确未执行的 layer/logits 检查
- `PASS_WITH_SKIPPED`：生成必测项通过，但存在明确 SKIPPED 项。该状态不会写成全局 PASS

新增 `tests.test_qwen15_moe_ep_status` 覆盖三态。benchmark-only 复核 JSON 中 layer0/fixed_prefix 为 `SKIPPED`，三个生成 case 为 `PASS`，顶层为 `PASS_WITH_SKIPPED`，命令状态单独记录为 `command_ok`。Rank 汇总要求两个 Rank 都存在，任何 Rank 失败或清理失败都会阻止通过。

证据位于 [benchmark-status.json](../round08/moe036/benchmark-status.json)。

## FIX-002 原分叉复现

原始 [fixed-1.json](../round08/moe038/fixed-1.json) 与 [replica-fixed.json](../round08/moe038/replica-fixed.json) 中相同的 Rank1 请求 `20、27、28、30` 分叉。复核确认：

- 两份记录都没有启用轮转，均是 fixed 路径。
- 分叉发生在生成序列中，原始 JSON 保存 expected/actual token、通信量、专家计数、Rank 负载和资源状态。
- 单卡同批次对照也出现一部分 BatchEngine 输出差异，说明旧的单请求参考不能直接作为大批次 EP 的公平 expected sequence。
- 目前没有足够证据把首差归因于 BF16、权重副本或通信顺序中的某一个因素。带副本 fixed path 没有通过完整生成一致性，因此不启用、不宣称性能。

本轮没有修改容差，也没有把该失败改写为历史问题。详细失败记录见 [moe038/README.md](../round08/moe038/README.md)。

## FINAL-001 最终验收

### CPU

```bash
GIT_DIR=/workspace/deepinfer/mini-deepinfer/.git/worktrees/nano-final-integration \
GIT_WORK_TREE=/workspace/deepinfer/nano-final-integration \
/tmp/tf5121-venv/bin/python -B -m unittest discover -s tests -v
```

最终结果：`Ran 377 tests`，`OK (skipped=2)`。新增状态测试和 EP Gloo 测试均通过。

### 默认真实权重 NPU

第六轮默认 EP 路径继续通过 layer、逐层 logits、固定前缀、生成 token、空 Rank、单侧结束、KV 回收和 watchdog。第七轮真实权重固定路径证据保留在 `round07`。带副本 placement 的 round08 fixed/replica-fixed 路径以 FAIL 证据保留，未纳入默认验收通过项。

### 证据范围

- 第七轮完整原始报告：[round07/README.md](../round07/README.md)
- FIX-001：[benchmark-status.json](../round08/moe036/benchmark-status.json)
- FIX-002：[fixed-1.json](../round08/moe038/fixed-1.json)、[replica-fixed.json](../round08/moe038/replica-fixed.json)
- MOE-037 独立数据集：[manifest.json](../round08/moe037/manifest.json)
- 第七轮 profiling 与 EPLB 原始 JSON 保持原路径和原 SHA，不覆盖

## 第七/八轮报告勘误

1. round07/round08 早期 benchmark-only JSON 中，`skipped=true` 与 `passed=true` 并存，不能把这种字段组合解释为完整验收 PASS。FIX-001 已提供明确状态字段，旧 JSON 保留不修改。
2. round07 报告中将 round_robin 的两组短样本正向数字写成可推荐实验结果，证据范围不足。它们只说明特定短留出样本上的一次观察，不能外推稳定收益。
3. round08 中将副本 placement 失败前的性能对照作为可用数据是不可靠的。FIX-002 已将带副本路径标为未验收，相关失败 JSON 保留。
4. 本轮没有证明双卡 EP 超过单卡，也没有把负优化或未通过路径隐藏。

## 结论

FIX-001 已完成，FIX-002 已完成复现与如实归档，默认 EP 保持已验证路径。带真实副本的 Round Robin/EPLB 路径需要进一步修复权重归属与输出一致性后才能评价性能。本次收尾停止在证据边界内，没有追加研发轮次。
