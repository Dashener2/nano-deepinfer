# Nano-DeepInfer 第七轮 MOE-031～035 总报告

## 版本与环境

- 分支：`feature/qwen15-moe`
- 第七轮基线：`bcfd880`
- 单卡验收提交：`c4033a1`
- EP 验收提交：`1a98864`
- MOE-031：`4fa81c6`
- MOE-032：`1f20b1a`
- MOE-033：`6d53219`
- MOE-034：`d562273`
- MOE-035：`b5fcbfc`
- 远端最终 SHA：`b5fcbfc4f013772bcd4b40af2e687490dc73a413`
- Python 3.11.15、PyTorch 2.10.0+cpu、torch_npu 2.10.0、CANN 9.0.0、Transformers 5.12.1
- Qwen1.5-MoE-A2.7B Base：`/workspace/models/qwen1.5-moe-a2.7b-base`
- 双卡：`npu:0,npu:1`，TP=1
- `/model` Qwen3.5-0.8B 保持不变

## MOE-031 公平工作量基线

冻结 manifest 位于 [moe031/manifest.json](moe031/manifest.json)。单卡使用相同请求并集，EP 按固定 Rank 归属运行，BF16、贪心、EOS disabled、预热 1 次、正式 3 次、NPU 同步后墙钟，关闭 profiler。

| 场景 | 单卡全局 tok/s | EP 全局 tok/s | EP/单卡 | 单卡 TTFT P50 / ITL P95 ms | EP TTFT P50 / ITL P95 ms |
|---|---:|---:|---:|---:|---:|
| single_request | 19.025 | 6.388 | 33.6% | 174.99 / 49.27 | 938.86 / 135.63 |
| uniform_batch | 62.391 | 24.290 | 38.9% | 202.85 / 61.48 | 599.74 / 156.30 |
| nonuniform_batch | 39.848 | 19.200 | 48.2% | 212.34 / 92.73 | 408.15 / 178.42 |

这是公平工作量下的负优化基线。不能用第六轮不同短样本的 tok/s 直接计算加速比。原始数据和命令见 [moe031/README.md](moe031/README.md)。

## MOE-032 Profiling

[MOE-032 报告](moe032/README.md) · [off JSON](moe032/off.json) · [light JSON](moe032/light.json) · [timeline JSON](moe032/timeline.json)

- off 正式计时：single/uniform/nonuniform 最大 Rank 分别为 5.304/5.437/3.472 秒。
- light 阶段累计热点：count exchange、pack、expert、return。
- nonuniform light 阶段累计：Router 123.6ms、Pack 1480.4ms、Count exchange 634.3ms、Dispatch 345.3ms、Expert 2916.8ms、Return 712.3ms、Combine 284.5ms。
- timeline 生成两份服务器 trace，大小约 0.95GB/1.17GB，仅记录路径和 SHA，未提交 trace。Profiler 采集结果未用于正式性能比较。

## MOE-033 执行优化

[MOE-033 报告](moe033/README.md) · 四种路径的原始 JSON 均已归档。

- `compact_metadata` 减少元数据构造中的排序/组织开销。
- `expert_mask_cache` 缓存当前通信批次的专家索引，减少重复 `nonzero`。
- 两个开关默认关闭，原始路径保持不变。
- 四种路径在真实权重上均通过 logits、生成、KV 回收和 watchdog。
- 三次配对复测没有稳定全局收益。`both` 在 nonuniform 中位数较快，但 single_request 变慢且波动大，未设为默认。

## MOE-034 真实 Router 热点

[MOE-034 报告](moe034/README.md) · [校准原始 JSON](moe034-calibration-ep.json) · [留出原始 JSON](moe034-holdout-ep.json)

- 计数按 24 个 layer ID 与 60 个逻辑专家保存，没有跨层汇总。
- 校准集热点主要出现在 layer 14、12，nonuniform 的第二热点转到 layer 4。
- 留出集 `holdout_natural_code` 的第一热点为 layer 4，`holdout_uniform` 仍以 layer 14/12 为主。
- 校准与留出均满足 `输入 Token × 24 × Top-4` 计数守恒，输出和资源回收通过。

## MOE-035 真实权重静态 EPLB

[MOE-035 报告](moe035/README.md) · [placement](moe035-placement.json) · [fixed](moe035/fixed.json) · [round_robin](moe035/round_robin.json) · [static_local](moe035/static_local.json)

校准集为每层选 1 个真实热点专家，固定 24 个同源真实副本。留出集不参与选择。

| 策略 | holdout_natural_code 最慢 Rank s / tok/s | holdout_uniform 最慢 Rank s / tok/s |
|---|---:|---:|
| fixed | 4.319 / 14.817 | 2.749 / 23.283 |
| round_robin | 4.034 / 15.864 | 2.685 / 23.838 |
| static_local | 4.365 / 14.663 | 3.021 / 21.183 |

`round_robin` 在两个留出用例分别约改善 6.6% 和 2.3%。`static_local` 分别负优化约 1.0% 和 9.0%。所有策略的真实输出、逐层 logits、专家调用守恒、KV 回收和 watchdog 均通过。当前证据只支持保留 round_robin 作为实验策略，不推荐直接设为默认。

## 回归测试

最终完整回归在独立 Transformers 5.12.1 环境执行：

```bash
GIT_DIR=/workspace/deepinfer/mini-deepinfer/.git/worktrees/nano-final-integration \
GIT_WORK_TREE=/workspace/deepinfer/nano-final-integration \
/tmp/tf5121-venv/bin/python -B -m unittest discover -s tests -v
```

结果为 `Ran 376 tests`，`OK (skipped=2)`。MOE 专项 42 项测试通过。默认旧路径、EP 路径和所有新增优化开关都保留数值、生成和资源回收验证。

## 遗留问题

- 双卡 EP 在 MOE-031 公平基线中仍显著慢于单卡，count exchange、pack、专家执行和 return 是已确认热点。
- MOE-033 的局部优化尚未形成稳定端到端收益，默认路径保持 off。
- MOE-035 的 round_robin 只在两组留出短样本上观察到收益，需要更多交替重复和更广留出负载后才能做产品决策。
- Timeline trace 体积较大且 CANN 解析耗时长，保留服务器路径与 SHA，不提交 Git。
- 本轮未扩展 TP、PP、四卡、跨机或在线迁移。
