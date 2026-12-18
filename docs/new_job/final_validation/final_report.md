# Nano-DeepInfer 最终集成验收报告

- 分支：`test/final-integration`
- 集成基线：`4d9324ff3c735a11df0812c8ccb105dd432a1dba`
- 前置验收提交：`d7f30f8`
- 最小必要修复：`c3a151e`，修复 `render_nano_overview.py` 在主机默认 Python 3.9.9 中传入 `Path.write_text(newline=...)` 的兼容性错误
- 本次复核修复：`tests/test_evidence.py` 隔离继承的 `GIT_*` 环境变量，避免临时 Git 仓库证据测试与 profiler 历史证据测试冲突
- 四个功能提交已确认在集成历史：`fa4130b`、`e3e26ff`、`51bddd2`、`0228868`
- 服务器验收期间未修改远端 main。合并前在 Windows 上进一步收窄了测试隔离范围，只临时移除指向外部仓库的 Git 变量，保留空值配置。下文服务器结果对应此调整前的版本。

## 结论

**PARTIAL**。四大模块核心功能、专项回归和 NPU 冒烟通过；本次只复核失败项并归档证据，没有新增功能，也没有重复大规模 Benchmark。默认容器环境仍为 Transformers 5.5.3，完整测试为 360 通过、5 失败、4 错误、2 跳过；在独立 `/tmp/tf5121-venv` 安装项目 `qwen35` 指定的 Transformers 5.12.1 后，完整测试为 369 通过、0 失败、0 错误、2 跳过。

对照集成基线 `4d9324f` 与当前版本：默认 5.5.3 下 5 个 Qwen3.5 数值失败和 4 个参考版本错误在两边完全相同；5.12.1 下两边 `tests.test_qwen3_5` 均 12/12 通过。因此**没有新增功能回归**。BF16 数值阈值差异仍保留为已知限制；Git 来源证据环境冲突已修复并通过。

## 环境

- 测试容器：`flagos-op-ascend-daizijian`，挂载 `/workspace/deepinfer/nano-final-integration`
- 容器 Python 3.11.15、PyTorch 2.10.0+cpu、torch_npu 2.10.0、CANN 9.0.0
- 默认 Transformers 5.5.3；项目 `qwen35` extra 要求 `transformers==5.12.1`
- 独立复跑环境：容器 `/tmp/tf5121-venv`（`--system-site-packages` + `transformers==5.12.1`），未修改共享容器 Python 依赖
- 主机默认 Python 3.9.9（README 图表脚本兼容性复核）
- Qwen3.5-0.8B 本地权重 `/model`
- Ascend 910C，BF16 复核使用 `npu:1`

## 测试结果

### 完整测试套件

默认 Transformers 5.5.3：

```bash
cd /workspace/deepinfer/nano-final-integration
GIT_DIR=/workspace/deepinfer/mini-deepinfer/.git/worktrees/nano-final-integration \
GIT_WORK_TREE=/workspace/deepinfer/nano-final-integration \
python3 -B -m unittest discover -s tests -v
```

- 发现：371
- 通过（有效）：360
- 失败：5
- 错误：4
- 跳过：2
- 结果：`FAILED (failures=5, errors=4, skipped=2)`

独立 Transformers 5.12.1：

```bash
cd /workspace/deepinfer/nano-final-integration
GIT_DIR=/workspace/deepinfer/mini-deepinfer/.git/worktrees/nano-final-integration \
GIT_WORK_TREE=/workspace/deepinfer/nano-final-integration \
/tmp/tf5121-venv/bin/python -B -m unittest discover -s tests -v
```

- 发现：371
- 通过（有效）：369
- 失败：0
- 错误：0
- 跳过：2
- 结果：`OK (skipped=2)`

### 失败项定位与基线对照

5 项 Qwen3.5 非连续槽位数值失败均为 `tests.test_qwen3_5.Qwen35Tests.test_whole_chunked_and_cached_reference_with_noncontiguous_slots` 的 `size=2, length=4..8` 子测试；4 个错误包含 2 个 recurrent-fp32 参考测试、`verify` 子测试的版本错误及其后续 JSON 解析错误。默认 5.5.3 下，基线与当前 `tests.test_qwen3_5` 都是 12 项中 failures=5、errors=4；5.12.1 下两边都 12/12 通过。详细测试名、数值摘要、基线与当前结果和复现命令见 [failure-list.json](failure-list.json)。

### Git 来源证据环境冲突

在容器内为 profiler 历史证据测试显式提供 `GIT_DIR`/`GIT_WORK_TREE` 时，临时 Git 仓库测试原先会继承这两个变量，导致 `git add` 操作错误仓库并返回 128。集成基线 `4d9324f` 在同一继承环境下复现同一错误。已修复 `tests/test_evidence.py`，在临时仓库及 `scripts.check_evidence.verify` 调用期间移除继承的 `GIT_*` 变量；修复后 `tests.test_evidence` 与 `tests.test_prof_precision_report` 共 7 项通过。

### 专项测试

- 之前归档的 41 项调度、PD、量化、MoE、BENCH-002C focused tests 通过；这些测试也包含在本次 371 项完整套件中并在两种 Transformers 环境下通过。
- `test_prof_precision_report` 与 `test_evidence` 在同一继承 Git 环境下 7 项通过。
- BENCH-002C 正式 9 trial 证据保留：实际 partial prefill、Cap64 候选、输出一致和资源清理通过；存档数据中 Cap64 相对 Chunked 的 Decode P95 ITL 中位数改善约 42.3%，本轮未重复大规模 Benchmark。

### NPU 冒烟（归档结果复核）

| 项目 | 状态 | 结果 |
|---|---|---|
| FP32 verify / prefill+decode | PASS | 4 个固定 continuation steps，参考、缓存和 full recompute 通过 |
| FP32 Batch3 | PASS | 3 请求各输出 8 token，全部 length，free KV slots=512/512 |
| Chunked Prefill + Cap64 | PASS | 3 组有效 partial，baseline/off/candidate 配对通过，Decode P95 ITL 中位数改善约 42.3% |
| BF16 verify | PARTIAL | 默认 5.5.3 与独立 5.12.1 数值结果完全一致：20 项比较中 11 通过、9 失败，Top1 一致率全为 1.0，max_abs=0.1875、max_rms=0.03754；未放宽容差，真实数值限制保留 |
| FP16 基本推理 | PASS | 8 token length，缓存 clean；未作 FP16 reference accuracy 结论 |
| INT8 head PD | PASS | 3 请求、输出/首步 logits/release/cleanup 通过 |
| INT8 group32 PD | PASS | 3 请求、输出/首步 logits/release/cleanup 通过 |
| Profiler off/light/timeline | PASS | 三模式报告生成，timeline trace 生成 |
| README 架构/性能图重建 | PASS | Python 3.9.9 与容器 Python 3.11.15 均成功 |

BF16 隔离环境复核摘要见 [bf16-verify-tf5121-summary.json](results/bf16-verify-tf5121-summary.json)。

Profiler timeline 原始 trace 为 35MB 级文件，保留在 `/tmp/final-validation-prof-timeline.trace.json`，SHA-256 记录在 [test-summary.json](test-summary.json)，未提交大 trace。

## 四大部分集成状态

- Chunked Prefill：BatchEngine 参数兼容性、取消、资源回收、BENCH-002C 有效分块和 Cap64 权衡通过。Cap64 降低 Decode P95 ITL 约 42.3%，但提高新请求 TTFT、降低吞吐，不设为通用默认。
- PD：已有独立进程、容量路由、故障收敛和多拓扑报告，未在本轮重复大规模实验。
- INT8 KV：head/group 存储、PD 状态交接、数值和资源回收通过。FP8/NPU reference 限制保持原结论。
- MoE/EPLB：HCCL 双 rank、4/8 rank host-staged toy EP、静态 EPLB 和生命周期测试已归档。本轮未新增 MoE 功能。

## 代码修复与兼容性说明

1. `c3a151e`：`render_nano_overview.py` 将 `newline` 传给 `Path.write_text()`。主机默认 Python 3.9.9 不支持该参数，直接报 `TypeError: write_text() got an unexpected keyword argument 'newline'`；容器 Python 3.11.15 的 `Path.write_text` 已支持 `newline`。修复为显式 `open(..., newline='\n')` 后，Python 3.9.9 与 3.11.15 均可重建，且生成的 SVG 与已提交资产一致。此前报告中“Python 3.11 直接报错”的表述不准确，已按实际环境更正。
2. 本次复核：`tests/test_evidence.py` 增加对继承 `GIT_*` 变量的隔离，仅影响临时仓库证据测试，不改变功能代码，不删除测试，不放宽任何数值容差。

## 报告与证据

- [机器摘要](test-summary.json)
- [机器可读失败清单](failure-list.json)
- [日志摘要与复现命令](results/test-log-summary.md)
- [FP32/Batch3/BF16/FP16/INT8/Profiler/BENCH-002C 结果](results/)
- [架构图](../../assets/nano-architecture.svg)
- [性能图](../../assets/nano-performance.svg)

完整原始日志（`*.log`）体积较大且被 `.gitignore` 忽略，未提交；摘要文件保留必要测试名、错误数、数值摘要和复现命令。

## 遗留风险

- 默认共享容器仍使用 Transformers 5.5.3，与项目 `qwen35` 要求的 5.12.1 不一致；默认环境完整套件保留 5 failures / 4 errors，独立 5.12.1 环境下完整套件全绿（除既有 2 skip）。
- BF16 verify 数值阈值差异仍存在，尽管所有记录的 Top1 一致率为 1.0；未修改阈值或伪造通过。
- FP16 仅完成基本执行冒烟，没有 FP16 reference accuracy 结论。
- 离线 benchmark 不代表 HTTP 服务端到端延迟或生产 P99。
- 本轮未开展新功能、PD/LongBench/MoE 大规模性能实验。

## 结论

最终状态保持 **PARTIAL**。核心功能、专项回归、NPU 冒烟和图表重建通过；对照基线确认 5 个数值失败与 4 个参考版本错误并非新增功能回归，且在项目指定的 Transformers 5.12.1 独立环境中全部消除。剩余限制来自默认共享环境版本、BF16 数值阈值以及既有 FP16/Profiler 范围限制，已如实归档。
