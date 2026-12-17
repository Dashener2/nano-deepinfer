# Nano-DeepInfer 最终集成验收报告

- 分支：`test/final-integration`
- 集成基线：`4d9324ff3c735a11df0812c8ccb105dd432a1dba`
- 最小必要修复：`c3a151e`，修复 `render_nano_overview.py` 在 Python 3.11 中传入 `Path.write_text(newline=...)` 的兼容性错误
- 四个功能提交已确认在集成历史：`fa4130b`、`e3e26ff`、`51bddd2`、`0228868`
- 远端 main 未修改

## 结论

**PARTIAL**。四大模块的核心功能与原始实验可以集成，重点专项回归通过，NPU 冒烟通过。完整测试集仍有已知 Transformers 参考环境错误和 Qwen3.5 数值分叉，不能写成全绿；FP16 基本执行、INT8 head/group、Profiler、BENCH-002C 和 README 图表重建均通过。

## 环境

- Python 3.11.15、PyTorch 2.10.0、torch_npu 2.10.0、CANN 9.0.0
- Qwen3.5-0.8B 本地权重 `/model`
- Ascend 910C，冒烟使用 `npu:1`
- 最终报告对象：`test/final-integration`

## 测试结果

### 完整测试套件

命令为 `python3 -B -m unittest discover -s tests -v`，在容器 Python 3.11/CANN 环境执行。

- 发现：371
- 通过：359
- 失败：5
- 错误：5
- 跳过：2

失败和错误分类如下。

- 5 个 Qwen3.5 非连续槽位 chunk reference 数值差异，属于既有参考环境/数值基线问题。
- 4 个 Qwen3.5 recurrent-fp32 reference 错误，当前 Transformers 为 5.5.3，代码要求 5.12.1。
- 1 个 evidence 测试在 full-suite 中受到 worktree `GIT_DIR` 环境继承影响。`tests.test_prof_precision_report` 单独使用容器可见 Git 目录复跑通过，`test_evidence` 在无该环境变量时通过。
- 2 个 skip 为依赖或可选数据集测试。

### 专项测试

- 41 项调度、PD、量化、MoE、BENCH-002C focused tests 通过。
- 2 项 profiling precision evidence tests 通过。
- BENCH-002C 正式 9 trial 通过，实际 partial prefill、Cap64 候选、输出一致和资源清理通过。

### NPU 冒烟

| 项目 | 状态 | 结果 |
|---|---|---|
| FP32 verify / prefill+decode | PASS | 4 个固定 continuation steps，参考、缓存和 full recompute 通过 |
| FP32 Batch3 | PASS | 3 请求各输出 8 token，全部 length，free KV slots=512/512 |
| Chunked Prefill + Cap64 | PASS | 3 组有效 partial，baseline/off/candidate 配对通过 |
| BF16 verify | PARTIAL | 已执行，保留已知 recurrent/reference 数值分叉，不视为新增回归 |
| FP16 基本推理 | PASS | 8 token length，缓存 clean |
| INT8 head PD | PASS | 3 请求、输出/首步 logits/release/cleanup 通过 |
| INT8 group32 PD | PASS | 3 请求、输出/首步 logits/release/cleanup 通过 |
| Profiler off/light/timeline | PASS | 三模式报告生成，timeline trace 生成 |
| README 架构/性能图重建 | PASS | `python3 scripts/render_nano_overview.py` 成功 |

Profiler timeline 原始 trace 为 35MB 级文件，保留在 `/tmp/final-validation-prof-timeline.trace.json`，SHA-256 记录在 [test-summary.json](test-summary.json)，未提交大 trace。

## 四大部分集成状态

- Chunked Prefill：BatchEngine 参数兼容性、取消、资源回收、BENCH-002C 有效分块和 Cap64 权衡通过。Cap64 降低 Decode P95 ITL，但提高新请求 TTFT、降低吞吐，不设为通用默认。
- PD：已有独立进程、容量路由、故障收敛和多拓扑报告，未在本轮重复大规模实验。
- INT8 KV：head/group 存储、PD 状态交接、数值和资源回收通过。FP8/NPU reference 限制保持原结论。
- MoE/EPLB：HCCL 双 rank、4/8 rank host-staged toy EP、静态 EPLB 和生命周期测试已归档。本轮未新增 MoE 功能。

## 代码修复

本轮发现并修复一个真实集成问题。`render_nano_overview.py` 将 `newline` 传给 `Path.write_text()`，Python 3.11 直接报错。改为显式 `open(..., newline='\n')`，图表重建通过。

Profiler 历史报告的 source commit 在完整测试中需要容器可见 Git 目录。测试结果中区分了 Git provenance 环境问题和 Transformers 数值环境问题，没有删除测试或放宽数值条件。

## 报告与机器摘要

- [机器摘要](test-summary.json)
- [完整测试日志](results/full-unittest.log)
- [专项测试日志](results/focused.log)
- [Profiler evidence 测试](results/prof-precision.log)
- [FP32/Batch3/BF16/FP16/INT8/Profiler 结果](results/)
- [架构图](../../assets/nano-architecture.svg)
- [性能图](../../assets/nano-performance.svg)

## 遗留风险

- 完整测试仍受 Transformers 5.5.3 与项目 recurrent-fp32 reference 5.12.1 要求差异影响。
- Qwen3.5 非连续槽位数值分叉仍保留为已知问题。
- Profiler trace 需要可见 Git 元数据才能完整复核历史 source commit。
- 离线 benchmark 不代表 HTTP 服务端到端延迟或生产 P99。
- 本轮未开展新功能、PD/LongBench/MoE 大规模性能实验。

## 结论

集成分支可供协调端评审和合并。最终状态是 **PARTIAL**，原因集中在已知参考环境和数值基线问题，核心功能冒烟、专项回归、报告重建和资源释放均通过。
