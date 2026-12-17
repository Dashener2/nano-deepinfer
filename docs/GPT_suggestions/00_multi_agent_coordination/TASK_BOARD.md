# 第一轮任务板

**当前执行 [第二轮分工与验收](ROUND_02.md)**（2026-12-17）。A 做有效分块对照，B 分析 CPU–NPU 等待，C 验证低精度收益，D 测量 INT8 KV 开销。下方第一轮安排保留供追溯。

[协作规范](README.md) · [资源分配](RESOURCE_ALLOCATION.md) · [接口约定](BRANCH_POLICY.md)

| Agent | 任务 | 初始状态 | 独占反馈路径（相对 docs/GPT_suggestions） |
|---|---|---|---|
| A | [BENCH-002B](../05_public_benchmarks/2026-12-16_02.md) | 已有部分提交，运行进度待核实 | 05_public_benchmarks/2026-12-16_feedback_02.md |
| B | [PROF-001](../06_profiling_optimization/2026-12-16_01.md) | 待启动 | 06_profiling_optimization/2026-12-16_feedback_01.md |
| C | [PROF-002](../06_profiling_optimization/2026-12-16_01.md) | 待启动 | 06_profiling_optimization/2026-12-16_feedback_02.md |
| D | [BENCH-004](../05_public_benchmarks/2026-12-15_01.md) | 待启动 | 05_public_benchmarks/2026-12-16_feedback_03.md |

反馈文件名按派工日预留，正文写实际运行日期。若路径已有其他内容，追加任务编号另存并报告。下列报告目录均相对 `docs/new_job/`。

## A · 调度与评测

核对 `38ae05d` 的指标、audit.json、before-after.csv、扫描断点和本机日志，逐条核销 BENCH-002B-01～05。未完成项优先补测，已跑完且配置匹配的组复用。检查真实准入阻塞、分块开关有效性、多窗口波动与退化案例。交付修正前后表、可复现扫描、未恢复项和结论边界，报告放 `public_benchmarks/bench-002b/`。给 C 提供已验收的指标提交、冻结负载路径与哈希。已有分析可交 B 复用，避免另造通用采集器。

## B · 可复现 Profiling

按 PROF-001 实现默认关闭、轻量计时、短窗口时间线三种模式。先提交可导入的最小接口、示例和 CPU 测试，再验证 NPU 事件关联、异步计时边界、采集开销和输出一致性。提供一个可复现用例、时间线摘要及能力缺口。报告放 `profiling_optimization/prof-001/`，接口提交号交协调者转给 C。

## C · 单设备性能基线

按 PROF-002 完成单请求 Prefill（32/128/256 输入）、单请求 Decode（128 输入、65 输出）、同步批 Decode（64 输入、65 输出，并发 1/2/3）。正式计时关闭采集，保留逐次值、输出校验、峰值显存及波动。经 A 确认指标和窗口后补 Code、Conversation 高载 FIFO 与 round_robin 对照；若依赖未就绪，独立基线先交付，明确列出待补项。报告放 `profiling_optimization/prof-002/`。不承担 PROF-003 归因。

## D · KV 量化质量

按 BENCH-004 固定模型、计算精度、样本及截断策略。LongBench v1 先选检索、问答各一项，每项 20～50 条，比较 FP32 KV、INT8 head、INT8 group32。记录模板及评分版本、Accuracy/F1、配对差值、正反例、截断证据、实际缓存字节和峰值显存。基线接近零分或上下文不支持时说明限制，先排查再决定是否扩样。报告放 `public_benchmarks/bench-004/`。不把子集写成完整榜单成绩。
