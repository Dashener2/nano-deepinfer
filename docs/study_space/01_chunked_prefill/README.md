# Chunked Prefill 学习笔记

[返回学习空间](../README.md)

## 学习目标

- [ ] 解释 prefill、decode 和 continuous batching 的关系。
- [ ] 跟踪长 prompt 分块后的位置、缓存进度和采样时机。
- [ ] 理解 token budget、decode 优先、准入与公平性。
- [ ] 区分 TTFT、TPOT、ITL、吞吐及其计时边界。
- [ ] 能用一个多请求例子解释调度策略的收益与代价。

## 参考资料

后续把阅读的论文、文档、视频或博客记在这里。

| 资料名称与链接 | 阅读日期/版本 | 解决的问题 | 对应笔记 |
| --- | --- | --- | --- |
| [本次讨论的参考资料索引](2026-12-07_chunked_prefill_and_varlen_attention.md#参考资料与继续阅读) | 整理于 2026-12-07；接口使用时固定版本 | 分块调度、packed 输入、KV 隔离与变长注意力 | [完整学习笔记](2026-12-07_chunked_prefill_and_varlen_attention.md) |

## 仓库阅读入口

- [混合调度实验](../../new_job/chunked_prefill/README.md)
- [BatchEngine](../../../minideepinfer/batch_engine.py)
- [执行计划构造](../../../minideepinfer/planning.py)
- [ModelRunner](../../../minideepinfer/model_runner.py)
- [调度基准](../../../minideepinfer/benchmark_schedule.py)
- [相关开发建议](../../GPT_suggestions/01_chunked_prefill/2026-12-07_01.md)

## 我的理解与推导

待记录。可以先画出“一条请求从提交到首 token，再到结束”的过程。

## 源码阅读记录

| 日期 / commit | 文件与函数 | 输入、输出和关键状态 | 我的理解 / 疑问 |
| --- | --- | --- | --- |
| 待补充 | — | — | — |

## 实验记录

记录负载、预算、到达时间、命令及结果链接；说明结果支持什么结论。

## 待解决的问题

- 分块后的中间 prompt 为什么不一定产生输出 token？
- 新请求的准入和已运行请求的预算分配有什么区别？
- 相同到达轮次为什么可能对应不同的实际到达时间？
- 短请求更快时，长请求或已有 decode 是否付出了代价？

## 我的笔记索引

- [2026-12-07：从 Chunked Prefill 到变长注意力——混合批次究竟怎样计算](2026-12-07_chunked_prefill_and_varlen_attention.md)
  - 包含 5 个 decode + 3 个 prefill 的打包算例、位置与缓存映射、整批返回时机、稠密 mask 的计算浪费、Q/K 长度边界及因果对齐。

后续可按 `YYYY-MM-DD_主题.md` 新建专题并追加索引。
