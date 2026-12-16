# BENCH-001/002 公开负载基准记录

## 数据问题

Azure LLM Inference Trace 只提供时间、ContextTokens 和 GeneratedTokens，没有 prompt 文本。转换器使用固定 seed 生成 token IDs，并在 workload 中保留来源行号、源 hash、workload hash 和 synthetic input 声明；原始 CSV 未进入 Git。

## 实验问题

现有 arrivals driver 已能记录 scheduled/enqueue/admit/execute/commit，但原报告缺少统一 SLO goodput、budget utilization、KV blocking、终态计数和统一文件 hash。新增 `benchmarks/metrics.py` 与 `benchmarks/public_bench.py`，对同一 workload 的四策略、三次重复生成统一字段。

## 实测发现

Code/Conversation 各 128 条、light/medium/high 三档、FIFO/admit_first/round_robin/round_robin_backfill 四策略均完成。round_robin 在 Code 高负载和 Conversation 中高积压退化；backfill 没有稳定提高 goodput。结论保留负收益，不将离线引擎时间写成 HTTP 服务延迟。

## 未完成

BENCH-003/004/005 未运行；没有 HTTP serving、p99 长期稳定性或真实 prompt 质量结论。
