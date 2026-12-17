# BENCH-001/002 公开负载基准

本目录记录 Azure LLM Inference Trace 2024 到达轨迹转换和单设备 Chunked Prefill 四策略对照，并追加 BENCH-002B 指标修复、参数敏感性、窗口复核和退化归因。只完成 BENCH-001/002/002B；没有进入 BENCH-003/004/005。

## 数据集

来源：[Azure LLM Inference Trace 2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md)，CC-BY。Code 与 Conversation 原始 CSV 未提交 Git，临时下载校验为：

- Code：`71de5c55cbc35f8f1ed0b6b7806b4cd1e9764b0058469725a6aac98023a1448f`
- Conversation：`a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941`

数据只提供时间、上下文长度和输出长度，没有 prompt 文本。workload 使用固定 seed 生成 synthetic token IDs，报告中明确不能冒充真实文本推理。转换结果保存来源行号、原始时间、arrival_ms、过滤计数、数据集 hash、workload content hash 和 JSON/CSV。

## 实验

- 模型：Qwen3.5-0.8B，FP32，greedy，EOS disabled。
- 设备：Ascend 910C，单设备 `npu:0`；Code/Conversation 轻载分别使用 `npu:0/npu:1`。
- cache capacity=512，max_num_seqs=3，token budget=16，chunked prefill=true。
- 两类轨迹各取 128 条连续请求，light/medium/high 三档冻结同一 workload；四策略各重复 3 次，交替顺序。
- 策略：FIFO、admit_first、round_robin、round_robin_backfill。
- 观察窗口包含请求到达、服务、排空；不是 HTTP 服务端延迟。

指标定义见 `benchmarks/metrics.py`：TTFT 从计划到达到首 token，TPOT 为首末 token 间隔除以输出数减一，ITL 分别统计全部值与每请求最大值，SLO goodput 使用 TTFT<=2000ms 且 E2E<=10000ms，Token Budget utilization 为实际 prefill/decode token 除以 round budget 容量，KV blocked 为 free_slots=0 的调度轮数。

## 结果

完整逐请求报告保留在实验工作区，并由 [raw-manifest.json](results/2026-12-16/raw-manifest.json) 固定 SHA-256；大 JSON 日志不提交 Git。

机器可读总表：[summary.json](results/2026-12-16/summary.json) · [summary.csv](results/2026-12-16/summary.csv) · [Token throughput 图](results/2026-12-16/token-throughput.svg) · [SLO goodput 图](results/2026-12-16/slo-goodput.svg) · [代表性逐轮轨迹](results/2026-12-16/representative-trace.json)

核心发现：

- Code light/medium 下 FIFO 与 admit_first TTFT 和吞吐接近；round_robin/backfill 的短请求改善不稳定且总体 goodput 较低。
- Code high 下 round_robin 的 token throughput 从 FIFO 约 23.6 降至 21.5 tok/s，短请求 TTFT 也更差；这是明确退化。
- Conversation medium/high 下 round_robin/backfill 降低部分长短等待公平性指标的同时，goodput 和吞吐明显低于 FIFO/admit_first。
- Backfill 没有稳定提高 Token Budget utilization；在部分高积压场景中仍低于 FIFO。
- 主要瓶颈是请求排队、KV/cache 资源和 prefill/decode 预算竞争；调度 CPU 不是主要瓶颈。

这些结论只适用于当前离线引擎、合成 token 输入、FP32 单设备和固定窗口，不能写成 HTTP P99、生产吞吐或普遍调度优越性。

## 复现

```bash
python3 -m benchmarks.azure_trace --source /path/AzureLLMInferenceTrace_code_1week.csv \
  --kind code --limit 128 --time-scale 1.5 \
  --output docs/new_job/public_benchmarks/results/<date>/workloads/code.json \
  --csv docs/new_job/public_benchmarks/results/<date>/workloads/code.csv

python3 -m benchmarks.public_bench --model /model \
  --workload docs/new_job/public_benchmarks/results/<date>/workloads/code.json \
  --dataset code --load light --device npu:0 --repeats 3 \
  --output docs/new_job/public_benchmarks/results/<date>/code-light.json
```

不要提交原始 CSV；使用公开 URL、版本、源 hash 和转换后 workload hash 复核输入。
