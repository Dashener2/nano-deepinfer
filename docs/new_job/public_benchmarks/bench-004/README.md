# BENCH-004 LongBench v1 KV 量化质量

状态：**CPU complete / NPU blocked**。

已完成公开数据获取、任务字段核对、LongBench 官方模板对照、middle truncation 逻辑、Accuracy/F1/代码编辑相似度评分入口和 CPU helper tests。共享模型 `/home/daizijian/shener/shared_models/Qwen3.5-0.8B` 已准备，因此没有使用其他 Agent 的权重、容器或设备伪造 NPU 结果。

数据清单：[dataset-manifest.json](dataset-manifest.json)。下载文件保留在临时目录，不提交 Git 原始压缩包。LongBench v1 选定 `passage_retrieval_en/zh`、`multifieldqa_en/zh`、`lcc`，每项计划抽样 20～50 条；CPU 配对评测已完成；NPU 三格式评测因设备 ACL 阻塞未运行。

完成模型准备后，复现命令为：

```bash
python3 -B -m benchmarks.longbench_kv \
  --model /model --inputs /outputs/inputs --tasks passage_retrieval_en passage_retrieval_zh multifieldqa_en multifieldqa_zh \
  --samples 20 --budget 6144 --max-new-tokens 64 \
  --device npu:0 --out /outputs/bench-004
```

CPU 任务分数、配对差值、缓存字节和图表见 [BENCH-004-report.md](BENCH-004-report.md) 与 `results/`。NPU 峰值显存和 NPU 性能仍因物理 8 的 `aclInit 507899 Resource_Busy` 为 not_run。

CPU 验证命令：

```bash
PYTHONPATH=/outputs/deps python3 -B -m benchmarks.longbench_kv \
  --model /model --inputs /outputs/inputs \
  --tasks passage_retrieval_zh multifieldqa_zh passage_retrieval_en multifieldqa_en \
  --samples 20 --max-input-tokens 6144 --max-new-tokens 64 \
  --device cpu --out /outputs/bench-004-cpu --commit f3f8ad6
```
