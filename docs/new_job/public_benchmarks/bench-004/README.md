# BENCH-004 LongBench v1 KV 量化质量

状态：**blocked_on_model**。

已完成公开数据获取、任务字段核对、LongBench 官方模板对照、middle truncation 逻辑、Accuracy/F1/代码编辑相似度评分入口和 CPU helper tests。共享模型 `/home/daizijian/shener/shared_models/Qwen3.5-0.8B` 尚未准备，因此没有使用其他 Agent 的权重、容器或设备伪造 NPU 结果。

数据清单：[dataset-manifest.json](dataset-manifest.json)。下载文件保留在临时目录，不提交 Git 原始压缩包。LongBench v1 选定 `passage_retrieval_en/zh`、`multifieldqa_en/zh`、`lcc`，每项计划抽样 20～50 条；正式评测需 FP32 KV、INT8 per-head、INT8 group32 三格式同输入配对。

完成模型准备后，复现命令为：

```bash
python3 -B -m benchmarks.longbench_kv \
  --model /path/to/Qwen3.5-0.8B \
  --data-dir /path/to/longbench/data \
  --tasks passage_retrieval_en,passage_retrieval_zh,multifieldqa_en,multifieldqa_zh,lcc \
  --samples 20 --max-input-tokens 4096 --max-new-tokens 64 \
  --device npu:0 --output docs/new_job/public_benchmarks/bench-004/results.json
```

当前没有任务分数、量化差值、缓存字节或 NPU 峰值显存结果；这些字段必须等指定模型和物理 NPU `8` 的独立容器就绪后运行。
