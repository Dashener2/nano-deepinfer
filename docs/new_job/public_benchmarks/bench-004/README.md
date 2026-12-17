# LongBench v1 量化质量复现

从仓库根目录运行。`--inputs` 指向 D 的 `inputs/`，含 `data.zip` 与固定版本官方脚本目录。每个任务沿用清单前 20 条。生成上限由官方配置读取，检索 32、问答 64，允许 EOS。完整提示中点截断至 6144 token 后应用 Qwen 非思考模式聊天模板。首轮 CPU 的两次命令如下。

```bash
R=/home/daizijian/shener/deepinfer/experiment_outputs/nano-kv-quality
for lang in en zh; do
  OMP_NUM_THREADS=6 bash benchmarks/kv_host.sh -m benchmarks.longbench_kv \
    --inputs "$R/inputs" --model /home/daizijian/shared_models/Qwen3.5-0.8B \
    --tasks passage_retrieval_$lang multifieldqa_$lang --samples 20 --budget 6144 \
    --device cpu --out "$R/reproduce-$lang" --commit "$(git rev-parse HEAD)"
done
```

首轮 CPU 原始值和官方分数见[中文报告](BENCH-004-report.md)。物理 8 的宿主机 NPU 结果见[第二轮报告](../bench-004b/README.md)。
