# Qwen1.5-MoE-A2.7B 单卡真实权重验收

在 `822478f` 上测试了 Base 权重。ModelScope 下载到独立目录。8 个 safetensors 分片含 4659 个张量，逻辑总量 28,631,568,384 字节。24 层各有 60 个路由专家，Top-4，保留未归一化的路由概率和门控共享专家。索引 SHA-256 为 `ece1b223efe32f4349d0dfa2a522249ac10bcb89369ed25b222c35175cd90b53`。

测试环境使用 `flagos-op-ascend-daizijian`、Python 3.11.15、torch 2.10.0、torch_npu 2.10.0、CANN 9.0.0 和独立依赖环境中的 Transformers 5.12.1。Nano 使用逻辑 NPU 0，独立 Transformers 参考使用逻辑 NPU 1。参考加载报告的 missing、unexpected、mismatched keys 和 error messages 均为空。

仓库根目录下可复跑以下命令。

```bash
set -eu
export OMP_NUM_THREADS=4
PY=/tmp/tf5121-venv/bin/python
MODEL=/workspace/models/qwen1.5-moe-a2.7b-base
OUT=docs/new_job/moe_eplb/qwen15
modelscope download --model Qwen/Qwen1.5-MoE-A2.7B --local_dir "$MODEL"
"$PY" -B -m unittest tests.test_qwen2_moe tests.test_model tests.test_batch_model tests.test_qwen3_5
"$PY" -B -m minideepinfer.verify --model "$MODEL" --device npu:0 --reference-device npu:1 --dtype bfloat16 --steps 4 --output "$OUT/whole.json"
"$PY" -B -m minideepinfer.verify --model "$MODEL" --device npu:0 --reference-device npu:1 --dtype bfloat16 --steps 4 --prefill-chunk-size 2 --output "$OUT/chunked.json"
"$PY" -B -m benchmarks.qwen15_acceptance --model "$MODEL" --output "$OUT/batch.json"
```

33 项 CPU 回归全部通过。BF16 固定前缀的整段与分块 Prefill 加四步 Decode 均通过原容差。所有参考、增量缓存与完整重算比较的最大绝对误差均为 0。[整段 logits](whole.json) · [分块 logits](chunked.json)

两条提示独立、混批、分块混批生成的 token ID 一致，实际出现同轮 Prefill 和 Decode。各次运行结束后可用 KV 槽位均为 128/128。峰值分配 28,664,446,464 字节。单次短样本整段混批和分块混批分别为 30.29 与 27.98 输出 token/s，计时包含调度和同步，不含模型加载。[生成、轮次与原始计时](batch.json)

## MOE-030 双卡真实专家并行

在单卡提交 `c4033a1` 之上完成两 rank HCCL EP：每 rank 只加载 30 个路由专家，复用现有 `all_to_all_single` 交换，完成真实层输入、逐层输出、固定前缀 logits、混批/分块、单侧先结束、空 rank 和超时清理验收。完整复现命令、性能数据和范围限制见 [EP_REPORT.md](EP_REPORT.md)，原始结果见 [ep.json](ep.json) 与 [ep_reference.json](ep_reference.json)。完整 CPU 回归在 Transformers 5.12.1 环境下为 376 项通过、2 项跳过。
