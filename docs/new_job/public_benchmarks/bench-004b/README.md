# BENCH-004B · 单设备 KV 缓存权衡

**简历成果**　在 Ascend 910C 单设备上验证 Qwen3.5-0.8B 的 per-head 与 group32 INT8 KV。在 2048 输入、32 个稳态间隔的 FP32 计算基线上，per-head 使含线性状态的缓存从 68.02 降到 31.64 MiB，Decode 从 30.07 降到 28.27 tok/s。

**面试回答**　问题是缓存节省能带来多少实际显存收益，以及读写需要多少额外时间。方法是固定权重、设备、输入和输出长度，交替测三种格式，并在单独的诊断组同步测量 cache read/write。2048 点的 head 缓存缩小 53.5%，进程峰值 allocated 降幅为 1.14%。group32 的最大 logits 误差比 head 小，但需要更多 scale。结果适用于并发 1、FP32 eager 和本次输入。

## 固定输入测量

表中时间取三次中位数，吞吐括号内为范围。TTFT 从 cache 建立后首个 prefill 到首 token 交付，分块 128。之后强制输入相同的 32 个 token，TPOT 和吞吐均按 32 个实际 ITL 计算。每种格式独立预热至相邻两次总耗时差小于 5%，上限六次，两种长度均达标。正式组轮换顺序，每档 9 次全部完成。

|输入|KV|TTFT ms|TPOT ms|Decode tok/s [min,max]|K/V 数据 + scale + 线性状态 MiB|峰值 allocated / 增量 MiB|峰值 reserved / 增量 MiB|
|---:|---|---:|---:|---|---|---|---|
|512|FP32|1317.58|31.33|31.92 [31.83,31.94]|12.75 + 0 + 19.27|3165.50 / 295.19|3414 / 288|
|512|head|1325.78|33.73|29.65 [29.09,29.68]|3.19 + 0.05 + 19.27|3156.80 / 286.49|3394 / 268|
|512|group32|1323.66|33.66|29.71 [29.38,29.73]|3.19 + 0.40 + 19.27|3157.15 / 286.84|3394 / 268|
|2048|FP32|5428.38|33.25|30.07 [30.06,30.31]|48.75 + 0 + 19.27|3201.70 / 331.39|3446 / 320|
|2048|head|5468.23|35.37|28.27 [28.16,29.04]|12.19 + 0.19 + 19.27|3165.33 / 295.02|3414 / 288|
|2048|group32|5522.96|35.69|28.02 [27.73,28.12]|12.19 + 1.52 + 19.27|3166.66 / 296.36|3416 / 290|

峰值在模型常驻、清理 allocator 后重置，覆盖建 cache 至最后一次同步。模型常驻 allocated 为 2870.31 MiB。allocated/reserved 是该推理进程的框架统计，整卡驱动及其他进程占用未采样。独立诊断组的 2048 点累计读取为 22.0/48.7/56.4 ms，写入为 32.4/115.3/122.9 ms。读取含 gather 和反量化，写入含量化与 scatter。诊断每格式一次，逐操作同步开销包含在这些读写时间内。

512 点三格式总缓存分别为 32.02/22.50/22.85 MiB，2048 点为 68.02/31.64/32.98 MiB。两种 INT8 在每个长度上固定前缀 Top-1 均为 33/33，logits 均有限。2048 点 head/group32 最大绝对差为 0.236/0.134，平均 KL 为 2.88e-7/2.02e-8 nats。中文检索和 QA 按原清单依次取前两条未截断样本，12 次自由生成 token 和官方分数均匹配 CPU，其中 QA 一条满分、一条零分。[固定输入 512](512.json) · [固定输入 2048](2048.json) · [真实样本](tasks.json) · [CPU 质量分组](../bench-004/BENCH-004-report.md)

## 复现

宿主机逻辑 0 经 ACL 核实为物理 8，初始可用 65381326848 B。Python 3.11.15，PyTorch/torch_npu 2.10，CANN 9.0.0。使用 D 自己的镜像库与宿主机驱动，将镜像中的 `/usr/local/python3.11.15`、`/usr/lib/aarch64-linux-gnu`、`/usr/local/Ascend/cann-9.0.0` 分别置于 `$KV_ROOT/python`、`aarch64-linux-gnu`、`cann-9.0.0`。权重只读复用共享目录。

```bash
export KV_ROOT=/home/daizijian/shener/deepinfer/experiment_outputs/nano-kv-quality
export OMP_NUM_THREADS=1
M=/home/daizijian/shared_models/Qwen3.5-0.8B
for n in 512 2048; do
  bash benchmarks/kv_host.sh -m benchmarks.kv_cost --model "$M" --context "$n" --output "$KV_ROOT/$n.json"
done
bash benchmarks/kv_host.sh -m benchmarks.kv_crosscheck --model "$M" --inputs "$KV_ROOT/inputs" --output "$KV_ROOT/tasks.json"
```
