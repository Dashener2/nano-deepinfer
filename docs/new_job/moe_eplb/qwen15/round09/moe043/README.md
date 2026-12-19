## MOE-043 固定前缀定位

在容器仓库根执行 `for mode in single fixed replica split; do /tmp/tf5121-venv/bin/python -B -m benchmarks.qwen15_replay "$mode" || exit 1; done`，设 `OMP_NUM_THREADS=4`。输入来自 round08/moe038-cases.json，期望序列来自两份归档输出，均与原 /tmp/moe038_reference.pt 一致。single 先保存四条独立请求张量，再保存 Rank1 原 16 请求同批张量。EP 对照后者。中间张量在容器 /tmp 临时保存。metrics 数组依次是最大绝对误差、RMS、首差扁平下标和原容差 allclose。ids 为离散编号，需检查精确相等。top 是 topk(2) 顺序，并列时实际采样以 argmax 为准。

|请求|旧首差步|独立请求首差|同批单卡首差|原 EP 首差层和节点|同批/原 EP margin|原 EP logits max / RMS|原容差|
|---|---:|---:|---|---|---|---|---|
|20|1|1|无|1 experts|0.0625 / 0|0.3125 / 0.04354|FAIL|
|27|5|10|无|1 experts|0 / 0.0625|0.15625 / 0.02762|PASS|
|28|9|9|无|0 experts|0 / 0|0.15625 / 0.02815|PASS|
|30|8|8|无|0 experts|0 / 0.125|0.16406 / 0.04976|FAIL|

fixed 和 replica 保留旧的跨来源合批，固定归属。交换请求归属后首差跟随请求。split 只改变每个专家的计算分组，保留 HCCL 和路由。两 Rank 32×16 步的 argmax 均匹配，四条目标在分叉前及分叉步的逐层张量、路由、概率、合并及 logits 误差均为 0。split.json 的 shapes 保存同一份专家输入及权重的 BF16/FP32 对照。第 0 层专家 24 的 128 行和 60+68 行 BF16 最大差 0.00024414，FP32 最大差 3.13e-7。证据支持跨来源合批改变浮点舍入，误差经后续层传播并影响近并列采样。FP32 同样有微小形状差异。单请求和混批的第一处差异在第 0 层 q_proj，不能混用基准。此处采用逐步强制前缀，完整自由生成单独验收。
