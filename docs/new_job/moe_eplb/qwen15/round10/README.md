# 第十轮 Qwen1.5-MoE 双卡 EP 优化与直接配对

2026-12-19，`feature/qwen15-moe`，基线 `4e10bfefa1657d79f8cd5628686867458ee66091`。在两张 Ascend910_9382 上，固定分片的优化 EP 在五种自由生成负载中达到原始 EP 的 **2.05–2.43 倍**，25 对均更快，预测和交付序列均相同。两种固定前缀负载的 10 对也全部更快。建议合入可选实现，保留原始默认值。优先试用设备路由、连续分组和受限 GMM，暂不默认开启合并传输或副本轮转。

## 版本和实验边界

|任务|状态|实现及实验提交|直接配对的校准集吞吐比中位数，Prefill / Decode|
|---|---|---|---|
|[MOE-046](moe046/README.md) 设备路由与打包|PASS|8ba1455、55072b8|1.157 / 1.152|
|[MOE-047](moe047/README.md) 集中计数和连续切片|PASS|ef5ab36、46ac599|2.300 / 1.894|
|[MOE-048](moe048/README.md) 真实专家分组乘法|PASS，限已验证形状|ea960bc、3b14ff0|1.031 / 1.046|
|[MOE-049](moe049/README.md) 双向合并传输|PASS，收益不稳定|024631c、4de856e|0.987 / 1.020|
|MOE-050 直接配对、轮换及回归|PASS，限下述工作负载|145e8a4、5de8133、f52862f、bb552fc、e9df69e|见下表|

各增量对照以前一项为 A，独立预热 2 对、交替 5 对，不能相乘推算整模收益。正式计时关闭 Profiler、逐层捕获和诊断回读。v、s、g、c 分别对应环境变量 `QWEN15_EP_VECTOR`、`QWEN15_EP_SEGMENTS`、`QWEN15_EP_GMM`、`QWEN15_EP_WIRE` 设为 1。g 自动使用连续分组。推荐组合 vsg，c 为实验开关。复用第九轮校准集和已经用于历史评测的留出集，不据此推断新语料泛化。副本映射沿用第九轮仅用校准集选定的每层一个专家。

模型为 Qwen1.5-MoE-A2.7B Base，BF16、TP=1、24 层、60 个专家、全专家 Softmax、Top-4，原概率、槽位、门控共享专家和回传校验保留。专家计算按来源和专家独立，轮转分流保留来源原始行数、填充与去填充。设备 0、1，HCCL，Python 3.11.15，torch 2.10.0+cpu、torch_npu 2.10.0、CANN 9.0.0。JSON 的 meta 含实际运行提交、命令、输入、版本、物理设备、源码和索引哈希。

## 原始与优化双卡直接交替

![直接配对吞吐](moe050/throughput.svg)

|场景|原始 / 优化 tok/s|每对 B/A 中位数 [范围]|胜出|峰值增量 Rank0 / Rank1 字节|
|---|---:|---|---|---:|
|single 64→8|4.925 / 9.880|2.048 [2.001, 2.076]|5/5|2700288 / 18319872|
|uniform 4×64→8|13.927 / 33.901|2.434 [2.379, 2.589]|5/5|0 / 0|
|uneven 32、48、80、128→8|13.891 / 33.889|2.427 [1.912, 2.453]|5/5|0 / 0|
|prefill 160、160、160、128→2|8.141 / 18.291|2.248 [2.233, 2.303]|5/5|0 / 0|
|decode 4×16→24|15.294 / 33.564|2.197 [2.159, 2.213]|5/5|10347520 / 10740736|
|uniform 固定前缀|13.939 / 34.960|2.500 [2.298, 2.536]|5/5|0 / 0|
|decode 固定前缀|16.175 / 38.644|2.389 [2.298, 2.472]|5/5|10347520 / 10740736|

[原始配对](moe050/overall.json) · [回放重测](moe050/overall-replay.json) · [逐对指标](moe050/trials.csv) · [汇总和胜率](moe050/summary.csv)。每侧吞吐分别取中位数，比率先逐对计算再取中位数。自由生成和回放分别报告。每组预热 2 对，正式 AB/BA 五对。全局并发 4、预算 1024、KV 2048，双卡各半。请求同时到达，贪心，禁用 EOS 和分块。每步同步并记录每个 Rank 的交付时间，同一 Rank 每条活跃请求同轮交付一个 Token。TTFT 从启动推理到首次交付，ITL 按各自请求连续交付差计算。吞吐用实际输出总量除以最大 Rank 同步墙钟，另存共同时间轴跨度。峰值增量是配对最大差值。有效跨卡字节按远程槽位往返载荷、元数据和计数计算，物理链路协议开销未测。每次保存各层调用和实际命中，校验处理 Token ×96 及 KV 回收。

## 副本策略与单卡参照

三策略各预热两轮、正式六轮，遍历六种次序，逐轮两两直接对比。三者加载同一副本集合，固定路由只选主专家。含副本权重 16,399,405,056 / 16,364,802,048 字节，无副本各 16,174,485,504 字节。自由生成轮转对固定的吞吐比中位数 0.948–0.961，本地优先对固定 0.993–1.008。含回放，本地优先对轮转 42/42 胜，但对固定无稳定优势。轮转需要额外前缀和、计数和填充。[策略原始记录](moe050/policies.json) · [策略回放](moe050/policies-replay.json)。

单卡与优化 EP 另行交替。按表中顺序，自由生成 EP/单卡吞吐中位比 0.726、0.857、1.129、1.211、0.834。非均匀和 Prefill 各胜 5/5。均匀请求 3 在第 8 步、Decode 请求 0 和 2 在第 21 和 7 步出现跨批形状预测差异，相同来源拆批控制全部一致。固定前缀回放比率分别为 0.930、0.830，强制交付一致，预测仍有上述差异。单卡参照中单卡模型与 EP 分片同时驻留设备 0，原始峰值包含闲置模型，active 扣除闲置参数作估计。短样本和共驻条件限制外推。[单卡参照](moe050/reference-corrected.json) · [参照回放](moe050/reference-replay.json)。

## 双卡 Profiling

![按阶段的同步诊断耗时](moe050/stages.svg)

同一校准混批和空 Rank 各一步 Prefill 与 Decode。[原始](moe050/final_base.json)及[优化](moe050/final_vsg.json)含未采集、单独同步诊断和 Ascend 时间线。`/tmp/round10-final_{base,vsg}-rank{0,1}.json` 留在容器，摘要含字节、SHA-256、事件样本。Profiler 在 RECORD 停止时提示可能解析不全，两卡均有 CPU 和设备事件。分阶段同步主机耗时不可相加推断端到端时间。[逐层阶段](moe050/stages.csv) · [事件摘要](moe050/events.csv)。

|四步采集窗口|Rank0 原始→优化|Rank1 原始→优化|
|---|---:|---:|
|aten::item 调用|4144→971|3904→723|
|aten::nonzero 调用|1490→0|1493→0|
|aten::item CPU 区间累计 ms|399.09→39.86|590.02→92.96|
|设备 Computing ms|242.76→122.03|192.68→83.72|
|设备 Communication ms|131.94→67.72|354.76→247.77|
|NOTIFY_WAIT ms|132.91→70.49|356.05→252.21|

Communication 与未重叠通信区间等长，未观察到重叠收益。等待和通信有重合。两 Rank 各观察到 144 个 GroupedMatmul 设备事件。主要收益来自减少逐专家扫描和主机同步。保留了变长交换需要的主机长度列表、分组边界回读和返回校验。独立开关的原始实验见各任务目录。

## 正确性与失败记录

- [最终 CPU](moe050/cpu-final.txt) 共 399 项，397 通过，2 项因缺 LongBench 数据与 PD_MODEL 跳过。[默认 EP](moe050/ep.json) 两 Rank 退出 0，完整 PASS，含空 Rank、单侧先结束及混批。真实 stall 清理退出码均为 -15。[合并传输验收](moe049/ep.json) 也通过。
- [固定](moe050/verify_vsg_fixed.json)、[轮转](moe050/verify_vsg_round_robin.json)、[本地优先](moe050/verify_vsg_static_local.json) 两 Rank 24 层固定前缀哈希和自由生成全部匹配同来源单卡，新 32×4、旧 32×16，含 20、27、28、30。轮转与本地优先在新留出集分别命中 5136、4856 次副本。未更改原容差。融合 SwiGLU 和 256 行大组有舍入差异，未进入推荐路径。
- `reference.json` 首测因下个拆批控制复用 Counter 污染最后一次计数而失败。5de8133 保存独立快照后重测。原始回放的 runner 引用环使峰值随顺序波动，f52862f 在计时前清理，所有固定前缀统计统一采用 `*-replay.json`。`original.json` 的标签误触发 g，已排除。e9df69e 修正并增加测试，重采 `final_base` 和 `final_vsg`。正式配对所有 base 路径命中均为空。运行脚本的失败断言会返回非零，诊断或性能记录不表示完整正确性通过。

## 复现

宿主机 `nano-final-integration` 根目录执行，容器 `flagos-op-ascend-daizijian`，独立环境 `/tmp/tf5121-venv`，OMP_NUM_THREADS=4。入口写固定相对路径，复跑前保存已有第十轮记录。第九轮清单、单卡哈希和副本映射只读。`reference` 原始失败只在 145e8a4 复现。

```bash
set -eu
R=docs/new_job/moe_eplb/qwen15/round09/run.sh
D=docs/new_job/moe_eplb/qwen15/round10/moe050
MODEL=/workspace/models/qwen1.5-moe-a2.7b-base
bash "$R" -m benchmarks.qwen15_round10 moe046 baseline
bash "$R" -m benchmarks.qwen15_round10 moe046 audit
bash "$R" -m benchmarks.qwen15_round10 moe046 base-v
bash "$R" -m benchmarks.qwen15_round10 moe046 v
bash "$R" -m benchmarks.qwen15_round10 moe047 v-vs
bash "$R" -m benchmarks.qwen15_round10 moe047 vs
bash "$R" -m benchmarks.qwen15_gmm
bash "$R" -m benchmarks.qwen15_round10 moe048 vs-vsg
bash "$R" -m benchmarks.qwen15_round10 moe048 vsg
bash "$R" -m benchmarks.qwen15_round10 moe049 vsg-vsgc
bash "$R" -m benchmarks.qwen15_round10 moe049 vsgc
for mode in overall policies reference; do
  bash "$R" -m benchmarks.qwen15_final10 "$mode"
  bash "$R" -m benchmarks.qwen15_final10 "$mode" --replay
done
for mode in verify_vsg_fixed verify_vsg_round_robin verify_vsg_static_local final_base final_vsg; do
  bash "$R" -m benchmarks.qwen15_round10 moe050 "$mode"
done
bash "$R" -m unittest discover -s tests -v
bash "$R" -m minideepinfer.verify_qwen15_moe_ep reference --model "$MODEL" --device npu:1 --output "$D/single.json" --reference-file /tmp/qwen10_reference.pt
bash "$R" -m minideepinfer.verify_qwen15_moe_ep ep --model "$MODEL" --reference-file /tmp/qwen10_reference.pt --output "$D/ep.json"
python3 -B -m benchmarks.qwen15_report10
```

## 可复核的简历表述

在双卡 Ascend 910 上优化 Qwen1.5-MoE 24 层 BF16 专家并行，将路由与打包移至设备端，按来源和专家一次分组并接入受限分组矩阵乘。在五种短负载的 25 对交替实验中，按场景计算的全局输出吞吐比中位数达到原双卡 EP 的 2.05–2.43 倍，同来源批次逐层张量和生成序列一致。
