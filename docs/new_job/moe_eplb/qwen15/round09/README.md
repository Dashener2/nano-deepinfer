# Nano-DeepInfer 第九轮实测报告

2026-12-19，`feature/qwen15-moe`。相同来源批次下，固定分片、真实轮转和静态本地优先均通过逐层固定前缀与自由生成验证。跨来源合批会改变 BF16 专家计算结果。全局单卡与拆批双卡在部分场景仍有生成差异。双卡在本轮五个场景均慢于单卡。

## 交付与环境

基线 `9d11eab282aab0a8f10748a96f313f27f47fa11b` 相比 `b93d9e4` 只有 final/README.md 的 70 行新增。目标工作树初始无源码修改，stash 为空。宿主机 `nano-final-integration` 对应容器 `flagos-op-ascend-daizijian` 的 `/workspace/deepinfer/nano-final-integration`。宿主机 `/home/daizijian/shener` 挂载到 `/workspace`。Git linked worktree 指针使用宿主机路径，容器通过 run.sh 指定 Git 目录。`origin` 指向 AkiYangDev/mini-deepinfer，实际跟踪远端 `nano` 指向 Dashener2/nano-deepinfer。

认证恢复后，按顺序推送 8 个提交，每次用 `git ls-remote nano refs/heads/feature/qwen15-moe` 核对 SHA。独立克隆 GitHub 上的 `433fe514ada77510400bcc643695475a01981c78`，相对基线的 44 个文件与本地提交逐项 SHA-256 一致，包括 9 个 Python 文件和 26 份可解析的 JSON。[校验清单](verified.sha256) 覆盖该版本除本报告外的 43 个文件，在仓库根执行 `sha256sum -c docs/new_job/moe_eplb/qwen15/round09/verified.sha256` 可复核。

|任务|本地提交|证据|
|---|---|---|
|MOE-041|`9a8377dd54473d9261c9f27352c1dbf5b8a22a72`|[修复前](moe041/before.txt)、[修复后](moe041/after.txt)、[benchmark](moe041/benchmark-final.json)|
|MOE-042|`5355ad7d911766d876eacb57cf972231fc3c9341`|[校准](moe042/calibration.json)、[留出](moe042/holdout.json)、[检查](moe042/audit.json)|
|MOE-043|`c74d6c404182532cbeb20008e4dfd561da1a770a`|[逐层比较与消融](moe043/README.md)|
|MOE-044|`9db0b13792862718da200022f663214b3ea05450`|[映射](moe044/placement.json)、[固定](moe044/fixed.json)、[轮转](moe044/round_robin.json)、[本地优先](moe044/static_local.json)|
|MOE-045 自由生成|`e2b9e35ec85535d545593880ac2c164803333760`|[固定](moe045/fixed.json)、[轮转](moe045/round_robin.json)、[本地优先](moe045/static_local.json)|
|MOE-045 前缀控制|`4355fb03ec1e8bf5b02f74efef44f4953a4a1c30`|[拆批](moe045/shape-control.json)、[汇总](moe045/summary.csv)、moe045/*-forced.json|
|显存修复和验收|`e803deed55c78711ce7b6e98671ce1f9f74169ed`|[CPU](cpu-final.txt)、[单卡](reference-corrected.json)、[双卡](ep-final.json)|

`git diff --shortstat 9d11eab e803dee -- benchmarks minideepinfer tests` 统计 9 个 Python 文件，新增 947 行，删除 37 行。两份最终 EP 记录所列的 8 个源码 SHA-256 均已逐项对照 Git 对象。六份计时记录的入口 SHA-256 分别对照上表两次性能提交。历史文件保留。

Qwen1.5-MoE-A2.7B Base，BF16，24 层，60 专家，Top-4，未重新归一化，TP=1。Python 3.11.15、torch 2.10.0+cpu、torch_npu 2.10.0、CANN 9.0.0，Ascend 910 物理 0 和 1，HCCL。配置与分片索引摘要见 ep-final.json。

## 正确性

**MOE-041** 测试在旧代码上 9 项断言失败、3 项异常，修复后 13 项全部通过。两个 Rank 必须同时成功。显式 benchmark 的两组可跳过检查均跳过时顶层为 PASS_WITH_SKIPPED，`passed=false`，生成和进程、回收成功才允许退出 0。正常验收为 PASS，两个进程退出码均为 0。真实 stall 清理退出码为 -15、-15。请求时间按 `(rank, request_id)` 归集。显存修正前的 [reference.json](reference.json) 误读设备 0，修正后设备 1 峰值为 28,675,167,744 字节。最初 ep.json 和 benchmark.json 未传 EP_COMMIT，最终记录已补做。

**MOE-042** 每组 12 段 CPython 3.11.15 文档、12 段源码、8 条原创多轮对话。每条附来源、正文、Token ID 和摘要。校准 33–382 Token，中位数 76，留出 31–190，中位数 69。2,016 对样本无原文、规范化文本或 Token 全等。规范化使用 NFKC、大小写折叠和去除数字、标点及空白。最长公共前缀 7 个规范化字符、3 个 Token。拒绝完整前缀、至少 32 字符或 12 Token 的公共前缀，以及规范化字符五元组包含率至少 60% 的样本。实际最高 21.99%。这些检查覆盖明显近重复，不能排除所有语义相似。两次构建文件哈希一致。

**MOE-043** 两份旧记录输出相同，四处首差均在 Rank1，交换 Rank 后跟随请求。对照相同来源的单卡混批，第 0 或第 1 层专家 MLP 最早出现差异。跨来源合批改变 GEMM 形状，同一真实张量按不同形状重算得到 BF16 和 FP32 的误差对照。保持来源分组后四条目标采集张量误差全为零。原始第 1、5、9、8 步中有两条 logits 通过原容差但 argmax 改变，必须分别判断数值和生成。

**MOE-044** 只用校准集的实际 24×60 计数选每层调用最多的一个专家，保留主归属，加载 24 个副本。两卡对照每个副本三份投影参数的 SHA-256。轮转游标按来源 Rank、层、专家独立推进，按原始来源行数补零再去掉填充。回传检查来源、专家、Token 和 Top-K 位置。固定前缀按步核对两个来源的全部层节点哈希，含路由、概率、专家槽位、共享专家及门、合并、隐藏状态和最终预测 logits。单卡哈希在 moe044/reference-{0,1}.json，EP 记录列出每步不一致的节点。三策略均无不一致。另用未强制输出的 BatchEngine 完成新留出 32×4 和旧请求 32×16，均与相同来源单卡匹配，KV 回收通过。CPU 故障测试覆盖异常映射、损坏副本、重复、遗漏、错误来源和专家。

|新留出集固定前缀|副本命中|跨卡调用|
|---|---:|---:|
|固定|0|122236|
|轮转|5136|122524|
|本地优先|4856|117380|

## MOE-045 配对结果

下表为各自配对的单卡 / 双卡全局输出 token/s 中位数。每组预热 2 对，正式 AB、BA、AB、BA、AB。共 75 对正式自由生成，另有 30 对固定前缀。各策略单独与单卡交替，策略之间没有直接交替，不能据此排列策略优劣。

|场景与输入/输出|固定|轮转|本地优先|
|---|---:|---:|---:|
|单请求 64/8|11.97 / 4.30|13.90 / 4.64|11.45 / 4.23|
|均匀 4×64/8，固定前缀|40.17 / 12.53|39.72 / 13.96|39.38 / 13.76|
|非均匀 32、48、80、128/8|30.28 / 11.04|37.36 / 11.90|36.86 / 12.81|
|Prefill 160、160、160、128/2|14.61 / 6.70|15.14 / 6.45|15.21 / 6.69|
|Decode 4×16/24，固定前缀|45.88 / 14.21|46.17 / 16.12|45.34 / 16.03|

均匀组请求 3 在第 8 步，Decode 组请求 0、2 在第 21、7 步出现跨批形状自由生成差异。三策略一致。单卡按相同来源拆批后匹配全部 EP 输出。对应自由生成结果仍保留为序列不一致，表中改用单卡全批序列强制回放。强制回放仍执行贪心采样，`predictions` 保存实际预测，`outputs` 保存交付的强制序列。其余三组自由生成完全匹配。按每对 EP/单卡吞吐比再取中位数，以上各格范围为 31.2%–45.3%。

全局预算 1024、并发上限 4、KV 容量 2048，双卡各半。同一轮提交，关闭分块、提前 EOS 和 profiler。每轮同步 NPU 后记录交付，同步批中所有请求每步交付一个 Token。TTFT 从启动推理到首次交付，排除加载和入队时间。ITL 为同一请求相邻交付间隔。吞吐用实际全局输出数除以最慢 Rank 墙钟，另存共同时间轴跨度。原始按 Rank 记录逐层调用分布，核验处理 Token ×96。跨卡有效字节按实际远程调用数乘以双向 BF16 隐藏向量与 16 字节元数据，另计每层两向计数交换。未测物理链路协议开销。单卡和 EP 分片共驻设备 0，原始峰值包含闲置模型，CSV 同时提供扣除闲置参数字节的估计。短样本尾延迟及共驻条件限制外推。

## 复现

在宿主机 nano-final-integration 根目录运行。建议在独立结果副本中复跑，入口使用固定相对路径。MOE-043 先生成单卡中间张量，随后执行各 EP 模式。自由生成历史入口版本见提交表。

```bash
set -eu
D=docs/new_job/moe_eplb/qwen15/round09
MODEL=/workspace/models/qwen1.5-moe-a2.7b-base
bash "$D/run.sh" -m unittest -v tests.test_qwen15_moe_ep_status tests.test_qwen2_moe_ep
bash "$D/run.sh" -m benchmarks.qwen15_freeze
for mode in single fixed replica split; do
  bash "$D/run.sh" -m benchmarks.qwen15_replay "$mode"
done
for mode in single fixed round_robin static_local; do
  bash "$D/run.sh" -m benchmarks.qwen15_replicas "$mode"
done
for policy in fixed round_robin static_local; do
  bash "$D/run.sh" -m benchmarks.qwen15_pairs "$policy"
done
bash "$D/run.sh" -m benchmarks.qwen15_pairs control
for policy in fixed round_robin static_local; do
  bash "$D/run.sh" -m benchmarks.qwen15_pairs "$policy" --forced
done
bash "$D/run.sh" -m benchmarks.qwen15_summary
bash "$D/run.sh" -m unittest discover -s tests -v
bash "$D/run.sh" -m minideepinfer.verify_qwen15_moe_ep reference --model "$MODEL" --device npu:1 --output "$D/reference-corrected.json" --reference-file /tmp/qwen09_reference.pt
bash "$D/run.sh" -m minideepinfer.verify_qwen15_moe_ep ep --model "$MODEL" --output "$D/ep-final.json" --reference-file /tmp/qwen09_reference.pt --timeout 900
bash "$D/run.sh" -m minideepinfer.verify_qwen15_moe_ep ep --benchmark --model "$MODEL" --output "$D/moe041/benchmark-final.json" --reference-file /tmp/qwen09_reference.pt --timeout 900
```

最终 CPU 392 项，390 通过、2 跳过，缺少 LongBench 输入和 PD_MODEL。双卡默认验收通过真实层、两 Rank 各 24 层输出、固定前缀、混合分块、空 Rank、单侧先结束及看门狗清理。
