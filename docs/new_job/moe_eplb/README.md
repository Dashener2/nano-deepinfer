# MoE 与 EPLB：路由、专家并行和热点重映射

[返回实验目录](../README.md) · [上一项：INT8 KV](../kv_cache_quant/README.md) · [源码映射](../../SOURCE_MAP.md)

目标是把 MoE 的几条关键链路拆开：token 怎样选专家、专家并行后每张卡承担多少调用、热门专家复制到另一张卡后负载是否更均衡，以及重映射是否改变输出。这一阶段先用可控的合成 MoE，不加载 397B 权重。

## 为什么先用合成模型

本机已有 Qwen3.5-397B-A17B 的配置：**60 层、512 个专家、每 token 选 10 个、hidden 4096**。直接加载它需要远多于当前实验的资源，也不适合先验证重映射逻辑。因此这里固定一个小 MoE：

| 参数 | 值 |
| --- | ---: |
| hidden | 64 |
| intermediate | 128 |
| 专家数 | 8 |
| top-k | 2 |
| token 数 | 4096 |
| 设备数 | 2 |
| 额外副本预算 | 2 |

实现见 [moe_eplb.py](../../../minideepinfer/moe_eplb.py)：

- `TopKRouter`：线性 gate + 对 top-k logits 做 softmax；
- `MoEBlock.forward_parallel()`：按专家分组执行再按权重合并；
- `MoEBlock.reference_forward()`：逐 token 循环的 oracle；
- `block_placement()`：初始连续分块，专家 0–3 在设备 0，4–7 在设备 1；
- `simulate()`：每个 token-expert 调用选择当前负载最低的副本，统计每卡调用数、远程调用和字节；
- `plan_eplb()`：贪心尝试“把某个热门专家的副本放到另一张卡”，用实际模拟的 max load 选择最优方案。

为了制造热点，router bias 对前三个专家加 3.0；三个随机种子的专家调用计数都集中在前三个，其他专家为 0。这比自然训练模型的分布更极端，用来放大 EPLB 的差异。

## 实测结果

### 2026-12-15：双 rank HCCL

`moe_collective` 探测变长及零收发，`moe_exchange` 在两张 NPU 上运行 `all_to_all_single` 派发、专家 MLP、反向交换与加权合并。五个正例与同边界主机中转结果逐值相同，错误映射负例被检出。对照与复现见[数值验证](../../GPT_suggestions/04_moe_eplb/2026-12-15_feedback_02.md)和[常驻进程消融](../../GPT_suggestions/04_moe_eplb/2026-12-15_feedback_03.md)。

热点对照中，512 token、hidden 64、HCCL 的静态 EPLB 和轮转均将最忙 rank 降至 512 次调用，整层中位数分别为 1.384 和 1.246 ms。静态方案多用 128 KiB 权重，热点转移后最忙 rank 回到 1024 次。4/8 rank 数据仍是主机中转。

### 双 NPU 小型专家并行（MOE-005/006）

新增 [verify_moe_ep.py](../../../minideepinfer/verify_moe_ep.py)，使用 8 experts、top-k=2、hidden=16、FP32 toy MoE，在 `npu:0,npu:1` 上启动两个独立 Worker。token 通过主机队列 dispatch 到真实目标 rank 的专家副本，再按原 token/top-k 位置 combine。

| 场景 | dispatch | remote calls | rank calls | max abs | 输出 |
| --- | ---: | ---: | --- | ---: | --- |
| normal contiguous | 64 | 24 | `[30,34]` | 1.28e-4 | allclose |
| rotated placement | 64 | 30 | `[30,34]` | 1.28e-4 | allclose |
| empty rank | 64 | 32 | `[64,0]` | 1.28e-4 | allclose |
| hotspot + replicas | 64 | 32 | `[32,32]` | 1.15e-4 | allclose |

四个场景的两个 Worker 都以退出码 0 结束。报告记录了 logical expert、target rank、源设备、remote 标记、dispatch bytes、设备映射和源码 hash。[实机报告](results/2026-12-14/ep-2device.json)

该实验使用主机中转和独立 toy expert 权重，证明了 placement 真正影响副本选择、combine 保持 token 顺序，并不代表真实大模型 All-to-All 或端到端性能。

### 静态 EPLB 双设备验证（MOE-007）

用一批 64-token 热点路由做规划，再用独立 input seed `4040` 的另一批路由做真实 EP 评估。初始连续布局的 rank calls 为 `[64,0]`，静态复制两个热点专家后为 `[32,32]`；校准与 held-out 评估的输出均 allclose，两个场景的 Worker 都正常退出。[EPLB 报告](results/2026-12-14/eplb-2device.json)

本轮只验证离线静态规划和真实专家副本执行。没有在线迁移、All-to-All 通信或端到端性能结论。

### 第二轮验证（MOE-010～013）

旧 CLI 的 `run_case()` 现在通过 `placed_forward()` 执行规划后的实际专家副本，并用故意扰动的副本确认错误映射会改变输出。`--mode scaled` 的报告现在明确为 `execution_check=not_run`、`output_check=not_run`、`all_outputs_close=null`，因为该模式只执行 planner。

新增布局对照包含 contiguous base、round-robin、calibrated static EPLB，以及 uniform held-out route。所有真实双 NPU toy EP 场景输出和 Worker 生命周期检查通过。报告将 `dispatch_bytes` 更名为估算字段，host queue 时间标记为 `host_orchestrated_elapsed_ms`，并设置 `performance_claim=false`。[第二轮报告](results/2026-12-14/eplb-2device-v2.json) · [scaled planner 报告](results/2026-12-14/scaled-cpu-v2.json)

新增 `StaticEPLBController` 作为安全切换协议：placement 带单调版本号；controller 记录 in-flight batch 的逻辑版本；新布局先 prepare，所有旧 batch 结束后才 commit；迁移预算超限会拒绝，pending 变更可 abort。[版本化切换报告](results/2026-12-14/eplb-2device-v3.json)

这里的版本化切换目前是**单进程控制协议原型**；真实 EP Worker 尚未读取 controller 的 placement version。它证明 prepare/commit/abort 的状态语义，不证明在途 token 已由 Worker 实际 pin 到旧 placement。

toy EP 已扩展到 4/8 个真实 NPU rank。4 rank 的 normal/rotated/empty-rank/replicated 四场景、8 rank 的四场景均输出 allclose、Worker exit code=0、cleanup 通过；4/8 rank 的静态 EPLB held-out 报告也通过。[4 rank EP](results/2026-12-14/ep-4device.json) · [8 rank EP](results/2026-12-14/ep-8device.json) · [4 rank EPLB](results/2026-12-14/eplb-4device.json) · [8 rank EPLB](results/2026-12-14/eplb-8device.json)

进一步扩展到 4 rank/16 experts 和 8 rank/32 experts，报告包含 source→target dispatch matrix。高副本预算下，4 rank EPLB 将 rank calls 调整为 `[16,15,16,17]`，8 rank/32 experts 调整为 `[8,8,8,8,8,8,8,8]`；两者输出和 Worker 生命周期均通过。[4/16 EP](results/2026-12-14/ep-4device-16expert.json) · [8/32 EP](results/2026-12-14/ep-8device-32expert.json) · [4/16 EPLB](results/2026-12-14/eplb-4device-16expert-final.json) · [8/32 EPLB](results/2026-12-14/eplb-8device-32expert-final.json)

均匀 held-out 路由是一个重要负结果：热点校准的 placement 不保证任意分布都更均衡。2 rank 中 calibrated rank calls 为 `[29,35]`，4 rank 为 `[9,15,16,24]`，8 rank 最大 rank calls 保持 14。静态 EPLB 必须按目标流量校准，不能外推为通用负载均衡。

12 月 14 日的 `audit-close` 文件对应 `67baee2`，仅保留为历史正常路径证据。`d0fa447` 的[4/16](results/2026-12-15/ep4.json)和[8/32](results/2026-12-15/ep8.json)均在所有 rank ready 后派发，收到全部结果即结束 host 计时；诊断时间另含 combine、CPU reference 和清理。源 rank 为 CPU 行号分配，估算字节不代表实际链路流量。见[故障复现](results/2026-12-15/faults.json)。

512 expert planner 的 3 seed 扩展报告保留为 planner-only：负载约从 8.0 降到 1.002，但没有执行专家 MLP。[512 expert planner](results/2026-12-14/moe-scaled-v3.json)

```bash
python -m minideepinfer.moe_eplb --device cpu --seeds 2026,2027,2028 \
  --tokens 4096 --output outputs/moe-eplb.json
```

| seed | 专家调用 | 初始每卡负载 | EPLB 后每卡负载 | 不均衡 max/mean | 远程调用 |
| ---: | --- | --- | --- | ---: | ---: |
| 2026 | `[2797, 2714, 2681, 0, 0, 0, 0, 0]` | `[8192, 0]` | `[4096, 4096]` | 2.00 → 1.00 | 4096 → 3486 |
| 2027 | `[2698, 2701, 2793, 0, 0, 0, 0, 0]` | `[8192, 0]` | `[4096, 4096]` | 2.00 → 1.00 | 4096 → 3510 |
| 2028 | `[2781, 2657, 2753, 0, 0, 0, 0, 1]` | `[8191, 1]` | `[4096, 4096]` | 2.00 → 1.00 | 4095 → 3534 |

三个种子的 EPLB 中位不均衡下降 **2.0×**，输出与逐 token oracle 完全一致（max abs 0）。每个种子用两个副本预算，规划器实际把两个热门专家复制到设备 1；远程调用下降约 14%（13.7–14.9%），因为部分 token 可以在本地副本上执行。

注意这里的“远程调用”是模拟计数，假设每次跨设备专家调用传输 hidden 并返回输出；没有真实通信库、带宽或延迟模型。负载均衡变好不等于端到端更快，副本还会带来权重放置、一致性和迁移成本。

## 缩放到 397B 的专家规模

为了不让实验停在 8 个专家，新增 `--mode scaled`：仍然使用合成 router，但按本机 Qwen3.5-397B 的配置设置 **512 个专家、top-10、60 层中的单层、hidden 4096、8 张设备**。这个模式只算路由和专家放置，不执行 512 个专家 MLP，因此不能给出质量结论。

热点设置为前 64 个专家（每卡 64 个的连续初始布局会把它们全放在设备 0）。4096 个 token、每 token 10 个专家，共 40960 次调用：

| seed | 迁移专家数 | 初始每卡负载 | 重映射后每卡负载 | 不均衡 |
| ---: | ---: | --- | --- | ---: |
| 2026 | 504 | `[40960, 0, 0, 0, 0, 0, 0, 0]` | `[5108, 5124, 5128, 5116, 5117, 5113, 5129, 5125]` | 8.00 → 1.002 |
| 2027 | 440 | `[40960, 0, 0, 0, 0, 0, 0, 0]` | `[5130, 5124, 5118, 5119, 5126, 5125, 5123, 5095]` | 8.00 → 1.002 |
| 2028 | 440 | `[40960, 0, 0, 0, 0, 0, 0, 0]` | `[5116, 5127, 5119, 5101, 5124, 5129, 5126, 5118]` | 8.00 → 1.002 |

中位不均衡下降 **7.99×**。代价是要迁移 440–504 个专家（初始布局过于极端），远程调用数几乎不变（约 35.8k），说明这次重映射只改善单卡负载、没有改善局部性。真实系统还要计算专家权重搬运、路由缓存失效和迁移期间的服务中断。

```bash
python -m minideepinfer.moe_eplb --mode scaled --device cpu \
  --seeds 2026,2027,2028 --tokens 4096 --hidden 4096 \
  --experts 512 --top-k 10 --devices 8 --extra-replicas 0 \
  --output outputs/moe-eplb-scaled.json
```

原始报告：[`results/2026-12-05/moe-eplb-scaled-cpu.json`](results/2026-12-05/moe-eplb-scaled-cpu.json)。

## 正确性检查

- `forward_parallel()`（按专家分组）与 `reference_forward()`（逐 token 循环）在 32 个随机 token 上 `allclose`；
- EPLB 只改变专家放置，不改变专家权重，输出与未重映射路径逐位相同；
- 每个专家至少有一个副本；非法 top-k、不可整除的初始分块、空副本和负副本预算都会被拒绝；
- 三组热点负载都从 2.0 不均衡降到 1.0。

## 复现

```bash
# 无依赖的合成实验（CPU）
python -m minideepinfer.moe_eplb --device cpu --seeds 2026,2027,2028 \
  --tokens 4096 --output outputs/moe-eplb.json

# 只跑算法测试
python -m unittest tests.test_moe_eplb -v
```

原始报告：[`results/2026-12-05/moe-eplb-cpu.json`](results/2026-12-05/moe-eplb-cpu.json)。

## 面试复盘

**问：MoE 路由和 EPLB 分别解决什么？** 路由决定每个 token 选哪些专家；EPLB 决定这些专家放在哪些设备、是否复制热门专家，从而改变每卡负载和跨卡通信。

**问：为什么初始负载是 `[8192,0]`？** 专家按连续块放置，前三个热门专家都在设备 0；4096 个 token 每个选 2 个专家，共 8192 次调用，全部落到设备 0。EPLB 复制热门专家到设备 1 后变成 `[4096,4096]`。

**问：复制专家会改变模型输出吗？** 不会，副本共享同一份专家权重，只改变放置和选择路径。实验用逐 token oracle 验证输出逐位一致。

**问：为什么远程调用反而下降？** 复制的副本让部分原本必须去设备 0 的 token 在本地设备 1 执行；这是放置优化带来的局部性，不是减少 top-k 计算。

**问：512 专家的模拟说明了什么？** 同一套“按负载把热门专家迁到低负载设备”的规划可以扩展到 397B 的 512 专家、top-10、8 卡维度，负载不均衡从 8.0 降到 1.002；但它没有执行专家 MLP，也没有真实 All-to-All，所以只能说明规划器可扩展，不能说明 397B 的端到端性能。

**问：下一步做什么？** 把同一套规划接到真实 397B 的专家权重和 EP 通信上，加入容量因子、token drop、专家迁移成本、在线负载漂移和 All-to-All 带宽模型；再做端到端尾延迟，而不是只看调用计数。

## 局限

合成数据和权重；512 专家只做规划。真实 HCCL 仅限同机双 rank，使用预计算的路由和分片计划。调用计数不等于设备利用率，单层结果不能外推到整模型吞吐。未运行跨机、397B 或在线迁移。
