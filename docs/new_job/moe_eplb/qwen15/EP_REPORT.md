# Qwen1.5-MoE-A2.7B 双卡真实专家并行验收（MOE-030）

## 范围与结论

本轮在 `feature/qwen15-moe` 上完成 `Qwen/Qwen1.5-MoE-A2.7B` Base 真实权重的双 rank EP 验证。只用两张 NPU、TP=1，不扩展到 TP、PP、EPLB 或四卡实验，不修改 `main`。实现复用现有 `moe_collective` 的 HCCL 进程管理和 `all_to_all_single` 交换，补充模型分片加载、实时路由元数据交换、反向合并、空 rank 同步和超时清理验证。

**结论：PASS。** 单层真实输入对照、逐层输出、固定前缀 logits 和 BatchEngine 生成结果均与单卡 Nano-DeepInfer 基线一致；最大绝对误差均为 0，Top1 一致率均为 1.0。两 rank 各加载 30 个路由专家，共享专家与 Attention 复制；每个 rank 实际权重 16,174,485,504 字节，其中路由专家 12,457,082,880 字节。

## 环境与输入

- 容器：`flagos-op-ascend-daizijian`，挂载 `/workspace/deepinfer/nano-final-integration`
- Python 3.11.15、PyTorch 2.10.0+cpu、torch_npu 2.10.0、CANN 9.0.0
- Transformers 5.12.1（容器独立 venv `/tmp/tf5121-venv`，不修改共享环境）
- 权重目录：`/workspace/models/qwen1.5-moe-a2.7b-base`
- ModelScope 下载官方 Base（与 Hugging Face `Qwen/Qwen1.5-MoE-A2.7B` revision `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9` 对应）；配置校验为 `qwen2_moe`、24 层、60 路由专家、Top-4、共享专家、`norm_topk_prob=false`
- 物理设备映射：`npu:0 -> 0`、`npu:1 -> 1`
- 配置 SHA-256：`d0b1cd8f35beccb75211c06940da3274ea986363792ab0ececb60d4ec03dd8c6`
- 索引 SHA-256：`ece1b223efe32f4349d0dfa2a522249ac10bcb89369ed25b222c35175cd90b53`

## 可复现命令

在仓库根目录 `/workspace/deepinfer/nano-final-integration` 执行：

```bash
set -eu
export OMP_NUM_THREADS=4
PY=/tmp/tf5121-venv/bin/python
MODEL=/workspace/models/qwen1.5-moe-a2.7b-base
OUT=docs/new_job/moe_eplb/qwen15

# 单卡 Nano-DeepInfer 参考：生成序列、固定前缀 logits、逐层输出和第 0 层 MLP 输入
"$PY" -B -m minideepinfer.verify_qwen15_moe_ep reference \
  --model "$MODEL" --device npu:0 \
  --output "$OUT/ep_reference.json" \
  --reference-file /tmp/qwen15_ep_reference.pt

# 双 rank HCCL EP：层验证、固定前缀、混批/分块、单侧先结束、空 rank 和超时清理
"$PY" -B -m minideepinfer.verify_qwen15_moe_ep ep \
  --model "$MODEL" --reference-file /tmp/qwen15_ep_reference.pt \
  --output "$OUT/ep.json" --devices npu:0,npu:1 --timeout 900
```

单卡阶段另有完整生成和 logits 验收命令见 [README.md](README.md)。完整 CPU 回归命令：

```bash
GIT_DIR=/workspace/deepinfer/mini-deepinfer/.git/worktrees/nano-final-integration \
GIT_WORK_TREE=/workspace/deepinfer/nano-final-integration \
"$PY" -B -m unittest discover -s tests -v
```

结果：`Ran 376 tests`，`OK (skipped=2)`。

## 实现摘要

- `Qwen2MoeEPForCausalLM.from_pretrained_ep` 只物化本地 rank 的 30 个路由专家、复制 Attention/共享专家和门控参数，跳过非本地 2160 个专家张量；每 rank 加载 2499 个张量，峰值分配约 16.2GB。
- `ExpertParallelSparseMLP` 实时执行路由，先 `all_gather` 发送计数，再以 `all_to_all_single` 交换 BF16 hidden payload 与 float32 元数据 `[source_rank, token_index, topk_position, expert_id]`；反向交换后按原始 token/topk 位置和权重合并。共享专家只在拥有该 token 的 rank 本地计算一次。
- 每个 rank 拥有独立 `ModelRunner` 和 `BatchEngine` KV 状态。无本地请求或单侧先结束时，通过 `sync_empty()` 在所有层执行相同顺序的零 token 通信；所有 rank 的层调用次数严格一致。
- 计时使用 `perf_counter` 并在每轮调用 `torch.npu.synchronize`，不启用 profiler；短样本仅用于正确性验收，不作为吞吐性能结论。

## 结果

### 1. 单层真实输入（layer 0 MLP）

从单卡真实 `capital` prompt prefill 捕获第 0 层 MLP 输入（5 × 2048）与输出，EP 两 rank 按 3/2 个 token 分片执行：

| Rank | 本地 token | max_abs | RMS | payload bytes | metadata bytes | 本地专家调用 |
|---|---:|---:|---:|---:|---:|---|
| 0 | 3 | 0.0 | 0.0 | 98,304 | 384 | 专家 0/2/3/8/13/16/18/23/27 |
| 1 | 2 | 0.0 | 0.0 | 65,536 | 256 | 专家 33/34/39/43/44/51/57 |

两 rank 均通过，层输出与单卡基线逐元素一致。

### 2. 固定前缀逐层输出与 logits

rank0 运行 `capital`，rank1 运行 `fibonacci`，均为整段 Prefill 加 4 步固定 Decode（每 rank 120 次层调用）：

- 逐层输出：两 rank 各 24 层与单卡基线比较，max_abs=0.0、max_rms=0.0、first_difference 为空。
- 固定前缀 logits：两 rank 各 5 步全部通过，max_abs=0.0、RMS=0.0、Top1 一致率 1.0。
- 通信量：rank0 payload 7,077,888 bytes、metadata 27,648 bytes；rank1 payload 6,291,456 bytes、metadata 24,576 bytes。

### 3. BatchEngine 完整生成验收

所有生成结果与单卡基线的期望 token ID 逐个相同：

| 用例 | 轮次 | active / sync 轮次 | 输出一致 | 全局专家调用（实际/期望） | 最大 rank 时间 | 峰值分配（rank0/rank1） | 输出 token/s |
|---|---:|---|---:|---:|---:|---|---:|
| `mixed_uneven`（rank0 2 请求、rank1 1 请求；chunked budget 8） | 7/7 | active 7/7；出现同轮 prefill+decode | 是 | 3264 / 3264 | 1.500 s | 16,204,731,392 / 16,204,504,064 | 11.997 |
| `one_side_finishes`（rank0 先结束） | 6/6 | rank0 active 2 + sync 4；rank1 active 6 | 是 | 1440 / 1440 | 1.063 s | 16,214,578,176 / 16,214,574,080 | 7.524 |
| `empty_rank`（rank1 无请求/零发送） | 4/4 | rank0 active 4；rank1 sync 4 | 是 | 768 / 768 | 0.692 s | 16,214,578,176 / 16,214,574,080 | 5.780 |

- `mixed_uneven` 中 rank0 发送 `[904, 920]`、接收 `[904, 716]`；rank1 发送 `[716, 724]`、接收 `[920, 724]`，覆盖非均匀路由和变长收发；60 个专家全部被调用，调用次数 min=29、max=84，分布非均匀。
- `one_side_finishes` 中 rank0 结束后 4 轮以空 token 参与全部 24 层通信，rank1 仍完成生成；两 rank 层调用总数相等。
- `empty_rank` 中 rank1 每层发送 `[0, 0]`、仍接收并执行 374 次远程专家计算，证明无本地请求 rank 不会跳过通信。
- 三组用例结束后 KV 槽位均回到容量、prefix 元数据清空；两 rank 峰值分配均约 16.2GB（模型权重 16,174,485,504 字节 + 约 30-40MB 激活/通信缓冲）。

### 4. 超时清理

`moe_collective.launch(..., mode='stall')` 在 rank1 模拟停滞，看门狗在 2 秒截止后回收两个进程，返回 `timeout_detected=true`、`exitcodes=[-15, -15]`。该 stall 检查的 `execution_passed=false` 是预期结果，资源清理判定通过。

## 原始结果与证据

- [ep.json](ep.json)：双卡 EP 完整原始 JSON（设备映射、权重身份、逐层输出、固定前缀 logits、生成 token、轮次、通信量、专家调用分布、内存、超时清理、源码 SHA-256）
- [ep_reference.json](ep_reference.json)：单卡 Nano-DeepInfer 基线摘要与期望序列
- [README.md](README.md)：MOE-028/MOE-029 单卡权重、logits、chunked prefill 和混批验收及复现命令
- [whole.json](whole.json)、[chunked.json](chunked.json)、[batch.json](batch.json)：单卡阶段原始 JSON

## 限制与未运行项

- 仅验证同机双 rank HCCL、TP=1、固定的全局专家分片（rank0: 0–29，rank1: 30–59）；未运行 TP、PP、EPLB、4/8 rank 和跨机实验。
- 短样本性能数字包含短序列固定开销，仅用于本轮可复现记录，不外推为服务吞吐或延迟结论。
- profiler 未与计时混用；本轮未提交 profiler trace。
- 单卡与 EP 结果均使用真实官方 Base 权重和固定随机种子输入，未使用合成权重替代验收。
