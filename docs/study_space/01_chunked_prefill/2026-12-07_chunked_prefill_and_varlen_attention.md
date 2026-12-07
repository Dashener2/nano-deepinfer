# 从 Chunked Prefill 到变长注意力：混合批次究竟怎样计算

[返回本分区](README.md) · [返回学习空间](../README.md)

- 整理日期：2026-12-07。
- 内容来源：本项目学习讨论，按“原理 → 算例 → 代码对应”的顺序整理。
- 项目代码核对基线：`3568658cef572cfd7f658156a23ceaf7a1f49032`。
- 适用范围：主要讨论单步自回归生成、同步混合批次与完整注意力层；Qwen3.5 的 DeltaNet 状态另行说明。
- 本文的 token 数和缓存槽位是教学假设，不是性能实测；没有在本次整理中执行 NPU 实验。

## 阅读路线

1. [Prefill、decode 与分块调度](#1-prefilldecode-与分块调度)
2. [同一批次是并行还是串行](#2-同一批次是并行还是串行)
3. [8 个请求怎样变成 17 个输入 token](#3-8-个请求怎样变成-17-个输入-token)
4. [不同 KV Cache 怎样协调](#4-不同-kv-cache-怎样协调)
5. [连续输入数组是否意味着 batch-size-为-1](#5-连续输入数组是否意味着-batch-size-为-1)
6. [先算大矩阵再 mask 的额外计算](#6-先算大矩阵再-mask-的额外计算)
7. [变长注意力的边界数组](#7-变长注意力的边界数组)
8. [Q 和 KV 长度不同：decode 与分块 prefill](#8-q-和-kv-长度不同decode-与分块-prefill)
9. [变长内核怎样执行](#9-变长内核怎样执行)
10. [与 FlashAttention、PagedAttention 的关系](#10-与-flashattentionpagedattention-的关系)
11. [项目阅读与实验路线](#11-项目阅读与实验路线)
12. [误解检查与自测](#12-误解检查与自测)

## 1. Prefill、decode 与分块调度

### 1.1 两个阶段分别做什么

对普通自回归生成，可以先记住：

- **Prefill**：处理输入 prompt，建立后续生成需要的缓存/状态，最后一个 prompt 位置的 logits 用于采样第一个输出 token。
- **Decode**：消费上一次生成的 token，延续缓存，预测下一个 token。

```text
完整 prompt
    ↓ prefill
第一个输出 token
    ↓ 作为下一轮模型输入
第二个输出 token
    ↓
第三个输出 token……
```

一个容易忽略的区别：**“已经生成某个 token”不等于“已经计算这个 token 的 KV”。** 它可能只是上一轮采样得到的 ID，要等下一轮将它输入模型后，才建立它对应的状态。

### 1.2 为什么要切分 prefill

假设 A 已经在逐 token 回答，B 带着长 prompt 到达。如果把 B 的完整 prompt 安排到一次较长的计算中，A 的下一次输出可能需要等待这轮结束。

Chunked Prefill 把 B 的 prompt 切成多段，分多轮推进。混合调度再将 B 的一段 prefill 与 A 的 decode 安排到同一批次。

```text
第 1 轮：A decode + B prompt 第 1 块
第 2 轮：A decode + B prompt 第 2 块
第 3 轮：A decode + B prompt 第 3 块
```

切块提供了更多调度边界，但不保证所有负载都更快。块小可能增加执行轮数，块大可能增加单轮停顿；要同时观察长请求 TTFT、已有请求 ITL 和吞吐。

### 1.3 一个预算例子

假设每轮输入预算是 8 个 token，A、C 都在 decode，B 还有 20 个 prompt token 未处理；容量足够，A、C 在这些轮次中不结束。

若先给 A、C 各 1 个 token，则每轮最多剩 6 个 token 给 B：

| 轮次 | A | C | B 的本轮输入 | 输入总数 | B 的首 token |
| --- | --- | --- | --- | ---: | --- |
| 1 | decode 1 | decode 1 | prompt 第 1～6 个 | 8 | 不采样 |
| 2 | decode 1 | decode 1 | prompt 第 7～12 个 | 8 | 不采样 |
| 3 | decode 1 | decode 1 | prompt 第 13～18 个 | 8 | 不采样 |
| 4 | decode 1 | decode 1 | prompt 第 19～20 个 | 4 | 可以采样 |
| 5 | decode 1 | decode 1 | decode 1 | 3 | 继续生成 |

**预算统计的是输入 token，不是本轮输出 token。** 中间 prompt 块推进模型状态，但还没有完成整条 prompt；本项目在最后一块完成时才采样首 token。

“decode 优先”首先是分配预算的优先级，不是保证 decode 比同批 prefill 更早返回。

## 2. 同一批次是并行还是串行

### 2.1 通常是逐层处理打包输入

一个混合批次通常不是“先让请求 A 跑完全部层，再让 B 跑全部层”，而是：

```text
打包的本轮输入
    ↓ 第 1 层
打包的隐藏状态
    ↓ 第 2 层
……
    ↓ 最后一层与输出投影
本轮 logits
```

线性投影、MLP 等可以对打包张量批量运算。但“一次模型调用”不意味着内部所有算子都并行处理所有请求，也不意味着每行数据同时开始和结束。

### 2.2 当前 Qwen3.5 实现的区别

代码核对入口：[Qwen3.5 模型](../../../minideepinfer/models/qwen3_5.py)。

| 部分 | 当前参考实现 |
| --- | --- |
| 线性投影、MLP | 对打包后的张量计算 |
| 完整注意力层 | 收集上下文，执行稠密注意力并应用请求隔离与因果 mask |
| DeltaNet | 按请求取得状态，再按本轮 token 顺序递推 |

DeltaNet 中存在按 `inputs.steps` 和 token 位置的显式循环。即使某一层先更新完 A，也不意味着 A 的最终 token 已经准备好，因为它还要通过后续层。

### 2.3 当前同步路径何时返回

[ModelRunner](../../../minideepinfer/model_runner.py) 的 `run_batch()` 在返回前同步设备；[BatchEngine](../../../minideepinfer/batch_engine.py) 再提交本轮各请求的进度和输出。

```text
调度 → 整批 forward → 采样 → 确认设备完成 → 提交本轮结果
```

这里等待的是**本轮整批工作**，不是等待所有请求的完整回答结束。正在 decode 的请求仍然可以逐轮交付 token；长 prompt 的中间块只更新状态。

这是当前同步路径的行为，不是所有推理引擎必须遵守的唯一返回方式。异步、拆批、多流等需要另外设计依赖和交付时机。

## 3. 8 个请求怎样变成 17 个输入 token

下面固定一个贯穿算例。假设本轮已经选定 5 个 decode 请求和 3 个 prefill 请求：

| 请求 | 阶段 | 本轮前已缓存 token 数 | 本轮新输入数 | 新输入的逻辑位置 |
| --- | --- | ---: | ---: | --- |
| D1 | decode | 10 | 1 | 10 |
| D2 | decode | 20 | 1 | 20 |
| D3 | decode | 30 | 1 | 30 |
| D4 | decode | 40 | 1 | 40 |
| D5 | decode | 50 | 1 | 50 |
| P1 | prefill | 0 | 4 | 0～3 |
| P2 | prefill | 0 | 4 | 0～3 |
| P3 | 分块 prefill | 8 | 4 | 8～11 |

这是预先选定的示例计划，不表示默认调度器在任意输入下都会恰好给三个 prefill 各 4 个 token。

本轮新输入共 `5 × 1 + 3 × 4 = 17` 个，打包为：

```text
input_ids = [
    d1, d2, d3, d4, d5,
    p1_0, p1_1, p1_2, p1_3,
    p2_0, p2_1, p2_2, p2_3,
    p3_8, p3_9, p3_10, p3_11
]
```

**只拼接本轮需要处理的新输入，不把历史 prompt 每轮重新输入模型。** 请求本身仍有独立身份，历史由缓存承载。

对应请求边界：

```text
第 0 行      → D1
第 1 行      → D2
第 2 行      → D3
第 3 行      → D4
第 4 行      → D5
第 5～8 行   → P1
第 9～12 行  → P2
第 13～16 行 → P3
```

位置编码也不按拼接数组下标重新编号：

```text
positions = [
    10, 20, 30, 40, 50,
     0,  1,  2,  3,
     0,  1,  2,  3,
     8,  9, 10, 11
]
```

例如 `p2_0` 在打包数组第 9 行，但它在 P2 的逻辑位置是 0。两种“位置”不能混淆。

embedding 后，若隐藏维度为 `H`：

```text
token ID：[17]
    ↓ embedding
隐藏状态：[17, H]
```

每一行仍对应一个具体请求的一个 token。线性变换 `Y = XW` 对这些行使用同一组权重，不会仅因行挨在一起就把不同请求的历史混合。

## 4. 不同 KV Cache 怎样协调

### 4.1 三类映射各司其职

阅读 [ModelInput / _pack_batch()](../../../minideepinfer/model_runner.py) 时，重点跟踪：

| 元数据 | 回答的问题 |
| --- | --- |
| `positions` | 新 token 在各自请求中的逻辑位置是什么？ |
| `slot_mapping` | 本轮新 K/V 写到哪些物理槽位？ |
| `context_slots` | 本轮需要读取哪些历史及新增 K/V？ |
| 请求边界 / `steps` | 每段输入属于谁、当前阶段是什么？ |
| `attention_mask` | 每个 query 可以读取哪些 key？ |

以两个请求举例：

```text
A 已有槽位：[0, 4, 7]，本轮新增：[9]
B 已有槽位：[1, 3]，本轮新增：[5, 8, 11]

本轮输入：     [a3, b2, b3, b4]
slot_mapping：[ 9,  5,  8, 11]

读取顺序：
context_slots = [0, 4, 7, 9, 1, 3, 5, 8, 11]
                 └─ A ───┘  └──── B ──────┘
```

逻辑上连续的 token 不要求物理槽位连续。每层写入自己的 K/V 存储；不同层的 K/V 也不是同一份数据。

### 4.2 请求隔离与因果约束

上面两个请求所需的可见关系是：

| Query \ Key | a0 | a1 | a2 | a3 | b0 | b1 | b2 | b3 | b4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a3 | ✓ | ✓ | ✓ | ✓ | × | × | × | × | × |
| b2 | × | × | × | × | ✓ | ✓ | ✓ | × | × |
| b3 | × | × | × | × | ✓ | ✓ | ✓ | ✓ | × |
| b4 | × | × | × | × | ✓ | ✓ | ✓ | ✓ | ✓ |

它同时保证：

1. 请求之间互不读取上下文。
2. 请求内部不能读取未来 token。

即使 `b3`、`b4` 的 K/V 已经一起算出并写入，`b2` 也不能读取它们。

### 4.3 Qwen3.5 还有线性层状态

完整注意力层使用上面的 Q/K/V 语义。DeltaNet 层则按 `(request_id, layer)` 保存卷积窗口和递推状态，不能把它们简单看成按 token 追加的普通 KV。

因此，替换完整注意力后端，不等于同时优化了所有线性层，也不意味着可以删除请求边界。参见 [HybridCache](../../../minideepinfer/hybrid_cache.py)。

## 5. 连续输入数组是否意味着 batch size 为 1

先区分**逻辑请求数**和**张量的存储布局**。

同样的 8 个请求，可以补齐成：

```text
[8, 4, H]

五个 decode 请求每行只有一个有效 token，其他位置是 PAD。
```

也可以只保存有效 token：

```text
[17, H] + 请求边界
```

后者叫 packed 布局。逻辑上仍有 8 个请求，只是没有单独用一个张量轴表达请求数。

如果某个接口额外要求 `[1, 17, H]`，那个 `1` 也不能直接用来判断逻辑上只剩一个请求。要继续看请求边界和注意力后端。

```text
连续数组回答：数据怎样摆放？
请求边界回答：这些数据分别属于谁？
```

不带边界、直接把全部 token 当作同一上下文当然会改变语义；打包执行需要保留并正确使用边界。

## 6. 先算大矩阵再 mask 的额外计算

### 6.1 保证正确不等于避免无效运算

当前完整注意力参考路径的核心顺序是：

```text
计算本轮 Q/K/V
    ↓
写新 K/V，读取上下文
    ↓
完整 scores = Q @ Kᵀ
    ↓
屏蔽跨请求和未来位置
    ↓
softmax，再乘 V
```

这里的 mask 在矩阵乘法之后使用，所以跨请求的分数已经计算过。权重变成零也不意味着后续普通稠密矩阵乘法自动跳过这些零。

对两个请求：

```text
             K_A              K_B
Q_A      Q_A @ K_Aᵀ       Q_A @ K_Bᵀ  ← 跨请求，不需要
Q_B      Q_B @ K_Aᵀ       Q_B @ K_Bᵀ
             ↑
        跨请求，不需要
```

所以必须区分：

- **计算后 mask**：保证不让这些值影响结果。
- **不安排对应计算块**：才是在计算量上避免跨请求区域。

### 6.2 8 请求算例的具体数量

回到第 3 节，写入后各请求的上下文长度是：

```text
D1～D5：[11, 21, 31, 41, 51]
P1～P3：[4, 4, 12]
合计：175
```

忽略 head 维度，每个注意力头：

| 计算范围 | 分数位置数 |
| --- | ---: |
| 全局稠密矩阵 | `17 × 175 = 2975` |
| 各请求自己的矩形区域 | `11 + 21 + 31 + 41 + 51 + 4×4 + 4×4 + 4×12 = 235` |
| 进一步只计因果可见位置 | `155 + 10 + 10 + (9+10+11+12) = 217` |

跨请求矩形区域共有 `2975 - 235 = 2740` 个位置。

217 是数学上可见的位置数，不是承诺内核恰好执行 217 次某种指令。实际存在 head、向量维度、tile 对齐、边界处理等因素；这些比例也不能直接当成整模型加速比。

## 7. 变长注意力的边界数组

### 7.1 从三个简单序列开始

三个序列长度为 `[2, 4, 3]`：

```text
连续存储：[a0, a1, b0, b1, b2, b3, c0, c1, c2]
边界数组：cu_seqlens = [0, 2, 6, 9]
```

相邻两个边界确定一个序列：

```text
A：[0:2]，长度 2
B：[2:6]，长度 4
C：[6:9]，长度 3
```

数组长度是 `请求数 + 1`，首项为 0，最后一项是总 token 数。`cu` 表示 cumulative，即累积。

这是常见 FlashAttention 风格接口；其他 API 的长度参数可能采用不同约定，不能只按参数名猜含义。

若三者都是无历史的完整 prefill，暂不扣除因果屏蔽：

| 布局与计算方式 | 分数位置数 |
| --- | ---: |
| 补齐到长度 4，普通稠密批处理 | `3×4² = 48` |
| 拼接成长度 9，再全局稠密计算 | `9² = 81` |
| 按真实请求范围计算 | `2² + 4² + 3² = 29` |

紧凑存储本身只解决 padding；需要注意力内核使用边界，才不会转而产生更大的跨请求计算。

### 7.2 Q 与 K/V 要分别提供边界

带缓存时，Q 的长度通常是本轮新输入数，K/V 的长度包含已有历史，所以需要：

```text
cu_seqlens_q
cu_seqlens_k
```

第 3 节的 8 请求例子对应：

```text
Q 长度：[1, 1, 1, 1, 1, 4, 4, 4]
K 长度：[11, 21, 31, 41, 51, 4, 4, 12]

cu_seqlens_q = [0, 1, 2, 3, 4, 5, 9, 13, 17]
cu_seqlens_k = [0, 11, 32, 63, 104, 155, 159, 163, 175]
```

例如 P3 对应 `Q[13:17]` 与 `K/V[163:175]`，不需要让 P3 的 query 访问其他请求的 key。

多头场景常见的 packed 形状为：

```text
Q：[total_q, num_query_heads, head_dim]
K/V：[total_k, num_kv_heads, head_dim]
```

GQA 下 query head 数可以不同于 KV head 数，具体分组关系由后端支持。请求长度边界与 head 分组是两类元数据。

## 8. Q 和 KV 长度不同：decode 与分块 prefill

### 8.1 一个更小的混合例子

| 请求 | 已缓存 | 本轮新输入 / Q 长度 | 写入后 K/V 长度 |
| --- | ---: | ---: | ---: |
| A：decode | 5 | 1 | 6 |
| B：首块 prefill | 0 | 4 | 4 |
| C：后续 prefill | 8 | 3 | 11 |

```text
Q 共 8 行，K/V 共 21 行。

cu_seqlens_q = [0, 1, 5, 8]
cu_seqlens_k = [0, 6, 10, 21]
```

独立请求矩形区域共 `1×6 + 4×4 + 3×11 = 55`，全局矩阵则为 `8×21 = 168`。

### 8.2 因果关系必须考虑已有前缀

C 的 query 对应 `c8, c9, c10`，key 对应 `c0～c10`：

```text
             c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10
Q(c8)         ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓  ×   ×
Q(c9)         ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓   ×
Q(c10)        ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓  ✓   ✓
```

在“本轮 Q 对应完整 K/V 上下文尾部连续 token”的假设下：

```text
prefix_len = k_len - q_len
query 第 r 行的逻辑位置 = prefix_len + r
允许访问 key j 的条件 = j <= prefix_len + r
```

这通常称为不等长 Q/K 的右下对齐因果关系。

错误做法是对 `3×11` 直接使用从左上角起的下三角，让第一行只能看 `c0`。这样会把 `Q(c8)` 当成 `Q(c0)`。

对 A 的 decode，`prefix_len = 6 - 1 = 5`，唯一一行 query 可以看到全部 6 个 key。

注意：这个公式有明确前提。滑动窗口、非连续位置、特殊注意力模式等需要按实际语义处理。不同库与版本的 `causal=True` 对不等长 Q/K 不一定有相同定义，接入时要用小例子验证。

### 8.3 理解语义的伪代码

下面是单头、Q 位于上下文尾部、没有滑动窗口时的参考伪代码。它不是性能实现，也不是可直接替换项目的 API。

```python
for i in range(num_requests):
    qs, qe = cu_q[i], cu_q[i + 1]
    ks, ke = cu_k[i], cu_k[i + 1]

    qi = Q[qs:qe]
    ki = K[ks:ke]
    vi = V[ks:ke]

    prefix_len = len(ki) - len(qi)
    scores = qi @ ki.T / sqrt(head_dim)

    for r in range(len(qi)):
        scores[r, prefix_len + r + 1:] = -inf

    output[qs:qe] = softmax(scores, dim=-1) @ vi
```

输出的总 query 行数不变。在这个小例子中仍为 8 行；后续层和采样逻辑继续按原请求边界解释这些行。

## 9. 变长内核怎样执行

### 9.1 按请求分开算，不等于 Python 串行执行

数学上有多个独立注意力问题：

```text
O_i = softmax(Q_i K_iᵀ / sqrt(d) + M_i) V_i
```

高性能内核可以按“请求编号、head、query tile”等维度组织任务。每个任务先读取本请求边界，再只访问本请求的数据。

```text
请求 A 的 head 0、query tile 0
请求 B 的 head 0、query tile 0
请求 B 的 head 0、query tile 1
请求 C 的 head 1、query tile 0
……
```

这些任务可以共同被硬件调度，不必等整个 A 完成才开始 B。具体网格、任务分配和边界处理依内核而异。

仍然需要注意：

- 短序列可能不能填满一个 tile。
- 不同序列长度会影响任务耗时与负载分布。
- 包装、元数据、KV 收集、kernel launch 都有成本。
- 不能只根据理论分数位置数保证实际提速。

### 9.2 完整上下文不一定每轮都要拷贝拼接

最简单的 varlen 参考路径，可以先按请求收集连续 K/V，再调用内核；但收集本身有访存开销和临时存储。

若后端支持分页 KV，可以提供请求块表，让内核直接读取缓存块。此时逻辑长度仍然重要，但不能把逻辑的 `total_k` 直接当成物理缓存池大小。物理布局和元数据约定应以该后端文档为准。

## 10. 与 FlashAttention、PagedAttention 的关系

| 概念 | 主要回答的问题 |
| --- | --- |
| Packed token 布局 | 如何紧凑保存不同请求的有效 token？ |
| Varlen attention | 如何按请求的真实 Q/K 长度和边界执行注意力？ |
| FlashAttention | 如何分块并减少注意力中间结果在全局内存中的读写？ |
| 分页 KV / PagedAttention | 请求的 KV 分散在物理块中，怎样定位并读取？ |

它们不是互斥方案，可以组合：

```text
Packed token
    + 请求边界
    + 分页 KV 块表（后端支持时）
    ↓
按请求组织注意力任务
    ↓
内部使用分块与在线 softmax 等实现
```

FlashAttention 的一个重要思想是避免把完整注意力分数/概率矩阵写入全局内存；但“是否存大矩阵”和“是否计算跨请求区域”是两个不同问题。需要同时看接口语义和内核的实际执行范围。

## 11. 项目阅读与实验路线

### 11.1 阅读入口

本文核对的是 `3568658`：

| 想回答的问题 | 代码入口 |
| --- | --- |
| 谁进入本轮，各分多少输入？ | [BatchEngine._schedule()](../../../minideepinfer/batch_engine.py) |
| prompt 分块的输入、位置和槽位怎样生成？ | [plan_step()](../../../minideepinfer/planning.py) |
| 怎样打包与隔离请求？ | [ModelRunner._pack_batch()](../../../minideepinfer/model_runner.py) |
| K/V 怎样写入和读取？ | [TensorKVCache](../../../minideepinfer/tensor_cache.py) |
| 完整注意力具体计算什么？ | [Qwen3.5 模型](../../../minideepinfer/models/qwen3_5.py) |
| 卷积/递推状态由谁拥有？ | [HybridCache](../../../minideepinfer/hybrid_cache.py) |
| 怎样同步和提交输出？ | [ModelRunner.run_batch()](../../../minideepinfer/model_runner.py)、[BatchEngine._commit()](../../../minideepinfer/batch_engine.py) |

该提交已加入 `round_robin` prefill 策略；此前讨论中“只有原始 FIFO”的描述属于历史状态。本文举例用于解释元数据和注意力，不把某次假设分配当成当前策略的必然结果。

当前完整注意力仍保留稠密参考路径。混合调度策略的优化与注意力后端的优化可以分别研究，不要混合归因。

### 11.2 一个适合学习的对照实验

先使用第 8 节的三个小请求，构造相同 Q/K/V：

1. 全局稠密矩阵 + 请求隔离/因果 mask，作为一个参考。
2. 逐请求 attention，验证边界和前缀对齐。
3. 目标设备上可用的 varlen 后端。

验收：

- 三条路径输出在预先约定误差内一致。
- 改变 B 的数据，不影响 A、C。
- 改变某请求的未来位置，不影响其更早 query 的结果。
- 单 token decode 可以访问完整允许的历史。
- 改变 batch 顺序后，按请求还原的输出仍一致。
- 用非连续物理缓存槽位验证读取映射；不要只测槽位从 0 连续增长的情况。

再测注意力耗时、KV 收集耗时、临时内存和整模型耗时。同步计时，进行预热和重复；正确性检查中的 CPU 拷贝不混入正式性能计时。

### 11.3 昇腾接口要单独核对

部分昇腾融合注意力接口采用 `TND` 表示：

```text
T：总 token 数
N：注意力头数
D：head 维度
```

相应的长度参数可能叫 `actual_seq_qlen`、`actual_seq_kvlen`。有些接口使用不包含开头 0 的累积结束位置，而 FlashAttention 风格 `cu_seqlens` 包含开头 0。

接入时逐项检查：目标版本、硬件型号、计算 dtype、head 维度、GQA、长度格式、因果对齐、分页布局和图执行支持。当前 FP32 参考计算不能默认直接替换为只支持 FP16/BF16 的融合路径。

这份笔记没有验证当前服务器上任何新 varlen 算子的可用性，具体兼容性要另做小规模实验。

## 12. 误解检查与自测

| 容易产生的理解 | 更准确的说法 |
| --- | --- |
| 8 个请求拼成数组，就变成一个请求 | 逻辑请求数不变，边界由元数据表达 |
| 一次 forward 意味着内部全部并行 | 取决于算子实现；当前 DeltaNet 还含显式循环 |
| decode 优先意味着最先返回 | 它首先是预算优先；同步路径仍等待整批完成 |
| 所有请求要生成结束才能返回 | 等待本轮完成，逐轮交付各自输出 |
| Q、K、V 必须拥有相同序列长度 | 推理时 Q 通常只含本轮输入，K/V 包含历史 |
| 加了 mask 就省去了对应计算 | 稠密计算之后 mask 主要保证语义，不消除已经发生的计算 |
| `causal=True` 在所有接口里都一样 | 不等长 Q/K 的对齐等语义需要核对版本和接口 |
| varlen 就是按请求写 Python 循环 | 参考实现可以这样写，高性能内核可以共同调度多个请求 |
| 分数位置数减少多少，模型就快多少 | 还取决于其他计算、访存、对齐、收集和执行开销 |
| 优化完整注意力就优化了全部 Qwen3.5 | 还存在 DeltaNet、MLP、投影、调度等部分 |

可以尝试自己回答：

1. 在 8 请求例子中，为何输入是 17 行，而 K/V 是 175 行？
2. P3 的输入在大数组第 13 行，为什么位置编码从 8 开始？
3. 若 P1 的完整 prompt 长 100、P2 长 4、P3 长 20，本轮哪些请求会产生输出 token？
4. `[0, 1, 5, 8]` 和 `[0, 6, 10, 21]` 分别描述什么？
5. 为什么 Q 长度 1、K 长度 6 时，不能简单使用左上对齐下三角？
6. 请求隔离、因果约束、物理缓存寻址分别由什么信息决定？

第 3 题在本文假设下：D1～D5 各产生一个 token，P2 产生首 token；P1、P3 继续处理后续 prompt。对应 8 个请求、17 个输入 token、6 个输出 token，三个计数不同。

## 参考资料与继续阅读

以下是本次讨论涉及的原始资料。外部接口会演进，具体使用时应固定版本；本文不将其所有功能都视为本项目已经支持。

1. [vLLM：Chunked Prefill 与性能调优](https://docs.vllm.ai/en/latest/configuration/optimization/)：预算、TTFT 与 ITL 的关系。
2. [Sarathi-Serve 论文](https://arxiv.org/abs/2403.02310)：分块 prefill 与混合执行的吞吐/延迟设计。
3. [FlashAttention 论文](https://arxiv.org/abs/2205.14135)：注意力的分块执行与 IO 成本。
4. [FlashAttention 仓库说明](https://github.com/Dao-AILab/flash-attention)：变长接口及不等长 Q/K 的因果语义。
5. [FlashAttention 接口源码](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_interface.py)：`flash_attn_varlen_func`、Q/K 累积长度与形状。
6. [FlashAttention BlockInfo](https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/src/block_info.h)：每个请求的实际起点和长度。
7. [FlashAttention 前向启动逻辑](https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/src/flash_fwd_launch_template.h)：计算网格的一个具体实现。
8. [vLLM：Paged Attention](https://docs.vllm.ai/en/latest/design/paged_attention/)：逻辑请求与物理 KV 块的对应。
9. [MindSpeed：融合注意力接口](https://github.com/Ascend/MindSpeed/blob/master/docs/zh/ops/fusion_attention.md)：TND 和长度参数的一个昇腾生态示例，不代表服务器兼容性验收。

## 我的后续笔记

待补充：自己的示意图、手算、源码断点记录、实际算子接口和运行结果。
