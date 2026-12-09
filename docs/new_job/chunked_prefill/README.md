# 第一项扩展：Chunked Prefill 的混合调度实验

[返回实验目录](../README.md) · [上一项：单卡基线](../ascend_baseline/README.md) · [固定时间与公平调度](FAIR_SCHEDULE.md) · [第二轮收尾](HARDENING.md) · [第三轮收尾](THIRD_ROUND.md) · [批处理课程](../../BATCHING.md) · [源码映射](../../SOURCE_MAP.md)

记录提交：`59c49d1`。后续固定时间到达与公平 prefill 的对照见 [第二阶段](FAIR_SCHEDULE.md)，接口修正、回填和消融见 [第二轮收尾](HARDENING.md)。

目标不是重写调度器，而是回答一个可测量的问题：**短请求已经在逐 token 输出时，一个长 prompt 应该在每轮占用多少 token 预算？** 预算小，正在输出的请求更平滑，但长 prompt 的首 token 更晚；预算大，长 prompt 更快，但 decode 会被一次长计算挡住。这个实验把两种代价放在同一负载、同一模型和同一设备上比较。

## 上游已经有什么

本阶段没有修改调度实现。上游 `BatchEngine` 已经提供：

- [`_schedule()`](../../../minideepinfer/batch_engine.py) 先给已有 decode 各一个 token，再用剩余预算推进未完成的 prompt，最后按 FIFO 接纳新请求；
- `chunked_prefill=True` 时按 `max_num_batched_tokens` 切分长 prompt；
- 同一批可以同时包含 prefill 和 decode，`ModelRunner.prepare_batch()` 用请求隔离加因果 mask 一次前向计算整批；
- 请求完整预留 `prompt + max_new_tokens - 1` 个 KV 槽位，结束时统一回收。

原有的 `verify_batch`、`verify_chunk_pipeline` 和 `verify_arrivals` 已经验证过混合批次的数值与到达、分块、回收语义。本阶段新增的是**可重复的观测工具**，不改变这些行为。

## 新增了什么

新增 [`benchmark_schedule.py`](../../../minideepinfer/benchmark_schedule.py)，其中：

- `drive()` 在两个 `BatchEngine.step()` 之间按逻辑轮次提交新请求，模拟“运行中到达”；
- 每轮记录实际计划：哪些请求做 prefill/decode、各多少 token、提交了哪些 token、槽位和等待数；
- 用提交时间戳计算每请求 TTFT、E2E、TPOT 和逐 token 间隔（ITL）；
- 比较多个 token 预算，保持相同负载、相同模型、相同并发与容量；
- 统计真正同时出现 prefill 与 decode 的轮次数，避免只凭“开了 chunked”就声称混合调度发生过。

对应 CPU 测试在 [`tests/test_benchmark_schedule.py`](../../../tests/test_benchmark_schedule.py)，不加载模型，检查到达时刻、混合轮次、提交计数和非法输入。

## 负载设计

先让短请求 B 进入 decode，再让长请求 A 到达。否则 FIFO 会把预算连续给队头的长 prompt，观察不到“decode 与 prefill 同批”的场景。

| 请求 | prompt token | 最大输出 | 到达轮次 | 作用 |
| --- | ---: | ---: | ---: | --- |
| B | 12 | 24 | 0 | 提供持续 decode |
| A | 160 | 12 | 2 | 长 prompt，触发分块取舍 |
| C | 48 | 16 | 8 | 观察后排请求是否被 A 挡住 |
| D | 8 | 12 | 18 | 观察并发上限下的排队 |

固定条件：容量 512、并发上限 3、关闭 EOS、每请求固定输出长度、greedy、FP32、eager。到达轮次指“已经完成多少次 forward 后提交”，不是墙钟时刻；TTFT 从实际提交请求时开始计时。

比较四个变体：

| 变体 | token 预算 | chunked prefill |
| --- | ---: | --- |
| `budget_8` | 8 | 是 |
| `budget_16` | 16 | 是 |
| `budget_32` | 32 | 是 |
| `whole_prompt` | 512 | 否（prompt 一次算完） |

## 复现

先用 CPU 小模型检查驱动与统计逻辑，不需要权重：

```bash
python -m minideepinfer.benchmark_schedule --device cpu --repeats 3 \
  --output outputs/schedule-cpu.json
```

Ascend 实机使用已准备好的 Qwen3.5-0.8B。容器启动脚本会把仓库的 `outputs/` 挂到 `/outputs`，因此报告能写回宿主机：

```bash
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=<空闲物理设备> \
bash scripts/run-local-npu.sh \
  -m minideepinfer.benchmark_schedule \
  --model /model --device npu:0 --repeats 3 \
  --output /outputs/schedule-npu.json
```

`NPU_ID` 是宿主机的物理设备编号，容器内仍使用 `npu:0`。2026-12-05 的实机运行使用物理设备 10；报告中的设备写作 `npu:0`。

## 实测结果

Qwen3.5-0.8B，单逻辑 Ascend 910C，FP32，关闭 HF32；24 层中 18 层线性注意力、6 层完整注意力。每次运行 4 个请求共 64 个输出 token，重复 3 次，取中位数。

| 预算 | A TTFT (ms) | C TTFT (ms) | B 最大 ITL (ms) | 混合轮次 | forward 次数 | 输出 token/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1476.0 | 1543.9 | 75.5 | 31 | 47 | 23.1 |
| 16 | 948.3 | 778.4 | 99.1 | 16 | 36 | 26.9 |
| 32 | 696.4 | 243.6 | 138.3 | 9 | 31 | 29.8 |
| 512（整段） | 474.9 | 186.9 | 474.9 | 3 | 30 | 30.6 |

读法：

- **预算 8 → 512**：正在 decode 的 B 最长停顿从 75.5 ms 升到 474.9 ms（约 6.3×），而长请求 A 的首 token 从 1476.0 ms 降到 474.9 ms（约 3.1×），吞吐从 23.1 升到 30.6 token/s（约 +33%）。这是一个明确的权衡，不是单向优化。
- **预算 8** 每轮只给 A 约 7 个 token（预算 8 减去 B 的 1 个 decode），所以 A 的预填充分成约 23 块，B 的 ITL 很平滑，但 forward 次数从 30 增至 47，固定开销和重复的 decode 计算拉低吞吐。
- **整段预算** 让 A 在一轮内完成 160 token 的 prefill，B 在这轮无法提交新 token，因此 B 的最大 ITL 正好接近 A 的 TTFT。吞吐最高，但尾延迟最差。
- 预算 16/32 位于中间：A 的 TTFT 分别改善到 948/696 ms，B 的最大 ITL 保持 99/138 ms。选择哪一个取决于服务更在意“长请求多快出字”还是“已有对话是否卡顿”。

### 后排请求暴露了 FIFO 队头阻塞

C 在第 8 轮到达。预算 8 时 A 还剩很多 prefill 块，C 必须等 A 完成 prompt 才能进入，TTFT 为 1543.9 ms；整段预算时 A 在第 2 轮就完成 prefill，C 可以在第 8 轮直接开始，TTFT 只有 186.9 ms。D 还要受并发上限 3 限制，等 B/A/C 中有人结束。

这说明“decode 优先”只保护已经运行的请求，**等待中的新请求仍可能被队头长 prompt 挡住**。本阶段只测量并记录这一现象，没有修改策略。

### 正确性

四个预算下，B/A/C/D 的完整输出 token 序列完全一致（24/12/16/12 个 token，3 次重复均无分歧）；每轮结束后 512/512 槽位归还，前缀和线性状态清空，所有请求以固定长度结束。CPU 小模型报告也得到相同趋势和精确一致的输出。

这只说明本负载下的 greedy 输出未被调度改变。它不替代完整 logits 数值验收；真实权重跨轮路径的 logits 对照见 [单卡基线](../ascend_baseline/README.md)（51 次前向，最大绝对误差 `5.14984130859375e-05`）。

> 局限：单设备、FP32 eager、0.8B、短上下文、一个固定负载、3 次重复；时间戳是“整批提交完成”的粒度，包含同批其他请求和每轮清理，不是 HTTP 客户端延迟，也不包含分词；没有 profiler，不能把吞吐差异精确归因到某一算子；没有 P99 或生产并发结论。逻辑到达轮次不等于真实墙钟到达，真实服务中的到达分布可能改变权衡。

## 与 DeepInfer 的对应关系

DeepInfer 把职责拆成调度、在途状态、worker 模型执行和结果提交。本教学实现把同步路径集中在 `BatchEngine` + `ModelRunner`：

| 关注点 | 本仓库入口 | DeepInfer 对应概念 |
| --- | --- | --- |
| 每轮选择哪些请求、各多少 token | [`BatchEngine._schedule()`](../../../minideepinfer/batch_engine.py) | 请求调度、token 预算 |
| 把 prompt 切成连续块 | [`planning.plan_step()`](../../../minideepinfer/planning.py) | prompt 分块与位置规划 |
| 一批请求一次前向 | [`ModelRunner.prepare_batch()`](../../../minideepinfer/model_runner.py) | worker 模型执行与批输入准备 |
| 提交 token、结束与回收 | [`BatchEngine._commit()`](../../../minideepinfer/batch_engine.py) | 结果提交与状态生命周期 |

本阶段的工作是**观测与测量这条路径**，不是复现上游完整调度器。它能说明这些机制为什么存在，以及代价落在哪里。

## 面试复盘

**问：这个实验的贡献是什么？** 上游已经能分块和混批；我新增了一个到达驱动的基准，把“预算大小”变成可复现的 TTFT/ITL/吞吐对照，并用逐轮计划证明 prefill 与 decode 确实同批执行。结果是预算 8 把 decode 最大停顿从 474.9 ms 降到 75.5 ms，但长请求 TTFT 从 474.9 ms 升到 1476.0 ms，吞吐下降约 25%。

**问：为什么先让短请求进入？** 为了制造“已有 decode + 新长 prefill”的混合场景。如果长 prompt 先排队，FIFO 会连续把预算给队头，短请求一直等待，观察不到需要研究的混合轮次。

**问：为什么小预算吞吐更低？** 同样的输出需要更多轮 forward（47 对 30）；每轮都有固定准备、提交和清理成本，decode 还要重复读取上下文。没有 profiler，所以这里只报告现象，不把 25% 全部归因到某个环节。

**问：队头阻塞是什么？** C 在 A 尚未完成分块 prefill 时到达。虽然 decode 优先，但 C 还没有进入运行集合，无法参与调度；FIFO 只能等 A 的 prompt 完成。于是预算 8 时 C 的 TTFT 是 1543.9 ms，整段预算是 186.9 ms。下一步可以尝试公平切分 prefill、调整等待队列优先级或自适应块大小。

**问：怎么验证不是“跑得更快但算错了”？** 四个预算的完整输出逐 token 一致；每轮检查计划、提交数和槽位回收；另有真实权重跨轮 logits 对照。性能结论和正确性结论分开记录。

## 证据

| 文件 | 内容 |
| --- | --- |
| [`results/2026-12-09/schedule-npu.json`](results/2026-12-09/schedule-npu.json) | 当前源码、3 次重复 × 4 个预算；逐轮计划、提交时间、每请求 ITL、输出、源码 SHA、配置 SHA |
| [`results/2026-12-05/schedule-cpu.json`](results/2026-12-05/schedule-cpu.json) | 无权重 CPU 小模型复现 |
| [`tests/test_benchmark_schedule.py`](../../../tests/test_benchmark_schedule.py) | 到达、混合轮次、比较与非法输入检查 |

## 下一步

等待请求的公平性已在 [第二阶段](FAIR_SCHEDULE.md) 和 [第二轮收尾](HARDENING.md) 中实现并补跑：提前准入、预算轮转、回填和 128 请求负结果都已记录。下一步可转入 PD 分离，但需要先把 prefill 块、首 token 和缓存状态的所有权协议固化。
