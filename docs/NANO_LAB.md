# nano-deepinfer 实验笔记

本项目从 [mini-deepinfer](https://github.com/AkiYangDev/mini-deepinfer/tree/f6d8acc) 的 `f6d8acc` 开始，沿一条请求学习 DeepInfer 的执行设计。上游已有调度器、分块 prefill、混合缓存和模型执行实现。原框架和教学实现的对应关系见 [源码映射](SOURCE_MAP.md)。

## 2026-12-05 · 单卡真实权重与常驻多轮对话

**改动。** 新增 [容器启动脚本](../scripts/run-local-npu.sh) 和 [终端聊天入口](../minideepinfer/chat.py)。镜像提供 PyTorch 与 Ascend 运行时，宿主机提供驱动和本地 Qwen3.5-0.8B 权重，容器以只读方式挂载代码和权重。一次启动加载一次 FP32 模型。每轮用聊天模板编码完整历史，由单请求 `BatchEngine` 按 16 token 预算分块处理输入，再逐 token 解码直到 EOS 或长度上限。

在仓库根目录运行。脚本默认映射物理设备 10，容器内使用 `npu:0`；设备被占用时用 `NPU_ID` 换成空闲编号，并用 `MODEL_DIR` 指向本地权重。这台机器上物理 0 和 11 先后出现过占用，实验最终使用 10。

```bash
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 bash scripts/run-local-npu.sh          # 单次英文算术题
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 bash scripts/run-local-npu.sh chat     # 连续提问
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 bash scripts/run-local-npu.sh \
  -m minideepinfer.verify_pipeline_text --model /model --device npu:0 --output /tmp/check.json
```

最后一条命令在终端打印验证摘要。JSON 位于临时容器中，随容器退出删除。

| 检查 | 实机观察 |
| --- | --- |
| 设备访问 | 独立容器访问物理 0 遇到 `Resource_Busy`；物理 11 验证成功后又被其他进程占用，最终改用物理 10。 |
| 真实文本生成 | `1 plus 1 equals 2.`，9 个输出 token，自然 EOS，回收 128/128 个 KV 槽位。 |
| 真实权重跨轮验证 | 51 次前向，logits 最大绝对误差 `5.14984130859375e-05`，`passed=True`。 |
| 多轮上下文 | 第一轮提供名字“小林”，第二轮追问时输出含“小林”；随后 `/reset` 清空历史。 |

**面试复盘：哪些状态能跨轮保留？** 模型参数和 runner 常驻设备，已完成的对话文本保存在 Python 列表。下一次提问会重新编码和 prefill 历史。这样能解释为什么第二轮记得用户说过什么，也能解释为什么长对话的下一轮仍需付出 prefill 成本。可沿 `chat.main → BatchEngine.submit → BatchEngine.run → ModelRunner.run_batch` 跟读。

## 2026-12-05 · Chunked Prefill 混合调度实验

**做了什么。** 上游 `BatchEngine` 已经能分块 prefill，并在同一批里混合 prefill/decode，所以没有重写调度器。新增 [`benchmark_schedule.py`](../minideepinfer/benchmark_schedule.py)，在两个同步 step 之间按逻辑轮次提交新请求，记录逐轮计划、提交时间、每请求 TTFT/ITL 和真正发生混合计算的轮次。负载是短请求 B 先进入 decode，长请求 A 在运行途中到达，C/D 更晚到达；比较 token 预算 8、16、32 和整段 prompt。

**复现。**

```bash
python -m minideepinfer.benchmark_schedule --device cpu --repeats 3 \
  --output outputs/schedule-cpu.json

MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=<空闲物理设备> \
bash scripts/run-local-npu.sh -m minideepinfer.benchmark_schedule \
  --model /model --device npu:0 --repeats 3 --output /outputs/schedule-npu.json
```

**结果（Qwen3.5-0.8B，FP32，单 Ascend，3 次中位数）。**

| 预算 | A TTFT | C TTFT | B 最大 ITL | 混合轮次 | 输出 token/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1382.8 ms | 1448.9 ms | 68.8 ms | 31 | 24.7 |
| 16 | 868.4 ms | 726.0 ms | 95.4 ms | 16 | 29.4 |
| 32 | 634.3 ms | 222.5 ms | 126.1 ms | 9 | 32.7 |
| 512 | 435.8 ms | 166.8 ms | 435.8 ms | 3 | 33.9 |

四个预算的 64 个输出 token 逐 token 一致，槽位全部归还。结论是明确的权衡：小预算让正在输出的 B 更平滑，但长 prompt 首 token 更晚、forward 更多、吞吐更低；大预算相反。C 的差异还暴露了 FIFO 队头阻塞：A 的未完成 prefill 会挡住后到的短请求。

**面试复盘。** 沿 `benchmark_schedule.drive → BatchEngine._schedule → planning.plan_step → ModelRunner.prepare_batch/_commit` 讲清“预算怎样变成每轮计划，计划怎样变成一次前向，结果何时提交”。准备回答：为什么先让 B 进入、为什么小预算吞吐更低、队头阻塞出现在哪、怎样验证不是“更快但算错”。完整解释、局限和追问见 [混合调度实验](MIXED_SCHEDULE.md)。

## 下一阶段的实验问题

1. **PD 分离**：用单卡结果对照双设备交接后的首步 logits，明确 K/V、卷积窗口、递推状态和待处理 token 的所有权。
2. **低比特 KV Cache**：对照 FP32 基线测量实际缓存字节数、logits 误差、生成质量与解码时延。
3. **MoE/EPLB**：从小型 MoE 开始，验证专家路由与聚合结果，再用偏斜负载测专家分布和尾延迟。

混合调度阶段留下的具体问题是等待请求的公平性：decode 优先只保护已经运行的请求，队头长 prompt 仍能挡住后来者。下一步先在同一基准上对照 prefill 公平切分或到达优先级，再进入 PD 分离。

后续每个阶段记录上游起点、设计选择、改动入口、复现命令、设备与负载、结果及局限，并保留一个能联系到源码的面试追问。
