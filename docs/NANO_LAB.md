# nano-deepinfer 实验笔记

本项目从 [mini-deepinfer](https://github.com/AkiYangDev/mini-deepinfer/tree/f6d8acc) 的 `f6d8acc` 开始，沿一条请求学习 DeepInfer 的执行设计。上游已有调度器、分块 prefill、混合缓存和模型执行实现。原框架和教学实现的对应关系见 [源码映射](SOURCE_MAP.md)。

## 2026-12-05 · 单卡真实权重与常驻多轮对话

**改动。** 新增 [容器启动脚本](../scripts/run-local-npu.sh) 和 [终端聊天入口](../minideepinfer/chat.py)。镜像提供 PyTorch 与 Ascend 运行时，宿主机提供驱动和本地 Qwen3.5-0.8B 权重，容器以只读方式挂载代码和权重。一次启动加载一次 FP32 模型。每轮用聊天模板编码完整历史，由单请求 `BatchEngine` 按 16 token 预算分块处理输入，再逐 token 解码直到 EOS 或长度上限。

在仓库根目录运行。脚本默认选择本机物理设备 11，容器内使用 `npu:0`。其他机器可设置 `NPU_ID`、`MODEL_DIR` 和 `NPU_IMAGE`。

```bash
bash scripts/run-local-npu.sh                 # 单次英文算术题
bash scripts/run-local-npu.sh chat            # 连续提问，/reset 清历史，/exit 退出
bash scripts/run-local-npu.sh -m minideepinfer.verify_pipeline_text \
  --model /model --device npu:0 --output /tmp/check.json
```

最后一条命令在终端打印验证摘要。JSON 位于临时容器中，随容器退出删除。

| 检查 | 实机观察 |
| --- | --- |
| 设备访问 | 独立容器访问物理 0 遇到 `Resource_Busy`，相同参数映射物理 11 后张量计算成功。 |
| 真实文本生成 | `1 plus 1 equals 2.`，9 个输出 token，自然 EOS，回收 128/128 个 KV 槽位。 |
| 真实权重跨轮验证 | 51 次前向，logits 最大绝对误差 `5.14984130859375e-05`，`passed=True`。 |
| 多轮上下文 | 第一轮提供名字“小林”，第二轮追问时输出含“小林”；随后 `/reset` 清空历史。 |

**面试复盘：哪些状态能跨轮保留？** 模型参数和 runner 常驻设备，已完成的对话文本保存在 Python 列表。下一次提问会重新编码和 prefill 历史。这样能解释为什么第二轮记得用户说过什么，也能解释为什么长对话的下一轮仍需付出 prefill 成本。可沿 `chat.main → BatchEngine.submit → BatchEngine.run → ModelRunner.run_batch` 跟读。

## 下一阶段的实验问题

1. **Chunked Prefill 混合调度**：按固定时刻提交长短请求，记录每轮 prefill/decode token、首 token 延迟、输出 token 间隔和槽位回收。
2. **PD 分离**：用单卡结果对照双设备交接后的首步 logits，明确 K/V、卷积窗口、递推状态和待处理 token 的所有权。
3. **低比特 KV Cache**：对照 FP32 基线测量实际缓存字节数、logits 误差、生成质量与解码时延。
4. **MoE/EPLB**：从小型 MoE 开始，验证专家路由与聚合结果，再用偏斜负载测专家分布和尾延迟。

后续每个阶段记录上游起点、设计选择、改动入口、复现命令、设备与负载、结果及局限，并保留一个能联系到源码的面试追问。
