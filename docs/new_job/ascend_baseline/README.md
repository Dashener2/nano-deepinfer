# 单卡真实权重与常驻多轮对话

[返回实验目录](../README.md) · [下一项：混合调度](../chunked_prefill/README.md) · [源码映射](../../SOURCE_MAP.md)

记录提交：`d134fd7`。目标是先把真实 Qwen3.5 权重在 Ascend 容器里跑通，并让模型加载一次后可以连续提问，为后面的调度实验提供稳定入口。

## 做了什么

新增 [容器启动脚本](../../../scripts/run-local-npu.sh) 和 [终端聊天入口](../../../minideepinfer/chat.py)。镜像提供 PyTorch 与 Ascend 运行时，宿主机提供驱动和本地 Qwen3.5-0.8B 权重，容器以只读方式挂载代码和权重。一次启动加载一次 FP32 模型。每轮用聊天模板编码完整历史，由单请求 `BatchEngine` 按 16 token 预算分块处理输入，再逐 token 解码直到 EOS 或长度上限。

在仓库根目录运行。脚本默认映射物理设备 10，容器内使用 `npu:0`；设备被占用时用 `NPU_ID` 换成空闲编号，并用 `MODEL_DIR` 指向本地权重。这台机器上物理 0 和 11 先后出现过占用，实验最终使用 10。

```bash
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 bash scripts/run-local-npu.sh          # 单次英文算术题
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 bash scripts/run-local-npu.sh chat     # 连续提问
MODEL_DIR=/path/to/Qwen3.5-0.8B NPU_ID=10 bash scripts/run-local-npu.sh \
  -m minideepinfer.verify_pipeline_text --model /model --device npu:0 --output /tmp/check.json
```

聊天中 `/reset` 清空历史，`/exit` 退出。最后一条验证命令在终端打印摘要；JSON 位于临时容器中，随容器退出删除。

## 实机结果

| 检查 | 观察 |
| --- | --- |
| 设备访问 | 独立容器访问物理 0 遇到 `Resource_Busy`；物理 11 验证成功后又被其他进程占用，最终改用物理 10。 |
| 真实文本生成 | `1 plus 1 equals 2.`，9 个输出 token，自然 EOS，回收 128/128 个 KV 槽位。 |
| 真实权重跨轮验证 | 51 次前向，logits 最大绝对误差 `5.14984130859375e-05`，`passed=True`。 |
| 多轮上下文 | 第一轮提供名字“小林”，第二轮追问时输出含“小林”；随后 `/reset` 清空历史。 |

## 面试复盘：哪些状态能跨轮保留

模型参数和 runner 常驻设备，已完成的对话文本保存在 Python 列表。下一次提问会重新编码和 prefill 历史。这样能解释为什么第二轮记得用户说过什么，也能解释为什么长对话的下一轮仍需付出 prefill 成本。

可沿 `chat.main → BatchEngine.submit → BatchEngine.run → ModelRunner.run_batch` 跟读：

- `chat.main` 负责读入文本、拼聊天历史、编码和打印；
- `BatchEngine.submit` 管请求、KV 槽位和输出上限；
- `BatchEngine.run → step` 每轮调度并提交 token；
- `ModelRunner.run_batch` 把一批请求打包成一次前向。

## 局限

单设备、FP32 eager、短上下文、greedy；聊天入口一次只处理一个请求，不是并发服务；没有 HTTP 或性能结论。下一项工作把入口扩展成可重复的到达负载，测量混合调度代价，见 [Chunked Prefill 混合调度](../chunked_prefill/README.md)。
