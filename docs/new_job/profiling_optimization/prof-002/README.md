# PROF-002 单设备性能基线

状态：准备完成，实机阻塞。

本 worktree：`feat/prof-002`，基线 `b7b2d6d`。新增 [prof_baseline.py](../../../benchmarks/prof_baseline.py)，覆盖：

- 单请求 Prefill：32/128/256 token，输出 1；
- 单请求 Decode：128 token 输入、65 token 输出，首 token 后 64 个 ITL；
- 同步批 Decode：输入 64、输出 65、并发 1/2/3；
- 每组 3 次交替运行，记录 TTFT、TPOT、ITL p95、E2E、吞吐、峰值 allocated bytes 和源码 SHA。

复现命令（模型准备后，在 C 独立容器中执行）：

```bash
python3 -B -m benchmarks.prof_baseline \
  --model /model --device npu:0 --repeats 3 \
  --output /outputs/prof-002.json
```

当前无法运行：共享模型 `/home/daizijian/shener/shared_models/Qwen3.5-0.8B` 尚不存在，因此按协作规范没有创建容器、没有复制模型、没有占用 `/dev/davinci6`。
