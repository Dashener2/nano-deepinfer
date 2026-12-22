# BENCH-002H 本地 CPU 回归

WSL Ubuntu，Python 3.11.15，PyTorch 2.5.1+cu121 走 CPU，Transformers 5.12.1，OMP_NUM_THREADS=1。两个版本使用同一个隔离环境和可读取历史对象的 Git 检出。日志对主目录路径做了脱敏，去除行尾空白，保留测试名称和异常。

|检出|命令|退出码|结果|
|---|---|---|---|
|[e8ee8ff](base.txt)|`python -B -m unittest discover -s tests -v`|1|402 项，1 error，2 skipped|
|[bec3a89](bec3a89.txt)|同上，干净检出|0|410 项，零 failure、零 error，2 skipped|
|[bec3a89](bec3a89-drain.txt)|`python -B docs/GPT_suggestions/01_chunked_prefill/check_002g_drain.py`|0|4/4|

两个可选跳过项为 LongBench 外部输入以及要求两张 NPU 和 PD_MODEL 的进程测试。在上述环境中 Qwen3.5 和 Profiler 的历史错误均未复现。旧版的 Gloo 后台线程无法写入 inference tensor，候选版让 CPU all_gather 使用普通接收张量，保留原有双进程数值断言。

Windows PyTorch 2.10.0+cpu 的进程生命周期测试修复后通过。该构建无法创建 Gloo 设备，完整验收以表中 Linux 双进程实跑为准。Windows 另用微型 Qwen3.5 运行混合、压力与墙钟的若干配置，检查输出和路径，未用作性能依据。

本轮模拟时钟覆盖 198 条记录的完整协议和破坏性副本测试。真实小模型检查各层递推状态、logits、独立贪心生成和释放。候选版 benchmarks 与 minideepinfer 下 Python 源文件的规范化摘要为 `0cea5650c349fce46d7c8864fa9ced8bcf0557cd45204d903831d28ca3ad444a`，在 Windows 与 Linux 检出一致。正式性能需以服务器原始记录为准。
