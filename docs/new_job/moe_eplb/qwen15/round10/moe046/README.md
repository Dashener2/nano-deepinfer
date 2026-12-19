# MOE-046 设备路由

基线模型为 4e10bfe，运行入口初版的哈希见 baseline.json。候选 8ba1455。宿主机仓库根执行 `bash docs/new_job/moe_eplb/qwen15/round09/run.sh -m benchmarks.qwen15_round10 moe046 audit`，末参依次可用 baseline、audit、base-v、v。v 对应 QWEN15_EP_VECTOR=1。默认关闭。固定分片、本地优先查表，轮转按来源、层和副本专家使用前缀和，按目的 Rank 和原槽位构造无并列键。每层仍需一次读取发送计数。原逆向 index_copy_ 与全部校验保留。

真实校准集双 Rank 共核对 37440 个槽位，三策略的归属、计数、顺序、游标和预测一致。校准 Prefill 与 Decode 各预热两对、交替五对，B/A 吞吐中位数 1.157 和 1.152，各胜五对。base-v.json 含逐次时钟、峰值、实际 vector 命中和分层调用。诊断 mixed 的两 Rank pack 由 88.38/73.38 ms 到 19.20/21.23 ms，router 由 7.53/6.93 到 6.65/7.60 ms。初版 pack 未含目标选择，候选包含，端到端采用共同边界。mixed 加 empty 共四步，aten::item 从 4144/3904 到 4048/3808，aten::nonzero 仍为 1490/1493。Profiler 在 RECORD 停止时给出可能不完整的提示，两个 Rank 均导出含设备事件的 trace。light 是插入同步的主机耗时。阶段数组为层内调用计数、层号、阶段、起始 ns、耗时 ns，计数在 dispatch 前自增。
