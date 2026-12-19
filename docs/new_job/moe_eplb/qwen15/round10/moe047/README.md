# MOE-047 集中回读与连续切片

运行 ef5ab36，`bash docs/new_job/moe_eplb/qwen15/round09/run.sh -m benchmarks.qwen15_round10 moe047 v-vs`，另以 `vs` 采集时间线。s 对应 QWEN15_EP_SEGMENTS=1。两来源按 source × 60 + expert 进行稳定排序。每层回读一次 HCCL 变长边界矩阵，非空时回读一次分组键给 CPU bincount 和切片。空组、填充、来源隔离、逆排列及回传校验保留。额外内存是排列、连续行副本和拼接结果，逐次峰值见 summary.runs.peak。

在 v 上开启 s，校准 Prefill 吞吐比中位数 2.300，范围 2.215–2.306，Decode 1.894，范围 1.864–1.915，各胜 5/5。两个 Rank 四步窗口内 aten::nonzero 由 1490/1493 降到 0/0，aten::item 由 4048/3808 降至 971/723。这些是实际 API 调用计数，不能等同于硬件同步次数。mixed 轻量诊断 expert 从 519/603 ms 到 178/176 ms，候选包含分组键和边界生成。仍有 HCCL 长度回读、返回检查和每步交付同步。原始调用时长和样本见 vs.json 的 trace.us、sample。
