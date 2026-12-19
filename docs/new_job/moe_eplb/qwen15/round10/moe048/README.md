# MOE-048 真实 BF16 分组投影

环境 Ascend910_9382，CANN 9.0.0，torch_npu 2.10.0。[官方接口](https://github.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_grouped_matmul.md) 和本机 schema 见 operators.json。非量化 ND 输入，`group_type=-1, split_item=0`，每个来源和专家独立一个二维张量，使用原权重的转置视图，三次 npu_grouped_matmul 对应 gate、up、down。没有持久权重副本。空组省略，整层为空时直接返回。单组超过 64 行、组数在 8–128 之外或设备类型不适用时保留逐专家计算，计入 fallback_shape_or_device。g 自动使用连续分组，默认关闭。

运行 `bash docs/new_job/moe_eplb/qwen15/round09/run.sh -m benchmarks.qwen15_gmm`。真实校准输入捕获第 0 层专家，极端倾斜用同一真实张量重复取行。真实 30 组设备事件间隔中位数 1.909 → 1.421 ms，8 个单行组 0.572 → 0.484 ms，四个非空小组 0.320 → 0.321 ms。正常组四个节点误差均为零。256 行倾斜组 gate/up 最大差 0.001953125，故排除大组。融合 npu_swiglu 在全部用例产生舍入差，最大 0.0625，保留原始激活顺序。误差数组依次为最大差、RMS、首差扁平下标、原容差结果。设备事件间隔含提交间隙。

整模版本 ea960bc。`bash docs/new_job/moe_eplb/qwen15/round09/run.sh -m benchmarks.qwen15_round10 moe048 verify_vsg_fixed`，另以 `vs-vsg` 和 `vsg` 进行交替实测和独立采集。固定分片两个 Rank 新旧 64 条逐层摘要和自由生成匹配。校准 Prefill / Decode 吞吐增量中位数 3.14% / 4.64%，各 5/5。第 0 对两卡合计调用 165 / 1953 次，Prefill 峰值无增量，Decode 增加 93184 / 91136 字节。mixed 轻量 expert 178/176 → 147/141 ms。
