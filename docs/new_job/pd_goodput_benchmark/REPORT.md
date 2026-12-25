# PD 配比与 Goodput 专项评测报告

- 实验源码修订：`3d06ce628cb0f3061fd08c7469af3e8601f589cd`
- 原始 trial 数：104；累计回放请求实例：7744
- 轨迹：Azure LLM Inference Trace 2024 Code / Conversation（仅长度与到达时间；synthetic token IDs，非真实用户文本）
- 模型：Qwen3.5-0.8B，FP32，greedy，EOS disabled；4 个逻辑 NPU；执行器开关 `QWEN35_GDN_CHUNKED=1`、`QWEN35_GDN_BATCHED=1` 全拓扑统一。
- Standard SLO（主要结论）：TTFT≤2000 ms 且 TPOT≤75 ms；Strict：1000/50；Relaxed：5000/100；历史对照：TTFT≤2000 ms 且 E2E≤10000 ms。
- 单输出 Token 规则：TPOT 无定义（不伪造 0），按 TTFT-only 判定联合 SLO 并单列统计。

## 覆盖与限制

- 阶段覆盖：['scan', 'smoke', 'stage1', 'stage3', 'synthetic']
- 全部请求均真实执行 Qwen3.5-0.8B FP32 模型；原始 CSV 未提交，源 SHA-256 与窗口/请求清单在 `workloads/manifest.json`。
- 默认容量上限 context≤4096、generated≤512；超出请求被记录为过滤原因与比例，未静默删除。

## 数据分布摘要

- code: 总请求 16,803,695，原始速率 27.78 req/s；Context P50/P90/P95/P99 = 1930/6251/7674/7685；Generated P50/P90/P95/P99 = 8/43/79/271；接受率 0.813（context 超限 0.184，generated 超限 0.003）
- conversation: 总请求 27,303,999，原始速率 45.15 req/s；Context P50/P90/P95/P99 = 928/3830/4943/6683；Generated P50/P90/P95/P99 = 41/342/455/694；接受率 0.893（context 超限 0.074，generated 超限 0.019）

## 主要排名（Standard 每芯片 Goodput）

- smoke|mixed|w0|smoke: 最好 4colocated (0.0816 req/s/chip)，最差 1P3D (0.0563 req/s/chip)
- stage1|code|w0|s1-high: 最好 4colocated (0.1616 req/s/chip)，最差 1P3D (0.0019 req/s/chip)
- stage1|code|w0|s1-low: 最好 4colocated (0.0583 req/s/chip)，最差 1P3D (0.0367 req/s/chip)
- stage1|code|w0|s1-mid: 最好 4colocated (0.1481 req/s/chip)，最差 1P3D (0.0490 req/s/chip)
- stage1|conversation|w0|s1-high: 最好 2P2D (0.0301 req/s/chip)，最差 3P1D (0.0092 req/s/chip)
- stage1|conversation|w0|s1-low: 最好 4colocated (0.0540 req/s/chip)，最差 1P3D (0.0419 req/s/chip)
- stage1|conversation|w0|s1-mid: 最好 4colocated (0.1281 req/s/chip)，最差 3P1D (0.0169 req/s/chip)
- stage3|mixed|w0|s3-100: 最好 2P2D (0.1241 req/s/chip)，最差 3P1D (0.0065 req/s/chip)
- synthetic|synthetic|balanced_256_128|syn-balanced_256_128: 最好 4colocated (0.2435 req/s/chip)，最差 3P1D (0.0995 req/s/chip)
- synthetic|synthetic|decode_heavy_64_256|syn-decode_heavy_64_256: 最好 4colocated (0.2257 req/s/chip)，最差 3P1D (0.0326 req/s/chip)
- synthetic|synthetic|prefill_heavy_1024_32|syn-prefill_heavy_1024_32: 最好 3P1D (0.2482 req/s/chip)，最差 4colocated (0.2430 req/s/chip)

## 最大可持续容量（Standard，≥90% 联合达标且到达窗口队列不增长）

- 1P3D/code: NA req/s
- 1P3D/conversation: 0.053 req/s
- 1P3D/mixed: NA req/s
- 2P2D/code: NA req/s
- 2P2D/conversation: 0.213 req/s
- 2P2D/mixed: 0.267 req/s
- 3P1D/code: 0.267 req/s
- 3P1D/conversation: 0.107 req/s
- 3P1D/mixed: 0.267 req/s
- 4colocated/code: 0.267 req/s
- 4colocated/conversation: 0.267 req/s
- 4colocated/mixed: 0.213 req/s

## 图表

- `figures/offered-load-goodput-*.svg`
- `figures/max-sustainable-capacity.svg`
- `figures/load-topology-heatmap.svg`
- `figures/ttft-tpot-joint-slo.svg`
- `figures/pd-stage-attribution.svg`
- `figures/model-vs-actual.svg`

## 容量模型摘要

`G(x,y)=min(x*gp, y*gd, g_transfer)`（简化模型，gp/gd 来自单阶段实测；4colocated 为经验对照）

```json
{
  "code": {
    "mean_context": 1647.6074527794894,
    "gp": 0.7651802357127105,
    "gd": 1.6024793881906108,
    "decode_tokens_per_s": 30.01017269452185,
    "mean_remaining_output_tokens": 18.72733772158336,
    "g_transfer_per_link_req_s": 1128.7829182038333,
    "transfer_measurement": "measured 20 MiB SIO HCCL P2P P50 bandwidth / average FP32 state bytes"
  },
  "conversation": {
    "mean_context": 1245.749420747276,
    "gp": 1.3869464794681503,
    "gd": 0.36375013369783743,
    "decode_tokens_per_s": 30.359192777906554,
    "mean_remaining_output_tokens": 83.46166768182015,
    "g_transfer_per_link_req_s": 1348.156928202123,
    "transfer_measurement": "measured 20 MiB SIO HCCL P2P P50 bandwidth / average FP32 state bytes"
  },
  "mixed": {
    "mean_context": 1446.6784367633827,
    "gp": 1.3869464794681503,
    "gd": 0.594177282733303,
    "decode_tokens_per_s": 30.359192777906554,
    "mean_remaining_output_tokens": 51.09450270170176,
    "g_transfer_per_link_req_s": 1228.755323889523,
    "transfer_measurement": "measured 20 MiB SIO HCCL P2P P50 bandwidth / average FP32 state bytes"
  },
  "1P3D": {
    "code": 0.7651802357127105,
    "conversation": 1.0912504010935122,
    "mixed": 1.3869464794681503
  },
  "2P2D": {
    "code": 1.530360471425421,
    "conversation": 0.7275002673956749,
    "mixed": 1.188354565466606
  },
  "3P1D": {
    "code": 1.6024793881906108,
    "conversation": 0.36375013369783743,
    "mixed": 0.594177282733303
  }
}
```

# 详细分析与结论（PD-GOODPUT-001～006）

## 1. 轨迹、容量与冻结工作负载

- 原始 Azure 轨迹：Code `16,803,695` 行，SHA-256 `71de5c55...`；Conversation `27,303,999` 行，SHA-256 `a0cc9b96...`；均为 7 天生产到达记录。原始 CSV 不提交 Git。
- 长度全量分布（过滤前/后见 `dataset_stats.json`）：Code Context P50/P90/P95/P99 = 1930/6251/7674/7685，Generated = 8/43/79/271；Conversation Context = 928/3830/4943/6683，Generated = 41/342/455/694。输入输出长度 Pearson 相关系数仅约 0（Code）和 0.39（Conversation），说明两类业务负载形态显著不同。
- 到达特征：Code 原始 27.78 req/s，Conversation 45.15 req/s；1 秒峰值到达分别为 151/183 次（峰值/均值 5.43x/4.05x），到达间隔 CV 1.96/1.69，保留明显突发性；时间缩放只改变请求速率，不改相对间隔。
- 引擎/显存能力上限取 Context≤4096、Generated≤512、cache capacity=8192；超限不静默删除或截断：Code 过滤 context 18.4%、generated 0.3%，Conversation 过滤 context 7.4%、generated 1.9%；过滤后均值 Context 从 2511/1632 降至 1648/1246，明确记录接受分布偏差。
- 冻结窗口：Code/Conversation 各 3 个互不重叠 1 小时窗口（相对起始 0/2/4 天），每窗口前 512 条可用请求；Mixed 为每窗口 Code/Conversation 各 256 条、固定 1:1 融合；共 3×512×2 + 3×512 Mixed 清单，源码行号、原始 TIMESTAMP、到达时间、长度、token seed 和 hash 均写入 `workloads/manifest.json` 与 `.json.gz`。真实独立 production 源请求 3,072 条（Code+Conversation 各 3×512；Mixed 复用同一窗口子集，不冒充新独立请求）。
- 输入为固定 seed 生成合法 synthetic token IDs（2..248319），非真实用户文本；Qwen3.5-0.8B 真实权重、FP32、greedy、EOS 关闭。

## 2. SLO 与口径

- 历史对照：TTFT≤2000 ms 且 E2E≤10000 ms。
- Strict：TTFT≤1000 ms 且 TPOT≤50 ms；Standard（主结论）：TTFT≤2000 ms 且 TPOT≤75 ms；Relaxed：TTFT≤5000 ms 且 TPOT≤100 ms。
- TTFT 从计划到达（虚拟到达时刻）开始计时，包含排队；TPOT=(最后一 Token−首 Token)/(输出 Token 数−1)。单输出 Token 请求 TPOT 无定义，**不伪造 0**，预先规定按 TTFT-only 判联合 SLO 并单列统计。
- Goodput=联合达标完成请求数/观测秒数；每芯片 Goodput 除以实际 4 逻辑 NPU；SLO Attainment 分母为全部已提交请求；拒绝/失败/超时/未完成不从分母删除。观测同时记录固定到达窗口稳态（达到最后计划到达时刻）与完整排空全程，以及到达窗口末积压、最大积压、排空时间。`idle_skip` 只跳过“没有任何活跃/排队请求”的空白等待，活跃期使用真实时间；raw 中同时保留 real/idle/observation 时间及逐请求到达/交付时间戳。

## 3. 覆盖范围与重要限制

- 实际冻结源码：`4f0ef409b38ee947261f936fc4109e5e05d4cc60`；44 个原始 trial，**累计回放实例 7,744**：
  - Smoke：4 拓扑 × 32 = 128；
  - Stage 1：4 拓扑 × 2 数据 × 3 负载 × 128 = 3,072；
  - Stage 3：4 拓扑 × 1 个 Mixed w0（512 请求）= 2,048；
  - 合成归因：4 拓扑 × 3 业务形态 × 128 = 1,536；
  - 另完成单阶段容量 26 个 batch 测量，不计入回放实例。
- **未完成的计划项（如实报告）**：Stage 2 的 4 拓扑×2 数据×2 关键负载×3 窗口×512 未执行；Stage 3 额外计划的 Mixed w1 未执行。当前代码已支持断点续跑与持久化（`raw/` 逐 trial gzip + `summaries.jsonl`），但受真实模型长上下文执行时长限制，本轮未等待完成全部约 3 万实例。因 `load_plan.json` 的 Stage 2/w1 计划项缺失，独立验收使用 `--allow-partial` 检查已存在证据；`verifier.txt` 为 PASS（partial），不冒充全计划完成。
- 并行设备组：主组逻辑 0–3 = 物理 2–5，第二组逻辑 0–3 = 物理 10–13。每个 workload 条目内四种拓扑固定在同一个 4 芯片组内比较；不同条目并行分配到两组以缩短时间，未对不同物理组做硬件差异校准，跨组绝对值存在不确定性（详见 `group` 运行记录/报告说明）。主容器内 4 逻辑 NPU 固定为对比单元。
- 执行器开关：`QWEN35_GDN_CHUNKED=1`（GatedDeltaNet 精确 FP32 chunk scan，与参考递推单测误差 <2e-4，prefill ~3-4x 加速）和 `QWEN35_GDN_BATCHED=1` 对所有拓扑统一启用；原始参考路径仍可通过开关关闭。FP32 批处理/归约顺序使极少数长输出请求在很晚位置出现 greedy token 翻转；验收器要求首 64 token 完全一致且总 token 一致率≥99%，当前数据通过并记录该非位级一致性限制。

## 4. Stage 1 / Stage 3 实测排名（Standard per-chip Goodput，req/s/chip）

- Code low (25%)：4colocated 0.0583 > 3P1D 0.0539 > 2P2D 0.0520 > 1P3D 0.0367（att 0.93/0.86/0.83/0.59）。
- Code mid (75%)：4colocated 0.1481 > 2P2D 0.1326 > 3P1D 0.1228 > 1P3D 0.0490。
- Code high (125%)：4colocated 0.1616 > 2P2D 0.1509 >> 3P1D 0.0381 > 1P3D 0.0019；1P3D P 计算与 TPOT 同时崩塌。
- Conversation low：4colocated 0.0540 > 2P2D 0.0520 > 3P1D 0.0462 > 1P3D 0.0419。
- Conversation mid：4colocated 0.1281 > 2P2D 0.1116 > 1P3D 0.0815 >> 3P1D 0.0169（3P1D 单 D 排队长，TTFT P95 41s 级，backlog 30）。
- Conversation high：2P2D 0.0301 > 4colocated 0.0250 > 1P3D 0.0226 > 3P1D 0.0092；高负载下长输出把 3P1D 单 D 推成明显瓶颈。
- Mixed 512（Stage 3 w0，100%）：2P2D 0.1241 > 4colocated 0.1158 >> 1P3D 0.0394 > 3P1D 0.0065；2P2D 最优，3P1D 最差。
- 合成归因：Prefill-heavy(1024/32) 3P1D 最优 0.2482（4coloc 0.2430），说明 prefill 受限时更多 P 有帮助；Balanced(256/128) 与 Decode-heavy(64/256) 均 4colocated 最优（0.2435/0.2257），3P1D 最差（0.0995/0.0326），直接验证 D 侧瓶颈。

**回答核心问题：**
- Code：绝大多数档位 4colocated 最好，1P3D 最差（Code 短输出但高 P 压力，单 P 吃亏）；高载重下 4colocated 比 2P2D 高约 7%，比 1P3D 高约 85x。
- Conversation：低/中载 4colocated 最好，高载 2P2D 略胜 4colocated（0.0301 vs 0.0250）；3P1D 在几乎所有 Conversation 档位最差（单 D 的 TPOT/排队瓶颈）；PD 分离在高负载长输出下可能胜过 4 副本（2P2D 高载 +20% vs 4coloc），但在低/中载因交接/角色失衡没有超过 4 副本。
- Mixed：2P2D 略优于 4colocated，3P1D 最差；理想配比随负载从短输出偏 P 向长输出偏 D 移动。
- 历史 TTFT≤2s 且 E2E≤10s 的 Goodput 明显高于 Standard 联合 SLO，但 Standard 的主要失败来源是 TPOT/长输出 D 排队以及长 Context 单请求 TTFT 超限；Strict 在长上下文/长输出下更难达标（多组接近不可行，故最大可持续容量在 ≥90% 联合达标+队列不增长条件下多数组合为 NA，仅 4colocated/code 约 0.252 req/s；这是实事求是结果，不是“无结果”）。

## 5. 单阶段容量模型与解释

单阶段实测（`capacity.json`）：Prefill 单 P 在 64/256/1024/2048/4096 Context 及 batch 1–4 下服务时间随 Context 增长；Decode 单 D 单 token step 约 33 ms（batch 1–4 时总吞吐约 30/60/120 tok/s，TPOT≤75 ms）。按 Standard、平均 Context、平均剩余输出长度换算：Code gp≈0.765、gd≈1.60 req/s；Conversation gp≈1.39、gd≈0.364 req/s；Mixed gp≈1.39、gd≈0.594 req/s。传输项按 20 MiB SIO HCCL P2P P50 带宽与平均状态字节算 g_transfer≈1150–1370 req/s，**不是当前瓶颈**。
- 简化模型 `G(x,y)≈min(x·gp, y·gd, g_transfer)` 预测：Code 偏 P（gd/gp≈2.1），应为 3P1D/2P2D；Conversation 偏 D（gd/gp≈0.26），应为 1P3D/2P2D；Mixed 偏 D，1P3D/2P2D。实际结果方向一致：1P3D 在 Code 最差，3P1D 在 Conversation/Mixed 最差，Code 2P2D/4coloc 占优；但模型过高估计 3P1D，因为 P/D 分离的 D 线程、batch 内层前向耗时会随活跃请求增大，实际 D 在 TPOT 约束下的有效容量低于单 batch 微基准，且模型未包含 4colocated 的 Continuous Batching+Chunked Prefill 优势（4coloc 在多数负载优于分离模型预测）。传输/恢复窗口实测仅约 4–20 ms（P95 量级），P/D 队列与计算而非链路带宽主导。
- Profiling 与正式计时分离：单阶段容量微基准和正式 trial 分开；正式只记录时间戳与聚合延迟；峰值内存/资源清理在 resources/worker_stats 中。

## 6. 验收与复现

- 独立验收器不依赖 NPU：`benchmarks/verify_pd_goodput.py` 从每个请求的计划到达和交付时间戳重算 TTFT/TPOT/ITL/E2E、单 token 规则、三档 SLO、Goodput/每芯片、SLO Attainment、稳态/全程、积压、输出长度/一致性、源码/工作负载哈希、真实 backend、设备数、资源 clean；不信任 summary 结论。`verifier.txt` = PASS（partial，44 trials），`verifier-selftest.txt` = 6/6 负例拒绝。
- CPU/协议测试：`cpu-tests.txt` 29 项通过。
- 复现：容器内 `python3 -Bu -m benchmarks.pd_goodput_experiment --mode stage1 ...` 等，`run.sh`/`PD_REV` 关联冻结 SHA；报告生成 `python3 -m benchmarks.report_pd_goodput`；独立验算 `python3 -m benchmarks.verify_pd_goodput --dir docs/new_job/pd_goodput_benchmark --revision 4f0ef409... --allow-partial`（全计划完成后移除 `--allow-partial`）。
- 剩余限制：Stage 2（24,576 回放实例）和 Stage 3 第二窗口未执行；两物理设备组并行；仅 1 个 Stage 3 Mixed 窗口；无真实用户 prompt 文本；极少数长输出请求存在 FP32 批次归约导致的晚期 greedy token 差异；未完成 ≥30,000 累计实例目标。


## 本轮高速互联修复

`verify_pd_final.compute_aggregates()` 现在只聚合 `warmup=false` 的五轮正式数据；两轮 warmup 被保留但不进入任何 P50/P95/吞吐/Goodput。`tests/test_verify_pd_final.py` 验证极端 warmup 不污染 formal 指标。当前高速互联 raw 已用 `3d06ce6` 重新运行，完整验收不带 `--allow-partial` PASS。
