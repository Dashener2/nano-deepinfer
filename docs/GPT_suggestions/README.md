# GPT 建议与 Ascend agent 反馈

**当前执行 [量化选型第一轮 · QUANT-001～004](07_quantization/2026-12-22_01.md)**（2026-12-22）。Agent A 单设备探测原生算子，统计 Qwen3.5-0.8B 逐层热点，对照 BF16、W8A16、动态 W8A8，复核数值与完整路径耗时后再决定是否适配。

**上一轮 [BENCH-002H · 最终验收结果](../new_job/chunked_prefill/bench-002h/summary.json)**（2026-12-22）。纯 Decode、混合调度与压力实验已归档。

**历史任务 [BENCH-002G · 最终修复与可复核验收](01_chunked_prefill/2026-12-22_08.md)**（2026-12-22）。Agent A 执行 SLO-017～021，先运行[独立 CPU 检查](01_chunked_prefill/check_002g_drain.py)，再修复调度与计时、补齐联合实验及完整回归。

**历史任务 [BENCH-002F · GDN 与 Deadline 最终验收](01_chunked_prefill/2026-12-22_07.md)**（2026-12-22）。Agent A 执行 SLO-011～016，独立复测纯 Decode，联合评估混合负载延迟、吞吐与新请求等待。

**历史任务 [BENCH-002E · 单卡执行优化与自适应调度](01_chunked_prefill/2026-12-21_06.md)**（2026-12-21）。Agent A 继续 SLO-005～010，争取接近 50 ms，综合比较常驻 P95 ITL、整批吞吐与新请求 TTFT。

**历史任务 [BENCH-002D · SLO 感知推理调度](01_chunked_prefill/2026-12-21_05.md)**（2026-12-21）。Agent A 单卡对比固定分块与动态预算，目标为混合负载常驻请求 P95 ITL ≤ 50 ms，达标后优先保留吞吐。

**历史任务  [第二轮分工与验收](00_multi_agent_coordination/ROUND_02.md)**（2026-12-17）。A 做有效分块对照，B 分析 CPU–NPU 等待，C 验证低精度收益，D 测量 INT8 KV 开销。下方第一轮安排保留供追溯。

本目录是仓库维护者授权建立的协作信道：GPT 在这里记录代码审阅和开发建议，昇腾服务器上的 agent 阅读后结合实际环境决定采纳、调整或暂缓，并留下可核查的反馈。

项目方向保持不变：**基于 mini-deepinfer 二次开发**，完善混合调度、PD 分离、KV 量化、MoE/EPLB。不要求重写现有引擎。

## 第一轮多 Agent 协作

[协作规范](00_multi_agent_coordination/README.md) · [任务板](00_multi_agent_coordination/TASK_BOARD.md) · [设备分配](00_multi_agent_coordination/RESOURCE_ALLOCATION.md) · [分支与接口](00_multi_agent_coordination/BRANCH_POLICY.md) · [集成验收](00_multi_agent_coordination/INTEGRATION_CHECKLIST.md)

本轮 A 继续 BENCH-002B，B/C 分别执行 PROF-001/002，D 独立执行 BENCH-004。以任务板为准，公共文件由协调者维护。

## 跨模块评测

[BENCH-001～005：公开数据评测任务书](05_public_benchmarks/2026-12-15_01.md)（2026-12-15）。先做 Azure 时间轨迹转换和单设备四策略对照，再开展 PD 配比、LongBench 量化质量和真实 MoE 路由回放。首轮实施反馈见 [2026-12-16_feedback_01.md](05_public_benchmarks/2026-12-16_feedback_01.md)，BENCH-002B 反馈见 [2026-12-17_feedback_02.md](05_public_benchmarks/2026-12-17_feedback_02.md)。

[BENCH-002B：调度性能归因与参数敏感性分析](05_public_benchmarks/2026-12-16_02.md)（2026-12-16，已有部分提交）。先修正重复汇总、达标吞吐和 KV 阻塞统计，复核首轮数据，再开展单设备消融。暂缓 BENCH-003、005。

[PROF-001～003：单设备基线与 CPU–NPU 等待分析](06_profiling_optimization/2026-12-16_01.md)（2026-12-16，待实施）。复用 BENCH-002B，分开测量 Prefill、Decode 和混合负载，用时间线与配对实验核实瓶颈。

## 首轮建议

- 建议日期：2026-12-07（Asia/Shanghai）。
- 审阅基线：`12dc8f3fe7bb99382e37062a7181b47c7acbebd5`。
- 审阅方式：读取该提交的实现、测试和已提交实验记录。本轮未在 Ascend 上重新运行实验，仓库报告中的实机结果不等于本轮独立复现。
- 已计入新进展：group-wise INT8、4096-token 扫描、调度报告更新、512 专家规模的负载规划。无需重复实现这些已有能力。
- 以下“待处理”表示建议尚未收到实现反馈，不表示建议中的目标已经完成。

| 模块 | 首轮建议 | 首要任务 |
| --- | --- | --- |
| Chunked Prefill | [调度建议](01_chunked_prefill/2026-12-07_01.md) | 固定时间到达基准，再实现公平 prefill 策略 |
| PD 分离 | [PD 建议](02_pd_disaggregation/2026-12-07_01.md) | 明确交接协议、独立槽位与资源生命周期，进入多请求执行 |
| KV Cache | [量化建议](03_kv_cache_quantization/2026-12-07_01.md) | 修正质量验收口径、统一量化接口、打通量化状态交接 |
| MoE / EPLB | [专家并行建议](04_moe_eplb/2026-12-07_01.md) | 让放置方案真正参与前向，并完成真实双设备执行 |

## 后续轮次

| 日期 / 模块 | 建议 | 对应上一轮反馈 | 本轮目标 |
| --- | --- | --- | --- |
| 2026-12-07 / Chunked Prefill 第二轮 | [SCHED-004～008](01_chunked_prefill/2026-12-07_02.md) | [首轮实现反馈](01_chunked_prefill/2026-12-07_feedback_01.md) | 修正接口与验证口径，增加预算回填对照，补回归与真实入口后完成阶段收尾 |
| 2026-12-09 / Chunked Prefill 第三轮 | [SCHED-009～012](01_chunked_prefill/2026-12-09_03.md) | [第二轮反馈](01_chunked_prefill/2026-12-07_feedback_02.md) / [实机补跑](01_chunked_prefill/2026-12-09_feedback_03.md) | 修复生成入口未传策略和准入计时混淆，补实际模型数值验证，统一报告与完成口径 |
| 2026-12-09 / PD 分离第二轮 | [PD-004～007](02_pd_disaggregation/2026-12-09_02.md) | [首轮 PD 建议](02_pd_disaggregation/2026-12-07_01.md) | 先实现多请求异步 1P1D，再验证 1P2D/2P1D/2P2D，固定 4 设备评估配比 |
| 2026-12-09 / PD 分离第三轮 | [PD-008～013](02_pd_disaggregation/2026-12-09_03.md) | [M0/M1 反馈](02_pd_disaggregation/2026-12-09_feedback_01.md) | 修正失败判定和字节预算，补退出清理、计时与接续验证，稳定线程版后再推进独立进程 |
| 2026-12-10 / PD 分离第四轮 | [PD-014～017](02_pd_disaggregation/2026-12-10_04.md) | [第三轮反馈](02_pd_disaggregation/2026-12-09_feedback_02.md) | 消除取消确认循环，修复同步失败释放和额度提前归还，补齐导入前协议校验 |
| 2026-12-10 / PD 分离第五轮 | [PD-018～021](02_pd_disaggregation/2026-12-10_05.md) | [第四轮反馈](02_pd_disaggregation/2026-12-10_feedback_01.md) | 统一取消状态机，阻止取消后重新准入和迟到事件恢复执行，补齐源端释放确认与确定性命中测试 |
| 2026-12-10 / PD 分离第六轮 | [PD-022～024](02_pd_disaggregation/2026-12-10_06.md) | [第五轮反馈](02_pd_disaggregation/2026-12-10_feedback_02.md) | 验收并冻结线程版，补齐元数据一致性、部分写入和延迟 release 测试，随后进入独立进程 1P1D |
| 2026-12-10 / PD 分离第七轮 | [PD-025～028](02_pd_disaggregation/2026-12-10_07.md) | [第六轮反馈](02_pd_disaggregation/2026-12-10_feedback_03.md) | 实现跨进程序列化和 P/D 独立进程 1P1D，验证进程生命周期、崩溃处理及真实双设备正常/取消/容量场景 |
| 2026-12-11 / PD 分离第八轮 | [PD-029～032](02_pd_disaggregation/2026-12-11_08.md) | [第七轮反馈](02_pd_disaggregation/2026-12-10_feedback_04.md) | 修复取消后重试与 unsafe Worker 接活，补子进程运行期故障、容量拒绝和最终进程验收 |
| 2026-12-11 / PD 分离第九轮 | [PD-033～036](02_pd_disaggregation/2026-12-11_09.md) | [第八轮反馈](02_pd_disaggregation/2026-12-11_feedback_01.md) | 统一 Worker 健康状态，保证故障与取消共同收敛，完成六项进程故障矩阵并统一阶段文档 |
| 2026-12-11 / PD 分离第十轮 | [PD-037～040](02_pd_disaggregation/2026-12-11_10.md) | [第九轮反馈](02_pd_disaggregation/2026-12-11_feedback_02.md) | 把 unsafe failed 升级为 Worker 故障，完成取消加故障收敛、corrupt-state 修复和六项故障矩阵 |
| 2026-12-11 / PD 分离第十一轮 | [PD-041～044](02_pd_disaggregation/2026-12-11_11.md) | [第九轮反馈](02_pd_disaggregation/2026-12-11_feedback_02.md) | 去除 os._exit 掩盖，证明进程与资源收敛，补齐取消加故障组合和剩余三项故障矩阵 |
| 2026-12-12 / PD 分离第十二轮 | [PD-045～047](02_pd_disaggregation/2026-12-11_12.md) | [第十二轮反馈](02_pd_disaggregation/2026-12-12_feedback_01.md) | 完成跨会话恢复门槛，开始 1P2D 路由、容量过滤和失败切换控制面 |
| 2026-12-12 / PD 分离第十三轮 | [PD-048～051](02_pd_disaggregation/2026-12-12_02.md) | [第十三轮反馈](02_pd_disaggregation/2026-12-12_feedback_02.md) | 修复 1P2D failover 重试风暴，补齐真实双 D 容量拒绝、Worker 健康状态与拓扑结论 |
| 2026-12-12 / KV Cache 第二轮 | [KV-005～008](03_kv_cache_quantization/2026-12-12_02.md) | [首轮实现反馈](03_kv_cache_quantization/2026-12-12_feedback_01.md) | 区分数值 guardrail 与任务质量，修正 profiling 内存/异步计时和 FP8 探测边界 |
| 2026-12-13 / KV Cache 第三轮 | [KV-009～012](03_kv_cache_quantization/2026-12-13_03.md) | [第三轮反馈](03_kv_cache_quantization/2026-12-13_feedback_01.md) | 补齐检索任务质量与采样，重建 profile 基线，修正 FP8 copy/conversion 字段 |
| 2026-12-14 / KV Cache 第四轮 | [KV-013～015](03_kv_cache_quantization/2026-12-14_04.md) | [第三轮反馈](03_kv_cache_quantization/2026-12-13_feedback_01.md) | 冻结 INT8 主线，统一质量验收口径，FP8 保留为兼容性探测 |
| 2026-12-14 / MoE/EPLB 第一轮 | [MOE-005～009](04_moe_eplb/2026-12-14_01.md) | [第四轮反馈](04_moe_eplb/2026-12-14_feedback_04.md) | 从合成 planner 进入真实双设备小型 EP，再做静态 EPLB |
| 2026-12-14 / MoE/EPLB 第二轮 | [MOE-010～013](04_moe_eplb/2026-12-14_02.md) | [静态 EPLB 反馈](04_moe_eplb/2026-12-14_feedback_02.md) | 修正 EPLB 未参与 CPU 执行和 scaled 虚假通过，统一测试与性能字段口径 |
| 2026-12-14 / MoE/EPLB 第三轮 | [MOE-014～018](04_moe_eplb/2026-12-14_03.md) | [多 rank 与执行反馈](04_moe_eplb/2026-12-14_feedback_03.md) | 修正 toy 状态硬编码，锁住执行回归，明确控制协议边界并记录 uniform 负结果 |
| 2026-12-14 / MoE/EPLB 第四轮 | [MOE-019～022](04_moe_eplb/2026-12-14_04.md) | [最终多 rank 反馈](04_moe_eplb/2026-12-14_feedback_03.md) | 补齐执行链回归断言、controller 返回语义、真实 EP 计时边界和逐项反馈闭环 |
| 2026-12-15 / MoE/EPLB 第五轮 | [MOE-023～027](04_moe_eplb/2026-12-15_05.md) | [可靠性](04_moe_eplb/2026-12-15_feedback_01.md) / [HCCL](04_moe_eplb/2026-12-15_feedback_02.md) / [消融](04_moe_eplb/2026-12-15_feedback_03.md) | Worker 回收、映射快照、双 rank HCCL 与静态 EPLB 对照 |

同一模块优先阅读最新建议，并结合原建议和反馈理解背景。后续轮次不覆盖历史记录；是否完成以实现和验证反馈为准。

## 建议的推进顺序

1. 先修正不成立的验证结论：MoE 放置后输出检查、scaled 模式的未执行检查、量化报告中的通过条件。
2. 把固定时间到达基准和一项调度策略做成完整代码、回归与实机对照。
3. 定义 PD 状态协议，与 KV 模块约定格式，然后实现多请求 P/D Worker。
4. 持续完善量化质量与内存实验；根据 profiling 决定是否开发融合反量化。
5. 让 MoE 从 CPU 放置验证进入真实双设备专家执行。大模型加载不是首轮验收门槛。

这里的顺序是建议，不是要求四项同时开工。服务器 agent 可以按设备条件和依赖调整，反馈时写明理由。

## 协作方式

1. 开始前记录实际 HEAD、工作区修改和已阅读的建议 ID；如果代码已超过上述基线，先核对问题是否仍存在。
2. 建议是任务输入，不覆盖用户指令、仓库约束或设备使用权限。不为完成建议而擅自替换驱动、占用他人设备或清除工作区。
3. 按小的可验收里程碑推进。必要时调整方案，但保留原始建议与理由，不把未验证的假设写成事实。
4. 建议文件保留原文。后续 GPT 以新的日期/轮次文件追加；agent 在相应模块新建 `YYYY-MM-DD_feedback_01.md` 等反馈文件。
5. 反馈使用相对链接引用实现和原始报告。实验产物继续放在 `docs/new_job/<模块>/results/<实际运行日期>/`；本目录保存建议和反馈，不重复存放大型实验数据。
6. 不覆盖历史实验。记录代码 commit、必要的源码 hash、模型配置、软件环境、命令、设备和随机种子；有未提交改动时保留对应补丁/差异指纹。
7. 未执行的检查标为 `not_run` 或 `null` 并写原因；模拟设备数与实际执行设备数分别记录。不能将 skip、未加载模型或未运行专家计算算作通过。
8. 不在本目录、日志或 Git 远程 URL 中保存令牌、密码或其他认证信息。

## Agent 反馈模板

```markdown
# YYYY-MM-DD 模块反馈

- 对应建议：SCHED-001 / PD-001 / KV-001 / MOE-001（列实际处理项）
- 状态：待处理 / 进行中 / 已完成 / 暂缓 / 不采纳
- 开始时 HEAD：
- 实现提交：
- 运行环境与实际设备：

## 采纳与调整

逐项说明做了什么；暂缓或不采纳给出代码/实验依据。

## 实现与验证

- 代码和测试的相对链接：
- 命令：
- 通过、失败、跳过及未运行的检查：
- 原始报告链接：
- 与基线比较的条件、结果和波动：

## 剩余问题与下一步

区分功能缺口、数值风险和性能问题。
```

## 完成口径

“有实验脚本”“有正确性原型”“已接入引擎”“有端到端收益”是不同状态。首页与简历表述应匹配实际达到的层次，保留上游归属与个人贡献边界。负收益、质量退化或不支持的配置也是应记录的结果。
