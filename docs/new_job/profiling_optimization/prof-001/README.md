# PROF-001：统一 Profiling 基础设施

- Agent：B
- 分支：`feat/prof-001`
- 共同基线：`b7b2d6d`
- 任务范围：公共 profiling API、轻量阶段计时、短时间线尝试、schema、开销/降级测试。

## 实现

新增 `benchmarks/profiling/core.py`：

- `ProfileConfig(mode=off|light|timeline)`；默认关闭。
- `Profiler.stage()` 记录 host monotonic ns、request/round/run/case 关联。
- `Profiler.mark()` 支持零耗时提交点。
- `timeline` 尝试 torch_npu profiler；失败写入 `timeline_error`，不改变推理路径。
- `write()` 输出 schema v1 JSON。

## 验证

容器内命令：

```bash
docker exec -w /work nano-prof-infra-pair \
  python3 -B -m unittest tests.test_profiling
```

结果：3 项通过。覆盖默认 off 无事件、fake clock 时间单位/round 关联、timeline 降级和 JSON 写入。

## 环境

独立容器 `nano-prof-infra` 使用 worktree `nano-prof-infra`、分支 `feat/prof-001`、模型 `/model` 只读挂载、宿主 `/dev/davinci4`。初始化失败：`aclInit 507899 Resource_Busy`，容器内 `torch.npu.device_count()==0`。尝试映射 `/dev/davinci4,/dev/davinci5` 以及全设备节点+`ASCEND_RT_VISIBLE_DEVICES=4`，结果相同。共享 `npu-eval` 仅用于诊断，不作为 Agent B 的独占实机证据；未修改 A 或共享容器。

因此本轮没有提交伪造的 NPU 时间线、模型加载或推理结果。时间线字段在 CPU/降级测试中验证，NPU 实验状态为 `blocked_resource_acl`。

## 资产

- 容器：`nano-prof-infra`（失败现场保留）、`nano-prof-infra-pair`/`nano-prof-infra-all`（失败现场保留）
- 工作区：`/home/daizijian/shener/deepinfer/nano-prof-infra`
- 模型：`/home/daizijian/shared_models/Qwen3.5-0.8B`，与 A 源模型 `config.json` SHA-256 一致：`b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204`
- 阻塞日志：容器 ACL 初始化输出保留在 Agent B 执行记录中。

PROF-001 的接口可以交给 C 使用；同版本 NPU 时间线需要设备隔离问题解除后复测。
