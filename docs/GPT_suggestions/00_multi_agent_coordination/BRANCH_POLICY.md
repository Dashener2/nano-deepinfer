# 分支、文件归属与接口

[协作规范](README.md) · [集成验收](INTEGRATION_CHECKLIST.md)

## 工作区

先核对指向 Dashener2/nano-deepinfer 的远端名称。以下示例使用 origin，若实际为 nano 则替换。B/C/D 分别从原仓库执行自己的一条 worktree add，工作区建立后在新目录开发。共同起点取远端 main 首次加入本目录的提交，核对与派工消息一致。以下为服务器 Linux shell 示例。

```bash
git fetch origin main
git worktree list
BASE=$(git log -1 --format=%H --diff-filter=A origin/main -- docs/GPT_suggestions/00_multi_agent_coordination/README.md)
test -n "$BASE" && git show -s --oneline "$BASE"
# B
git worktree add -b feat/prof-001 ../nano-prof-infra "$BASE"
# C
git worktree add -b feat/prof-002 ../nano-prof-baseline "$BASE"
# D
git worktree add -b feat/bench-004 ../nano-kv-quality "$BASE"
```

若起点为空、分支已存在、目录被占用或挂载不完整，先核对历史和归属。仅恢复自己确认过的工作区。浅克隆可直接使用协调者提供的完整提交。不得强制覆盖或清理其他工作区。共享 Git 元数据时协调一次 fetch 即可。

**A 的过渡安排。** 现有实验保持原分支和文件。运行中只读查看远端文档，不执行 pull、切换、变基或清理。实验结束并保存断点后，若已有独立任务分支则沿用并报告；若在 main，先核对本地差异和未推送提交，从当前 HEAD 创建 `feat/bench-002b` 承接本轮剩余改动。已在 main 的成果不重复提交。若运行期间必须继续改代码，另建独立工作区，保留运行目录。

## 文件归属

| Agent | 主要写入范围 |
|---|---|
| A | benchmarks/metrics.py、public_bench.py、scan.py、reaggregate_public.py、replay.sh、调度与回放相关的 batch_engine.py、benchmark_arrivals_time.py |
| B | 新增 benchmarks/profiling/ 模块、采集封装及对应测试 |
| C | 新增 benchmarks/prof_baseline.py、基线配置、专属测试与绘图 |
| D | 新增 benchmarks/longbench_kv.py、质量评测辅助模块、专属测试与评分配置 |

目录建议可按现有项目结构调整。各自只写[任务板](TASK_BOARD.md)预留的反馈及报告路径。公共 README、依赖清单、runner、共享测试及跨模块改动交协调者安排单一负责人。若必须改其他人负责的文件，先提交独立适配层或说明所需最小改动，协调后再集成。

## B 与 C 的接口交接

B 首个提交给出导入路径、关闭采集的调用示例、可选依赖和 schema 版本。按 run_id、case_id、repeat、round_id 关联记录，注明阶段、设备、主机时间单位、设备时间域、输入哈希和采集模式。缺失事件显式标为不可用。C 先用现有引擎做无采集基线，保留对应键，待接口可用后用一个相同输入做兼容验证。A 的指标通过验收后再做混合回放。依赖由协调者按指定提交接入，禁止直接修改别人的分支。

## 提交

只暂存本任务文件，检查 staged diff、格式、测试和可复现性。代码与报告分开提交。只推送本人的功能分支并核对远端 SHA，不强推、不直接写 main。不得提交原始大数据、权重或完整大型时间线。完成后回报分支、提交、依赖和报告路径。
