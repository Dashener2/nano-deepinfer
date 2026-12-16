# 设备与目录分配

[任务板](TASK_BOARD.md) · [工作区创建](BRANCH_POLICY.md)

下表是候选方案，物理编号不代表授权或容器内逻辑编号。先查现有分配和 A 的实际占用。A 在用的设备优先保留，其他会话不得抢占。

| Agent | 候选物理 NPU | 工作区 | 输出子目录 |
|---|---|---|---|
| A | 0、1，按现状核对 | 原 mini-deepinfer | bench-002b |
| B | 2 | nano-prof-infra | prof-001 |
| C | 3 | nano-prof-baseline | prof-002 |
| D | 4 | nano-kv-quality | bench-004 |

- 在宿主机结合调度分配和可用的设备管理工具核对进程、显存及负载，再检查容器可见设备和运行时编号。用一个小用例验证实际落卡。只用分配的卡，禁止默认回退到 0。若只有部分卡可用或映射不明，先做 CPU 测试、数据准备和报告，向协调者申请改派或错峰。
- 核实宿主机与容器能访问工作区及 Git 元数据。每次运行显式指定工作目录，核对 pwd、HEAD 和 Python 导入的 minideepinfer 路径。防止共享环境的可编辑安装指回 A。不要修改共享依赖、全局环境或重启公共容器。
- 模型和原始数据只读共享。新增数据由责任人下载到独立位置并校验版本与哈希。日志、断点、缓存、临时文件和 trace 分开写入获准的持久目录，例如 `experiment_outputs/<任务>/<运行ID>/`。A 既有断点沿用原路径。恢复时核对代码、输入和配置，避免混合不同实验。
- 长任务记录进程、命令、已完成数、总数、耗时、最近进度及恢复方式。按组落盘，失败单列。只操作自己的进程。限制 CPU 线程、采集时长和磁盘占用。共享 CPU、内存及 I/O 可能影响不同卡上的测量，B 的重型采集与 A/C 正式计时错峰。对影响结论的组安排低干扰复测并报告波动。

## npu1-11 独立容器启动

[启动脚本](../../../scripts/multi_agent/setup.sh)由一名协调者在宿主机原仓库内串行执行。B/C/D 使用脚本创建的工作区，跳过分支规范中的手工创建步骤。保留 A 的容器、挂载、工作区和运行状态。以下命令以 origin 为例，远端名称按实际替换。

```bash
git fetch origin main
setup=$(mktemp)
git show FETCH_HEAD:scripts/multi_agent/setup.sh > "$setup" && bash "$setup" check
```

确认宿主机存在工作区基线 b7b2d6d。检查 npu-smi 映射、宿主机实际设备节点、运行进程和授权。将 B_NODE、C_NODE、D_NODE 分别设置为已核实的三个不同 /dev/davinciN 的数字后缀，避开 0、1。不能直接套用表中 NPU ID 或 Phy-ID。检查脚本只展示信息，不会保留设备或自动判定空闲。若映射不明，暂停创建。

模型路径默认沿用 [run-local-npu.sh](../../../scripts/run-local-npu.sh)，先核实与 A 的权重一致。若 /model 指向 /workspace 下的目录，按 A 的实际挂载转换为宿主机路径，设置 export MODEL_DIR=/实际绝对路径。若只在 A 容器层中存在，先准备可独立读取的同版本权重。镜像按 A 的原始镜像 ID 复用，不继承运行后安装的包。

```bash
bash "$setup" create B "${B_NODE:?verify B device first}"
bash "$setup" create C "${C_NODE:?verify C device first}"
bash "$setup" create D "${D_NODE:?verify D device first}"
```

每次仅执行一行，另一终端用 docker top 容器名 和 npu-smi info 交叉核对宿主机 PID、落卡和输出。若推理过快，单独重复短推理再观察。通过后再启动下一容器。失败时保留现场，检查 docker inspect、docker logs 和终端错误，不自动清理或复用已有容器。

- 宿主机在各自工作区编辑、提交。容器内 /work 为只读代码、/model 为只读权重，/outputs 为独立持久输出，逻辑设备 npu:0。容器同工作区名称。测试缓存和报告写入 /outputs 或临时目录，宿主机选择性归档。默认无网络，D 在宿主机准备数据并放入其独立输出目录的 inputs 子目录。
- 禁止把 A 的整个 /workspace 挂到新容器。若依赖或权限不符，先检查原镜像、输出目录所有权及运行时配置，避免更改共享环境。检查通过后才发送对应实机任务，未通过时继续独立 CPU 工作。
