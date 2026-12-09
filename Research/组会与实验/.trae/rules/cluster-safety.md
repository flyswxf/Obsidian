---
alwaysApply: true
---
# 集群操作安全规则

## 核心原则

- 先只读检查，再执行变更；先小样本验证，再运行完整任务。
- 一次远程工具调用只执行一个目的明确的命令。
- 只操作当前用户拥有的作业、进程和文件。

## 执行通道

- 所有集群远程操作一律通过 `centos7-lab` MCP 工具完成：`execute-command`、`job-start` / `job-status` / `job-kill`、`upload` / `download`、`read-file` / `write-file`。
- 禁止在本地终端用 `ssh`、`sshpass`、`scp`、`rsync` 直连集群执行命令或传输文件
- 唯一例外：本地与集群之间的 git 同步，按 `git-cluster-sync` 规则使用 askpass 通道。
- 代码传递一律走 git；不用 MCP `upload` / `download` 传代码文件，一次性诊断除外。

## 命令粒度

- 禁止用 `&&`、`;`、`||` 或多命令 Shell 块串联操作；简单的只读过滤管道除外。
- 禁止使用长篇 `python - <<'PY'`、复杂 `python -c` 或临时内联 Python 执行训练、推理、下载、编译、大批量文件处理或持久化修改。
- 复杂操作写成可审阅的脚本，先检查参数和目标路径，再单独运行。
- 大批量操作先执行 dry-run 或单样本测试，再扩大范围。

## 节点与资源

- 登录节点只用于轻量检查、编辑小文件、联网 API 调用、准备配置和提交 Slurm 作业。
- 计算节点无法联网，联网操作必须在登录节点完成。
- GPU 工作负载必须通过 Slurm 分配计算节点，不直接绕过调度器运行。
- sbatch 脚本先查看 `slurm-job-operator skill`，再根据需要修改。
- 默认申请 1 张 GPU、1 个节点和完成任务所需的最小 CPU、内存与时长。

## 可用分区（账号 yhhao）

集群 `cluster_admin1`，Slurm 20.11.8，默认账户 `yhhao`。2026-12-03 由 `scontrol show partition` 的 `AllowAccounts`／`DenyAccounts` 与 `sbatch --test-only` 实测共同确认。

- GPU：`gpu`（`gpu[3-5,7,9-10]`，每节点 2×A100-PCIE-40GB，时限 30 天）与 `gray_gpu`（仅 `gpu13`，2×A100-PCIE-40GB，时限 3 天）可用；`tzhu_g`（A100-80GB）与 `dhdu_gpu` 账户受限，不可用。
- CPU：`cpu`（默认）与 `gray_cpu` 可用；`xiaohe2`、`tzhu_c`、`ASC`、`ASC_JUDGE` 账户受限，不可用。
- 本账号最高只有 40GB 显存；`gray_gpu` 单节点、忙时排队，长任务优先用 `gpu`。
- 不确定某分区能否提交时，先 `sbatch --test-only -A yhhao -p <分区> ...` 复核；被拒时报 `Invalid account or account/partition combination specified`。

## 长任务与断线恢复

- `execute-command` 默认超时 30 秒，只用于秒级只读检查与轻量操作。
- 下载权重、建 conda 环境、装依赖、编译、大数据集处理等预计超过 30 秒的任务，必须用 `job-start` 提交到后台并记录 jobId；随后用 `job-status` 按 offset 读取增量输出，不阻塞等待。
- 禁止把长任务塞进 `execute-command`；禁止因为"看起来慢"就中止命令或重发同一命令。
- SSH/MCP 断开、终端退出或命令超时不代表任务已结束，不得立即重新提交。
- 恢复前依次检查 `squeue`、`sacct`、日志和产物更新时间，必要时再检查本人进程。

## 作业等待节奏（阻塞式等待）

- 平台单次远程调用（`execute-command`／`job-start`）硬上限为 600 秒：`timeout` 参数 ≤ 600000 时按参数返回 `COMMAND_TIMEOUT`，参数 > 600000 被网关在约 600 秒截断为 `6003 Request timed out`。超时只发生在客户端，集群端进程会继续存活，**不代表作业结束**。
- 等待 Slurm 作业完成时，用阻塞式脚本 `~/wyf/tools/wait_job.sh <jobid>` 单次调用（`timeout=600000`）代替 `squeue`／`job-status` 反复轮询。
- 该脚本内部上限为 570 秒，略低于平台 600 秒上限，保证每次调用干净返回；收到 `STILL_RUNNING` 输出时只允许原样重发同一条命令，期间不插入其他动作，也不重新提交作业。
- 等待期间 agent 处于单次未返回调用中，不产生额外输出与判断；每个 10 分钟区间之间仅做一次确定性重发。

