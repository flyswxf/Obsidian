---
alwaysApply: true
---
# 集群代码 git 同步规则

## 核心原则

本地与集群之间的代码传递一律使用 git，禁止用 MCP `upload`/`download` 或 SCP 传代码文件（一次性诊断除外）。所有仓库统一采用 bare 仓库作 hub 的拓扑：

```text
本地仓库
    │ remote: <cluster>（SSH，指向集群 bare 仓库）
    ▼
集群 bare 仓库 <home>/repos/<repo>.git（hub）
    ▲ remote: origin（本地路径）
    │
集群工作区 <home>/<repo>
```

- 远端命名：本地侧指向集群的 remote 统一命名为集群名（如 `cluster`）；集群工作区的 `origin` 指向 bare 仓库。
- GitHub/Gitee 等托管远端仅作备份，需要时手动 push，不作为本地与集群之间的同步通道。

## 已登记的同步映射

| 仓库 | 本地路径 | 集群 | bare 仓库 / 工作区 |
| --- | --- | --- | --- |
| Physical-Attention-Attack | `D:\code\Physical-Attention-Attack` | centos7-lab | `/public/home/yhhao/wyf/repos/Physical-Attention-Attack.git` / `/public/home/yhhao/wyf/Physical-Attention-Attack` |
| attn-repro-F | `D:\code\attn-repro\F` | centos7-lab | `/public/home/yhhao/wyf/repos/attn-repro-F.git` / `/public/home/yhhao/wyf/F` |
| DEX-AR | `D:\code\DEX-AR` | centos7-lab | `/public/home/yhhao/wyf/repos/DEX-AR.git` / `/public/home/yhhao/wyf/DEX-AR` |
| attn-xai-baselines | `D:\code\attn-xai-baselines` | centos7-lab | `/public/home/yhhao/wyf/repos/attn-xai-baselines.git` / `/public/home/yhhao/wyf/attn-xai-baselines` |
| LVLM_Interpretation | `D:\code\LVLM_Interpretation` | centos7-lab | `/public/home/yhhao/wyf/repos/LVLM_Interpretation.git` / `/public/home/yhhao/wyf/LVLM_Interpretation` |
| scenetap | `D:\code\scenetap` | centos7-lab | `/public/home/yhhao/wyf/repos/scenetap.git` / `/public/home/yhhao/wyf/scenetap` |

新仓库建立同步后，把映射追加到本表。

## SSH 连接

- 每个集群在本地 `~/.ssh/config` 中登记 Host 别名（含 HostName、Port、User），git 远端 URL 一律使用别名，不写裸 IP。
- 密码认证的集群配套 askpass 助手：`C:\Users\fengl\.ssh\askpass-<cluster>.cmd`，ACL 仅限本人。密码只保存在该文件中，不得写入规则、仓库、脚本或命令行明文。
- 非交互 git 操作（push/fetch）前必须在同一终端设置：

```powershell
$env:SSH_ASKPASS="C:\Users\fengl\.ssh\askpass-<cluster>.cmd"
$env:SSH_ASKPASS_REQUIRE="force"
$env:DISPLAY="localhost:0"
```

- 密钥认证的集群可省略 askpass，直接走 `~/.ssh/config`。

## 为新仓库建立同步（一次性）

1. 集群侧创建 bare 仓库：`git init --bare <home>/repos/<repo>.git`。
2. 集群工作区（已有代码时）将 origin 指向 bare 仓库并 push；本地仓库添加 remote：`git remote add <cluster> <host别名>:<home>/repos/<repo>.git`。
3. 首次对齐前逐文件 diff 两端内容，确认一致后再 push/reset，使两端指向同一提交。
4. 检查 `.gitignore` 覆盖所有实验产物目录，然后做一次空 push/pull 验证回路。

## 日常同步流程

本地 → 集群：

1. 本地 commit（写清改动目的，遵循仓库既有 commit 风格）。
2. `git push <cluster> main`。
3. 集群工作区 `git pull`（origin 为本地路径，无需 SSH）。

集群 → 本地：

1. 集群工作区 commit 后 `git push origin`。
2. 本地 `git pull <cluster> main`（密码集群需先设置 SSH_ASKPASS 环境变量）。

每次 push/pull 后用独立的 `git status --short --branch` 或 `git log --oneline -1` 验证两端指向同一提交。

## 安全约束

- 覆盖任一端工作区前，必须先逐文件 diff 确认待丢弃改动已包含在目标提交中；内容不一致时先 commit 或 stash，不直接 `reset --hard`。
- 数据集、日志、模型权重、渲染图、npz 等实验产物一律不入库；新增产物目录时先补 `.gitignore`。
- 行尾由 git 规范为 LF；集群侧 shell/sbatch 脚本必须保持 LF，禁止提交 CRLF 版本。
- 集群 git 版本可能较老（如 1.8.x），不使用 `git -C`、worktree、partial clone 等新特性，改用工作目录参数。
- 同步失败时先检查 SSH 连通性（`ssh <host别名> hostname`）和 bare 仓库路径，不反复重试 push。
