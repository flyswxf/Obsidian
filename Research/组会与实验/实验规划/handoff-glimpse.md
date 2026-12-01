# Handoff — GLIMPSE 复现：S0 → S1 推进

> 用途：交给下一个 agent 继续完成本实验。本文件只记录「当前状态 + 下一步 + 阻塞」，不重复已落盘的规划、报告与部署文档，均按路径引用。
> 生成时间：2026-12-01（Asia/Shanghai）

## 1. 目标

完成 `[[GLIMPSE复现]]` 的 S1–S3：在 VQA-HAT 上复现人体注意力对齐（NSS $1.014\pm0.032$、秩相关 $0.250\pm0.008$）与忠实性（Del/Ins AUC @5/15/30%），使 GLIMPSE 优于原文五个基线 #文献 Zotero key `ATGW7RFS`。

## 2. 当前状态（已核实）

- **S0 单图 dry-run 已跑通**（非全部完成）。首跑作业 **581922** `FAILED`（exit `1:0`，环境缺 `accelerate`）；补装 `accelerate 1.15.0` 后重跑作业 **582564** `COMPLETED`（exit `0:0`，00:12:37，节点 `gpu3`）#实测 `logs/glimpse_smoke_581922.out`、`logs/glimpse_smoke_582564.out`。
- S0 数值：`patch_grid=(15,22)`、`n_layers=n_heads=28`、热图 min/max/mean/std=11394.3/628280/163879/136020、21 维 `beta`（首值 0.381）、峰值显存 27374.9 MB、单图推理 3.92 s #实测 同上。
- **S1／S2／S3 未跑**；VQA-HAT 数据集**未下载、未评测**，集群上尚无任何 NSS／秩相关数值；骨干为论文 Qwen2.5-VL-32B 的同族退化 **7B**（已知偏差）#代码事实 实验报告。
- **集群队列为空**（`squeue -u yhhao` 无作业）；`attn-xai-baselines` 集群工作区 HEAD = `444b903` #实测 centos7-lab MCP。

## 3. 读取顺序（权威产物，勿重复）

| 类型 | 路径 |
| --- | --- |
| 实验规划（判据、S0–S3 矩阵） | `D:\Obsidian\Research\组会与实验\实验规划\GLIMPSE复现.md` |
| 实验报告（第 1 轮，含全部数值） | `D:\Obsidian\Research\组会与实验\实验报告\GLIMPSE复现实验报告.md` |
| 部署（环境/权重/兼容性坑 1–5） | `D:\Obsidian\Research\组会与实验\工具部署\GLIMPSE\部署.md` |
| 工作流（同步→S0→S1 命令） | `D:\Obsidian\Research\组会与实验\工具部署\GLIMPSE\工作流.md` |
| 方法/五步公式/函数表 | `D:\Obsidian\Research\组会与实验\工具部署\GLIMPSE\README.md` |
| 代码（并入 axb，未单独建仓） | `D:\code\attn-xai-baselines` |
| 裸仓 / 集群工作区 | `/public/home/yhhao/wyf/repos/attn-xai-baselines.git` / `/public/home/yhhao/wyf/attn-xai-baselines` |

## 4. 下一步（S1 为主，S2／S3 次之）

1. **取 VQA-HAT 数据集**：论文只取**开放式问题**、**≥3 张标注图**的样本，把同一样本多图逐像素平均成单张人类热图 #文献 Zotero key `ATGW7RFS`。数据集 HF id 与字段名随版本可能变化，`repro/glimpse_eval.py` 已做容错探测；**下载与筛选步骤尚未实现，需新增**（参照 `jobs/glimpse_smoke.sbatch` 的离线缓存方式）。
2. **跑 S1 评测**：以现成驱动跑 NSS（$\theta=95$）/Spearman，参考命令 `conda run --no-capture-output -n axb-glimpse python repro/glimpse_eval.py --limit 20 --out out/glimpse_vqa_hat.json`；建议新增 sbatch（参照 `jobs/glimpse_smoke.sbatch`）。先 `--limit 20` 小样本验证，再全量。
3. **S2 忠实性**：deletion／insertion AUC @5/15/30%（mean self-log-likelihood + 梯形积分，`axb.metrics.faithfulness`，论文表 3）。
4. **S3 组件消融**：token 权重／层权／传播深度（论文表 4）。
5. **补基线**：五个原文基线（Raw Attention、Attention Rollout、Grad-CAM、TMME vanilla、TMME last-12l）的序列级适配与相对对比。

## 5. 阻塞与风险

- 骨干 32B（bf16 约 64 GB）集群单卡放不下且缺权重，本轮退化 7B，**只比同模型内相对排序，不比论文绝对值** #文献 Zotero key `ATGW7RFS`。
- VQA-HAT 可获取性、「≥3 张标注图」子集口径、开放式筛选**均未验证** #文献 同上。
- 头温/深度温等超参论文未给全，`lam=0.5`、`depth_temp=0.2` 取自论文 Table 4，是否最优未确认 #猜想。
- GLIMPSE 需逐生成 token 反传，显存/时间随 token 数线性增长；S0 峰值已 27.4 GB，评测批量需注意 OOM #实测 作业 582564。
- 必须 `attn_implementation="eager"`（sdpa/flash 不返回可反传注意力）；`attn[0]` 视图走 `_on_path_target` 回退到 `_base` #代码事实 `axb/explainers/glimpse.py`。

## 6. 执行通道（硬约束）

- 集群远程操作**一律走 `centos7-lab` MCP**；长任务用 `job-start` / `job-status`，不阻塞 #代码事实 `Research/组会与实验/.trae/rules/cluster-safety.md`。
- 代码同步走 git（本地 `git push cluster main` → 集群工作区 `git pull`），**禁止** ssh/scp/rsync 直连 #代码事实 同目录 `git-cluster-sync.md`。
- 判断须带证据标签（`#实测`/`#代码事实`/`#文献`/`#猜想`）#代码事实 `evidence-grading.md`。
- 本实验的 Del/Ins 口径（GLIMPSE）与 Where 线官方单 AUC 口径**不可混用** #代码事实 `bridge_axb.py`。

## 7. 建议技能（Suggested skills）

用 Skill 工具按需调用：
- **slurm-job-operator**：准备/提交/监控/诊断 Slurm 评测作业。
- **executing-plans** / **writing-plans**：若把 S1–S3 展开成可评审执行计划。
- **obsidian-cli**（或 `codex-obsidian` 系列）：把 S1 结果回填到实验报告第 2 轮。

## 8. 敏感信息

密码仅存于 `C:\Users\fengl\.ssh\askpass-centos7.cmd`（ACL 限本人），按 `git-cluster-sync` 规则以环境变量注入；本文档不含任何口令。
