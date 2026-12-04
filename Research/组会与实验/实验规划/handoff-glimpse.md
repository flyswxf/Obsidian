# Handoff — GLIMPSE 复现：S0 → S1 推进

> 用途：交给下一个 agent 继续完成本实验。本文件只记录「当前状态 + 下一步 + 阻塞」，不重复已落盘的规划、报告与部署文档，均按路径引用。
> 生成时间：2026-12-01（Asia/Shanghai）

## 1. 目标

完成 `[[GLIMPSE复现]]` 的 S1–S3：在 VQA-HAT 上复现人体注意力对齐（NSS $1.014\pm0.032$、秩相关 $0.250\pm0.008$）与忠实性（Del/Ins AUC @5/15/30%），使 GLIMPSE 优于原文五个基线 #文献 Zotero key `ATGW7RFS`。

## 2. 当前状态（已核实）

- **S0 单图 dry-run 已跑通** #实测 作业 **582564** `COMPLETED`（exit `0:0`，00:12:37，`gpu3`）；首跑 581922 因环境缺 `accelerate` 失败，补装后通过 #实测 `logs/glimpse_smoke_582564.out`。
- **S1 全量评测已完成** #实测 作业 **589061** `COMPLETED`（exit `0:0`，Elapsed 00:50:32，`gray_gpu`/`gpu13`，2026-12-02 14:12–15:03）。VQA-HAT 子集 **661** 条（开放式 + ≥3 标注图，去重 image_id 408）；结果 **NSS $0.736\pm0.780$、秩相关 $0.146\pm0.161$**（$\theta=95$）#实测 `out/glimpse_vqa_hat.json`、`logs/glimpse_full_589061.out`。对照论文 Qwen2.5-VL-32B 的 NSS $1.014\pm0.032$、秩相关 $0.250\pm0.008$，方向一致、绝对值因 7B 退化偏低 #文献 `ATGW7RFS`。
- **S1 显存问题已定位并修复** #实测：初版跨样本累积 OOM（585399）、加逐样本释放后仍单样本峰值顶格（588377 样本 [116] OOM）。根因：`eager` 注意力施加于含视觉塔的整个模型；修复：`axb/models/qwen_vl.py` 在 `require_grad=True` 时 `self.model.visual.requires_grad_(False)`（提交 `4b7179e`），峰值 38.77→21.94 GiB，数值逐位不变（验证作业 589053）。详见 [[工具部署/GLIMPSE/工作流|工作流]] 2.5。
- **S2／S3 未跑**；五个原文基线（Raw Attention、Attention Rollout、Grad-CAM、TMME vanilla、TMME last-12l）的序列级适配未做。
- **集群工作区 HEAD = `4b7179e`** #实测 centos7-lab MCP。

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

## 4. 下一步（S2／S3 与补基线为主）

S1 已完成（见第 2 节）；VQA-HAT 数据、manifest（661 条）与评测驱动均已落盘并可复跑。

1. **S2 忠实性**：deletion／insertion AUC @5/15/30%（mean self-log-likelihood + 梯形积分，`axb.metrics.faithfulness`，论文表 3）。注意口径与 [[Where-do-LVLMs-Look复现实验报告|Where 线]] 官方单 AUC 不可混用。
2. **S3 组件消融**：token 权重／层权／传播深度（论文表 4）。
3. **补基线**：五个原文基线（Raw Attention、Attention Rollout、Grad-CAM、TMME vanilla、TMME last-12l）的序列级适配与相对对比，判定「GLIMPSE 优于基线」。
4. 可选：把 S1 结果与排序趋势回填 [[GLIMPSE复现]] 的结果小节。

## 5. 阻塞与风险

- 骨干 32B（bf16 约 64 GB）集群单卡放不下且缺权重，本轮退化 7B，**只比同模型内相对排序，不比论文绝对值** #文献 Zotero key `ATGW7RFS`。
- VQA-HAT 可获取性、「≥3 张标注图」子集口径、开放式筛选**均已落地并验证**（子集 661 条）#实测 `manifest_val.jsonl`。
- 头温/深度温等超参论文未给全，`lam=0.5`、`depth_temp=0.2` 取自论文 Table 4，是否最优未确认 #猜想。
- GLIMPSE 需逐生成 token 反传，显存/时间随 token 数线性增长；**已在 `4b7179e` 断开视觉塔梯度解决**（单样本峰值 38.77→~22 GiB，全量 661 条约 50 分钟）#实测 作业 589053、589061。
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
