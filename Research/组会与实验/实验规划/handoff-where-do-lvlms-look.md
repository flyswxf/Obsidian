# Handoff — Where-do-LVLMs-Look（iGOS++）复现：S0 → S1 推进

> 用途：交给下一个 agent 继续完成本实验。本文件只记录「当前状态 + 下一步 + 阻塞」，不重复已落盘的规划、报告与部署文档，均按路径引用。
> 生成时间：2026-12-01（Asia/Shanghai）

## 1. 目标

完成 `[[Where-do-LVLMs-Look复现]]` 的 S1–S3：在论文过滤子集上复现「删除分最低、插入分最高」的定位优势，并与论文表 1 做定量对照 #文献 Zotero key `VAI8N77N`。

## 2. 当前状态（已核实）

- **S0 与桥接对照均已跑通**（非全部完成）。作业 **584488**（`igospp-llava-s0`，`COMPLETED`，exit `0:0`，00:13:24）、**584489**（`igospp-bridge-s0`，`COMPLETED`，exit `0:0`，00:17:21），均在 `gray_gpu` / `gpu13`（A100-PCIE-40GB）#实测 centos7-lab MCP。
- **集群队列为空**（`squeue -u yhhao` 无作业）；两仓 HEAD 一致：`LVLM_Interpretation` = `daaa860`，`attn-xai-baselines` = `444b903` #实测 centos7-lab MCP。
- **S1／S2／S3 未跑**；正式数据集 HF `xiaoying0505/LVLM_Interpretation` **未启用**，故暂无与论文表 1 的定量对照 #代码事实 实验报告。
- S0 数值：3 样本单标签 Del/Ins = 0.330/0.750、0.257/0.868、0.435/0.856；桥接第 0 图官方 0.3676/0.7458 对 axb Grad-CAM 0.7749/0.3132、T-MM 0.8379/0.2956、IIA 0.8352/0.3000 #实测 作业 584488、584489。

## 3. 读取顺序（权威产物，勿重复）

| 类型 | 路径 |
| --- | --- |
| 实验规划（判据、S0–S3 矩阵） | `D:\Obsidian\Research\组会与实验\实验规划\Where-do-LVLMs-Look复现.md` |
| 实验报告（第 1 轮，含全部数值） | `D:\Obsidian\Research\组会与实验\实验报告\Where-do-LVLMs-Look复现实验报告.md` |
| 部署（环境/权重/兼容性坑 1–14） | `D:\Obsidian\Research\组会与实验\工具部署\Where-do-LVLMs-Look\部署.md` |
| 工作流（同步→建环境→S0→桥接命令） | `D:\Obsidian\Research\组会与实验\工具部署\Where-do-LVLMs-Look\工作流.md` |
| 方法/口径/函数表 | `D:\Obsidian\Research\组会与实验\工具部署\Where-do-LVLMs-Look\README.md` |
| 代码（独立仓） | `D:\code\LVLM_Interpretation`（本地）|
| 裸仓 / 集群工作区 | `/public/home/yhhao/wyf/repos/LVLM_Interpretation.git` / `/public/home/yhhao/wyf/LVLM_Interpretation` |

## 4. 下一步（S1 为主，S2／S3 次之）

1. **取正式数据集**：下载 HF `xiaoying0505/LVLM_Interpretation`（登录节点，走 `jobs/download_models.sh` 的 hf-mirror 方式），按原文字段过滤并转开放式（保留 MMVP 35% / MMStar 47% / CV-Bench 34%）#文献 Zotero key `VAI8N77N`。此步暂无现成脚本，需新增（参照 `jobs/make_samples.py`，产物写入仓库之外）。
2. **跑全量 Del/Ins**：以 S0 同参数（`--size 32 --L1 1.0 --L2 0.1 --L3 10.0 --ig_iter 10 --iterations 5 --momentum 5`）在过滤子集上跑 `main.py`，聚合 Del/Ins，对照论文表 1（LLaVA-1.5-7b：MMVP 0.366/0.811、MMStar 0.292/0.953、CV-Bench 0.402/0.965、LLaVA-Bench 0.358/0.864）#文献 同上；建议新增 sbatch（参照 `jobs/s0_llava.sbatch`）。
3. **S2 消融**：token 选择 / 基线图 / 单掩码（论文表 3）。
4. **S3 换骨干**：LLaVA-OV / Cambrian（视显存次优先）。
5. **桥接扩样**：把 `bridge_s0.sbatch` 的 `--bridge_num_samples` 由 1 调大，形成相对排序。

## 5. 阻塞与风险

- 数据集可获取性/过滤口径/集群下载路径**未验证** #文献 Zotero key `VAI8N77N`。
- 桥接官方 Del（0.3676）与 S0 样本 0（0.330）差约 0.04，**未归因**（疑与初始掩码随机性有关）#猜想。
- 基线 T-MM／IIA 对非 transformer 编码器不适用，仅作同模型内相对排序参考 #文献 同上。
- 40GB 卡上 iGOS++ 有 OOM 史，务必保持「仅在优化期开梯度检查点 + train」的修复（兼容性坑 13–14，提交 `daaa860`），否则 `generate` 会因 RoPE 长度错位崩溃 #实测 同上。

## 6. 执行通道（硬约束）

- 集群远程操作**一律走 `centos7-lab` MCP**；长任务用 `job-start` / `job-status`，不阻塞 #代码事实 `Research/组会与实验/.trae/rules/cluster-safety.md`。
- 代码同步走 git（本地 `git push cluster main` → 集群工作区 `git pull`），**禁止** ssh/scp/rsync 直连 #代码事实 同目录 `git-cluster-sync.md`。
- 判断须带证据标签（`#实测`/`#代码事实`/`#文献`/`#猜想`）#代码事实 `evidence-grading.md`。

## 7. 建议技能（Suggested skills）

用 Skill 工具按需调用：
- **slurm-job-operator**：准备/提交/监控/诊断 Slurm 作业（提交 S1 全量前先看）。
- **executing-plans** / **writing-plans**：若把 S1–S3 展开成可评审执行计划。
- **obsidian-cli**（或 `codex-obsidian` 系列）：把 S1 结果回填到实验报告第 2 轮。

## 8. 敏感信息

密码仅存于 `C:\Users\fengl\.ssh\askpass-centos7.cmd`（ACL 限本人），按 `git-cluster-sync` 规则以环境变量注入；本文档不含任何口令。
