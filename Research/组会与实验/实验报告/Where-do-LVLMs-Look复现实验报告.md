---
状态: 第 1 轮已完成（S0 通路验证与桥接对照）
日期: 2026-12-01
研究线: "[[注意力可视化|注意力可视化复现]]"
基础: "[[Where-do-LVLMs-Look复现]]"
---

## 第 1 轮（2026-11-30 至 2026-12-01）：官方内核部署与 S0 通路验证

### 0 摘要

本轮完成 [[Where-do-LVLMs-Look复现]] 的 S0：官方 iGOS++ 内核在集群独立 conda 环境 `axb-where` 就位，LLaVA-1.5-7B 通路跑通，单图 dry-run 在 3 张 VOC 图上产出掩码与删除／插入分 #实测 作业 584488。额外做了一步**同图桥接对照**：在同一张图与同一关键词上，把官方 iGOS++ 与只读并入的 axb 三基线（Grad-CAM / T-MM / IIA）用官方 `metric()` 同口径算 Del/Ins #实测 作业 584489。主结果：3 样本单标签 Del/Ins 为 0.330/0.750、0.257/0.868、0.435/0.856；桥接第 0 图官方 Del 最低（0.3676）、Ins 最高（0.7458），三基线 Del 均 ≥ 0.77、Ins 均 ≤ 0.31，方向符合「更忠实」 #实测 `$RUN/out/` 与 `bridge_results.json`。因官方仓自带 `llava` 等模型代码与自有 `metric()` 与 axb 冻结契约冲突，未并入 axb，改独立建仓 `D:\code\LVLM_Interpretation` #代码事实 `bridge_axb.py`。**S1（过滤子集 Del/Ins，复现表 1）、S2（消融）、S3（换骨干）未跑**，正式数据集尚未启用，故本轮不含与论文表 1 的定量对照。

### 1 目标与范围

- 目标：用官方仓按原文设置复现 iGOS++ 在 LLaVA-1.5-7b 上的定位优势（删除分最低、插入分最高）#文献 Zotero key VAI8N77N。
- 范围：本轮执行 S0 与额外桥接对照；S1／S2／S3 未跑 #代码事实 [[Where-do-LVLMs-Look复现]] 变量矩阵节。
- 与规划的一处偏离（执行期决定，不回填规划）：规划设想「若能并入 `attn-xai-baselines` 则并入，否则独立建仓」。实测官方仓自带 `llava` / `llava_next` / `cambrian` / `mgm` 四骨干代码与自有 `methods_helper.metric()`，与 axb 的冻结契约 `VLMWrapper` / `ModelInputs` / `ForwardRun` / `Explainer` 大量冲突，故**独立建仓 `D:\code\LVLM_Interpretation`**，并以只读方式 `pip install -e` 消费 axb 解释器做桥接 #代码事实 `bridge_axb.py`、[[工具部署/Where-do-LVLMs-Look/部署|部署]] 兼容性坑 5。

### 2 被复现方法与评测协议

iGOS++ 给定图像与开放式提问，先让 LVLM 贪心生成回答，再优化一张掩码使「按掩码删除图像区域时回答关键词概率下降最快、插入时上升最快」 #文献 Zotero key VAI8N77N。优化为 NAG／LS 双掩码，综合删／插积分梯度与 L1／TV／L2 正则 #代码事实 `methods.py` 的 `iGOS_pp`。

删除分、插入分一律走官方 `methods_helper.metric()`：对关键词 token 位置取 softmax 概率再求均值，用原图与模糊基线归一化，全跨度累加得到单条 AUC #代码事实 `methods_helper.py`：

$$s=\frac{1}{|K|}\sum_{k\in K}p_k,\qquad \tilde s=\frac{s-s_{\text{blur}}}{s_{\text{og}}-s_{\text{blur}}}$$

删除分越低越好、插入分越高越好 #文献 Zotero key VAI8N77N。桥接中基线热图重采样到 `--size` 后喂回同一 `metric()`，保证与官方 iGOS++ 同口径 #代码事实 `bridge_axb.py`。

> [!warning] Del/Ins 口径唯一
> 官方与基线均走 `methods_helper.metric()`；**不得**改用 `axb.metrics.faithfulness`（那是 GLIMPSE 口径：mean self-log-likelihood + 5/15/30% 分档 + 梯形积分），二者不可混用 #代码事实 `bridge_axb.py`。

### 3 数据与完整性核查

| 项 | 取值 | 依据 |
| --- | --- | --- |
| S0／桥接取图 | VOC2012 中取 3 张（`make_samples.py`，写入仓库之外的 `$RUN`） | #实测 作业 584488 |
| VOC 可用图像 | 17,125 张 | #实测 centos7-lab MCP |
| 正式复现数据集 | HF `xiaoying0505/LVLM_Interpretation`（保留 MMVP／MMStar／CV-Bench，去选项转开放式） | #文献 Zotero key VAI8N77N |
| 样本格式 | `row["image"] + row["text"]`，`--dataset llava-bench` 即可 | #代码事实 `utils.py` 的 `get_data` |
| 关键词选择 | `find_keywords` 按掩码前后 logit 下降 $>1.0$ 选 token | #代码事实 `utils.py` 的 `find_keywords` |

> [!note] 本轮未启用正式数据集
> S0 的判据是通路跑通，VOC 取图仅用于此；正式复现应从 CV-Bench／MMVP／MMStar 原始数据取样本 #代码事实 `jobs/make_samples.py`。故本轮不与论文表 1 做定量对照。

### 4 实验设置

| 项 | 取值 |
| --- | --- |
| 环境 | conda `axb-where`（Python 3.10.22 / torch 2.5.1+cu121 / transformers 4.42.4 / numpy 1.26.4） |
| 骨干 | `liuhaotian/llava-v1.5-7b`（fp16，约 14 GB），视觉塔 CLIP ViT-L/14-336 |
| 节点 | `gray_gpu` 分区 `gpu13`（A100-PCIE-40GB） |
| 代码 | `D:\code\LVLM_Interpretation`，HEAD `daaa860` |
| S0 作业 | 584488（`igospp-llava-s0`，`COMPLETED`，exit `0:0`，Elapsed 00:13:24） |
| 桥接作业 | 584489（`igospp-bridge-s0`，`COMPLETED`，exit `0:0`，Elapsed 00:17:21，`--dependency=afterany:584488`） |
| 掩码／热图网格 | `--size 32` |
| 正则权重 | `--L1 1.0 --L2 0.1 --L3 10.0` |
| 积分梯度步数 | `--ig_iter 10` |
| 优化轮数／动量 | `--iterations 5 --momentum 5` |

#实测 centos7-lab MCP；环境与参数见 [[工具部署/Where-do-LVLMs-Look/部署|部署]] 与 [[工具部署/Where-do-LVLMs-Look/工作流|工作流]]。

### 5 结果

#### 5.1 定性（S0）

单图 dry-run 对 3 个样本各出 `heatmap.jpg` / `overlay.jpg` / `output.txt` / `losses.jpg` / `curves.jpg`，掩码优化可迭代、`metric()` 能返回 Del/Ins #实测 584488，产物 `$RUN/out/iGOS++_L1_1.0_L2_0.1_L3_10.0_momentum_5_igiter_10_lr_10_iter_5/`。单标签耗时约 73–74 s #实测 同上。

#### 5.2 全量定量（S0，3 样本）

| 样本 | Deletion (Avg.) | Insertion (Avg.) |
| --- | --- | --- |
| 0 | 0.330 | 0.750 |
| 1 | 0.257 | 0.868 |
| 2 | 0.435 | 0.856 |

#实测 作业 584488。

#### 5.3 桥接对照（同图同关键词）

样本 0（同 S0 首图）官方与三基线用官方 `metric()` 的同口径 Del/Ins #实测 作业 584489，`$RUN/out/bridge_results.json`：

| 方法 | Deletion (Avg.) | Insertion (Avg.) | 耗时 |
| --- | --- | --- | --- |
| 官方 iGOS++ | 0.3676 | 0.7458 | 74.71 s |
| axb Grad-CAM | 0.7749 | 0.3132 | 11.50 s |
| axb T-MM | 0.8379 | 0.2956 | 11.53 s |
| axb IIA | 0.8352 | 0.3000 | 11.57 s |

官方 iGOS++ 的 Del 最低、Ins 最高，方向符合「更忠实」#实测 同上。桥接中官方 Del（0.3676）与 S0 样本 0（0.330）有约 0.04 的差异，两者分属不同作业的独立运行，具体归因见第 9 节 #实测 同上。

#### 5.4 与原文对照

| 来源 | Deletion | Insertion |
| --- | --- | --- |
| 本轮 S0 样本 0（VOC 单图） | 0.330 | 0.750 |
| 本轮桥接官方（VOC 单图） | 0.3676 | 0.7458 |
| 原文 LLaVA-1.5-7b / LLaVA-Bench | 0.358 | 0.864 |
| 原文 LLaVA-1.5-7b / MMVP | 0.366 | 0.811 |

#文献 原文表 1，Zotero key VAI8N77N。本轮 Del 与原文同量级（0.33–0.37 对 0.358／0.366），但样本量、数据集均不同，**不构成对论文表 1 的复现**，仅作方向性观察。

### 6 讨论

本轮仅验证通路与桥接口径，样本量 3（桥接 1），不具统计显著性，只能作方向性证据 #实测 5.2、5.3。可在口径上得到的结论是：官方 iGOS++ 与 axb 基线能被放到同一张图、同一条 `metric()` 上直接比较，且官方 Del／Ins 的优劣方向与原文一致 #实测 584489。

威胁效度：S0 用 VOC 取图而非论文三个基准的过滤子集，关键词由 `find_keywords` 自动选出、未做人工核验；桥接仅 1 图，axb 的 T-MM／IIA 原论文对非 transformer 编码器不适用，本线只作同模型内相对排序参考 #文献 Zotero key VAI8N77N。

### 7 结论

- 官方 iGOS++ 在集群 `axb-where` 环境跑通，LLaVA-1.5-7B 单图 dry-run 产出掩码与 Del/Ins #实测 作业 584488。
- 独立仓 `D:\code\LVLM_Interpretation` 承载官方内核 + 集群入口 + 桥接层，axb 以只读方式并入 #代码事实 [[工具部署/Where-do-LVLMs-Look/部署|部署]]。
- 同图同口径下官方 iGOS++ 的 Del 最低、Ins 最高，三 axb 基线反向，方向与原文一致；仅 1 图，不足为定论 #实测 作业 584489。
- S0 通过即达规划对该阶段的要求；S1／S2／S3 尚未执行，与论文表 1 的定量复现待后续轮次 #代码事实 [[Where-do-LVLMs-Look复现]]。

### 8 产物与复现指引

| 产物 | 路径 |
| --- | --- |
| 独立仓（代码） | `D:\code\LVLM_Interpretation`（集群 `/public/home/yhhao/wyf/LVLM_Interpretation`） |
| S0 产物 | `$RUN/out/iGOS++_.../`，`$RUN=/public/home/yhhao/wyf/LVLM_Interpretation_runs/s0` |
| 桥接结果 | `$RUN/out/bridge_results.json`，`$RUN=/public/home/yhhao/wyf/LVLM_Interpretation_runs/bridge_s0` |
| 部署文档 | [[工具部署/Where-do-LVLMs-Look/部署|部署]]、[[工具部署/Where-do-LVLMs-Look/工作流|工作流]]、[[工具部署/Where-do-LVLMs-Look/README|README]] |

复现命令（集群仓根目录）：`bash jobs/setup_env.sh` → `bash jobs/download_models.sh` → `sbatch jobs/s0_llava.sbatch` → `sbatch jobs/bridge_s0.sbatch`。产物与权重不入库 #代码事实 `.gitignore`。

### 9 未知项与后续轮次

- #猜想 桥接官方 Del 与 S0 样本 0 的约 0.04 差异，可能来自初始掩码优化含随机成分或关键词复选时的微小差别，本轮未做消融确认。
- 正式数据集 HF `xiaoying0505/LVLM_Interpretation` 的可获取性、过滤口径与集群下载路径未验证 #文献 Zotero key VAI8N77N。
- 后续轮次候选：S1 在过滤子集（MMVP／MMStar／CV-Bench）上算 Del/Ins 复现表 1；S2 消融（token 选择／基线图／单掩码，表 3）；S3 换 LLaVA-OV／Cambrian 骨干；桥接扩大到多图以形成相对排序。
