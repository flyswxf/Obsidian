---
状态: 第 2 轮进行中（S1：样本构建 + MMVP 单/双掩码口径对照完成）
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

| 项        | 取值                                                                     | 依据                                 |
| -------- | ---------------------------------------------------------------------- | ---------------------------------- |
| S0／桥接取图  | VOC2012 中取 3 张（`make_samples.py`，写入仓库之外的 `$RUN`）                       | #实测 作业 584488                      |
| VOC 可用图像 | 17,125 张                                                               | #实测 centos7-lab MCP                |
| 正式复现数据集  | HF `xiaoying0505/LVLM_Interpretation`（保留 MMVP／MMStar／CV-Bench，去选项转开放式） | #文献 Zotero key VAI8N77N            |
| 样本格式     | `row["image"] + row["text"]`，`--dataset llava-bench` 即可                | #代码事实 `utils.py` 的 `get_data`      |
| 关键词选择    | `find_keywords` 按掩码前后 logit 下降 $>1.0$ 选 token                          | #代码事实 `utils.py` 的 `find_keywords` |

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

---

## 第 2 轮（2026-12-01 起）：S1 过滤子集样本构建与 MMVP 全量

### 0 摘要

本轮推进 [[Where-do-LVLMs-Look复现]] 的 S1：按 HF `xiaoying0505/LVLM_Interpretation` 发布的 ID 列表，从 MMVP／MMStar／CV-Bench 三仓原始数据构建论文过滤子集，共 1734 条（MMVP 106 / MMStar 712 / CV-Bench 916，无缺失）#实测 登录节点作业 job-mx4acduf-3d91。冒烟 15 条验证端到端并实测单样本优化约 37–42 s #实测 作业 584849。MMVP 全量完成单／双掩码各一次，均为有效样本 95/106（11 条是非题未检出关键词被官方 `continue` 跳过）#实测 作业 584875、586249：单掩码 iGOS+ 为 Del 0.4828 / Ins 0.7209，双掩码 iGOS++ 为 Del 0.4273 / Ins 0.7575。双掩码比单掩码更接近论文（配对差 Del −0.0554、Ins +0.0367），但两者与论文表 1（MMVP 0.366 / 0.811）**均未对齐**——删除分偏高、插入分偏低，双掩码只解释约一半的 Del 偏差。故表 1「Ours」的口径虽倾向双掩码 iGOS++（表 1 0.366/0.811 与表 3「Separate」双掩码 0.373/0.819 几乎相等），但数值复现仍差约 0.06，其余偏差来源待查。MMStar／CV-Bench 全量未跑。

### 1 目标与范围

- 目标：在论文过滤子集上复现「删除分最低、插入分最高」，与论文表 1 定量对照 #文献 Zotero key VAI8N77N。
- 判据：复现表 1 的**量级与最优排序**即 pass #代码事实 [[Where-do-LVLMs-Look复现]] 判据节。
- 范围：本轮完成 S1 样本构建、冒烟验证、MMVP 全量单掩码 iGOS+ 与双掩码 iGOS++ 对照；MMStar／CV-Bench 全量未启动。

### 2 数据与完整性核查

| 项 | 取值 | 依据 |
| --- | --- | --- |
| ID 列表来源 | HF `xiaoying0505/LVLM_Interpretation`（`mmvp_ids.json`／`mmstar_ids.json`／`cvbench_ids.json`，仅 ID，无图无问答） | #实测 `jobs/make_s1_samples.py` |
| MMVP 原始数据 | HF `MMVP/MMVP` | #实测 同上 |
| MMStar 原始数据 | HF `Lin-Chen/MMStar` | #实测 同上 |
| CV-Bench 原始数据 | HF `nyu-visionx/CV-Bench` | #实测 同上 |
| 样本数 | MMVP 106 / MMStar 712 / CV-Bench 916，共 1734，无缺失 | #实测 作业 job-mx4acduf-3d91 |
| 条目字段 | `{image, text, benchmark, id}` | #代码事实 `jobs/make_s1_samples.py` |

抽检：`MMVP_17.jpg | Is the front of the school bus protruding?`，命名与文本正确 #实测 同上。

> [!note] 官方仓仅发布 ID
> HF `xiaoying0505/LVLM_Interpretation` 只发布三个基准的 ID 列表，不含图像与问答；原始数据须回 MMVP／MMStar／CV-Bench 三仓取 #实测 `jobs/make_s1_samples.py`。

### 3 实验设置

| 项 | 取值 |
| --- | --- |
| 环境 | conda `axb-where`（Python 3.10.22 / pandas 2.3.2 / PIL 10.4.0 / hfhub 0.36.2 / pyarrow 16.1.0） |
| 骨干 | `liuhaotian/llava-v1.5-7b`（fp16） |
| 样本准备作业 | job-mx4acduf-3d91（登录节点，exit 0，Elapsed 512 s） |
| 冒烟作业 | 584849（`igospp-s1`，`COMPLETED`，exit 0，Elapsed 23:30） |
| MMVP 全量作业 | 584875（`igospp-s1`，`BENCH=MMVP`，`COMPLETED`，exit 0，Elapsed 01:47:22） |
| iGOS++ 对照作业 | 586249（`igospp-s1`，`BENCH=MMVP METHOD=iGOS++`，排队中） |
| 掩码／热图网格 | `--size 32` |
| 正则权重 | `--L1 1.0 --L2 0.1 --L3 10.0` |
| 积分梯度步数 | `--ig_iter 10` |
| 优化轮数／动量 | `--iterations 5 --momentum 5` |

参数与 README 官方命令逐项一致 #代码事实 `jobs/s1_llava.sbatch`、`README.md`。

### 4 结果

#### 4.1 样本构建

三基准过滤子集共 1734 条，产物 `$RUN1/s1_images/`（1734 张图）、`s1_samples_all.json`、`s1_smoke.json`（15 条），其中 `$RUN1=/public/home/yhhao/wyf/LVLM_Interpretation_runs/s1` #实测 作业 job-mx4acduf-3d91。

#### 4.2 冒烟（15 样本）

15 样本端到端跑通，单样本优化 37–42 s、墙上约 55–60 s；MMVP 前 2 条因未检出关键词被官方 `continue` 跳过 #实测 作业 584849。冒烟均值（n 极小，仅作通路证据）：MMVP 0.425／0.674；MMStar 0.357／0.801；CV-Bench 0.199／0.745。

#### 4.3 MMVP 全量（iGOS+）

有效样本 95/106；跳过 11 条（索引 0,1,43,48,62,68,80,83,91,99,100，对应 MMVP id 17,20,131,142,198,204,235,242,270,284,285），均为是非题且 `find_keywords` 未检出关键词 #实测 作业 584875。

| 指标 | 本轮（iGOS+，MMVP，n=95） | 论文表 1（Ours，MMVP） |
| --- | --- | --- |
| Deletion (Avg.) | 0.4828 | 0.366 |
| Insertion (Avg.) | 0.7209 | 0.811 |

分布：Del[min −0.133, max 1.024, median 0.492]；Ins[min 0.304, max 1.274, median 0.721] #实测 同上。聚合口径已核干净：95 个样本各 1 个掩码、$l_i=0$，无多标签，`metric()` 返回标量语义正确 #代码事实 `methods_helper.py` 的 `metric`。

#### 4.4 与论文表 1 对照

本轮 MMVP 的 Del 比论文高约 0.117、Ins 低约 0.090，**量级一致但方向不对齐**（删除偏高、插入偏低）#实测 作业 584875 对 #文献 原文表 1。已排除的偏差来源：README 官方参数与脚本逐项一致；HF 仓仅发布 ID、取图／问答闭包口径正确；聚合无多标签污染 #代码事实 `jobs/s1_llava.sbatch`、`methods_helper.py`。

#### 4.5 掩码口径对照（单掩码 iGOS+ vs 双掩码 iGOS++）

官方 `methods.py` 中 `iGOS_p` 为单掩码（`--method iGOS+`）、`iGOS_pp` 为双掩码（`--method iGOS++`），两者在同一 95 样本上各跑一次 #实测 作业 584875、586249：

| 口径 | n | Deletion (Avg.) | Insertion (Avg.) |
| --- | --- | --- | --- |
| 单掩码 iGOS+（作业 584875） | 95 | 0.4828 | 0.7209 |
| 双掩码 iGOS++（作业 586249） | 95 | 0.4273 | 0.7575 |
| 配对差（单 − 双） | 95 | −0.0554 | +0.0367 |
| 论文表 1「Ours」MMVP | — | 0.366 | 0.811 |
| 论文表 3「Separate」双掩码 | — | 0.373 | 0.819 |

配对比较（95 个样本键完全一致，无缺）：双掩码 Del 更低 0.0554、Ins 更高 0.0367，方向朝论文靠拢 #实测 独立重聚合两目录 `*_output.txt`。但双掩码仍比论文表 1 差约 0.061（Del）／0.054（Ins），故**掩码口径只解释约一半的 Del 偏差**，其余来自样本选择、关键词抽取或回答生成等 #猜想。

论文表 1「Ours」（0.366/0.811）与表 3「Separate」双掩码（0.373/0.819）几乎相等，倾向「表 1 Ours = 双掩码 iGOS++」；但本轮无论单／双掩码均未复现出表 1 的数值 #实测 对 #文献。

### 5 讨论

综合 4.4、4.5：复现与论文的偏差不能单靠掩码口径解释。单掩码 iGOS+（0.4828/0.7209）与双掩码 iGOS++（0.4273/0.7575）都没到表 1 的 0.366/0.811；双掩码把 Del 拉低 0.055、Ins 拉高 0.037，方向对但幅度不够 #实测 作业 584875、586249。结合表 1 与表 3「Separate」几乎相等，表 1「Ours」更可能是双掩码；剩余约 0.06 的差距，最可疑的单一来源是**有效样本集不同**——本轮 11/106 是非题被 `find_keywords` 跳过、论文的有效样本未必相同 #猜想。

威胁效度：本轮只有 MMVP 单基准，未覆盖 MMStar／CV-Bench；关键词由 `find_keywords` 自动选出、未人工核验；跳过 11/106（约 10%）的是非题，可能与论文有效样本口径有差 #实测 作业 584875、586249。

### 6 结论

- S1 论文过滤子集构建完成，共 1734 条（MMVP 106 / MMStar 712 / CV-Bench 916，无缺失）#实测 作业 job-mx4acduf-3d91。
- MMVP 全量完成单／双掩码各一次（n=95）：单掩码 iGOS+ Del 0.4828 / Ins 0.7209，双掩码 iGOS++ Del 0.4273 / Ins 0.7575 #实测 作业 584875、586249。
- 双掩码比单掩码更接近论文（配对差 Del −0.0554、Ins +0.0367），但两者均未对齐表 1（0.366／0.811）；掩码口径只解释约一半偏差，表 1「Ours」倾向双掩码 #实测 对 #文献。
- MMStar／CV-Bench 全量、以及剩余偏差来源（样本集／关键词）的排查待后续轮次 #代码事实 [[Where-do-LVLMs-Look复现]]。

### 7 产物与复现指引

| 产物 | 路径 |
| --- | --- |
| S1 样本与图 | `$RUN1/s1_images/`、`$RUN1/s1_samples_all.json`、`$RUN1/s1_smoke.json`，`$RUN1=/public/home/yhhao/wyf/LVLM_Interpretation_runs/s1` |
| MMVP iGOS+ 产物 | `$RUN1/out_MMVP_iGOS+/`（95 样本） |
| MMVP iGOS++ 产物 | `$RUN1/out_MMVP_iGOS++/`（95 样本） |
| 样本脚本 | `jobs/make_s1_samples.py` |
| 全量入口 | `jobs/s1_llava.sbatch` |

复现命令（集群仓根目录）：`python jobs/make_s1_samples.py --out <out>` → `BENCH=MMVP sbatch jobs/s1_llava.sbatch` → 对照 `BENCH=MMVP METHOD=iGOS++ sbatch jobs/s1_llava.sbatch`。

### 8 未知项与后续轮次

- #猜想 表 1「Ours」口径已倾向双掩码 iGOS++，但本轮双掩码仍差约 0.06，剩余偏差来源待查（首查有效样本集差异）。
- MMStar 712、CV-Bench 916 全量未跑，三基准完整对照表待补。
- #猜想 MMVP Del 偏高是否来自跳过 11 条是非题后的样本偏置，待用论文同口径有效样本复核。
- S2 消融（表 3）、S3 换骨干（LLaVA-OV／Cambrian）未启动。

### 9 热图观感差异根因诊断（渲染通道颠倒）

目检 S1 出图的 iGOS 热图时，直观感受是「看不出模型在关注哪里」，与 LeGrad、DEX-AR 的红=热锐利热图差距明显。经核查，**这不是方法不适配，也不是复现实现有错，而是官方渲染管线把热图画反了**。

#### 9.1 排除实现错误

`git diff origin/HEAD` 显示 `utils.py`、`methods.py`、`methods_helper.py`、`args.py` 与上游 `bytedance/LVLM_Interpretation` **零差异**；唯一改动是 `main.py` 的 +19 行梯度检查点（`gradient_checkpointing_enable`，dropout=0 下数值等价），不动掩码、渲染与度量 #代码事实 `git diff origin/HEAD`。S1 全量参数（L1=1.0／L2=0.1／L3=10.0／ig_iter=10／iterations=5／momentum=5）与 README Quick Start 逐项一致 #代码事实 `jobs/s1_llava.sbatch`。

#### 9.2 官方渲染把热图画反（BGR→RGB 通道颠倒）

`utils.py` 的 `save_heatmaps` 中，`cv2.applyColorMap(np.uint8(255*u_mask), cv2.COLORMAP_JET)` 返回的是 **BGR** 通道序，却被直接交给按 **RGB** 解释的 `plt.imsave` 保存 #代码事实 `utils.py` 的 `save_heatmaps`。用已知合成 32×32 掩码走官方渲染实测：掩码值 1.0（最热）→ 输出 RGB `[0,0,128]`（深蓝），掩码值 0.0（最冷）→ 输出 RGB `[128,0,0]`（深红）；而真 JET 在 1.0 处应为 `[127,0,0]`（红）#实测 `chan_test.py`。

即：**模型最关注的区域被画成蓝色，被忽略的区域反而偏红**，与 LeGrad／DEX-AR 的「红=热」约定方向相反。叠加官方 `overlay = 0.5*heatmap + 0.5*image` 的 50% 半透明与 min-max 拉伸后，画面进一步偏蓝发糊，遂造成「看不出关注点」的观感 #代码事实 `utils.py` 的 `save_heatmaps`。

#### 9.3 掩码本身并不弥散（反解聚焦度）

把热图反解回标量场（先纠正通道颠倒）后算聚焦度指标 #实测 集群 `_focus_diag.py`：

| 方法 | top10_mass↑ | entropy_norm↓ | area>0.5 |
| --- | --- | --- | --- |
| iGOS++（双掩码） | 0.243 | 0.972 | 0.355 |
| iGOS+（单掩码） | 0.176 | 0.985 | 0.598 |
| DEX-AR filtered（参考） | 0.224 | 0.980 | — |

双掩码 iGOS++ 的聚焦度与 DEX-AR 同档甚至略高；单掩码 iGOS+ 先天弥散（约 60% 像素高于中值），这与 4.5 的双掩码更优一致 #实测 同上 对 [[DEX-AR复现实验报告]]。

#### 9.4 处置

仅交换颜色通道、恢复「红=热」方向，保持官方 50% 半透明叠图与 min-max 拉伸风格不变；**掩码数值与 Del／Ins 指标均未改动**，不重跑 #代码事实 `_fix_render.py`。修正后的 `fixed_iGOS+`／`fixed_iGOS++` 已重出 MMVP 目检 gallery（32 样本），见 [[工具部署/Where-do-LVLMs-Look/gallery_mvp/index.html]]。

> [!note] 结论
> 热图观感差 = 官方渲染通道颠倒（主因）+ iGOS+ 单掩码弥散（次因）。方法本身在双掩码下的聚焦度与 DEX-AR 同档，S1 的 Del／Ins 偏差与本次渲染问题无关 #实测 9.2、9.3。
