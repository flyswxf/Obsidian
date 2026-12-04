---
状态: 第 2 轮已完成（S1 VQA-HAT 人体注意力对齐评测）
日期: 2026-12-02
研究线: "[[注意力可视化|注意力可视化复现]]"
基础: "[[GLIMPSE复现]]"
---

## 第 1 轮（2026-11-30 至 2026-12-01）：工具并入与 S0 通路验证

### 0 摘要

本轮把 GLIMPSE 并入共享基线库 `attn-xai-baselines`（不单独建仓），新增 `GlimpseExplainer` 与 Qwen2.5-VL 封装，在集群独立环境 `axb-glimpse` 完成 S0 单图 dry-run #实测 作业 582564。主结果：动态 `patch_grid=(15, 22)`、`n_layers=n_heads=28`，热图原始分数 min/max/mean/std = 11394.3/628280/163879/136020，21 维 `beta`，峰值显存 27374.9 MB，单图推理 3.92 s #实测 `logs/glimpse_smoke_582564.out`。首跑作业 581922 因环境缺 `accelerate` 而 `FAILED`（exit `1:0`），补装 `accelerate 1.15.0` 后重跑通过 #实测 `logs/glimpse_smoke_581922.out`。**S1（VQA-HAT 的 NSS／秩相关）、S2（忠实性 Del/Ins AUC）、S3（组件消融）未跑**；论文目标值 NSS $1.014\pm0.032$、秩相关 $0.250\pm0.008$ 为论文值，本轮未在集群测得 #文献 Zotero key ATGW7RFS。骨干为论文 Qwen2.5-VL-32B 的同族退化 7B，相对论文为已知偏差 #文献 同上。

### 1 目标与范围

- 目标：按原文设置复现 GLIMPSE 的人体注意力对齐（VQA-HAT 的 NSS／秩相关）与忠实性（Del/Ins AUC）实验，取得与论文同量级结果，并并入 `attn-xai-baselines` 作为一个可视化工具 #文献 Zotero key ATGW7RFS。
- 范围：本轮执行 S0（自实现 `glimpse` 包并单图 dry-run）；S1／S2／S3 未跑 #代码事实 [[GLIMPSE复现]] 变量矩阵节。
- 并入结论：GLIMPSE 复用 axb 的冻结契约层、解释器注册机制与 LLaVA 封装，冲突面小，**并入成功**（新增 `axb/explainers/glimpse.py`、`axb/models/qwen_vl.py`，未改 `axb/interfaces.py`）#代码事实 [[工具部署/GLIMPSE/部署|部署]]。

### 2 被复现方法与评测协议

GLIMPSE 给定图像与提问，先让 VLM 生成回答，再输出一张热图，标出逐 token 生成回答时依赖的图像区域 #文献 Zotero key ATGW7RFS。核心把「注意力」与「注意力对目标 logit 的梯度」逐头相乘再 ReLU，得到头图，据此估逐头权与逐层权，加性累积成相关性矩阵，最后按逐 token 置信度聚合 #代码事实 `axb/explainers/glimpse.py`：

$$G_l^h=\mathrm{ReLU}(g_l^h\odot A_l^h),\qquad R\leftarrow R+(I+\alpha_l E_l)R,\qquad \beta_t^{(V)}=\frac{p_t a_t}{\sum_k p_k a_k}$$

评测协议按原文：VQA-HAT 仅取**开放式问题**、且**至少 3 张标注图**的样本，把同一样本多张人类注视图逐像素平均成单张人类热图，逐样本算 NSS（$\theta=95$）与 Spearman，跨样本报告均值 ± 标准差 #文献 Zotero key ATGW7RFS；忠实性用 deletion／insertion AUC @5/15/30%（mean self-log-likelihood + 梯形积分）#代码事实 `repro/glimpse_eval.py`。

> [!warning] 口径与 iGOS++ 不可混用
> 此处 Del/Ins 为 GLIMPSE 口径（`axb.metrics.faithfulness`：mean self-log-likelihood + 5/15/30% 分档 + 梯形积分），与 [[Where-do-LVLMs-Look复现实验报告|Where 线]] 的官方单 AUC 口径不同，不可混用 #代码事实 `bridge_axb.py`。

### 3 数据与完整性核查

| 项 | 取值 | 依据 |
| --- | --- | --- |
| S0 输入 | 单图 `assets/cat_and_dog.jpg` | #实测 作业 582564 |
| 生成回答 | `A cat and a dog sit together on a grassy field under a tree, appearing to be companions.` | #实测 `logs/glimpse_smoke_582564.out` |
| 评测数据集 | VQA-HAT（仅开放式、≥3 标注图子集） | #文献 Zotero key ATGW7RFS |
| 数据集可获取性 | 本轮**未下载、未评测** | #实测 [[工具部署/GLIMPSE/部署|部署]] 已知问题 |
| 骨干 | Qwen2.5-VL-7B-Instruct（bf16） | #实测 同上 |
| 权重缓存 | `models--Qwen--Qwen2.5-VL-7B-Instruct`（约 16 GB） | #实测 同上 |

### 4 实验设置

| 项 | 取值 |
| --- | --- |
| 环境 | conda `axb-glimpse`（Python 3.10.22 / torch 2.5.1 / transformers 4.49.0 / numpy 1.26.4 / accelerate 1.15.0） |
| 骨干 | `Qwen/Qwen2.5-VL-7B-Instruct`（bf16，约 16 GB），`attn_implementation="eager"` |
| 节点 | `gpu` 分区 `gpu3`（A100-PCIE-40GB） |
| 代码 | `D:\code\attn-xai-baselines`，集群工作区 HEAD `444b903` |
| 参数 | `--lam 0.5 --depth-temp 0.2`（论文 Table 4 最佳配置），层选择 `all` |
| S0 首跑作业 | 581922（`glimpse-smoke`，`FAILED`，exit `1:0`，2026-11-30 14:32–14:36） |
| S0 重跑作业 | 582564（`glimpse-smoke`，`COMPLETED`，exit `0:0`，Elapsed 00:12:37，2026-11-30 20:05–20:17） |
| 单测 | `pytest tests/test_glimpse.py` 11 项通过（78.06 s） |

#实测 `logs/glimpse_smoke_581922.out` / `logs/glimpse_smoke_582564.out`；环境与参数见 [[工具部署/GLIMPSE/部署|部署]] 与 [[工具部署/GLIMPSE/工作流|工作流]]。

### 5 结果

#### 5.1 定性（S0 通路）

`examples/glimpse.py` 加载 Qwen2.5-VL 后单图推理成功：动态 `patch_grid` 推导、逐响应 token 反传、热图落盘（`out/cat_and_dog_glimpse.npz` / `.png`）均正常，通路跑通 #实测 作业 582564。

#### 5.2 全量定量（S0，单图）

| 项目 | 结果 |
| --- | --- |
| `patch_grid` | `(15, 22)`（`heatmap_shape=(15, 22)`，dtype `float32`） |
| `n_layers` / `n_heads` | 28 / 28 |
| 热图 min/max/mean/std | 11394.3 / 628280 / 163879 / 136020（原始分数，未归一化） |
| `beta` | 21 维（对应 21 个响应 token），首值 0.381 |
| 峰值显存 | 27374.9 MB（约 27.4 GB） |
| dry-run 推理耗时 | 3.92 s（单图，不含模型加载与 pytest） |

#实测 `logs/glimpse_smoke_582564.out`。

#### 5.3 与原文对照

| 来源 | NSS | 秩相关 |
| --- | --- | --- |
| 本轮 | 待测 | 待测 |
| 论文（VQA-HAT，Qwen2.5-VL-32B） | $1.014\pm0.032$ | $0.250\pm0.008$ |

#文献 Zotero key ATGW7RFS。本轮仅完成 S0 通路，**尚未在集群测得任何 NSS／秩相关数值**，故无对照；论文值为后续 S1 的目标量级。

### 6 讨论

本轮只验证通路：模型能加载、动态网格能推导、注意力梯度能取回、热图形态正常 #实测 582564。可在工程上得到的结论是：GLIMPSE 能并入 axb 既有契约（仅新增解释器与 Qwen 封装，未改接口），且逐 token 反传在 40GB 卡上单图可行，峰值约 27.4 GB #实测 同上。

威胁效度：骨干由论文 32B 退化为同族 7B，绝对数值不可直接比论文，只能比同模型内相对排序 #文献 Zotero key ATGW7RFS；S0 为单图、单样本，热图数值为原始分数未归一化，不构成定量结论。

### 7 结论

- GLIMPSE 成功并入 `attn-xai-baselines`，未单独建仓，冻结契约未改 #代码事实 [[工具部署/GLIMPSE/部署|部署]]。
- S0 单图 dry-run 通过：`patch_grid=(15, 22)`、`n_layers=n_heads=28`、21 维 `beta`、峰值显存 27374.9 MB #实测 作业 582564。
- 首跑 `FAILED` 根因为环境缺 `accelerate`，补装后重跑通过，属环境缺口非算法问题 #实测 作业 581922、582564。
- S1／S2／S3 未执行，论文 NSS／秩相关与忠实性数值尚未在本集群测得，待后续轮次 #文献 Zotero key ATGW7RFS。

### 8 产物与复现指引

| 产物 | 路径 |
| --- | --- |
| 代码仓 | `D:\code\attn-xai-baselines`（集群 `/public/home/yhhao/wyf/attn-xai-baselines`） |
| 新增解释器 | `axb/explainers/glimpse.py`、`axb/models/qwen_vl.py` |
| S0 入口 | `examples/glimpse.py`，产物 `out/cat_and_dog_glimpse.npz` / `.png` |
| VQA-HAT 评测驱动 | `repro/glimpse_eval.py`（S1 用，尚未运行） |
| 提交脚本 | `jobs/glimpse_smoke.sbatch` |
| 部署文档 | [[工具部署/GLIMPSE/部署|部署]]、[[工具部署/GLIMPSE/工作流|工作流]]、[[工具部署/GLIMPSE/README|README]] |

复现命令（集群仓根目录）：`sbatch jobs/glimpse_smoke.sbatch`；评测待 S1：`conda run --no-capture-output -n axb-glimpse python repro/glimpse_eval.py --limit 20 --out out/glimpse_vqa_hat.json`。产物不入库 #代码事实 `.gitignore`。

### 9 未知项与后续轮次

- 论文骨干 Qwen2.5-VL-32B（bf16 约 64 GB）集群单卡放不下且缺权重，本轮退化为 7B，只比同模型内相对排序 #文献 Zotero key ATGW7RFS。
- #猜想 头权重、层温、token 权重的取值论文未给全，`lam=0.5`／`depth_temp=0.2` 取自论文 Table 4，其余超参是否有更优取值未确认。
- VQA-HAT 的 HF id 与字段名随版本可能变化，`repro/glimpse_eval.py` 已做容错探测，实际可获取性与开放式筛选口径未验证 #文献 Zotero key ATGW7RFS。
- 后续轮次候选：S1 在 VQA-HAT 子集上算 NSS／秩相关复现表 2；S2 忠实性 Del/Ins AUC @5/15/30%（表 3）；S3 组件消融（token 权重／层权／传播深度，表 4）；补五个原文基线的序列级适配做相对对比。

## 第 2 轮（2026-12-02）：S1 VQA-HAT 人体注意力对齐评测

### 0 摘要

本轮构建 VQA-HAT 子集并跑通 S1 全量评测 #实测 作业 589061。数据集口径按原文：开放式问题（VQA v1.0 `answer_type=="other"`）+ ≥3 张标注图，同一样本多张注视图逐像素平均成单张人类热图，逐样本算 NSS（$\theta=95$）与 Spearman #文献 Zotero key ATGW7RFS。**子集共 661 条**（去重 image_id 408 个）#实测 `manifest_val.jsonl`。全量评测作业 589061 于 2026-12-02 14:12–15:03 实跑后 `COMPLETED`（exit `0:0`，Elapsed 00:50:32）#实测 `logs/glimpse_full_589061.out`。主结果：**NSS $0.736\pm0.780$、秩相关 $0.146\pm0.161$**（n=661）#实测 `out/glimpse_vqa_hat.json`。对照论文 Qwen2.5-VL-32B 的 NSS $1.014\pm0.032$、秩相关 $0.250\pm0.008$ #文献 同上，本轮 7B 退化的绝对值偏低，排序趋势一致（皆为正值），与「只比同模型内相对排序」的既定口径一致。期间定位并修复了一个显存问题（视觉塔梯度断连，见 4.3），修复不改变数值。

### 1 目标与范围

- 目标：在 VQA-HAT 上取得人体注意力对齐指标 NSS（$\theta=95$）与 Spearman，与论文对照 #文献 Zotero key ATGW7RFS。
- 范围：本轮执行 S1（VQA-HAT 全量 661 条）；S2（Del/Ins AUC）、S3（组件消融）与五个原文基线的序列级适配未跑 #代码事实 [[GLIMPSE复现]] 变量矩阵节。

### 2 数据与完整性核查

| 项 | 取值 | 依据 |
| --- | --- | --- |
| 注视图 | `vqa_hat/val/vqahat_val/`（4122 张 = 1374 问题 × 3 标注） | #实测 [[工具部署/GLIMPSE/工作流|工作流]] 2.1 |
| 问答/标注 | VQA v1.0 val（`OpenEnded_mscoco_val2014_questions.json` / `mscoco_val2014_annotations.json`） | #实测 同上 |
| 图像 | COCO val2014 子集（408 张） | #实测 同上 |
| 子集口径 | 开放式 + ≥3 标注图 | #文献 Zotero key ATGW7RFS |
| 子集规模 | **661** 条（去重 image_id 408） | #实测 `manifest_val.jsonl` |
| 就位检查 | `missing_images=0`、`missing_gaze=0` | #实测 登录节点预检 |

### 3 实验设置

| 项    | 取值                                                                                |
| ---- | --------------------------------------------------------------------------------- |
| 环境   | conda `axb-glimpse`（torch 2.5.1+cu124 / transformers 4.49.0 / numpy 1.26.4）       |
| 骨干   | `Qwen/Qwen2.5-VL-7B-Instruct`（bf16），`attn_implementation="eager"`                 |
| 节点   | `gray_gpu` 分区 `gpu13`（A100-PCIE-40GB）                                             |
| 参数   | `--lam 0.5 --depth-temp 0.2`（论文 Table 4），层选择 `all`，`theta=95`，`min_annotations=3` |
| 代码   | 集群工作区 HEAD `4b7179e`                                                              |
| 评测作业 | 589061（`COMPLETED`，exit `0:0`，Elapsed 00:50:32，2026-12-02 14:12–15:03）            |
| 修复提交 | `c2e01fc`（逐样本释放显存）、`4b7179e`（视觉塔梯度断连）                                             |

#实测 `logs/glimpse_full_589061.out`；环境与流程见 [[工具部署/GLIMPSE/工作流|工作流]]。

### 4 结果

#### 4.1 全量定量（S1）

| 指标 | 结果（n=661） |
| --- | --- |
| NSS（$\theta=95$） | $0.736\pm0.780$ |
| Spearman 秩相关 | $0.146\pm0.161$ |
| 逐样本记录 | `records` 含 `index/ref/question/response/grid/n_annotations/nss/spearman` |
| 峰值显存（修复后） | 22.16 GiB |
| 总耗时 | 00:50:32（含模型加载；逐样本 ~4 s） |

#实测 `out/glimpse_vqa_hat.json`、`logs/glimpse_full_589061.out`。

#### 4.2 与原文对照

| 来源 | 骨干 | NSS | 秩相关 |
| --- | --- | --- | --- |
| 本轮 | Qwen2.5-VL-7B | $0.736\pm0.780$ | $0.146\pm0.161$ |
| 论文（VQA-HAT） | Qwen2.5-VL-32B | $1.014\pm0.032$ | $0.250\pm0.008$ |

#文献 Zotero key ATGW7RFS。两指标本轮均为正且同号，方向与论文一致；绝对值低于论文，主因骨干由 32B 退化为同族 7B #文献 同上。本轮仅得 GLIMPSE 自身数值，**尚未算五个原文基线**，故「GLIMPSE 优于基线」的相对结论待补基线后判定 #代码事实 [[GLIMPSE复现]]。

#### 4.3 显存问题诊断与修复（过程记录）

S1 全量前后连跑三版作业，逐步定位单样本显存问题 #实测：

| 作业 | 版本 | 终态 | 关键现象 |
| --- | --- | --- | --- |
| 585399 | 初版 | `FAILED` | 前 4 样本正常，第 5 样本 OOM；**跨样本累积** |
| 588306 | 加逐样本释放（探针 `LIMIT=6`） | `COMPLETED` | 样本间 `mem alloc` 恒定 15.46 GiB，累积消除；但单样本峰值仍 38.77 GiB |
| 588377 | 全量 661 | `FAILED` | 样本 [116] 反传 OOM（`allocated 38.77 GiB`），**单样本峰值顶格** |
| 589053 | 视觉塔断梯度（`LIMIT=6`） | `COMPLETED` | 峰值 38.77 → **21.94 GiB**，逐位数值不变 |
| 589061 | 视觉塔断梯度（全量 661） | `COMPLETED` | 峰值 22.16 GiB，**NSS $0.736\pm0.780$、秩相关 $0.146\pm0.161$** |

根因：`attn_implementation="eager"` 加载**整个模型（含视觉塔）**，视觉塔逐层 eager 注意力矩阵会为反传被保存；而 GLIMPSE 契约只需 **LM 侧**注意力梯度，反传无需穿过视觉编码器 #代码事实 `axb/explainers/glimpse.py`。修复：`axb/models/qwen_vl.py` 的 `run()` 在 `require_grad=True` 时置 `self.model.visual.requires_grad_(False)`，断开视觉塔梯度（提交 `4b7179e`）；验证作业 589053 的 6 条样本 NSS／Spearman 与修复前**逐位相同**，证明修复不改变方法。细节见 [[工具部署/GLIMPSE/工作流|工作流]] 2.5。

### 5 讨论

- 本轮把 S1 从「未下载、未评测」推进到**全量 661 条测得数值** #实测 作业 589061。
- 两指标均落在正值区间，与论文方向一致；绝对值受 7B 退化影响偏低 #文献 Zotero key ATGW7RFS。
- 工程结论：GLIMPSE 逐生成 token 反传在 A100-40GB 上，**只需断开视觉塔梯度**即可把单样本峰值从 38.77 GiB 降到 ~22 GiB，跨样本不累积，全量 661 条可在约 50 分钟跑完 #实测 589053、589061。
- 威胁效度：骨干 7B ≠ 论文 32B，绝对数值不可直接比论文；未算五个基线，「优于基线」的相对结论待补 #代码事实 [[GLIMPSE复现]]。

### 6 结论

- S1 全量完成：VQA-HAT 子集 661 条，**NSS $0.736\pm0.780$、秩相关 $0.146\pm0.161$** #实测 作业 589061、`out/glimpse_vqa_hat.json`。
- 论文对照（Qwen2.5-VL-32B）：NSS $1.014\pm0.032$、秩相关 $0.250\pm0.008$；本轮方向一致、绝对值因骨干退化偏低 #文献 Zotero key ATGW7RFS。
- 显存问题已定位并修复（视觉塔梯度断连，提交 `4b7179e`），修复逐位不改数值 #实测 589053。
- 待办：S2 忠实性、S3 组件消融、五个原文基线的序列级适配与相对对比 #代码事实 [[GLIMPSE复现]]。

### 7 产物与复现指引

| 产物 | 路径 |
| --- | --- |
| 评测驱动 | `repro/glimpse_eval.py`（`--manifest` / `--out` / `--limit`） |
| 提交脚本 | `jobs/glimpse_eval.sbatch`（`MANIFEST` / `OUT` / `LIMIT` 可覆盖） |
| 结果 JSON | 集群 `out/glimpse_vqa_hat.json`（`nss_mean/std`、`spearman_mean/std`、`records`） |
| 全量日志 | 集群 `logs/glimpse_full_589061.out` / `.err` |
| 流程文档 | [[工具部署/GLIMPSE/工作流|工作流]]（2.5 显存修复） |

复现命令（集群仓根目录）：`sbatch jobs/glimpse_eval.sbatch`（全量）；`LIMIT=6 sbatch jobs/glimpse_eval.sbatch`（冒烟）。产物不入库 #代码事实 `.gitignore`。

### 8 未知项与后续轮次

- 骨干 7B ≠ 论文 32B，绝对数值不可直接比论文，只比同模型内相对排序 #文献 Zotero key ATGW7RFS。
- 未算五个原文基线（Raw Attention、Attention Rollout、Grad-CAM、TMME vanilla、TMME last-12l），「GLIMPSE 优于基线」的相对结论待补 #代码事实 [[GLIMPSE复现]]。
- S2 忠实性 Del/Ins AUC @5/15/30%（表 3）、S3 组件消融（表 4）未跑。
- #猜想 头温／层温／token 权重是否最优未确认，本轮沿用论文 Table 4 的 `lam=0.5`／`depth_temp=0.2`。
