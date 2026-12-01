---
状态: 第 1 轮已完成（工具并入与 S0 通路验证）
日期: 2026-12-01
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
