iGOS++ 是 "Where do Large Vision-Language Models Look at when Answering Questions?"（arXiv:2503.13891）的官方方法：给定一张图与一个开放式提问，先让 LVLM 贪心生成回答，再优化一张掩码，使按掩码删除图像区域时回答中关键词的预测概率下降最快（删除分低）、按掩码插入时上升最快（插入分高），据此定位回答所依赖的图像区域。方法内核为「掩码优化 + 删除/插入指标」，不改写，直接沿用官方仓 `methods.py` / `methods_helper.py`。

本复现以官方仓为内核，另建独立仓 `D:\code\LVLM_Interpretation` 承载集群入口与桥接层，并以**只读**方式消费基线库 `D:\code\attn-xai-baselines`（axb）的解释器，把官方 iGOS++ 与 axb 的 Grad-CAM / T-MM / IIA 放在同一张图上对照。骨干固定 LLaVA-1.5-7b，数据集取 HF `xiaoying0505/LVLM_Interpretation`（保留 MMVP / MMStar / CV-Bench，去选项转开放式）。

## 工具组成

- **官方 iGOS++ 内核**：`methods.py`（`iGOS_pp`）、`methods_helper.py`（`metric` / `interval_score` / `integrated_gradient`），只读不改 #代码事实 `methods.py`、`methods_helper.py`。
- **独立仓 `D:\code\LVLM_Interpretation`**：官方仓全部代码 + 自建集群入口与桥接层。
- **`bridge_axb.py`（自建桥接层）**：官方线（LLaVA 通路 + 官方可微前向）与 axb 基线解释器并列对照，见下。
- **`jobs/`（自建）**：`setup_env.sh`（建环境）、`download_models.py` / `download_models.sh`（下权重）、`make_samples.py`（取样）、`s0_llava.sbatch`（官方 S0）、`bridge_s0.sbatch`（桥接 S0）。
- **axb 基线库**：`pip install -e /public/home/yhhao/wyf/attn-xai-baselines` 只读安装，提供 `LlavaWrapper` 与 `gradcam` / `tmme` / `iia` 解释器 #代码事实 `jobs/setup_env.sh`、`bridge_axb.py`。

## Del/Ins 口径

删除分、插入分**一律走官方 `methods_helper.metric()`** #代码事实 `bridge_axb.py`：对每个关键词 token 位置取 softmax 概率再求均值 $s=\frac{1}{|K|}\sum_{k\in K}p_k$；对掩码排序后按等步长逐格删除（或插入），用原图与模糊基线归一化 $\tilde s=\frac{s-s_{\text{blur}}}{s_{\text{og}}-s_{\text{blur}}}$；全跨度累加后除以像素数，得到单条 AUC。基线热图重采样到 `--size` 后也喂回同一 `metric()`，保证与官方 iGOS++ 同口径 #代码事实 `methods_helper.py`。

**不得**改用 axb 的 `axb.metrics.faithfulness`：那是 GLIMPSE 口径（mean self-log-likelihood + 5/15/30% 分档 + 梯形积分），与官方删除/插入口径不可混用 #代码事实 `bridge_axb.py`。

## 关键函数

| 函数 / 对象 | 位置 | 作用 |
| --- | --- | --- |
| `iGOS_pp` | `methods.py` | 主入口：NAG/LS 优化双掩码，综合删/插积分梯度与 L1/TV/L2 正则 |
| `metric` | `methods_helper.py` | 删除/插入单 AUC（官方口径） |
| `score_output` | `methods_helper.py` | 关键词位置 softmax 概率均值 |
| `interval_score` / `integrated_gradient` | `methods_helper.py` | 间隔采样积分梯度 |
| `get_initial` | `utils.py` | 生成初始掩码 |
| `find_keywords` | `utils.py` | 依 logit 下降选关键词 token |
| `pred_probs` | `utils.py` | 可微前向取关键词 token 概率 |
| `compute_axb_heatmaps` | `bridge_axb.py` | 阶段一：axb 模型逐样本算基线热图后释放显存 |
| `resample_to_mask` | `bridge_axb.py` | 热图双线性重采样到官方 `--size` |
| `process_one` | `bridge_axb.py` | 阶段二：官方 iGOS++ 与基线同口径算 Del/Ins |

桥接分两阶段规避显存：先加载 axb 模型（HF `llava-hf/llava-1.5-7b-hf`）算好基线热图并缓存、随后释放；再加载官方模型（`liuhaotian/llava-v1.5-7b`）在官方 `metric()` 内同时消费两路掩码 #代码事实 `bridge_axb.py`。

环境、权重与兼容性坑见[[部署]]，从代码同步到 S0 / 桥接的运行顺序见[[工作流]]；实验目标与判据见实验规划 [[Where-do-LVLMs-Look复现]]（Zotero key `VAI8N77N`），基线来源见[[注意力可视化基线工具]]。
