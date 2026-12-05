GLIMPSE（Gradient-weIghted Layer-wise aMplification of attention Paths for Saliency Estimation）是面向大型生成式视觉语言模型（VLM）的跨模态可解释性方法。给定一张图与一个提问，它先让模型生成回答，再输出一张热图，标出模型在**逐 token 生成回答时**依赖了图像哪些区域。方法内核把「注意力」与「注意力对目标 logit 的梯度」逐头相乘再 ReLU，得到头图 $G_l^h=\mathrm{ReLU}(g_l^h\odot A_l^h)$；据此估出逐头权重 $w_l^h$ 与逐层权重 $\alpha_l$（由梯度 $L_1$ 范数与深度先验共同决定）；再按**加性累积** $R\leftarrow R+(I+\alpha_l E_l)R$ 把逐层图复合进一条相关性矩阵 $R$，最后用逐生成 token 的置信度 $\beta_t^{(V)}$ 把 $R$ 的图像列聚合成一张 $(g_h,g_w)$ 热图。相对纯注意力或纯梯度基线，GLIMPSE 同时利用两个信号，是本项目「注意力可视化基线工具」中的主力方法。

本工具并入共享基线库 `D:\code\attn-xai-baselines`（不单独建仓），复用其冻结契约层与 LLaVA 封装，并新增 Qwen2.5-VL 封装与 VQA-HAT 评测驱动。本地 8 GB 显存装不下任何 VLM，全流程走 centos7-lab 集群 Slurm。

## 工具组成

- **`GlimpseExplainer`（`axb/explainers/glimpse.py`）**：按论文 arXiv:2506.18985 逐式自实现的解释器，`@register_explainer`，`name="glimpse"`，构造参数 `lam=0.5`、`depth_temp=0.2`、`layers="all"`。
- **`QwenVLWrapper`（`axb/models/qwen_vl.py`）**：Qwen2.5-VL 的 `VLMWrapper` 实现，动态分辨率下由 `image_grid_thw` 与 `spatial_merge_size` 推导 patch 网格。
- **`LlavaWrapper`（`axb/models/vlm.py`）**：既有 LLaVA-1.5 封装，作为 GLIMPSE 的骨干无关性对照，行为未改。
- **`examples/glimpse.py`**：单图 S0 dry-run，最快肉眼验证入口。
- **`repro/glimpse_eval.py`**：VQA-HAT 上的 NSS / Spearman 评测驱动。
- **`jobs/glimpse_smoke.sbatch`**：Slurm 提交脚本，先跑单测再跑 dry-run。

## 关键函数

| 函数 / 对象 | 位置 | 作用 |
| --- | --- | --- |
| `GlimpseExplainer.explain` | `axb/explainers/glimpse.py` | 主入口：逐响应 token 反传 → 头图 → 层权 → 加性累积 → β 加权聚合，返回 `Explanation` |
| `head_maps` | 同上 | 论文步骤 1：`(H,S,S)` 注意力与梯度 → 头图 `G`、头权 `w`、层图 `E_l` |
| `layer_weights` | 同上 | 论文步骤 2：逐层梯度 $L_1$ 范数 × 深度先验 → $\alpha_l$ |
| `accumulate_relevance` | 同上 | 论文步骤 3：加性累积 $R\leftarrow R+(I+\alpha_l E_l)R$ |
| `token_beta_weights` | 同上 | 论文步骤 4：$\beta_t^{(V)}=p_t a_t/\sum_k p_k a_k$ 置信度加权 |
| `_on_path_target` | 同上 | 契约缺口修复：`attn[0]` 视图回退到其 `_base` 反传 |
| `QwenVLWrapper.run` | `axb/models/qwen_vl.py` | 前向取注意力 / logits / hidden_states，动态推导 `patch_grid` |
| `_derive_patch_grid` | 同上 | 由 `image_grid_thw` 与 `spatial_merge_size` 推导 $(g_h,g_w)$ 并做运行时断言 |
| `evaluate` | `repro/glimpse_eval.py` | 逐样本算 NSS（$\theta=95$）与 Spearman 并汇总 |

## `GlimpseExplainer.explain` 的五个步骤

```text
1. wrapper.run(image, question, response=..., require_grad=True) → ForwardRun
   取 attentions (H,S,S)、logits (S,V)、image/prompt/response_positions
2. 逐响应 token（绝对位置 p，预测位 q=p-1）：
   目标标量 z = logits[q, input_ids[p]]，对每层注意力反传得 g_l^h
3. 步骤 1：G_l^h=ReLU(g_l^h⊙A_l^h) → w_l^h=softmax_h((1/λ)ΣG/ΣReLU(g)) → E_l=行归一化(Σ_h w_l^h G_l^h)
   步骤 2：g_l=‖Σ_h g_l^h‖_1，s_l=softmax_l(λ_d(l+1))，α_l∝g_l s_l
   步骤 3：R←I_N；逐层 L_l=I_N+α_l E_l；R←R+L_l R
4. 步骤 4：a_t=mean_{i∈P}R[q,i]，p_t=softmax(logits[q])[id]，β_t^(V)=p_t a_t/Σ_k p_k a_k
5. 步骤 5：R̃^V=Σ_t β_t^(V)·R[q,V] → to_grid((gh,gw))，原始分数不归一化
```

层选择默认 `"all"`（全层加性累积，论文 baseline）；`lam=0.5`、`depth_temp=0.2` 取自论文 Table 4 的最佳配置。头温、深度温、全层的口径与逐式推导见 `docs/specs/glimpse.md`。Qwen2.5-VL 的动态网格与图像 token 定位见 `docs/specs/qwen_vl.md`。

## 相关笔记

- 环境版本、依赖、权重缓存与兼容性坑：[[部署]]
- 从代码同步到单图 dry-run、再到 VQA-HAT 评测的运行顺序：[[工作流]]
- 方法出处、逐步公式与相对论文的偏差：实验计划 [[GLIMPSE复现]]（Zotero key `ATGW7RFS`）
- 所在基线库：[[AXB/README|axb]]（GLIMPSE 已并入共享库，库内另有 DEX-AR 等逐 token 生成的可解释性方法）
