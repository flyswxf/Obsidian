axb（attn-xai-baselines）是面向 decoder-only 生成式视觉语言模型（VLM）的**注意力归因基线库**：把多个「给定图文 → 输出模型关注了图像哪些区域」的可解释性方法收进同一套冻结契约，共用模型封装、热图口径与指标，供各复现行横向对比。

本库是共享基线仓（本地 `D:\code\attn-xai-baselines`），DEX-AR 已并入其中，不再单独建仓。SceneTAP 攻击归因工作流通过 `PYTHONPATH` 直接引用本库的 `axb.models.vlm` 与 `axb.interfaces`，见 [[SceneTAP/工作流|SceneTAP]]。

> [!note] 实际可用性
> 库内基线解释器在攻击归因场景下效果不佳，**当前实际可用、并已接入端到端链路的只有 DEX-AR**，其余方法仅作对照。

## 工具组成

| 层 | 模块 | 内容 |
| --- | --- | --- |
| 契约 | `axb/interfaces.py` | 只读冻结契约：数据结构、协议、注册表、共享工具 |
| 解释器 | `axb/explainers/` | 各方法一个模块，导入即注册 |
| 模型封装 | `axb/models/` | LLaVA-1.5 的统一 `VLMWrapper` 实现 |
| 指标 | `axb/metrics/` | 人类注视对齐（NSS／Spearman）与忠实性（Deletion／Insertion AUC） |
| 示例 | `examples/` | 各方法单图 dry-run |
| 测试 | `tests/` | 假封装驱动的解析单测 |
| 提交 | `jobs/` | 各环境 Slurm 冒烟脚本 |
| 规格 | `docs/specs/` | 逐方法正式规格（公式、层头选择、相对论文偏差） |

## 解释器（`axb/explainers/`）

| 方法 | 模块 | 注册名 | 关键构造参数 | 出处 |
| --- | --- | --- | --- | --- |
| DEX-AR | `dexar.py` | `dexar` | `layer_index=-10`, `top_k_img=1`, `top_k_text=1` | Bousselham 2026，arXiv:2603.06302 |
| Raw Attention | `raw_attention.py` | `raw_attention` | `layers="all"` | 序列级平均口径 |
| Attention Rollout | `rollout.py` | `rollout` | `layers="all"`, `add_residual=True` | Abnar & Zuidema 2020，arXiv:2005.00928 |
| Grad-CAM | `gradcam.py` | `gradcam` | `layers=-2`, `target="logit"`, `relu=True` | Selvaraju 2017，arXiv:1610.02391 |
| TMME / T-MM | `tmme.py` | `tmme` | `layer_range=None`, `last_k=12`, `apply_normalization=True` | Chefer 2021，arXiv:2103.15679 |
| IIA | `iia.py` | `iia` | `layers="all"`, `add_residual=True`, `relu=True` | Barkan 2023，arXiv:2310.18585 |

DEX-AR 为自回归 VLM 的动态注意力归因方法，也是当前可用方法；其余为被论文引用的对比基线。IIA 因契约无「注入插值注意力」入口，退化为单步 Gradient Rollout，偏差记入 `Explanation.meta` 与 `docs/specs/iia.md`。

按注册名实例化解释器：

```python
from axb.interfaces import get_explainer

explainer = get_explainer("dexar", layer_index=-10)
```

## 模型封装（`axb/models/`）

| 对象 | 模块 | 作用 |
| --- | --- | --- |
| `LlavaWrapper` / `build_wrapper` | `vlm.py` | LLaVA-1.5-7B 封装：`eager` + fp16，图像 token 网格 $576=24\times24$；`lens_logits` 提供 logit lens |
| `resolve_device` / `load_model` | `loader.py` | 设备解析与统一加载入口 |

## 指标（`axb/metrics/`）

| 函数 | 模块 | 作用 |
| --- | --- | --- |
| `nss` / `spearman` / `gaze_threshold_mask` / `rankdata` | `alignment.py` | 人类注视对齐：NSS（$\theta=95$）与逐像素 Spearman 秩相关 |
| `deletion_insertion_auc` / `BASELINE_CHOICES` | `faithfulness.py` | 忠实性：删除／插入曲线 AUC（`fractions=(0.05,0.15,0.30)`，`baseline="blur"`） |

## 冻结契约（`axb/interfaces.py`）

契约只定义数据结构、协议与共享工具，不含算法；所有方法实现必须遵守，使各复现行共用同一套热图与指标口径。

- **数据类**：`ModelInputs`（输入张量与各模态位置索引 + `patch_grid`）、`ForwardRun`（保留计算图的注意力／`hidden_states`／`logits`）、`Explanation`（$(g_h,g_w)$ 原始分数图 + `meta` 溯源）。
- **协议**：`VLMWrapper`（`generate` / `run(require_grad=)`）、`Explainer`（`name` / `SPEC` / `explain`）。解释器统一签名 `explain(wrapper, image, question) -> Explanation`，只产出原始分数图，不归一化、不落盘。
- **注册表**：`register_explainer` / `get_explainer` / `list_explainers`。
- **共享工具**：`to_grid`（一维 patch 分数 → $(g_h,g_w)$，行优先）、`sequence_level_mean`（$(T,g_h,g_w)$ → 按响应 token 平均）、`minmax_normalize`（仅供可视化与需归一化的指标）。
- 分辨率一律由 `wrapper.patch_grid` 决定，图像 token 数 $K=g_h g_w$；序列级适配即逐生成 token 各得一张图后按响应 token 平均。

## 相关笔记

- 环境、依赖、权重缓存与同步拓扑：[[部署]]
- 从代码同步到单图 smoke、再到指标评测：[[工作流]]
- 研究线规划与方法选型：[[注意力可视化基线工具]]
