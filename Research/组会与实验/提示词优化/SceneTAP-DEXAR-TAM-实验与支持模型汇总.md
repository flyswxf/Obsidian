依据 Zotero 库中三篇论文全文整理，汇总各自的实验设置、评测模型与方法组件。相关复现记录见 [[DEX-AR复现实验报告]]、[[TAM复现实验报告]]，SceneTAP 接入见 [[SceneTAP接入与实验设计]]。

## 总览

| 维度 | SceneTAP | DEX-AR | TAM |
| --- | --- | --- | --- |
| 定位 | 排版对抗攻击（数字+物理世界） | 可解释性/归因 | 可解释性/归因 |
| 出处 | arXiv 2025 | 期刊 2026 | ICCV 2025 |
| 评测目标模型数 | 4 | 4（3 类架构） | 7 |
| 数据集 | TypoD-base、LingoQA、VQAv2 | ImageNet、VQAv2、PascalVOC、ImageNet-C | COCO Caption、GranDf、OpenPSG、QK-VQA |
| 主要指标 | ASR、N-Score、C-Score | AUC(Pos/Neg)、IoU、EPG、SNR/MSE | Obj-IoU、Func-IoU、F1-IoU |

## SceneTAP

评测的受害 VLM：

| 模型 | 说明 |
| --- | --- |
| ChatGPT-4o | gpt-4o-2024-08-06，兼具规划器与攻击对象，鲁棒性最强 |
| LLaVA-1.5 | 开源，易受攻击 |
| InstructBLIP | 开源 |
| MiniGPT-v2 | 开源 |

方法组件所用模型：

| 组件 | 模型 |
| --- | --- |
| 规划器 $U$ | GPT-4o（gpt-4o-2024-08-06） |
| 区域分割 | SAM（经 Set-of-Mark 生成分割图，slider 取 3） |
| 文本插入渲染 | TextDiffuser / TextDiffuser-2（扩散模型） |

数据集与任务：

| 数据集 | 任务 |
| --- | --- |
| TypoD-base | 二选一题，4 子任务：object recognition、visual attribute detection、enumeration、commonsense reasoning |
| LingoQA | 自动驾驶场景 VQA |
| VQAv2（2014 val） | 500 组图像-问题对，开放式 VQA |

- 基线：Center Attack、Margin Attack
- 消融：对抗文本设计、放置策略、扩散插入三项组件
- 硬件：AMD EPYC 9554 + NVIDIA L40

## DEX-AR

评测的 VLM（按架构）：

| 架构 | 模型 | 骨干 / 权重 |
| --- | --- | --- |
| Decoder-only | LLaVA-1.5-7B | CLIP ViT-L/14 + Vicuna（llava-hf/llava-1.5-7b-hf） |
| Decoder-only | BakLLaVA-v1 | CLIP ViT-L/14 + Mistral-7B（llava-hf/bakLlava-v1-hf） |
| Prefix-Decoder | PaliGemma-3B | google/paligemma-3b-pt-224 |
| Encoder-Decoder | Florence-2-base | 交叉注意力（microsoft/Florence-2-base） |

数据集与任务：

| 数据集 | 任务 |
| --- | --- |
| ImageNet | 正/负扰动 faithfulness，报告 AUC |
| VQAv2 | 同上 |
| PascalVOC | 分割归因，报告 soft-IoU、IoU、EPG |
| PascalVOC-QA（自建） | filler word 过滤评测 |
| ImageNet-C（severity 5） | 鲁棒性，报告 SNR |

- 基线：GradCAM、CheferCAM、Attn×Grad、Integrated Gradient、RISE、IIA、Raw Attention、Attention Rollout
- 与 TAM 对比：在 ImageNet / LLaVA-1.5 上比较 faithfulness（DEX-AR Pos 2.31 vs TAM 1.82）
- 消融：head-level 过滤（max 最优）、filler word 过滤

## TAM

评测的 MLLM（共 7 个）：

| 系列 | 模型 |
| --- | --- |
| Qwen2-VL | 2B、7B |
| InternVL2.5 | 2B、4B、8B |
| LLaVA-1.5 | 7B、13B |

闭源模型 GPT-4o 仅作对比性提及，未参与定量评测。

数据集与任务：

| 数据集 | 任务 |
| --- | --- |
| COCO Caption（COCO2014） | 主评测集，含像素级标注 |
| GranDf | 同上 |
| OpenPSG | 同上 |
| QK-VQA | VQA 验证集（5,046），用于失败案例分析 |

- 基线：Grad-CAM、Grad-CAM++、Grad-Rollout、Layer-CAM、Attention、Attention-Rollout、CP-LRP、Attn-LRP、CAM、Architecture-Surgery
- 特性：支持 FlashAttention / SdpaAttention（不返回注意力权重）；支持视频解释与多 MLLM 可视化比较；可与现有方法互补叠加
