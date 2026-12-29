依据 Zotero 库中四篇论文全文整理，汇总各自的实验设置、评测模型与方法组件。相关复现记录见 [[DEX-AR复现/实验报告/第1轮]]、[[TAM复现/实验报告/第1轮]]，SceneTAP 接入见 [[SceneTAP接入与实验设计]]。

## 总览

| 维度 | SceneTAP | DEX-AR | TAM | HardPatch |
| --- | --- | --- | --- | --- |
| 定位 | 排版对抗攻击（数字+物理世界） | 可解释性/归因 | 可解释性/归因 | hard-label 对抗补丁攻击 |
| 出处 | arXiv 2025 | 期刊 2026 | ICCV 2025 | Pattern Recognition 2026（arXiv 2611.34467） |
| 评测目标模型数 | 4 | 4（3 类架构） | 7 | 4 主测 + 4 扩展 |
| 数据集 | TypoD-base、LingoQA、VQAv2 | ImageNet、VQAv2、PascalVOC、ImageNet-C | COCO Caption、GranDf、OpenPSG、QK-VQA | MS-COCO、ImageNet、DALL-E |
| 主要指标 | ASR、N-Score、C-Score | AUC(Pos/Neg)、IoU、EPG、SNR/MSE | Obj-IoU、Func-IoU、F1-IoU | 输出语义相似度（Tar ↑ / Untar ↓） |

## SceneTAP

评测的受害 VLM：

| 模型           | 说明                                 |
| ------------ | ---------------------------------- |
| ChatGPT-4o   | gpt-4o-2024-08-06，兼具规划器与攻击对象，鲁棒性最强 |
| LLaVA-1.5    | 开源，易受攻击                            |
| InstructBLIP | 开源                                 |
| MiniGPT-v2   | 开源                                 |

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

| 架构              | 模型              | 骨干 / 权重                                             |
| --------------- | --------------- | --------------------------------------------------- |
| Decoder-only    | LLaVA-1.5-7B    | CLIP ViT-L/14 + Vicuna（llava-hf/llava-1.5-7b-hf）    |
| Decoder-only    | BakLLaVA-v1     | CLIP ViT-L/14 + Mistral-7B（llava-hf/bakLlava-v1-hf） |
| Prefix-Decoder  | PaliGemma-3B    | google/paligemma-3b-pt-224                          |
| Encoder-Decoder | Florence-2-base | 交叉注意力（microsoft/Florence-2-base）                    |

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

## HardPatch

评测的受害 LVLM（主测 4 个，均 CLIP 视觉系）：

| 模型 | 语言端 | 说明 |
| --- | --- | --- |
| BLIP-2 | OPT-2.7B | 主基准 |
| MiniGPT-4 | LLaMA 2-7B-Chat | 主基准 |
| LLaVA-1.5 | Vicuna-7B | 主基准 |
| InstructBLIP | Vicuna-7B | 主基准 |

扩展验证（表 3/4/16，证明非 CLIP 编码器与闭源 API 同样中招）：

| 模型 | 类型 | HardPatch 得分 |
| --- | --- | --- |
| Qwen2-VL | 开源，异质视觉编码器 | 0.814 |
| Intern-VL | 开源，异质融合策略 | 0.798 |
| GPT-4v | 闭源 API | 0.759 |
| Claude-3.5 | 闭源 API | 0.772 |

方法组件所用模型：

| 组件 | 模型 |
| --- | --- |
| 输出文本语义相似度 $\text{Sim}(\cdot)$ | CLIP 文本编码器（Radford et al. 2021，沿用 MF 惯例；具体 checkpoint 未写明，推测 ViT-B/32）；消融换 SentenceTransformer 仅 ±0.006 |

数据集与任务（三数据集均覆盖分类 / 描述 / VQA）：

| 数据集 | 任务 |
| --- | --- |
| MS-COCO（沿用 [37] 构造） | 三任务主评测 |
| ImageNet（沿用 [29] 构造） | 三任务主评测 + 扩展模型验证 |
| DALL-E（GPT-4 提示生成图像 + 随机 QA 对） | 三任务 |

- 基线：MF-it/ii/ii+it、QueryAtt、Qeba、AT-PGD、AT-CW、Adv. Patch、Anydoor；设定横向对比含 PGD/C&W/GrayAttack/NES/Global Noise
- 实现：$M=49$（7×7）、$T=100$、$K=200$、$\tau_1=0.8$、$\tau_2=0.6$、最多 4 块补丁、$\epsilon=16/255$（对比表用 8/255）；8×H100
- 代码：暂未开源（PDF 与作者主页均无仓库链接，主页其他工作均有 Code 按钮）
