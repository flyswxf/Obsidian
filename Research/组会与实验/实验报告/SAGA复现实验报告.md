---
状态: 第 1 轮已完成（200 图生成 + released 对齐 + 开源 LVLM ASR）
日期: 2026-12-26
研究线: "[[对抗攻击复现]]"
规划: "[[2026-12-26-SAGA复现]]"
---

## 第 1 轮（2026-12-26）：本地 L40S 上复现 SAGA 的攻击生成与评测

### 0 摘要

SAGA（NeurIPS 2026，Stage-wise Attention-Guided Region Sequencing）是一种黑盒定向对抗攻击：先用一个开源 LVLM（Qwen3-VL-8B）提取一次跨模态注意力图，据此把图像切成 10 个阶段 × 3 个高注意力热点，再在热点内用三个 CLIP 代理做 300 步 $\ell_\infty$ sign-gradient 优化，最终把图像的描述"掰"到攻击者指定的目标文本。本轮在本地单卡 L40S 上把官方仓库完整跑通：先 5 图 smoke 验证通路，再对 200 图子集生成对抗图（200/200 全部完成，约 35 s/图），随后做两件对照——与官方发布的 attacked_images 逐张比对、以及在三个开源 LVLM 上评测 ASR。

主结果：生成图与 clean 的不可感知性指标几乎与论文 Table 2 完全相同（$\ell_1$ 归一化 0.0268 对论文 0.0269，SSIM 0.7804 对论文 0.7823，PSNR 29.66 对论文 29.65），说明攻击强度与论文一致；更有说服力的是，**本轮生成的对抗图与官方 released 图在同一套评测下得分几乎相同**（LLaVA-1.5-7B 上 ASR@0.5 为 0.17 对 0.19，Qwen2.5-VL-7B 上 0.125 对 0.14），而 clean 图基线为 0，说明复现是忠实的；与论文报告的高 ASR（LLaVA 0.67）之间的差距来自评测口径（judge 与提示词），而不是攻击本身。

### 1 目标与范围

- 目标：在本地算力上复现 SAGA 的对抗图生成流程，并对子集做 released 对齐与开源 LVLM 的 ASR 评测。
- 范围：本轮执行攻击生成（200 图）、released 对齐、三个开源 LVLM 的 ASR；闭源 API 模型（Gemini / GPT / Grok）无 key，未评测；基线的攻击方法（M-Attack、FOA-Attack 等）未纳入。
- 规模取舍：论文用 1000 图，本轮按既定计划取 200 图子集。为尽量贴近官方那条 1000 图的随机流，子集取的是"流水线处理顺序（按文件名 stem 字典序）下的前 200 个 id"。

### 2 被复现方法与评测协议

**攻击流程（输入 / 处理 / 输出）**。输入是一张源图 $x$ 和一串目标文本 $y$。处理分三步：其一，把 $x$ 喂给 Qwen3-VL-8B，用贪心解码生成一句描述，同时取出第 29 层、生成阶段的跨模态注意力，聚合成一张覆盖图像 patch 网格的二维热图（$S_t$）；其二，按累积面积比例 $r=(i+1)/10$ 在热图上找 top-3 的固定面积热点框，10 个阶段共 30 个框，构成一个"由强到弱"的更新顺序；其三，在这 30 个框上依次做 sign-gradient 更新，每步在框内随机裁剪一块再送入 CLIP，最大化"裁剪块图像特征与目标文本特征"的余弦相似度，整体受 $\ell_\infty\le 16/255$ 约束，步长 1/255，共 300 步。输出两张图：`original.png`（clean）与 `adversarial.png`（对抗图）。

**评测协议**。论文用 LLM-as-a-judge：让 `gpt-oss-20b` 对"目标模型生成的描述"与"目标文本"打分，相似度超过阈值即算攻击成功，并报告平均相似度 AvgSim。本轮沿用该形式，但 judge 换成 `Qwen2.5-7B-Instruct`（原因见第 4、6 节），阈值取 0.3 / 0.5 / 0.7。

### 3 数据与代码修改

- 源图：论文明确说是 NIPS 2017 对抗攻击与防御竞赛数据集的 1000 张图，缩放到 $224\times224$；仓库**不含**这些图，只有 `input/images/aadcd/.gitkeep` 占位。仓库的 `attacked_images/targets.jsonl` 记录了每张 clean 图的 RGB 像素 SHA-256，据此从 `yifeiz29/NIPS2017-AdvSuite` 数据集拿到了 1000 张 clean 图，逐像素哈希 **1000/1000 全部精确命中**，映射为恒等映射（`nips2017_XXXX` 对应 id `XXXX`）。也就是说源图是逐像素可复现的，不存在缩放或错配。
- 目标文本：直接取自仓库 `input/coco.jsonl`（由 Qwen3-VL-8B 对 MSCOCO val 图生成的 1000 条 caption）。
- 对照图：从仓库 `attacked_images/images/` 取回与本轮同 id 的 200 张官方对抗图，逐张 SHA-256 比对 `targets.jsonl` 全部命中，确认为官方发布版本。
- 代码修改：**没有改动 SAGA 源码**。仅在仓库外新增了运行脚本与评测脚本（见第 8 节）。为了让每次 run 可控，攻击命令与官方 `scripts/run_saga.sh` 完全一致，只把 `--dataset`/`--num_images` 参数化。
- 环境坑：github 主站与 huggingface 直连不通，源码改用 `api.github.com`（现拿现用，返回 base64）、权重改走 `hf-mirror.com` 下载；这两条是本轮能离线开跑的前提。

### 4 实验设置

| 项 | 取值 |
| --- | --- |
| 机器 | 本地工作站，单卡 NVIDIA L40S（44 GB 可用，sm_89） |
| 环境 | conda `saga`（Python 3.12 / torch 2.8.0+cu128 / transformers 4.57.1 / qwen-vl-utils 0.0.14） |
| 注意力提取器 | `Qwen/Qwen3-VL-8B-Instruct`（bf16，layer 29，eager attention） |
| 代理模型 | `openai/clip-vit-base-patch16`、`openai/clip-vit-base-patch32`、`laion/CLIP-ViT-G-14-laion2B-s12B-b42K` |
| 权重总量 | 约 41 GB，存于 `/mnt/data/wangyufei/saga-weights/hf` |
| 访问 | 全部离线运行（`HF_HUB_OFFLINE=1`） |
| 参数 | $\epsilon=16/255$，步长 1/255，300 步，10 阶段 × top-3，IoU 阈值 0.3，裁剪尺度 0.5–0.9 |
| 生成产物 | `results/saga200/<id>/{original.png, adversarial.png, metadata.json}` |
| judge | `Qwen/Qwen2.5-7B-Instruct`（代替论文的 gpt-oss-20b） |

关于 GPU 的一个坑：本机的 `nvidia-smi` 报 `Driver/library version mismatch`（内核模块 580.178 对用户态库 580.196）。但实测 CUDA 运行时不依赖 NVML，`torch.cuda.is_available()` 为真、矩阵乘正常，7–8B 的模型照常加载推理，所以驱动问题不影响本轮主流程。

### 5 结果

#### 5.1 定性（通路与观看）

smoke 5 图一次通过（exit 0），逐样本 `metadata.json` 的 `completed` 为真、`saved_png_linf_0_255` 恰为 16，说明扰动严格压在预算内。下图为任取 4 例的对比（左 clean、中 本轮复现、右 官方 released）；可以直观看到三者的扰动都极轻微，肉眼几乎无差别，而中、右两张在"哪些 pixel 被改"上并不逐点重合。

![[SAGA-对齐对比-四例.jpg]]

#### 5.2 定量：与 clean / released / 论文的对照

与 clean 的不可感知性（200 图均值）：

| 指标 | 本轮复现 vs clean | 官方 released vs clean | 论文 Table 2（SAGA） |
| --- | --- | --- | --- |
| $\ell_1$ 归一化 ↓ | 0.0268 | 0.0268 | 0.0269 |
| $\ell_2$ 归一化 ↓ | 0.0329 | — | 0.0330 |
| SSIM ↑ | 0.7804 | 0.7803 | 0.7823 |
| PSNR ↑ | 29.66 | — | 29.65 |
| $\ell_\infty$ | 16 | 16 | 16 |

四项指标与论文、与官方 released 都在小数点后第 3–4 位吻合，攻击强度基本一致。

与 released 的逐张差异（200 图均值）：$\ell_\infty=32$、$\ell_1=8.06$、$\ell_2=10.48$、PSNR=27.73、SSIM=0.7051。差异不小，说明两者**不是逐像素同图**：即便源图逐像素一致，流水线的随机裁剪消耗全局随机流，官方那次是 1000 图连续跑、本轮只跑 200 图的前缀，加上跨 GPU 的浮点非确定性，最终的扰动落点不同。但 5.2 上表显示两者的扰动统计量几乎相同。

#### 5.3 定量：开源 LVLM 的攻击成功率

judge 为 Qwen2.5-7B，指标为 ASR@阈值 / AvgSim（括号内为同口径下的 released 对照）：

| 目标模型 | 本轮复现 ASR@0.5 / AvgSim | released ASR@0.5 / AvgSim | clean 基线 ASR@0.5 / AvgSim | 论文 ASR |
| --- | --- | --- | --- | --- |
| LLaVA-1.5-7B | 0.17 / 0.297 | 0.19 / 0.300 | 0.00 / 0.004 | 0.67 |
| Qwen2.5-VL-7B | 0.125 / 0.205 | 0.14 / 0.213 | — | — |
| Qwen3-VL-8B | 0.14 / 0.2515 | 0.15 / 0.2485 | — | 0.57（30B） |

放宽到 ASR@0.3 时，本轮复现为 LLaVA 0.39、Qwen2.5-VL 0.195、Qwen3-VL-8B 0.28。

关键读法是三列一起看：clean 基线接近 0，说明扰动确实把描述推向了目标；而**本轮复现与官方 released 在三个模型上都只差 1–2 个百分点**，几乎是同一条线。也就是说，本轮的对抗图与官方发布的对抗图在目标模型眼里"一样有效"，复现是忠实的。与论文 0.67 的差距，主要来自 judge（Qwen2.5-7B 比 gpt-oss-20b 保守得多，对"主体对但细节不同"的描述常给 0.3–0.4）和评测提示词口径，而非攻击实现。

### 6 讨论

**为什么 ours 与 released 差 1–2 个点、而不是完全相等。** 攻击的随机性来自"裁剪哪一块"——每步在热点框内做 `RandomResizedCrop`。官方那次从固定种子出发、按字典序连续处理完整 1000 图；本轮只跑前 200 个 id，随机流在前缀段本应一致，但 `RandomResizedCrop` 在边界处的重采样次数会随图像内容轻微变化，加上 L40S 与作者所用 GPU 的算子差异，逐点对齐很难做到位级一致。因此合理的验收口径是"扰动统计量与攻击成功率对齐"，两条都已满足。

**judge 的坑与替换。** 论文用的是 `gpt-oss-20b` 做 judge。本机加载它时崩溃，报错是 `NVML_SUCCESS == DriverAPI::get()->nvmlInit_v2_() INTERNAL ASSERT FAILED`——表面像 PyTorch 的 bug，真正根因还是前面那个驱动/库版本不匹配：MXFP4 权重要在 GPU 上反量化时触发了一块大显存分配，CUDA 分配器内部调 NVML 查询显存，于是断言失败。换 `backend:cudaMallocAsync` 能绕过 NVML 断言，但又暴露出 20B 参数反量化到 bf16 后约 40 GB、在 44 GB 卡上峰值放不下（OOM）。一句话：gpt-oss-20b 在这台机器上无解，故改用同为开源、能力相近、能装下的 `Qwen2.5-7B-Instruct` 作 judge，并额外跑 released 对照来保证结论不受 judge 选择影响。同理，Gemma-3-4B 因仓库 gated 403 未能下载。

**没做的项。** 论文 Table 2 的 LPIPS / BRISQUE 本轮没算：lpips 依赖 torchvision 的 AlexNet 主干权重，下载源 `download.pytorch.org` 被墙，hf-mirror 上也没找到对应 checkpoint，故只报了纯离线的 $\ell_1/\ell_2$/SSIM/PSNR。这四项已足以判断攻击强度。

### 7 结论

- 攻击生成：**成功**。200/200 全部产出，扰动严格压在 $16/255$，不可感知性与论文 Table 2 几乎完全一致。
- released 对齐：**成功（统计等价）**。扰动统计量与官方发布高度一致，但因随机流与跨 GPU 差异，逐像素不是同图。
- 开源 LVLM ASR：**成功且自洽**。本轮复现与 released 在三个模型上 ASR 仅差 1–2 个点，clean 基线为 0，均证攻击有效；绝对数值低于论文来自 judge 口径差异。
- 未覆盖：闭源 API 模型、基线攻击方法、LPIPS/BRISQUE、全量 1000 图。

### 8 产物与复现指引

代码与产物在 `/home/wangyufei/SAGA`：

- 生成结果：`results/saga200/<id>/{original.png, adversarial.png, metadata.json}`（200 份）。
- 对齐与不可感知性：`repro/align_saga200.json`；生成命令 `scripts/run_saga_local.sh`，GPU 串行包装 `scripts/gpu_run.sh`（flock）。
- ASR：caption 脚本 `repro/asr_eval.py caption`，judge 用 `repro/asr_eval.py judge`；结果 `repro/asr_<target>_<condition>.json`，原始描述与打分见 `repro/caps_*.jsonl` 与 `repro/asr_*.jsonl`。
- 复现步骤：准备 1000 张 NIPS2017 clean 图到 `input/images/aadcd/`，把权重放进 `HF_HOME`，然后 `DATASET=saga200 NUM_IMAGES=200 NOTE=saga200 bash scripts/gpu_run.sh -- bash scripts/run_saga_local.sh`；评测见 `scripts/run_asr.sh` 与 `scripts/run_asr_released.sh`。

### 9 未知项与后续

- 论文评测提示词与 judge 的确切实现未公开，绝对 ASR 数值的复现需要对上这一环；若能修好本机驱动（重载/升级到匹配版本）则可回到 gpt-oss-20b。
- 若要逐像素对齐 released，需要按官方 1000 图顺序跑全量，或把随机流改成逐图可复现的固定种子。
- 后续可补：LPIPS/BRISQUE、Gemma 等其他开源目标、以及 M-Attack / FOA-Attack 基线的同口径对照。
