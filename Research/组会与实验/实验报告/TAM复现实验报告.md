---
状态: 第 2 轮已完成（TAM 接入 axb，修复「序列平均 vs 逐 token」并推广到 6 个基线）
日期: 2026-12-10
研究线: "[[注意力可视化|注意力可视化复现]]"
---

## 第 1 轮（2026-12-08）：TAM 本地复现与热力图核验

### 0 摘要

TAM（Token Activation Map）是 ICCV 2025 的 Oral 工作，做的事情是给多模态大模型的**逐 token 生成**过程做视觉解释——模型说出的每一个词，到底看的是图里的哪一块。

这一轮我在本地单卡 L40S 上把它跑通了。官方仓库里 `demo.py` 和 `eval.py` 各有一处会直接报错的 bug，修好后都能正常出图；另外我原先一直没跑出来的「文本相关性条」，排查后发现并不是缺 LaTeX 环境，而是 OpenCV 版本差异引发的一处索引 bug（详见第 6 节），修完后也补上了。所有改动都推到了个人 fork [`flyswxf/TAM`](https://github.com/flyswxf/TAM)。

效果方面，在 COCO minival 的前 300 张图上，TAM 的 Obj-IoU / Func-IoU / F1-IoU 分别是 **28.49 / 69.33 / 40.38**，和原文用同款 Qwen2-VL-2B 报出的 27.37 / 68.44 / 39.10 基本重合（差距 ≤1.3 个点）。定性上，物体名词对应的 token 会准确点亮目标区域、背景被压住，和论文的描述一致。

### 1 目标与范围

- 目标：在本地复现 TAM，给出几张可视化热力图评估效果；需要改代码时，fork 官方仓库并在 fork 中修改。
- 本轮做了：环境搭建、官方 `demo.py` 单图复现、官方 `eval.py` 定量协议在一个 COCO 子集上复算、以及补齐文本相关性条可视化。
- 本轮没做：GranDf / OpenPSG 两个数据集的评测、ECI / RGF 消融实验、多骨干（InternVL2 / LLaVA）对比。
- 与原文的已知偏差：原文 COCO 用了全部 5,000 张 minival，我这里只取了前 300 张。

### 2 TAM 在做什么（输入 / 处理 / 输出）

不用纠结中间那套公式，可以这样理解：

**输入**：一张图 + 一句提问（或 "写一句 caption" 这类提示）。模型会就着这张图，一个词一个词地把回答生成出来。难点在于，模型说的第三个词、第十个词，其实是在"前面已经说过的话"的基础上接着说的，所以那些前面出现过的词会带来一堆**和当前这个新词无关的冗余激活**——如果不管它，热图就会糊掉。

**处理**：TAM 的思路是"把无关的减掉"。它在生成每一步时，取当步末层 hidden state 经 `lm_head` 得到的 logits 当作类激活图（CAM），再用 **Estimated Causal Inference（ECI）** 把之前各步的激活按文本相关性加权，拟合成一张"干扰图"从当前图里减掉，最后用 **Rank Gaussian Filter（RGF）** 做一次鲁棒的秩高斯滤波去噪。两步下来，剩下的基本就是这个 token 真正依赖的区域。

**输出**：**每一个生成 token 一张视觉热图**，标出它依赖的图像区域。这是 TAM 和传统 CAM 最大的不同——CAM 只解释单一预测，而 TAM 是沿着整句话，逐 token 给出解释。

### 3 数据与代码修改

| 项 | 取值 |
| --- | --- |
| 数据集 | 官方格式化包 COCO14 + GranDf + OpenPSG（`data.tar` 其实是 zip，用 `zipfile` 解开）；`/mnt/data/wangyufei/tam-weights/dataset/extracted/data/` |
| COCO 子集 | minival 5,000 张，含 `image/`、`seg_label/`（实例掩码 PNG）、`annotations/` |
| 模型权重 | `Qwen2-VL-2B-Instruct`，2 个 safetensors 分片共约 4.2 GB |
| 仓库来源 | GitHub 直连超时，经 `ghfast.top` 代理克隆 |
| Fork | `flyswxf/TAM`，upstream 指向 `xmed-lab/TAM` |

一共改了三处，都已提交到 fork：

1. **`demo.py` 变量未定义**：`tam_demo_for_qwen2_vl` 里用了没定义的 `prompt`（应为 `prompt_text`），`tam_demo_for_internvl3` 里是 `Image.open(img)`（应为 `image_path`）。顺手补了 `os.makedirs(save_dir)`、`$TAM_MODEL` 覆盖和单图命令行入口。commit `142071e`。
2. **`eval.py` 设备转移报错**：原来的 `inputs = inputs.to("cuda")` 在这个 GPU 沙箱里会抛
   `RuntimeError: NVML_SUCCESS == DriverAPI::get()->nvmlInit_v2_() INTERNAL ASSERT FAILED at PeerToPeerAccess.cpp:83`；
   改成 `inputs = inputs.to(model.device)` 就好了。commit `142071e`。
3. **`tam.py` colormap 索引兼容**：`cv2.applyColorMap` 的取值范围假设在 OpenCV 5.x 上不成立，导致文本条渲染报错。commit `e49e1d1`（详见第 6 节）。

另外环境侧还补了 NLTK 资源：NLTK 3.10 需要 `averaged_perceptron_tagger_eng`（新的 JSON 格式），并且会拒加载 group-writable 的 `~/nltk_data`，补包 + `chmod -R go-w ~/nltk_data` 之后 `pos_tag` / `wordnet` / `meteor` 才都能用。

### 4 实验设置

| 项 | 取值 |
| --- | --- |
| 环境 | conda `tam`：Python 3.10.22、torch 2.14.1+cu130、transformers 4.52.1、torchvision 0.29.2 |
| 硬件 | 单卡 NVIDIA L40S（48 GB），无 Slurm，任务经 `gpu_run.sh` flock 串行 |
| 模型 | Qwen2-VL-2B-Instruct（bf16，`device_map="auto"`） |
| 提示词 | COCO：`Write a one-sentence caption for this image:`；demo：`Describe this image.` |
| 生成设置 | `max_new_tokens=256, use_cache=True, output_hidden_states=True`（TAM 依赖 hidden states） |
| 评测驱动 | 官方 `eval.py`；另用自建 `tam_eval_subset.py` 指定子集与输出目录，`tam_panel.py` 生成三栏对照图 |

### 5 结果

#### 5.1 定性：demo 单图

官方 `demo.py` 在示例图 `imgs/demo.jpg`（两只巴哥犬坐在彩色圆椅里）上生成了约 90 个 token 的回答，每个 token 出一张热图。把若干轮叠起来看，能看到激活随句子推进在图上"走"：

![[TAM-demo-pugs-progressive.jpg]]

在这一张图上，模型生成的是：

> *The image shows two pugs sitting in colorful, round chairs. … the background includes various household items such as a microwave, a food storage container, and some pet supplies. The overall scene is cozy and homey …*

在 COCO 子集上，我用 `tam_panel.py` 输出「原图 ｜ TAM 热图 ｜ 真值实例掩码」三栏对照（每栏标注命中单词与 Obj-IoU）。13 张拼成一张总览：

![[TAM-COCO-panels-montage.jpg]]

单张示例（由高 IoU 到低）：

![[TAM-panel-08.jpg]]
![[TAM-panel-06.jpg]]
![[TAM-panel-02.jpg]]
![[TAM-panel-09.jpg]]
![[TAM-panel-11.jpg]]
![[TAM-panel-04.jpg]]
![[TAM-panel-12.jpg]]

可以看到，TAM 在物体名词对应的 token 上，把激活集中到了目标实例内部（比如 `toilets` 0.593、`motorcycle` 0.555、`bicycle` 0.439），背景区域大体被压住。

#### 5.2 文本相关性条（本轮补齐）

热图只解释了"图像那一半"，TAM 还有另一半：**文本相关性条**。它把模型"看图—说话"的关系倒过来呈现，用文字侧的可视化告诉你——生成当前这个词时，前面说的哪些词起了作用。

读法很简单：**TAM 为每一个生成 token 都产出一条文本条，被解释的 token 黑底白字，之前的上下文 token 按相关性着 JET 色（越红越相关、越蓝越无关），后面的 token 灰色，末行是模型对该 token 的 top-3 候选词。**

以巴哥犬那张图里 `ugs`（就是 "pugs" 的后半截）这一步为例：

![[TAM-textbar-ugs.jpg]]

把图像热图和文本条拼在一起，就是一次完整的产出。下面两张是 `pugs` 和 `microwave` 两步的完整结果：

![[TAM-complete-pugs.jpg]]

![[TAM-complete-microwave.jpg]]

几个例子竖着排在一起看，能感受到文本侧的注意力分布是随 token 变化的：

![[TAM-textbar-montage.jpg]]

举个具体的：解释 `microwave` 这个词时，文本条里 `background`、`household`、`items` 这些词偏红（相关），而跟"微波炉"没关系的前文则偏蓝——等于模型自己指出了"我说 microwave，是因为前面提到了 household items"。这正是原文强调的"逐 token、少冗余"的解释力，也是图像热图那半边看不出来的信息。

全部 90 条文本条、89 张完整图在 `/home/wangyufei/tam_text_demo/`。

#### 5.3 定量：COCO minival 子集

| 子集 | n | Obj-IoU | Func-IoU | F1-IoU | ROUGE-L | METEOR | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COCO 前 50 张 | 50 | 28.88 | 69.73 | 40.85 | 47.81 | 45.35 | 41.78 | 60.84 |
| COCO 前 300 张 | 300 | 28.49 | 69.33 | 40.38 | 52.15 | 50.56 | 40.72 | 65.10 |

数字单位是 %。Obj / Func / F1 是 IoU；ROUGE-L / METEOR 是生成 caption 与参考 caption 的自然语言指标；Precision / Recall 是名词 token 的像素精度与召回。

#### 5.4 与原文对照

| 来源 | 数据集 | Obj-IoU | Func-IoU | F1-IoU |
| --- | --- | --- | --- | --- |
| 本轮 | COCO（n=300） | 28.49 | 69.33 | 40.38 |
| 原文 TAM（Qwen2-VL-2B） | COCO Caption | 27.37 | 68.44 | 39.10 |
| 差值 | — | +1.12 | +0.89 | +1.28 |

三项指标都落在原文 ±1.3 个点内，**而且排序一致**：Func-IoU 很高（约 69%，功能词对应背景），Obj-IoU 偏低（约 28%，原文同样是这个量级）。这一点比单个数字更说明问题——它说明我这套评测口径和原文是对齐的，而不是"换了评测方式碰巧凑出来"的数字。原文在 GranDf / OpenPSG 上还报了 18.65 / 88.97 / 30.83 和 26.26 / 92.99 / 40.95，这两个数据集本轮没测。

### 6 讨论

- **数值吻合**：Obj / Func / F1 三项与原文差距 ≤1.3 个点，属预期内的设备与包版本差异（原文 README 也提示了这点）。Obj-IoU 略高于原文、Func-IoU 几乎持平，说明本地二值化的前景规模和原文相当。

- **热力图可读性**：物体名词的激活集中在目标实例内部，并且随 token 移动（见 demo 演进图），这正是 TAM 相对单一 CAM 的卖点——逐 token 且冗余少。

- **为什么之前文本条一直没出来**：这是本轮最值得记一笔的坑。日志里一直在打印 `Skip text visualization, please check the installation of texlive-xetex.`，看起来像是缺 LaTeX。实际装好 TeX Live 之后**依然报同样的错**，才定位到真凶：`tam.py` 里用 `cv2.applyColorMap` 生成 JET 色表时，假设返回形状是 `(256,1,3)`，而本机 OpenCV 5.1.0 返回的是 `(1,256,3)`，于是 `[i][0]` 索引越界抛 `IndexError`；这个异常又被 `multimodal_process` 里的裸 `except` 吞掉，只打了那句误导性的"请检查 texlive-xetex"。换句话说，**报错信息本身在骗人**。修法很轻——在索引前把色表 `reshape(256, 3)`，同时兼容 4.x / 5.x。

- **主要限制**：本机无 sudo，TeX 只能装在用户目录（TeX Live 2026，`scheme-small` + 手动补 `standalone` / `preview` / `varwidth`）。其余限制见第 9 节。

### 7 结论

- TAM 在本地可以完整复现：官方 `demo.py`（修 bug 后）与 `eval.py`（改设备转移后）都跑通，文本相关性条也补齐了。
- COCO minival n=300 上 F1-IoU 40.38、Obj-IoU 28.49、Func-IoU 69.33，与原文 Qwen2-VL-2B 的 39.10 / 27.37 / 68.44 一致，**复现判定为成功**。
- 定性行为与原文一致：物体 token 点亮目标实例、背景被抑制；文本条能指出该 token 依赖的前文。
- 三处代码修复已推送至 fork `flyswxf/TAM`（`142071e`、`e49e1d1`）。

### 8 产物与复现指引

| 产物 | 路径 |
| --- | --- |
| Fork（含修复） | `https://github.com/flyswxf/TAM`（commit `142071e`、`e49e1d1`） |
| 官方仓库副本 | `/home/wangyufei/TAM/` |
| 子集评测驱动 | `/home/wangyufei/tam_eval_subset.py` |
| 三栏对照绘图脚本 | `/home/wangyufei/tam_panel.py` |
| demo 热力图 | `/home/wangyufei/TAM/imgs/vis_img_tex/0..88.jpg` |
| 文本相关性条 / 完整图 | `/home/wangyufei/tam_text_demo/` |
| COCO 三栏面板 | `/home/wangyufei/TAM/tam_panels/` |
| 报告插图 | `/home/wangyufei/Obsidian/Research/组会与实验/附件/图片/TAM/` |
| TeX 环境 | `/home/wangyufei/texlive/`（`xelatex` 在 `bin/x86_64-linux/`） |

复现命令（环境 `tam`，GPU 任务经 `gpu_run.sh`，TeX 记得加进 PATH）：

```bash
export PATH=/home/wangyufei/texlive/bin/x86_64-linux:$PATH

# 单图 demo（含文本条）
TAM_MODEL=/mnt/data/wangyufei/tam-weights/Qwen2-VL-2B-Instruct \
  python demo.py imgs/demo.jpg "Describe this image." imgs/vis_img

# COCO 子集定量（n=300）
TAM_MODEL=/mnt/data/wangyufei/tam-weights/Qwen2-VL-2B-Instruct HF_HUB_OFFLINE=1 \
  NLTK_DATA=/home/wangyufei/nltk_data \
  python tam_eval_subset.py agg 300

# COCO 三栏对照面板
TAM_MODEL=/mnt/data/wangyufei/tam-weights/Qwen2-VL-2B-Instruct HF_HUB_OFFLINE=1 \
  python tam_panel.py 16 /home/wangyufei/TAM/tam_panels 0
```

### 9 未知项与后续

- 未跑 GranDf / OpenPSG，无法核对原文另外两列的 18.65 / 88.97 / 30.83 与 26.26 / 92.99 / 40.95。
- COCO 只取了前 300 张（占 minival 6%），而且按文件名排序而非随机采样，可能有分布偏差。
- 未做 ECI / RGF 消融（原文 Table 1 里 Baseline 21.23 对 Ours 27.37），也没验证多骨干（InternVL2 / LLaVA）。
- 部分图片没有 GT 匹配的名词（比如 "a man walking past a man…"），导致这些样本 Obj-IoU 为空——这解释了为什么 Obj-IoU 的有效样本数少于 300。后续可以按"含 COCO 类别名词"筛子集，把这个指标做稳。
- 文本条目前是在 demo 单图上验证的，泛化性（换了图、换了模型之后是否仍然稳定）还没系统看。

---

## 第 2 轮（2026-12-10）：TAM 接入 axb 与「序列平均 vs 逐 token」修复

### 0 摘要

第 1 轮把 TAM 放在官方仓库里跑通；这一轮把 TAM 作为一个解释器接进自建的注意力归因基线库 **axb**（[`flyswxf/attn-xai-baselines`](https://github.com/flyswxf/attn-xai-baselines)，`axb/explainers/tam.py`），并在接入后的单图 smoke 里发现一个**归因口径**问题：在 `assets/cat_and_dog.jpg` 上，TAM 的热图「根本没集中在猫和狗上」，而是弥散到全图。

排查后确认：**不是 TAM 算法的问题，而是渲染粒度的问题**。库的冻结契约把 `Explanation.heatmap` 定义为 `sequence_level_mean`——把**全部响应 token**（包含 "a / the / on / in" 这类功能词）的逐 token 图做算术平均。功能词没有明确的图像对应物，会把背景区域的激活混进来，平均之后热图自然弥散；而 TAM 论文与官方 demo 展示的，其实都是**逐 token 图**。

修复：解释器把原生粒度的逐 token 图 `(T, g_h, g_w)` 连同对应 token id 暴露到 `Explanation.meta`，渲染层改为输出「契约 seq-mean 对照 + 逐 token 网格 + 聚焦度表」。同一问题在库里其余 5 个基线里**同样存在**（GLIMPSE、Grad-CAM、IIA、TMME、raw-attention/rollout），一并修复。

集群 6 个单图 smoke（共 8 次真实模型 dry-run）验证：**逐 token 图的最大 peak/mean 一律不低于 seq-mean**，多数提升 2×～10×。

### 1 现象与根因

- **现象**：第 1 轮在官方仓复现时，物体 token 能点亮目标实例；接进 axb 后同一张图、同样的 TAM，热图却糊成一片，猫和狗的位置没有明显峰值。
- **定位**：axb 的契约（`axb/interfaces.py`，冻结只读）规定 `Explanation.heatmap` 是**序列级**图，由 `sequence_level_mean` 对逐响应 token 的图做**算术平均**得到；示例脚本当初只画了这张 seq-mean 图。
- **为什么平均会糊**：响应序列里除 "cat" / "dog" 这种有明确对应物的名词，还有大量功能词（"a"、"and"、"on"、"in"…）。这些词激活分布很宽（对应背景/整图），与名词等权平均后把背景加了回来，峰值被摊薄。
- **旁证**：官方 TAM 的可视化、论文展示的都是「逐 token 各一张图」，而不是所有 token 平均成一张。

一句话：**seq-mean 是给下游指标用的适配口径，不是给人看的解释图**；契约不能改，但渲染层完全可以、也应该展示逐 token 粒度。

### 2 修复

1. **解释器暴露原生粒度**：除契约要求的 `Explanation.heatmap`（seq-mean）外，在 `meta["token_heatmaps"]` 放入 `(T, g_h, g_w)` 逐响应 token 图、`meta["cls_ids"]` 放入对应 token id。覆盖 TAM 与全部 6 个基线。
2. **共享渲染模块 `axb/viz.py`**：`save_token_grid` 首格放 seq-mean 对照、其后每 token 一格拼成网格（PIL 纯渲染，免 OpenCV）；`print_token_table` 打印逐 token 的 `peak/mean` 与 argmax 聚焦表，并把 seq-mean 一行放最前对照。
3. **示例脚本统一改造**：`examples/{tam,glimpse,gradcam,iia,tmme,raw_rollout}.py` 全部改为从 `axb.viz` 导入并输出网格 + 聚焦表。
4. **单测**：各工具新增断言，要求 `token_heatmaps` 形状正确、且按 token 求均值 == 契约 `Explanation.heatmap`（保证两条口径自洽）。

改动已提交并推送：`5f83f57`（TAM）与 `e9e4e05`（6 个基线，18 files，+432/−148，新增 `axb/viz.py`）。

### 3 集群验证

在集群（CentOS 7 / Slurm `gpu` 分区 / A100-40GB）上，每个工具先跑单测、再对同一张 `assets/cat_and_dog.jpg` 做真实模型单图 dry-run，打印 seq-mean 与逐 token 的聚焦度对照。指标 `peak/mean`（峰值/均值，越大越集中）。

| 工具 | 模型 | 单测 | seq-mean peak/mean | 逐 token 最高 peak/mean（token） | 聚焦提升 |
| --- | --- | --- | --- | --- | --- |
| TAM | Qwen2.5-VL-7B | 21 passed | 2.009 | 20.410（`together`） | 10.2× |
| TAM（给定输出变体） | Qwen2.5-VL-7B | — | 1.932 | 6.566（`cat`）/ 6.409（`dog`） | 3.4× |
| GLIMPSE | Qwen2.5-VL-7B | 12 passed | 3.650 | 36.105（`sit`） | 9.9× |
| Grad-CAM | LLaVA-1.5-7B | 12 passed | 15.611 | 94.835（`dog`） | 6.1× |
| IIA | LLaVA-1.5-7B | 13 passed | 13.792 | 29.687（`standing`） | 2.2× |
| TMME（vanilla） | LLaVA-1.5-7B | 19 passed | 13.374 | 30.523（`standing`） | 2.3× |
| TMME（last12） | LLaVA-1.5-7B | — | 21.945 | 50.680（`.`） | 2.3× |
| Raw-Attention | LLaVA-1.5-7B | 13 passed | 37.321 | 50.678（`.`） | 1.4× |
| Rollout | LLaVA-1.5-7B | 13 passed | 16.612 | 17.003（`A`） | 1.0× |

几点说明：

- **名词 token 的定位**：TAM 上 `cat` 峰值落在 (10,8)、`dog` 落在 (5,12)，二者分离，说明逐 token 图确实把两个物体区分开了；而 seq-mean 的 argmax (14,5) 只反映「占据最多 token 的背景」，恰好印证平均会把目标摊掉。
- **模型/回答不同**：TAM 与 GLIMPSE 跑 Qwen2.5-VL-7B（回答 "A cat and a dog sit together on a grassy field under a tree…"）；Grad-CAM / IIA / TMME / raw / rollout 跑 LLaVA-1.5-7B（回答更短，"A cat and a dog are standing together in a grassy field."）。因此**跨工具数字不可直接比较**，但「seq-mean vs 逐 token」是同工具同回答的对照，结论成立。
- **Raw-Attention / Rollout 聚焦提升很小**：这两个是纯注意力口径，注意力被少数「汇聚 patch」主导——逐 token 图的 argmax 几乎恒定在同一位置（raw 全落在 (6,7)、rollout 全落在 (3,19)），所以 seq-mean 与逐 token 差别不大。这属于原始注意力方法的固有退化，不是本轮修复的目标；它们的逐 token 图仍照常产出。
- **Raw-Attention/Rollout 的 dry-run 环境**：其单测环境 `axb-attn` 未装 `transformers`（单测用 mock，不需要真依赖），原 GPU 冒烟因此只跑了单测；本次改用 `axb-grad` 环境，并因 `gpu` 分区占满而改在 `cpu` 分区用 CPU 推理补跑（LLaVA-1.5-7B fp32，单图约 74 s / 63 s）。

### 4 结论

- axb 里「热图不聚焦猫狗」的根因是**渲染了契约的 seq-mean 图**，而非任何归因算法本身出错；改用逐 token 图后聚焦度显著恢复，且 TAM 能区分 `cat` / `dog`。
- 该问题**跨工具普遍存在**（TAM + 5 个基线），已统一修复：解释器统一暴露 `meta["token_heatmaps"]` + `meta["cls_ids"]`，渲染统一走 `axb/viz.py`。
- 契约（`axb/interfaces.py`）未改；`Explanation.heatmap` 仍是 seq-mean，继续供下游指标使用，只是不再当作给人看的解释图。

### 5 产物

| 产物 | 路径 / 说明 |
| --- | --- |
| 基线库（含修复） | `https://github.com/flyswxf/attn-xai-baselines`（`5f83f57`、`e9e4e05`） |
| 共享渲染模块 | `axb/viz.py`（新增） |
| TAM 解释器 | `axb/explainers/tam.py` |
| 集群作业 | `606094`–`606099`（TAM/GLIMPSE/Grad-CAM/IIA/TMME/attn），`606260`（raw+rollout CPU 补跑） |
| 逐 token 网格产物 | 集群 `out/*_tokens.jpg`（不入库） |
