---
状态: 第 1 轮已完成（本地复现 + 热力图核验）
日期: 2026-12-08
研究线: "[[注意力可视化|注意力可视化复现]]"
---

## 第 1 轮（2026-12-08）：TAM 本地复现与热力图核验

### 0 摘要

本轮在本地单机（单卡 NVIDIA L40S）复现 ICCV 2025 Oral 的 **TAM（Token Activation Map）** #文献 arXiv:2506.23270。官方仓库 `xmed-lab/TAM` 的 `demo.py` 存在两处未定义变量 bug、`eval.py` 存在硬编码 `"cuda"` 导致的 NVML 初始化报错，均已修复并推送到个人 fork `flyswxf/TAM`（commit `142071e`）#实测。主结果：在 COCO2014 minival 子集（n=300）上，**Obj-IoU 28.49% / Func-IoU 69.33% / F1-IoU 40.38%**，与原文使用 Qwen2-VL-2B 报告的 **27.37 / 68.44 / 39.10** 相差 ≤1.3 个点 #实测 同时 #文献 Table 3。定性上，TAM 能在物体名词对应的 token 上准确点亮目标区域（最高 Obj-IoU 0.59），并保持对背景/功能词的抑制，与原文宣称一致 #实测 附件图片。本轮未跑 GranDf／OpenPSG 两个数据集，亦未产出文本相关性条（缺 `texlive-xetex`，无 sudo），列于第 9 节。

### 1 目标与范围

- 目标：在本地复现 TAM，给出若干张可视化热力图供评估效果，并在需要改动代码时 fork 官方仓库、在 fork 中修改 #实测。
- 范围：S0 环境搭建与官方 `demo.py` 单图复现；S1 官方 `eval.py` 定量协议在 COCO 子集上的复算与可视化；S2 与原文字典值对照。**未做**：GranDf／OpenPSG 数据集评测、ECI／RGF 消融、多骨干（InternVL2／LLaVA）对比。
- 与原文的已知偏差：原文 COCO 用全部 5,000 张 minival 图，本轮取前 300 张子集；原文使用 `texlive-xetex` 渲染的文本相关性条，本轮缺失（见 §6）。

### 2 被复现方法与评测协议

TAM 面向多模态大模型（MLLM）逐 token 生成的场景：单个 token 的解释会被**先前上下文 token** 引入的冗余激活干扰。TAM 用两步消除该问题 #文献 arXiv:2506.23270：

1. 取生成第 $t$ 步末层 hidden state 经 `lm_head` 得到 logits，作为类激活图（CAM）；
2. **Estimated Causal Inference（ECI）**：把此前各步的图像激活图按文本相关性加权聚合为「干扰图」，再用最小二乘拟合其系数并从当前图中减去、ReLU 截断；
3. **Rank Gaussian Filter（RGF）**：对视觉 token 图做秩排序后的高斯加权滤波以鲁棒去噪。

对应实现见 `tam.py` 的 `TAM()`、`multimodal_process()`、`rank_guassian_filter()`、`least_squares()` #代码事实 `TAM/tam.py`。评测协议（原文 §3.4）定义三项指标 #文献 Eq.(8)–(10)：

$$\text{Obj-IoU}=\tfrac{1}{o}\sum_i \tfrac{\mathcal{B}(A_i)\cap G_i}{\mathcal{B}(A_i)\cup G_i},\quad
\text{Func-IoU}=\tfrac{1}{u}\sum_i \tfrac{(A_i<b_i)\cap J}{(A_i<b_i)\cup J},\quad
\text{F1-IoU}=\tfrac{2\cdot\text{Obj-IoU}\cdot\text{Func-IoU}}{\text{Obj-IoU}+\text{Func-IoU}}$$

实现侧：`eval.py::evaluate()` 在物体名词 token 上对激活图做 Otsu 二值化，与实例掩码算 IoU；功能词则以名词前景阈值的均值判断背景命中 #代码事实 `TAM/eval.py` 第 136–255 行。COCO 提示词固定为 `Write a one-sentence caption for this image:` #代码事实 `TAM/eval.py` 第 429 行。本轮另记录 ROUGE-L、METEOR 与像素 Precision／Recall 作为副指标。

### 3 数据与代码修改核查

| 项 | 取值 | 依据 |
| --- | --- | --- |
| 数据集 | 官方格式化包 COCO14+GranDf+OpenPSG（`data.tar` 实为 zip，用 `zipfile` 解压） | #实测 `/mnt/data/wangyufei/tam-weights/dataset/extracted/data/` |
| COCO 子集 | minival 5,000 图，含 `image/`、`seg_label/`（实例掩码 PNG）、`annotations/` | #实测 同上 |
| 模型权重 | `Qwen2-VL-2B-Instruct`，2 个 safetensors 分片共约 4.2 GB | #实测 `/mnt/data/wangyufei/tam-weights/Qwen2-VL-2B-Instruct/` |
| 仓库来源 | 直连 GitHub 超时，经 `ghfast.top` 代理克隆 | #实测 |
| Fork | `flyswxf/TAM`，upstream 指向 `xmed-lab/TAM` | #实测 |
| 提交 | `142071e  fix: repair demo/eval runtime bugs for local reproduction` | #实测 |

三处必要修改（均已提交至 fork）：

1. **`demo.py` 未定义变量**：`tam_demo_for_qwen2_vl` 中引用未定义的 `prompt`（应为 `prompt_text`）、`tam_demo_for_internvl3` 中 `Image.open(img)`（应为 `image_path`）；另补 `os.makedirs(save_dir)`、`$TAM_MODEL` 覆盖与单图 CLI #代码事实 `TAM/demo.py`。
2. **`eval.py` 设备转移报错**：原第 292 行 `inputs = inputs.to("cuda")` 在受限 GPU 沙箱下抛
   `RuntimeError: NVML_SUCCESS == DriverAPI::get()->nvmlInit_v2_() INTERNAL ASSERT FAILED at PeerToPeerAccess.cpp:83` #实测；改为 `inputs = inputs.to(model.device)` 后 `eval_qwen2vl` 正常跑通 #代码事实 `TAM/eval.py` 第 291–294 行。
3. **NLTK 资源（环境侧，非仓库改动）**：NLTK 3.10 要求 `averaged_perceptron_tagger_eng`（新 JSON 格式），且拒绝加载 group-writable 的 `~/nltk_data`；补下该包并 `chmod -R go-w ~/nltk_data` 后 `pos_tag`／`wordnet`／`meteor` 均可用 #实测。

### 4 实验设置

| 项 | 取值 |
| --- | --- |
| 环境 | conda `tam`：py 3.10.22、torch 2.14.1+cu130、transformers 4.52.1、torchvision 0.29.2 #实测 |
| 硬件 | 单卡 NVIDIA L40S（48 GB），无 Slurm，任务经 `gpu_run.sh` flock 串行 #实测 |
| 模型 | Qwen2-VL-2B-Instruct（bf16，`device_map="auto"`） |
| 提示词 | COCO：`Write a one-sentence caption for this image:`；demo：`Describe this image.` |
| 生成设置 | `max_new_tokens=256, use_cache=True, output_hidden_states=True`（TAM 依赖 hidden states） |
| 评测驱动 | 官方 `eval.py`；本轮用自建 `tam_eval_subset.py` 指定子集与输出目录，`tam_panel.py` 生成三栏对照图 |

### 5 结果

#### 5.1 定性（demo 单图 + COCO 三栏对照）

官方 `demo.py` 在示例图 `imgs/demo.jpg`（两只巴哥犬坐彩色圆椅）上生成 89 轮逐 token 热力图，视觉 token 网格 39×51，caption 为 “two pugs sitting in colorful, round chairs…”。抽取数轮叠加为演进图：

![[TAM-demo-pugs-progressive.jpg]]

在 COCO 子集上，用自建 `tam_panel.py` 输出「原图 ｜ TAM 热图 ｜ 真值实例掩码」三栏对照（每栏标注命中单词与 Obj-IoU）。全部 13 张面板拼成一张总览：

![[TAM-COCO-panels-montage.jpg]]

单张示例（由高到低）：

![[TAM-panel-08.jpg]]
![[TAM-panel-06.jpg]]
![[TAM-panel-02.jpg]]
![[TAM-panel-09.jpg]]
![[TAM-panel-11.jpg]]
![[TAM-panel-04.jpg]]
![[TAM-panel-12.jpg]]

可见 TAM 在物体名词 token 上把激活集中到目标实例（如 `toilets` 0.593、`motorcycle` 0.555、`bicycle` 0.439），背景区域大体被抑制。

#### 5.2 定量（COCO minival 子集）

| 子集 | n | Obj-IoU | Func-IoU | F1-IoU | ROUGE-L | METEOR | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COCO 前 50 张 | 50 | 28.88 | 69.73 | 40.85 | 47.81 | 45.35 | 41.78 | 60.84 |
| COCO 前 300 张 | 300 | 28.49 | 69.33 | 40.38 | 52.15 | 50.56 | 40.72 | 65.10 |

#实测 `tam_eval_subset.py agg {50,300}` 输出（%）。（Obj/Func/F1 为 IoU；ROUGE-L/METEOR 为生成 caption 与参考 caption 的自然语言指标；P/R 为名词 token 的像素精度/召回。）

#### 5.3 与原文对照

| 来源 | 数据集 | Obj-IoU | Func-IoU | F1-IoU |
| --- | --- | --- | --- | --- |
| 本轮 | COCO（n=300） | 28.49 | 69.33 | 40.38 |
| 原文 TAM（Qwen2-VL-2B） | COCO Caption | 27.37 | 68.44 | 39.10 |
| 差值 | — | +1.12 | +0.89 | +1.28 |

#实测 上表本轮行；#文献 原文行取 arXiv:2506.23270 Table 3。三项指标均落在原文 ±1.3 点内，且排序一致：Func-IoU 高（约 69%，功能词对应背景）而 Obj-IoU 偏低（约 28%，与原文同为该量级）——说明复现口径与原文一致，而非「换了评测方式后的巧合」。原文在 GranDf／OpenPSG 上报告 18.65/88.97/30.83 与 26.26/92.99/40.95，本轮未测 #文献 同上。

### 6 讨论

- **数值吻合**：Obj/Func/F1 三项与原文差距 ≤1.3 点，属预期内的「CUDA／设备／包版本差异」范围（原文 README 亦提示该点）#文献 仓库 README。Obj-IoU 略高于原文、Func-IoU 几乎持平，提示本地二值化前景与原文规模相当。
- **热力图可读性**：物体名词的激活集中在目标实例内部，且随 token 变化（demo 演进图），体现 TAM 相对单一 CAM 的「逐 token 且少冗余」特征 #实测 附件图片。
- **主要限制**：本机无 `texlive-xetex` 且无 sudo，`multimodal_process` 的文本相关性条被跳过（日志持续打印 `Skip text visualization...`），因此**只产出图像热图，未产出「词—区域」文本高亮条**——这是原文多模态可视化的另一半，属本轮缺项 #实测。其余限制见 §9。

### 7 结论

- TAM 在本地可完整复现：官方 `demo.py`（修复 bug 后）与 `eval.py`（改设备转移后）均跑通 #实测。
- COCO minival 子集 n=300 上 F1-IoU 40.38、Obj-IoU 28.49、Func-IoU 69.33，与原文 Qwen2-VL-2B 的 39.10／27.37／68.44 一致，复现判定为**成功** #实测 #文献。
- 热力图定性行为与原文一致：物体 token 点亮目标实例、背景被抑制 #实测 附件图片。
- 代码修复已推送至 fork `flyswxf/TAM` #实测。

### 8 产物与复现指引

| 产物 | 路径 |
| --- | --- |
| Fork（含修复） | `https://github.com/flyswxf/TAM`（commit `142071e`） |
| 官方仓库副本 | `/home/wangyufei/TAM/` |
| 子集评测驱动 | `/home/wangyufei/tam_eval_subset.py` |
| 三栏对照绘图脚本 | `/home/wangyufei/tam_panel.py` |
| demo 热力图 | `/home/wangyufei/TAM/imgs/vis_img/0..88.jpg` |
| COCO 三栏面板 | `/home/wangyufei/TAM/tam_panels/` |
| 报告插图 | `/home/wangyufei/Obsidian/Research/组会与实验/附件/图片/TAM/` |

复现命令（环境 `tam`，GPU 任务经 `gpu_run.sh`）：

```bash
# 单图 demo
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

### 9 未知项与后续轮次

- #未知 未跑 GranDf／OpenPSG，无法核对原文另两列的 18.65/88.97/30.83 与 26.26/92.99/40.95 #文献 Table 3。
- #未知 只取 COCO 前 300 张（占 minival 6%），未跑满 5,000；子集按文件名排序而非随机采样，可能存在分布偏差。
- #未知 未产出文本相关性条（缺 `texlive-xetex`）。后续若获 sudo 或可用 conda 方案，可补齐「词—区域」文本高亮。
- #未知 未做 ECI／RGF 消融（原文 Table 1 的 Baseline 21.23 与 Ours 27.37 对照），亦未验证多骨干（InternVL2／LLaVA）。
- #猜想 部分图片无 GT 匹配名词（如 “a man walking past a man…”）导致 Obj-IoU 为空，这解释了为何 Obj-IoU 的平均样本数少于 300；后续可按「含 COCO 类别名词」筛选子集以稳定该指标。
