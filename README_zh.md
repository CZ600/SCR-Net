# SCR-Net：面向高分辨率遥感影像拓扑保持道路提取的尺度条件精修网络

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3%2B-green.svg)](https://pytorch.org/)

**[English](README.md)**

SCR-Net 是一个从高分辨率遥感影像中提取道路网络的端到端框架。它把冻结的卫星预训练 DINOv3 ViT-L/16 的参数高效适配、一个在原生尺度上运行的卷积解码器，以及一个精修头（BRR）串联起来：概率图在哪里取阈值、缺口在哪里桥接、多余的区域在哪里剪除，这些通常放在后处理里的判断在这里都被改写成可微算子，与分割主网络一起训练。本仓库包含模型、训练与推理流程，以及论文所用的像素级与拓扑级评测。

```
影像 ──► ① 混合 DoRA–Adapter 编码器 ──► ② SCP ──► ③ 原生尺度解码器 ──► ④ BRR ──► 精修 logits
         冻结 DINOv3 ViT-L/16 + 道路感知 SPM   颈部      道路上下文瓶颈         区域精修
```

## 目录

- [亮点](#亮点)
- [方法概览](#方法概览)
- [安装](#安装)
- [数据准备](#数据准备)
- [训练](#训练)
- [推理](#推理)
- [评测](#评测)
- [在其他分割器上使用 BRR](#在其他分割器上使用-brr)
- [权重文件](#权重文件)
- [仓库结构](#仓库结构)
- [早期版本](#早期版本)
- [许可证](#许可证)
- [致谢](#致谢)
- [引用](#引用)

## 亮点

- **混合 DoRA–Adapter 编码器**从参数空间和特征空间两个层面让冻结的 DINOv3 编码器适配道路任务：DoRA 以幅度与方向解耦的形式更新四个等间距交互块内的线性层，道路感知的卷积空间先验则经多尺度可变形注意力注入 token 流。
- **尺度条件投影（SCP）**衔接 ViT 特征与紧凑的 CNN 解码器：每一层直接投影到较小的通道宽度，并以跨层共享的语义基底、全局上下文和尺度嵌入共同驱动的 FiLM 进行调制，再用尺度自适应的方向深度卷积强化道路的细长结构。
- **原生尺度解码器**直接在步长 4/8/16/32 上工作。多空洞率卷积与条带池化组成的道路上下文瓶颈让最粗一层获得沿道路轴向的长程视野，输出端逐级恢复到全分辨率，并融合步长 2 的浅层跳跃特征以保留细窄道路。
- **边界引导区域精修（BRR）**由上下文感知的 Logit 阈值、受显式监督的外边界图和边界门控的双向扩散组成，输出是在解码器 logits 上叠加的几何 Logit 更新，整个头部共 2.16 万参数。
- **统一且校准的目标函数**让解码器头在是否启用 BRR 时都使用同一套复合损失（交叉熵、批级软 Dice、软 clDice、边界与深度监督），道路概率因此在单一阈值 0.5 处保持校准；训练全程跟踪并验证 EMA 权重。
- **拓扑感知评测**在像素指标之外报告阈值扫描、APLS、TOPO-F1、骨架连通性与 Betti 数误差。

## 方法概览

**① 混合 DoRA–Adapter 编码器。** 编码器以 SAT-493M 卫星影像上预训练的 DINOv3 ViT-L/16 初始化，并全程冻结。DoRA（秩 16，dropout 0.05）注入第 5、11、17、23 块的 QKV、投影与 MLP 线性层，训练的只有低秩因子和逐通道幅度。与此并行，道路感知空间先验模块（SPM）在步长 2、4、8、16、32 上提取卷积特征，其中步长 4 的一级以方向深度卷积收尾；较粗的三个尺度通过多尺度可变形注意力与这几个块的 ViT token 交互，这一设计沿用 ViT-Adapter。随后的特征融合把两路特征合并为步长 {H/4, H/8, H/16, H/32} 上的四层金字塔：级联的亚像素上采样把步长 16 的 token 恢复到步长 4 与步长 8，一个可学习的逐像素、逐通道门控再把上采样后的步长 8 先验与高分辨率的步长 4 先验融合。步长 2 的浅层特征作为额外跳跃连接传给解码器。

**② 尺度条件投影。** 四个层级离开编码器时都处于同一个 1024 通道的 token 空间，而道路在不同步长下的形态差别很大。SCP 在每一层先用一个 1×1 投影直接映射到解码器通道宽度（128、128、256、256）。所有层共享一个 256 通道的非线性语义基底，它的全局平均与一个可学习的尺度嵌入经过两层 MLP，以 FiLM 的形式 `(1 + tanh(γ)) · Z_sp + β` 调制该层特有的特征；FiLM 头零初始化，增益始终落在 (0, 2) 之内。之后是一个方向块：各向异性的深度卷积（浅层用 1×7 与 7×1 条带并附带空洞 3×3，深层用紧凑的 1×3 与 3×1）加上 1×1 逐点混合，在单条残差下强化道路的细长几何。自顶向下的融合交给解码器完成。

**③ 原生尺度解码器。** 位于 H/32 的道路上下文瓶颈把三条空洞深度卷积分支（空洞率 1、2、4）与条带池化结合在一起。三个解码阶段依次上采样主干特征、拼接同分辨率的跳跃特征，再用带残差的卷积块进行精炼。输出端按 H/4 → H/2 → H 逐级恢复到全分辨率，并在此融合编码器步长 2 的浅层跳跃特征，细窄道路的边缘因此得以保留。H/8 与 H/16 上的辅助头接受深度监督。

**④ 边界引导区域精修。** 一系列可微的几何算子在解码器 logits 上完成精修，它们共享一个 16 通道的上下文，取自解码器的末级特征与最高分辨率跳跃特征。一个轻量网络预测逐像素的 Logit 偏移 Δτ，得到种子掩码 M⁰ = σ(logit(P_f) − Δτ)；它零初始化，训练开始时 M⁰ 等于道路概率 P_f。多尺度（3×3、5×5、7×7）深度卷积分支预测外边界图 B，其监督目标是 Dilate(Y) − Y：即使对于 1–2 像素宽的道路，B 在道路内部保持为 0，在两侧路沿为 1。随后是一个循环复用的方向精修器（1×7、7×1、3×3 与空洞 3×3 卷积，GroupNorm），权重共享地迭代三次：取正值的更新在边界置信度低的地方扩张掩码，取负值的更新修剪掩码。最终的精修 logits 是解码器 logits 加上几何 Logit 增量 `logit(M^R) − logit(P_f)`，输出的道路概率因此等于精修后的掩码 M^R。

无论是否启用 BRR，解码器头都使用同一套复合损失训练；软 clDice 项从第 5 个 epoch 起加入。BRR 从第一个 epoch 起就参与训练，其损失的权重在最初十个 epoch 内线性增长到 1：

```
L      = L_main + 0.5 · ramp · L_BRR
L_main = 交叉熵 + 1.0 · 批级软 Dice + 0.25 · 软 clDice
         + 0.25 · Sobel 边界 + 0.2 · 深度监督                                （解码器 logits）
L_BRR  = 0.5 · Focal(γ = 2) + 1.0 · 软 Dice + 0.25 · 软 clDice + 0.3 · 边界   （精修 logits）
         + 0.35 ·（BCE + Dice），作用于边界图 B        + 0.25 ·（Dice + 0.5 · clDice），作用于 M^R
```

## 安装

**1. 环境。** 先按本机 CUDA 版本安装 PyTorch（见 [pytorch.org](https://pytorch.org/get-started/locally/)），再安装其余依赖：

```bash
conda create -n scrnet python=3.10 -y
conda activate scrnet
pip install -r requirements.txt
```

**2. DINOv3 权重。** 编码器由 SAT-493M 上预训练的 DINOv3 ViT-L/16（`dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth`）初始化。请从 [DINOv3 发布页](https://ai.meta.com/dinov3/)（[GitHub](https://github.com/facebookresearch/dinov3)，适用 DINOv3 许可协议）获取该文件，并把本地路径填入 `model.backbone.pretrained_path`（命令行对应 `--pretrained-path`）。程序运行时不会联网下载任何权重。该文件只在训练时需要，训练好的权重文件已包含推理所需的全部参数。

**3. 可变形注意力算子（可选）。** 编码器中的多尺度可变形注意力附带一个 CUDA 扩展的源码：

```bash
cd scrnet/models/ops
python setup.py build_ext --inplace    # 需要 CUDA 工具包（nvcc）
```

扩展可导入时程序会自动使用它。其余情况（CPU，或没有编译扩展的机器）会回退到同一算子的纯 PyTorch 实现，功能完整，速度较慢。构建模型时日志会打印当前使用的后端。

## 数据准备

影像与标签按数据划分存放，命名沿用 DeepGlobe 的约定（影像为 `<id>_sat.jpg`，标签为 `<id>_mask.png`，道路像素值为 255）：

```
<dataset_root>/
├── train/
│   ├── data/    # <id>_sat.jpg | .jpeg | .png   RGB 瓦片
│   └── seg/     # <id>_mask.png                 单波段，道路 = 255
├── val/
│   ├── data/
│   └── seg/
└── test/
    ├── data/
    └── seg/     # 评测时需要
```

瓦片尺寸不限。在 `data.crop_mode: resize`（论文的协议）下，瓦片先缩放到网络输入尺寸做前向计算，道路概率再以 FP32 重采样回原始尺寸；`random_crop` 是另一种选择，在原始分辨率上裁剪训练。论文使用 DeepGlobe Road Extraction（0.5 m，1024×1024）与 WHU-RuR+（0.3–0.8 m，1024×1024）。

## 训练

### 快速开始

```bash
python train.py --config configs/deepglobe.yaml \
    --dataset-root /data/deepglobe \
    --pretrained-path /weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
```

`configs/deepglobe.yaml` 与 `configs/whu.yaml` 保存了论文在两个基准上的训练协议。全部设置都在同一个强类型配置里（`scrnet.ExperimentConfig`），其中最常用的几项也是 `train.py` 的命令行选项（`--epochs`、`--batch-size`、`--lr`、`--device`、`--resume`、`--seed`、`--output-dir`）。想快速检查环境是否就绪，可以复制一份配置，把 `data.max_train_samples` 与 `data.max_val_samples` 设成很小的数，再加上 `--epochs 2`。

| 设置 | 取值 | 配置项 |
| :--- | :--- | :--- |
| 输入尺寸 | 512 × 512 | `data.image_size` |
| 批大小 | 8（DeepGlobe 上完整模型为微批 4 配合 2 步梯度累积） | `data.batch_size`、`train.grad_accum_steps` |
| 训练轮数 | 100 | `train.num_epochs` |
| 优化器 | AdamW，学习率 2e-4（DoRA 参数取 0.5 倍），权重衰减 1e-2，归一化层与偏置不衰减 | `train.base_lr`、`train.dora_lr_scale`、`train.weight_decay` |
| 调度 | 5 轮线性预热，随后余弦退火至 1e-6 | `train.warmup_epochs`、`train.min_lr` |
| 混合精度 | bf16 自动混精 | `train.amp`、`train.amp_dtype` |
| 采样 | 温和的前景感知采样器，保底权重 0.25（DeepGlobe）/ 0.20（WHU-RuR+） | `data.use_tempered_sampler`、`data.sampler_min_weight` |
| 目标函数 | `L = L_main + 0.5 · ramp · L_BRR` | `loss.*` |
| BRR 调度 | 第 0 轮起启用，损失权重在 10 轮内线性增长 | `train.brr_start_epoch`、`train.brr_ramp_epochs` |
| EMA | 衰减率 0.995，预热 200 步；验证在 EMA 权重上进行 | `train.use_ema`、`train.ema_decay` |
| 权重选择 | 验证集上阈值 0.5 处道路 IoU 最高的一轮 | — |

参考硬件为单张 24 GB 显存的 GPU（RTX 4090），bf16 自动混精。完整模型共有 340.76M 权重，其中 37.51M（11.0%）为可训练参数；DoRA 层内保存了 50.46M 冻结的 DINOv3 权重。

### 输出与续训

```
<output_dir>/
├── config_resolved.yaml          # 本次训练使用的配置
├── metrics.jsonl                 # 每一轮的验证记录
├── train.log
├── foreground_ratios_cache.json  # 训练瓦片的道路像素占比
└── checkpoints/
    ├── latest.pth                # 权重 + 优化器 / 调度器 / EMA 状态，用于续训
    ├── best.pth                  # 验证集表现最好那一轮的权重，用于推理
    ├── best_stage1.pth           # 仅在分阶段启用 BRR 时出现（train.brr_start_epoch > 0）
    └── epoch_XXX.pth             # 每 train.save_interval 轮保存一次（默认 10，0 表示不保存）
```

TensorBoard 事件文件写入 `<train.log_dir>/<name>/`（`tensorboard --logdir outputs/tensorboard`）。重复执行同一条命令会从 `latest.pth` 继续（`resume: auto`）；加 `--resume none` 则从头开始。每一轮都在 EMA 权重上验证：整个验证集累计到同一个混淆矩阵里，在阈值 0.5 处以及 `train.threshold_sweep` 的扫描范围内统计指标；APLS、TOPO-F1 与 Betti 数误差可以在训练结束后用 `evaluate.py` 计算。

### 消融链

论文的逐项累加组件消融由一组各自完整的配置复现：

| 步骤 | 配置 |
| :--- | :--- |
| `deepglobe_c0`、`whu_c0` | 冻结 DINOv3 + 可学习查询 token（无 SPM），无 DoRA，普通 1×1 投影，无 BRR |
| `deepglobe_c1`、`whu_c1` | + 道路感知空间先验模块（SPM） |
| `deepglobe_c2`、`whu_c2` | + DoRA |
| `deepglobe_c3`、`whu_c3` | + 尺度条件投影（SCP） |
| `deepglobe.yaml`、`whu.yaml` | + BRR，即完整的 SCR-Net（步骤 C4） |

```bash
python train.py --config configs/ablation/deepglobe_c3.yaml \
    --dataset-root /data/deepglobe \
    --pretrained-path /weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
```

在 DeepGlobe 上，C0–C3 以批大小 8 训练；完整模型因为多了全分辨率的 BRR 激活，改用微批 4 配合 2 步梯度累积，有效批大小同为 8。

精修头内部的各个算子都是 `model.brr` 下的开关，BRR 的内部变体只需在配置副本里改一行：`diffusion_iterations: 0` 关闭扩散阶段（论文中的 N = 0 变体），`use_adaptive_threshold: false` 去掉自适应阈值，`diffusion_use_pruning: false` 只保留生长，`use_soft_morph: true` 插入可微软闭运算，`mode: conv_only` 把 BRR 换成参数量相当的普通两层卷积精修头，并在同一目标函数下训练。

## 推理

### 命令行

```bash
python predict.py --checkpoint outputs/deepglobe/checkpoints/best.pth \
    --input-dir /data/deepglobe/test/data \
    --output-dir outputs/deepglobe/predictions
```

| 选项 | 含义 |
| :--- | :--- |
| `--threshold` | 作用于原始分辨率概率图的阈值（默认 0.5，即论文取值） |
| `--tta flip4` \| `--tta d4_8` | 对四种翻转 / 八种二面体视角的预测在 FP32 下取平均（论文中用于阈值敏感性分析） |
| `--mode sliding_window` | 以带高斯重叠融合的原始分辨率滑窗推理代替瓦片缩放（`--window-size`、`--stride`） |
| `--no-ema` | 使用权重文件中的原始权重，而非其中保存的 EMA 权重 |
| `--merge-dora` | 把 DoRA 层合并进普通线性层，加快推理 |
| `--save-probs` | 同时保存 FP32 概率图（`<output_dir>/probs/<id>_prob.npy`） |
| `--device` | auto（默认）、cuda 或 cpu |

默认流程遵循论文的评测协议：瓦片缩放到权重文件中记录的网络输入尺寸（512×512），道路概率以 FP32 计算，经双线性插值恢复到瓦片原始尺寸后再做阈值化。掩码写入 `<output_dir>/masks/<id>_pred.png`（0 / 255）。

### Python 接口

```python
from scrnet import SCRNetV2Predictor

predictor = SCRNetV2Predictor.from_checkpoint("outputs/deepglobe/checkpoints/best.pth", device="cuda")
mask, probability = predictor.predict_mask(image_rgb)   # uint8（0 / 255）与 float32，原始尺寸
```

### 查看精修的各个阶段

前向过程可以返回 BRR 的全部中间量，便于可视化：

```python
import cv2
import numpy as np
import torch

model = predictor.model                                     # 由权重文件构建，评测模式，BRR 已启用
tile = cv2.resize(image_rgb, (512, 512)).astype(np.float32) / 255.0
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)                    # ImageNet 统计量
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
x = torch.from_numpy((tile - mean) / std).permute(2, 0, 1)[None].to("cuda")

with torch.no_grad():
    out = model(x, return_dict=True)

out["base_logits"]       # 解码器 logits L
out["logits"]            # 精修 logits
out["geo_mask"]          # 精修掩码 M^R
out["threshold_map"]     # 自适应概率阈值 σ(Δτ)
out["boundary_map"]      # 外边界图 B
out["morph_mask"]        # 种子掩码 M⁰（含可选的软闭运算）
```

## 评测

```bash
python evaluate.py --checkpoint outputs/deepglobe/checkpoints/best.pth --dataset-root /data/deepglobe --split test
```

脚本在某个数据划分的全部瓦片上运行模型，并在瓦片原始分辨率上报告三组指标：

- 选定阈值（`--threshold`，默认 0.5）下的**像素指标**：精确率、召回率、F1、总体精度、MIoU 与道路 IoU，整个划分累计到同一个混淆矩阵；
- 同一组像素指标在 0.30 至 0.70（步长 0.05）上的**阈值扫描**；
- **拓扑指标**：骨架连通性、APLS（SpaceNet 协议）、TOPO-F1（沿骨架每隔 15 像素采样顶点，在 5 像素内判定匹配）以及 Betti-0 / Betti-1 误差。

`--no-topo` 跳过拓扑指标，`--no-apls` 只跳过最耗时的 APLS，`--tta flip4` 启用测试时增强，`--max-samples` 限制瓦片数量，`--save-masks` 保存二值预测。结果写入 `evaluation_metrics.json` 与 `evaluation_metrics.txt`，默认位于权重文件夹旁边的 `<run>/eval_<split>`（可用 `--output-dir` 指定）。每个案例编号只评测一次，参考掩码按 `<id>_mask.png`、`<id>_mask.tif`、`<id>.png`、`<id>.tif` 的顺序查找。

## 在其他分割器上使用 BRR

BRR 是一个自包含的头部：输入两分类 logits 和两个解码器特征，自行从中构建上下文，返回精修 logits 以及其损失所需的中间量。

```python
import torch.nn as nn
from scrnet.config import BRRConfig, LossConfig
from scrnet.losses import SCRNetV2Loss
from scrnet.models.brr import BRRV2PostProcessor


class SegmenterWithBRR(nn.Module):
    """segmenter(x) 需返回 (logits, 末级特征, 最高分辨率跳跃特征)。"""

    def __init__(self, segmenter, last_channels, skip_channels):
        super().__init__()
        self.segmenter = segmenter
        self.brr = BRRV2PostProcessor(
            BRRConfig(), num_classes=2, decoder_feat_channels=last_channels, skip_feat_channels=skip_channels
        )

    def forward(self, x):
        logits, last_feature, skip = self.segmenter(x)
        out = self.brr(logits, last_feature, skip)
        return {
            "base_logits": logits,
            "logits": out["refined_logits"],
            "brr_active": True,
            "boundary_logits": out["boundary_logits"],
            "geo_mask": out["geo_mask"],
        }


model_out = model(x)
loss, logs = SCRNetV2Loss(LossConfig())(model_out, target, epoch=0, brr_weight_scale=1.0)
# target 为整数标签 (B, H, W)，取值 {0, 1}；brr_weight_scale 是 [0, 1] 内的爬坡系数
```

两个特征各由一个 1×1 卷积压缩到上下文宽度，分辨率与 logits 不一致时会自动重采样；把其中任一个传为 `None`，BRR 就只依据 logits 与另一个特征工作。

## 权重文件

一个权重文件保存模型参数与缓冲区、EMA 影子权重、优化器 / 调度器状态、轮次及其验证摘要，以及完整的 `ExperimentConfig`。DoRA 层中的冻结 DINOv3 权重以持久缓冲区的形式保存在其中，模型可以仅凭权重文件重建，推理时不需要 DINOv3 权重。`SCRNetV2Predictor.from_checkpoint(path)` 按保存的配置构建模型并严格加载，以评测模式、启用 BRR 的状态返回，默认使用 EMA 权重。在 CUDA 上，前向计算采用权重文件中记录的自动混精设置（已发布的配置为 bf16），概率的合并与缩放则在 FP32 下进行。

两个基准数据集上的训练权重将在论文发表后公开。

## 仓库结构

```
scrnet/
├── models/
│   ├── scrnet.py         # SCRNetV2 与 build_model
│   ├── backbone.py       # 冻结 DINOv3 + 道路感知 SPM + 可变形交互
│   ├── blocks.py         # 亚像素上采样与门控融合
│   ├── dora.py           # DoRA 层及其向 ViT 块的注入
│   ├── ms_deform_attn.py # 多尺度可变形注意力（CUDA 扩展或 PyTorch 实现）
│   ├── ops/              # CUDA 扩展源码
│   ├── neck.py           # 尺度条件投影（SCP）
│   ├── decoder.py        # 带道路上下文瓶颈的原生尺度解码器
│   ├── brr.py            # 边界引导区域精修
│   └── soft_morph.py     # 可选的可微软形态学
├── dinov3/               # 编码器使用的 ViT 骨干
├── losses/               # 复合目标函数与软 clDice
├── data/dataset.py       # 瓦片读取、数据增广、温和前景采样器
├── engine/               # 训练循环、EMA、推理、像素指标
├── metrics/              # APLS 与拓扑指标
└── config.py             # ExperimentConfig
configs/                  # deepglobe.yaml、whu.yaml 与消融链 c0–c3
train.py · predict.py · evaluate.py
```

## 早期版本

本仓库的初始版本（1.0.0）保留在 git 历史中（提交 `f15fdfd`），其中是 SCR-Net 的一套早期实现，解码器、投影颈部、精修头与两阶段训练方式都与现在不同。当前代码（2.0.0）是论文对应的实现，两个版本的权重文件不能互换。

## 许可证

SCR-Net 的代码以 [GNU General Public License v3.0](LICENSE) 发布。第三方组件保留各自的许可证，详见 [NOTICE](NOTICE)。

## 致谢

SCR-Net 的工作建立在 [DINOv3](https://github.com/facebookresearch/dinov3)（骨干网络与卫星预训练权重）、[ViT-Adapter](https://github.com/czczup/ViT-Adapter)（空间先验与交互设计）、[DoRA](https://arxiv.org/abs/2402.09353)（权重分解低秩适配）与 [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR)（多尺度可变形注意力）之上。道路上下文瓶颈借鉴了 [D-LinkNet](https://arxiv.org/abs/1804.01901) 与 [Strip Pooling](https://arxiv.org/abs/2003.13328) 的思想，拓扑损失遵循 [clDice](https://arxiv.org/abs/2003.07311)，评测实现了 SpaceNet 的 APLS 协议与 RoadTracer 的顶点匹配协议。

## 引用

如果 SCR-Net 对你的研究有帮助，请引用我们的论文，参考文献将在论文发表后补充于此。
