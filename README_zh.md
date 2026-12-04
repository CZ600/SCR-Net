# SCR-Net：面向高分辨率遥感影像拓扑保持道路提取的尺度条件精修网络

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3%2B-green.svg)](https://pytorch.org/)

**[English](README.md)**

SCR-Net 是一个从高分辨率遥感影像中提取道路网络的端到端框架。它把冻结的卫星预训练 DINOv3 ViT-L/16 的参数高效适配，与一个可学习的精修头结合在一起：阈值化、形态学闭运算、区域生长这些传统的后处理步骤在这里都被改写成可微算子，粗分割与结构精修因此在同一个网络里联合训练。本仓库包含模型、训练与推理流程，以及论文所用的像素级与拓扑级评测。

```
影像 ──► ① 混合 DoRA–Adapter 编码器 ──► ② SCP ──► ③ U-Net 解码器 ──► ④ BRR ──► 精修 logits
         冻结 DINOv3 ViT-L/16 + SPM/MSDA   颈部      粗分割 logits      区域精修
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
- [许可证](#许可证)
- [致谢](#致谢)
- [引用](#引用)

## 亮点

- **混合 DoRA–Adapter 微调**从两个层面同时让冻结的 DINOv3 编码器适配道路任务：DoRA 以幅度与方向解耦的形式更新四个交互块内的线性层，卷积空间先验则经多尺度可变形注意力注入 token 流。
- **尺度条件投影（SCP）**衔接 ViT 特征与轻量级 CNN 解码器：跨尺度共享的投影与尺度特定的投影、有界 FiLM 调制、方向深度可分离卷积，以及自顶向下的融合路径。
- **边界引导区域精修（BRR）**把逐像素自适应软阈值、可学习软形态学闭运算和边界门控的迭代区域生长统一在一个端到端可训练的模块里，参数量约 4.3 万。
- **两阶段联合训练**让精修头与分割主网络在同一个目标下协同优化。
- **拓扑感知评测**在像素指标之外报告 APLS、TOPO-F1、骨架连通性与 Betti 数误差。

## 方法概览

**① 混合 DoRA–Adapter 编码器。** 编码器以 SAT-493M 卫星影像上预训练的 DINOv3 ViT-L/16 初始化，并全程冻结。DoRA（秩 16）注入第 2、6、15、23 块的 QKV、投影与 MLP 线性层，训练的只有低秩因子和逐通道幅度。与此并行，空间先验模块（SPM）在步长 4、8、16、32 上提取卷积特征，其中较粗的三个尺度通过多尺度可变形注意力与 ViT token 交互，这一设计沿用 ViT-Adapter。编码器末端的多尺度特征融合把两路特征合并为四层金字塔：级联的亚像素上采样把步长 16 的 token 恢复到步长 4 与步长 8，一个可学习的逐像素、逐通道门控再把上采样后的步长 8 先验与高分辨率的步长 4 先验融合，细窄道路的边缘因此得以保留。

**② 尺度条件投影。** 四个层级的特征离开编码器时都处于同一个 1024 通道的 token 空间，而道路在不同步长下的形态差别很大。SCP 在每一层先用一个跨层共享权重的 1×1 投影和一个该层独享的 1×1 投影，把特征压缩到 128 通道的瓶颈空间；随后让共享特征通过 FiLM 调制尺度特定的特征，缩放系数经 `tanh` 限幅，bf16 训练下激活值保持稳定。由方向深度可分离卷积（1×5、5×1 与 3×3 三条支路）构成的残差块强化道路的细长几何结构，自顶向下的路径借助最近邻上采样把深层语义传递到浅层。

**③ 轻量级 U-Net 解码器。** 三个解码阶段依次用 2×2 转置卷积上采样主干特征、拼接同分辨率的跳跃特征，再经过两个 3×3 Conv–BN–ReLU 块；最后的 1×1 分类卷积在全分辨率上输出两通道的粗分割 logits。

**④ 边界引导区域精修。** BRR 把后处理链路改写为可微算子。一个轻量子网预测逐像素阈值，得到软种子掩码；基于乘积 t-范数的可学习软闭运算弥合像素级的细小断裂并滤除孤立种子，其 5×5 结构元素的权重参与训练；多尺度边界分支估计道路的终止位置，三次权重共享的生长迭代只在边界置信度低的地方扩张掩码；最后的重建头融合生长后的掩码、道路概率、边界图以及来自解码器的 16 通道上下文特征，输出精修后的 logits。

训练采用两阶段调度。第一阶段只优化分割主网络，让 BRR 之后接收到有实际意义的概率场；从 `refinement_start_epoch` 起，总目标为

```
L      = L_seg + 0.3 · L_BRR
L_seg  = 交叉熵 + 0.25 · 软 Dice                         （粗分割 logits）
L_BRR  = 1.0 · Focal(γ = 2.5) + 1.2 · 软 Dice + 0.6 · 边界   （精修 logits）
```

## 安装

**1. 环境。** 先按本机 CUDA 版本安装 PyTorch（见 [pytorch.org](https://pytorch.org/get-started/locally/)），再安装其余依赖：

```bash
conda create -n scrnet python=3.10 -y
conda activate scrnet
pip install -r requirements.txt
```

**2. DINOv3 权重。** 编码器由 SAT-493M 上预训练的 DINOv3 ViT-L/16（`dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth`）初始化。请从 [DINOv3 发布页](https://ai.meta.com/dinov3/)（[GitHub](https://github.com/facebookresearch/dinov3)，适用 DINOv3 许可协议）获取该文件，并把本地路径传给 `dinov3_path`。程序运行时不会联网下载任何权重。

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

瓦片尺寸不限：前向计算时缩放到网络输入尺寸，预测结果再重采样回原始尺寸。论文使用 DeepGlobe Road Extraction（0.5 m，1024×1024）与 WHU-RuR+（0.3–0.8 m，1024×1024）。

## 训练

### 快速开始

```bash
python train.py --config configs/scrnet.yaml \
    --set dataset_root=/data/deepglobe \
    --set dinov3_path=/weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
```

`configs/scrnet.yaml` 保存了论文的训练协议。任意顶层配置项都可以用 `--set key=value` 覆盖（值按 YAML 读取：数字、`true`/`false`、`null`，以及 `[512,512]` 这样的列表）；再加一个 `--config` 文件可以叠加覆盖，修改 `model` 下的结构参数就用这种方式。

| 设置 | 取值 | 配置项 |
| :--- | :--- | :--- |
| 输入尺寸 | 512 × 512 | `image_size` |
| 批大小 | 4 | `batch_size` |
| 训练轮数 | 100 | `num_epochs` |
| 精修头加入 | 第 31 轮 | `refinement_start_epoch: 30` |
| 优化器 | AdamW，学习率 2e-4，权重衰减 1e-4 | `learning_rate`、`weight_decay` |
| 调度 | 5 轮线性预热（从 0.1 倍学习率起），余弦退火至 1e-6 | `warmup_epochs`、`min_learning_rate` |
| 混合精度 | bf16 自动混精 | `amp: bf16` |
| 采样 | 道路占比加权的采样器 | `foreground_sampler` |
| 目标函数 | `L = L_seg + 0.3 · L_BRR` | `seg_dice_weight`、`refinement_loss_weight`、`brr_*` |
| 权重选择 | 验证集道路 IoU 均值最高的一轮 | — |

参考硬件为单张 24 GB 显存的 GPU（RTX 4090），bf16 自动混精。想快速检查环境是否就绪，可以在很小的数据子集上训练两轮，并让 BRR 立即加入：

```bash
python train.py --config configs/scrnet.yaml --set dataset_root=... --set dinov3_path=... \
    --set output_dir=outputs/smoke --set max_train_samples=32 --set num_epochs=2 \
    --set refinement_start_epoch=1 --set val_topology_interval=1
```

### 输出与续训

```
<output_dir>/
├── checkpoints/
│   ├── latest.pth     # 权重 + 优化器 / 调度器状态，用于续训
│   ├── best.pth       # 验证集表现最好那一轮的权重，用于推理
│   └── epoch_XXX.pth  # 每 save_interval 轮保存一次（0 表示不保存）
└── logs/
    ├── train.log
    └── tb/<run>/      # tensorboard --logdir <output_dir>/logs/tb
```

重复执行同一条命令会从 `latest.pth` 继续（`resume: auto`）；加 `--set resume=none` 则从头开始。每隔 `val_topology_interval` 轮，会在验证集上计算 APLS、TOPO-F1 与 Betti 数误差，并写入 TensorBoard。

### 消融链

模型的开关式配置对应论文的累加组件消融。`configs/ablation/` 下的每个文件只改动该步骤涉及的开关：

| 步骤 | 配置 |
| :--- | :--- |
| `c0` | 冻结 DINOv3 + 可学习查询 token（无 SPM），普通投影，无 DoRA，无 BRR |
| `c1` | + 空间先验模块（SPM） |
| `c2` | + DoRA |
| `c3` | + 尺度条件投影（SCP） |
| `c4` | + BRR，即完整的 SCR-Net（`configs/scrnet.yaml`） |

```bash
python train.py --config configs/scrnet.yaml --config configs/ablation/c3.yaml --set dataset_root=...
```

关于这条消融链有两点需要了解。`c0` 没有 SPM，查询 token 的尺寸固定，因此要求 512×512 的输入。消融配置文件里 `seg_dice_weight` 设为 `0.0`：论文中的 C0–C3 模型只用类别加权交叉熵训练，软 Dice 项属于完整模型的目标函数。

## 推理

### 命令行

```bash
python predict.py --checkpoint outputs/scrnet/checkpoints/best.pth \
    --dinov3_path /weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
    --input_dir /data/deepglobe/test/data \
    --output_dir outputs/scrnet/predictions
```

| 选项 | 含义 |
| :--- | :--- |
| `--threshold` | 作用于全分辨率概率图的阈值（默认 0.8，即论文取值） |
| `--tta` | 对四种翻转配置的预测取平均（论文中仅用于阈值敏感性分析） |
| `--no_prob` | 不保存概率图 |
| `--amp bf16` | 在 CUDA 上以 bf16 自动混精运行（默认全精度） |
| `--image_size H W` | 网络输入尺寸（默认为权重文件中记录的训练尺寸） |

整个流程遵循论文的评测协议：瓦片缩放到网络输入尺寸，道路概率量化为 uint8，经双线性插值恢复到瓦片原始尺寸后再做阈值化。掩码写入 `<output_dir>/predict/<id>_pred.png`（0 / 255），概率图写入 `<output_dir>/prob/<id>_prob.png`。

### Python 接口

```python
from scrnet import RoadPredictor, read_image_rgb

predictor = RoadPredictor("outputs/scrnet/checkpoints/best.pth",
                          dinov3_path="/weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth")
image = read_image_rgb("896_sat.jpg")                    # RGB，原始尺寸
probability, mask = predictor.predict(image, tta=False)  # 原始尺寸下的 uint8 数组
```

### 查看精修的各个阶段

前向过程可以返回 BRR 的全部中间量，便于可视化：

```python
import torch
from scrnet import load_scrnet

model, checkpoint = load_scrnet("outputs/scrnet/checkpoints/best.pth")  # 评测模式，BRR 已启用
x = predictor.preprocess(image)                   # (1, 3, H, W)，已按 ImageNet 统计量归一化
with torch.no_grad():
    refined_logits, coarse_logits, maps = model(x, return_intermediates=True)

maps["prob"]          # 粗分割道路概率 P_f
maps["threshold"]     # 逐像素自适应阈值 τ
maps["seed_mask"]     # 软种子掩码 M⁰
maps["closed_mask"]   # 可学习软闭运算之后 Mᴿ
maps["boundary"]      # 多尺度边界置信度 B
maps["grown_masks"]   # 列表，每次生长迭代对应一个掩码
maps["context"]       # 解码器上下文 E
```

## 评测

```bash
python evaluate.py --pred_dir outputs/scrnet/predictions/predict --mask_dir /data/deepglobe/test/seg
```

像素级指标——精确率、召回率、F1、总体精度、MIoU 与道路 IoU——在整个测试集上用同一个混淆矩阵累计得到。拓扑指标包括骨架连通性、APLS（SpaceNet 协议）、TOPO-F1（沿骨架的顶点匹配协议）以及 Betti-0 / Betti-1 误差。全部指标在原始分辨率上计算。`--no_apls` 跳过最耗时的 APLS，`--workers` 设置进程数，结果写入 `predict` 文件夹旁边的 `metrics.json`。

骨架连通性使用 OpenCV contrib 中的 Zhang-Suen 细化；把 `opencv-python` 换成 `opencv-contrib-python` 即可与论文数值严格对齐（未安装时回退到 scikit-image）。

## 在其他分割器上使用 BRR

BRR 是一个自包含的头部：输入两分类 logits 和可选的上下文张量，输出精修后的 logits。任何分割器都可以接入，论文中的跨架构实验（U-Net、DeepLabv3+、HRNet）就是这样完成的。

```python
import torch
import torch.nn as nn
from scrnet import BoundaryGuidedRegionRefinement


def context_adapter(in_channels, out_channels=8):
    """1x1 Conv-BN-ReLU：把解码器特征压缩成少量上下文通道。"""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SegmenterWithBRR(nn.Module):
    """segmenter(x) 需返回 (logits, 末级特征, 最高分辨率跳跃特征)。"""

    def __init__(self, segmenter, last_channels, skip_channels):
        super().__init__()
        self.segmenter = segmenter
        self.decoder_context = context_adapter(last_channels)
        self.skip_context = context_adapter(skip_channels)
        self.brr = BoundaryGuidedRegionRefinement(num_classes=2, extra_feature_channels=16)

    def forward(self, x):
        logits, last_feature, skip = self.segmenter(x)
        context = torch.cat([self.decoder_context(last_feature), self.skip_context(skip)], dim=1)
        return self.brr(logits, context)          # 精修后的 logits
```

精修头的结构损失可以直接调用：

```python
brr_loss, parts = model.brr.compute_loss(refined_logits, target, focal_alpha=(0.0226, 0.9774), focal_gamma=2.5)
loss = seg_loss + 0.3 * brr_loss                  # target 为整数标签 (B, H, W)
```

不设置 `extra_feature_channels`（或传入 `extra_features=None`）时，BRR 只依据 logits 工作。特征的分辨率需要与 logits 一致，不一致时先做插值。

## 权重文件

一个权重文件保存训练得到的参数与缓冲区、模型配置、轮次以及最佳验证轮的指标。冻结的 DINOv3 权重不会写入其中：每次构建模型时从 DINOv3 权重文件恢复，权重文件因此只有可训练部分的大小。`scrnet.load_scrnet(path, dinov3_path)` 按保存的配置构建模型，并以评测模式、启用 BRR 的状态返回；省略 `dinov3_path` 时，若训练时记录的路径仍然存在，就使用该路径。

研究代码库写出的权重文件（带 `model_info` 字段的 `latest.pth` / `best.pth`）也可以用同样的方式加载，张量名称会在读取时自动转换。论文中的表格是在推理阶段使用三次软闭运算迭代得到的，`predict.py --morph_iterations 3` 可以复现这一设置；默认值是模型训练时使用的迭代次数。

两个基准数据集上的训练权重将在论文发表后公开。

## 仓库结构

```
scrnet/
├── models/
│   ├── scrnet.py         # SCRNet、SCRNetConfig、build_scrnet
│   ├── adapter.py        # 混合 DoRA–Adapter 编码器：SPM、交互块、特征融合
│   ├── dora.py           # DoRA 层及其向 ViT 块的注入
│   ├── ms_deform_attn.py # 多尺度可变形注意力（CUDA 扩展或 PyTorch 实现）
│   ├── ops/              # CUDA 扩展源码
│   ├── scp.py            # 尺度条件投影
│   ├── decoder.py        # U-Net 解码器
│   └── refinement.py     # BRR 及其损失
├── dinov3/               # 编码器使用的 ViT 骨干
├── data/dataset.py       # 瓦片读取、数据增广、道路占比采样器
├── engine/               # 训练配置与训练循环
├── metrics/              # 像素、连通性、APLS 与拓扑指标
├── inference.py          # RoadPredictor
├── evaluation.py         # evaluate_predictions
└── weights.py            # 权重文件读写
configs/                  # scrnet.yaml 与消融链 c0–c3
train.py · predict.py · evaluate.py
```

## 许可证

SCR-Net 的代码以 [GNU General Public License v3.0](LICENSE) 发布。第三方组件保留各自的许可证，详见 [NOTICE](NOTICE)。

## 致谢

SCR-Net 的工作建立在 [DINOv3](https://github.com/facebookresearch/dinov3)（骨干网络与卫星预训练权重）、[ViT-Adapter](https://github.com/czczup/ViT-Adapter)（空间先验与交互设计）、[DoRA](https://arxiv.org/abs/2402.09353)（权重分解低秩适配）与 [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR)（多尺度可变形注意力）之上。评测实现了 SpaceNet 的 APLS 协议与 RoadTracer 的顶点匹配协议。

## 引用

如果 SCR-Net 对你的研究有帮助，请引用我们的论文，参考文献将在论文发表后补充于此。
