# SCR-Net: Scale-Conditioned Refinement Network for Topology-Preserving Road Extraction

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3%2B-green.svg)](https://pytorch.org/)

**[中文文档](README_zh.md)**

SCR-Net is an end-to-end framework for extracting road networks from high-resolution remote sensing imagery. It couples a parameter-efficient adaptation of a frozen, satellite-pretrained DINOv3 ViT-L/16 with a refinement head that turns the classical post-processing steps — thresholding, morphological closing and region growing — into differentiable operators, so that the coarse segmentation and the structural clean-up are trained together. This repository contains the model, the training and inference pipeline, and the pixel-level and topological evaluation used in the paper.

```
image ──► ① hybrid DoRA–Adapter encoder ──► ② SCP ──► ③ U-Net decoder ──► ④ BRR ──► refined logits
          frozen DINOv3 ViT-L/16 + SPM/MSDA   neck      coarse logits      refinement
```

## Table of contents

- [Highlights](#highlights)
- [Method overview](#method-overview)
- [Installation](#installation)
- [Data preparation](#data-preparation)
- [Training](#training)
- [Inference](#inference)
- [Evaluation](#evaluation)
- [Using BRR with other segmenters](#using-brr-with-other-segmenters)
- [Checkpoints](#checkpoints)
- [Repository structure](#repository-structure)
- [License](#license)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

## Highlights

- **Hybrid DoRA–Adapter tuning** adapts the frozen DINOv3 encoder to roads from two sides at once: DoRA updates the linear layers of four interaction blocks in a decomposed magnitude-and-direction form, while a convolutional spatial prior is injected into the token stream through multi-scale deformable attention.
- **Scale-Conditioned Projection (SCP)** bridges the ViT features and a lightweight CNN decoder with a projection shared across scales, a scale-specific one, bounded FiLM modulation, directional depthwise convolutions and a top-down fusion path.
- **Boundary-guided Region Refinement (BRR)** unifies per-pixel adaptive soft thresholding, learnable soft morphological closing and boundary-gated iterative region growing in one end-to-end trainable module of about 43K parameters.
- **Joint two-stage training** lets the refinement head and the segmenter co-adapt under one objective.
- **Topology-aware evaluation** reports pixel metrics together with APLS, TOPO-F1, skeleton connectivity and Betti-number errors.

## Method overview

**① Hybrid DoRA–Adapter encoder.** The encoder is initialised from DINOv3 ViT-L/16 pretrained on SAT-493M and stays frozen. DoRA (rank 16) is injected into the QKV, projection and MLP layers of the blocks 2, 6, 15 and 23, so only low-rank factors and per-channel magnitudes are trained. In parallel, a spatial prior module (SPM) extracts convolutional features at strides 4, 8, 16 and 32; the three coarser ones exchange information with the ViT tokens through multi-scale deformable attention, following the ViT-Adapter design. At the end of the encoder a feature fusion stage merges both streams into a four-level pyramid: cascaded sub-pixel upsampling restores the stride-4 and stride-8 levels from the stride-16 tokens, and a learned per-pixel, per-channel gate fuses the upsampled stride-8 prior with the high-resolution stride-4 prior, which keeps the edges of narrow roads sharp.

**② Scale-conditioned projection.** All four levels leave the encoder in one 1024-channel token space, although roads look very different across strides. At every level SCP applies a 1×1 projection whose weights are shared by all levels and a level-specific 1×1 projection, both into a 128-channel bottleneck. The shared features then modulate the level-specific ones through FiLM whose scale factor is bounded by `tanh`, which keeps the activation stable under bf16 training. A residual block of directional depthwise convolutions (1×5, 5×1 and 3×3 branches) reinforces elongated road structures, and a top-down path with nearest-neighbour upsampling passes semantic context from the deep levels to the shallow ones.

**③ Lightweight U-Net decoder.** Three decoder stages upsample the main stream with 2×2 transposed convolutions, concatenate the skip feature of the same resolution and apply two 3×3 Conv–BN–ReLU blocks. A final 1×1 classifier outputs the coarse two-channel logits at full resolution.

**④ Boundary-guided region refinement.** BRR rewrites the post-processing chain as differentiable operators. A small subnet predicts a per-pixel threshold, giving a soft seed mask. A learnable soft closing based on the product t-norm bridges pixel-scale gaps and removes isolated seeds; the weights of its 5×5 structuring element are trained. A multi-scale boundary branch estimates where roads end, and three weight-shared growing iterations expand the mask only where the boundary confidence is low. A reconstruction head finally combines the grown mask, the road probability, the boundary map and a 16-channel context vector taken from the decoder to produce the refined logits.

Training follows a two-stage schedule. The first stage optimises the segmenter alone, so that BRR later receives meaningful probabilities instead of random activations; from `refinement_start_epoch` on, the total objective is

```
L      = L_seg + 0.3 · L_BRR
L_seg  = cross-entropy + 0.25 · soft Dice                    (coarse logits)
L_BRR  = 1.0 · focal(γ = 2.5) + 1.2 · soft Dice + 0.6 · boundary   (refined logits)
```

## Installation

**1. Environment.** Install PyTorch for your CUDA toolkit first (see [pytorch.org](https://pytorch.org/get-started/locally/)), then the remaining dependencies:

```bash
conda create -n scrnet python=3.10 -y
conda activate scrnet
pip install -r requirements.txt
```

**2. DINOv3 weights.** The encoder is initialised from the DINOv3 ViT-L/16 model pretrained on SAT-493M (`dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth`). Obtain the file from the [DINOv3 release](https://ai.meta.com/dinov3/) ([GitHub](https://github.com/facebookresearch/dinov3); the DINOv3 License Agreement applies) and pass its local path as `dinov3_path`. Weights are never downloaded at run time.

**3. Deformable attention operator (optional).** The multi-scale deformable attention of the encoder is shipped with a compiled CUDA extension:

```bash
cd scrnet/models/ops
python setup.py build_ext --inplace    # needs a CUDA toolkit (nvcc)
```

The package uses the extension when it is importable. In every other case — CPU, or a machine without the compiled operator — it falls back to a pure-PyTorch implementation of the same operator, which is fully functional and slower. The active back end is printed when a model is built.

## Data preparation

Images and labels are stored per split with the DeepGlobe naming convention (`<id>_sat.jpg` images, `<id>_mask.png` labels; road pixels are 255):

```
<dataset_root>/
├── train/
│   ├── data/    # <id>_sat.jpg | .jpeg | .png   RGB tiles
│   └── seg/     # <id>_mask.png                 single band, road = 255
├── val/
│   ├── data/
│   └── seg/
└── test/
    ├── data/
    └── seg/     # required by the evaluation
```

Tiles can have any size: they are resized to the network input for the forward pass and the predictions are resampled back to the native size. The paper uses DeepGlobe Road Extraction (0.5 m, 1024×1024) and WHU-RuR+ (0.3–0.8 m, 1024×1024).

## Training

### Quick start

```bash
python train.py --config configs/scrnet.yaml \
    --set dataset_root=/data/deepglobe \
    --set dinov3_path=/weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
```

`configs/scrnet.yaml` holds the protocol of the paper. Any top-level key can be overridden with `--set key=value` (values are read as YAML: numbers, `true`/`false`, `null`, lists such as `[512,512]`); a second `--config` file layers on top of the first one and is the way to change architecture keys under `model`.

| Setting | Value | Config key |
| :--- | :--- | :--- |
| Input size | 512 × 512 | `image_size` |
| Batch size | 4 | `batch_size` |
| Epochs | 100 | `num_epochs` |
| Refinement head joins | epoch 31 | `refinement_start_epoch: 30` |
| Optimiser | AdamW, lr 2e-4, weight decay 1e-4 | `learning_rate`, `weight_decay` |
| Schedule | 5 warm-up epochs from 0.1 × lr, then cosine to 1e-6 | `warmup_epochs`, `min_learning_rate` |
| Mixed precision | bf16 autocast | `amp: bf16` |
| Sampling | road-aware weighted sampler | `foreground_sampler` |
| Objective | `L = L_seg + 0.3 · L_BRR` | `seg_dice_weight`, `refinement_loss_weight`, `brr_*` |
| Checkpoint selection | best mean road IoU on the validation split | — |

The reference setup is a single 24 GB GPU (RTX 4090) with bf16 autocast. To check an installation quickly, train on a small subset and let BRR join right away:

```bash
python train.py --config configs/scrnet.yaml --set dataset_root=... --set dinov3_path=... \
    --set output_dir=outputs/smoke --set max_train_samples=32 --set num_epochs=2 \
    --set refinement_start_epoch=1 --set val_topology_interval=1
```

### Outputs and resume

```
<output_dir>/
├── checkpoints/
│   ├── latest.pth     # weights + optimiser / scheduler state, for resuming
│   ├── best.pth       # weights of the best validation epoch, for inference
│   └── epoch_XXX.pth  # every save_interval epochs (0: never)
└── logs/
    ├── train.log
    └── tb/<run>/      # tensorboard --logdir <output_dir>/logs/tb
```

Re-running the same command continues from `latest.pth` (`resume: auto`); start over with `--set resume=none`. APLS, TOPO-F1 and the Betti errors are computed on the validation split every `val_topology_interval` epochs and written to TensorBoard.

### Ablation chain

The architecture switches of the model reproduce the additive ablation of the paper. Each file in `configs/ablation/` only changes the switches of its step:

| Step | Configuration |
| :--- | :--- |
| `c0` | Frozen DINOv3 with learnable query tokens (no SPM), plain projection, no DoRA, no BRR |
| `c1` | + spatial prior module (SPM) |
| `c2` | + DoRA |
| `c3` | + scale-conditioned projection (SCP) |
| `c4` | + BRR — the full SCR-Net (`configs/scrnet.yaml`) |

```bash
python train.py --config configs/scrnet.yaml --config configs/ablation/c3.yaml --set dataset_root=...
```

Two things to know about this chain. Without the SPM, `c0` expects 512×512 inputs because its query tokens have a fixed size. And the ablation files set `seg_dice_weight: 0.0`: the C0–C3 models of the paper were trained with the class-weighted cross-entropy alone, while the soft-Dice term belongs to the objective of the full model.

## Inference

### Command line

```bash
python predict.py --checkpoint outputs/scrnet/checkpoints/best.pth \
    --dinov3_path /weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
    --input_dir /data/deepglobe/test/data \
    --output_dir outputs/scrnet/predictions
```

| Option | Meaning |
| :--- | :--- |
| `--threshold` | road probability threshold applied to the full-resolution probability (default 0.8, the value of the paper) |
| `--tta` | average the four flip configurations (used only in the threshold sensitivity analysis of the paper) |
| `--no_prob` | do not write the probability maps |
| `--amp bf16` | run under bf16 autocast on CUDA (default full precision) |
| `--image_size H W` | network input size (default: the training size recorded in the checkpoint) |

The pipeline follows the evaluation protocol of the paper: the tile is resized to the network size, the road probability is quantised to uint8, resampled to the native tile size with bilinear interpolation and thresholded there. Masks are written to `<output_dir>/predict/<id>_pred.png` (0 / 255) and probabilities to `<output_dir>/prob/<id>_prob.png`.

### Python

```python
from scrnet import RoadPredictor, read_image_rgb

predictor = RoadPredictor("outputs/scrnet/checkpoints/best.pth",
                          dinov3_path="/weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth")
image = read_image_rgb("896_sat.jpg")                    # RGB, native size
probability, mask = predictor.predict(image, tta=False)  # uint8 arrays at the native size
```

### Inspecting the refinement stages

The forward pass can return every intermediate map of BRR, which is convenient for visualisation:

```python
import torch
from scrnet import load_scrnet

model, checkpoint = load_scrnet("outputs/scrnet/checkpoints/best.pth")  # eval mode, BRR active
x = predictor.preprocess(image)                   # (1, 3, H, W), ImageNet-normalised
with torch.no_grad():
    refined_logits, coarse_logits, maps = model(x, return_intermediates=True)

maps["prob"]          # coarse road probability P_f
maps["threshold"]     # per-pixel adaptive threshold τ
maps["seed_mask"]     # soft seed mask M⁰
maps["closed_mask"]   # after the learnable soft closing Mᴿ
maps["boundary"]      # multi-scale boundary confidence B
maps["grown_masks"]   # list with one mask per growing iteration
maps["context"]       # decoder context E
```

## Evaluation

```bash
python evaluate.py --pred_dir outputs/scrnet/predictions/predict --mask_dir /data/deepglobe/test/seg
```

Pixel-level metrics — precision, recall, F1, overall accuracy, MIoU and road IoU — are accumulated in one confusion matrix over the whole test set. The topological metrics are the skeleton connectivity, APLS (SpaceNet protocol), TOPO-F1 (vertex matching along the skeletons) and the Betti-0 / Betti-1 errors. All of them are computed at the native resolution. `--no_apls` skips the slowest metric, `--workers` sets the number of processes, and the results are written to `metrics.json` next to the `predict` folder.

The skeleton connectivity uses the Zhang–Suen thinning of OpenCV contrib; install `opencv-contrib-python` instead of `opencv-python` to reproduce the paper's values exactly (scikit-image is used as a fallback).

## Using BRR with other segmenters

BRR is a self-contained head: it takes two-class logits plus an optional context tensor and returns refined logits. Any segmenter can use it, which is how the cross-architecture experiments of the paper (U-Net, DeepLabv3+, HRNet) were run.

```python
import torch
import torch.nn as nn
from scrnet import BoundaryGuidedRegionRefinement


def context_adapter(in_channels, out_channels=8):
    """1x1 Conv-BN-ReLU: squeeze a decoder feature to a few context channels."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SegmenterWithBRR(nn.Module):
    """`segmenter(x)` must return (logits, last_feature, highest_res_skip)."""

    def __init__(self, segmenter, last_channels, skip_channels):
        super().__init__()
        self.segmenter = segmenter
        self.decoder_context = context_adapter(last_channels)
        self.skip_context = context_adapter(skip_channels)
        self.brr = BoundaryGuidedRegionRefinement(num_classes=2, extra_feature_channels=16)

    def forward(self, x):
        logits, last_feature, skip = self.segmenter(x)
        context = torch.cat([self.decoder_context(last_feature), self.skip_context(skip)], dim=1)
        return self.brr(logits, context)          # refined logits
```

The structural loss of the head is available as a method:

```python
brr_loss, parts = model.brr.compute_loss(refined_logits, target, focal_alpha=(0.0226, 0.9774), focal_gamma=2.5)
loss = seg_loss + 0.3 * brr_loss                  # target: integer labels (B, H, W)
```

Omit `extra_feature_channels` (or pass `extra_features=None`) to run BRR on the logits alone. The features have to be at the resolution of the logits; interpolate them otherwise.

## Checkpoints

A checkpoint stores the trained tensors and buffers, the model configuration, the epoch and the metrics of its best validation. The frozen DINOv3 weights are never written; they are restored from the DINOv3 file whenever a model is built, which keeps a checkpoint at the size of the trainable part. `scrnet.load_scrnet(path, dinov3_path)` builds the model from the stored configuration and returns it in eval mode with BRR active; if `dinov3_path` is omitted, the path recorded at training time is used when it still exists.

Checkpoints written by the research code base (`latest.pth` / `best.pth` with a `model_info` block) load the same way — their tensor names are translated on the fly. The tables of the paper were produced with three soft-closing iterations at inference; `predict.py --morph_iterations 3` reproduces that setting, while the default is the value the model was trained with.

Trained weights for the two benchmarks will be released upon publication of the paper.

## Repository structure

```
scrnet/
├── models/
│   ├── scrnet.py         # SCRNet, SCRNetConfig, build_scrnet
│   ├── adapter.py        # hybrid DoRA–Adapter encoder: SPM, interaction blocks, feature fusion
│   ├── dora.py           # DoRA layers and injection into the ViT blocks
│   ├── ms_deform_attn.py # multi-scale deformable attention (CUDA extension or PyTorch)
│   ├── ops/              # source of the CUDA extension
│   ├── scp.py            # scale-conditioned projection
│   ├── decoder.py        # U-Net decoder
│   └── refinement.py     # BRR and its losses
├── dinov3/               # ViT backbone used by the encoder
├── data/dataset.py       # tiles, augmentation, road-aware sampler
├── engine/               # training configuration and loop
├── metrics/              # pixel, connectivity, APLS and topology metrics
├── inference.py          # RoadPredictor
├── evaluation.py         # evaluate_predictions
└── weights.py            # checkpoint I/O
configs/                  # scrnet.yaml and the ablation chain c0–c3
train.py · predict.py · evaluate.py
```

## License

The SCR-Net code is released under the [GNU General Public License v3.0](LICENSE). Third-party components keep their own licenses; see [NOTICE](NOTICE).

## Acknowledgements

SCR-Net builds on [DINOv3](https://github.com/facebookresearch/dinov3) (backbone and satellite-pretrained weights), [ViT-Adapter](https://github.com/czczup/ViT-Adapter) (spatial prior and interaction design), [DoRA](https://arxiv.org/abs/2402.09353) (weight-decomposed low-rank adaptation) and [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR) (multi-scale deformable attention). The evaluation implements the SpaceNet APLS protocol and the RoadTracer vertex-matching protocol.

## Citation

If SCR-Net helps your research, please cite the paper — the reference will be added here upon publication.
