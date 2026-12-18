# SCR-Net: Scale-Conditioned Refinement Network for Topology-Preserving Road Extraction

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3%2B-green.svg)](https://pytorch.org/)

**[中文文档](README_zh.md)**

SCR-Net is an end-to-end framework for extracting road networks from high-resolution remote sensing imagery. It couples a parameter-efficient adaptation of a frozen, satellite-pretrained DINOv3 ViT-L/16 with a native-scale convolutional decoder and a refinement head (BRR) that turns the usual post-processing decisions — where to threshold a probability map, where to bridge a gap and where to prune — into differentiable operators trained together with the segmenter. This repository contains the model, the training and inference pipeline, and the pixel-level and topological evaluation used in the paper.

```
image ──► ① hybrid DoRA–Adapter encoder ──► ② SCP ──► ③ native-scale decoder ──► ④ BRR ──► refined logits
         frozen DINOv3 ViT-L/16 + road-aware SPM   neck      road context bottleneck     refinement
```

## Table of contents

- [Highlights](#highlights)
- [Method overview](#method-overview)
- [Installation](#installation)
- [Data preparation](#data-preparation)
- [Training](#training)
- [Inference](#inference)
- [Evaluation](#evaluation)
- [Using BRR with another segmenter](#using-brr-with-another-segmenter)
- [Checkpoints](#checkpoints)
- [Repository structure](#repository-structure)
- [Earlier release](#earlier-release)
- [License](#license)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

## Highlights

- **Hybrid DoRA–Adapter encoder** adapts the frozen DINOv3 encoder to roads from two sides at once: DoRA updates the linear layers of four evenly spaced interaction blocks in a decomposed magnitude-and-direction form, and a road-aware convolutional spatial prior is injected into the token stream through multi-scale deformable attention.
- **Scale-conditioned projection (SCP)** bridges the ViT features and a compact CNN decoder with per-level projections to small channel widths, a FiLM modulation conditioned on a shared semantic basis, global context and a scale embedding, and scale-adaptive directional depthwise convolutions.
- **Native-scale decoder** works directly on the strides 4/8/16/32. A road context bottleneck of multi-rate dilated convolutions and strip pooling gives the coarsest level a long-range axial view, and the head recovers the full resolution progressively with an extra stride-2 skip for thin roads.
- **Boundary-guided region refinement (BRR)** combines a context-aware logit threshold, an explicitly supervised outer-boundary map and boundary-gated bidirectional diffusion. The output is the decoder logits plus a geometric logit update, in a head of 21.6K parameters.
- **One calibrated objective** trains the decoder head with the same compound loss (cross-entropy, batch soft Dice, soft-clDice, boundary and deep supervision) whether BRR is enabled or not, so the road probability stays calibrated at a single threshold of 0.5. EMA weights are tracked and validated during training.
- **Topology-aware evaluation** reports pixel metrics, a threshold sweep, APLS, TOPO-F1, skeleton connectivity and Betti-number errors.

## Method overview

**① Hybrid DoRA–Adapter encoder.** The encoder is initialised from DINOv3 ViT-L/16 pretrained on SAT-493M and stays frozen. DoRA (rank 16, dropout 0.05) is injected into the QKV, projection and MLP linear layers of the blocks 5, 11, 17 and 23, so only low-rank factors and per-channel magnitudes are trained. In parallel, a road-aware spatial prior module (SPM) extracts convolutional features at strides 2, 4, 8, 16 and 32 — the stride-4 stage ends with a directional depthwise block — and the three coarser levels exchange information with the ViT tokens of these blocks through multi-scale deformable attention, following the ViT-Adapter design. The fusion stage then merges both streams into a four-level pyramid at the native strides {H/4, H/8, H/16, H/32}: cascaded sub-pixel upsampling restores the stride-4 and stride-8 levels from the stride-16 tokens, and a learned per-pixel, per-channel gate fuses the upsampled stride-8 prior with the high-resolution stride-4 prior. The stride-2 stem feature is handed to the decoder as an additional skip.

**② Scale-conditioned projection.** All four levels leave the encoder in the same 1024-channel token space, although roads look very different across strides. At every level SCP applies a 1×1 projection directly to the decoder width (128, 128, 256 and 256 channels). A shared nonlinear basis of 256 channels is computed with weights common to all levels; its global average and a learnable scale embedding pass through a two-layer MLP and modulate the level-specific features through FiLM, `(1 + tanh(γ)) · Z_sp + β`, whose heads are zero-initialised and whose gain stays in (0, 2). A directional block with anisotropic depthwise convolutions (1×7 and 7×1 strips plus a dilated 3×3 at the shallow levels, compact 1×3 and 3×1 at the deep ones) and 1×1 pointwise mixing reinforces elongated road structures under a single residual. The top-down fusion is left to the decoder.

**③ Native-scale decoder.** A road context bottleneck at H/32 combines three dilated depthwise branches (dilation 1, 2 and 4) with strip pooling. Three decoder stages then upsample the main stream, concatenate the skip feature of the same resolution and refine the sum with residual convolution blocks. The head recovers the full resolution progressively, H/4 → H/2 → H, and fuses the stride-2 stem skip of the encoder, which keeps thin roads sharp. Auxiliary heads at H/8 and H/16 receive deep supervision.

**④ Boundary-guided region refinement.** The decoder logits are refined by a chain of differentiable geometric operators that share a 16-channel context taken from the decoder's last feature and its highest-resolution skip. A small network predicts a per-pixel logit shift Δτ, giving the seed mask M⁰ = σ(logit(P_f) − Δτ); it is zero-initialised, so M⁰ equals the road probability P_f at the start of training. A multi-scale (3×3, 5×5, 7×7) depthwise branch predicts an outer-boundary map B, supervised against Dilate(Y) − Y: B stays 0 inside even 1–2-pixel-wide roads and is 1 along both flanks. Three weight-shared iterations of a recurrent directional refiner (1×7, 7×1, 3×3 and dilated 3×3 convolutions, GroupNorm) then update the mask — a positive signed step grows it where the boundary confidence is low, a negative one prunes it. Finally the refined logits are the decoder logits plus the geometric logit delta `logit(M^R) − logit(P_f)`, so the road probability of the output equals the refined mask M^R.

Training uses the same compound objective for the decoder head whether BRR is enabled or not; the soft-clDice term is switched on after five epochs. BRR is active from the first epoch, and the weight of its loss grows linearly to 1 over the first ten epochs:

```
L      = L_main + 0.5 · ramp · L_BRR
L_main = cross-entropy + 1.0 · batch soft Dice + 0.25 · soft-clDice
         + 0.25 · Sobel boundary + 0.2 · deep supervision            (decoder logits)
L_BRR  = 0.5 · focal(γ = 2) + 1.0 · soft Dice + 0.25 · soft-clDice + 0.3 · boundary   (refined logits)
         + 0.35 · (BCE + Dice) on the boundary map B                 + 0.25 · (Dice + 0.5 · clDice) on M^R
```

## Installation

**1. Environment.** Install PyTorch for your CUDA toolkit first (see [pytorch.org](https://pytorch.org/get-started/locally/)), then the remaining dependencies:

```bash
conda create -n scrnet python=3.10 -y
conda activate scrnet
pip install -r requirements.txt
```

**2. DINOv3 weights.** The encoder is initialised from the DINOv3 ViT-L/16 model pretrained on SAT-493M (`dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth`). Obtain the file from the [DINOv3 release](https://ai.meta.com/dinov3/) ([GitHub](https://github.com/facebookresearch/dinov3); the DINOv3 License Agreement applies) and pass its local path as `model.backbone.pretrained_path` (`--pretrained-path` on the command line). Weights are never downloaded at run time. It is only needed for training: a trained checkpoint contains everything inference requires.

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

Tiles can have any size. With `data.crop_mode: resize` (the protocol of the paper) a tile is resized to the network input for the forward pass and the road probability is resampled back to the native size in FP32; `random_crop` is the alternative that trains on native-resolution crops. The paper uses DeepGlobe Road Extraction (0.5 m, 1024×1024) and WHU-RuR+ (0.3–0.8 m, 1024×1024).

## Training

### Quick start

```bash
python train.py --config configs/deepglobe.yaml \
    --dataset-root /data/deepglobe \
    --pretrained-path /weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
```

`configs/deepglobe.yaml` and `configs/whu.yaml` hold the protocol of the paper for the two benchmarks. Every setting lives in one typed configuration (`scrnet.ExperimentConfig`); the most frequent ones are also command-line options of `train.py` (`--epochs`, `--batch-size`, `--lr`, `--device`, `--resume`, `--seed`, `--output-dir`). To check an installation quickly, copy a config, set `data.max_train_samples` and `data.max_val_samples` to a small number and pass `--epochs 2`.

| Setting | Value | Config key |
| :--- | :--- | :--- |
| Input size | 512 × 512 | `data.image_size` |
| Batch size | 8 (DeepGlobe: micro-batch 4 × 2 gradient-accumulation steps) | `data.batch_size`, `train.grad_accum_steps` |
| Epochs | 100 | `train.num_epochs` |
| Optimiser | AdamW, lr 2e-4 (DoRA parameters: 0.5 ×), weight decay 1e-2, none for norms and biases | `train.base_lr`, `train.dora_lr_scale`, `train.weight_decay` |
| Schedule | 5 warm-up epochs (linear), then cosine annealing to 1e-6 | `train.warmup_epochs`, `train.min_lr` |
| Mixed precision | bf16 autocast | `train.amp`, `train.amp_dtype` |
| Sampling | tempered foreground sampler, floor weight 0.25 (DeepGlobe) / 0.20 (WHU-RuR+) | `data.use_tempered_sampler`, `data.sampler_min_weight` |
| Objective | `L = L_main + 0.5 · ramp · L_BRR` | `loss.*` |
| BRR schedule | active from epoch 0, loss weight ramped over 10 epochs | `train.brr_start_epoch`, `train.brr_ramp_epochs` |
| EMA | decay 0.995, 200 warm-up steps; validation runs on the EMA weights | `train.use_ema`, `train.ema_decay` |
| Checkpoint selection | best road IoU on the validation split at threshold 0.5 | — |

The reference setup is a single 24 GB GPU (RTX 4090) with bf16 autocast. The full model has 340.76M weights, of which 37.51M (11.0 %) are trainable; 50.46M of the frozen DINOv3 weights are kept inside the DoRA layers.

### Outputs and resume

```
<output_dir>/
├── config_resolved.yaml          # configuration the run was started with
├── metrics.jsonl                 # validation record of every epoch
├── train.log
├── foreground_ratios_cache.json  # road-pixel ratios of the training tiles
└── checkpoints/
    ├── latest.pth                # weights + optimiser / scheduler / EMA state, for resuming
    ├── best.pth                  # best validation epoch, for inference
    ├── best_stage1.pth           # only with a staged BRR start (train.brr_start_epoch > 0)
    └── epoch_XXX.pth             # every train.save_interval epochs (10 by default, 0: never)
```

TensorBoard event files are written to `<train.log_dir>/<name>/` (`tensorboard --logdir outputs/tensorboard`). Re-running the same command continues from `latest.pth` (`resume: auto`); `--resume none` starts over. At every epoch the EMA weights are validated with one confusion matrix over the whole validation split, at threshold 0.5 and over the sweep of `train.threshold_sweep`, and APLS / TOPO-F1 / Betti errors can be obtained afterwards with `evaluate.py`.

### Ablation chain

The additive component ablation of the paper is reproduced with one self-contained configuration per step:

| Step | Configuration |
| :--- | :--- |
| `deepglobe_c0`, `whu_c0` | frozen DINOv3 with learnable query tokens (no SPM), no DoRA, plain 1×1 projection, no BRR |
| `deepglobe_c1`, `whu_c1` | + road-aware spatial prior module (SPM) |
| `deepglobe_c2`, `whu_c2` | + DoRA |
| `deepglobe_c3`, `whu_c3` | + scale-conditioned projection (SCP) |
| `deepglobe.yaml`, `whu.yaml` | + BRR — the full SCR-Net (step C4) |

```bash
python train.py --config configs/ablation/deepglobe_c3.yaml \
    --dataset-root /data/deepglobe \
    --pretrained-path /weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
```

On DeepGlobe the steps C0–C3 are trained with a batch size of 8, while the full model uses a micro-batch of 4 with 2 gradient-accumulation steps (the same effective batch of 8), because of the full-resolution BRR activations.

The refinement operators are switches of `model.brr`, which makes the internal variants of BRR a one-line change in a copy of a config: `diffusion_iterations: 0` disables the diffusion stage (the N = 0 variant of the paper), `use_adaptive_threshold: false` removes the adaptive threshold, `diffusion_use_pruning: false` leaves growth only, `use_soft_morph: true` inserts a differentiable soft closing, and `mode: conv_only` replaces BRR by a plain two-layer convolutional refiner of matching size that is trained under the same objective.

## Inference

### Command line

```bash
python predict.py --checkpoint outputs/deepglobe/checkpoints/best.pth \
    --input-dir /data/deepglobe/test/data \
    --output-dir outputs/deepglobe/predictions
```

| Option | Meaning |
| :--- | :--- |
| `--threshold` | road probability threshold applied to the native-resolution probability (default 0.5, the value of the paper) |
| `--tta flip4` \| `--tta d4_8` | average the predictions of the four flip / eight dihedral views in FP32 (used in the threshold sensitivity analysis of the paper) |
| `--mode sliding_window` | native-resolution tiled inference with Gaussian overlap blending (`--window-size`, `--stride`) instead of resizing the tile |
| `--no-ema` | use the raw weights instead of the EMA weights stored in the checkpoint |
| `--merge-dora` | fold the DoRA layers into plain linear layers for faster inference |
| `--save-probs` | also write the FP32 probability maps (`<output_dir>/probs/<id>_prob.npy`) |
| `--device` | auto (default), cuda or cpu |

The default pipeline follows the evaluation protocol of the paper: the tile is resized to the network input size recorded in the checkpoint (512×512), the road probability is computed in FP32, resampled to the native tile size with bilinear interpolation and thresholded there. Masks are written to `<output_dir>/masks/<id>_pred.png` (0 / 255).

### Python

```python
from scrnet import SCRNetV2Predictor

predictor = SCRNetV2Predictor.from_checkpoint("outputs/deepglobe/checkpoints/best.pth", device="cuda")
mask, probability = predictor.predict_mask(image_rgb)   # uint8 (0 / 255) and float32, native size
```

### Inspecting the refinement stages

The forward pass returns every intermediate map of BRR, which is convenient for visualisation:

```python
import cv2
import numpy as np
import torch

model = predictor.model                                     # built from the checkpoint, eval mode, BRR active
tile = cv2.resize(image_rgb, (512, 512)).astype(np.float32) / 255.0
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)                    # ImageNet statistics
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
x = torch.from_numpy((tile - mean) / std).permute(2, 0, 1)[None].to("cuda")

with torch.no_grad():
    out = model(x, return_dict=True)

out["base_logits"]       # decoder logits L
out["logits"]            # refined logits
out["geo_mask"]          # refined mask M^R
out["threshold_map"]     # adaptive probability threshold σ(Δτ)
out["boundary_map"]      # outer-boundary map B
out["morph_mask"]        # seed mask M⁰ (plus the optional soft closing)
```

## Evaluation

```bash
python evaluate.py --checkpoint outputs/deepglobe/checkpoints/best.pth --dataset-root /data/deepglobe --split test
```

The script runs the model on every tile of a split and reports three groups of metrics, all at the native tile resolution:

- **pixel metrics** at the chosen threshold (`--threshold`, default 0.5): precision, recall, F1, accuracy, MIoU and road IoU, accumulated in one confusion matrix over the whole split;
- a **threshold sweep** from 0.30 to 0.70 (step 0.05) of the same pixel metrics;
- **topological metrics**: skeleton connectivity, APLS (SpaceNet protocol), TOPO-F1 (vertices sampled every 15 pixels along the skeletons and matched within 5 pixels) and the Betti-0 / Betti-1 errors.

`--no-topo` skips the topological metrics and `--no-apls` only the slowest one, `--tta flip4` enables test-time augmentation, `--max-samples` limits the number of tiles, and `--save-masks` writes the binary predictions. The results are written to `evaluation_metrics.json` and `evaluation_metrics.txt`, by default in `<run>/eval_<split>` next to the checkpoint folder (`--output-dir` overrides). Every tile is evaluated once per case id, and the reference mask is looked up as `<id>_mask.png`, `<id>_mask.tif`, `<id>.png` or `<id>.tif`.

## Using BRR with another segmenter

BRR is a self-contained head: it takes two-class logits together with two decoder features, builds its own context from them, and returns the refined logits together with the maps its loss needs.

```python
import torch.nn as nn
from scrnet.config import BRRConfig, LossConfig
from scrnet.losses import SCRNetV2Loss
from scrnet.models.brr import BRRV2PostProcessor


class SegmenterWithBRR(nn.Module):
    """`segmenter(x)` must return (logits, last_feature, highest_res_skip)."""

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
# target: integer labels (B, H, W) in {0, 1}; brr_weight_scale is the ramp in [0, 1]
```

The two features are squeezed to the context width by 1×1 convolutions and resized to the resolution of the logits when necessary; pass `None` for either of them to run BRR on the logits and the other feature alone.

## Checkpoints

A checkpoint stores the model tensors and buffers, the EMA shadow weights, the optimiser / scheduler state, the epoch with its validation summary, and the complete `ExperimentConfig`. The frozen DINOv3 weights of the DoRA layers are stored as persistent buffers, so a model is rebuilt from the checkpoint alone and inference needs no DINOv3 file. `SCRNetV2Predictor.from_checkpoint(path)` builds the model from the stored configuration, loads it strictly and returns it in eval mode with BRR active; by default the EMA weights are used. On CUDA the forward pass runs under the autocast setting recorded in the checkpoint (bf16 for the released configs), and the probabilities are combined and resized in FP32.

Trained weights for the two benchmarks will be released upon publication of the paper.

## Repository structure

```
scrnet/
├── models/
│   ├── scrnet.py         # SCRNetV2 and build_model
│   ├── backbone.py       # frozen DINOv3 + road-aware SPM + deformable interaction
│   ├── blocks.py         # sub-pixel upsampling and gated fusion
│   ├── dora.py           # DoRA layers and their injection into the ViT blocks
│   ├── ms_deform_attn.py # multi-scale deformable attention (CUDA extension or PyTorch)
│   ├── ops/              # source of the CUDA extension
│   ├── neck.py           # scale-conditioned projection (SCP)
│   ├── decoder.py        # native-scale decoder with the road context bottleneck
│   ├── brr.py            # boundary-guided region refinement
│   └── soft_morph.py     # optional differentiable soft morphology
├── dinov3/               # ViT backbone used by the encoder
├── losses/               # compound objective and soft-clDice
├── data/dataset.py       # tiles, augmentation, tempered foreground sampler
├── engine/               # training loop, EMA, predictor, pixel metrics
├── metrics/              # APLS and topological metrics
└── config.py             # ExperimentConfig
configs/                  # deepglobe.yaml, whu.yaml and the ablation chain c0–c3
train.py · predict.py · evaluate.py
```

## Earlier release

The initial release of this repository (1.0.0) is preserved in the git history (commit `f15fdfd`). It contains an earlier implementation of SCR-Net with a different decoder, projection neck and refinement head, trained in two stages. The current code (2.0.0) is the implementation of the paper; checkpoints of the two releases are not interchangeable.

## License

The SCR-Net code is released under the [GNU General Public License v3.0](LICENSE). Third-party components keep their own licenses; see [NOTICE](NOTICE).

## Acknowledgements

SCR-Net builds on [DINOv3](https://github.com/facebookresearch/dinov3) (backbone and satellite-pretrained weights), [ViT-Adapter](https://github.com/czczup/ViT-Adapter) (spatial prior and interaction design), [DoRA](https://arxiv.org/abs/2402.09353) (weight-decomposed low-rank adaptation) and [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR) (multi-scale deformable attention). The road context bottleneck adopts ideas of [D-LinkNet](https://arxiv.org/abs/1804.01901) and [Strip Pooling](https://arxiv.org/abs/2003.13328), the topology loss follows [clDice](https://arxiv.org/abs/2003.07311), and the evaluation implements the SpaceNet APLS protocol and the RoadTracer vertex-matching protocol.

## Citation

If SCR-Net helps your research, please cite the paper — the reference will be added here upon publication.
