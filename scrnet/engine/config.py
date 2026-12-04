"""Training configuration."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from typing import Any, Dict, Optional, Tuple

from ..models import SCRNetConfig


@dataclass
class TrainConfig:
    """Everything a training run needs besides the architecture.

    Defaults reproduce the training protocol of the paper (100 epochs, batch 4,
    AdamW 2e-4 with 5 warm-up epochs then cosine annealing, bf16 autocast, BRR
    joining the objective at epoch 31).
    """

    # --- run ---
    name: str = "scrnet"
    output_dir: str = "outputs/scrnet"
    log_dir: Optional[str] = None  # TensorBoard / log root; defaults to <output_dir>/logs
    resume: str = "auto"  # "auto": continue from <output_dir>/checkpoints/latest.pth; "none": fresh run
    seed: Optional[int] = None
    device: str = "auto"  # "auto", "cuda" or "cpu"

    # --- data ---
    dataset_root: str = ""  # <root>/{train,val,test}/{data,seg}
    dinov3_path: Optional[str] = None  # local DINOv3 release weights of the frozen backbone
    image_size: Tuple[int, int] = (512, 512)  # multiples of 32
    batch_size: int = 4
    num_workers: int = 4
    max_train_samples: Optional[int] = None  # smoke tests
    foreground_sampler: bool = True  # draw training tiles proportionally to their road-pixel ratio

    # --- optimisation ---
    num_epochs: int = 100
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 5  # linear warm-up from 0.1 x learning_rate
    min_learning_rate: float = 1e-6  # final learning rate of the cosine annealing
    gradient_accumulation_steps: int = 1
    amp: str = "bf16"  # "bf16" (recommended on CUDA), "fp16" or "fp32" (no mixed precision)
    cudnn_benchmark: bool = True  # fixed tile size: let cuDNN pick the fastest kernels

    # --- objective and two-stage schedule ---
    refinement_start_epoch: int = 30  # 0-based epoch from which BRR joins the objective
    seg_dice_weight: float = 0.25  # weight of the soft-Dice term on the coarse logits
    refinement_loss_weight: float = 0.3  # weight of L_BRR in L = L_seg + weight * L_BRR
    brr_focal_alpha: Tuple[float, float] = (0.0226, 0.9774)  # (background, road) focal weights
    brr_focal_gamma: float = 2.5
    brr_weight_focal: float = 1.0
    brr_weight_dice: float = 1.2
    brr_weight_boundary: float = 0.6

    # --- validation and checkpoints ---
    val_topology_interval: int = 5  # every n epochs also compute APLS / TOPO-F1 / Betti on val (0: never)
    save_interval: int = 0  # additionally save epoch_XXX.pth every n epochs (0: never)
    log_interval: int = 10  # TensorBoard scalars every n optimiser steps

    # --- architecture ---
    model: SCRNetConfig = field(default_factory=SCRNetConfig)

    def __post_init__(self):
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        self.brr_focal_alpha = (float(self.brr_focal_alpha[0]), float(self.brr_focal_alpha[1]))
        self.amp = str(self.amp).lower()
        if self.amp not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"amp must be 'bf16', 'fp16' or 'fp32', got {self.amp!r}")
        if self.resume not in ("auto", "none"):
            raise ValueError(f"resume must be 'auto' or 'none', got {self.resume!r}")
        if not self.dataset_root:
            raise ValueError("dataset_root is required")

    def to_dict(self) -> Dict[str, Any]:
        config = dataclasses.asdict(self)
        config["model"] = self.model.to_dict()
        config["image_size"] = list(self.image_size)
        config["brr_focal_alpha"] = list(self.brr_focal_alpha)
        return config

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "TrainConfig":
        values = dict(values)
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"Unknown training config key(s) {unknown}; expected a subset of {sorted(known)}")
        if isinstance(values.get("model"), dict):
            values["model"] = SCRNetConfig.from_dict(values["model"])
        return cls(**values)
