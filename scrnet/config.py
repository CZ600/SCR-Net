"""Configuration schema of SCR-Net.

Every setting lives in one strongly-typed :class:`ExperimentConfig` (model, loss,
data, training, inference). A checkpoint embeds the serialised configuration, and
training, validation, inference and evaluation all rebuild the model from it with
:func:`scrnet.models.build_model`, so the forward graph is the same in every phase.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import yaml


@dataclass
class BackboneConfig:
    """DINOv3 backbone + Spatial Prior Adapter + DoRA settings."""

    name: str = "dinov3_vitl16"  # dinov3_vits16 | dinov3_vitb16 | dinov3_vitl16 | tiny_test
    pretrained_path: Optional[str] = None
    allow_random_init: bool = False
    pretrain_size: int = 512
    # Uniformly spaced interaction indexes (None => auto-uniform per backbone depth):
    #   depth=24 (ViT-L) -> [5, 11, 17, 23]
    #   depth=12 (ViT-B/S) -> [2, 5, 8, 11]
    interaction_indexes: Optional[List[int]] = None

    # Spatial Prior Module & Deformable Interaction
    use_spm: bool = True
    road_aware_spm: bool = True  # StridedConv + DirectionalRoadDW on shallow H/4 stem
    export_h2_skip: bool = True  # Export H/2 high-res feature from SPM stem for sharp thin roads
    conv_inplane: int = 64
    deform_num_heads: int = 16
    deform_n_points: int = 4
    deform_ratio: float = 0.5
    with_cffn: bool = True
    cffn_ratio: float = 0.25
    drop_path_rate: float = 0.2
    use_extra_extractor: bool = True
    with_cp: bool = True  # Gradient checkpointing inside interaction blocks
    # Gradient-checkpoint the ViT blocks that carry gradients (from the first
    # interaction/DoRA index up to the last block). Trades ~35-45% recompute for
    # much lower activation memory, enabling a larger batch size.
    vit_grad_checkpoint: bool = False
    use_learnable_upsample: bool = True  # PixelShuffle upsample for ViT tokens -> H/4, H/8
    use_gated_fusion: bool = True  # Gated fusion between ConvT(c2) and c1_SPM

    # DoRA (Weight-Decomposed Low-Rank Adaptation)
    use_dora: bool = True
    dora_rank: int = 16
    dora_alpha: float = 16.0
    dora_dropout: float = 0.05  # Dropout rate of the low-rank branch
    dora_apply_to: List[str] = field(default_factory=lambda: ["qkv", "proj", "mlp"])
    dora_low_rank_forward: bool = True
    dora_persistent_frozen: bool = True


@dataclass
class NeckConfig:
    """Scale-conditioned projection (SCP) neck.

    ``mode="scp_v3"`` is the neck of the paper: per-level projections to compact
    channels, FiLM conditioned on a shared semantic basis, global context and a
    scale embedding, and a scale-adaptive directional block. ``mode="simple"`` is
    the plain 1x1 projection of the C0-C2 ablation steps.
    """

    mode: str = "scp_v3"  # scp_v3 | simple
    shared_dim: int = 256  # Width of the shared semantic basis
    out_channels: List[int] = field(default_factory=lambda: [128, 128, 256, 256])
    use_scale_context_film: bool = True  # FiLM: (1 + tanh(gamma)) * z_sp + beta
    use_directional_dw: bool = True  # Scale-adaptive anisotropic depthwise block
    use_topdown_fpn: bool = False  # Optional top-down path; off, the decoder does the top-down fusion
    norm: str = "bn"  # bn | gn


@dataclass
class DecoderConfig:
    """Native-scale pyramid decoder ({H/4, H/8, H/16, H/32} -> H/2 -> H)."""

    channels: List[int] = field(default_factory=lambda: [128, 128, 256, 256])
    use_bottleneck_context: bool = True  # Multi-dilation + Strip Pooling at H/32 (16x16)
    dilation_rates: List[int] = field(default_factory=lambda: [1, 2, 4])
    use_h2_refinement: bool = True  # Fuse H/2 stem skip during H/4 -> H/2 -> H upsampling
    h2_channels: int = 64
    deep_supervision: bool = True  # Auxiliary supervision at H/8 and H/16
    norm: str = "bn"  # bn | gn
    dropout: float = 0.0


@dataclass
class BRRConfig:
    """Boundary-guided region refinement (BRR); see :mod:`scrnet.models.brr`.

    The refined logits are the decoder logits plus the geometric logit delta
    ``logit(M^R) - logit(P_f)``, so with ``geo_fusion_gamma_init = 1`` the output
    probability equals the refined mask ``M^R``.

    mode:
      "none"      -> no refinement head (the decoder logits are the output)
      "conv_only" -> parameter-matched plain two-layer convolutional refiner
      "full"      -> BRR: adaptive threshold, boundary map and bidirectional diffusion
    """
    mode: str = "full"
    hidden_channels: int = 32
    context_channels: int = 16  # Projected decoder + skip context fed to threshold, boundary, diffusion
    max_threshold_shift: float = 2.0  # Bound on the logit-space adaptive threshold shift delta_tau

    # Switches of the individual operators (only active when mode == "full")
    use_adaptive_threshold: bool = True
    use_soft_morph: bool = False  # Optional soft closing before the boundary map
    use_bidirectional_diffusion: bool = True

    # Optional soft morphology (see scrnet.models.soft_morph), used when use_soft_morph=True
    morph_mode: str = "smooth_extrema"  # smooth_extrema | log_product
    morph_kernel_size: int = 5
    morph_iterations: int = 1
    morph_temperature: float = 8.0
    morph_frozen_se: bool = False

    # Recurrent boundary-gated bidirectional diffusion
    diffusion_iterations: int = 3
    diffusion_step_scale: float = 0.40
    diffusion_strip_kernel: int = 7
    diffusion_use_pruning: bool = True  # False: growth only, the mask can never shrink

    # Geometric fusion gain gamma in (0, 1]; 1.0 => output prob == M^R directly
    geo_fusion_gamma_init: float = 1.0
    learnable_geo_fusion_gamma: bool = False

    # Checkpoint the whole BRR. Its full-resolution activations dominate the
    # memory while its compute is small, so recomputation is nearly free.
    grad_checkpoint: bool = False


@dataclass
class ModelConfig:
    num_classes: int = 2
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    neck: NeckConfig = field(default_factory=NeckConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    brr: BRRConfig = field(default_factory=BRRConfig)


@dataclass
class LossConfig:
    """Weights of the training objective (see :mod:`scrnet.losses.compound`)."""

    # Decoder head (applied identically whether BRR is enabled or not)
    ce_weight: float = 1.0
    # Class weight of the road class in the cross-entropy. 1.0 is unweighted, which
    # keeps the probabilities calibrated around the 0.5 threshold; validate_config
    # rejects values above 5.0.
    ce_pos_weight: float = 1.0
    label_smoothing: float = 0.0

    dice_weight: float = 1.0
    batch_dice: bool = True  # Aggregate intersection/union across batch (critical for sparse roads)
    dice_include_bg: bool = False  # Focus SoftDice directly on foreground road class

    cldice_weight: float = 0.25  # Differentiable soft-skeleton centerline topology loss
    cldice_iters: int = 5
    cldice_start_epoch: int = 5  # Let coarse pixel mask stabilize before skeleton supervision

    boundary_weight: float = 0.25  # FP32 Sobel gradient L1 boundary alignment

    deep_supervision_weight: float = 0.2

    # BRR terms (applied when brr.mode != "none")
    brr_loss_weight: float = 0.5
    brr_boundary_sup_weight: float = 0.35  # Direct BCE+Dice supervision on B(P_f, E) vs outer GT boundary Dilate(Y)-Y
    brr_geo_aux_weight: float = 0.25  # Direct Dice+clDice supervision on geometric mask M^R
    brr_focal_weight: float = 0.5
    brr_focal_gamma: float = 2.0
    brr_dice_weight: float = 1.0
    brr_cldice_weight: float = 0.25
    brr_boundary_weight: float = 0.3


@dataclass
class DataConfig:
    dataset_root: str = ""
    image_size: Tuple[int, int] = (512, 512)
    # "resize": every tile is resized to image_size (the protocol of the paper)
    # "random_crop": image_size crops at the native resolution + sliding-window inference
    crop_mode: str = "resize"
    road_crop_prob: float = 0.5  # When crop_mode == "random_crop", probability to bias crop around road
    batch_size: int = 8  # The native-scale decoder keeps the activation memory small
    val_batch_size: int = 8
    num_workers: int = 4
    pin_memory: bool = True

    # Tempered foreground sampling: w_i = max(min_weight, (ratio_i + eps)^power)
    # Prevents starving empty/hard-negative tiles (roofs/courtyards) while still oversampling roads.
    use_tempered_sampler: bool = True
    sampler_power: float = 0.5
    sampler_min_weight: float = 0.15

    # Road-aware augmentations
    use_augmentation: bool = True
    use_shadow_aug: bool = True  # Synthetic shadows simulating tree/building occlusion
    use_occlusion_aug: bool = True  # CoarseDropout simulating canopy gaps over roads
    use_elastic_aug: bool = False  # Off by default: elastic warping distorts straight road geometry

    normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    foreground_cache_path: Optional[str] = None
    max_train_samples: Optional[int] = None
    max_val_samples: Optional[int] = None


@dataclass
class TrainConfig:
    seed: int = 42
    num_epochs: int = 100
    base_lr: float = 2e-4
    dora_lr_scale: float = 0.5  # Gentler LR for pretrained ViT DoRA weights
    min_lr: float = 1e-6
    warmup_epochs: int = 5
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    grad_accum_steps: int = 1

    # BRR schedule. With start_epoch = 0 and ramp_epochs = 10 the refinement head is
    # active from the beginning and the weight of its loss grows linearly to 1 over
    # the first `ramp_epochs` epochs. A later `brr_start_epoch` gives a staged
    # schedule: the best checkpoint of the first stage is kept as best_stage1.pth.
    brr_start_epoch: int = 0
    brr_ramp_epochs: int = 10

    # Mixed precision & performance
    device: str = "auto"
    amp: bool = True
    amp_dtype: str = "bf16"  # bf16 | fp16
    cudnn_benchmark: bool = True
    # torch.compile on the training forward only (validation stays eager).
    # ~1.33x measured speedup at bs4 on RTX 4090; one-time ~2-3 min compile.
    compile: bool = False
    compile_mode: str = "default"  # default | reduce-overhead | max-autotune

    # EMA (Exponential Moving Average)
    use_ema: bool = True
    ema_decay: float = 0.995
    ema_warmup_steps: int = 200

    # Validation & checkpointing
    val_interval: int = 1
    # Save an archived `epoch_XXXX.pth` every N epochs (full resume-capable payload).
    # 0 disables periodic snapshots; `best.pth` / `latest.pth` are always maintained.
    save_interval: int = 10
    threshold_sweep: List[float] = field(
        default_factory=lambda: [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    )
    log_interval: int = 20
    output_dir: str = "./outputs/scrnet"
    log_dir: Optional[str] = None  # TensorBoard; null disables it
    resume: str = "auto"  # auto | none | /path/to/checkpoint.pth


@dataclass
class InferConfig:
    # "resize": resize input to train image_size -> FP32 resize prob map back to original (H, W)
    # "sliding_window": native-resolution tiled inference with Gaussian overlap blending
    mode: str = "resize"
    window_size: Tuple[int, int] = (512, 512)
    stride: Tuple[int, int] = (256, 256)
    tta: str = "none"  # none | flip4 | d4_8
    threshold: float = 0.5  # Unified default across CLI and Python API
    use_ema_weights: bool = True


@dataclass
class ExperimentConfig:
    name: str = "scrnet"
    description: str = ""
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    infer: InferConfig = field(default_factory=InferConfig)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to plain YAML/JSON-safe dictionary."""
        raw = asdict(self)
        return _tuples_to_lists(raw)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        """Reconstruct strictly-typed ExperimentConfig from nested dict."""
        return _from_dict(cls, data or {})


def _tuples_to_lists(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return [_tuples_to_lists(v) for v in obj]
    if isinstance(obj, list):
        return [_tuples_to_lists(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _tuples_to_lists(v) for k, v in obj.items()}
    return obj


def _from_dict(dc_cls: type, data: Dict[str, Any]) -> Any:
    kwargs: Dict[str, Any] = {}
    valid_fields = {f.name: f for f in fields(dc_cls)}
    unknown_keys = set(data.keys()) - set(valid_fields.keys())
    if unknown_keys:
        raise ValueError(
            f"Unknown config keys for {dc_cls.__name__}: {sorted(unknown_keys)}"
        )

    for name, f in valid_fields.items():
        if name not in data:
            continue
        val = data[name]
        f_type = f.type
        # Resolve nested dataclass fields by inspecting default_factory / annotation name
        nested_cls = _resolve_dataclass_type(f)
        if nested_cls is not None and isinstance(val, dict):
            kwargs[name] = _from_dict(nested_cls, val)
        elif isinstance(val, list) and "Tuple" in str(f_type):
            kwargs[name] = tuple(val)
        else:
            kwargs[name] = val
    return dc_cls(**kwargs)


_DATACLASS_REGISTRY = {
    "BackboneConfig": BackboneConfig,
    "NeckConfig": NeckConfig,
    "DecoderConfig": DecoderConfig,
    "BRRConfig": BRRConfig,
    "ModelConfig": ModelConfig,
    "LossConfig": LossConfig,
    "DataConfig": DataConfig,
    "TrainConfig": TrainConfig,
    "InferConfig": InferConfig,
    "ExperimentConfig": ExperimentConfig,
}


def _resolve_dataclass_type(f) -> Optional[type]:
    t_str = str(f.type)
    for name, cls in _DATACLASS_REGISTRY.items():
        if name == t_str or t_str.endswith(f".{name}'") or name in t_str:
            return cls
    return None


def load_config(path: Union[str, Path]) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = ExperimentConfig.from_dict(raw)
    validate_config(cfg)
    return cfg


def save_config(cfg: ExperimentConfig, path: Union[str, Path]) -> None:
    """Save an ExperimentConfig to a YAML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)


def validate_config(cfg: ExperimentConfig) -> None:
    """Catch misconfigurations upfront before spending GPU hours."""
    if cfg.model.neck.out_channels != cfg.model.decoder.channels:
        raise ValueError(
            f"neck.out_channels ({cfg.model.neck.out_channels}) must match "
            f"decoder.channels ({cfg.model.decoder.channels})"
        )
    if len(cfg.model.neck.out_channels) != 4:
        raise ValueError("Expected 4 pyramid scales (H/4, H/8, H/16, H/32).")
    if cfg.model.brr.mode not in ("none", "conv_only", "full"):
        raise ValueError(f"Invalid brr.mode: {cfg.model.brr.mode}")
    if cfg.model.brr.morph_mode not in ("smooth_extrema", "log_product"):
        raise ValueError(f"Invalid brr.morph_mode: {cfg.model.brr.morph_mode}")
    if cfg.loss.ce_pos_weight > 5.0:
        raise ValueError(
            f"ce_pos_weight={cfg.loss.ce_pos_weight} is dangerously high (>5.0) and "
            "will severely skew calibration threshold. Keep in [1.0, 3.0]."
        )
    if cfg.data.crop_mode not in ("resize", "random_crop"):
        raise ValueError(f"Invalid data.crop_mode: {cfg.data.crop_mode}")
    if cfg.infer.mode not in ("resize", "sliding_window"):
        raise ValueError(f"Invalid infer.mode: {cfg.infer.mode}")
    if cfg.infer.tta not in ("none", "flip4", "d4_8"):
        raise ValueError(f"Invalid infer.tta: {cfg.infer.tta}")
    if cfg.train.save_interval < 0:
        raise ValueError(f"train.save_interval must be >= 0, got {cfg.train.save_interval}")
