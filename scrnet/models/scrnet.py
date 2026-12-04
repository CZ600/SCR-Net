"""SCR-Net model assembly.

SCR-Net is a four-stage network::

    image ──► hybrid DoRA–Adapter encoder ──► SCP ──► U-Net decoder ──► BRR ──► refined logits
              (frozen DINOv3 + SPM/MSDA)      (neck)   (coarse logits)   (refinement)

* :class:`Segmenter` is the coarse segmentation network (encoder + SCP + decoder);
* :class:`SCRNet` wraps it with the Boundary-guided Region Refinement (BRR) head
  and the joint training objective;
* :func:`build_scrnet` builds the full model, loading the frozen DINOv3 weights
  from a local file.

The boolean switches of :class:`SCRNetConfig` reproduce the additive ablation
chain of the paper (``SCRNetConfig.ablation("c0")`` … ``"c4"``): C0 disables the
spatial prior module, DoRA, SCP and BRR; each following step re-enables one of
them in that order, and C4 is the full SCR-Net.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from ..dinov3.backbones import build_vit, load_pretrained_vit
from .adapter import HybridDoRAAdapter
from .decoder import LearnableUpsampleBlock, ScaleProjection, UNetDecoder
from .ms_deform_attn import msda_backend
from .refinement import BoundaryGuidedRegionRefinement, soft_dice_loss
from .scp import ScaleConditionedProjection

logger = logging.getLogger("scrnet")

# Transformer blocks that interact with the spatial prior (0-based), i.e. the
# blocks that also receive DoRA. For ViT-L/16: {2, 6, 15, 23}.
DEFAULT_INTERACTION_INDEXES = {
    "vits16": (1, 3, 7, 11),
    "vitb16": (2, 5, 8, 11),
    "vitl16": (2, 6, 15, 23),
}

# What each step of the additive ablation chain switches off; C4 = full SCR-Net.
ABLATIONS: Dict[str, Dict[str, bool]] = {
    "c0": dict(use_spm=False, use_dora=False, use_scp=False, use_refinement=False),
    "c1": dict(use_dora=False, use_scp=False, use_refinement=False),
    "c2": dict(use_scp=False, use_refinement=False),
    "c3": dict(use_refinement=False),
    "c4": dict(),
}

_LEGACY_BACKBONES = {"dinounet_s": "vits16", "dinounet_b": "vitb16", "dinounet_l": "vitl16"}


@dataclass
class SCRNetConfig:
    """Architecture hyper-parameters (defaults = the SCR-Net of the paper)."""

    # --- stage 1: hybrid DoRA–Adapter encoder ---
    backbone: str = "vitl16"
    use_spm: bool = True  # False -> learnable query tokens instead of the spatial prior module
    use_dora: bool = True
    dora_rank: int = 16
    dora_alpha: float = 16.0
    dora_apply_to: Tuple[str, ...] = ("qkv", "proj", "mlp")
    interaction_indexes: Optional[Tuple[int, ...]] = None  # None -> DEFAULT_INTERACTION_INDEXES[backbone]
    # --- stage 2: scale-conditioned projection ---
    use_scp: bool = True  # False -> plain per-level projection
    scp_rank: int = 128
    # --- stage 3: decoder ---
    stage_channels: Tuple[int, ...] = (128, 256, 512, 1024)
    # --- stage 4: boundary-guided region refinement ---
    use_refinement: bool = True
    morph_kernel_size: int = 5
    morph_iterations: int = 1
    refinement_hidden_channels: int = 32
    soft_threshold_temperature: float = 0.1
    region_growing_iterations: int = 3

    def __post_init__(self):
        self.dora_apply_to = tuple(self.dora_apply_to)
        self.stage_channels = tuple(int(c) for c in self.stage_channels)
        if self.interaction_indexes is not None:
            self.interaction_indexes = tuple(int(i) for i in self.interaction_indexes)
        if len(self.stage_channels) != 4:
            raise ValueError(f"stage_channels must list the 4 pyramid levels, got {self.stage_channels}")

    @property
    def interaction_blocks(self) -> Tuple[int, ...]:
        if self.interaction_indexes is not None:
            return self.interaction_indexes
        return DEFAULT_INTERACTION_INDEXES[self.backbone]

    @classmethod
    def ablation(cls, name: str, **overrides: Any) -> "SCRNetConfig":
        """Configuration of step ``name`` (``"c0"`` … ``"c4"``) of the ablation chain."""
        if name not in ABLATIONS:
            raise ValueError(f"Unknown ablation {name!r}; expected one of {sorted(ABLATIONS)}")
        return cls(**ABLATIONS[name], **overrides)

    def to_dict(self) -> Dict[str, Any]:
        config = dataclasses.asdict(self)
        config["interaction_indexes"] = list(self.interaction_blocks)
        config["dora_apply_to"] = list(self.dora_apply_to)
        config["stage_channels"] = list(self.stage_channels)
        return config

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "SCRNetConfig":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"Unknown model config key(s) {unknown}; expected a subset of {sorted(known)}")
        return cls(**{k: v for k, v in values.items() if v is not None})

    @classmethod
    def from_legacy_model_info(cls, info: Dict[str, Any]) -> "SCRNetConfig":
        """Read the ``model_info`` block written by the original research code base.

        Only the architecture variants kept in this repository are accepted; the
        research-only alternatives (FAPM necks, DLinkNet decoder, road-aware SPM, …)
        raise an error.
        """
        if info.get("adapter_mode", "dora_adapter") != "dora_adapter":
            raise ValueError(f"Legacy adapter_mode {info.get('adapter_mode')!r} is not supported by this repository")
        for flag in ("use_dlinknet_decoder", "lightweight_multiscale_output", "road_aware_spm"):
            if info.get(flag):
                raise ValueError(f"Legacy checkpoint was trained with {flag}=True, which is not part of SCR-Net")
        backbone = _LEGACY_BACKBONES.get(info.get("dinov3_model_name"))
        if backbone is None:
            raise ValueError(f"Legacy backbone {info.get('dinov3_model_name')!r} is not supported")

        neck = info.get("use_fapm", "scp_v2")
        if neck not in ("scp_v2", False):
            raise ValueError(f"Legacy neck mode {neck!r} is not part of SCR-Net (expected 'scp_v2' or a plain projection)")

        return cls(
            backbone=backbone,
            use_spm=not info.get("disable_spm", False),
            use_dora=not info.get("disable_dora", False),
            dora_rank=int(info.get("dora_rank", 16)),
            dora_alpha=float(info.get("dora_alpha", 16.0)),
            dora_apply_to=tuple(info.get("dora_apply_to") or ("qkv", "proj", "mlp")),
            interaction_indexes=tuple(info["dora_interaction_indexes"])
            if info.get("dora_interaction_indexes")
            else None,
            use_scp=neck == "scp_v2",
            use_refinement=bool(info.get("enable_postprocessor", False)),
            morph_kernel_size=int(info.get("postprocessor_morph_kernel_size", 5)),
            morph_iterations=int(info.get("postprocessor_morph_iterations", 1)),
            refinement_hidden_channels=int(info.get("postprocessor_hidden_channels", 32)),
            region_growing_iterations=int(info.get("postprocessor_region_growing_iterations", 3)),
        )


class SCREncoder(nn.Module):
    """Stages 1–2: hybrid DoRA–Adapter encoder, SCP neck and sub-pixel upsampling.

    The adapter yields one ``embed_dim``-channel map per stride (4/8/16/32). SCP
    compresses and conditions them to ``stage_channels``; a weight-shared
    sub-pixel block then upsamples every level 4x so that level ``i`` comes out at
    ``1 / 2**i`` of the input resolution — the layout the decoder expects.
    """

    def __init__(
        self,
        adapter: HybridDoRAAdapter,
        stage_channels: Sequence[int] = (128, 256, 512, 1024),
        *,
        use_scp: bool = True,
        scp_rank: int = 128,
        conv_bias: bool = False,
    ):
        super().__init__()
        self.adapter = adapter
        self.stage_channels = list(stage_channels)
        self.use_scp = bool(use_scp)
        in_channels = adapter.backbone.embed_dim

        if self.use_scp:
            self.scp = ScaleConditionedProjection(in_channels, scp_rank, self.stage_channels, bias=conv_bias)
        else:
            self.projection = nn.ModuleList([ScaleProjection(in_channels, oc, bias=conv_bias) for oc in self.stage_channels])
        self.ups = nn.ModuleList([LearnableUpsampleBlock(oc) for oc in self.stage_channels])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = self.adapter(x)
        if self.use_scp:
            projected = self.scp(features)
        else:
            projected = [proj(feature) for proj, feature in zip(self.projection, features)]
        height, width = x.shape[-2:]
        return [up(feature, (height // 2**i, width // 2**i)) for i, (up, feature) in enumerate(zip(self.ups, projected))]


class Segmenter(nn.Module):
    """Stages 1–3: coarse segmentation network (encoder + SCP + U-Net decoder)."""

    def __init__(self, encoder: SCREncoder, decoder: UNetDecoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x: torch.Tensor, return_features: bool = False):
        skips = self.encoder(x)
        if return_features:
            logits, last_feature = self.decoder(skips, return_last_feature=True)
            features = {
                "skips": skips,
                "highest_res_skip": skips[0],
                "decoder_last_feature": last_feature,
            }
            return logits, features
        return self.decoder(skips)


class SCRNet(nn.Module):
    """Full SCR-Net: coarse segmenter + Boundary-guided Region Refinement.

    Shape:
        - input: ``(B, 3, H, W)`` RGB images with ``H`` and ``W`` multiples of 32
          (the paper uses 512x512).
        - output: ``(B, 2, H, W)`` logits (refined when BRR is active, else coarse).
    """

    def __init__(
        self,
        segmenter: Segmenter,
        *,
        use_refinement: bool = True,
        morph_kernel_size: int = 5,
        morph_iterations: int = 1,
        hidden_channels: int = 32,
        soft_threshold_temperature: float = 0.1,
        region_growing_iterations: int = 3,
        refinement_loss_weight: float = 0.3,
        seg_dice_weight: float = 0.25,
        num_classes: int = 2,
    ):
        super().__init__()
        self.segmenter = segmenter
        self.num_classes = num_classes
        self.use_refinement = bool(use_refinement)
        self.refinement_active = bool(use_refinement)
        self.refinement_loss_weight = float(refinement_loss_weight)
        self.seg_dice_weight = float(seg_dice_weight)

        if self.use_refinement:
            # The refinement head also sees decoder context: the last decoder
            # feature and the highest-resolution skip, both squeezed to a few
            # channels by a 1x1 Conv-BN-ReLU adapter.
            top_channels = segmenter.encoder.stage_channels[0]
            self.context_channels = max(4, hidden_channels // 4)
            self.decoder_context_adapter = self._context_adapter(top_channels, self.context_channels)
            self.skip_context_adapter = self._context_adapter(top_channels, self.context_channels)
            self.brr = BoundaryGuidedRegionRefinement(
                num_classes=num_classes,
                morph_kernel_size=morph_kernel_size,
                morph_iterations=morph_iterations,
                hidden_channels=hidden_channels,
                soft_threshold_temperature=soft_threshold_temperature,
                extra_feature_channels=2 * self.context_channels,
                region_growing_iterations=region_growing_iterations,
            )

    @staticmethod
    def _context_adapter(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    # ------------------------------------------------------------------ state
    def set_refinement_active(self, active: bool) -> None:
        """Switch the refinement head on or off (used by the two-stage schedule:
        BRR only joins the objective from ``refinement_start_epoch`` on)."""
        self.refinement_active = bool(active) and self.use_refinement
        if self.use_refinement:
            self.brr.train(self.training and self.refinement_active)

    def train(self, mode: bool = True) -> "SCRNet":
        super().train(mode)
        if self.use_refinement:
            self.brr.train(mode and self.refinement_active)
        return self

    # ---------------------------------------------------------------- forward
    @staticmethod
    def _check_input(x: torch.Tensor) -> None:
        if x.dim() != 4 or x.shape[1] not in (1, 3):
            raise ValueError(f"expected an input of shape (B, 3, H, W), got {tuple(x.shape)}")
        if x.shape[-2] % 32 or x.shape[-1] % 32:
            raise ValueError(f"H and W must be multiples of 32 (stride-32 pyramid + token grid), got {tuple(x.shape[-2:])}")

    def _build_context(self, features: Dict[str, torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
        parts = []
        for key, adapter in (
            ("decoder_last_feature", self.decoder_context_adapter),
            ("highest_res_skip", self.skip_context_adapter),
        ):
            feature = features[key]
            if feature.shape[-2:] != reference.shape[-2:]:
                feature = F.interpolate(feature, size=reference.shape[-2:], mode="bilinear", align_corners=False)
            parts.append(adapter(feature))
        return torch.cat(parts, dim=1)

    def forward(self, x: torch.Tensor, return_intermediates: bool = False):
        """Run the network.

        ``return_intermediates`` yields ``(logits, coarse_logits, intermediates)``;
        when BRR is active ``logits`` are the refined ones, otherwise they equal
        the coarse logits.
        """
        self._check_input(x)
        if x.shape[1] == 1:  # single-band input: replicate to the 3 RGB channels
            x = x.repeat(1, 3, 1, 1)

        refine = self.use_refinement and self.refinement_active
        if return_intermediates or refine:
            coarse_logits, features = self.segmenter(x, return_features=True)
        else:
            coarse_logits = self.segmenter(x)
            features = None

        if not refine:
            if return_intermediates:
                return coarse_logits, coarse_logits, {"coarse_logits": coarse_logits, "refined_logits": coarse_logits, **features}
            return coarse_logits

        context = self._build_context(features, coarse_logits)
        if return_intermediates:
            refined_logits, refinement_state = self.brr(coarse_logits, context, return_intermediates=True)
            return refined_logits, coarse_logits, {
                "coarse_logits": coarse_logits,
                "refined_logits": refined_logits,
                **refinement_state,
                **features,
            }
        return self.brr(coarse_logits, context)

    # ----------------------------------------------------------------- losses
    def compute_loss(
        self,
        images: torch.Tensor,
        target: torch.Tensor,
        seg_criterion: nn.Module,
        *,
        brr_focal_alpha: Optional[Sequence[float]] = (0.0226, 0.9774),
        brr_focal_gamma: float = 2.5,
        brr_weight_focal: float = 1.0,
        brr_weight_dice: float = 1.2,
        brr_weight_boundary: float = 0.6,
    ):
        """Joint objective of SCR-Net::

            L = L_seg + refinement_loss_weight * L_BRR
            L_seg = CE(coarse, target) + seg_dice_weight * SoftDice(coarse, target)
            L_BRR = w_focal * Focal(refined) + w_dice * SoftDice(refined) + w_bnd * Boundary(refined)

        Args:
            images: ``(B, 3, H, W)`` batch.
            target: integer labels ``(B, 1, H, W)`` or ``(B, H, W)``.
            seg_criterion: loss applied to the coarse logits (cross-entropy in SCR-Net).
            brr_focal_alpha: per-class weights of the refinement focal loss.

        Returns:
            ``(loss, parts, metric_logits)``: the total loss, a dict of detached
            scalar terms, and the detached logits to compute metrics with.
        """
        logits, coarse_logits, _ = self(images, return_intermediates=True)
        refined_logits = logits if self.refinement_active else None

        labels = target.squeeze(1).long()
        seg_loss = seg_criterion(coarse_logits, labels)
        parts = {"seg_ce": seg_loss.item()}
        if self.seg_dice_weight > 0:
            seg_dice = soft_dice_loss(coarse_logits, F.one_hot(labels, num_classes=self.num_classes).permute(0, 3, 1, 2).float())
            seg_loss = seg_loss + self.seg_dice_weight * seg_dice
            parts["seg_dice"] = seg_dice.item()
        loss = seg_loss
        parts["seg"] = seg_loss.item()

        if refined_logits is not None:
            brr_loss, brr_parts = self.brr.compute_loss(
                refined_logits,
                target,
                weight_focal=brr_weight_focal,
                weight_dice=brr_weight_dice,
                weight_boundary=brr_weight_boundary,
                focal_alpha=brr_focal_alpha,
                focal_gamma=brr_focal_gamma,
            )
            loss = seg_loss + self.refinement_loss_weight * brr_loss
            parts.update({f"brr_{k}": v for k, v in brr_parts.items()})
            parts["brr"] = brr_loss.item()
        parts["total"] = loss.item()

        metric_logits = refined_logits if refined_logits is not None else coarse_logits
        return loss, parts, metric_logits.detach().float()

    # --------------------------------------------------------------- summaries
    def parameter_summary(self) -> Dict[str, int]:
        """Parameter counts: total, frozen DINOv3 backbone, trainable, DoRA and BRR."""
        frozen = {name for name, p in self.named_parameters() if not p.requires_grad}
        counts = {
            "total": sum(p.numel() for p in self.parameters()),
            "frozen_backbone": sum(p.numel() for n, p in self.named_parameters() if n in frozen),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "dora": sum(p.numel() for n, p in self.named_parameters() if n.rsplit(".", 1)[-1] in ("lora_A", "lora_B", "magnitude")),
        }
        if self.use_refinement:
            counts["brr"] = sum(p.numel() for p in self.brr.parameters())
            counts["brr_with_context"] = counts["brr"] + sum(
                p.numel() for p in self.decoder_context_adapter.parameters()
            ) + sum(p.numel() for p in self.skip_context_adapter.parameters())
        return counts


def build_scrnet(config: SCRNetConfig, dinov3_path: Optional[str] = None, *, allow_random_init: bool = False) -> SCRNet:
    """Build SCR-Net for ``config``.

    The frozen DINOv3 weights are read from ``dinov3_path``. Without a path the
    backbone is randomly initialised, which is only allowed with
    ``allow_random_init=True`` (tests and smoke runs).
    """
    if dinov3_path:
        backbone = load_pretrained_vit(config.backbone, dinov3_path)
    elif allow_random_init:
        logger.warning("No DINOv3 weights given: the backbone is randomly initialised (not a usable model).")
        backbone = build_vit(config.backbone)
    else:
        raise ValueError("dinov3_path is required to load the frozen DINOv3 backbone weights.")

    adapter = HybridDoRAAdapter(
        backbone,
        config.interaction_blocks,
        use_spm=config.use_spm,
        use_dora=config.use_dora,
        dora_rank=config.dora_rank,
        dora_alpha=config.dora_alpha,
        dora_apply_to=config.dora_apply_to,
    )
    encoder = SCREncoder(adapter, config.stage_channels, use_scp=config.use_scp, scp_rank=config.scp_rank)
    segmenter = Segmenter(encoder, UNetDecoder(config.stage_channels, num_classes=2))
    model = SCRNet(
        segmenter,
        use_refinement=config.use_refinement,
        morph_kernel_size=config.morph_kernel_size,
        morph_iterations=config.morph_iterations,
        hidden_channels=config.refinement_hidden_channels,
        soft_threshold_temperature=config.soft_threshold_temperature,
        region_growing_iterations=config.region_growing_iterations,
    )

    summary = model.parameter_summary()
    logger.info(
        "SCR-Net built | backbone=%s blocks=%s SPM=%s DoRA=%s SCP=%s BRR=%s | deformable attention: %s",
        config.backbone,
        list(config.interaction_blocks),
        "on" if config.use_spm else "off",
        f"on ({summary['dora']:,} params)" if config.use_dora else "off",
        "on" if config.use_scp else "off",
        "on" if config.use_refinement else "off",
        msda_backend(torch.device("cuda")),
    )
    summary_text = ", ".join(f"{k}={v:,}" for k, v in summary.items())
    logger.info("Parameters: %s", summary_text)
    return model
