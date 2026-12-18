"""SCR-Net: the full model assembled from ``ModelConfig``, and its factory."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.utils.checkpoint as cp

from ..config import ModelConfig
from .backbone import DINOv3HybridAdapterV2
from .brr import BRRV2PostProcessor
from .decoder import NativeScalePyramidDecoder
from .neck import ScaleConditionedRoadNeck, SimpleScaleNeck


class SCRNetV2(nn.Module):
    """SCR-Net.

    Args:
        cfg: model settings (``ModelConfig``). ``cfg.brr.mode`` selects the refinement
            head: ``full`` (BRR), ``conv_only`` (the plain convolutional refiner) or
            ``none``.

    :meth:`forward` returns the logits, or with ``return_dict=True`` a dict with
    ``base_logits`` (decoder output), ``logits`` (refined when BRR is active),
    ``aux_logits`` (deep supervision), ``brr_active`` and, when BRR ran, its
    intermediate maps (``geo_mask``, ``threshold_map``, ``boundary_logits``,
    ``boundary_map``, ``morph_mask``).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.num_classes = int(cfg.num_classes)

        # 1. Backbone + Spatial Prior Adapter + DoRA
        self.encoder = DINOv3HybridAdapterV2(cfg.backbone)

        # 2. Multi-scale projection neck
        if cfg.neck.mode == "scp_v3":
            self.neck = ScaleConditionedRoadNeck(
                in_channels=self.encoder.embed_dim,
                out_channels=cfg.neck.out_channels,
                shared_dim=cfg.neck.shared_dim,
                use_scale_context_film=cfg.neck.use_scale_context_film,
                use_directional_dw=cfg.neck.use_directional_dw,
                use_topdown_fpn=cfg.neck.use_topdown_fpn,
                norm=cfg.neck.norm,
            )
        elif cfg.neck.mode == "simple":
            self.neck = SimpleScaleNeck(
                in_channels=self.encoder.embed_dim,
                out_channels=cfg.neck.out_channels,
                norm=cfg.neck.norm,
            )
        else:
            raise ValueError(f"Unsupported neck.mode: {cfg.neck.mode!r}")

        # 3. Native-scale pyramid decoder
        self.decoder = NativeScalePyramidDecoder(
            channels=cfg.decoder.channels,
            num_classes=cfg.num_classes,
            use_bottleneck_context=cfg.decoder.use_bottleneck_context,
            dilation_rates=cfg.decoder.dilation_rates,
            use_h2_refinement=cfg.decoder.use_h2_refinement and cfg.backbone.use_spm,
            h2_in_channels=cfg.backbone.conv_inplane,
            deep_supervision=cfg.decoder.deep_supervision,
            norm=cfg.decoder.norm,
            dropout=cfg.decoder.dropout,
        )

        # 4. Optional BRR refiner
        self.has_brr = cfg.brr.mode != "none"
        self.brr_active = self.has_brr
        if self.has_brr:
            self.brr = BRRV2PostProcessor(
                cfg=cfg.brr,
                num_classes=cfg.num_classes,
                decoder_feat_channels=self.decoder.out_feature_channels,
                skip_feat_channels=cfg.decoder.channels[0],
            )
        else:
            self.brr = None

    def set_brr_active(self, active: bool) -> None:
        self.brr_active = bool(active) and self.has_brr
        if self.brr is not None:
            self.brr.train(self.training if self.brr_active else False)

    def forward(self, x: torch.Tensor, return_dict: bool = False) -> Any:
        target_hw = (x.shape[-2], x.shape[-1])

        enc_out = self.encoder(x)
        skips = self.neck(enc_out["pyramid"])
        dec_out = self.decoder(skips, target_size=target_hw, h2_feat=enc_out["h2_feat"])
        base_logits = dec_out["logits"]

        result: Dict[str, Any] = {
            "base_logits": base_logits,
            "logits": base_logits,
            "aux_logits": dec_out["aux_logits"],
            "brr_active": False,
        }

        if self.has_brr and self.brr_active and self.brr is not None:
            last_feat = dec_out["last_feature"]
            skip_feat = dec_out["highest_res_skip"]
            # BRR is ~all its FLOPs at full resolution but negligible in the total
            # step, so recomputing it is cheap while dropping its saved activations
            # (~5 GiB at bs4) is the key to fitting a larger batch.
            use_brr_ckpt = (
                bool(getattr(self.cfg.brr, "grad_checkpoint", False))
                and self.training
                and torch.is_grad_enabled()
            )
            if use_brr_ckpt:
                brr_out = cp.checkpoint(
                    self.brr, base_logits, last_feat, skip_feat,
                    use_reentrant=False,
                )
            else:
                brr_out = self.brr(
                    base_logits=base_logits,
                    decoder_last_feature=last_feat,
                    highest_res_skip=skip_feat,
                )
            result["logits"] = brr_out["refined_logits"]
            result["brr_active"] = True
            for k, v in brr_out.items():
                if k != "refined_logits":
                    result[k] = v

        return result if return_dict else result["logits"]

    def parameter_summary(self) -> Dict[str, int]:
        total_params = sum(p.numel() for p in self.parameters())
        total_buffers = sum(b.numel() for b in self.buffers())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        dora = sum(
            p.numel()
            for n, p in self.named_parameters()
            if p.requires_grad and any(k in n for k in ("lora_A", "lora_B", "magnitude"))
        )
        brr = sum(p.numel() for n, p in self.named_parameters() if p.requires_grad and n.startswith("brr."))
        return {
            "total_params": total_params,
            "total_buffers": total_buffers,
            "total_all": total_params + total_buffers,
            "trainable": trainable,
            "dora_trainable": dora,
            "brr_trainable": brr,
        }


def build_model(cfg: ModelConfig) -> SCRNetV2:
    """Single source-of-truth factory shared by training, validation, evaluation, and inference."""
    return SCRNetV2(cfg)
