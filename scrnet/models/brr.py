"""Boundary-guided region refinement (BRR, stage 4 of SCR-Net).

BRR turns the decoder probability into a refined one through a chain of
differentiable geometric operators that share a small semantic context ``E``:

  1. **Context-aware logit threshold.** A shift ``delta_tau(P_f, E)`` lowers or
     raises the threshold in logit space: ``logit(M^0) = logit(P_f) - delta_tau``.
     It is zero-initialised, so ``M^0 == P_f`` at the start of training.
  2. **Optional soft morphology.** A learnable soft closing computed in FP32
     (off by default; see :class:`~scrnet.models.soft_morph.StableSoftMorphology`).
  3. **Outer-boundary map.** ``B(P_f, E)`` estimates where roads end. It is
     supervised against the outer morphological boundary ``Dilate(Y) - Y`` of
     the label, which keeps the interior of 1-2px thin roads at ``B = 0`` and
     puts ``B = 1`` along both flanking walls.
  4. **Boundary-gated bidirectional diffusion.** ``N`` weight-shared iterations of
     a recurrent directional refiner (:class:`BidirectionalRegionRefiner`) grow
     the mask where the boundary confidence is low and prune it elsewhere.
  5. **Geometric logit update.** The refined logits are the base logits plus a
     geometric logit delta ``delta_l = logit(M^R) - logit(P_f)``:

         L_BRR = L_base + gamma * [-0.5 * delta_l, +0.5 * delta_l]

     With ``gamma = 1`` (default) ``softmax(L_BRR)_road == M^R`` exactly: the
     output is driven by the geometric pipeline alone.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import BRRConfig
from .neck import make_norm2d
from .soft_morph import StableSoftMorphology


class ContextLogitAdaptiveThreshold(nn.Module):
    """Context-aware adaptive threshold shift ``delta_tau(P_f, E)`` in logit space.

    Produces ``M^0 = sigmoid(logit(P_f) - delta_tau)``:
      - at initialisation ``delta_tau = 0``, hence ``M^0 == P_f``;
      - the effective probability threshold is ``tau(x) = sigmoid(delta_tau(x))``,
        centred at 0.5. It drops over shadowed or occluded roads and rises over
        confusable background such as roofs and courtyards.
    """

    def __init__(self, context_channels: int, hidden_channels: int = 32, max_shift: float = 2.0):
        super().__init__()
        self.max_shift = float(max_shift)
        self.net = nn.Sequential(
            nn.Conv2d(1 + context_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            make_norm2d(hidden_channels, norm="gn"),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            make_norm2d(hidden_channels, norm="gn"),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True),
        )
        # Strict zero-init => delta_tau == 0 at start => M^0 == P_f
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, fg_prob: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.net(torch.cat([fg_prob, context], dim=1))
        # Logit arithmetic and tanh run in FP32 whatever the outer autocast dtype.
        orig_dtype = fg_prob.dtype
        with torch.amp.autocast(device_type=fg_prob.device.type, enabled=False):
            delta_tau = self.max_shift * torch.tanh(raw.float())
            base_logit = torch.logit(fg_prob.float().clamp(1e-4, 1.0 - 1e-4))
            mask_0 = torch.sigmoid(base_logit - delta_tau)
            threshold_map = torch.sigmoid(delta_tau)
        return mask_0.to(orig_dtype), threshold_map.to(orig_dtype)


class ContextBoundaryDetector(nn.Module):
    """Multi-scale (3/5/7) depthwise-separable context-aware outer road boundary detector."""

    def __init__(self, context_channels: int, hidden_channels: int = 32):
        super().__init__()
        in_ch = 1 + context_channels
        # Depthwise-separable 3/5/7 branches: ~10x fewer FLOPs at 512x512 with identical RF
        self.b3 = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False)
        self.b5 = nn.Conv2d(in_ch, in_ch, kernel_size=5, padding=2, groups=in_ch, bias=False)
        self.b7 = nn.Conv2d(in_ch, in_ch, kernel_size=7, padding=3, groups=in_ch, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch * 3, hidden_channels, kernel_size=1, bias=False),
            make_norm2d(hidden_channels, norm="gn"),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True),
        )
        # Mild negative bias so initial outer-boundary probability reflects sparse road walls (~0.12)
        nn.init.constant_(self.fuse[-1].bias, -2.0)

    def forward(self, fg_prob: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([fg_prob, context], dim=1)
        g = torch.cat([F.gelu(self.b3(x)), F.gelu(self.b5(x)), F.gelu(self.b7(x))], dim=1)
        boundary_logits = self.fuse(g)
        boundary_map = torch.sigmoid(boundary_logits.float()).to(fg_prob.dtype)
        return boundary_logits, boundary_map


class BidirectionalRegionRefiner(nn.Module):
    """Recurrent directional bidirectional diffusion.

    One iteration mixes the current mask, the road probability, the boundary map
    and the context with anisotropic depthwise convolutions (1xK + Kx1 + 3x3 +
    a dilated 3x3 with dilation 2), so ``strip_kernel = 7`` over three iterations
    reaches 18-30px along the road axes. GroupNorm keeps the normalisation
    independent of the batch statistics across the weight-shared iterations.

    The signed update head is zero-initialised, which guarantees
    ``M^{t+1} == M^t`` at initialisation.

    Args:
        context_channels: width of the shared semantic context ``E``.
        hidden_channels: width of the diffusion hidden features.
        step_scale: maximum size of one update step.
        strip_kernel: length ``K`` of the horizontal and vertical branches.
        use_pruning: allow negative updates (erasing false positives). With
            ``False`` the mask can only grow.
    """

    def __init__(
        self,
        context_channels: int,
        hidden_channels: int = 32,
        step_scale: float = 0.40,
        strip_kernel: int = 7,
        use_pruning: bool = True,
    ):
        super().__init__()
        self.step_scale = float(step_scale)
        self.use_pruning = bool(use_pruning)
        in_ch = 3 + context_channels  # [current_mask, fg_prob, boundary, context]
        pad = strip_kernel // 2

        self.in_proj = nn.Sequential(
            nn.Conv2d(in_ch, hidden_channels, kernel_size=1, bias=False),
            make_norm2d(hidden_channels, norm="gn"),
            nn.GELU(),
        )
        # Multi-orientation anisotropic diffusion kernels, all with GroupNorm
        self.dw_h = nn.Conv2d(
            hidden_channels, hidden_channels, kernel_size=(1, strip_kernel), padding=(0, pad),
            groups=hidden_channels, bias=False,
        )
        self.dw_v = nn.Conv2d(
            hidden_channels, hidden_channels, kernel_size=(strip_kernel, 1), padding=(pad, 0),
            groups=hidden_channels, bias=False,
        )
        self.dw_iso = nn.Conv2d(
            hidden_channels, hidden_channels, kernel_size=3, padding=1,
            groups=hidden_channels, bias=False,
        )
        self.dw_diag = nn.Conv2d(
            hidden_channels, hidden_channels, kernel_size=3, padding=2, dilation=2,
            groups=hidden_channels, bias=False,
        )
        self.mix = nn.Sequential(
            make_norm2d(hidden_channels, norm="gn"),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, bias=False),
            make_norm2d(hidden_channels, norm="gn"),
            nn.GELU(),
        )

        # Signed update U in (-1, 1), exactly zero at initialisation
        self.signed_head = nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True)
        if self.use_pruning:
            # Bidirectional: growth (delta >= 0) and pruning (delta < 0) both receive
            # a non-zero gradient at delta == 0, so strict zero-init stays exactly identity
            # while still waking up on step 1.
            nn.init.zeros_(self.signed_head.weight)
        else:
            # Growth-only mode has zero gradient on the delta < 0 branch. With strict
            # zero-init on sparse roads (~5%), the step-1 bias update is dominated by
            # background pixels and turns negative, after which every pixel falls into
            # the dead branch and the head never recovers. A tiny zero-mean random
            # weight keeps a mix of both signs alive from the start.
            nn.init.normal_(self.signed_head.weight, std=0.02)
        nn.init.zeros_(self.signed_head.bias)

        # Gate G in (0, 1) controlling local diffusion strength
        self.gate_head = nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True)
        nn.init.normal_(self.gate_head.weight, std=0.01)
        nn.init.zeros_(self.gate_head.bias)

    def forward(
        self,
        current_mask: torch.Tensor,
        fg_prob: torch.Tensor,
        boundary: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        h = self.in_proj(torch.cat([current_mask, fg_prob, boundary, context], dim=1))
        d = self.dw_h(h) + self.dw_v(h) + self.dw_iso(h) + self.dw_diag(h)
        h = h + self.mix(d)

        orig_dtype = current_mask.dtype
        # Scalar update heads + elementwise accumulation run in FP32 (autocast off):
        #   * avoids bf16 ULP truncation of small step updates;
        #   * keeps the exact threshold at delta == 0 numerically clean.
        with torch.amp.autocast(device_type=current_mask.device.type, enabled=False):
            signed_u = torch.tanh(self.signed_head(h.float()))  # (-1, 1), exact 0 at init
            gate = torch.sigmoid(self.gate_head(h.float()))
            raw_delta = self.step_scale * gate * signed_u

            m = current_mask.float()
            b = boundary.float()
            # Algebraically identical to the paper's bidirectional diffusion formula
            #   ReLU(d) * (1 - B) * (1 - M) - ReLU(-d) * M
            #       == d * [(1 - B)(1 - M)  if d >= 0 else M],
            # but torch.where routes gradient to the selected branch, so the update
            # function stays strictly monotone at d == 0 instead of dying there.
            # Boundary (1 - B) seals flanking walls against lateral bleeding on GROWTH,
            # while PRUNING stays unrestricted so road-edge halos & courtyards can be
            # erased cleanly.
            if self.use_pruning:
                coeff = torch.where(raw_delta >= 0.0, (1.0 - b) * (1.0 - m), m)
            else:
                coeff = torch.where(
                    raw_delta >= 0.0, (1.0 - b) * (1.0 - m), torch.zeros_like(m)
                )
            out = (m + raw_delta * coeff).clamp(0.0, 1.0)
        return out.to(orig_dtype)


class PlainConvRefiner(nn.Module):
    """Parameter-matched plain two-layer convolutional refiner.

    This is the ``conv_only`` mode of ``BRRConfig``: a counterpart of BRR without
    the geometric operators, trained under the same objective.
    """

    def __init__(self, num_classes: int, context_channels: int, hidden_channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1 + context_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            make_norm2d(hidden_channels, norm="gn"),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            make_norm2d(hidden_channels, norm="gn"),
            nn.GELU(),
            nn.Conv2d(hidden_channels, num_classes, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, base_logits: torch.Tensor, context: torch.Tensor) -> Dict[str, torch.Tensor]:
        fg_prob = F.softmax(base_logits.float(), dim=1)[:, 1:2].to(base_logits.dtype)
        delta = self.net(torch.cat([fg_prob, context], dim=1))
        refined_logits = base_logits + delta
        return {
            "refined_logits": refined_logits,
            "geo_mask": F.softmax(refined_logits.float(), dim=1)[:, 1:2],
        }


class BRRV2PostProcessor(nn.Module):
    """Boundary-guided region refinement (BRR).

    Args:
        cfg: refinement settings (``BRRConfig``).
        num_classes: number of classes of the base logits.
        decoder_feat_channels: width of the decoder's last feature map.
        skip_feat_channels: width of the decoder's highest-resolution skip feature.

    :meth:`forward` returns a dict with ``refined_logits``, the refined mask
    ``geo_mask`` (``M^R``), ``threshold_map``, ``boundary_logits``, ``boundary_map``
    and ``morph_mask`` (``M^m``).
    """

    def __init__(
        self,
        cfg: BRRConfig,
        num_classes: int,
        decoder_feat_channels: int,
        skip_feat_channels: int,
    ):
        super().__init__()
        self.cfg = cfg
        self.num_classes = int(num_classes)
        self.mode = cfg.mode

        # Semantic context E: decoder last feature and highest-resolution skip,
        # each squeezed to half of the context width.
        half_ctx = max(4, int(cfg.context_channels) // 2)
        self.ctx_channels = half_ctx * 2
        self.dec_ctx = nn.Sequential(
            nn.Conv2d(decoder_feat_channels, half_ctx, kernel_size=1, bias=False),
            make_norm2d(half_ctx, norm="gn"),
            nn.GELU(),
        )
        self.skip_ctx = nn.Sequential(
            nn.Conv2d(skip_feat_channels, half_ctx, kernel_size=1, bias=False),
            make_norm2d(half_ctx, norm="gn"),
            nn.GELU(),
        )

        if self.mode == "conv_only":
            self.plain_refiner = PlainConvRefiner(num_classes, self.ctx_channels, cfg.hidden_channels)
            return

        if cfg.use_adaptive_threshold:
            self.adaptive_threshold = ContextLogitAdaptiveThreshold(
                self.ctx_channels, cfg.hidden_channels, max_shift=cfg.max_threshold_shift
            )
        else:
            self.adaptive_threshold = None

        if cfg.use_soft_morph:
            self.soft_morph = StableSoftMorphology(
                kernel_size=cfg.morph_kernel_size,
                mode=cfg.morph_mode,
                temperature=cfg.morph_temperature,
                frozen=cfg.morph_frozen_se,
            )
            # Residual blend for optional soft_morph so enabling it starts smoothly
            self.morph_mix_logit = nn.Parameter(torch.tensor(-1.5))
        else:
            self.soft_morph = None
            self.morph_mix_logit = None

        self.boundary_detector = ContextBoundaryDetector(self.ctx_channels, cfg.hidden_channels)

        if cfg.use_bidirectional_diffusion:
            self.diffusion = BidirectionalRegionRefiner(
                context_channels=self.ctx_channels,
                hidden_channels=cfg.hidden_channels,
                step_scale=cfg.diffusion_step_scale,
                strip_kernel=cfg.diffusion_strip_kernel,
                use_pruning=cfg.diffusion_use_pruning,
            )
        else:
            self.diffusion = None

        # Geometric logit delta fusion; no convolution follows the pipeline:
        #   when gamma == 1.0 (default), softmax(refined_logits)_fg == M^R exactly.
        if cfg.learnable_geo_fusion_gamma:
            g_clamped = max(0.05, min(0.99, float(cfg.geo_fusion_gamma_init)))
            self.geo_gamma_logit = nn.Parameter(torch.logit(torch.tensor(g_clamped)))
        else:
            self.register_buffer("geo_gamma_fixed", torch.tensor(float(cfg.geo_fusion_gamma_init)))
            self.geo_gamma_logit = None

    def _build_context(
        self,
        ref: torch.Tensor,
        decoder_last_feature: Optional[torch.Tensor],
        highest_res_skip: Optional[torch.Tensor],
    ) -> torch.Tensor:
        target_hw = ref.shape[-2:]
        half_ctx = self.ctx_channels // 2
        if decoder_last_feature is None:
            c_dec = ref.new_zeros((ref.shape[0], half_ctx, *target_hw))
        else:
            if decoder_last_feature.shape[-2:] != target_hw:
                decoder_last_feature = F.interpolate(
                    decoder_last_feature, size=target_hw, mode="bilinear", align_corners=False
                )
            c_dec = self.dec_ctx(decoder_last_feature)

        if highest_res_skip is None:
            c_skip = ref.new_zeros((ref.shape[0], half_ctx, *target_hw))
        else:
            if highest_res_skip.shape[-2:] != target_hw:
                highest_res_skip = F.interpolate(
                    highest_res_skip, size=target_hw, mode="bilinear", align_corners=False
                )
            c_skip = self.skip_ctx(highest_res_skip)

        return torch.cat([c_dec, c_skip], dim=1)

    def forward(
        self,
        base_logits: torch.Tensor,
        decoder_last_feature: Optional[torch.Tensor] = None,
        highest_res_skip: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        context = self._build_context(base_logits, decoder_last_feature, highest_res_skip)

        if self.mode == "conv_only":
            return self.plain_refiner(base_logits, context)

        # The full-resolution Conv2d + GroupNorm layers stay in the outer autocast
        # dtype; the logit / softmax arithmetic below runs in FP32.
        orig_dtype = base_logits.dtype
        fg_prob = F.softmax(base_logits.float(), dim=1)[:, 1:2].to(orig_dtype)

        # 1. Context-aware adaptive threshold (exact identity at initialisation)
        if self.adaptive_threshold is not None:
            mask_0, threshold_map = self.adaptive_threshold(fg_prob, context)
        else:
            mask_0 = fg_prob
            threshold_map = torch.full_like(fg_prob, 0.5)

        # 2. Optional soft closing (computed in FP32 inside the module)
        if self.soft_morph is not None and self.morph_mix_logit is not None:
            morph_closed = self.soft_morph.soft_close(mask_0, iterations=self.cfg.morph_iterations)
            mix = torch.sigmoid(self.morph_mix_logit).to(orig_dtype)
            mask_m = (1.0 - mix) * mask_0 + mix * morph_closed
        else:
            mask_m = mask_0

        # 3. Context-aware outer road boundary map (supervised explicitly by the loss)
        boundary_logits, boundary_map = self.boundary_detector(fg_prob, context)

        # 4. Recurrent boundary-gated bidirectional diffusion
        mask_r = mask_m
        if self.diffusion is not None:
            for _ in range(self.cfg.diffusion_iterations):
                mask_r = self.diffusion(mask_r, fg_prob, boundary_map, context)

        # 5. Geometric logit update in FP32:
        #    when gamma = 1.0, softmax(refined_logits)[:, 1:2] == mask_r exactly.
        with torch.amp.autocast(device_type=base_logits.device.type, enabled=False):
            logits_f32 = base_logits.float()
            fg_prob_f32 = F.softmax(logits_f32, dim=1)[:, 1:2]
            mask_r_f32 = mask_r.float()
            base_fg_logit = torch.logit(fg_prob_f32.clamp(1e-4, 1.0 - 1e-4))
            geo_fg_logit = torch.logit(mask_r_f32.clamp(1e-4, 1.0 - 1e-4))
            delta_l = geo_fg_logit - base_fg_logit
            gamma = (
                torch.sigmoid(self.geo_gamma_logit.float())
                if self.geo_gamma_logit is not None
                else self.geo_gamma_fixed.float()
            )
            delta_2ch = torch.cat([-0.5 * delta_l, 0.5 * delta_l], dim=1)
            refined_logits = logits_f32 + gamma * delta_2ch

        return {
            "refined_logits": refined_logits.to(orig_dtype),
            "geo_mask": mask_r_f32,
            "threshold_map": threshold_map.float(),
            "boundary_logits": boundary_logits.float(),
            "boundary_map": boundary_map.float(),
            "morph_mask": mask_m.float(),
        }
