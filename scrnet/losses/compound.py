"""Training objective of SCR-Net.

The decoder head (``base_logits``) always receives the same compound objective,
whether BRR is enabled or not:

    L_main = w_ce * CE + w_dice * batch soft Dice + w_cldice * soft-clDice
             + w_boundary * Sobel boundary + w_ds * deep supervision

The cross-entropy is unweighted by default, which keeps the road probability
calibrated and makes a single threshold of 0.5 a suitable operating point. The
soft Dice is accumulated over the whole batch, and the soft-clDice term
(centreline topology) is switched on from ``cldice_start_epoch`` on.

When BRR is active a second term is added:

    L = L_main + brr_loss_weight * ramp * L_BRR

    L_BRR = w_focal * focal + w_dice * soft Dice + w_cldice * soft-clDice
            + w_bnd * boundary                                        (refined logits)
          + brr_boundary_sup_weight * (BCE + Dice)                    (boundary map B)
          + brr_geo_aux_weight * (Dice + 0.5 * clDice)                (geometric mask M^R)

The boundary map is compared with the outer boundary of the label and the
geometric mask ``M^R`` with the label itself, so that the geometric operators of
BRR are supervised directly.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import LossConfig
from .cldice import SoftClDiceLoss


class SCRNetV2Loss(nn.Module):
    """Unified loss engine for calibrated & topology-aware road segmentation."""

    def __init__(self, cfg: LossConfig):
        super().__init__()
        self.cfg = cfg
        self.cldice = SoftClDiceLoss(iters=cfg.cldice_iters, smooth=1.0, batch_wise=cfg.batch_dice)

        # Register FP32 Sobel filters once as non-persistent buffers (no per-step tensor alloc!)
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x, persistent=False)
        self.register_buffer("sobel_y", sobel_y, persistent=False)

    def _ce_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            logits_f32 = logits.float()
            weight = None
            if self.cfg.ce_pos_weight != 1.0:
                weight = torch.tensor(
                    [1.0, float(self.cfg.ce_pos_weight)],
                    dtype=torch.float32,
                    device=logits.device,
                )
            return F.cross_entropy(
                logits_f32,
                target,
                weight=weight,
                label_smoothing=float(self.cfg.label_smoothing),
            )

    def _soft_dice_from_prob(
        self,
        prob_fg: torch.Tensor,
        target_fg: torch.Tensor,
        smooth: float = 1.0,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=prob_fg.device.type, enabled=False):
            p = prob_fg.float()
            t = target_fg.float()
            dims = (0, 1, 2, 3) if self.cfg.batch_dice else (1, 2, 3)
            inter = (p * t).sum(dim=dims)
            denom = p.sum(dim=dims) + t.sum(dim=dims)
            dice = (2.0 * inter + smooth) / (denom + smooth)
            return (1.0 - dice).mean()

    def _soft_dice_from_logits(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            probs = F.softmax(logits.float(), dim=1)
            target_fg = (target == 1).unsqueeze(1).float()
            loss_fg = self._soft_dice_from_prob(probs[:, 1:2], target_fg)
            if not self.cfg.dice_include_bg:
                return loss_fg
            target_bg = (target == 0).unsqueeze(1).float()
            loss_bg = self._soft_dice_from_prob(probs[:, 0:1], target_bg)
            return 0.5 * (loss_fg + loss_bg)

    def _focal_loss(self, logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
        """Focal loss built on the unweighted cross-entropy."""
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            logits_f32 = logits.float()
            ce = F.cross_entropy(logits_f32, target, reduction="none")
            pt = torch.exp(-ce).clamp(min=1e-6, max=1.0)
            return (((1.0 - pt) ** gamma) * ce).mean()

    @staticmethod
    def _extract_outer_boundary(target_fg: torch.Tensor) -> torch.Tensor:
        """Outer 1-pixel morphological boundary: Dilate(Y) - Y.

        Unlike `Dilate(Y) - Erode(Y)` (which marks the entire interior of 1-2px
        thin rural roads as boundary=1 and blocks longitudinal gap bridging),
        `Dilate(Y) - Y` keeps even 1px road interiors strictly at 0 while
        sealing both flanking road walls at 1.
        """
        dilated = F.max_pool2d(target_fg, kernel_size=3, stride=1, padding=1)
        return (dilated - target_fg).clamp(0.0, 1.0)

    def _explicit_boundary_supervision(
        self, boundary_logits: torch.Tensor, target_fg: torch.Tensor
    ) -> torch.Tensor:
        """Direct BCE + Batch SoftDice supervision on B(P_f, E) against outer GT boundary."""
        with torch.amp.autocast(device_type=boundary_logits.device.type, enabled=False):
            b_logits = boundary_logits.float()
            gt_bnd = self._extract_outer_boundary(target_fg.float())
            l_bce = F.binary_cross_entropy_with_logits(b_logits, gt_bnd)
            l_dice = self._soft_dice_from_prob(torch.sigmoid(b_logits), gt_bnd)
            return 0.5 * l_bce + 0.5 * l_dice

    def _boundary_loss(self, prob_fg: torch.Tensor, target_fg: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=prob_fg.device.type, enabled=False):
            p = prob_fg.float()
            t = target_fg.float()
            sx = self.sobel_x.to(device=p.device, dtype=torch.float32)
            sy = self.sobel_y.to(device=p.device, dtype=torch.float32)
            px = F.conv2d(p, sx, padding=1)
            py = F.conv2d(p, sy, padding=1)
            tx = F.conv2d(t, sx, padding=1)
            ty = F.conv2d(t, sy, padding=1)
            p_edge = torch.sqrt(px * px + py * py + 1e-6)
            t_edge = torch.sqrt(tx * tx + ty * ty + 1e-6)
            return F.l1_loss(p_edge, t_edge)

    def forward(
        self,
        model_out: Dict[str, Any],
        target_mask: torch.Tensor,
        epoch: int = 0,
        brr_weight_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            model_out: dict returned by `SCRNetV2(images, return_dict=True)`.
            target_mask: (B, 1, H, W) or (B, H, W) integer mask in {0, 1}.
            epoch: 0-indexed epoch for clDice activation schedule.
            brr_weight_scale: smooth ramp multiplier in [0, 1] for BRR loss.
        """
        target = target_mask.squeeze(1).long() if target_mask.ndim == 4 else target_mask.long()
        target_fg = (target == 1).unsqueeze(1).float()

        base_logits: torch.Tensor = model_out["base_logits"]
        base_prob_fg = F.softmax(base_logits.float(), dim=1)[:, 1:2]

        # 1. Decoder head loss (the same for brr.mode = none / conv_only / full)
        l_ce = self._ce_loss(base_logits, target)
        l_dice = self._soft_dice_from_logits(base_logits, target)
        use_cldice = (self.cfg.cldice_weight > 0.0) and (epoch >= self.cfg.cldice_start_epoch)
        l_cldice = self.cldice(base_prob_fg, target_fg) if use_cldice else base_logits.new_tensor(0.0)
        l_bound = (
            self._boundary_loss(base_prob_fg, target_fg)
            if self.cfg.boundary_weight > 0.0
            else base_logits.new_tensor(0.0)
        )

        main_loss = (
            self.cfg.ce_weight * l_ce
            + self.cfg.dice_weight * l_dice
            + self.cfg.cldice_weight * l_cldice
            + self.cfg.boundary_weight * l_bound
        )

        # 2. Deep supervision on intermediate decoder scales (H/8, H/16)
        aux_logits: List[torch.Tensor] = model_out.get("aux_logits", [])
        l_ds = base_logits.new_tensor(0.0)
        if aux_logits and self.cfg.deep_supervision_weight > 0.0:
            ds_terms = []
            for idx, aux_l in enumerate(aux_logits):
                w = 0.5 ** idx  # H/8 gets 1.0, H/16 gets 0.5
                ds_terms.append(w * (0.5 * self._ce_loss(aux_l, target) + 0.5 * self._soft_dice_from_logits(aux_l, target)))
            l_ds = sum(ds_terms) / sum(0.5 ** i for i in range(len(aux_logits)))
            main_loss = main_loss + self.cfg.deep_supervision_weight * l_ds

        # 3. BRR loss: refined logits, explicit outer-boundary supervision and direct M^R supervision
        l_brr = base_logits.new_tensor(0.0)
        l_geo = base_logits.new_tensor(0.0)
        l_bnd_sup = base_logits.new_tensor(0.0)
        if model_out.get("brr_active", False) and brr_weight_scale > 0.0:
            ref_logits = model_out["logits"]
            ref_prob_fg = F.softmax(ref_logits.float(), dim=1)[:, 1:2]

            brr_focal = self._focal_loss(ref_logits, target, gamma=self.cfg.brr_focal_gamma)
            brr_dice = self._soft_dice_from_logits(ref_logits, target)
            brr_cldice = (
                self.cldice(ref_prob_fg, target_fg)
                if (self.cfg.brr_cldice_weight > 0.0 and epoch >= self.cfg.cldice_start_epoch)
                else base_logits.new_tensor(0.0)
            )
            brr_bound = (
                self._boundary_loss(ref_prob_fg, target_fg)
                if self.cfg.brr_boundary_weight > 0.0
                else base_logits.new_tensor(0.0)
            )
            l_brr = (
                self.cfg.brr_focal_weight * brr_focal
                + self.cfg.brr_dice_weight * brr_dice
                + self.cfg.brr_cldice_weight * brr_cldice
                + self.cfg.brr_boundary_weight * brr_bound
            )

            # Explicit supervision on boundary detector B(P_f, E) against outer GT boundary Dilate(Y) - Y
            bnd_logits: Optional[torch.Tensor] = model_out.get("boundary_logits")
            if bnd_logits is not None and self.cfg.brr_boundary_sup_weight > 0.0:
                l_bnd_sup = self._explicit_boundary_supervision(bnd_logits, target_fg)
                l_brr = l_brr + self.cfg.brr_boundary_sup_weight * l_bnd_sup

            # Direct geometric supervision on M^R
            geo_mask: Optional[torch.Tensor] = model_out.get("geo_mask")
            if geo_mask is not None and self.cfg.brr_geo_aux_weight > 0.0:
                geo_dice = self._soft_dice_from_prob(geo_mask, target_fg)
                geo_cl = (
                    self.cldice(geo_mask, target_fg)
                    if (self.cfg.brr_cldice_weight > 0.0 and epoch >= self.cfg.cldice_start_epoch)
                    else base_logits.new_tensor(0.0)
                )
                l_geo = geo_dice + 0.5 * geo_cl
                l_brr = l_brr + self.cfg.brr_geo_aux_weight * l_geo

        total_loss = main_loss + (self.cfg.brr_loss_weight * float(brr_weight_scale)) * l_brr

        logs = {
            "total": float(total_loss.detach().item()),
            "main": float(main_loss.detach().item()),
            "ce": float(l_ce.detach().item()),
            "dice": float(l_dice.detach().item()),
            "cldice": float(l_cldice.detach().item()),
            "boundary": float(l_bound.detach().item()),
            "ds": float(l_ds.detach().item()),
            "brr": float(l_brr.detach().item()),
            "brr_geo": float(l_geo.detach().item()),
            "brr_bnd_sup": float(l_bnd_sup.detach().item()),
        }
        return total_loss, logs
