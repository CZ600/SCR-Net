"""Differentiable Soft-clDice Loss for Tubular / Road Topology Preservation.

Reference:
    Shit et al., "clDice - a Novel Topology-Preserving Loss Function for Tubular
    Structure Segmentation", CVPR 2021.

Always computed in FP32 to guarantee numerical stability under AMP (bf16/fp16).
Directly optimizes topological precision (Tprec) and topological sensitivity (Tsens)
of road centerlines without distorting pixel-level probability calibration.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.minimum(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def soft_skeletonize(img: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """Differentiable iterative morphological soft-skeletonization."""
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    cur = img
    for _ in range(int(iters)):
        cur = _soft_erode(cur)
        opened = _soft_open(cur)
        delta = F.relu(cur - opened)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftClDiceLoss(nn.Module):
    """Soft-clDice operating on foreground road probability maps (B, 1, H, W)."""

    def __init__(self, iters: int = 5, smooth: float = 1.0, batch_wise: bool = True):
        super().__init__()
        self.iters = int(iters)
        self.smooth = float(smooth)
        self.batch_wise = bool(batch_wise)

    def forward(self, pred_prob: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_prob: (B, 1, H, W) foreground road probability in [0, 1].
            target_mask: (B, 1, H, W) binary ground truth mask in {0, 1}.
        """
        with torch.amp.autocast(device_type=pred_prob.device.type, enabled=False):
            p = pred_prob.float().clamp(0.0, 1.0)
            t = target_mask.float().clamp(0.0, 1.0)

            skel_pred = soft_skeletonize(p, iters=self.iters)
            skel_true = soft_skeletonize(t, iters=self.iters)

            dims = (0, 1, 2, 3) if self.batch_wise else (1, 2, 3)
            tprec = ((skel_pred * t).sum(dim=dims) + self.smooth) / (
                skel_pred.sum(dim=dims) + self.smooth
            )
            tsens = ((skel_true * p).sum(dim=dims) + self.smooth) / (
                skel_true.sum(dim=dims) + self.smooth
            )
            cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + 1e-6)
            return (1.0 - cl_dice).mean()
