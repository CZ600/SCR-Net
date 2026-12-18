"""Learnable upsampling and gated fusion blocks of the encoder."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch import nn


class PixelShuffleUpsample(nn.Module):
    """Learnable upsampling via cascaded 2x sub-pixel convolution.

    For an upsampling factor ``2 ** num_stages``, each stage is
    ``1x1 conv (C -> 4C) -> PixelShuffle(2) -> 3x3 depthwise conv -> BN -> ReLU``.
    Unlike bilinear interpolation, whose weights form a non-negative convex
    combination and therefore low-pass the signal, the per-cell weights here are
    learned and signed, so high-frequency road edges can be preserved.

    Args:
        channels: feature dimension C (input and output).
        num_stages: number of 2x stages (total upsampling factor = ``2 ** num_stages``).
        refine: append the ``3x3 depthwise conv -> BN -> ReLU`` refinement after each shuffle.
    """

    def __init__(self, channels: int, num_stages: int = 1, refine: bool = True):
        super().__init__()
        self.channels = channels
        self.num_stages = int(num_stages)
        self.refine = bool(refine)
        stages: List[nn.Module] = []
        for _ in range(self.num_stages):
            stage = nn.ModuleDict()
            # 1x1 conv expands channels 4x for the 2x2 sub-pixel grid.
            stage["shuffle_conv"] = nn.Conv2d(channels, channels * 4, kernel_size=1, bias=False)
            stage["shuffle"] = nn.PixelShuffle(2)
            if self.refine:
                # 3x3 depthwise refinement: re-emphasise local high-frequency structure.
                stage["refine_dw"] = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
                stage["refine_bn"] = nn.BatchNorm2d(channels)
                stage["refine_act"] = nn.ReLU(inplace=True)
            stages.append(stage)
        self.stages = nn.ModuleList(stages)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        """
        Args:
            x: (B, C, h, w) input feature.
            target_size: (H, W) desired output spatial size.

        Returns:
            (B, C, H, W) upsampled feature. A final bilinear resize fixes the few
            pixels left over when ``target_size`` is not an exact ``2 ** num_stages``
            multiple of the input size.
        """
        out = x
        for stage in self.stages:
            out = stage["shuffle_conv"](out)
            out = stage["shuffle"](out)
            if self.refine:
                out = stage["refine_dw"](out)
                out = stage["refine_bn"](out)
                out = stage["refine_act"](out)

        # Exact size match (covers odd-dim residual after integer 2**k upsampling).
        if out.shape[-2:] != tuple(target_size):
            out = F.interpolate(out, size=target_size, mode="bilinear", align_corners=False)
        return out


class GatedFusion(nn.Module):
    """Learned gated fusion of two feature maps of identical shape::

        g   = sigmoid(Conv1x1(concat(a, b)))
        out = g * a + (1 - g) * b

    The gate decides, per spatial location and per channel, how much to trust the
    upsampled semantic branch ``a`` or the high-resolution shallow branch ``b``.
    Its bias starts at zero (``g = 0.5``), i.e. as an averaged residual combination.

    Args:
        channels: feature dimension C.
        reduction: channel reduction of the gate convolution (``0``: a single 1x1 convolution).
    """

    def __init__(self, channels: int, reduction: int = 0):
        super().__init__()
        self.channels = channels
        if reduction and reduction > 0:
            mid = max(channels // reduction, 1)
            self.gate = nn.Sequential(
                nn.Conv2d(channels * 2, mid, kernel_size=1, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            )
        else:
            self.gate = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True)

        self._init_gate_bias()

    def _init_gate_bias(self) -> None:
        # Zero the bias of the last gate convolution so that sigmoid -> 0.5.
        last_conv = None
        for m in self.gate.modules() if isinstance(self.gate, nn.Sequential) else [self.gate]:
            if isinstance(m, nn.Conv2d):
                last_conv = m
        if last_conv is not None and last_conv.bias is not None:
            nn.init.zeros_(last_conv.bias)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """
        Args:
            a: (B, C, H, W) — upsampled / semantic branch.
            b: (B, C, H, W) — shallow / high-resolution branch.

        Returns:
            (B, C, H, W) fused feature.
        """
        g = self.gate(torch.cat([a, b], dim=1))
        g = torch.sigmoid(g)
        return g * a + (1.0 - g) * b
