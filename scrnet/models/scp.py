"""Scale-Conditioned Projection (SCP) module — stage 2 of SCR-Net.

The encoder features ``F1..F4`` all live in one 1024-channel token-aligned space,
although roads look very different across strides (edge-dominated thin lines at
stride 4, macroscopic topology at stride 32). At every pyramid level SCP:

1. projects ``F_i`` with a 1x1 convolution **shared across levels** (scale-invariant
   road semantics) and with a level-specific 1x1 convolution, both into a
   ``rank``-channel bottleneck;
2. lets the shared features modulate the specific ones through bounded FiLM —
   ``gamma`` is squeezed through ``tanh`` so the multiplicative gain stays in
   ``(-1, 1)`` and activations cannot blow up under bf16 training;
3. refines the result with a residual block of directional depthwise convolutions
   (1x5, 5x1 and 3x3) and a GroupNorm;
4. injects top-down context: the deepest level is nearest-upsampled and added,
   through a 1x1 lateral convolution, to the next shallower level, and so on;
5. expands each level to the decoder width with a 1x1 output projection.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn


def _compatible_group_count(channels: int, max_groups: int) -> int:
    """Largest group count ``<= max_groups`` that divides ``channels``."""
    if channels <= 0:
        raise ValueError(f"channels must be positive, got {channels}")
    return math.gcd(int(channels), int(max_groups)) or 1


class DirectionalDepthwiseConv(nn.Module):
    """Residual block with three parallel depthwise branches — a 1x5 horizontal and
    a 5x1 vertical bar for elongated roads and a 3x3 kernel for diagonals and
    junctions — each batch-normalised, then summed, rectified and added to the input::

        out = x + ReLU(BN(dw_h(x)) + BN(dw_v(x)) + BN(dw_d(x)))
    """

    def __init__(self, channels: int, bias: bool = False):
        super().__init__()
        self.dw_h = nn.Conv2d(channels, channels, kernel_size=(1, 5), padding=(0, 2), groups=channels, bias=bias)
        self.dw_v = nn.Conv2d(channels, channels, kernel_size=(5, 1), padding=(2, 0), groups=channels, bias=bias)
        self.dw_d = nn.Conv2d(channels, channels, kernel_size=(3, 3), padding=(1, 1), groups=channels, bias=bias)
        self.bn_h = nn.BatchNorm2d(channels)
        self.bn_v = nn.BatchNorm2d(channels)
        self.bn_d = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bn_h(self.dw_h(x)) + self.bn_v(self.dw_v(x)) + self.bn_d(self.dw_d(x))
        return x + self.act(z)


class ScaleConditionedProjection(nn.Module):
    """Neck that turns the four encoder feature maps into decoder-ready features.

    Args:
        in_channels: channel number of the encoder features (the ViT embedding size).
        rank: width of the bottleneck every level is compressed to.
        out_channels: decoder width of each level, ordered from stride 4 to stride 32.
        num_cross_scale_levels: number of top-down links; ``n - 1`` links reach every
            level, the default of 3 covers all of them for a 4-level pyramid.
        bias: learnable bias in the 1x1 projections.

    Shape:
        - input: ``n`` tensors ``(B, in_channels, H_i, W_i)``, stride 4 to stride 32.
        - output: ``n`` tensors ``(B, out_channels[i], H_i, W_i)``.
    """

    def __init__(
        self,
        in_channels: int,
        rank: int = 128,
        out_channels: Sequence[int] = (128, 256, 512, 1024),
        num_cross_scale_levels: int = 3,
        bias: bool = False,
    ):
        super().__init__()
        out_channels = list(out_channels)
        n = len(out_channels)

        # Shared / level-specific bottleneck projections.
        self.shared_conv = nn.Conv2d(in_channels, rank, kernel_size=1, bias=bias)
        self.specific_convs = nn.ModuleList([nn.Conv2d(in_channels, rank, kernel_size=1, bias=bias) for _ in range(n)])
        self.film_convs = nn.ModuleList([nn.Conv2d(rank, rank * 2, kernel_size=1, bias=bias) for _ in range(n)])
        self.output_convs = nn.ModuleList([nn.Conv2d(rank, oc, kernel_size=1, bias=bias) for oc in out_channels])

        # Directional depthwise refinement and normalisation, one per level.
        self.road_dw = nn.ModuleList([DirectionalDepthwiseConv(rank, bias=bias) for _ in range(n)])
        gn_groups = _compatible_group_count(rank, max_groups=8)
        self.norms = nn.ModuleList([nn.GroupNorm(gn_groups, rank) for _ in range(n)])

        # Top-down laterals: laterals[k] maps level (n-1-k) of the top-down stream
        # onto level (n-2-k), from the deepest link to the shallowest one.
        max_levels = max(1, n - 1)
        if not 1 <= num_cross_scale_levels <= max_levels:
            raise ValueError(f"num_cross_scale_levels must be in [1, {max_levels}], got {num_cross_scale_levels}")
        self.num_cross_scale_levels = int(num_cross_scale_levels)
        self.laterals = nn.ModuleList([nn.Conv2d(rank, rank, kernel_size=1, bias=bias) for _ in range(self.num_cross_scale_levels)])

    def forward(self, features: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, ...]:
        n = len(features)

        # --- per level: bounded FiLM -> directional depthwise -> GroupNorm ---
        zs = []
        for i, x in enumerate(features):
            z_shared = self.shared_conv(x)
            z_specific = self.specific_convs[i](x)
            gamma_raw, beta = torch.chunk(self.film_convs[i](z_shared), 2, dim=1)
            z = torch.tanh(gamma_raw) * z_specific + beta
            # The residual is applied twice: once inside the block and once around it.
            z = z + self.road_dw[i](z)
            zs.append(self.norms[i](z))

        # --- top-down cross-scale fusion (FPN-style chain, semantics accumulate) ---
        top = zs[n - 1]
        for k, lateral in enumerate(self.laterals):
            i = n - 2 - k  # level being injected
            top = F.interpolate(top, size=zs[i].shape[-2:], mode="nearest")  # nearest: keeps road edges crisp
            zs[i] = zs[i] + lateral(top)
            top = zs[i]

        return tuple(self.output_convs[i](zs[i]) for i in range(n))
