"""Lightweight convolutional decoder (stage 3 of SCR-Net) and the encoder-side
resampling blocks it is fed by.

A three-stage U-Net decoder rebuilds the full resolution: each stage upsamples the
main stream with a 2x2 transposed convolution, concatenates the skip feature of the
same resolution and applies two 3x3 Conv-BN-ReLU blocks. A 1x1 classifier then
outputs the 2-channel (background / road) logits of the coarse segmentation.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import nn


class ConvNormReLU(nn.Module):
    """3x3 convolution - BatchNorm - ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.nonlin = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.nonlin(self.norm(self.conv(x)))


class _ConvBlocks(nn.Module):
    """Two consecutive 3x3 Conv-BN-ReLU blocks, the first changing the width."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.convs = nn.Sequential(ConvNormReLU(in_channels, out_channels), ConvNormReLU(out_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x)


class UNetDecoder(nn.Module):
    """U-Net decoder over the SCP feature pyramid.

    Args:
        stage_channels: channel number of every stage, ordered from the highest
            resolution (stride 4) to the bottleneck (stride 32).
        num_classes: number of output channels of the final 1x1 classifier.

    Shape:
        - skips: ``n`` tensors ``(B, stage_channels[i], H / 2**i, W / 2**i)``.
        - output: ``(B, num_classes, H, W)`` logits.
    """

    def __init__(self, stage_channels: Sequence[int], num_classes: int = 2):
        super().__init__()
        stage_channels = list(stage_channels)
        n_stages = len(stage_channels)
        self.transpconvs = nn.ModuleList(
            [
                nn.ConvTranspose2d(stage_channels[-s], stage_channels[-(s + 1)], kernel_size=2, stride=2, bias=False)
                for s in range(1, n_stages)
            ]
        )
        self.stages = nn.ModuleList(
            [_ConvBlocks(2 * stage_channels[-(s + 1)], stage_channels[-(s + 1)]) for s in range(1, n_stages)]
        )
        self.seg_layer = nn.Conv2d(stage_channels[0], num_classes, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, skips: Sequence[torch.Tensor], return_last_feature: bool = False):
        """Decode the skips (highest resolution first, bottleneck last).

        ``return_last_feature`` additionally returns the feature map right before
        the classifier; SCR-Net hands it to the refinement module as context.
        """
        skips = list(skips)
        x = skips[-1]
        for transpconv, stage, skip in zip(self.transpconvs, self.stages, reversed(skips[:-1])):
            x = stage(torch.cat((transpconv(x), skip), 1))
        logits = self.seg_layer(x)
        return (logits, x) if return_last_feature else logits


class LearnableUpsampleBlock(nn.Module):
    """Upsample a feature map to a target size with weight-shared sub-pixel convolution.

    A single ``1x1 conv (C -> 4C) -> PixelShuffle(2)`` cell is applied repeatedly
    until the target size is reached (twice for a 4x factor), so one set of weights
    serves every step.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels * 4, kernel_size=1)
        self.ps = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        out = x
        h, w = out.shape[-2:]
        while h * 2 <= target_size[0] and w * 2 <= target_size[1]:
            out = self.ps(self.conv(out))
            h, w = out.shape[-2:]
        if out.shape[-2:] != tuple(target_size):
            raise ValueError(f"cannot upsample {tuple(x.shape[-2:])} to {tuple(target_size)} by powers of two")
        return out


class ScaleProjection(nn.Module):
    """Plain per-level projection used when the SCP module is switched off (the
    ``-SCP`` ablation): 1x1 Conv-BN-ReLU followed by a depthwise-separable 3x3 block."""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            DepthwiseSeparableConv(out_channels, out_channels, bias=bias),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthwiseSeparableConv(nn.Module):
    """3x3 depthwise convolution followed by a 1x1 pointwise convolution, BN and ReLU."""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pointwise(self.depthwise(x))))
