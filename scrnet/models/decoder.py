"""Native-scale pyramid decoder (stage 3 of SCR-Net).

The decoder works directly on the encoder strides ``{H/4, H/8, H/16, H/32}``:

* a **road context bottleneck** at ``H/32`` combines multi-rate dilated
  convolutions with strip pooling, giving the coarsest level a long-range axial
  context for road continuity across occlusions;
* three **decoder stages** upsample the main stream, concatenate the skip of the
  same resolution and refine the result with residual convolution blocks;
* the head recovers the full resolution progressively, ``H/4 -> H/2 -> H``, and
  fuses the ``H/2`` stem skip of the encoder to keep thin roads sharp.

Auxiliary heads on the ``H/8`` and ``H/16`` features provide deep supervision.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .neck import make_norm2d


class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        norm: str = "bn",
    ):
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch, out_ch, kernel_size=kernel_size, stride=stride,
                padding=padding, dilation=dilation, bias=False,
            ),
            make_norm2d(out_ch, norm=norm),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class StripPoolingBranch(nn.Module):
    """Global horizontal (H x 1) & vertical (1 x W) axial context for elongated roads."""

    def __init__(self, channels: int, norm: str = "bn"):
        super().__init__()
        mid = max(32, channels // 4)
        self.reduce = ConvNormAct(channels, mid, kernel_size=1, norm=norm)
        self.conv_h = nn.Conv2d(mid, mid, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.conv_v = nn.Conv2d(mid, mid, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
            make_norm2d(channels, norm=norm),
        )
        self.scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        r = self.reduce(x)
        # Pool along W -> (B, mid, H, 1), expand back
        ph = F.interpolate(self.conv_h(F.adaptive_avg_pool2d(r, (h, 1))), size=(h, w), mode="bilinear", align_corners=False)
        # Pool along H -> (B, mid, 1, W), expand back
        pv = F.interpolate(self.conv_v(F.adaptive_avg_pool2d(r, (1, w))), size=(h, w), mode="bilinear", align_corners=False)
        return x + self.scale * F.relu(self.fuse(ph + pv), inplace=True)


class RoadContextBottleneck(nn.Module):
    """D-LinkNet-style multi-rate dilated residual block + Strip Pooling at H/32."""

    def __init__(self, channels: int, dilation_rates: List[int] = (1, 2, 4), norm: str = "bn"):
        super().__init__()
        mid = max(64, channels // 4)
        self.in_proj = ConvNormAct(channels, mid, kernel_size=1, norm=norm)
        self.dilated_branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(mid, mid, kernel_size=3, padding=d, dilation=d, groups=mid, bias=False),
                    nn.Conv2d(mid, mid, kernel_size=1, bias=False),
                    make_norm2d(mid, norm=norm),
                    nn.ReLU(inplace=True),
                )
                for d in dilation_rates
            ]
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(mid * (len(dilation_rates) + 1), channels, kernel_size=1, bias=False),
            make_norm2d(channels, norm=norm),
        )
        self.strip = StripPoolingBranch(channels, norm=norm)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.in_proj(x)
        feats = [r] + [b(r) for b in self.dilated_branches]
        out = self.act(x + self.out_proj(torch.cat(feats, dim=1)))
        return self.strip(out)


class DecoderStage(nn.Module):
    """Upsample low-res decoder feature 2x, concatenate skip, and refine with residual conv block."""

    def __init__(self, low_ch: int, skip_ch: int, out_ch: int, norm: str = "bn", dropout: float = 0.0):
        super().__init__()
        self.up_proj = nn.Conv2d(low_ch, skip_ch, kernel_size=1, bias=False)
        self.conv1 = ConvNormAct(skip_ch * 2, out_ch, kernel_size=3, norm=norm)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            make_norm2d(out_ch, norm=norm),
        )
        self.shortcut = (
            nn.Identity()
            if skip_ch * 2 == out_ch
            else nn.Sequential(
                nn.Conv2d(skip_ch * 2, out_ch, kernel_size=1, bias=False),
                make_norm2d(out_ch, norm=norm),
            )
        )
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, low: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(self.up_proj(low), size=skip.shape[-2:], mode="bilinear", align_corners=False)
        cat = torch.cat([up, skip], dim=1)
        h = self.conv2(self.drop(self.conv1(cat)))
        return self.act(h + self.shortcut(cat))


class NativeScalePyramidDecoder(nn.Module):
    """Decoder on the native strides ``{H/4, H/8, H/16, H/32}``.

    Args:
        channels: width of the four pyramid levels (the neck outputs).
        num_classes: number of output classes.
        use_bottleneck_context: apply the road context bottleneck at ``H/32``.
        dilation_rates: dilation rates of the bottleneck branches.
        use_h2_refinement: fuse the ``H/2`` stem skip of the encoder.
        h2_in_channels: width of that stem skip.
        deep_supervision: add the auxiliary heads at ``H/8`` and ``H/16``.
        norm: 'bn' or 'gn'.
        dropout: dropout rate of the decoder stages.

    :meth:`forward` returns a dict with ``logits`` (B, num_classes, H, W),
    ``last_feature`` (the last full-resolution feature, used as BRR context),
    ``highest_res_skip`` (the ``H/4`` input) and ``aux_logits``.
    """

    def __init__(
        self,
        channels: List[int],
        num_classes: int = 2,
        use_bottleneck_context: bool = True,
        dilation_rates: List[int] = (1, 2, 4),
        use_h2_refinement: bool = True,
        h2_in_channels: int = 64,
        deep_supervision: bool = True,
        norm: str = "bn",
        dropout: float = 0.0,
    ):
        super().__init__()
        assert len(channels) == 4, f"Expected 4 pyramid channel sizes, got {channels}"
        c1, c2, c3, c4 = channels
        self.channels = list(channels)
        self.num_classes = num_classes
        self.deep_supervision = bool(deep_supervision)
        self.use_h2_refinement = bool(use_h2_refinement)

        self.bottleneck = (
            RoadContextBottleneck(c4, dilation_rates=list(dilation_rates), norm=norm)
            if use_bottleneck_context
            else nn.Identity()
        )

        # H/32 -> H/16 -> H/8 -> H/4
        self.stage3 = DecoderStage(c4, c3, c3, norm=norm, dropout=dropout)  # H/16
        self.stage2 = DecoderStage(c3, c2, c2, norm=norm, dropout=dropout)  # H/8
        self.stage1 = DecoderStage(c2, c1, c1, norm=norm, dropout=dropout)  # H/4

        # Progressive high-resolution recovery: H/4 -> H/2 -> H
        h2_mid = max(32, c1 // 2)
        self.head_h2_up = ConvNormAct(c1, h2_mid, kernel_size=3, norm=norm)
        if self.use_h2_refinement:
            self.h2_skip_proj = ConvNormAct(h2_in_channels, h2_mid, kernel_size=1, norm=norm)
            self.h2_fuse = ConvNormAct(h2_mid * 2, h2_mid, kernel_size=3, norm=norm)
        else:
            self.h2_skip_proj = None
            self.h2_fuse = ConvNormAct(h2_mid, h2_mid, kernel_size=3, norm=norm)

        full_mid = max(32, h2_mid // 2)
        self.full_refine = ConvNormAct(h2_mid, full_mid, kernel_size=3, norm=norm)
        self.final_head = nn.Conv2d(full_mid, num_classes, kernel_size=1)
        self.out_feature_channels = full_mid

        # Auxiliary deep supervision heads at H/8 and H/16
        if self.deep_supervision:
            self.aux_head_h8 = nn.Conv2d(c2, num_classes, kernel_size=1)
            self.aux_head_h16 = nn.Conv2d(c3, num_classes, kernel_size=1)
        else:
            self.aux_head_h8 = None
            self.aux_head_h16 = None

    def forward(
        self,
        skips: List[torch.Tensor],
        target_size: Tuple[int, int],
        h2_feat: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        s1, s2, s3, s4 = skips  # H/4, H/8, H/16, H/32

        x = self.bottleneck(s4)
        d3 = self.stage3(x, s3)   # H/16
        d2 = self.stage2(d3, s2)  # H/8
        d1 = self.stage1(d2, s1)  # H/4

        # H/4 -> H/2
        h2_size = (target_size[0] // 2, target_size[1] // 2)
        x_h2 = F.interpolate(d1, size=h2_size, mode="bilinear", align_corners=False)
        x_h2 = self.head_h2_up(x_h2)
        if self.use_h2_refinement and h2_feat is not None:
            if h2_feat.shape[-2:] != h2_size:
                h2_feat = F.interpolate(h2_feat, size=h2_size, mode="bilinear", align_corners=False)
            x_h2 = self.h2_fuse(torch.cat([x_h2, self.h2_skip_proj(h2_feat)], dim=1))
        else:
            x_h2 = self.h2_fuse(x_h2)

        # H/2 -> H
        x_full = F.interpolate(x_h2, size=target_size, mode="bilinear", align_corners=False)
        last_feat = self.full_refine(x_full)
        logits = self.final_head(last_feat)

        aux_logits: List[torch.Tensor] = []
        if self.deep_supervision and self.aux_head_h8 is not None and self.aux_head_h16 is not None:
            aux_logits = [
                F.interpolate(self.aux_head_h8(d2), size=target_size, mode="bilinear", align_corners=False),
                F.interpolate(self.aux_head_h16(d3), size=target_size, mode="bilinear", align_corners=False),
            ]

        return {
            "logits": logits,
            "last_feature": last_feat,
            "highest_res_skip": s1,
            "aux_logits": aux_logits,
        }
