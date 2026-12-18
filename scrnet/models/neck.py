"""Scale-conditioned projection (SCP, stage 2 of SCR-Net).

The neck maps the four encoder levels, which all live in the ``embed_dim`` token
space of the ViT, to the compact channel widths of the decoder. At every level:

  1. A **scale-specific projection** ``Z_sp = BN(Conv1x1(F_i))`` maps directly to
     the level width ``C_i`` (e.g. ``[128, 128, 256, 256]``).
  2. A **shared semantic basis** ``Z_sh = GELU(BN(Conv1x1(F_i)))`` of width
     ``shared_dim`` is computed with weights common to all levels.
  3. **Scale-conditioned FiLM** combines them: the global average of ``Z_sh`` and
     a learnable scale embedding ``e_i`` pass through a two-layer MLP and are added
     to ``Z_sh``; a per-level head predicts ``gamma_i`` and ``beta_i`` from the
     result, and the output is ``Z_i = (1 + tanh(gamma_i)) * Z_sp + beta_i``. The
     heads are zero-initialised (identity at the start) and the gain stays in
     ``(0, 2)``.
  4. A **directional depthwise block** (:class:`DirectionalRoadDW`) reinforces the
     elongated road structures with anisotropic convolutions and mixes the
     branches with a 1x1 pointwise convolution, under a single residual.

An optional anti-aliased top-down path can be enabled with ``use_topdown_fpn``;
it is off by default, so the top-down fusion is left to the U-Net decoder.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_norm2d(channels: int, norm: str = "bn", max_groups: int = 8) -> nn.Module:
    if norm == "bn":
        return nn.BatchNorm2d(channels)
    if norm == "gn":
        groups = min(max_groups, channels)
        while groups > 1 and channels % groups != 0:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    raise ValueError(f"Unsupported norm type: {norm!r} (expected 'bn' or 'gn')")


class DirectionalRoadDW(nn.Module):
    """Scale-adaptive anisotropic depthwise block with 1x1 pointwise mixing and a single residual.

    Args:
        channels: Feature width C.
        strip_kernel: Strip length of the horizontal/vertical depthwise branches (7 for the
            shallow strides 4/8; 3 for the deep strides 16/32).
        use_dilated_diag: If True (shallow scales), add a dilated 3x3 (d=2) depthwise
            branch that covers the 45/135-degree diagonal road continuity.
        norm: 'bn' or 'gn'.
    """

    def __init__(
        self,
        channels: int,
        strip_kernel: int = 7,
        use_dilated_diag: bool = True,
        norm: str = "bn",
        bias: bool = False,
    ):
        super().__init__()
        pad = strip_kernel // 2
        self.strip_kernel = int(strip_kernel)
        self.use_dilated_diag = bool(use_dilated_diag)

        self.dw_h = nn.Conv2d(
            channels, channels, kernel_size=(1, strip_kernel), padding=(0, pad),
            groups=channels, bias=bias,
        )
        self.dw_v = nn.Conv2d(
            channels, channels, kernel_size=(strip_kernel, 1), padding=(pad, 0),
            groups=channels, bias=bias,
        )
        self.dw_iso = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=bias
        )
        self.norm_h = make_norm2d(channels, norm=norm)
        self.norm_v = make_norm2d(channels, norm=norm)
        self.norm_iso = make_norm2d(channels, norm=norm)

        if self.use_dilated_diag:
            self.dw_diag = nn.Conv2d(
                channels, channels, kernel_size=3, padding=2, dilation=2,
                groups=channels, bias=bias,
            )
            self.norm_diag = make_norm2d(channels, norm=norm)
        else:
            self.dw_diag = None
            self.norm_diag = None

        self.act = nn.GELU()
        # 1x1 pointwise channel mixing fuses H / V / isotropic / diagonal responses
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.pw_norm = make_norm2d(channels, norm=norm)
        # Learnable channel-wise residual scale initialized to 0.5 for smooth gradient flow
        self.res_scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm_h(self.dw_h(x)) + self.norm_v(self.dw_v(x)) + self.norm_iso(self.dw_iso(x))
        if self.dw_diag is not None and self.norm_diag is not None:
            z = z + self.norm_diag(self.dw_diag(x))
        z = self.pw_norm(self.pw(self.act(z)))
        return x + self.res_scale * z


class _AntiAliasedFusionBlock(nn.Module):
    """Optional top-down fusion step: 3x3 depthwise + 1x1 pointwise convolution, Norm, GELU.

    Adds the bilinearly upsampled, laterally projected deeper feature to the current one
    and smooths the sum, which avoids checkerboard artefacts.
    """

    def __init__(self, in_ch: int, out_ch: int, norm: str = "bn"):
        super().__init__()
        self.lateral = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.smooth = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, groups=out_ch, bias=False),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            make_norm2d(out_ch, norm=norm),
            nn.GELU(),
        )

    def forward(self, cur: torch.Tensor, deeper: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(self.lateral(deeper), size=cur.shape[-2:], mode="bilinear", align_corners=False)
        return self.smooth(cur + up)


class ScaleConditionedRoadNeck(nn.Module):
    """Scale-conditioned projection: per-level projection, conditioned FiLM and directional block.

    Args:
        in_channels: width of the encoder features (``embed_dim``).
        out_channels: decoder width of each of the four pyramid levels.
        shared_dim: width of the shared semantic basis.
        use_scale_context_film: apply the scale-conditioned FiLM.
        use_directional_dw: apply the directional depthwise block.
        use_topdown_fpn: add the optional top-down path (off by default).
        norm: 'bn' or 'gn'.

    :meth:`forward` takes the list ``[F1, F2, F3, F4]`` of the encoder pyramid and
    returns the four decoder inputs at the same resolutions.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: List[int],
        shared_dim: int = 256,
        use_scale_context_film: bool = True,
        use_directional_dw: bool = True,
        use_topdown_fpn: bool = False,
        norm: str = "bn",
    ):
        super().__init__()
        n = len(out_channels)
        self.out_channels = list(out_channels)
        self.shared_dim = int(shared_dim)
        self.use_scale_context_film = bool(use_scale_context_film)
        self.use_directional_dw = bool(use_directional_dw)
        self.use_topdown_fpn = bool(use_topdown_fpn)

        # 1. Scale-specific projections: in_channels -> C_i directly
        self.specific_projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, oc, kernel_size=1, bias=False),
                    make_norm2d(oc, norm=norm),
                )
                for oc in out_channels
            ]
        )

        # 2. Shared nonlinear semantic basis + global/scale-conditioned residual FiLM
        if self.use_scale_context_film:
            self.shared_basis = nn.Sequential(
                nn.Conv2d(in_channels, self.shared_dim, kernel_size=1, bias=False),
                make_norm2d(self.shared_dim, norm=norm),
                nn.GELU(),
            )
            # Explicit learnable scale embedding for strides {4, 8, 16, 32}
            self.scale_embed = nn.Parameter(torch.zeros(n, self.shared_dim))
            nn.init.normal_(self.scale_embed, std=0.02)

            # Global scene + scale conditioning MLP
            ctx_hidden = max(64, self.shared_dim // 2)
            self.global_ctx_mlp = nn.Sequential(
                nn.Linear(self.shared_dim, ctx_hidden),
                nn.GELU(),
                nn.Linear(ctx_hidden, self.shared_dim),
            )

            # Scale-specific FiLM heads: Z_cond -> [gamma_i, beta_i] in R^{2 * C_i}
            # Zero-initialized, so (1 + tanh(gamma)) * z_sp + beta starts at the identity.
            self.film_heads = nn.ModuleList(
                [nn.Conv2d(self.shared_dim, oc * 2, kernel_size=1, bias=True) for oc in out_channels]
            )
            for head in self.film_heads:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        else:
            self.shared_basis = None
            self.scale_embed = None
            self.global_ctx_mlp = None
            self.film_heads = None

        self.post_film_act = nn.GELU()

        # 3. Scale-adaptive directional road DW + 1x1 PW mixing (single residual)
        #    Shallow scales (idx 0, 1: stride 4, 8) -> strip 7 + dilated diagonal 3x3
        #    Deep scales    (idx 2, 3: stride 16, 32) -> compact strip 3 + 3x3
        if self.use_directional_dw:
            dw_blocks = []
            for idx, oc in enumerate(out_channels):
                is_shallow = idx < 2
                dw_blocks.append(
                    DirectionalRoadDW(
                        channels=oc,
                        strip_kernel=7 if is_shallow else 3,
                        use_dilated_diag=is_shallow,
                        norm=norm,
                        bias=False,
                    )
                )
            self.road_dw = nn.ModuleList(dw_blocks)
        else:
            self.road_dw = None

        # 4. Optional anti-aliased top-down path (off by default)
        if self.use_topdown_fpn and n > 1:
            self.td_blocks = nn.ModuleList(
                [
                    _AntiAliasedFusionBlock(out_channels[i + 1], out_channels[i], norm=norm)
                    for i in range(n - 1)
                ]
            )
        else:
            self.td_blocks = None

    def forward(self, x_list: List[torch.Tensor]) -> List[torch.Tensor]:
        n = len(x_list)
        feats: List[torch.Tensor] = []

        for i, x in enumerate(x_list):
            z_sp = self.specific_projs[i](x)

            if self.use_scale_context_film and self.shared_basis is not None:
                z_sh = self.shared_basis(x)  # Nonlinear shared semantic basis
                gap = z_sh.mean(dim=(-2, -1))  # (B, shared_dim) global scene descriptor
                ctx = self.global_ctx_mlp(gap + self.scale_embed[i].unsqueeze(0))
                u_cond = z_sh + ctx[:, :, None, None]
                gamma_raw, beta = torch.chunk(self.film_heads[i](u_cond), 2, dim=1)
                # Bounded residual FiLM: gain in (0, 2), exactly 1 at initialisation
                z = (1.0 + torch.tanh(gamma_raw)) * z_sp + beta
            else:
                z = z_sp

            z = self.post_film_act(z)
            if self.road_dw is not None:
                # The residual connection lives inside DirectionalRoadDW.
                z = self.road_dw[i](z)
            feats.append(z)

        if self.td_blocks is not None:
            for i in range(n - 2, -1, -1):
                feats[i] = self.td_blocks[i](feats[i], feats[i + 1])

        return feats


class SimpleScaleNeck(nn.Module):
    """Plain per-scale 1x1 projection neck (the C0-C2 steps of the additive ablation)."""

    def __init__(self, in_channels: int, out_channels: List[int], norm: str = "bn"):
        super().__init__()
        self.out_channels = list(out_channels)
        self.projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, oc, kernel_size=1, bias=False),
                    make_norm2d(oc, norm=norm),
                    nn.GELU(),
                )
                for oc in out_channels
            ]
        )

    def forward(self, x_list: List[torch.Tensor]) -> List[torch.Tensor]:
        return [proj(x) for proj, x in zip(self.projs, x_list)]
