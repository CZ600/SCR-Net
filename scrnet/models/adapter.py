# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
#
# The spatial prior module, the interaction blocks and the deformable-attention
# exchange follow the ViT-Adapter design (Chen et al., 2023) as implemented in
# the DINOv3 segmentation models (see NOTICE).
"""Hybrid DoRA–Adapter encoder (stage 1 of SCR-Net).

A frozen, satellite-pretrained DINOv3 ViT is adapted to roads in two ways:

* **DoRA** is injected into the QKV, projection and MLP linear layers of four
  interaction blocks (parameter-space adaptation, see :mod:`scrnet.models.dora`);
* a convolutional **spatial prior module** (SPM) extracts features at strides
  4/8/16/32 which exchange information with the ViT tokens through multi-scale
  deformable attention, following ViT-Adapter (Chen et al., 2023).

The **feature fusion** (FF) stage then merges both streams into ``F1..F4``:
cascaded sub-pixel upsampling replaces bilinear interpolation for the stride-4/8
ViT features, and a learned per-pixel/per-channel gate fuses the upsampled stride-8
prior with the high-resolution stride-4 prior.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from torch import nn

from ..dinov3.backbones import freeze
from .dora import count_dora_parameters, inject_dora_into_backbone
from .ms_deform_attn import MSDeformAttn


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2d ConvNets
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Stochastic depth per sample (applied on the residual path of blocks)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


def get_reference_points(spatial_shapes, device):
    """Normalised (x, y) centre of every cell of each (multi-scale) feature map,
    concatenated along the token axis: ``(1, sum(H_i * W_i), 1, 2)``."""
    reference_points_list = []
    for _, (H_, W_) in enumerate(spatial_shapes):
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
            torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device),
            indexing="ij",
        )
        ref_y = ref_y.reshape(-1)[None] / H_
        ref_x = ref_x.reshape(-1)[None] / W_
        ref = torch.stack((ref_x, ref_y), -1)
        reference_points_list.append(ref)
    reference_points = torch.cat(reference_points_list, 1)
    reference_points = reference_points[:, :, None]
    return reference_points


def _level_start_index(spatial_shapes: torch.Tensor) -> torch.Tensor:
    return torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))


def query_sampling_layout(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference layout of the deformable interaction between SPM queries and ViT tokens.

    Returns ``(reference_points, spatial_shapes, level_start_index)`` for
    :class:`~scrnet.models.ms_deform_attn.MSDeformAttn`:

    * ``reference_points``: one (x, y) point per SPM query, laid out over the three
      query scales (strides 8/16/32) — every query starts by sampling the ViT token
      that covers the same image location;
    * ``spatial_shapes`` / ``level_start_index``: the single value level, i.e. the
      stride-16 ViT token grid.
    """
    height, width = x.shape[-2:]
    token_grid = torch.as_tensor([(height // 16, width // 16)], dtype=torch.long, device=x.device)
    reference_points = get_reference_points(
        [(height // 8, width // 8), (height // 16, width // 16), (height // 32, width // 32)], x.device
    )
    return reference_points, token_grid, _level_start_index(token_grid)


class ConvFFN(nn.Module):
    """FFN whose hidden features are mixed by a 3x3 depthwise convolution over the
    (reshaped) multi-scale token grid."""

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DWConv(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, H, W):
        # x holds the SPM queries of three strides: 16n tokens at H/8, 4n at H/16 and n at H/32.
        B, N, C = x.shape
        n = N // 21
        x1 = x[:, 0 : 16 * n, :].transpose(1, 2).view(B, C, H * 2, W * 2).contiguous()
        x2 = x[:, 16 * n : 20 * n, :].transpose(1, 2).view(B, C, H, W).contiguous()
        x3 = x[:, 20 * n :, :].transpose(1, 2).view(B, C, H // 2, W // 2).contiguous()
        x1 = self.dwconv(x1).flatten(2).transpose(1, 2)
        x2 = self.dwconv(x2).flatten(2).transpose(1, 2)
        x3 = self.dwconv(x3).flatten(2).transpose(1, 2)
        x = torch.cat([x1, x2, x3], dim=1)
        return x


class Extractor(nn.Module):
    """One deformable-interaction step: the SPM queries attend to the ViT tokens
    (MSDA), then a ConvFFN refines them; both are residual."""

    def __init__(
        self,
        dim,
        num_heads=16,
        n_points=4,
        deform_ratio=0.5,
        with_cffn=True,
        cffn_ratio=0.25,
        drop_path=0.0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        with_cp=False,
    ):
        super().__init__()
        self.query_norm = norm_layer(dim)
        self.feat_norm = norm_layer(dim)
        self.attn = MSDeformAttn(d_model=dim, n_levels=1, n_heads=num_heads, n_points=n_points, ratio=deform_ratio)
        self.with_cffn = with_cffn
        self.with_cp = with_cp
        if with_cffn:
            self.ffn = ConvFFN(in_features=dim, hidden_features=int(dim * cffn_ratio))
            self.ffn_norm = norm_layer(dim)
            self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, query, reference_points, feat, spatial_shapes, level_start_index, H, W):
        def _inner_forward(query, feat):
            attn = self.attn(
                self.query_norm(query), reference_points, self.feat_norm(feat), spatial_shapes, level_start_index, None
            )
            query = query + attn

            if self.with_cffn:
                query = query + self.drop_path(self.ffn(self.ffn_norm(query), H, W))
            return query

        if self.with_cp and query.requires_grad:
            query = cp.checkpoint(_inner_forward, query, feat, use_reentrant=False)
        else:
            query = _inner_forward(query, feat)

        return query


class InteractionBlock(nn.Module):
    """Deformable interaction between the ViT tokens of one block and the SPM queries.
    The last interaction of the encoder repeats the step three times."""

    def __init__(
        self,
        dim,
        num_heads=16,
        n_points=4,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        drop_path=0.0,
        with_cffn=True,
        cffn_ratio=0.25,
        deform_ratio=0.5,
        extra_extractors=False,
        with_cp=False,
    ):
        super().__init__()
        extractor_kwargs = dict(
            num_heads=num_heads,
            n_points=n_points,
            norm_layer=norm_layer,
            with_cffn=with_cffn,
            cffn_ratio=cffn_ratio,
            deform_ratio=deform_ratio,
            drop_path=drop_path,
            with_cp=with_cp,
        )
        self.extractor = Extractor(dim, **extractor_kwargs)
        self.extra_extractors = (
            nn.Sequential(*[Extractor(dim, **extractor_kwargs) for _ in range(2)]) if extra_extractors else None
        )

    def forward(self, x, c, reference_points, spatial_shapes, level_start_index, H_c, W_c):
        c = self.extractor(c, reference_points, x, spatial_shapes, level_start_index, H_c, W_c)
        for extractor in self.extra_extractors or ():
            c = extractor(c, reference_points, x, spatial_shapes, level_start_index, H_c, W_c)
        return c


class SpatialPriorModule(nn.Module):
    """Convolutional stem producing features at strides 4/8/16/32 from the image.
    The three deeper levels are returned as token sequences of ``embed_dim`` channels."""

    def __init__(self, inplanes=64, embed_dim=384):
        super().__init__()
        self.stem = nn.Sequential(
            *[
                nn.Conv2d(3, inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(inplanes),
                nn.ReLU(inplace=True),
                nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(inplanes),
                nn.ReLU(inplace=True),
                nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(inplanes),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            ]
        )
        self.conv2 = nn.Sequential(
            *[
                nn.Conv2d(inplanes, 2 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(2 * inplanes),
                nn.ReLU(inplace=True),
            ]
        )
        self.conv3 = nn.Sequential(
            *[
                nn.Conv2d(2 * inplanes, 4 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(4 * inplanes),
                nn.ReLU(inplace=True),
            ]
        )
        self.conv4 = nn.Sequential(
            *[
                nn.Conv2d(4 * inplanes, 4 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(4 * inplanes),
                nn.ReLU(inplace=True),
            ]
        )
        self.fc1 = nn.Conv2d(inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc2 = nn.Conv2d(2 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc3 = nn.Conv2d(4 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc4 = nn.Conv2d(4 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x):
        """Return ``(c1, c2, c3, c4)``: ``c1`` is a stride-4 feature map, ``c2/c3/c4``
        are flattened token sequences at strides 8/16/32."""
        c1 = self.stem(x)
        c2 = self.conv2(c1)
        c3 = self.conv3(c2)
        c4 = self.conv4(c3)
        c1 = self.fc1(c1)
        c2 = self.fc2(c2)
        c3 = self.fc3(c3)
        c4 = self.fc4(c4)

        bs, dim = c1.shape[:2]
        c2 = c2.view(bs, dim, -1).transpose(1, 2)  # 8s
        c3 = c3.view(bs, dim, -1).transpose(1, 2)  # 16s
        c4 = c4.view(bs, dim, -1).transpose(1, 2)  # 32s

        return c1, c2, c3, c4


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
    """

    def __init__(self, channels: int, num_stages: int = 1):
        super().__init__()
        self.channels = channels
        self.num_stages = int(num_stages)
        stages: List[nn.Module] = []
        for _ in range(self.num_stages):
            stage = nn.ModuleDict()
            # 1x1 conv expands channels 4x for the 2x2 sub-pixel grid.
            stage["shuffle_conv"] = nn.Conv2d(channels, channels * 4, kernel_size=1, bias=False)
            stage["shuffle"] = nn.PixelShuffle(2)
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
            out = stage["refine_dw"](out)
            out = stage["refine_bn"](out)
            out = stage["refine_act"](out)

        if out.shape[-2:] != tuple(target_size):
            out = F.interpolate(out, size=target_size, mode="bilinear", align_corners=False)
        return out


class GatedFusion(nn.Module):
    """Learned gated fusion of two feature maps of identical shape::

        g   = sigmoid(Conv1x1(concat(a, b)))
        out = g * a + (1 - g) * b

    The gate decides, per spatial location and per channel, how much to trust the
    semantic branch ``a`` or the high-frequency branch ``b``. Its bias starts at zero
    (``g = 0.5``), i.e. as an averaged residual combination.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.gate = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.gate.bias)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """
        Args:
            a: (B, C, H, W) — upsampled / semantic branch.
            b: (B, C, H, W) — shallow / high-frequency branch.
        """
        g = torch.sigmoid(self.gate(torch.cat([a, b], dim=1)))
        return g * a + (1.0 - g) * b


class HybridDoRAAdapter(nn.Module):
    """Frozen DINOv3 encoder with DoRA, a convolutional spatial prior and deformable interaction.

    Args:
        backbone: DINOv3 ``DinoVisionTransformer`` (pretrained weights already loaded).
        interaction_indexes: indexes of the transformer blocks that interact with the
            spatial prior and receive DoRA.
        use_spm: use the convolutional spatial prior module. When ``False``, learnable
            query tokens replace it (the ``-SPM`` ablation); the input must then be
            ``pretrain_size`` squared because the token count becomes fixed.
        use_dora: inject DoRA into the interaction blocks (the ``-DoRA`` ablation keeps
            the backbone entirely frozen).
        dora_rank / dora_alpha: DoRA rank and scaling factor.
        dora_apply_to: which linear layers of each block receive DoRA.
        pretrain_size: image size the queries are laid out for (``-SPM`` mode only).
        conv_inplane: width of the spatial prior stem.
        n_points: sampling points per attention head in the deformable attention.
        num_heads: attention heads of the deformable attention.
        drop_path_rate: stochastic depth rate of the interaction blocks.
        deform_ratio: channel ratio of the deformable-attention value projection.
        with_cffn: add a ConvFFN after every deformable interaction.
        cffn_ratio: hidden-width ratio of that ConvFFN.
        with_cp: gradient checkpointing inside the interaction blocks.

    Returns of :meth:`forward`: ``(F1, F2, F3, F4)``, one feature map per stride
    4/8/16/32, each with ``backbone.embed_dim`` channels.
    """

    def __init__(
        self,
        backbone,
        interaction_indexes: Sequence[int] = (2, 6, 15, 23),
        *,
        use_spm: bool = True,
        use_dora: bool = True,
        dora_rank: int = 16,
        dora_alpha: float = 16.0,
        dora_apply_to: Sequence[str] = ("qkv", "proj", "mlp"),
        pretrain_size: int = 512,
        conv_inplane: int = 64,
        n_points: int = 4,
        num_heads: int = 16,
        drop_path_rate: float = 0.3,
        deform_ratio: float = 0.5,
        with_cffn: bool = True,
        cffn_ratio: float = 0.25,
        with_cp: bool = True,
    ):
        super().__init__()
        self.backbone = backbone
        freeze(self.backbone)

        embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_size
        self.interaction_indexes = list(interaction_indexes)
        self.use_spm = bool(use_spm)
        self.use_dora = bool(use_dora)
        self.pretrain_size = int(pretrain_size)

        self.level_embed = nn.Parameter(torch.zeros(3, embed_dim))

        if self.use_spm:
            self.spm = SpatialPriorModule(inplanes=conv_inplane, embed_dim=embed_dim)
        else:
            # Learnable queries laid out exactly like the SPM output of a
            # ``pretrain_size`` image (strides 8/16/32).
            ps = self.pretrain_size
            self.query_c2 = nn.Parameter(torch.zeros(1, (ps // 8) ** 2, embed_dim))
            self.query_c3 = nn.Parameter(torch.zeros(1, (ps // 16) ** 2, embed_dim))
            self.query_c4 = nn.Parameter(torch.zeros(1, (ps // 32) ** 2, embed_dim))
            for query in (self.query_c2, self.query_c3, self.query_c4):
                nn.init.trunc_normal_(query, std=0.02)

        self.interactions = nn.Sequential(
            *[
                InteractionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    n_points=n_points,
                    drop_path=drop_path_rate,
                    with_cffn=with_cffn,
                    cffn_ratio=cffn_ratio,
                    deform_ratio=deform_ratio,
                    extra_extractors=(i == len(self.interaction_indexes) - 1),
                    with_cp=with_cp,
                )
                for i in range(len(self.interaction_indexes))
            ]
        )
        self.up = nn.ConvTranspose2d(embed_dim, embed_dim, 2, 2)
        self.norm1 = nn.BatchNorm2d(embed_dim)
        self.norm2 = nn.BatchNorm2d(embed_dim)
        self.norm3 = nn.BatchNorm2d(embed_dim)
        self.norm4 = nn.BatchNorm2d(embed_dim)

        # --- feature fusion (FF) ---
        # ViT features all live at stride 16: F1/F2 need learned x4 / x2 upsampling,
        # F3 is left untouched and F4 is downsampled (bilinear is fine there).
        self.up_x1 = PixelShuffleUpsample(embed_dim, num_stages=2)
        self.up_x2 = PixelShuffleUpsample(embed_dim, num_stages=1)
        self.c1_gate = GatedFusion(embed_dim)

        self.up.apply(self._init_weights)
        if self.use_spm:
            self.spm.apply(self._init_weights)
        self.interactions.apply(self._init_weights)
        self.interactions.apply(self._init_deform_weights)
        torch.nn.init.normal_(self.level_embed)

        self.dora_parameter_count = 0
        if self.use_dora:
            self.dora_parameter_count = inject_dora_into_backbone(
                self.backbone, self.interaction_indexes, dora_rank, dora_alpha, dora_apply_to
            )

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    @staticmethod
    def _init_deform_weights(m):
        if isinstance(m, MSDeformAttn):
            m._reset_parameters()

    def _add_level_embed(self, c2, c3, c4):
        c2 = c2 + self.level_embed[0]
        c3 = c3 + self.level_embed[1]
        c4 = c4 + self.level_embed[2]
        return c2, c3, c4

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bs, _, height, width = x.shape
        grid_h, grid_w = height // 16, width // 16  # stride-16 grid of the SPM / ViT tokens
        token_h, token_w = height // self.patch_size, width // self.patch_size

        # Where the SPM queries start sampling the ViT tokens.
        reference_points, spatial_shapes, level_start_index = query_sampling_layout(x)

        # --- queries: SPM features or learnable tokens ---
        if self.use_spm:
            c1, c2, c3, c4 = self.spm(x)
        else:
            if (height, width) != (self.pretrain_size, self.pretrain_size):
                raise ValueError(
                    f"Without the SPM the queries are laid out for {self.pretrain_size}x{self.pretrain_size} "
                    f"inputs, got {height}x{width}."
                )
            c1 = None
            c2 = self.query_c2.expand(bs, -1, -1)
            c3 = self.query_c3.expand(bs, -1, -1)
            c4 = self.query_c4.expand(bs, -1, -1)
        c2, c3, c4 = self._add_level_embed(c2, c3, c4)
        c = torch.cat([c2, c3, c4], dim=1)

        token_layers = self.backbone.get_intermediate_layers(
            x, n=self.interaction_indexes, return_class_token=True
        )

        outs = []
        for i, layer in enumerate(self.interactions):
            x_layer = token_layers[i][0]
            c = layer(x_layer, c, reference_points, spatial_shapes, level_start_index, grid_h, grid_w)
            outs.append(x_layer.transpose(1, 2).view(bs, -1, token_h, token_w).contiguous())
        dim = outs[0].shape[1]

        # Split & reshape the interaction output back into stride 8/16/32 maps.
        n2, n3 = c2.shape[1], c3.shape[1]
        c2 = c[:, 0:n2].transpose(1, 2).view(bs, dim, 2 * grid_h, 2 * grid_w).contiguous()
        c3 = c[:, n2 : n2 + n3].transpose(1, 2).view(bs, dim, grid_h, grid_w).contiguous()
        c4 = c[:, n2 + n3 :].transpose(1, 2).view(bs, dim, grid_h // 2, grid_w // 2).contiguous()

        # --- FF, stride 4: gate between the upsampled stride-8 prior and the high-res prior ---
        c1_up = self.up(c2)
        c1 = c1_up if c1 is None else self.c1_gate(c1_up, c1)

        # --- FF, strides 4-32: add the resampled ViT features and normalise ---
        x1, x2, x3, x4 = outs
        x1 = self.up_x1(x1, target_size=(4 * grid_h, 4 * grid_w))  # 16 -> 4
        x2 = self.up_x2(x2, target_size=(2 * grid_h, 2 * grid_w))  # 16 -> 8
        x4 = F.interpolate(x4, size=(grid_h // 2, grid_w // 2), mode="bilinear", align_corners=False)  # 16 -> 32
        c1, c2, c3, c4 = c1 + x1, c2 + x2, c3 + x3, c4 + x4

        return self.norm1(c1), self.norm2(c2), self.norm3(c3), self.norm4(c4)

    def dora_summary(self) -> Dict[str, int]:
        """Parameter counts used in the model summary."""
        dora = count_dora_parameters(self.backbone)
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"backbone_dora": dora, "trainable": trainable}
