# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
#
# The spatial prior module, the interaction blocks and the deformable-attention
# exchange follow the ViT-Adapter design (Chen et al., 2023) as implemented in
# the DINOv3 segmentation models (see NOTICE).
"""Frozen DINOv3 encoder with a road-aware hybrid adapter (stage 1 of SCR-Net).

Two streams are coupled here:

* a frozen, satellite-pretrained DINOv3 ViT whose interaction blocks receive
  DoRA (parameter-space adaptation, see :mod:`scrnet.models.dora`);
* a convolutional **spatial prior module** (SPM) whose features at strides
  8/16/32 query the ViT tokens through multi-scale deformable attention. Its
  stride-2 stem additionally provides a high-resolution skip for thin roads.

The encoder returns a pyramid at the native strides ``{H/4, H/8, H/16, H/32}``
with ``embed_dim`` channels per level, plus the optional ``H/2`` stem feature.
Mixed precision is controlled by the caller: nothing in this module switches
autocast on. The deformable attention uses the compiled CUDA extension when it
is importable and an equivalent pure-PyTorch implementation otherwise.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

from ..config import BackboneConfig
from ..dinov3.backbones import build_vit
from .blocks import GatedFusion, PixelShuffleUpsample
from .dora import inject_dora_into_backbone
from .ms_deform_attn import MSDA, MSDeformAttn
from .neck import DirectionalRoadDW


class _TinyTestViTBlock(nn.Module):
    """Minimal ViT block for fast smoke tests on CPU."""

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(dim, dim * 3)
        self.attn.proj = nn.Linear(dim, dim)
        self.num_heads = num_heads
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(dim, dim * 2)
        self.mlp.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.num_heads
        qkv = self.attn.qkv(self.norm1(x)).reshape(b, n, 3, h, c // h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, n, c)
        x = x + self.attn.proj(attn)
        y = self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))
        return x + y


class TinyTestBackbone(nn.Module):
    """Lightweight ViT with the DINOv3 interface, for CPU smoke tests without the ViT-L weights."""

    def __init__(self, embed_dim: int = 64, depth: int = 8, patch_size: int = 16, num_heads: int = 4):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.blocks = nn.ModuleList([_TinyTestViTBlock(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

    def get_intermediate_layers(
        self, x: torch.Tensor, n: List[int], return_class_token: bool = True
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        b = x.shape[0]
        tok = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(b, -1, -1)
        seq = torch.cat([cls, tok], dim=1)
        target = set(n)
        out = {}
        for i, blk in enumerate(self.blocks):
            seq = blk(seq)
            if i in target:
                normed = self.norm(seq)
                out[i] = (normed[:, 1:, :], normed[:, 0, :])
        return [out[i] for i in n]


def default_interaction_indexes(depth: int) -> List[int]:
    """Uniformly spaced 4-stage interaction block indexes."""
    if depth == 24:
        return [5, 11, 17, 23]
    if depth == 12:
        return [2, 5, 8, 11]
    if depth == 40:
        return [9, 19, 29, 39]
    step = max(1, depth // 4)
    idxs = [min(depth - 1, (k + 1) * step - 1) for k in range(4)]
    idxs[-1] = depth - 1
    return idxs


# Config name -> DINOv3 ViT of scrnet/dinov3/backbones.py
_DINOV3_VITS = {
    "dinov3_vits16": "vits16",
    "dinov3_vitb16": "vitb16",
    "dinov3_vitl16": "vitl16",
}


def load_dinov3_backbone(
    name: str,
    pretrained_path: Optional[str] = None,
    allow_random_init: bool = False,
) -> nn.Module:
    """Build a DINOv3 ViT and initialise it from a local release checkpoint.

    Weights are never downloaded: ``pretrained_path`` is read from disk when it
    exists, and a randomly initialised backbone is returned only when
    ``allow_random_init`` is set.
    """
    if name == "tiny_test":
        return TinyTestBackbone(embed_dim=64, depth=8, patch_size=16, num_heads=4)
    if name not in _DINOV3_VITS:
        raise ValueError(f"Unknown backbone {name!r}. Supported: {sorted(_DINOV3_VITS) + ['tiny_test']}")

    model = build_vit(_DINOV3_VITS[name])
    model.init_weights()

    if pretrained_path and os.path.exists(pretrained_path):
        if pretrained_path.endswith(".safetensors"):
            from safetensors.torch import load_file
            state_dict = load_file(pretrained_path, device="cpu")
        else:
            ckpt = torch.load(pretrained_path, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt))
            else:
                state_dict = ckpt
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if len(missing) > 0:
            print(f"[Backbone] Loaded {pretrained_path} (missing={len(missing)}, unexpected={len(unexpected)})")
    elif not allow_random_init:
        raise FileNotFoundError(
            f"Pretrained DINOv3 weights not found at {pretrained_path!r}. "
            "Provide a valid `pretrained_path` or set `allow_random_init: true`."
        )
    return model


def _drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    rand = x.new_empty(shape).bernoulli_(keep_prob)
    return x * rand.div_(keep_prob)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _drop_path(x, self.drop_prob, self.training)


def _get_reference_points(spatial_shapes: List[Tuple[int, int]], device: torch.device) -> torch.Tensor:
    ref_list = []
    for h_, w_ in spatial_shapes:
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, h_ - 0.5, h_, dtype=torch.float32, device=device),
            torch.linspace(0.5, w_ - 0.5, w_, dtype=torch.float32, device=device),
            indexing="ij",
        )
        ref_y = ref_y.reshape(-1)[None] / h_
        ref_x = ref_x.reshape(-1)[None] / w_
        ref_list.append(torch.stack((ref_x, ref_y), dim=-1))
    return torch.cat(ref_list, dim=1)[:, :, None]


def _build_deform_inputs(x: torch.Tensor, patch_size: int):
    _, _, h, w = x.shape
    spatial_shapes_vit = torch.as_tensor(
        [(h // patch_size, w // patch_size)], dtype=torch.long, device=x.device
    )
    level_start_vit = spatial_shapes_vit.new_zeros((1,))
    ref_pts_spm = _get_reference_points([(h // 8, w // 8), (h // 16, w // 16), (h // 32, w // 32)], x.device)
    return ref_pts_spm, spatial_shapes_vit, level_start_vit


class _MultiScaleDWConv(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x: torch.Tensor, h_c: int, w_c: int) -> torch.Tensor:
        b, _, c = x.shape
        n1 = (h_c * 2) * (w_c * 2)
        n2 = h_c * w_c
        x1 = x[:, :n1, :].transpose(1, 2).reshape(b, c, h_c * 2, w_c * 2)
        x2 = x[:, n1 : n1 + n2, :].transpose(1, 2).reshape(b, c, h_c, w_c)
        x3 = x[:, n1 + n2 :, :].transpose(1, 2).reshape(b, c, h_c // 2, w_c // 2)
        x1 = self.dwconv(x1).flatten(2).transpose(1, 2)
        x2 = self.dwconv(x2).flatten(2).transpose(1, 2)
        x3 = self.dwconv(x3).flatten(2).transpose(1, 2)
        return torch.cat([x1, x2, x3], dim=1)


class _ConvFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.dw = _MultiScaleDWConv(hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, h_c: int, w_c: int) -> torch.Tensor:
        x = self.drop(self.act(self.dw(self.fc1(x), h_c, w_c)))
        return self.drop(self.fc2(x))


class _Extractor(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        n_points: int = 4,
        deform_ratio: float = 0.5,
        with_cffn: bool = True,
        cffn_ratio: float = 0.25,
        drop_path: float = 0.0,
        with_cp: bool = False,
    ):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim, eps=1e-6)
        self.feat_norm = nn.LayerNorm(dim, eps=1e-6)
        self.attn = MSDeformAttn(
            d_model=dim, n_levels=1, n_heads=num_heads, n_points=n_points, ratio=deform_ratio
        )
        self.with_cffn = with_cffn
        self.with_cp = with_cp
        if with_cffn:
            self.ffn_norm = nn.LayerNorm(dim, eps=1e-6)
            self.ffn = _ConvFFN(dim, max(32, int(dim * cffn_ratio)))
            self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        query: torch.Tensor,
        ref_pts: torch.Tensor,
        feat: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        h_c: int,
        w_c: int,
    ) -> torch.Tensor:
        def _inner(q: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
            q = q + self.attn(
                self.query_norm(q), ref_pts, self.feat_norm(f), spatial_shapes, level_start_index, None
            )
            if self.with_cffn:
                q = q + self.drop_path(self.ffn(self.ffn_norm(q), h_c, w_c))
            return q

        if self.with_cp and self.training and query.requires_grad:
            return cp.checkpoint(_inner, query, feat, use_reentrant=False)
        return _inner(query, feat)


class _InteractionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        n_points: int = 4,
        deform_ratio: float = 0.5,
        with_cffn: bool = True,
        cffn_ratio: float = 0.25,
        drop_path: float = 0.0,
        extra_extractor: bool = False,
        with_cp: bool = False,
    ):
        super().__init__()
        self.extractor = _Extractor(
            dim=dim,
            num_heads=num_heads,
            n_points=n_points,
            deform_ratio=deform_ratio,
            with_cffn=with_cffn,
            cffn_ratio=cffn_ratio,
            drop_path=drop_path,
            with_cp=with_cp,
        )
        self.extra_extractors = (
            nn.ModuleList(
                [
                    _Extractor(
                        dim=dim,
                        num_heads=num_heads,
                        n_points=n_points,
                        deform_ratio=deform_ratio,
                        with_cffn=with_cffn,
                        cffn_ratio=cffn_ratio,
                        drop_path=drop_path,
                        with_cp=with_cp,
                    )
                    for _ in range(2)
                ]
            )
            if extra_extractor
            else None
        )

    def forward(self, x, c, ref_pts, spatial_shapes, level_start_index, h_c, w_c):
        c = self.extractor(c, ref_pts, x, spatial_shapes, level_start_index, h_c, w_c)
        if self.extra_extractors is not None:
            for ext in self.extra_extractors:
                c = ext(c, ref_pts, x, spatial_shapes, level_start_index, h_c, w_c)
        return c


class SpatialPriorModuleV2(nn.Module):
    """Road-aware spatial prior module: a convolutional stem at strides 2/4/8/16/32.

    With ``road_aware``, the stride-4 stage is a strided convolution followed by
    a directional depthwise block instead of a plain max-pooling, which keeps
    the elongated road structures of the shallow features.

    Returns, in this order:
      - h2_feat: (B, inplanes, H/2, W/2) high-resolution shallow edges for the decoder head
      - c1: (B, embed_dim, H/4, W/4)
      - c2, c3, c4: flattened multi-scale queries at H/8, H/16, H/32
    """

    def __init__(self, inplanes: int = 64, embed_dim: int = 1024, road_aware: bool = True):
        super().__init__()
        self.road_aware = bool(road_aware)
        self.inplanes = inplanes

        # Stage H/2 (preserves 2-4px rural road edges before H/4 downsampling)
        self.stem_h2 = nn.Sequential(
            nn.Conv2d(3, inplanes, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(inplanes),
            nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(inplanes),
            nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(inplanes),
            nn.ReLU(inplace=True),
        )

        # Stage H/2 -> H/4
        if self.road_aware:
            self.down_h4 = nn.Sequential(
                nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(inplanes),
                nn.ReLU(inplace=True),
            )
            self.c1_directional = DirectionalRoadDW(inplanes, norm="bn", bias=False)
        else:
            self.down_h4 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            self.c1_directional = None

        self.conv2 = nn.Sequential(
            nn.Conv2d(inplanes, 2 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(2 * inplanes),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(2 * inplanes, 4 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(4 * inplanes),
            nn.ReLU(inplace=True),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(4 * inplanes, 4 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(4 * inplanes),
            nn.ReLU(inplace=True),
        )

        self.fc1 = nn.Conv2d(inplanes, embed_dim, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(2 * inplanes, embed_dim, kernel_size=1, bias=True)
        self.fc3 = nn.Conv2d(4 * inplanes, embed_dim, kernel_size=1, bias=True)
        self.fc4 = nn.Conv2d(4 * inplanes, embed_dim, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor):
        h2_feat = self.stem_h2(x)
        c1 = self.down_h4(h2_feat)
        if self.c1_directional is not None:
            c1 = self.c1_directional(c1)

        c2 = self.conv2(c1)
        c3 = self.conv3(c2)
        c4 = self.conv4(c3)

        c1_proj = self.fc1(c1)
        c2_tok = self.fc2(c2).flatten(2).transpose(1, 2)
        c3_tok = self.fc3(c3).flatten(2).transpose(1, 2)
        c4_tok = self.fc4(c4).flatten(2).transpose(1, 2)
        return h2_feat, c1_proj, c2_tok, c3_tok, c4_tok


class DINOv3HybridAdapterV2(nn.Module):
    """Frozen DINOv3 ViT with DoRA, a road-aware spatial prior and deformable interaction.

    Args:
        cfg: encoder settings (``BackboneConfig``): backbone name and weights, the
            interaction blocks, the spatial prior module, DoRA and the optional
            gradient checkpointing.

    :meth:`forward` returns a dict with the keys
      - "pyramid": ``[f1 (H/4), f2 (H/8), f3 (H/16), f4 (H/32)]``, each (B, embed_dim, H_i, W_i)
      - "h2_feat": optional (B, conv_inplane, H/2, W/2) high-resolution stem skip
    """

    def __init__(self, cfg: BackboneConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = load_dinov3_backbone(
            name=cfg.name,
            pretrained_path=cfg.pretrained_path,
            allow_random_init=cfg.allow_random_init,
        )
        self.backbone.requires_grad_(False)

        self.embed_dim = int(self.backbone.embed_dim)
        self.patch_size = int(self.backbone.patch_size)
        depth = len(self.backbone.blocks)
        self.interaction_indexes = (
            list(cfg.interaction_indexes)
            if cfg.interaction_indexes is not None
            else default_interaction_indexes(depth)
        )
        # First block whose output feeds the adapter. Blocks before it are frozen
        # and have no grad-bearing descendant, so autograd prunes them anyway.
        self._vit_ckpt_start = min(self.interaction_indexes) if self.interaction_indexes else 0

        # The head count has to divide embed_dim (e.g. tiny_test has embed_dim=64)
        deform_heads = cfg.deform_num_heads
        while deform_heads > 1 and self.embed_dim % deform_heads != 0:
            deform_heads //= 2
        self.deform_num_heads = deform_heads

        # DoRA on the linear layers of the interaction blocks
        self.dora_param_count = 0
        if cfg.use_dora:
            self.dora_param_count = inject_dora_into_backbone(
                backbone=self.backbone,
                target_blocks=self.interaction_indexes,
                rank=cfg.dora_rank,
                alpha=cfg.dora_alpha,
                apply_to=cfg.dora_apply_to,
                dropout=cfg.dora_dropout,
                low_rank_forward=cfg.dora_low_rank_forward,
                persistent_frozen=cfg.dora_persistent_frozen,
            )

        self.level_embed = nn.Parameter(torch.zeros(3, self.embed_dim))
        nn.init.normal_(self.level_embed, std=0.02)

        self.use_spm = bool(cfg.use_spm)
        self.export_h2_skip = bool(cfg.export_h2_skip) and self.use_spm
        if self.use_spm:
            self.spm = SpatialPriorModuleV2(
                inplanes=cfg.conv_inplane,
                embed_dim=self.embed_dim,
                road_aware=cfg.road_aware_spm,
            )
        else:
            ps = cfg.pretrain_size
            self.learnable_c2 = nn.Parameter(torch.zeros(1, (ps // 8) ** 2, self.embed_dim))
            self.learnable_c3 = nn.Parameter(torch.zeros(1, (ps // 16) ** 2, self.embed_dim))
            self.learnable_c4 = nn.Parameter(torch.zeros(1, (ps // 32) ** 2, self.embed_dim))
            nn.init.trunc_normal_(self.learnable_c2, std=0.02)
            nn.init.trunc_normal_(self.learnable_c3, std=0.02)
            nn.init.trunc_normal_(self.learnable_c4, std=0.02)

        self.interactions = nn.ModuleList(
            [
                _InteractionBlock(
                    dim=self.embed_dim,
                    num_heads=self.deform_num_heads,
                    n_points=cfg.deform_n_points,
                    deform_ratio=cfg.deform_ratio,
                    with_cffn=cfg.with_cffn,
                    cffn_ratio=cfg.cffn_ratio,
                    drop_path=cfg.drop_path_rate,
                    extra_extractor=(i == len(self.interaction_indexes) - 1) and cfg.use_extra_extractor,
                    with_cp=cfg.with_cp,
                )
                for i in range(len(self.interaction_indexes))
            ]
        )

        self.up_c2_to_c1 = nn.ConvTranspose2d(self.embed_dim, self.embed_dim, kernel_size=2, stride=2)
        self.use_gated_fusion = bool(cfg.use_gated_fusion)
        if self.use_gated_fusion and self.use_spm:
            self.c1_gate = GatedFusion(self.embed_dim, reduction=0)
        else:
            self.c1_gate = None

        self.use_learnable_upsample = bool(cfg.use_learnable_upsample)
        if self.use_learnable_upsample:
            self.up_x1 = PixelShuffleUpsample(self.embed_dim, num_stages=2, refine=True)
            self.up_x2 = PixelShuffleUpsample(self.embed_dim, num_stages=1, refine=True)

        self.norm1 = nn.BatchNorm2d(self.embed_dim)
        self.norm2 = nn.BatchNorm2d(self.embed_dim)
        self.norm3 = nn.BatchNorm2d(self.embed_dim)
        self.norm4 = nn.BatchNorm2d(self.embed_dim)

        self._init_adapter_weights()
        if MSDA is not None:
            print("[SCR-Net] deformable attention: compiled CUDA extension")
        else:
            print(
                "[SCR-Net] deformable attention: pure-PyTorch fallback "
                "(trainable, but slower on GPU; build scrnet/models/ops for the compiled operator)"
            )

    def _init_adapter_weights(self) -> None:
        for name, m in self.named_modules():
            if name.startswith("backbone"):
                continue
            if isinstance(m, MSDeformAttn):
                m._reset_parameters()
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _resize_query_tokens(tok: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
        b, n, c = tok.shape
        src = int(round(math.sqrt(n)))
        if src * src == n and (src != target_h or src != target_w):
            feat = tok.transpose(1, 2).reshape(b, c, src, src)
            feat = F.interpolate(feat, size=(target_h, target_w), mode="bilinear", align_corners=False)
            return feat.flatten(2).transpose(1, 2)
        return tok

    def _get_vit_intermediate_layers(self, x: torch.Tensor):
        """Mirror ``backbone.get_intermediate_layers`` with optional ViT checkpointing.

        Replicates the upstream normalization and token slicing exactly:
          * RoPE is recomputed per block (upstream DINOv3 samples the coordinate
            rescale augmentation in every call while training; hoisting it would
            change behavior).
          * outputs are ``(patch_tokens, cls_token)`` with
            ``n_storage_tokens`` register tokens stripped.
        """
        bb = self.backbone
        x, (H, W) = bb.prepare_tokens_with_masks(x)
        take = set(self.interaction_indexes)
        use_ckpt = (
            bool(getattr(self.cfg, "vit_grad_checkpoint", False))
            and self.training
            and torch.is_grad_enabled()
        )
        raw: List[torch.Tensor] = []
        for i, blk in enumerate(bb.blocks):
            # Preserve upstream per-block random RoPE rescale (training only).
            rope = bb.rope_embed(H=H, W=W) if bb.rope_embed is not None else None
            if use_ckpt and i >= self._vit_ckpt_start:
                x = cp.checkpoint(blk, x, rope, use_reentrant=False)
            else:
                x = blk(x, rope)
            if i in take:
                raw.append(x)

        outputs: List[torch.Tensor] = []
        for out in raw:
            if bb.untie_cls_and_patch_norms:
                cls_reg = bb.cls_norm(out[:, : bb.n_storage_tokens + 1])
                patch = bb.norm(out[:, bb.n_storage_tokens + 1 :])
                outputs.append(torch.cat((cls_reg, patch), dim=1))
            else:
                outputs.append(bb.norm(out))
        return [(o[:, bb.n_storage_tokens + 1 :], o[:, 0]) for o in outputs]

    def forward(self, x: torch.Tensor) -> Dict[str, object]:
        bs, _, h, w = x.shape
        if h % 32 != 0 or w % 32 != 0:
            raise ValueError(f"Input spatial dimensions must be multiples of 32, got ({h}, {w})")

        h_c, w_c = h // 16, w // 16
        h_toks, w_toks = h // self.patch_size, w // self.patch_size
        ref_pts, spatial_shapes, level_start_index = _build_deform_inputs(x, self.patch_size)

        if self.use_spm:
            h2_feat, c1, c2, c3, c4 = self.spm(x)
        else:
            h2_feat, c1 = None, None
            c2 = self._resize_query_tokens(self.learnable_c2.expand(bs, -1, -1), h_c * 2, w_c * 2)
            c3 = self._resize_query_tokens(self.learnable_c3.expand(bs, -1, -1), h_c, w_c)
            c4 = self._resize_query_tokens(self.learnable_c4.expand(bs, -1, -1), h_c // 2, w_c // 2)

        c2 = c2 + self.level_embed[0]
        c3 = c3 + self.level_embed[1]
        c4 = c4 + self.level_embed[2]
        n_c2, n_c3 = c2.size(1), c3.size(1)
        c = torch.cat([c2, c3, c4], dim=1)

        # Gradients flow through the ViT only when DoRA is active; without it the
        # backbone runs under no_grad. The checkpointed loop replaces the upstream
        # helper only when ViT gradient checkpointing is enabled.
        use_ckpt_loop = (
            bool(getattr(self.cfg, "vit_grad_checkpoint", False))
            and self.training
            and torch.is_grad_enabled()
        )
        if self.cfg.use_dora:
            if use_ckpt_loop:
                all_layers = self._get_vit_intermediate_layers(x)
            else:
                all_layers = self.backbone.get_intermediate_layers(
                    x, n=self.interaction_indexes, return_class_token=True
                )
        else:
            with torch.no_grad():
                all_layers = self.backbone.get_intermediate_layers(
                    x, n=self.interaction_indexes, return_class_token=True
                )

        ckpt_interactions = (
            bool(getattr(self.cfg, "vit_grad_checkpoint", False))
            and self.training
            and torch.is_grad_enabled()
        )
        outs: List[torch.Tensor] = []
        for i, block in enumerate(self.interactions):
            x_layer, _ = all_layers[i]
            if ckpt_interactions:
                c = cp.checkpoint(
                    block, x_layer, c, ref_pts, spatial_shapes, level_start_index, h_c, w_c,
                    use_reentrant=False,
                )
            else:
                c = block(x_layer, c, ref_pts, spatial_shapes, level_start_index, h_c, w_c)
            outs.append(
                x_layer.transpose(1, 2).reshape(bs, self.embed_dim, h_toks, w_toks).contiguous()
            )

        c2_map = c[:, :n_c2, :].transpose(1, 2).reshape(bs, self.embed_dim, h_c * 2, w_c * 2).contiguous()
        c3_map = c[:, n_c2 : n_c2 + n_c3, :].transpose(1, 2).reshape(bs, self.embed_dim, h_c, w_c).contiguous()
        c4_map = c[:, n_c2 + n_c3 :, :].transpose(1, 2).reshape(bs, self.embed_dim, h_c // 2, w_c // 2).contiguous()

        c1_up = self.up_c2_to_c1(c2_map)
        if c1 is None:
            c1_map = c1_up
        elif self.c1_gate is not None:
            c1_map = self.c1_gate(c1_up, c1)
        else:
            c1_map = c1_up + c1

        # Fuse multi-depth ViT features into the 4 pyramid scales
        x1, x2, x3, x4 = outs
        if self.use_learnable_upsample:
            x1 = self.up_x1(x1, target_size=(h_c * 4, w_c * 4))
            x2 = self.up_x2(x2, target_size=(h_c * 2, w_c * 2))
            if x3.shape[-2:] != (h_c, w_c):
                x3 = F.interpolate(x3, size=(h_c, w_c), mode="bilinear", align_corners=False)
            x4 = F.interpolate(x4, size=(h_c // 2, w_c // 2), mode="bilinear", align_corners=False)
        else:
            x1 = F.interpolate(x1, size=(h_c * 4, w_c * 4), mode="bilinear", align_corners=False)
            x2 = F.interpolate(x2, size=(h_c * 2, w_c * 2), mode="bilinear", align_corners=False)
            if x3.shape[-2:] != (h_c, w_c):
                x3 = F.interpolate(x3, size=(h_c, w_c), mode="bilinear", align_corners=False)
            x4 = F.interpolate(x4, size=(h_c // 2, w_c // 2), mode="bilinear", align_corners=False)

        f1 = self.norm1(c1_map + x1)
        f2 = self.norm2(c2_map + x2)
        f3 = self.norm3(c3_map + x3)
        f4 = self.norm4(c4_map + x4)

        return {
            "pyramid": [f1, f2, f3, f4],  # Native scales: H/4, H/8, H/16, H/32
            "h2_feat": h2_feat if self.export_h2_skip else None,
        }
