# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
"""DINOv3 ViT builders and local weight loading.

The architecture hyper-parameters replicate the ``dinov3_vit{small,base,large}16``
factories of the DINOv3 release (ViT with rotary position embeddings, four
storage tokens and a masked key bias). Weights are always read from a local file;
nothing is downloaded from the network.
"""

from __future__ import annotations

import os
from typing import Dict

import torch
from torch import nn

from .models.vision_transformer import DinoVisionTransformer

# Shared by every /16 ViT of the DINOv3 release.
_ARCH = dict(
    img_size=224,
    patch_size=16,
    in_chans=3,
    pos_embed_rope_base=100,
    pos_embed_rope_normalize_coords="separate",
    pos_embed_rope_rescale_coords=2,
    pos_embed_rope_dtype="fp32",
    qkv_bias=True,
    drop_path_rate=0.0,
    layerscale_init=1.0e-05,
    norm_layer="layernormbf16",
    ffn_layer="mlp",
    ffn_bias=True,
    proj_bias=True,
    n_storage_tokens=4,
    mask_k_bias=True,
)

VIT_CONFIGS: Dict[str, Dict[str, float]] = {
    "vits16": dict(embed_dim=384, depth=12, num_heads=6, ffn_ratio=4),
    "vitb16": dict(embed_dim=768, depth=12, num_heads=12, ffn_ratio=4),
    "vitl16": dict(embed_dim=1024, depth=24, num_heads=16, ffn_ratio=4),
}


def build_vit(name: str) -> DinoVisionTransformer:
    """Build a randomly initialised DINOv3 ViT (``vits16`` / ``vitb16`` / ``vitl16``)."""
    if name not in VIT_CONFIGS:
        raise ValueError(f"Unknown DINOv3 backbone {name!r}; expected one of {sorted(VIT_CONFIGS)}")
    return DinoVisionTransformer(**_ARCH, **VIT_CONFIGS[name])


def _read_state_dict(path: str) -> Dict[str, torch.Tensor]:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(path, device="cpu")
    return torch.load(path, map_location="cpu", weights_only=True)


def load_pretrained_vit(name: str, weights_path: str) -> DinoVisionTransformer:
    """Build a DINOv3 ViT and load a local checkpoint (``.pth`` or ``.safetensors``).

    Every model tensor must be present in the file. Extra tensors in the file are
    tolerated (the release checkpoints may carry training-only heads).
    """
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"DINOv3 weights not found: {weights_path}. Pass the local path of the DINOv3 "
            f"checkpoint for the {name} backbone (see README)."
        )
    model = build_vit(name)
    state_dict = _read_state_dict(weights_path)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        raise RuntimeError(
            f"DINOv3 checkpoint {weights_path} is missing {len(missing)} tensors of the "
            f"{name} backbone (first: {missing[:3]}). Is it the right model size?"
        )
    if unexpected:
        print(f"DINOv3 {name}: ignored {len(unexpected)} unused tensors of {os.path.basename(weights_path)}")
    return model


def freeze(module: nn.Module) -> None:
    """Disable gradients for every parameter of ``module``."""
    for parameter in module.parameters():
        parameter.requires_grad_(False)
