# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
"""Minimal vendored subset of Meta's DINOv3: the vision transformer backbone only.

Only the pieces SCR-Net needs are kept (ViT layers, RoPE, weight loading). The
self-supervised training, evaluation, FSDP and hub-download code of the upstream
release is intentionally left out.
"""

from .backbones import VIT_CONFIGS, build_vit, load_pretrained_vit
from .models.vision_transformer import DinoVisionTransformer

__all__ = ["DinoVisionTransformer", "VIT_CONFIGS", "build_vit", "load_pretrained_vit"]
