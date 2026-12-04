# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# DoRA (Weight-Decomposed Low-Rank Adaptation) layer implementation
# based on https://arxiv.org/abs/2402.09353
"""DoRA: weight-decomposed low-rank adaptation of linear layers.

Liu et al., 2024 (arXiv:2402.09353). The frozen weight ``W`` is split into a
direction and a per-output-channel magnitude. Only the low-rank factors of the
direction update and the magnitudes are trained:

    V  = W + (alpha / r) * B @ A
    W' = diag(m) * V / ||V||_row
    y  = W' x + b

``DoRALinear.forward`` evaluates this without materialising ``B @ A``:

    y = (m / ||V||_row) * (W x + (alpha / r) B A x) + b
"""

from __future__ import annotations

import math
from typing import Iterable, Iterator, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

DORA_PARAMETER_NAMES = ("lora_A", "lora_B", "magnitude")


class DoRALinear(nn.Module):
    """``nn.Linear`` whose frozen weight is adapted in the DoRA way."""

    def __init__(self, in_features: int, out_features: int, rank: int = 16, alpha: float = 16.0, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # The pretrained weight/bias stay frozen. They are buffers rather than
        # parameters so no optimizer ever sees them, and non-persistent so they
        # are never written to a checkpoint: they are restored from the DINOv3
        # release weights every time the model is built.
        self.register_buffer("weight", torch.empty((out_features, in_features)), persistent=False)
        if bias:
            self.register_buffer("bias", torch.empty(out_features), persistent=False)
        else:
            self.bias = None

        self.magnitude = nn.Parameter(torch.ones(out_features))
        self.lora_A = nn.Parameter(torch.empty((rank, in_features)))
        self.lora_B = nn.Parameter(torch.zeros((out_features, rank)))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @classmethod
    def from_linear(cls, linear: nn.Linear, rank: int, alpha: float) -> "DoRALinear":
        """Convert ``linear`` in place of its values: frozen weight/bias are copied and
        each magnitude starts at the norm of its weight row, so the layer starts as
        an exact re-parameterisation of the pretrained linear map."""
        layer = cls(linear.in_features, linear.out_features, rank, alpha, bias=linear.bias is not None)
        with torch.no_grad():
            layer.weight.copy_(linear.weight)
            if linear.bias is not None:
                layer.bias.copy_(linear.bias)
            layer.magnitude.copy_(linear.weight.norm(p=2, dim=1))
        return layer.to(linear.weight.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, None)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B)

        # Row norm of V = W + s * BA in float32; each term only needs rank-wide
        # intermediates.   ||V||^2 = ||W||^2 + 2 s <W, BA> + s^2 ||BA||^2
        w, a, b = self.weight.float(), self.lora_A.float(), self.lora_B.float()
        s = float(self.scaling)
        norm_sq = (w * w).sum(-1)
        norm_sq = norm_sq + 2.0 * s * ((w @ a.T) * b).sum(-1)
        norm_sq = norm_sq + (s * s) * ((b @ (a @ a.T)) * b).sum(-1)
        merged_norm = norm_sq.clamp(min=1e-12).sqrt()

        ratio = (self.magnitude.float() / merged_norm).to(base_out.dtype)
        out = ratio.view(1, 1, -1) * (base_out + self.scaling * lora_out)
        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, bias={self.bias is not None}"
        )


def dora_parameters(module: nn.Module) -> Iterator[Tuple[str, nn.Parameter]]:
    """Yield ``(name, parameter)`` for every trainable DoRA tensor inside ``module``."""
    for name, parameter in module.named_parameters():
        if name.rsplit(".", 1)[-1] in DORA_PARAMETER_NAMES:
            yield name, parameter


def count_dora_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for _, parameter in dora_parameters(module))


def _convert(linear: nn.Linear, rank: int, alpha: float) -> DoRALinear:
    return DoRALinear.from_linear(linear, rank, alpha)


def inject_dora(block: nn.Module, rank: int = 16, alpha: float = 16.0, apply_to: Sequence[str] = ("qkv", "proj", "mlp")) -> None:
    """Replace the requested ``nn.Linear`` layers of a DINOv3 transformer block by ``DoRALinear``.

    ``apply_to`` may contain ``"qkv"``, ``"proj"`` (attention), ``"fc1"``, ``"fc2"``
    and/or ``"mlp"`` (shortcut for both MLP layers).
    """
    targets = set(apply_to)
    attention = (("qkv", "qkv"), ("proj", "proj"))
    mlp = (("fc1", "fc1"), ("fc2", "fc2"))
    if "mlp" in targets:
        targets.update(("fc1", "fc2"))

    for layer_name, key in attention:
        layer = getattr(block.attn, layer_name)
        if key in targets and isinstance(layer, nn.Linear):
            setattr(block.attn, layer_name, _convert(layer, rank, alpha))
    for layer_name, key in mlp:
        layer = getattr(block.mlp, layer_name)
        if key in targets and isinstance(layer, nn.Linear):
            setattr(block.mlp, layer_name, _convert(layer, rank, alpha))


def inject_dora_into_backbone(
    backbone: nn.Module,
    block_indexes: Iterable[int],
    rank: int = 16,
    alpha: float = 16.0,
    apply_to: Sequence[str] = ("qkv", "proj", "mlp"),
) -> int:
    """Inject DoRA into the given transformer blocks and make the DoRA tensors the
    only trainable parameters of ``backbone``. Returns the number of DoRA parameters."""
    blocks = backbone.blocks
    for index in block_indexes:
        if not 0 <= index < len(blocks):
            raise IndexError(f"DoRA block index {index} is outside the backbone (0..{len(blocks) - 1})")
        inject_dora(blocks[index], rank, alpha, apply_to)

    for _, parameter in backbone.named_parameters():
        parameter.requires_grad_(False)
    for _, parameter in dora_parameters(backbone):
        parameter.requires_grad_(True)
    return count_dora_parameters(backbone)
