# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# DoRA (Weight-Decomposed Low-Rank Adaptation) layer implementation
# based on https://arxiv.org/abs/2402.09353
"""DoRA: weight-decomposed low-rank adaptation of linear layers.

Liu et al., 2024 (arXiv:2402.09353). The frozen weight ``W`` is split into a
direction and a per-output-channel magnitude; only the low-rank factors of the
direction update and the magnitudes are trained:

    V  = W + (alpha / r) * B @ A
    W' = diag(m) * V / ||V||_row
    y  = W' x + b

``DoRALinear.forward`` evaluates this without materialising ``B @ A``:

    y = (m / ||V||_row) * (W x + (alpha / r) B A x) + b

Dropout is applied to the input of the low-rank branch, and the row norms are
evaluated in FP32 so that they stay accurate under bf16 autocast. With
``persistent_frozen`` (the default) the frozen weight and bias are stored as
persistent buffers, which keeps a checkpoint self-contained: a model can be
rebuilt from it without the original DINOv3 weights.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoRALinear(nn.Module):
    """Exact DoRA replacement for nn.Linear with low-rank forward path."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.05,
        bias: bool = True,
        use_dora: bool = True,
        low_rank_forward: bool = True,
        persistent_frozen: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        self.use_dora = bool(use_dora)
        self.low_rank_forward = bool(low_rank_forward)
        self.persistent_frozen = bool(persistent_frozen)
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

        self.register_buffer(
            "weight",
            torch.empty((out_features, in_features)),
            persistent=self.persistent_frozen,
        )
        if bias:
            self.register_buffer(
                "bias",
                torch.empty(out_features),
                persistent=self.persistent_frozen,
            )
        else:
            self.bias = None

        self.lora_A = nn.Parameter(torch.empty((rank, in_features)))
        self.lora_B = nn.Parameter(torch.zeros((out_features, rank)))
        if self.use_dora:
            self.magnitude = nn.Parameter(torch.ones(out_features))
        else:
            self.register_parameter("magnitude", None)

        self._cached_w_norm_sq: Optional[torch.Tensor] = None
        self.reset_parameters()

    def _load_from_state_dict(self, *args, **kwargs) -> None:
        self._cached_w_norm_sq = None
        super()._load_from_state_dict(*args, **kwargs)

    def reset_parameters(self) -> None:
        self._cached_w_norm_sq = None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        if self.use_dora:
            with torch.no_grad():
                self.magnitude.copy_(self.weight.float().norm(p=2, dim=1))

    def _compute_row_norm_fp32(self, matmul_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Exact ||W + s*BA||_row in FP32 without materializing B @ A or re-casting frozen W."""
        if self._cached_w_norm_sq is None or self._cached_w_norm_sq.device != self.weight.device:
            with torch.no_grad():
                self._cached_w_norm_sq = (self.weight.float() ** 2).sum(dim=-1)
        w_norm_sq = self._cached_w_norm_sq

        # Compute W @ A.T via fast Tensor Core GEMM in native weight/autocast dtype, then cast tiny (out, rank) to FP32
        a_proj = self.lora_A if matmul_dtype is None else self.lora_A.to(matmul_dtype)
        w_mat = self.weight if matmul_dtype is None else self.weight.to(matmul_dtype)
        w_at = F.linear(a_proj, w_mat).T.float()  # (out, rank)

        a = self.lora_A.float()
        b = self.lora_B.float()
        s = float(self.scaling)

        inner = (w_at * b).sum(dim=-1)
        aat = a @ a.T
        ba_norm_sq = ((b @ aat) * b).sum(dim=-1)
        merged_norm_sq = w_norm_sq + 2.0 * s * inner + (s * s) * ba_norm_sq
        return merged_norm_sq.clamp(min=1e-12).sqrt()

    def compute_merged_weight(self) -> torch.Tensor:
        """Materialize merged weight for inference folding or fallback."""
        delta = self.scaling * (self.lora_B @ self.lora_A)
        base_dir = self.weight + delta
        if not self.use_dora:
            return base_dir
        norm = base_dir.float().norm(p=2, dim=1, keepdim=True).clamp(min=1e-6)
        return (self.magnitude.float().unsqueeze(1) * (base_dir.float() / norm)).to(self.weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_dora and self.low_rank_forward:
            return self.forward_low_rank(x)

        # Fallback / pure LoRA path (also applies dropout on low-rank input)
        base_out = F.linear(x, self.weight, None)
        lora_in = self.dropout(x)
        lora_out = F.linear(F.linear(lora_in, self.lora_A), self.lora_B)
        combined = base_out + self.scaling * lora_out
        if self.use_dora:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                merged_norm = self._compute_row_norm_fp32(matmul_dtype=base_out.dtype)
                ratio = (self.magnitude.float() / merged_norm).to(combined.dtype)
            view_shape = (1,) * (combined.ndim - 1) + (-1,)
            combined = combined * ratio.view(*view_shape)
        if self.bias is not None:
            combined = combined + self.bias
        return combined

    def forward_low_rank(self, x: torch.Tensor) -> torch.Tensor:
        """Exact low-rank DoRA forward with active dropout on low-rank branch."""
        base_out = F.linear(x, self.weight, None)
        # Apply dropout specifically to the low-rank adapter input (standard LoRA/DoRA)
        lora_in = self.dropout(x)
        ax = F.linear(lora_in, self.lora_A)
        lora_out = F.linear(ax, self.lora_B)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            merged_norm = self._compute_row_norm_fp32(matmul_dtype=base_out.dtype)
            ratio = (self.magnitude.float() / merged_norm).to(base_out.dtype)

        view_shape = (1,) * (base_out.ndim - 1) + (-1,)
        out = ratio.view(*view_shape) * (base_out + self.scaling * lora_out)
        if self.bias is not None:
            out = out + self.bias
        return out

    @classmethod
    def from_linear(
        cls,
        linear_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.05,
        use_dora: bool = True,
        low_rank_forward: bool = True,
        persistent_frozen: bool = True,
    ) -> "DoRALinear":
        layer = cls(
            in_features=linear_layer.in_features,
            out_features=linear_layer.out_features,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            bias=linear_layer.bias is not None,
            use_dora=use_dora,
            low_rank_forward=low_rank_forward,
            persistent_frozen=persistent_frozen,
        )
        with torch.no_grad():
            layer.weight.copy_(linear_layer.weight)
            if linear_layer.bias is not None:
                layer.bias.copy_(linear_layer.bias)
            if use_dora:
                layer.magnitude.copy_(linear_layer.weight.float().norm(p=2, dim=1))
            layer._cached_w_norm_sq = None
        return layer


def inject_dora_into_backbone(
    backbone: nn.Module,
    target_blocks: List[int],
    rank: int = 16,
    alpha: float = 16.0,
    apply_to: List[str] = ("qkv", "proj", "mlp"),
    dropout: float = 0.05,
    low_rank_forward: bool = True,
    persistent_frozen: bool = True,
) -> int:
    """Inject DoRALinear into specified ViT blocks and return trainable DoRA param count."""
    blocks = getattr(backbone, "blocks", None)
    if blocks is None:
        raise ValueError("Backbone must expose a `.blocks` ModuleList.")

    targets = set(apply_to)
    if "mlp" in targets:
        targets.update({"fc1", "fc2"})

    for idx in target_blocks:
        if idx < 0 or idx >= len(blocks):
            raise IndexError(f"Block index {idx} out of bounds for depth {len(blocks)}")
        blk = blocks[idx]
        if hasattr(blk, "attn"):
            for attr in ("qkv", "proj"):
                if attr in targets and isinstance(getattr(blk.attn, attr, None), nn.Linear):
                    lin = getattr(blk.attn, attr)
                    setattr(
                        blk.attn,
                        attr,
                        DoRALinear.from_linear(
                            lin,
                            rank=rank,
                            alpha=alpha,
                            dropout=dropout,
                            use_dora=True,
                            low_rank_forward=low_rank_forward,
                            persistent_frozen=persistent_frozen,
                        ).to(lin.weight.device),
                    )
        if hasattr(blk, "mlp"):
            for attr in ("fc1", "fc2"):
                if attr in targets and isinstance(getattr(blk.mlp, attr, None), nn.Linear):
                    lin = getattr(blk.mlp, attr)
                    setattr(
                        blk.mlp,
                        attr,
                        DoRALinear.from_linear(
                            lin,
                            rank=rank,
                            alpha=alpha,
                            dropout=dropout,
                            use_dora=True,
                            low_rank_forward=low_rank_forward,
                            persistent_frozen=persistent_frozen,
                        ).to(lin.weight.device),
                    )

    # Freeze all backbone parameters except DoRA parameters
    trainable = 0
    for name, p in backbone.named_parameters():
        if any(k in name for k in ("lora_A", "lora_B", "magnitude")):
            p.requires_grad = True
            trainable += p.numel()
        else:
            p.requires_grad = False
    return trainable


def merge_dora_weights(model: nn.Module) -> nn.Module:
    """Fold DoRALinear modules into plain nn.Linear for zero-overhead inference."""
    for name, module in list(model.named_modules()):
        if isinstance(module, DoRALinear):
            merged_w = module.compute_merged_weight().detach()
            lin = nn.Linear(
                module.in_features,
                module.out_features,
                bias=module.bias is not None,
                device=merged_w.device,
                dtype=merged_w.dtype,
            )
            with torch.no_grad():
                lin.weight.copy_(merged_w)
                if module.bias is not None:
                    lin.bias.copy_(module.bias)
            parent_path, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            setattr(parent, child_name, lin)
    return model


def count_dora_params(model: nn.Module) -> Dict[str, int]:
    dora_count = 0
    total_trainable = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            total_trainable += p.numel()
            if any(k in name for k in ("lora_A", "lora_B", "magnitude")):
                dora_count += p.numel()
    return {"dora": dora_count, "total_trainable": total_trainable}
