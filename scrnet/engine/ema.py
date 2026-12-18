"""Exponential moving average (EMA) of the trainable weights, tracked during training."""

from __future__ import annotations

from contextlib import contextmanager
import copy
from typing import Dict, Iterator

import torch
import torch.nn as nn


class ModelEMA:
    """Maintains an exponential moving average of trainable model parameters & BN buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.995, warmup_steps: int = 200):
        self.decay = float(decay)
        self.warmup_steps = max(1, int(warmup_steps))
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad and param.dtype.is_floating_point:
                self.shadow[name] = param.detach().clone()
        for name, buf in model.named_buffers():
            if buf.dtype.is_floating_point and ("running_mean" in name or "running_var" in name):
                self.shadow[name] = buf.detach().clone()

    def _effective_decay(self) -> float:
        d = (1.0 + self.num_updates) / (float(self.warmup_steps) + self.num_updates)
        return min(self.decay, d)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = self._effective_decay()
        one_minus_d = 1.0 - d
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach(), alpha=one_minus_d)
        for name, buf in model.named_buffers():
            if name in self.shadow:
                self.shadow[name].copy_(buf.detach())

    @contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        """Temporarily swap EMA weights into `model` for validation/export."""
        backup: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backup[name] = param.detach().clone()
                    param.copy_(self.shadow[name])
            for name, buf in model.named_buffers():
                if name in self.shadow:
                    backup[name] = buf.detach().clone()
                    buf.copy_(self.shadow[name])
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])
                for name, buf in model.named_buffers():
                    if name in backup:
                        buf.copy_(backup[name])

    def state_dict(self) -> Dict[str, object]:
        return {
            "decay": self.decay,
            "warmup_steps": self.warmup_steps,
            "num_updates": self.num_updates,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: Dict[str, object], device: torch.device) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.warmup_steps = int(state.get("warmup_steps", self.warmup_steps))
        self.num_updates = int(state.get("num_updates", 0))
        loaded = state.get("shadow", {})
        for k in list(self.shadow.keys()):
            if k in loaded:
                self.shadow[k] = loaded[k].to(device=device, dtype=self.shadow[k].dtype)
