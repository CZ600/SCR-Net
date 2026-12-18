"""Differentiable soft morphology with a learnable structuring element, computed in FP32.

Every operation runs with autocast disabled (FP32), so bf16 / fp16 training never
flushes the small epsilons nor produces NaN gradients. Two modes:

* ``smooth_extrema`` (default): temperature-controlled softmax pooling (a smooth
  maximum for dilation and a smooth minimum for erosion). The output is a convex
  combination of the window values in ``[0, 1]``, the gradient is bounded
  everywhere, and the operator pair obeys the morphological duality
  ``E_B(x) = 1 - D_B(1 - x)``.
* ``log_product``: a fuzzy power product evaluated in the log domain, with
  normalised structuring-element weights.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StableSoftMorphology(nn.Module):
    """Differentiable soft morphology with learnable structuring element."""

    def __init__(
        self,
        kernel_size: int = 5,
        mode: str = "smooth_extrema",
        temperature: float = 8.0,
        frozen: bool = False,
    ):
        super().__init__()
        if kernel_size % 2 == 0 or kernel_size < 3:
            raise ValueError(f"kernel_size must be odd >= 3, got {kernel_size}")
        if mode not in ("smooth_extrema", "log_product"):
            raise ValueError(f"mode must be 'smooth_extrema' or 'log_product', got {mode!r}")

        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2
        self.mode = mode
        self.temperature = float(temperature)
        self.frozen = bool(frozen)

        self.se_logits = nn.Parameter(torch.zeros(self.kernel_size * self.kernel_size))
        self._init_disk_se()
        if self.frozen:
            self.se_logits.requires_grad_(False)

    def _init_disk_se(self) -> None:
        k = self.kernel_size
        c = k // 2
        with torch.no_grad():
            for i in range(k):
                for j in range(k):
                    dist = ((i - c) ** 2 + (j - c) ** 2) ** 0.5
                    # Disk elements start active (~0.95), corners inactive (~0.05)
                    self.se_logits[i * k + j] = 3.0 if dist <= c + 0.25 else -3.0

    @property
    def se_weights(self) -> torch.Tensor:
        return torch.sigmoid(self.se_logits)

    def _unfold(self, x: torch.Tensor, pad_value: float) -> torch.Tensor:
        b, c, h, w = x.shape
        k = self.kernel_size
        x_pad = F.pad(x, [self.padding] * 4, mode="constant", value=pad_value)
        patches = F.unfold(x_pad, kernel_size=k, padding=0)
        return patches.view(b, c, k * k, h, w)

    def _dilate_fp32(self, x: torch.Tensor) -> torch.Tensor:
        w = self.se_weights.float().view(1, 1, -1, 1, 1)
        patches = self._unfold(x, pad_value=0.0)
        if self.mode == "smooth_extrema":
            log_w = torch.log(w.clamp(min=1e-4))
            attn = F.softmax(self.temperature * patches + log_w, dim=2)
            return (attn * patches).sum(dim=2).clamp(0.0, 1.0)

        # Log-domain stabilized fuzzy power product (normalized to prevent 25-term collapse)
        comp = (1.0 - patches).clamp(min=1e-4, max=1.0)
        w_eff = w / w.sum(dim=2, keepdim=True).clamp(min=1e-4) * min(4.0, float(self.kernel_size))
        log_prod = (w_eff * torch.log(comp)).sum(dim=2).clamp(min=-20.0, max=0.0)
        return (1.0 - torch.exp(log_prod)).clamp(0.0, 1.0)

    def _erode_fp32(self, x: torch.Tensor) -> torch.Tensor:
        w = self.se_weights.float().view(1, 1, -1, 1, 1)
        patches = self._unfold(x, pad_value=1.0)
        if self.mode == "smooth_extrema":
            log_w = torch.log(w.clamp(min=1e-4))
            attn = F.softmax(-self.temperature * patches + log_w, dim=2)
            return (attn * patches).sum(dim=2).clamp(0.0, 1.0)

        p_safe = patches.clamp(min=1e-4, max=1.0)
        w_eff = w / w.sum(dim=2, keepdim=True).clamp(min=1e-4) * min(4.0, float(self.kernel_size))
        log_prod = (w_eff * torch.log(p_safe)).sum(dim=2).clamp(min=-20.0, max=0.0)
        return torch.exp(log_prod).clamp(0.0, 1.0)

    def soft_dilate(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            out = self._dilate_fp32(x.float())
        return out.to(orig_dtype)

    def soft_erode(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            out = self._erode_fp32(x.float())
        return out.to(orig_dtype)

    def soft_close(self, x: torch.Tensor, iterations: int = 1) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            cur = x.float()
            for _ in range(int(iterations)):
                cur = self._erode_fp32(self._dilate_fp32(cur))
        return cur.to(orig_dtype)

    def soft_open(self, x: torch.Tensor, iterations: int = 1) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            cur = x.float()
            for _ in range(int(iterations)):
                cur = self._dilate_fp32(self._erode_fp32(cur))
        return cur.to(orig_dtype)

    def forward(self, x: torch.Tensor, operation: str = "close", iterations: int = 1) -> torch.Tensor:
        if operation == "close":
            return self.soft_close(x, iterations=iterations)
        if operation == "open":
            return self.soft_open(x, iterations=iterations)
        if operation == "dilate":
            cur = x
            for _ in range(int(iterations)):
                cur = self.soft_dilate(cur)
            return cur
        if operation == "erode":
            cur = x
            for _ in range(int(iterations)):
                cur = self.soft_erode(cur)
            return cur
        raise ValueError(f"Unknown morphological operation: {operation!r}")
