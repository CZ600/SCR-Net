"""Inference engine of SCR-Net.

The model is rebuilt from the configuration stored in the checkpoint
(``checkpoint["config"]["model"]``) with :func:`~scrnet.models.build_model`, so
the forward graph is the one the model was trained and validated with.

Two inference modes:

* ``resize`` (default, the protocol of the paper): the tile is resized to the
  training size, the FP32 road probability is resampled back to the native tile
  size with bilinear interpolation, and the threshold is applied there.
* ``sliding_window``: native-resolution tiled inference with 2D Gaussian overlap
  blending, for arbitrary image sizes.

D4 test-time augmentation (``none``, ``flip4``, ``d4_8``) averages the
probabilities of the transformed views in FP32 before thresholding.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ..config import ExperimentConfig, InferConfig
from ..data.dataset import extract_case_id
from ..models.dora import merge_dora_weights
from ..models.scrnet import SCRNetV2, build_model
from .trainer import resolve_device


def _gaussian_window_2d(h: int, w: int, sigma_scale: float = 0.25) -> np.ndarray:
    """2D Gaussian importance map to eliminate patch seams in sliding-window blending."""
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    gy = np.exp(-0.5 * (ys / sigma_scale) ** 2)
    gx = np.exp(-0.5 * (xs / sigma_scale) ** 2)
    win = np.outer(gy, gx)
    return np.maximum(win / max(float(win.max()), 1e-6), 1e-3).astype(np.float32)


def _compute_tile_starts(length: int, window: int, stride: int) -> List[int]:
    if length <= window:
        return [0]
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


def _apply_d4_view(x: torch.Tensor, view_id: int) -> torch.Tensor:
    """Apply dihedral D4 transform (0..3 flips, 4..7 rot90 + flips) on (B, C, H, W)."""
    if view_id == 0:
        return x
    if view_id == 1:
        return torch.flip(x, dims=[-1])
    if view_id == 2:
        return torch.flip(x, dims=[-2])
    if view_id == 3:
        return torch.flip(x, dims=[-2, -1])
    if view_id == 4:
        return torch.rot90(x, k=1, dims=[-2, -1])
    if view_id == 5:
        return torch.flip(torch.rot90(x, k=1, dims=[-2, -1]), dims=[-1])
    if view_id == 6:
        return torch.rot90(x, k=3, dims=[-2, -1])
    if view_id == 7:
        return torch.flip(torch.rot90(x, k=3, dims=[-2, -1]), dims=[-1])
    raise ValueError(f"Invalid D4 view_id: {view_id}")


def _invert_d4_view(x: torch.Tensor, view_id: int) -> torch.Tensor:
    if view_id == 0:
        return x
    if view_id == 1:
        return torch.flip(x, dims=[-1])
    if view_id == 2:
        return torch.flip(x, dims=[-2])
    if view_id == 3:
        return torch.flip(x, dims=[-2, -1])
    if view_id == 4:
        return torch.rot90(x, k=3, dims=[-2, -1])
    if view_id == 5:
        return torch.rot90(torch.flip(x, dims=[-1]), k=3, dims=[-2, -1])
    if view_id == 6:
        return torch.rot90(x, k=1, dims=[-2, -1])
    if view_id == 7:
        return torch.rot90(torch.flip(x, dims=[-1]), k=1, dims=[-2, -1])
    raise ValueError(f"Invalid D4 view_id: {view_id}")


class SCRNetV2Predictor:
    """Predictor built from a trained model and its experiment configuration.

    Args:
        model: the SCR-Net model, weights already loaded.
        exp_cfg: configuration the model was trained with.
        infer_cfg: inference settings; defaults to ``exp_cfg.infer``.
        device: ``auto``, ``cuda`` or ``cpu``.
        amp: run under autocast on CUDA.
        amp_dtype: ``bf16`` or ``fp16``.
    """

    def __init__(
        self,
        model: SCRNetV2,
        exp_cfg: ExperimentConfig,
        infer_cfg: Optional[InferConfig] = None,
        device: str = "auto",
        amp: bool = True,
        amp_dtype: str = "bf16",
    ):
        self.device = resolve_device(device)
        self.exp_cfg = exp_cfg
        self.infer_cfg = infer_cfg if infer_cfg is not None else exp_cfg.infer
        self.model = model.to(self.device).eval()
        self.use_amp = bool(amp and self.device.type == "cuda")
        self.amp_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16

        self.mean = np.asarray(exp_cfg.data.normalize_mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(exp_cfg.data.normalize_std, dtype=np.float32).reshape(1, 1, 3)
        self.train_size = (int(exp_cfg.data.image_size[0]), int(exp_cfg.data.image_size[1]))

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        infer_cfg: Optional[InferConfig] = None,
        device: str = "auto",
        use_ema_weights: Optional[bool] = None,
        merge_dora: bool = False,
        backbone_pretrained_override: Optional[str] = None,
    ) -> "SCRNetV2Predictor":
        """Build a predictor from a checkpoint written by :class:`~scrnet.engine.trainer.SCRNetV2Trainer`.

        Args:
            checkpoint_path: path of the checkpoint (``best.pth`` / ``latest.pth``).
            infer_cfg: inference settings; defaults to the ones stored in the checkpoint.
            device: ``auto``, ``cuda`` or ``cpu``.
            use_ema_weights: evaluate the EMA weights stored in the checkpoint
                (default: the ``use_ema_weights`` flag of the inference settings).
            merge_dora: fold the DoRA layers into plain linear layers (faster inference).
            backbone_pretrained_override: path of the DINOv3 weights, only needed for
                checkpoints trained with ``dora_persistent_frozen: false``.
        """
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if "config" not in ckpt:
            raise ValueError(f"Checkpoint {checkpoint_path} is missing embedded `config`.")

        exp_cfg = ExperimentConfig.from_dict(ckpt["config"])
        if backbone_pretrained_override is not None:
            exp_cfg.model.backbone.pretrained_path = backbone_pretrained_override

        # With persistent_frozen=True (the default) the frozen base weights are stored
        # inside the checkpoint, so the model is built without the DINOv3 file.
        if exp_cfg.model.backbone.dora_persistent_frozen:
            exp_cfg.model.backbone.allow_random_init = True

        model = build_model(exp_cfg.model)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)

        eff_infer = infer_cfg if infer_cfg is not None else exp_cfg.infer
        load_ema = eff_infer.use_ema_weights if use_ema_weights is None else bool(use_ema_weights)
        if load_ema and ckpt.get("ema_state_dict") is not None:
            shadow = ckpt["ema_state_dict"].get("shadow", {})
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in shadow:
                        param.copy_(shadow[name].to(dtype=param.dtype))
                for name, buf in model.named_buffers():
                    if name in shadow:
                        buf.copy_(shadow[name].to(dtype=buf.dtype))

        model.set_brr_active(bool(ckpt.get("brr_active", model.has_brr)))
        if merge_dora:
            merge_dora_weights(model)

        return cls(
            model=model,
            exp_cfg=exp_cfg,
            infer_cfg=eff_infer,
            device=device,
            amp=exp_cfg.train.amp,
            amp_dtype=exp_cfg.train.amp_dtype,
        )

    def _preprocess_rgb(self, image_rgb: np.ndarray) -> torch.Tensor:
        img = image_rgb.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).contiguous()

    @torch.no_grad()
    def _forward_prob_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """Forward single tensor (1, 3, H, W) with optional D4 TTA -> FP32 (1, 1, H, W)."""
        x = x.to(self.device)
        tta = self.infer_cfg.tta
        if tta == "none":
            views = [0]
        elif tta == "flip4":
            views = [0, 1, 2, 3]
        elif tta == "d4_8":
            views = [0, 1, 2, 3, 4, 5, 6, 7]
        else:
            raise ValueError(f"Unsupported TTA mode: {tta!r}")

        prob_acc: Optional[torch.Tensor] = None
        for v in views:
            xv = _apply_d4_view(x, v)
            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
            ):
                logits = self.model(xv, return_dict=False)
            prob = F.softmax(logits.float(), dim=1)[:, 1:2]
            prob = _invert_d4_view(prob, v)
            prob_acc = prob if prob_acc is None else (prob_acc + prob)
        return prob_acc / float(len(views))

    @torch.no_grad()
    def predict_probability(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return FP32 road probability map of exact original shape (orig_h, orig_w)."""
        orig_h, orig_w = image_rgb.shape[:2]

        if self.infer_cfg.mode == "resize":
            th, tw = self.train_size
            resized = (
                cv2.resize(image_rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
                if (orig_h, orig_w) != (th, tw)
                else image_rgb
            )
            prob_t = self._forward_prob_tensor(self._preprocess_rgb(resized))
            prob_np = prob_t[0, 0].cpu().numpy().astype(np.float32)
            if (orig_h, orig_w) != (th, tw):
                # The probability map is kept in FP32 up to the native resolution;
                # the threshold is applied afterwards.
                prob_np = cv2.resize(prob_np, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            return np.clip(prob_np, 0.0, 1.0).astype(np.float32)

        # Native-resolution sliding window with 2D Gaussian blending
        wh, ww = int(self.infer_cfg.window_size[0]), int(self.infer_cfg.window_size[1])
        sh, sw = int(self.infer_cfg.stride[0]), int(self.infer_cfg.stride[1])

        pad_h = max(0, wh - orig_h)
        pad_w = max(0, ww - orig_w)
        img_pad = (
            cv2.copyMakeBorder(image_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            if (pad_h > 0 or pad_w > 0)
            else image_rgb
        )
        ph, pw = img_pad.shape[:2]

        acc = np.zeros((ph, pw), dtype=np.float32)
        weight_acc = np.zeros((ph, pw), dtype=np.float32)
        gauss = _gaussian_window_2d(wh, ww)

        ys = _compute_tile_starts(ph, wh, sh)
        xs = _compute_tile_starts(pw, ww, sw)
        for y in ys:
            for x in xs:
                patch = img_pad[y : y + wh, x : x + ww]
                prob_patch = self._forward_prob_tensor(self._preprocess_rgb(patch))[0, 0].cpu().numpy()
                acc[y : y + wh, x : x + ww] += prob_patch * gauss
                weight_acc[y : y + wh, x : x + ww] += gauss

        prob_full = acc / np.maximum(weight_acc, 1e-6)
        prob_full = prob_full[:orig_h, :orig_w]
        return np.clip(prob_full, 0.0, 1.0).astype(np.float32)

    def predict_mask(
        self, image_rgb: np.ndarray, threshold: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (binary_mask_uint8_0_255, prob_map_fp32) at original image resolution."""
        thr = float(self.infer_cfg.threshold if threshold is None else threshold)
        prob = self.predict_probability(image_rgb)
        binary = (prob >= thr).astype(np.uint8) * 255
        return binary, prob

    def predict_directory(
        self,
        input_dir: str,
        output_dir: str,
        threshold: Optional[float] = None,
        save_probs_npy: bool = False,
    ) -> List[Dict[str, str]]:
        """Predict all images in `input_dir` and save masks (+ optional FP32 probs)."""
        out_path = Path(output_dir)
        mask_dir = out_path / "masks"
        mask_dir.mkdir(parents=True, exist_ok=True)
        prob_dir = out_path / "probs"
        if save_probs_npy:
            prob_dir.mkdir(parents=True, exist_ok=True)

        exts = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
        files = sorted(f for f in os.listdir(input_dir) if f.lower().endswith(exts))
        records: List[Dict[str, str]] = []

        for fn in files:
            cid = extract_case_id(fn)
            img = np.asarray(Image.open(os.path.join(input_dir, fn)).convert("RGB"))
            mask_u8, prob_f32 = self.predict_mask(img, threshold=threshold)
            mask_out = mask_dir / f"{cid}_pred.png"
            Image.fromarray(mask_u8).save(mask_out)
            rec = {"case_id": cid, "mask": str(mask_out)}
            if save_probs_npy:
                prob_out = prob_dir / f"{cid}_prob.npy"
                np.save(prob_out, prob_f32)
                rec["prob"] = str(prob_out)
            records.append(rec)
        return records
