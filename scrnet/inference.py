"""Inference helpers: load a trained SCR-Net and turn images into road masks."""

from __future__ import annotations

import contextlib
import logging
import os
from typing import Dict, Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from .data.dataset import IMAGENET_MEAN, IMAGENET_STD, tile_id
from .models import SCRNet
from .weights import load_scrnet

logger = logging.getLogger("scrnet")

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
DEFAULT_IMAGE_SIZE = (512, 512)


def read_image_rgb(path: str) -> np.ndarray:
    """Read an image as RGB uint8 (also works for non-ASCII paths on Windows)."""
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_image(path: str, image: np.ndarray) -> None:
    """Write a single-band or RGB uint8 image."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(os.path.splitext(path)[1] or ".png", image)
    if not ok:
        raise ValueError(f"cannot encode image for {path}")
    buffer.tofile(path)


class RoadPredictor:
    """Runs a trained SCR-Net on images.

    The pipeline reproduces the evaluation protocol of the paper: the tile is
    resized to the training size, normalised, forwarded (optionally with four-fold
    flip test-time augmentation), the road probability is quantised to uint8,
    resized back to the tile's native size with bilinear interpolation and
    thresholded there.

    Args:
        checkpoint: path of a checkpoint (``best.pth``).
        dinov3_path: local DINOv3 release weights for the frozen backbone.
        device: ``auto``, ``cuda`` or ``cpu``.
        threshold: road probability threshold in ``[0, 1]`` applied to the
            full-resolution probability.
        amp: ``fp32`` (no autocast), ``bf16`` or ``fp16`` autocast on CUDA.
        image_size: input size; defaults to the training size recorded in the
            checkpoint (or 512x512).
        config_overrides: optional ``SCRNetConfig`` fields to override.
    """

    def __init__(
        self,
        checkpoint_path: str,
        dinov3_path: Optional[str] = None,
        *,
        device: str = "auto",
        threshold: float = 0.8,
        amp: str = "fp32",
        image_size: Optional[Sequence[int]] = None,
        config_overrides: Optional[Dict[str, Any]] = None,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
        self.model, self.checkpoint = load_scrnet(checkpoint_path, dinov3_path, config_overrides=config_overrides)
        self.model.to(self.device)
        self.threshold = float(threshold)
        amp = amp.lower()
        if amp not in ("fp32", "bf16", "fp16"):
            raise ValueError(f"amp must be 'fp32', 'bf16' or 'fp16', got {amp!r}")
        self.amp_dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[amp] if self.device.type == "cuda" else None
        self.image_size = tuple(int(s) for s in (image_size or self._recorded_image_size()))

    def _recorded_image_size(self) -> Tuple[int, int]:
        recorded = (self.checkpoint.get("train_config") or {}).get("image_size") or self.checkpoint.get("image_size")
        return tuple(recorded) if recorded else DEFAULT_IMAGE_SIZE

    def _autocast(self):
        if self.amp_dtype is not None:
            return torch.autocast(device_type="cuda", dtype=self.amp_dtype)
        return contextlib.nullcontext()

    def preprocess(self, image_rgb: np.ndarray) -> torch.Tensor:
        """Resize to the input size, scale to ``[0, 1]`` and normalise: ``(1, 3, H, W)``."""
        resized = cv2.resize(image_rgb, self.image_size[::-1], interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        std = np.array(IMAGENET_STD, dtype=np.float32)
        normalized = (resized - mean) / std
        return torch.from_numpy(normalized.transpose(2, 0, 1)).float().unsqueeze(0)

    def _road_probability(self, tensor: torch.Tensor) -> np.ndarray:
        with torch.no_grad(), self._autocast():
            logits = self.model(tensor)
        return torch.softmax(logits.float(), dim=1)[0, 1].cpu().numpy()

    def predict(self, image_rgb: np.ndarray, tta: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Predict one RGB image.

        Returns:
            ``(probability, mask)`` at the image's native size: the road probability
            as uint8 (0..255) and the thresholded binary mask (0 / 255).
        """
        height, width = image_rgb.shape[:2]
        tensor = self.preprocess(image_rgb).to(self.device)
        prob = self._road_probability(tensor)
        if tta:
            # Average the predictions of the four flip configurations.
            flipped = [torch.flip(tensor, dims=[3]), torch.flip(tensor, dims=[2]), torch.flip(tensor, dims=[2, 3])]
            unflips = [(1,), (0,), (0, 1)]
            for variant, axes in zip(flipped, unflips):
                prob = prob + np.flip(self._road_probability(variant), axis=axes).copy()
            prob = prob / 4.0

        probability = cv2.resize((prob * 255).astype(np.uint8), (width, height), interpolation=cv2.INTER_LINEAR)
        mask = np.where(probability > self.threshold * 255, 255, 0).astype(np.uint8)
        return probability, mask

    def predict_file(self, path: str, output_dir: str, *, tta: bool = False, save_probability: bool = True) -> str:
        """Predict the image ``path`` and write ``<id>_pred.png`` (and ``<id>_prob.png``)
        into ``output_dir/predict`` (``output_dir/prob``); ``<id>`` is the file name
        without a trailing ``_sat``. Returns the path of the mask."""
        probability, mask = self.predict(read_image_rgb(path), tta=tta)
        name = tile_id(os.path.basename(path))
        mask_path = os.path.join(output_dir, "predict", f"{name}_pred.png")
        write_image(mask_path, mask)
        if save_probability:
            write_image(os.path.join(output_dir, "prob", f"{name}_prob.png"), probability)
        return mask_path

    def predict_folder(
        self, input_dir: str, output_dir: str, *, tta: bool = False, save_probability: bool = True
    ) -> List[str]:
        """Predict every image of ``input_dir`` (non-recursive)."""
        files = sorted(f for f in os.listdir(input_dir) if f.lower().endswith(IMAGE_EXTENSIONS))
        if not files:
            raise FileNotFoundError(f"no {IMAGE_EXTENSIONS} images in {input_dir}")
        logger.info("Predicting %d images from %s%s.", len(files), input_dir, " with flip TTA" if tta else "")
        paths = []
        for index, name in enumerate(files, 1):
            paths.append(self.predict_file(os.path.join(input_dir, name), output_dir, tta=tta, save_probability=save_probability))
            if index % 100 == 0 or index == len(files):
                logger.info("  %d / %d done", index, len(files))
        return paths
