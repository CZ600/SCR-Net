"""Road segmentation dataset, tempered foreground sampling and augmentation.

Layout (DeepGlobe naming convention)::

    <dataset_root>/<split>/data/<id>_sat.<ext>     RGB tiles
    <dataset_root>/<split>/seg/<id>_mask.png       single band, road = 255

* The road-pixel ratio of every training tile is scanned once, directly on the
  raw masks, and cached in ``foreground_cache_path``.
* Training tiles are drawn with the tempered sampler
  ``w_i = max(min_weight, (ratio_i / mean_ratio + eps) ** power)``, which
  oversamples roads while tiles without roads (roofs, courtyards) keep a floor weight.
* ``crop_mode="resize"`` resizes every tile to ``image_size``;
  ``crop_mode="random_crop"`` takes ``image_size`` crops at the native resolution
  (optionally biased towards road pixels) for training and keeps the validation
  tiles at the native resolution.
* Augmentations: D4 flips and rotations, a mild affine transform, photometric
  jitter, synthetic shadows and image-only occlusion blocks (CoarseDropout). The
  elastic transform is off by default to preserve straight road geometry.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ..config import DataConfig


def extract_case_id(filename: str) -> str:
    """Case id of a tile: ``00010_sat.jpg`` -> ``00010``; the file stem otherwise."""
    if "_sat" in filename:
        return filename.split("_sat")[0]
    return Path(filename).stem


def find_mask_path(seg_dir: str, case_id: str) -> Optional[str]:
    candidates = [
        f"{case_id}_mask.png",
        f"{case_id}_mask.tif",
        f"{case_id}.png",
        f"{case_id}.tif",
    ]
    for name in candidates:
        p = os.path.join(seg_dir, name)
        if os.path.exists(p):
            return p
    return None


def _build_occlusion_aug() -> Optional[A.BasicTransform]:
    """Version-safe CoarseDropout across Albumentations 1.3 and 2.x."""
    try:
        return A.CoarseDropout(
            num_holes_range=(1, 4),
            hole_height_range=(16, 48),
            hole_width_range=(16, 48),
            p=0.3,
        )
    except Exception:
        try:
            return A.CoarseDropout(
                max_holes=4,
                max_height=48,
                max_width=48,
                min_holes=1,
                min_height=16,
                min_width=16,
                fill_value=0,
                mask_fill_value=None,
                p=0.3,
            )
        except Exception:
            return None


def _build_shadow_aug() -> Optional[A.BasicTransform]:
    """Version-safe RandomShadow simulating tree/building shadows over roads."""
    try:
        return A.RandomShadow(
            shadow_roi=(0.0, 0.0, 1.0, 1.0),
            num_shadows_limit=(1, 2),
            shadow_dimension=5,
            p=0.25,
        )
    except Exception:
        try:
            return A.RandomShadow(
                shadow_roi=(0.0, 0.0, 1.0, 1.0),
                num_shadows_lower=1,
                num_shadows_upper=2,
                shadow_dimension=5,
                p=0.25,
            )
        except Exception:
            return None


def _build_affine_aug() -> A.BasicTransform:
    try:
        return A.Affine(
            scale=(0.9, 1.1),
            translate_percent=(-0.08, 0.08),
            rotate=(-25, 25),
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.4,
        )
    except Exception:
        return A.ShiftScaleRotate(
            shift_limit=0.08,
            scale_limit=0.1,
            rotate_limit=25,
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.4,
        )


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class RoadSegmentationDataset(Dataset):
    """Tiles of one split, with augmentation and an optional foreground-ratio cache."""

    def __init__(
        self,
        dataset_root: str,
        split: str = "train",
        image_size: Tuple[int, int] = (512, 512),
        crop_mode: str = "resize",
        road_crop_prob: float = 0.5,
        use_augmentation: bool = True,
        use_shadow_aug: bool = True,
        use_occlusion_aug: bool = True,
        use_elastic_aug: bool = False,
        normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        foreground_cache_path: Optional[str] = None,
        max_samples: Optional[int] = None,
    ):
        self.dataset_root = dataset_root
        self.split = split
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.crop_mode = crop_mode
        self.road_crop_prob = float(road_crop_prob)
        self.normalize_mean = tuple(normalize_mean)
        self.normalize_std = tuple(normalize_std)
        self.foreground_cache_path = foreground_cache_path

        self.data_dir = os.path.join(dataset_root, split, "data")
        self.seg_dir = os.path.join(dataset_root, split, "seg")
        if not os.path.isdir(self.data_dir):
            raise FileNotFoundError(f"Image directory not found: {self.data_dir}")

        self.has_masks = os.path.isdir(self.seg_dir)
        if not self.has_masks and split != "test":
            raise FileNotFoundError(f"Mask directory not found: {self.seg_dir}")

        exts = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
        files = sorted(f for f in os.listdir(self.data_dir) if f.lower().endswith(exts))
        if max_samples is not None and len(files) > max_samples:
            files = files[:max_samples]
        self.image_files = files

        self.transform = self._build_transform(
            use_augmentation=(use_augmentation and split == "train"),
            use_shadow_aug=use_shadow_aug,
            use_occlusion_aug=use_occlusion_aug,
            use_elastic_aug=use_elastic_aug,
        )

        # Foreground ratios of the training tiles, read from the raw masks without augmentation
        self.foreground_ratios: Optional[List[float]] = None
        self.mean_foreground_ratio: Optional[float] = None
        if split == "train" and self.has_masks:
            self.foreground_ratios = self._load_or_scan_foreground_ratios()
            if self.foreground_ratios:
                self.mean_foreground_ratio = float(np.mean(self.foreground_ratios))

    def _build_transform(
        self,
        use_augmentation: bool,
        use_shadow_aug: bool,
        use_occlusion_aug: bool,
        use_elastic_aug: bool,
    ) -> A.Compose:
        ops: List[A.BasicTransform] = []
        # Resize only when crop_mode == "resize"; keep native resolution for random_crop train AND native val
        if self.crop_mode == "resize":
            ops.append(
                A.Resize(
                    height=self.image_size[0],
                    width=self.image_size[1],
                    interpolation=cv2.INTER_LINEAR,
                )
            )

        if use_augmentation:
            # Full D4 dihedral symmetry (ideal for overhead satellite imagery)
            ops.extend(
                [
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    _build_affine_aug(),
                    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
                    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=15, p=0.3),
                ]
            )
            if use_shadow_aug:
                s_aug = _build_shadow_aug()
                if s_aug is not None:
                    ops.append(s_aug)
            if use_occlusion_aug:
                # CoarseDropout masks the image only, never the label: the model
                # learns to bridge occluded road segments.
                occ_aug = _build_occlusion_aug()
                if occ_aug is not None:
                    ops.append(occ_aug)
            if use_elastic_aug:
                ops.append(A.ElasticTransform(p=0.15))

        ops.extend(
            [
                A.Normalize(mean=self.normalize_mean, std=self.normalize_std),
                ToTensorV2(),
            ]
        )
        return A.Compose(ops)

    def _crop_train_pair(
        self, image: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Native-resolution random crop with optional road-centered bias."""
        th, tw = self.image_size
        h, w = image.shape[:2]

        # Pad if source image is smaller than target crop
        if h < th or w < tw:
            pad_h = max(0, th - h)
            pad_w = max(0, tw - w)
            image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
            h, w = image.shape[:2]

        if h == th and w == tw:
            return image, mask

        use_road_center = random.random() < self.road_crop_prob
        if use_road_center:
            ys, xs = np.nonzero(mask > 0)
            if ys.size > 0:
                idx = random.randrange(ys.size)
                cy, cx = int(ys[idx]), int(xs[idx])
                # Add jitter so road is not always dead-center
                cy += random.randint(-th // 4, th // 4)
                cx += random.randint(-tw // 4, tw // 4)
                y1 = max(0, min(h - th, cy - th // 2))
                x1 = max(0, min(w - tw, cx - tw // 2))
                return image[y1 : y1 + th, x1 : x1 + tw], mask[y1 : y1 + th, x1 : x1 + tw]

        y1 = random.randint(0, h - th)
        x1 = random.randint(0, w - tw)
        return image[y1 : y1 + th, x1 : x1 + tw], mask[y1 : y1 + th, x1 : x1 + tw]

    def _load_or_scan_foreground_ratios(self) -> List[float]:
        # Try cache first
        if self.foreground_cache_path and os.path.exists(self.foreground_cache_path):
            try:
                with open(self.foreground_cache_path, "r", encoding="utf-8") as f:
                    cache = json.load(f)
                split_map = cache.get("ratios", {}).get(self.split, {})
                case_ids = [extract_case_id(fn) for fn in self.image_files]
                if all(cid in split_map for cid in case_ids):
                    return [float(split_map[cid]) for cid in case_ids]
            except Exception:
                pass

        # Deterministic scan directly over raw mask files
        ratios: List[float] = []
        split_map: Dict[str, float] = {}
        for fn in self.image_files:
            cid = extract_case_id(fn)
            mp = find_mask_path(self.seg_dir, cid)
            if mp is None:
                ratio = 0.0
            else:
                arr = np.asarray(Image.open(mp).convert("L"))
                ratio = float((arr > 127).mean())
            ratios.append(ratio)
            split_map[cid] = ratio

        if self.foreground_cache_path:
            try:
                cache = {}
                if os.path.exists(self.foreground_cache_path):
                    with open(self.foreground_cache_path, "r", encoding="utf-8") as f:
                        cache = json.load(f)
                cache.setdefault("ratios", {})[self.split] = split_map
                os.makedirs(os.path.dirname(self.foreground_cache_path) or ".", exist_ok=True)
                with open(self.foreground_cache_path, "w", encoding="utf-8") as f:
                    json.dump(cache, f, indent=2)
            except Exception:
                pass
        return ratios

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        fn = self.image_files[idx]
        case_id = extract_case_id(fn)
        img_path = os.path.join(self.data_dir, fn)
        image = np.asarray(Image.open(img_path).convert("RGB"))
        orig_h, orig_w = image.shape[:2]

        mask_path = find_mask_path(self.seg_dir, case_id) if self.has_masks else None
        if mask_path is not None:
            raw_mask = np.asarray(Image.open(mask_path).convert("L"))
            mask = (raw_mask > 127).astype(np.uint8)
            if self.split == "train" and self.crop_mode == "random_crop":
                image, mask = self._crop_train_pair(image, mask)
            aug = self.transform(image=image, mask=mask)
            img_t = aug["image"]
            mask_t = aug["mask"]
            if not isinstance(mask_t, torch.Tensor):
                mask_t = torch.from_numpy(mask_t)
            mask_t = (mask_t > 0).long().unsqueeze(0)  # (1, H, W)
            return {
                "image": img_t,
                "label": mask_t,
                "case_id": case_id,
                "orig_size": (orig_h, orig_w),
            }

        aug = self.transform(image=image)
        return {
            "image": aug["image"],
            "case_id": case_id,
            "orig_size": (orig_h, orig_w),
        }


def build_dataloaders(cfg: DataConfig, seed: int = 42) -> Dict[str, Any]:
    """Construct the train / val / test loaders, with the tempered foreground sampler."""
    train_ds = RoadSegmentationDataset(
        dataset_root=cfg.dataset_root,
        split="train",
        image_size=cfg.image_size,
        crop_mode=cfg.crop_mode,
        road_crop_prob=cfg.road_crop_prob,
        use_augmentation=cfg.use_augmentation,
        use_shadow_aug=cfg.use_shadow_aug,
        use_occlusion_aug=cfg.use_occlusion_aug,
        use_elastic_aug=cfg.use_elastic_aug,
        normalize_mean=cfg.normalize_mean,
        normalize_std=cfg.normalize_std,
        foreground_cache_path=cfg.foreground_cache_path,
        max_samples=cfg.max_train_samples,
    )

    # Match validation spatial scale to training scale:
    #   - crop_mode == "resize"      -> val resized to image_size (exact 512x512 parity)
    #   - crop_mode == "random_crop" -> val kept at native resolution for tiled sliding-window validation
    val_crop_mode = "resize" if cfg.crop_mode == "resize" else "native"
    val_ds = RoadSegmentationDataset(
        dataset_root=cfg.dataset_root,
        split="val",
        image_size=cfg.image_size,
        crop_mode=val_crop_mode,
        use_augmentation=False,
        normalize_mean=cfg.normalize_mean,
        normalize_std=cfg.normalize_std,
        max_samples=cfg.max_val_samples,
    )

    test_ds = None
    if os.path.isdir(os.path.join(cfg.dataset_root, "test", "data")):
        test_ds = RoadSegmentationDataset(
            dataset_root=cfg.dataset_root,
            split="test",
            image_size=cfg.image_size,
            crop_mode="resize",
            use_augmentation=False,
            normalize_mean=cfg.normalize_mean,
            normalize_std=cfg.normalize_std,
        )

    sampler = None
    shuffle = True
    if cfg.use_tempered_sampler and train_ds.foreground_ratios:
        ratios = np.asarray(train_ds.foreground_ratios, dtype=np.float64)
        if ratios.max() > 0.0:
            # Normalize ratios around mean and apply tempered power with hard-negative floor
            norm_r = ratios / max(float(ratios.mean()), 1e-6)
            weights = np.maximum(cfg.sampler_min_weight, np.power(norm_r + 1e-4, cfg.sampler_power))
            gen = torch.Generator()
            gen.manual_seed(seed)
            sampler = WeightedRandomSampler(
                weights=weights.tolist(),
                num_samples=len(weights),
                replacement=True,
                generator=gen,
            )
            shuffle = False

    gen_loader = torch.Generator()
    gen_loader.manual_seed(seed)

    loader_extra = {"persistent_workers": True, "prefetch_factor": 2} if cfg.num_workers > 0 else {}

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=len(train_ds) >= cfg.batch_size,
        worker_init_fn=_seed_worker,
        generator=gen_loader,
        **loader_extra,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.val_batch_size if val_crop_mode == "resize" else 1,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
        worker_init_fn=_seed_worker,
        **loader_extra,
    )

    test_loader = (
        DataLoader(
            test_ds,
            batch_size=1,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
            drop_last=False,
        )
        if test_ds is not None
        else None
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "train_dataset": train_ds,
        "val_dataset": val_ds,
        "test_dataset": test_ds,
        "mean_foreground_ratio": train_ds.mean_foreground_ratio,
    }
