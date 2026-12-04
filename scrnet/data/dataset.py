"""Road tiles stored as ``<id>_sat.<ext>`` images and ``<id>_mask.png`` labels.

Expected layout (DeepGlobe / WHU-RuR+ naming)::

    <dataset_root>/
    ├── train/
    │   ├── data/    # <id>_sat.jpg | .jpeg | .png  (RGB)
    │   └── seg/     # <id>_mask.png                 (single band, road = 255)
    ├── val/
    │   ├── data/
    │   └── seg/
    └── test/
        ├── data/
        └── seg/     # optional

Tiles are resized to ``image_size`` (512x512 in the paper) and normalised with
the ImageNet channel statistics.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def tile_id(filename: str) -> str:
    """``969001_sat.jpg`` -> ``969001``; any other file name keeps its stem."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    return stem[: -len("_sat")] if stem.endswith("_sat") else stem


def build_transform(image_size: Tuple[int, int], augment: bool) -> A.Compose:
    """Resize, then (training only) augment, then normalise and convert to tensors.

    The augmentation pipeline is the one of the paper: flips and 90-degree rotations,
    an affine shift / scale / rotation, photometric jittering and blur, and elastic
    deformation plus Gaussian noise.
    """
    transforms: List = [A.Resize(height=image_size[0], width=image_size[1])]
    if augment:
        transforms += [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.HueSaturationValue(p=0.3),
            A.GaussianBlur(p=0.2),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=30, p=0.5),
            A.ElasticTransform(p=0.2),
            A.GaussNoise(p=0.2),
        ]
    transforms += [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
    return A.Compose(transforms)


class RoadTileDataset(Dataset):
    """One data split.

    Args:
        root: dataset root holding ``<split>/data`` and ``<split>/seg``.
        split: ``train``, ``val`` or ``test``.
        image_size: tiles are resized to ``(height, width)``.
        augment: apply the training augmentation.
        foreground_cache: optional JSON file caching the road-pixel ratio of every
            training tile (scanning thousands of masks is slow; the cache is written
            after the first scan and reused afterwards).
        max_samples: use only the first ``max_samples`` tiles (smoke tests).
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        image_size: Sequence[int] = (512, 512),
        augment: bool = False,
        foreground_cache: Optional[str] = None,
        max_samples: Optional[int] = None,
    ):
        super().__init__()
        self.root = root
        self.split = split
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.data_dir = os.path.join(root, split, "data")
        self.seg_dir = os.path.join(root, split, "seg")
        self.foreground_cache = foreground_cache

        if not os.path.isdir(self.data_dir):
            raise FileNotFoundError(f"Image directory of split '{split}' not found: {self.data_dir}")
        self.image_files = sorted(f for f in os.listdir(self.data_dir) if f.lower().endswith(IMAGE_EXTENSIONS))
        if max_samples is not None:
            self.image_files = self.image_files[:max_samples]
        if not self.image_files:
            raise RuntimeError(f"No {IMAGE_EXTENSIONS} images in {self.data_dir}")

        self.with_labels = os.path.isdir(self.seg_dir)
        if not self.with_labels and split != "test":
            raise FileNotFoundError(f"Label directory of split '{split}' not found: {self.seg_dir}")
        if self.with_labels:
            missing = [f for f in self.image_files if not os.path.isfile(self.label_path(f))]
            if missing:
                raise FileNotFoundError(f"{len(missing)} tile(s) of split '{split}' have no label, e.g. {missing[:3]}")

        self.transform = build_transform(self.image_size, augment)
        self.foreground_ratios: Optional[List[float]] = None
        if split == "train":
            self.foreground_ratios = self._scan_foreground_ratios()
            print(
                f"{split}: {len(self.image_files)} tiles"
                + (f", mean road-pixel ratio {float(np.mean(self.foreground_ratios)):.2%}" if self.foreground_ratios else "")
            )

    # ------------------------------------------------------------------ files
    def label_path(self, image_file: str) -> str:
        return os.path.join(self.seg_dir, f"{tile_id(image_file)}_mask.png")

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        image_file = self.image_files[index]
        image = np.array(Image.open(os.path.join(self.data_dir, image_file)).convert("RGB"))
        if not self.with_labels:
            return {"image": self.transform(image=image)["image"], "tile_id": tile_id(image_file)}

        label = np.array(Image.open(self.label_path(image_file)).convert("L"))
        # labels are 0 / 255 -> 0 / 1 (ToTensorV2 returns the mask as a tensor)
        sample = self.transform(image=image, mask=(label > 127).astype(np.float32))
        mask = sample["mask"]
        if torch.is_tensor(mask):
            mask = mask.numpy()
        return {
            "image": sample["image"],
            "label": torch.from_numpy((mask > 0.5).astype(np.int64))[None],  # (1, H, W)
            "tile_id": tile_id(image_file),
        }

    # ----------------------------------------------------------- statistics
    def _scan_foreground_ratios(self) -> List[float]:
        """Road-pixel ratio of every tile, from the cache when available."""
        if self.foreground_cache and os.path.isfile(self.foreground_cache):
            try:
                with open(self.foreground_cache, "r", encoding="utf-8") as f:
                    cached = json.load(f).get("train", {})
                ratios = [float(cached[tile_id(f)]) for f in self.image_files]
                print(f"Road-pixel ratios read from cache: {self.foreground_cache}")
                return ratios
            except (KeyError, ValueError, OSError) as error:
                print(f"Foreground cache unusable ({error}); scanning the labels instead.")

        ratios = []
        for image_file in self.image_files:
            label = np.array(Image.open(self.label_path(image_file)).convert("L"))
            ratios.append(float((label > 127).mean()))
        if self.foreground_cache:
            os.makedirs(os.path.dirname(os.path.abspath(self.foreground_cache)), exist_ok=True)
            with open(self.foreground_cache, "w", encoding="utf-8") as f:
                json.dump({"train": {tile_id(f): r for f, r in zip(self.image_files, ratios)}}, f)
            print(f"Road-pixel ratios cached to: {self.foreground_cache}")
        return ratios

    def class_weights(self, num_samples: int = 100) -> torch.Tensor:
        """Inverse-frequency cross-entropy weights ``(background, road)``, estimated
        on the first ``num_samples`` tiles as the training pipeline sees them."""
        total = foreground = 0
        for i in range(min(num_samples, len(self))):
            label = self[i]["label"]
            total += label.numel()
            foreground += int(label.sum())
        background = max(total - foreground, 1)
        foreground = max(foreground, 1)
        weights = torch.tensor([total / (2 * background), total / (2 * foreground)], dtype=torch.float32)
        print(f"Cross-entropy class weights (background, road): {weights[0]:.3f}, {weights[1]:.3f}")
        return weights


@dataclass
class DataLoaders:
    train: DataLoader
    val: DataLoader
    test: Optional[DataLoader]
    class_weights: torch.Tensor
    sizes: Dict[str, int]

    @property
    def image_size(self) -> Tuple[int, ...]:
        return tuple(self.train.dataset.image_size)


def create_dataloaders(
    root: str,
    batch_size: int = 4,
    image_size: Sequence[int] = (512, 512),
    num_workers: int = 4,
    *,
    foreground_sampler: bool = True,
    foreground_cache: Optional[str] = None,
    max_train_samples: Optional[int] = None,
) -> DataLoaders:
    """Build the train / val / test loaders.

    Training tiles are drawn with a road-aware sampler: each tile is weighted by its
    own road-pixel ratio (plus a small constant), so tiles with more road are seen
    more often while empty tiles are never dropped completely.

    Args:
        root: dataset root (see module docstring).
        batch_size: batch size of the train and val loaders (test always uses 1).
        image_size: tile size after resizing.
        num_workers: data-loader worker processes.
        foreground_sampler: enable the road-aware sampler.
        foreground_cache: see :class:`RoadTileDataset`.
        max_train_samples: limit the number of training tiles (smoke tests).
    """
    train_set = RoadTileDataset(root, "train", image_size, augment=True, foreground_cache=foreground_cache, max_samples=max_train_samples)
    val_set = RoadTileDataset(root, "val", image_size)
    test_set = RoadTileDataset(root, "test", image_size) if os.path.isdir(os.path.join(root, "test", "data")) else None

    sampler = None
    shuffle = True
    if foreground_sampler and train_set.foreground_ratios:
        ratios = np.asarray(train_set.foreground_ratios, dtype=np.float64)
        if ratios.max() > 0:
            weights = ratios + 1e-3
            sampler = WeightedRandomSampler(weights=torch.as_tensor(weights), num_samples=len(weights), replacement=True)
            shuffle = False
            print(
                f"Road-aware sampler: mean road-pixel ratio {ratios.mean():.2%} -> "
                f"{np.average(ratios, weights=weights):.2%} under sampling"
            )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=shuffle, sampler=sampler, num_workers=num_workers, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=True) if test_set else None
    return DataLoaders(
        train=train_loader,
        val=val_loader,
        test=test_loader,
        class_weights=train_set.class_weights(),
        sizes={"train": len(train_set), "val": len(val_set), "test": len(test_set) if test_set else 0},
    )
