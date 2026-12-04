"""Pixel-level and skeleton-connectivity metrics for binary road masks.

All metrics follow the evaluation protocol of the paper: a prediction and its
label are compared at the label's native resolution, foreground is ``value > 128``
and the pixel-level metrics accumulate one confusion matrix over the whole test
set (micro-averaged) rather than averaging per-tile scores.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

_EPS = 1e-10


def read_gray(path: str) -> np.ndarray:
    """Read an image as a single 8-bit band (works with non-ASCII paths on Windows)."""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    return image


def align_to_reference(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Resize ``image`` to the shape of ``reference`` with nearest-neighbour sampling."""
    if image.shape[:2] != reference.shape[:2]:
        image = cv2.resize(image, (reference.shape[1], reference.shape[0]), interpolation=cv2.INTER_NEAREST)
    return image


def confusion_counts(prediction: np.ndarray, label: np.ndarray) -> Tuple[int, int, int, int]:
    """Return ``(tp, fp, fn, tn)`` of the road class for ``> 128`` foreground."""
    pred = align_to_reference(prediction, label) > 128
    gt = label > 128
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    tn = int(np.count_nonzero(~pred & ~gt))
    return tp, fp, fn, tn


def pixel_metrics(tp: int, fp: int, fn: int, tn: int) -> Dict[str, float]:
    """Precision, recall, F1, overall accuracy, MIoU and road IoU from accumulated counts."""
    precision = tp / (tp + fp + _EPS)
    recall = tp / (tp + fn + _EPS)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall + _EPS),
        "accuracy": (tp + tn) / (tp + tn + fp + fn + _EPS),
        "road_iou": tp / (tp + fp + fn + _EPS),
        "miou": 0.5 * (tp / (tp + fp + fn + _EPS) + tn / (tn + fp + fn + _EPS)),
    }


def _zhang_suen_skeleton(binary: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning. Uses OpenCV contrib when available, scikit-image otherwise."""
    if hasattr(cv2, "ximgproc"):
        return cv2.ximgproc.thinning(binary.astype(np.uint8), thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    from skimage.morphology import thin

    return thin(binary.astype(bool), max_num_iter=None).astype(np.uint8)


def skeleton_connectivity(prediction: np.ndarray, label: np.ndarray) -> Optional[float]:
    """Fraction of the label's centreline skeleton covered by the prediction.

    The skeleton is obtained from the label after a 5x5 elliptical dilation.
    Returns ``None`` for tiles whose skeleton is empty (no road), which are left
    out of the average.
    """
    _, label_bin = cv2.threshold(label, 128, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skeleton = _zhang_suen_skeleton(cv2.dilate(label_bin, kernel, iterations=1))
    skeleton_pixels = int(np.count_nonzero(skeleton))
    if skeleton_pixels == 0:
        return None
    _, pred_bin = cv2.threshold(align_to_reference(prediction, skeleton), 128, 255, cv2.THRESH_BINARY)
    return float(np.count_nonzero(cv2.bitwise_and(skeleton, pred_bin)) / skeleton_pixels)


def pair_prediction_files(pred_dir: str, mask_dir: str) -> Tuple[list, int]:
    """Match every ``<id>_pred.png`` of ``pred_dir`` with ``<id>_mask.png`` of ``mask_dir``.

    Returns ``((pred_path, mask_path, tile_id) list, number of unmatched predictions)``.
    """
    import glob

    predictions = sorted(glob.glob(os.path.join(pred_dir, "**", "*_pred.png"), recursive=True))
    pairs, unmatched = [], 0
    for pred_path in predictions:
        tile_id = os.path.basename(pred_path)[: -len("_pred.png")]
        mask_path = os.path.join(mask_dir, f"{tile_id}_mask.png")
        if os.path.isfile(mask_path):
            pairs.append((pred_path, mask_path, tile_id))
        else:
            unmatched += 1
    return pairs, unmatched
