"""Pixel metrics over a whole split, threshold sweeps and topological metrics.

* :class:`GlobalBinaryConfusionMatrix` accumulates the road / background confusion
  counts over an entire validation or test set, so that IoU, precision and recall
  are dataset-level quantities rather than averages of per-batch values.
* :class:`ThresholdSweepTracker` maintains one confusion matrix per probability
  threshold and reports the metrics at each of them in a single pass, which shows
  how sensitive a model is to the decision threshold.
* :func:`evaluate_topology_batch` delegates to the topological metrics of the paper
  (:mod:`scrnet.metrics`): APLS, skeleton connectivity, Betti errors and TOPO-F1.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch

from ..metrics import compute_topology_metrics_batch


class GlobalBinaryConfusionMatrix:
    """Exact dataset-level binary confusion matrix."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.tp: int = 0
        self.fp: int = 0
        self.fn: int = 0
        self.tn: int = 0

    def update(self, pred_bin: torch.Tensor, target_bin: torch.Tensor) -> None:
        p = pred_bin.bool()
        t = target_bin.bool()
        self.tp += int((p & t).sum().item())
        self.fp += int((p & (~t)).sum().item())
        self.fn += int(((~p) & t).sum().item())
        self.tn += int(((~p) & (~t)).sum().item())

    def update_numpy(self, pred_bin: np.ndarray, target_bin: np.ndarray) -> None:
        p = pred_bin.astype(bool)
        t = target_bin.astype(bool)
        self.tp += int(np.logical_and(p, t).sum())
        self.fp += int(np.logical_and(p, ~t).sum())
        self.fn += int(np.logical_and(~p, t).sum())
        self.tn += int(np.logical_and(~p, ~t).sum())

    def compute(self) -> Dict[str, float]:
        eps = 1e-12
        tp, fp, fn, tn = float(self.tp), float(self.fp), float(self.fn), float(self.tn)
        road_union = tp + fp + fn
        bg_union = tn + fp + fn
        road_iou = tp / road_union if road_union > 0 else 0.0
        bg_iou = tn / bg_union if bg_union > 0 else 0.0
        miou = 0.5 * (road_iou + bg_iou)
        precision = tp / (tp + fp + eps) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn + eps) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn + eps) if (2.0 * tp + fp + fn) > 0 else 0.0
        total = tp + fp + fn + tn
        acc = (tp + tn) / total if total > 0 else 0.0
        return {
            "road_iou": float(road_iou),
            "bg_iou": float(bg_iou),
            "miou": float(miou),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "accuracy": float(acc),
            "tp": int(self.tp),
            "fp": int(self.fp),
            "fn": int(self.fn),
            "tn": int(self.tn),
        }


class ThresholdSweepTracker:
    """Simultaneous global confusion matrices over a grid of probability thresholds."""

    def __init__(self, thresholds: Sequence[float] = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)):
        self.thresholds = sorted(set(round(float(t), 4) for t in thresholds) | {0.5})
        self.cms = {t: GlobalBinaryConfusionMatrix() for t in self.thresholds}

    def reset(self) -> None:
        for cm in self.cms.values():
            cm.reset()

    @torch.no_grad()
    def update(self, prob_fg: torch.Tensor, target_bin: torch.Tensor) -> None:
        """
        Args:
            prob_fg: (B, 1, H, W) or (B, H, W) float foreground probabilities in [0, 1].
            target_bin: matching shape integer/bool ground truth.
        """
        p = prob_fg.detach()
        t = target_bin.detach().bool()
        if p.ndim == 4 and p.shape[1] == 1:
            p = p.squeeze(1)
        if t.ndim == 4 and t.shape[1] == 1:
            t = t.squeeze(1)
        for thr, cm in self.cms.items():
            cm.update(p >= thr, t)

    def summarize(self) -> Dict[str, object]:
        """Metrics at every threshold (``sweep``), at 0.5 (``at_0.5``) and at the best one."""
        per_thr: Dict[float, Dict[str, float]] = {}
        best_thr = 0.5
        best_iou = -1.0
        for thr in self.thresholds:
            m = self.cms[thr].compute()
            per_thr[thr] = m
            if m["road_iou"] > best_iou:
                best_iou = m["road_iou"]
                best_thr = thr

        at_05 = per_thr[0.5]
        return {
            "at_0.5": at_05,
            "best_threshold": float(best_thr),
            "best_road_iou": float(per_thr[best_thr]["road_iou"]),
            "best_miou": float(per_thr[best_thr]["miou"]),
            "best_f1": float(per_thr[best_thr]["f1"]),
            "sweep": {f"{thr:.2f}": m for thr, m in per_thr.items()},
        }


def evaluate_topology_batch(
    pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray],
    compute_apls: bool = True,
) -> Dict[str, float]:
    """Topological metrics of a set of masks: connectivity, Betti-0 / Betti-1 errors,
    APLS and TOPO-F1, averaged over the set (see :mod:`scrnet.metrics`)."""
    return compute_topology_metrics_batch(
        pred_masks=pred_masks,
        gt_masks=gt_masks,
        compute_apls_flag=compute_apls,
    )
