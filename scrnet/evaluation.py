"""Evaluation of predicted road masks against reference labels.

Metrics of the paper, all computed at the native resolution of the labels with
``value > 128`` as foreground:

* **pixel level** (one confusion matrix accumulated over the whole test set):
  Precision, Recall, F1, overall Accuracy, MIoU and road IoU;
* **skeleton connectivity**: fraction of the reference centreline covered by the
  prediction (the centreline is Zhang-Suen thinned after a 5x5 elliptical
  dilation; tiles without a centreline are left out of the average);
* **topology** (mean over tiles): APLS (SpaceNet / van Etten et al., 2018),
  TOPO-F1 (RoadTracer-style node matching, 15 px vertex spacing, 5 px tolerance)
  and the Betti-0 / Betti-1 number errors.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict

import numpy as np

from .metrics import compute_topology_metrics
from .metrics.segmentation import align_to_reference, confusion_counts, pair_prediction_files, pixel_metrics, read_gray, skeleton_connectivity

PIXEL_KEYS = ("precision", "recall", "f1", "accuracy", "miou", "road_iou")
TOPOLOGY_KEYS = ("betti0_error", "betti1_error", "apls", "topo_precision", "topo_recall", "topo_f1")


def topology_metrics_of_files(pred_path: str, mask_path: str, compute_apls: bool) -> Dict[str, float]:
    """Per-tile topology metrics of one prediction / label pair."""
    label = read_gray(mask_path)
    prediction = align_to_reference(read_gray(pred_path), label)
    return compute_topology_metrics(prediction, label, compute_apls_flag=compute_apls)


def evaluate_predictions(
    pred_dir: str,
    mask_dir: str,
    *,
    compute_apls: bool = True,
    workers: int = 1,
) -> Dict[str, Any]:
    """Evaluate every ``<id>_pred.png`` of ``pred_dir`` against ``<id>_mask.png`` of ``mask_dir``.

    Args:
        compute_apls: APLS is by far the slowest metric; disable for a quick check.
        workers: processes used for the per-tile topology metrics.

    Returns:
        A dict with the metrics and the tile counts.
    """
    pairs, unmatched = pair_prediction_files(pred_dir, mask_dir)
    if not pairs:
        raise FileNotFoundError(f"no <id>_pred.png in {pred_dir} has a matching <id>_mask.png in {mask_dir}")

    tp = fp = fn = tn = 0
    connectivity = []
    for pred_path, mask_path, _ in pairs:
        prediction, label = read_gray(pred_path), read_gray(mask_path)
        counts = confusion_counts(prediction, label)
        tp, fp, fn, tn = (total + count for total, count in zip((tp, fp, fn, tn), counts))
        value = skeleton_connectivity(prediction, label)
        if value is not None:
            connectivity.append(value)

    topology_jobs = [(pred_path, mask_path, compute_apls) for pred_path, mask_path, _ in pairs]
    if workers > 1 and len(topology_jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            per_tile = list(pool.map(_topology_job, topology_jobs, chunksize=8))
    else:
        per_tile = [topology_metrics_of_files(*job) for job in topology_jobs]

    failed = [tile["error"] for tile in per_tile if "error" in tile]
    result: Dict[str, Any] = {"num_tiles": len(pairs), "num_unmatched": unmatched, "num_failed_tiles": len(failed)}
    if failed:
        result["failed_tiles"] = failed[:10]
    result.update(pixel_metrics(tp, fp, fn, tn))
    result["connectivity"] = float(np.mean(connectivity)) if connectivity else float("nan")
    result["connectivity_tiles"] = len(connectivity)
    # topology.py also reports a connectivity of its own (skeletonize-based); the
    # connectivity of the paper is the Zhang-Suen one computed above.
    for key in TOPOLOGY_KEYS:
        values = [tile[key] for tile in per_tile if key in tile]
        if values:
            result[key] = float(np.mean(values))
    return result


def _topology_job(job):
    try:
        return topology_metrics_of_files(*job)
    except Exception as error:  # a single broken tile must not discard the whole evaluation
        return {"error": f"{job[0]}: {error}"}


def format_report(metrics: Dict[str, Any]) -> str:
    """Human-readable summary."""
    lines = [
        f"Tiles: {metrics['num_tiles']} evaluated"
        + (f" ({metrics['num_unmatched']} predictions without a label skipped)" if metrics.get("num_unmatched") else ""),
        "Pixel   : "
        + "  ".join(f"{key} {metrics[key]:.4f}" for key in PIXEL_KEYS),
        f"Topology: connectivity {metrics['connectivity']:.4f} ({metrics['connectivity_tiles']} tiles with roads)",
    ]
    extra = [f"{key} {metrics[key]:.4f}" for key in ("apls", "topo_f1", "topo_precision", "topo_recall") if key in metrics]
    extra += [f"{key} {metrics[key]:.2f}" for key in ("betti0_error", "betti1_error") if key in metrics]
    if extra:
        lines.append("          " + "  ".join(extra))
    return "\n".join(lines)
