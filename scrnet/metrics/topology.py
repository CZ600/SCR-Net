#!/usr/bin/env python3
"""Topological evaluation metrics for road segmentation.

Implements APLS (Average Path Length Similarity), Betti number error,
and skeleton-based connectivity to address topological evaluation
requirements for road network segmentation.
"""

import numpy as np
import cv2
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .apls import compute_standard_apls


def _ensure_binary(mask: np.ndarray) -> np.ndarray:
    """Convert a mask of any dtype to a boolean binary array.

    Robust to being called repeatedly on already-binary data: an input that
    only contains {0, 1} (or True/False) is treated as already binary (``> 0``),
    so re-thresholding never discards foreground. Multi-level inputs are
    thresholded by dtype: integer types use ``> 128``, floats use ``> 0.5``,
    everything else falls back to a boolean cast.
    """
    arr = np.asarray(mask)
    finite = arr[np.isfinite(arr)] if np.issubdtype(arr.dtype, np.floating) else arr
    if finite.size and ((finite == 0) | (finite == 1)).all():
        # Already binary (0/1, or True/False) regardless of dtype.
        return arr > 0
    if arr.dtype == bool:
        return arr
    if np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.unsignedinteger):
        return arr > 128
    if np.issubdtype(arr.dtype, np.floating):
        return arr > 0.5
    return arr.astype(bool)


def _skeletonize_mask(binary: np.ndarray) -> np.ndarray:
    """Skeletonize a binary mask to 1-pixel-wide centerline."""
    return skeletonize(binary.astype(np.uint8)).astype(np.uint8)


def compute_connectivity(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute skeleton-based connectivity ratio.

    Thins GT mask to a centerline, then measures what fraction of GT
    centerline pixels are covered by the prediction.
    """
    pred_bin = _ensure_binary(pred_mask).astype(np.uint8)
    gt_bin = _ensure_binary(gt_mask).astype(np.uint8)

    gt_skel = _skeletonize_mask(gt_bin)
    gt_pixels = np.count_nonzero(gt_skel)
    if gt_pixels == 0:
        return 1.0

    matched = np.count_nonzero(gt_skel & pred_bin)
    return float(matched / gt_pixels)


def compute_betti_numbers(binary_mask: np.ndarray) -> tuple:
    """Compute Betti numbers β₀ (connected components) and β₁ (holes).

    For a 2D binary image:
      β₀ = number of foreground connected components (8-connectivity)
      β₁ = number of holes (background components enclosed by foreground)
    """
    mask = _ensure_binary(binary_mask).astype(np.uint8)

    _, num_components = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))

    filled = ndimage.binary_fill_holes(mask).astype(np.uint8)
    hole_region = filled & ~mask
    _, num_holes = ndimage.label(hole_region, structure=np.ones((3, 3), dtype=int))

    return int(num_components), int(num_holes)


def compute_betti_error(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple:
    """Compute absolute Betti number errors |β_pred - β_gt|.

    Returns:
        (β₀_error, β₁_error)
    """
    b0_pred, b1_pred = compute_betti_numbers(pred_mask)
    b0_gt, b1_gt = compute_betti_numbers(gt_mask)
    return abs(b0_pred - b0_gt), abs(b1_pred - b1_gt)


def compute_apls(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    num_sample_pairs: int = 50,
    max_search_radius: float = 15.0,
    segment_length: float = 50.0,
    min_path_length: float = 1.0,
    min_spur_length: float = 0.0,
) -> float:
    """Compute standard bidirectional Average Path Length Similarity (APLS).

    Delegates to :func:`apls_standard.compute_standard_apls` (SpaceNet /
    van Etten et al., 2018): topological skeleton graph extraction, symmetric
    ``GT <-> Pred`` shortest-path evaluation, and bounded edge-projection
    snapping within ``max_search_radius`` pixels.

    Args:
        pred_mask: Predicted binary road mask.
        gt_mask: Ground truth binary road mask.
        num_sample_pairs: Retained for API compatibility (unused; all connected
            topological control-node pairs are evaluated deterministically).
        max_search_radius: Max Euclidean pixel distance (``snap_radius``) to
            snap control nodes onto the opposite graph's edges.
        segment_length: Arc-length spacing (pixels) for intermediate control
            nodes along long road edges.
        min_path_length: Minimum shortest-path length (pixels) for a pair to
            be evaluated.
        min_spur_length: Optional dead-end skeleton spur pruning threshold.

    Returns:
        APLS score in [0, 1]. Higher is better.
    """
    del num_sample_pairs  # deterministic all-pairs topological evaluation
    return compute_standard_apls(
        pred_mask,
        gt_mask,
        snap_radius=float(max_search_radius),
        segment_length=float(segment_length),
        min_path_length=float(min_path_length),
        min_spur_length=float(min_spur_length),
    )


def _sample_skeleton_vertices(skeleton: np.ndarray, spacing: float = 15.0) -> np.ndarray:
    """Sample vertices along a 1-pixel-wide skeleton at approximately equal
    arc-length intervals.

    Walks each connected component of the skeleton graph pixel-by-pixel along
    8-connectivity, emitting one vertex every ``spacing`` pixels of accumulated
    path length (diagonal steps count as sqrt(2)). The first pixel of each
    component is always emitted so that small isolated skeletons still
    contribute a vertex.

    Args:
        skeleton: Binary skeleton (foreground > 0).
        spacing: Target spacing between consecutive sampled vertices, in pixels.

    Returns:
        (N, 2) int array of (row, col) sampled vertex coordinates. Empty if the
        skeleton has no foreground pixels.
    """
    skel = skeleton > 0
    if not np.any(skel):
        return np.empty((0, 2), dtype=np.int64)

    structure = np.ones((3, 3), dtype=int)
    labeled, n = ndimage.label(skel, structure=structure)
    if n == 0:
        return np.empty((0, 2), dtype=np.int64)

    vertices: list = []
    for comp_id in range(1, n + 1):
        ys, xs = np.where(labeled == comp_id)
        if ys.size == 0:
            continue

        idx_of = {(int(y), int(x)): i for i, (y, x) in enumerate(zip(ys.tolist(), xs.tolist()))}
        visited = np.zeros(ys.size, dtype=bool)
        starts = list(range(ys.size))
        # Local neighbor offsets (8-connectivity): (dr, dc, step_length)
        offsets = [(-1, -1, 1.4142), (-1, 0, 1.0), (-1, 1, 1.4142),
                   (0, -1, 1.0), (0, 1, 1.0),
                   (1, -1, 1.4142), (1, 0, 1.0), (1, 1, 1.4142)]

        comp_emitted = False
        for s in starts:
            if visited[s]:
                continue
            # DFS walk along the skeleton strand starting at index s.
            stack = [s]
            visited[s] = True
            acc = 0.0
            # Emit the start vertex of this strand.
            vertices.append((int(ys[s]), int(xs[s])))
            comp_emitted = True

            while stack:
                i = stack[-1]
                y0, x0 = int(ys[i]), int(xs[i])
                # Find the first unvisited 8-neighbor belonging to this component.
                advanced = False
                for dr, dc, step in offsets:
                    key = (y0 + dr, x0 + dc)
                    ni = idx_of.get(key)
                    if ni is not None and not visited[ni]:
                        visited[ni] = True
                        stack.append(ni)
                        acc += step
                        if acc >= spacing:
                            vertices.append((int(ys[ni]), int(xs[ni])))
                            acc = 0.0
                        advanced = True
                        break
                if not advanced:
                    stack.pop()

        # Guarantee at least one vertex per component (covers the rare case of
        # a component made only of already-visited pixels due to label quirks).
        if not comp_emitted:
            vertices.append((int(ys[0]), int(xs[0])))

    if not vertices:
        return np.empty((0, 2), dtype=np.int64)
    return np.asarray(vertices, dtype=np.int64)


def compute_topo_f1(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    sample_spacing: float = 15.0,
    tolerance: float = 5.0,
) -> dict:
    """Compute node-matching TOPO Precision / Recall / F1.

    Follows the RoadTracer / Sat2Graph node-matching idea: sample vertices at
    fixed arc-length spacing on each skeleton, then match predicted vertices to
    ground-truth vertices (and vice versa) within a Euclidean tolerance buffer.

        Recall    = fraction of GT vertices   with a predicted vertex within tol
        Precision = fraction of pred vertices with a GT       vertex within tol
        F1        = harmonic mean of Precision and Recall

    Args:
        pred_mask: Predicted binary road mask.
        gt_mask: Ground truth binary road mask.
        sample_spacing: Vertex sampling spacing L_s along skeletons (pixels).
        tolerance: Matching tolerance tau (pixels); a vertex counts as matched
            if its nearest neighbor on the other skeleton is within this radius.

    Returns:
        Dict with keys: topo_precision, topo_recall, topo_f1 (floats in [0, 1];
        NaN only if both sides are empty).
    """
    pred_bin = _ensure_binary(pred_mask)
    gt_bin = _ensure_binary(gt_mask)

    pred_skel = _skeletonize_mask(pred_bin)
    gt_skel = _skeletonize_mask(gt_bin)

    v_pred = _sample_skeleton_vertices(pred_skel, sample_spacing)
    v_gt = _sample_skeleton_vertices(gt_skel, sample_spacing)

    n_pred = v_pred.shape[0]
    n_gt = v_gt.shape[0]

    # Both empty -> nothing to compare; conventionally a perfect match.
    if n_pred == 0 and n_gt == 0:
        return {"topo_precision": 1.0, "topo_recall": 1.0, "topo_f1": 1.0}
    # One side empty, the other not -> all matches fail.
    if n_pred == 0 or n_gt == 0:
        return {"topo_precision": 0.0, "topo_recall": 0.0, "topo_f1": 0.0}

    tree_pred = cKDTree(v_pred)
    tree_gt = cKDTree(v_gt)

    # Recall: how many GT vertices have a predicted vertex within tolerance.
    dist_gt_to_pred, _ = tree_pred.query(v_gt, k=1)
    matched_gt = float(np.count_nonzero(dist_gt_to_pred <= tolerance))
    recall = matched_gt / n_gt

    # Precision: how many predicted vertices have a GT vertex within tolerance.
    dist_pred_to_gt, _ = tree_gt.query(v_pred, k=1)
    matched_pred = float(np.count_nonzero(dist_pred_to_gt <= tolerance))
    precision = matched_pred / n_pred

    denom = precision + recall
    f1 = (2.0 * precision * recall / denom) if denom > 0 else 0.0

    return {
        "topo_precision": float(precision),
        "topo_recall": float(recall),
        "topo_f1": float(f1),
    }


def compute_topology_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    compute_apls_flag: bool = True,
    apls_sample_pairs: int = 50,
    topo_sample_spacing: float = 15.0,
    topo_tolerance: float = 5.0,
    apls_snap_radius: float = 15.0,
    apls_segment_length: float = 50.0,
) -> dict:
    """Compute all topological metrics for a single prediction-GT pair.

    Args:
        pred_mask: Predicted binary road mask.
        gt_mask: Ground truth binary road mask.
        compute_apls_flag: Whether to compute APLS (expensive).
        apls_sample_pairs: Legacy compatibility parameter (unused by standard APLS).
        topo_sample_spacing: Vertex sampling spacing L_s for TOPO-F1 (pixels).
        topo_tolerance: Matching tolerance tau for TOPO-F1 (pixels).
        apls_snap_radius: Snap radius (pixels) for standard APLS.
        apls_segment_length: Edge subdivision spacing (pixels) for standard APLS.

    Returns:
        Dict with keys: connectivity, betti0_error, betti1_error, apls (opt),
        topo_precision, topo_recall, topo_f1
    """
    # NOTE: do NOT pre-threshold the masks here. Each sub-function calls
    # _ensure_binary() internally; converting to {0,1} uint8 here would make
    # that second call drop all foreground (values of 1 are <= 128), yielding
    # bogus perfect scores for every input. Pass the raw masks through instead.
    connectivity = compute_connectivity(pred_mask, gt_mask)
    b0_err, b1_err = compute_betti_error(pred_mask, gt_mask)

    result = {
        "connectivity": connectivity,
        "betti0_error": b0_err,
        "betti1_error": b1_err,
    }

    if compute_apls_flag:
        result["apls"] = compute_apls(
            pred_mask,
            gt_mask,
            num_sample_pairs=apls_sample_pairs,
            max_search_radius=apls_snap_radius,
            segment_length=apls_segment_length,
        )

    result.update(compute_topo_f1(
        pred_mask, gt_mask,
        sample_spacing=topo_sample_spacing,
        tolerance=topo_tolerance,
    ))

    return result


def compute_topology_metrics_batch(
    pred_masks: list,
    gt_masks: list,
    compute_apls_flag: bool = True,
    apls_sample_pairs: int = 50,
    topo_sample_spacing: float = 15.0,
    topo_tolerance: float = 5.0,
    apls_snap_radius: float = 15.0,
    apls_segment_length: float = 50.0,
) -> dict:
    """Compute average topological metrics over a batch of prediction-GT pairs.

    Args:
        pred_masks: List of predicted binary masks (numpy arrays).
        gt_masks: List of ground truth binary masks (numpy arrays).
        compute_apls_flag: Whether to compute APLS (expensive).
        apls_sample_pairs: Legacy compatibility parameter (unused by standard APLS).
        topo_sample_spacing: Vertex sampling spacing L_s for TOPO-F1 (pixels).
        topo_tolerance: Matching tolerance tau for TOPO-F1 (pixels).
        apls_snap_radius: Snap radius (pixels) for standard APLS.
        apls_segment_length: Edge subdivision spacing (pixels) for standard APLS.

    Returns:
        Dict with averaged metric values.
    """
    assert len(pred_masks) == len(gt_masks)

    all_connectivity = []
    all_betti0 = []
    all_betti1 = []
    all_apls = []
    all_topo_p = []
    all_topo_r = []
    all_topo_f1 = []

    for pred, gt in zip(pred_masks, gt_masks):
        metrics = compute_topology_metrics(
            pred, gt,
            compute_apls_flag=compute_apls_flag,
            apls_sample_pairs=apls_sample_pairs,
            topo_sample_spacing=topo_sample_spacing,
            topo_tolerance=topo_tolerance,
            apls_snap_radius=apls_snap_radius,
            apls_segment_length=apls_segment_length,
        )
        all_connectivity.append(metrics["connectivity"])
        all_betti0.append(metrics["betti0_error"])
        all_betti1.append(metrics["betti1_error"])
        if "apls" in metrics:
            all_apls.append(metrics["apls"])
        all_topo_p.append(metrics["topo_precision"])
        all_topo_r.append(metrics["topo_recall"])
        all_topo_f1.append(metrics["topo_f1"])

    result = {
        "connectivity": float(np.mean(all_connectivity)) if all_connectivity else 0.0,
        "betti0_error": float(np.mean(all_betti0)) if all_betti0 else 0.0,
        "betti1_error": float(np.mean(all_betti1)) if all_betti1 else 0.0,
    }
    if all_apls:
        result["apls"] = float(np.mean(all_apls))
    result["topo_precision"] = float(np.mean(all_topo_p)) if all_topo_p else 0.0
    result["topo_recall"] = float(np.mean(all_topo_r)) if all_topo_r else 0.0
    result["topo_f1"] = float(np.mean(all_topo_f1)) if all_topo_f1 else 0.0

    return result
