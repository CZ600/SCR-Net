#!/usr/bin/env python3
"""Standard bidirectional SpaceNet / van Etten APLS implementation.

Implements Average Path Length Similarity (APLS; van Etten et al., 2018) for
2-D binary road masks on pixel coordinates:

1. Skeletonize both prediction and ground-truth masks to 1-pixel centerlines.
2. Convert each skeleton into a topological road graph (merging 8-connected
   junction clusters, handling pure closed loops, and subdividing long edges
   every ``segment_length`` pixels to place intermediate control nodes).
3. Evaluate shortest-path similarity symmetrically in both directions:
   - GT -> Pred (penalizes missed roads, broken connectivity, and detours)
   - Pred -> GT (penalizes spurious false-positive roads and shortcuts)
4. Snap each source control node onto the nearest point on any target graph
   edge within ``snap_radius`` pixels (splitting that target edge at the exact
   projected arc-length offset); nodes without a target match within
   ``snap_radius`` incur a full path-difference penalty of 1.0 (similarity 0.0).
5. Aggregate symmetrically: ``APLS = 0.5 * (APLS_{GT->Pred} + APLS_{Pred->GT})``.

Edge cases (empty masks):
- Both GT and Pred empty -> 1.0
- One empty, the other non-empty -> 0.0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import networkx as nx
import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix, csgraph, lil_matrix
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize


def _ensure_binary(mask: np.ndarray) -> np.ndarray:
    """Convert an arbitrary mask array to a boolean binary array."""
    arr = np.asarray(mask)
    if arr.dtype == bool:
        return arr
    finite = arr[np.isfinite(arr)] if np.issubdtype(arr.dtype, np.floating) else arr
    if finite.size and ((finite == 0) | (finite == 1)).all():
        return arr > 0
    if np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.unsignedinteger):
        return arr > 128
    if np.issubdtype(arr.dtype, np.floating):
        return arr > 0.5
    return arr.astype(bool)


def _polyline_cumlen(pts: np.ndarray) -> np.ndarray:
    """Cumulative Euclidean arc-length along an (M, 2) polyline."""
    if len(pts) <= 1:
        return np.zeros(len(pts), dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    return np.concatenate(([0.0], np.cumsum(seg_lens)))


def _prune_short_spurs(skel: np.ndarray, min_spur_length: float) -> np.ndarray:
    """Iteratively remove dead-end skeleton spurs shorter than ``min_spur_length``."""
    if min_spur_length <= 0.0 or not np.any(skel):
        return skel
    skel = skel.copy()
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    while True:
        deg = cv2.filter2D(skel.astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT) * skel
        endpoints = np.argwhere(deg == 1)
        if len(endpoints) == 0:
            break
        removed_any = False
        for r0, c0 in endpoints:
            if not skel[r0, c0]:
                continue
            path = [(int(r0), int(c0))]
            length = 0.0
            curr = (int(r0), int(c0))
            prev = None
            hit_junction = False
            while True:
                r, c = curr
                nbrs = [
                    (r + dr, c + dc)
                    for dr in (-1, 0, 1)
                    for dc in (-1, 0, 1)
                    if not (dr == 0 and dc == 0)
                    and 0 <= r + dr < skel.shape[0]
                    and 0 <= c + dc < skel.shape[1]
                    and skel[r + dr, c + dc]
                    and (r + dr, c + dc) != prev
                ]
                if len(nbrs) != 1:
                    if len(nbrs) >= 2:
                        hit_junction = True
                    break
                nxt = nbrs[0]
                step = float(np.hypot(nxt[0] - r, nxt[1] - c))
                if length + step >= min_spur_length:
                    length += step
                    break
                if deg[nxt] >= 3:
                    hit_junction = True
                    length += step
                    break
                length += step
                path.append(nxt)
                prev, curr = curr, nxt
            if hit_junction and length < min_spur_length:
                for pr, pc in path:
                    skel[pr, pc] = False
                removed_any = True
        if not removed_any:
            break
    return skel


def _subdivide_edge_polyline(
    pts: np.ndarray,
    segment_length: float,
) -> List[np.ndarray]:
    """Split an edge polyline into sub-polylines of length <= ``segment_length``."""
    cum = _polyline_cumlen(pts)
    total = float(cum[-1])
    if segment_length <= 0.0 or total <= segment_length:
        return [pts]

    n_segs = int(np.ceil(total / segment_length))
    targets = [total * k / n_segs for k in range(1, n_segs)]

    sub_polylines: List[np.ndarray] = []
    cur_pts: List[np.ndarray] = [pts[0]]
    seg_idx = 0

    for t_len in targets:
        while seg_idx < len(cum) - 2 and cum[seg_idx + 1] < t_len:
            seg_idx += 1
            cur_pts.append(pts[seg_idx])

        s0, s1 = cum[seg_idx], cum[seg_idx + 1]
        alpha = (t_len - s0) / (s1 - s0) if s1 > s0 else 0.0
        alpha = float(np.clip(alpha, 0.0, 1.0))
        split_pt = pts[seg_idx] + alpha * (pts[seg_idx + 1] - pts[seg_idx])

        cur_pts.append(split_pt)
        sub_polylines.append(np.asarray(cur_pts, dtype=np.float64))
        cur_pts = [split_pt]

    while seg_idx < len(pts) - 1:
        seg_idx += 1
        cur_pts.append(pts[seg_idx])
    sub_polylines.append(np.asarray(cur_pts, dtype=np.float64))
    return sub_polylines


def extract_road_graph(
    binary_mask: np.ndarray,
    segment_length: float = 50.0,
    min_spur_length: float = 0.0,
) -> nx.MultiGraph:
    """Extract a topological road MultiGraph from a binary road mask.

    Nodes store ``pos=(row, col)``; edges store ``weight`` (Euclidean arc length)
    and ``pts`` (``(M, 2)`` float64 polyline coordinates).
    """
    mask = _ensure_binary(binary_mask)
    if not np.any(mask):
        return nx.MultiGraph()

    skel = skeletonize(mask.astype(np.uint8)).astype(bool)
    if min_spur_length > 0.0:
        skel = _prune_short_spurs(skel, min_spur_length)
    if not np.any(skel):
        return nx.MultiGraph()

    h, w = skel.shape
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = cv2.filter2D(skel.astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT) * skel

    pixel_to_node: Dict[Tuple[int, int], int] = {}
    node_pos: Dict[int, np.ndarray] = {}
    next_nid = 0

    # 1. Junction clusters (deg >= 3) merged by 8-connectivity
    struct8 = np.ones((3, 3), dtype=int)
    junc_labels, n_junc = ndimage.label(deg >= 3, structure=struct8)
    for cid in range(1, n_junc + 1):
        ys, xs = np.where(junc_labels == cid)
        centroid = np.array([float(np.mean(ys)), float(np.mean(xs))], dtype=np.float64)
        node_pos[next_nid] = centroid
        for y, x in zip(ys.tolist(), xs.tolist()):
            pixel_to_node[(y, x)] = next_nid
        next_nid += 1

    # 2. Endpoints (deg == 1)
    ep_ys, ep_xs = np.where(deg == 1)
    for y, x in zip(ep_ys.tolist(), ep_xs.tolist()):
        pixel_to_node[(y, x)] = next_nid
        node_pos[next_nid] = np.array([float(y), float(x)], dtype=np.float64)
        next_nid += 1

    # 3. Pure closed loops (components with no deg != 2 pixels): inject 2 antipodal nodes
    comp_labels, n_comp = ndimage.label(skel, structure=struct8)
    for cid in range(1, n_comp + 1):
        ys, xs = np.where(comp_labels == cid)
        if len(ys) < 3:
            continue
        if any((int(y), int(x)) in pixel_to_node for y, x in zip(ys, xs)):
            continue
        pts_c = np.stack([ys, xs], axis=1).astype(np.float64)
        p0_idx = 0
        dists = np.sum((pts_c - pts_c[p0_idx]) ** 2, axis=1)
        p1_idx = int(np.argmax(dists))
        for idx in (p0_idx, p1_idx):
            coord = (int(ys[idx]), int(xs[idx]))
            if coord not in pixel_to_node:
                pixel_to_node[coord] = next_nid
                node_pos[next_nid] = np.array([float(coord[0]), float(coord[1])], dtype=np.float64)
                next_nid += 1

    def _nbrs8(r: int, c: int) -> List[Tuple[int, int]]:
        out = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and skel[nr, nc]:
                    out.append((nr, nc))
        return out

    raw_edges: List[Tuple[int, int, np.ndarray]] = []
    added_direct = set()
    visited_deg2 = set()

    # 4a. Direct node-to-node edges (no intervening deg==2 pixels)
    for p, u in pixel_to_node.items():
        for q in _nbrs8(*p):
            v = pixel_to_node.get(q)
            if v is not None and u != v:
                key = (min(u, v), max(u, v))
                if key not in added_direct:
                    added_direct.add(key)
                    pts = np.vstack([node_pos[u], node_pos[v]])
                    raw_edges.append((u, v, pts))

    # 4b. Walk deg==2 strands starting from every node pixel
    for p, u in pixel_to_node.items():
        for q in _nbrs8(*p):
            if q in pixel_to_node or q in visited_deg2:
                continue
            # Walk strand p -> q -> ... -> end_pixel
            visited_deg2.add(q)
            strand = [node_pos[u], np.array([float(q[0]), float(q[1])], dtype=np.float64)]
            prev = p
            curr = q
            end_node: Optional[int] = None
            while True:
                cand = [n for n in _nbrs8(*curr) if n != prev]
                if not cand:
                    break
                # Prefer continuing along unvisited deg==2 or hitting a node
                nxt = None
                for c_px in cand:
                    if c_px in pixel_to_node:
                        nxt = c_px
                        break
                if nxt is None:
                    for c_px in cand:
                        if c_px not in visited_deg2:
                            nxt = c_px
                            break
                if nxt is None:
                    nxt = cand[0]

                if nxt in pixel_to_node:
                    end_node = pixel_to_node[nxt]
                    strand.append(node_pos[end_node])
                    break
                if nxt in visited_deg2:
                    break
                visited_deg2.add(nxt)
                strand.append(np.array([float(nxt[0]), float(nxt[1])], dtype=np.float64))
                prev, curr = curr, nxt

            if end_node is not None:
                pts = np.asarray(strand, dtype=np.float64)
                arc_len = float(_polyline_cumlen(pts)[-1])
                # Drop tiny 2x2 junction corner triangles that form trivial self-loops
                if u == end_node and arc_len <= 6.0:
                    continue
                raw_edges.append((u, end_node, pts))

    # 5. Build MultiGraph and subdivide long edges for control nodes
    G = nx.MultiGraph()
    for nid, pos in node_pos.items():
        G.add_node(nid, pos=pos)

    for u, v, pts in raw_edges:
        sub_polys = _subdivide_edge_polyline(pts, segment_length)
        if len(sub_polys) == 1:
            w_len = float(_polyline_cumlen(sub_polys[0])[-1])
            if w_len > 0.0:
                G.add_edge(u, v, weight=w_len, pts=sub_polys[0])
        else:
            prev_nid = u
            for idx, sp in enumerate(sub_polys):
                if idx < len(sub_polys) - 1:
                    mid_nid = next_nid
                    next_nid += 1
                    G.add_node(mid_nid, pos=sp[-1].copy())
                    curr_nid = mid_nid
                else:
                    curr_nid = v
                w_len = float(_polyline_cumlen(sp)[-1])
                if w_len > 0.0:
                    G.add_edge(prev_nid, curr_nid, weight=w_len, pts=sp)
                prev_nid = curr_nid

    return G


@dataclass
class _EdgeIndex:
    """Spatial index over target graph polyline vertices for fast snapping."""
    tree: Optional[cKDTree]
    pt_to_seg: List[Tuple[Tuple[int, int, int], int]]
    edge_data: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]]


def _build_edge_index(G: nx.MultiGraph) -> _EdgeIndex:
    all_pts: List[np.ndarray] = []
    pt_to_seg: List[Tuple[Tuple[int, int, int], int]] = []
    edge_data: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}

    for u, v, k, data in G.edges(keys=True, data=True):
        pts = data["pts"]
        u_pos = G.nodes[u]["pos"]
        v_pos = G.nodes[v]["pos"]
        # Ensure pts[0] corresponds to u and pts[-1] corresponds to v
        if u != v and np.sum((pts[0] - u_pos) ** 2) > np.sum((pts[0] - v_pos) ** 2):
            pts = pts[::-1]
        cum = _polyline_cumlen(pts)
        ekey = (u, v, k)
        edge_data[ekey] = (pts, cum)
        for si in range(len(pts) - 1):
            all_pts.append(pts[si])
            pt_to_seg.append((ekey, si))
        all_pts.append(pts[-1])
        pt_to_seg.append((ekey, max(0, len(pts) - 2)))

    if not all_pts:
        return _EdgeIndex(tree=None, pt_to_seg=[], edge_data={})

    arr = np.asarray(all_pts, dtype=np.float64)
    return _EdgeIndex(tree=cKDTree(arr), pt_to_seg=pt_to_seg, edge_data=edge_data)


def _snap_and_split_target(
    G_src: nx.MultiGraph,
    G_tgt: nx.MultiGraph,
    snap_radius: float,
) -> Tuple[nx.MultiGraph, Dict[int, int]]:
    """Snap every node of ``G_src`` onto ``G_tgt`` within ``snap_radius``.

    Returns:
        ``(G_tgt_augmented, src_to_tgt_node_map)``.
    """
    G_aug = G_tgt.copy()
    if G_src.number_of_nodes() == 0 or G_tgt.number_of_edges() == 0:
        return G_aug, {}

    eidx = _build_edge_index(G_tgt)
    if eidx.tree is None:
        return G_aug, {}

    snap_map: Dict[int, int] = {}
    # edge_key -> list of (arc_offset, src_nid, proj_pt)
    edge_splits: Dict[Tuple[int, int, int], List[Tuple[float, int, np.ndarray]]] = {}

    # Query radius includes a 4.0px margin to cover skeleton step lengths and
    # junction-cluster centroid offsets.
    query_r = snap_radius + 4.0

    for src_nid, data in G_src.nodes(data=True):
        p = data["pos"]
        cand_indices = eidx.tree.query_ball_point(p, r=query_r)
        if not cand_indices:
            continue

        seen_segs = set()
        best_dist = float("inf")
        best_match: Optional[Tuple[Tuple[int, int, int], float, np.ndarray]] = None

        for ci in cand_indices:
            ekey, si = eidx.pt_to_seg[ci]
            if (ekey, si) in seen_segs:
                continue
            seen_segs.add((ekey, si))

            pts, cum = eidx.edge_data[ekey]
            a = pts[si]
            b = pts[si + 1]
            ab = b - a
            ab2 = float(ab[0] * ab[0] + ab[1] * ab[1])
            if ab2 > 0.0:
                t = float(np.dot(p - a, ab) / ab2)
                t = max(0.0, min(1.0, t))
            else:
                t = 0.0
            proj = a + t * ab
            dist = float(np.hypot(p[0] - proj[0], p[1] - proj[1]))
            if dist < best_dist:
                best_dist = dist
                seg_len = float(cum[si + 1] - cum[si])
                arc_s = float(cum[si] + t * seg_len)
                best_match = (ekey, arc_s, proj)

        if best_match is None or best_dist > snap_radius:
            continue

        ekey, arc_s, proj = best_match
        u, v, _k = ekey
        _, cum = eidx.edge_data[ekey]
        total_len = float(cum[-1])

        if arc_s <= 1e-6:
            snap_map[src_nid] = u
        elif arc_s >= total_len - 1e-6:
            snap_map[src_nid] = v
        else:
            edge_splits.setdefault(ekey, []).append((arc_s, src_nid, proj))

    next_nid = max(G_aug.nodes(), default=-1) + 1
    for ekey, splits in edge_splits.items():
        u, v, k = ekey
        _, cum = eidx.edge_data[ekey]
        total_len = float(cum[-1])
        G_aug.remove_edge(u, v, key=k)

        splits.sort(key=lambda item: item[0])
        prev_nid = u
        prev_s = 0.0
        for arc_s, src_nid, proj in splits:
            if arc_s - prev_s <= 1e-6:
                snap_map[src_nid] = prev_nid
                continue
            new_nid = next_nid
            next_nid += 1
            G_aug.add_node(new_nid, pos=proj)
            G_aug.add_edge(prev_nid, new_nid, weight=arc_s - prev_s)
            snap_map[src_nid] = new_nid
            prev_nid = new_nid
            prev_s = arc_s

        rem = total_len - prev_s
        if rem > 1e-6:
            G_aug.add_edge(prev_nid, v, weight=rem)
        elif prev_nid != v:
            # Zero-length merge to v
            G_aug.add_edge(prev_nid, v, weight=1e-6)

    return G_aug, snap_map


def _graph_to_csr(G: nx.MultiGraph) -> Tuple[csr_matrix, List[int], Dict[int, int]]:
    """Convert MultiGraph to symmetric CSR adjacency keeping minimum edge weight."""
    nodes = list(G.nodes())
    n = len(nodes)
    nid_to_idx = {nid: i for i, nid in enumerate(nodes)}
    mat = lil_matrix((n, n), dtype=np.float64)
    for u, v, data in G.edges(data=True):
        if u == v:
            continue
        iu, iv = nid_to_idx[u], nid_to_idx[v]
        w = float(data["weight"])
        cur = mat[iu, iv]
        if cur == 0.0 or w < cur:
            mat[iu, iv] = w
            mat[iv, iu] = w
    return mat.tocsr(), nodes, nid_to_idx


def _directional_apls(
    G_src: nx.MultiGraph,
    G_tgt: nx.MultiGraph,
    snap_radius: float,
    min_path_length: float,
) -> Tuple[float, int]:
    """Compute one-sided APLS from ``G_src`` to ``G_tgt``.

    Returns:
        ``(score, num_evaluated_pairs)``.
    """
    if G_src.number_of_nodes() < 2 or G_src.number_of_edges() == 0:
        return 0.0, 0

    src_csr, src_nodes, src_n2i = _graph_to_csr(G_src)
    dist_src = csgraph.dijkstra(src_csr, directed=False)

    # Collect all unordered connected pairs with path length >= min_path_length
    n_src = len(src_nodes)
    r_idx, c_idx = np.triu_indices(n_src, k=1)
    d_vals = dist_src[r_idx, c_idx]
    valid = np.isfinite(d_vals) & (d_vals >= min_path_length)
    r_idx = r_idx[valid]
    c_idx = c_idx[valid]
    d_vals = d_vals[valid]

    n_pairs = len(d_vals)
    if n_pairs == 0:
        return 0.0, 0

    G_aug, snap_map = _snap_and_split_target(G_src, G_tgt, snap_radius)
    if not snap_map or G_aug.number_of_edges() == 0:
        return 0.0, n_pairs

    tgt_csr, _tgt_nodes, tgt_n2i = _graph_to_csr(G_aug)
    used_tgt_nids = sorted(set(snap_map.values()))
    used_tgt_indices = [tgt_n2i[nid] for nid in used_tgt_nids]
    tgt_nid_to_row = {nid: row for row, nid in enumerate(used_tgt_nids)}
    dist_tgt = csgraph.dijkstra(tgt_csr, directed=False, indices=used_tgt_indices)

    sims = np.zeros(n_pairs, dtype=np.float64)
    for k in range(n_pairs):
        u = src_nodes[int(r_idx[k])]
        v = src_nodes[int(c_idx[k])]
        tu = snap_map.get(u)
        tv = snap_map.get(v)
        if tu is None or tv is None:
            continue
        d_s = float(d_vals[k])
        d_t = float(dist_tgt[tgt_nid_to_row[tu], tgt_n2i[tv]])
        if not np.isfinite(d_t) or d_t <= 0.0:
            continue
        diff = min(1.0, abs(d_s - d_t) / d_s)
        sims[k] = 1.0 - diff

    return float(np.mean(sims)), n_pairs


def compute_standard_apls_detailed(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    snap_radius: float = 15.0,
    segment_length: float = 50.0,
    min_path_length: float = 1.0,
    min_spur_length: float = 0.0,
) -> Dict[str, float]:
    """Compute standard bidirectional APLS and diagnostic components.

    Args:
        pred_mask: Predicted road mask (binary or probabilistic).
        gt_mask: Ground-truth road mask.
        snap_radius: Max Euclidean distance (pixels) to snap a control node
            onto the opposite graph's edges.
        segment_length: Max arc-length spacing (pixels) between control nodes
            along long road segments.
        min_path_length: Minimum shortest-path length (pixels) for a node pair
            to be evaluated.
        min_spur_length: Optional dead-end spur pruning threshold (pixels).

    Returns:
        Dict with ``apls``, ``apls_gt_to_pred``, ``apls_pred_to_gt``,
        ``n_gt_nodes``, ``n_pred_nodes``, ``n_pairs_gt``, ``n_pairs_pred``.
    """
    pred_bin = _ensure_binary(pred_mask)
    gt_bin = _ensure_binary(gt_mask)

    gt_has_fg = bool(np.any(gt_bin))
    pred_has_fg = bool(np.any(pred_bin))

    if not gt_has_fg and not pred_has_fg:
        return {
            "apls": 1.0,
            "apls_gt_to_pred": 1.0,
            "apls_pred_to_gt": 1.0,
            "n_gt_nodes": 0,
            "n_pred_nodes": 0,
            "n_pairs_gt": 0,
            "n_pairs_pred": 0,
        }
    if not gt_has_fg or not pred_has_fg:
        return {
            "apls": 0.0,
            "apls_gt_to_pred": 0.0,
            "apls_pred_to_gt": 0.0,
            "n_gt_nodes": 0,
            "n_pred_nodes": 0,
            "n_pairs_gt": 0,
            "n_pairs_pred": 0,
        }

    G_gt = extract_road_graph(gt_bin, segment_length=segment_length, min_spur_length=min_spur_length)
    G_pred = extract_road_graph(pred_bin, segment_length=segment_length, min_spur_length=min_spur_length)

    c_gt2pred, n_pairs_gt = _directional_apls(G_gt, G_pred, snap_radius, min_path_length)
    c_pred2gt, n_pairs_pred = _directional_apls(G_pred, G_gt, snap_radius, min_path_length)

    if n_pairs_gt == 0 and n_pairs_pred == 0:
        apls = 1.0 if (G_gt.number_of_nodes() > 0 and G_pred.number_of_nodes() > 0) else 0.0
    else:
        apls = 0.5 * (c_gt2pred + c_pred2gt)

    return {
        "apls": float(apls),
        "apls_gt_to_pred": float(c_gt2pred),
        "apls_pred_to_gt": float(c_pred2gt),
        "n_gt_nodes": int(G_gt.number_of_nodes()),
        "n_pred_nodes": int(G_pred.number_of_nodes()),
        "n_pairs_gt": int(n_pairs_gt),
        "n_pairs_pred": int(n_pairs_pred),
    }


def compute_standard_apls(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    snap_radius: float = 15.0,
    segment_length: float = 50.0,
    min_path_length: float = 1.0,
    min_spur_length: float = 0.0,
) -> float:
    """Compute standard bidirectional SpaceNet APLS score in [0, 1]."""
    return compute_standard_apls_detailed(
        pred_mask,
        gt_mask,
        snap_radius=snap_radius,
        segment_length=segment_length,
        min_path_length=min_path_length,
        min_spur_length=min_spur_length,
    )["apls"]
