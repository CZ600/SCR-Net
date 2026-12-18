#!/usr/bin/env python3
"""Evaluate a trained SCR-Net checkpoint on the validation or test split.

Computes:
  1. Global pixel metrics (RoadIoU, mIoU, F1, Precision, Recall) at the chosen threshold.
  2. A multi-threshold sweep (0.30 .. 0.70) of the same pixel metrics.
  3. Topological road metrics (Connectivity, Betti-0 / Betti-1 error, TOPO-F1, APLS),
     all at the native tile resolution.

Example:
    python evaluate.py --checkpoint outputs/deepglobe/checkpoints/best.pth \
        --dataset-root /data/deepglobe --split test --tta flip4
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from scrnet.config import InferConfig  # noqa: E402
from scrnet.data.dataset import extract_case_id, find_mask_path  # noqa: E402
from scrnet.engine.metrics import (  # noqa: E402
    GlobalBinaryConfusionMatrix,
    ThresholdSweepTracker,
    evaluate_topology_batch,
)
from scrnet.engine.predictor import SCRNetV2Predictor  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SCR-Net on the val or test split")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path")
    parser.add_argument("--dataset-root", type=str, required=True, help="Dataset root containing <split>/{data,seg}")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save evaluation summary & masks")
    parser.add_argument("--mode", type=str, default="resize", choices=["resize", "sliding_window"])
    parser.add_argument("--window-size", type=int, nargs=2, default=[512, 512])
    parser.add_argument("--stride", type=int, nargs=2, default=[256, 256])
    parser.add_argument("--tta", type=str, default="none", choices=["none", "flip4", "d4_8"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--merge-dora", action="store_true")
    parser.add_argument("--no-topo", action="store_true", help="Skip topological metrics (pixel only)")
    parser.add_argument("--no-apls", action="store_true", help="Compute fast topo metrics without APLS")
    parser.add_argument("--save-masks", action="store_true", help="Save binary prediction masks")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap for quick checks")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = os.path.join(args.dataset_root, args.split, "data")
    seg_dir = os.path.join(args.dataset_root, args.split, "seg")
    if not os.path.isdir(data_dir) or not os.path.isdir(seg_dir):
        raise FileNotFoundError(f"Expected both {data_dir} and {seg_dir} to exist.")

    infer_cfg = InferConfig(
        mode=args.mode,
        window_size=(args.window_size[0], args.window_size[1]),
        stride=(args.stride[0], args.stride[1]),
        tta=args.tta,
        threshold=args.threshold,
        use_ema_weights=not args.no_ema,
    )
    predictor = SCRNetV2Predictor.from_checkpoint(
        checkpoint_path=args.checkpoint,
        infer_cfg=infer_cfg,
        device=args.device,
        use_ema_weights=not args.no_ema,
        merge_dora=args.merge_dora,
    )

    exts = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
    # One evaluation per case id: a data dir may hold a stray file of the same id
    # (e.g. DeepGlobe test has `<id>_sat.png` masks next to `<id>_sat.jpg` images),
    # which would otherwise be scored against the same mask a second time.
    files, seen_ids = [], set()
    for f in sorted(f for f in os.listdir(data_dir) if f.lower().endswith(exts)):
        cid = extract_case_id(f)
        if cid not in seen_ids:
            seen_ids.add(cid)
            files.append(f)
    if args.max_samples is not None:
        files = files[: args.max_samples]

    out_dir = Path(args.output_dir) if args.output_dir else Path(args.checkpoint).parent.parent / f"eval_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_masks:
        (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    sweep_thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    if args.threshold not in sweep_thresholds:
        sweep_thresholds.append(args.threshold)
    sweep = ThresholdSweepTracker(thresholds=sweep_thresholds)
    primary_cm = GlobalBinaryConfusionMatrix()

    pred_masks_for_topo: List[np.ndarray] = []
    gt_masks_for_topo: List[np.ndarray] = []

    for fn in files:
        cid = extract_case_id(fn)
        mp = find_mask_path(seg_dir, cid)
        if mp is None:
            continue

        img = np.asarray(Image.open(os.path.join(data_dir, fn)).convert("RGB"))
        gt_bin = (np.asarray(Image.open(mp).convert("L")) > 127).astype(np.uint8)
        prob = predictor.predict_probability(img)
        pred_bin = (prob >= args.threshold).astype(np.uint8)

        primary_cm.update_numpy(pred_bin, gt_bin)
        sweep.update(torch.from_numpy(prob).unsqueeze(0), torch.from_numpy(gt_bin).unsqueeze(0))

        if not args.no_topo:
            pred_masks_for_topo.append(pred_bin * 255)
            gt_masks_for_topo.append(gt_bin * 255)

        if args.save_masks:
            Image.fromarray(pred_bin * 255).save(out_dir / "masks" / f"{cid}_pred.png")

    pixel_metrics = primary_cm.compute()
    sweep_summary = sweep.summarize()
    topo_metrics: Dict[str, float] = {}
    if not args.no_topo and pred_masks_for_topo:
        topo_metrics = evaluate_topology_batch(
            pred_masks_for_topo, gt_masks_for_topo, compute_apls=(not args.no_apls)
        )

    report = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "num_images": len(files),
        "infer": infer_cfg.__dict__,
        "pixel_at_threshold": pixel_metrics,
        "calibration_sweep": sweep_summary,
        "topology": topo_metrics,
    }

    with (out_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        f"SCR-Net evaluation ({args.split}, N={len(files)}, mode={args.mode}, tta={args.tta}, thr={args.threshold})",
        f"  Pixel @ {args.threshold:.2f}: mIoU={pixel_metrics['miou']:.4f} | RoadIoU={pixel_metrics['road_iou']:.4f} | "
        f"F1={pixel_metrics['f1']:.4f} | Prec={pixel_metrics['precision']:.4f} | Rec={pixel_metrics['recall']:.4f}",
        f"  Threshold sweep: best_thr={sweep_summary['best_threshold']:.2f} | "
        f"best_RoadIoU={sweep_summary['best_road_iou']:.4f} | best_F1={sweep_summary['best_f1']:.4f}",
    ]
    if topo_metrics:
        topo_str = " | ".join(f"{k}={v:.4f}" for k, v in topo_metrics.items())
        lines.append(f"  Topology: {topo_str}")

    summary_text = "\n".join(lines)
    (out_dir / "evaluation_metrics.txt").write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
