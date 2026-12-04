#!/usr/bin/env python3
"""Evaluate predicted road masks: python evaluate.py --pred_dir ... --mask_dir ..."""

import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scrnet.evaluation import evaluate_predictions, format_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute the metrics of the SCR-Net paper for a folder of <id>_pred.png masks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--pred_dir", required=True, help="folder with <id>_pred.png predictions (e.g. <run>/predictions/predict)")
    parser.add_argument("--mask_dir", required=True, help="folder with the <id>_mask.png reference labels")
    parser.add_argument("--output", default=None, help="write the metrics to this JSON file (default: <pred_dir>/../metrics.json)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="processes for the topology metrics")
    parser.add_argument("--no_apls", action="store_true", help="skip APLS (the slowest metric)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    metrics = evaluate_predictions(
        args.pred_dir, args.mask_dir, compute_apls=not args.no_apls, workers=max(1, args.workers)
    )
    print(format_report(metrics))

    output = args.output or os.path.join(os.path.dirname(os.path.abspath(args.pred_dir)), "metrics.json")
    with open(output, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics written to {output}")


if __name__ == "__main__":
    main()
