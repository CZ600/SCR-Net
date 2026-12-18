#!/usr/bin/env python3
"""Train SCR-Net.

Examples:
    python train.py --config configs/deepglobe.yaml \
        --dataset-root /data/deepglobe \
        --pretrained-path /weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth

    # an ablation step of the paper
    python train.py --config configs/ablation/deepglobe_c3.yaml --dataset-root ... --pretrained-path ...
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from scrnet.config import load_config, validate_config  # noqa: E402
from scrnet.engine.trainer import SCRNetV2Trainer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the SCR-Net road extraction model")
    parser.add_argument("--config", type=str, required=True, help="Path to the YAML config")
    parser.add_argument("--dataset-root", type=str, default=None, help="Override data.dataset_root")
    parser.add_argument("--pretrained-path", type=str, default=None, help="Override model.backbone.pretrained_path")
    parser.add_argument("--output-dir", type=str, default=None, help="Override train.output_dir")
    parser.add_argument("--epochs", type=int, default=None, help="Override train.num_epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override data.batch_size")
    parser.add_argument("--lr", type=float, default=None, help="Override train.base_lr")
    parser.add_argument("--device", type=str, default=None, help="Override train.device (auto/cuda/cpu)")
    parser.add_argument("--resume", type=str, default=None, help="Override train.resume (auto/none/path)")
    parser.add_argument("--seed", type=int, default=None, help="Override train.seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.dataset_root is not None:
        cfg.data.dataset_root = args.dataset_root
    if args.pretrained_path is not None:
        cfg.model.backbone.pretrained_path = args.pretrained_path
    if args.output_dir is not None:
        cfg.train.output_dir = args.output_dir
    if args.epochs is not None:
        cfg.train.num_epochs = args.epochs
    if args.batch_size is not None:
        cfg.data.batch_size = args.batch_size
    if args.lr is not None:
        cfg.train.base_lr = args.lr
    if args.device is not None:
        cfg.train.device = args.device
    if args.resume is not None:
        cfg.train.resume = args.resume
    if args.seed is not None:
        cfg.train.seed = args.seed

    validate_config(cfg)
    trainer = SCRNetV2Trainer(cfg)
    summary = trainer.fit()
    print(
        f"\nTraining finished | best_val_road_iou@0.5 = {summary['best_val_road_iou']:.4f} | "
        f"best_ckpt = {summary['best_checkpoint']}"
    )


if __name__ == "__main__":
    main()
