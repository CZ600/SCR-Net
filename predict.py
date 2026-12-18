#!/usr/bin/env python3
"""Predict road masks with a trained SCR-Net checkpoint.

The model is rebuilt from the configuration stored in the checkpoint, so no DINOv3
weights are needed.

Example:
    python predict.py --checkpoint outputs/deepglobe/checkpoints/best.pth \
        --input-dir /data/deepglobe/test/data --output-dir outputs/deepglobe/predictions
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from scrnet.config import InferConfig  # noqa: E402
from scrnet.engine.predictor import SCRNetV2Predictor  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SCR-Net road extraction inference")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pth or latest.pth")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory of input RGB satellite images")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save predicted masks")
    parser.add_argument("--mode", type=str, default="resize", choices=["resize", "sliding_window"])
    parser.add_argument("--window-size", type=int, nargs=2, default=[512, 512], help="Sliding window (H W)")
    parser.add_argument("--stride", type=int, nargs=2, default=[256, 256], help="Sliding window stride (H W)")
    parser.add_argument("--tta", type=str, default="none", choices=["none", "flip4", "d4_8"])
    parser.add_argument("--threshold", type=float, default=0.5, help="Road probability threshold")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-ema", action="store_true", help="Disable EMA weights if stored in checkpoint")
    parser.add_argument("--merge-dora", action="store_true", help="Fold DoRA weights into Linear layers for speed")
    parser.add_argument("--save-probs", action="store_true", help="Also save FP32 probability maps (.npy)")
    parser.add_argument(
        "--backbone-weights",
        type=str,
        default=None,
        help="DINOv3 weights; only needed for checkpoints trained with dora_persistent_frozen: false",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
        backbone_pretrained_override=args.backbone_weights,
    )
    records = predictor.predict_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        threshold=args.threshold,
        save_probs_npy=args.save_probs,
    )
    print(f"Predicted {len(records)} images -> {args.output_dir}")


if __name__ == "__main__":
    main()
