#!/usr/bin/env python3
"""Predict road masks with a trained SCR-Net.

Example:
    python predict.py --checkpoint outputs/scrnet/checkpoints/best.pth \
        --dinov3_path /path/to/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
        --input_dir /path/to/test/data --output_dir outputs/scrnet/predictions
"""

import argparse
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scrnet.inference import RoadPredictor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict road masks for every image of a folder.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True, help="checkpoint to load (best.pth)")
    parser.add_argument("--dinov3_path", default=None, help="local DINOv3 release weights of the frozen backbone")
    parser.add_argument("--input_dir", required=True, help="folder with the images to predict")
    parser.add_argument("--output_dir", required=True, help="output folder: <output_dir>/predict (masks) and <output_dir>/prob (probabilities)")
    parser.add_argument("--device", default="auto", help="auto, cuda or cpu")
    parser.add_argument("--threshold", type=float, default=0.8, help="road probability threshold (the paper uses 0.8)")
    parser.add_argument("--tta", action="store_true", help="average the four flip configurations (test-time augmentation)")
    parser.add_argument("--no_prob", action="store_true", help="do not save the probability maps")
    parser.add_argument("--amp", default="fp32", choices=["fp32", "bf16", "fp16"], help="precision on CUDA (bf16 / fp16 use autocast)")
    parser.add_argument("--image_size", type=int, nargs=2, default=None, help="network input size (default: the training size)")
    parser.add_argument(
        "--morph_iterations",
        type=int,
        default=None,
        help="override the number of soft-closing iterations of the refinement head. By default the value the "
        "model was trained with is read from the checkpoint; the inference script of the original research code "
        "always used 3, whatever the training value.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    overrides = {"morph_iterations": args.morph_iterations} if args.morph_iterations is not None else None
    predictor = RoadPredictor(
        args.checkpoint,
        args.dinov3_path,
        device=args.device,
        threshold=args.threshold,
        amp=args.amp,
        image_size=args.image_size,
        config_overrides=overrides,
    )
    start = time.time()
    paths = predictor.predict_folder(args.input_dir, args.output_dir, tta=args.tta, save_probability=not args.no_prob)
    logging.info("%d masks written to %s in %.1fs", len(paths), os.path.join(args.output_dir, "predict"), time.time() - start)


if __name__ == "__main__":
    main()
