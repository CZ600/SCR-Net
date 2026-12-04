#!/usr/bin/env python3
"""Train SCR-Net.

Examples:
    python train.py --config configs/scrnet.yaml \
        --set dataset_root=/data/deepglobe --set dinov3_path=/weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth

    # an ablation step of the paper: the second file overrides the first
    python train.py --config configs/scrnet.yaml --config configs/ablation/c3.yaml --set dataset_root=...
"""

import argparse
import copy
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scrnet.engine import TrainConfig, Trainer  # noqa: E402


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into ``base`` (returns a new dict)."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def parse_value(text: str):
    """``key=value`` with numbers, booleans and null parsed as YAML scalars."""
    key, _, value = text.partition("=")
    if not _:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    return key.strip(), yaml.safe_load(value)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train SCR-Net from one or more YAML files (later files override earlier ones).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", action="append", required=True, help="training config; repeat to layer override files")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override any top-level config key, e.g. --set num_epochs=2 (repeatable)",
    )
    parser.add_argument("--dataset_root", help="override dataset_root")
    parser.add_argument("--dinov3_path", help="override dinov3_path (DINOv3 release weights)")
    parser.add_argument("--output_dir", help="override output_dir")
    parser.add_argument("--num_epochs", type=int, help="override num_epochs")
    parser.add_argument("--max_train_samples", type=int, help="override max_train_samples (smoke test)")
    parser.add_argument("--device", help="override device (auto / cuda / cpu)")
    args = parser.parse_args()

    values: dict = {}
    for path in args.config:
        with open(path, "r", encoding="utf-8") as f:
            values = deep_merge(values, yaml.safe_load(f) or {})
    for text in args.set:
        key, value = parse_value(text)
        values[key] = value
    for key in ("dataset_root", "dinov3_path", "output_dir", "num_epochs", "max_train_samples", "device"):
        if getattr(args, key) is not None:
            values[key] = getattr(args, key)

    Trainer(TrainConfig.from_dict(values)).fit()


if __name__ == "__main__":
    main()
