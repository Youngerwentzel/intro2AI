#!/usr/bin/env python3
"""Train one bridge+decoder experiment on cached frozen-encoder features.

Examples
--------
    # v2 baseline (writes runs/maxvit_tiny_512; use --output-dir for a fresh copy)
    python scripts/train.py --config configs/baseline.yaml --data-root /path/to/AIAA2205Project

    # Continue an interrupted run
    python scripts/train.py --config configs/baseline.yaml --resume runs/maxvit_tiny_512/checkpoints/latest.pt

The course Test split is never read by this script.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from caption.config import ExperimentConfig, resolve_data_root  # noqa: E402
from caption.train import run_training  # noqa: E402
from caption.utils import resolve_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/baseline.yaml", help="experiment YAML")
    parser.add_argument("--data-root", default=None, help="folder containing the course data")
    parser.add_argument("--output-dir", default=None, help="override config output_dir")
    parser.add_argument("--epochs", type=int, default=None, help="override training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="override batch size")
    parser.add_argument("--lr", type=float, default=None, help="override learning rate")
    parser.add_argument("--device", default=None, help="override device (auto|mps|cuda|cpu)")
    parser.add_argument("--seed", type=int, default=None, help="override random seed")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        default=None,
        help="resume from a checkpoint (default: <output-dir>/checkpoints/latest.pt)",
    )
    parser.add_argument("--force-features", action="store_true", help="rebuild the feature cache")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="delete checkpoints/metrics in the output dir before training",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.device:
        cfg.device = args.device
    if args.seed is not None:
        cfg.train.seed = args.seed
        cfg.seed = args.seed

    # Repository-relative paths stay portable regardless of the caller's cwd.
    cfg.encoder.cache_dir = str(resolve_path(cfg.encoder.cache_dir, ROOT))
    cfg.output_dir = str(resolve_path(cfg.output_dir, ROOT))
    cfg.validate()

    data_root = resolve_data_root(args.data_root, cfg.data_root, repo_root=ROOT)
    summary = run_training(
        cfg,
        data_root,
        output_dir=cfg.output_dir,
        resume=args.resume,
        force_features=args.force_features,
        overwrite=args.overwrite,
    )
    print("\n[summary]")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
