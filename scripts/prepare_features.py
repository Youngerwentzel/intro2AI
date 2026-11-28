#!/usr/bin/env python3
"""Precompute frozen encoder features for the training and validation splits.

Example
-------
    python scripts/prepare_features.py --config configs/baseline.yaml --data-root /path/to/AIAA2205Project

The cache is deterministic and shared by every experiment; rebuilding it is only
needed when the encoder weights or preprocessing change.  The Test split is
deliberately not supported here: build its features inside ``predict.py`` at
final-inference time.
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
from caption.features import build_feature_cache, feature_cache_path  # noqa: E402
from caption.pipeline import load_splits  # noqa: E402
from caption.utils import get_device, human_bytes, json_dump, resolve_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/baseline.yaml", help="experiment YAML")
    parser.add_argument("--data-root", default=None, help="folder containing the course data")
    parser.add_argument(
        "--splits",
        default="train,val",
        help="comma-separated splits to build (train,val; test is final-inference only)",
    )
    parser.add_argument("--force", action="store_true", help="rebuild even if a cache exists")
    parser.add_argument("--device", default=None, help="override device (auto|mps|cuda|cpu)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = ExperimentConfig.from_yaml(args.config)
    cfg.validate()
    if args.device:
        cfg.device = args.device
    cfg.encoder.cache_dir = str(resolve_path(cfg.encoder.cache_dir, ROOT))
    data_root = resolve_data_root(args.data_root, cfg.data_root, repo_root=ROOT)
    device = get_device(cfg.device)
    print(f"[data] root={data_root} | device={device}")

    splits = [part.strip() for part in args.splits.split(",") if part.strip()]
    unknown = set(splits) - {"train", "val"}
    if unknown:
        raise ValueError(
            f"Unsupported split(s) {sorted(unknown)}; this script builds train/val only. "
            "Use scripts/predict.py for final Test inference."
        )

    train, validation = load_splits(cfg, data_root)
    frame_by_split = {"train": train, "val": validation}
    manifest_path = Path(cfg.encoder.cache_dir) / "manifest.json"
    manifest = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for split in splits:
        info = frame_by_split[split]
        paths = [info.image_dir / name for name in info.frame["image_filename"]]
        path = feature_cache_path(cfg.encoder.cache_dir, cfg.encoder, split)
        if path.is_file() and not args.force:
            import torch

            payload = torch.load(path, map_location="cpu", weights_only=True)
            print(f"[features] {split} cache already exists: {path} ({tuple(payload['features'].shape)})")
            manifest[split] = payload["meta"]
            continue
        payload = build_feature_cache(
            cfg.encoder,
            paths,
            info.frame["image_id"].tolist(),
            split,
            device=device,
            cache_dir=cfg.encoder.cache_dir,
            progress=True,
        )
        manifest[split] = payload["meta"]
        print(
            f"[features] {split}: {tuple(payload['features'].shape)} "
            f"{payload['features'].dtype} | cache {human_bytes(path.stat().st_size)}"
        )

    json_dump(manifest_path, manifest)
    print(f"[features] manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
