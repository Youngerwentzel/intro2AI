#!/usr/bin/env python3
"""Bundle the frozen encoder, bridge and decoder into one submission checkpoint.

The course requires a single ``model/final_model.pt`` containing all weights and
strictly smaller than 200,000,000 bytes.  This script verifies that the encoder
weights match the hash recorded when the feature cache was built, saves the
self-contained file, reloads it, and checks its size.

Example
-------
    python scripts/export_model.py --checkpoint runs/maxvit_tiny_512/checkpoints/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from caption.config import ExperimentConfig  # noqa: E402
from caption.features import (  # noqa: E402
    build_encoder,
    encoder_state_sha256,
)
from caption.model import build_model_from_architecture  # noqa: E402
from caption.pipeline import load_checkpoint  # noqa: E402
from caption.utils import human_bytes, iso_now  # noqa: E402

MODEL_SIZE_LIMIT = 200_000_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="best.pt from a training run")
    parser.add_argument("--output", default=None, help="default: <run>/model/final_model.pt")
    parser.add_argument("--device", default="cpu", help="device used while building (cpu is safest)")
    parser.add_argument(
        "--allow-encoder-mismatch",
        action="store_true",
        help="export even if current timm weights differ from the feature-cache hash",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    checkpoint_path = Path(args.checkpoint)
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    cfg = ExperimentConfig.from_dict(checkpoint["config"])

    run_dir = checkpoint_path.resolve().parent.parent
    output = Path(args.output) if args.output else run_dir / "model" / "final_model.pt"
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"[export] checkpoint={checkpoint_path}")
    print(f"[export] output={output}")

    encoder = build_encoder(
        cfg.encoder.name, pretrained=True, device=args.device, feature_mode=cfg.encoder.feature_mode
    )
    current_hash = encoder_state_sha256(encoder)
    expected_hash = checkpoint.get("feature_meta", {}).get("train_sha256")
    if expected_hash and current_hash != expected_hash:
        message = (
            "Encoder weights do not match the feature-cache hash.\n"
            f"  cache : {expected_hash}\n  now   : {current_hash}"
        )
        if not args.allow_encoder_mismatch:
            raise SystemExit(
                message
                + "\nRefusing to export a model whose training features came from "
                "different weights. Pass --allow-encoder-mismatch to override."
            )
        print("[warn] " + message)

    model = build_model_from_architecture(checkpoint["architecture"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()

    payload = {
        "format": "caption-final-v1",
        "created_at": iso_now(),
        "source_checkpoint": str(checkpoint_path),
        "encoder_name": cfg.encoder.name,
        "image_size": int(cfg.encoder.image_size),
        "feature_mode": cfg.encoder.feature_mode,
        "encoder_state_sha256": current_hash,
        "encoder_state": encoder.state_dict(),
        "architecture": checkpoint["architecture"],
        "model_state": model.state_dict(),
        "config": checkpoint["config"],
        "vocabulary": checkpoint["vocabulary"],
        "generation": checkpoint["generation"],
        "metrics": {
            # Human-facing 1-based epoch, matching run_info.json and RESULTS.md.
            "best_epoch": int(checkpoint.get("best_epoch", -1)) + 1,
            "best_score": checkpoint.get("best_score"),
        },
    }
    torch.save(payload, output)
    size = output.stat().st_size
    print(f"[export] wrote {human_bytes(size)} ({size} bytes)")

    # -- verification -------------------------------------------------------
    reloaded = torch.load(output, map_location="cpu", weights_only=False)
    encoder_reload = build_encoder(
        cfg.encoder.name, pretrained=False, feature_mode=cfg.encoder.feature_mode
    )
    encoder_reload.load_state_dict(reloaded["encoder_state"], strict=True)
    if encoder_state_sha256(encoder_reload) != current_hash:
        raise SystemExit("Reloaded encoder hash does not match the exported hash")
    model_reload = build_model_from_architecture(reloaded["architecture"])
    model_reload.load_state_dict(reloaded["model_state"], strict=True)

    encoder_bytes = sum(t.numel() * t.element_size() for t in encoder.state_dict().values())
    model_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    result = {
        "output": str(output),
        "bytes": size,
        "human": human_bytes(size),
        "limit_bytes": MODEL_SIZE_LIMIT,
        "within_limit": size < MODEL_SIZE_LIMIT,
        "encoder_parameters": sum(t.numel() for t in encoder.state_dict().values()),
        "model_parameters": model.num_parameters(),
        "encoder_bytes_fp32": encoder_bytes,
        "model_bytes_fp32": model_bytes,
        "seconds": round(time.perf_counter() - started, 1),
    }
    print(json.dumps(result, indent=2))
    if size >= MODEL_SIZE_LIMIT:
        raise SystemExit(f"Exported model is {size} bytes, not below {MODEL_SIZE_LIMIT}")
    print("[export] verified reload and <200,000,000-byte limit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
