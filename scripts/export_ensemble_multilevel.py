#!/usr/bin/env python3
"""Export the 3-member multilevel + spatial ensemble as one checkpoint.

Members:
  * multilevel MaxViT model (spatial_multilevel features, 768 channels)
  * v2 spatial baseline (1e-3, 512 channels)
  * v2 spatial 3e-4 model (512 channels)

All share the same frozen MaxViT encoder.  The payload stores one encoder, three
complete bridge+decoder states, and per-member feature modes and weights.

Example
-------
    python3 scripts/export_ensemble_multilevel.py \
        --multilevel-checkpoint runs/multilevel/checkpoints/best.pt \
        --baseline-checkpoint runs/maxvit_tiny_512/checkpoints/best.pt \
        --lr3e4-checkpoint runs/learning_rate_3e-4_maxvit/checkpoints/best.pt \
        --weights 0.6,0.2,0.2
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
from caption.features import build_encoder, encoder_state_sha256  # noqa: E402
from caption.model import build_model_from_architecture  # noqa: E402
from caption.pipeline import load_checkpoint  # noqa: E402
from caption.utils import human_bytes, iso_now  # noqa: E402

MODEL_SIZE_LIMIT = 200_000_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--multilevel-checkpoint", required=True)
    parser.add_argument("--baseline-checkpoint", required=True)
    parser.add_argument("--lr3e4-checkpoint", required=True)
    parser.add_argument("--weights", default="0.6,0.2,0.2", help="weights for multilevel,baseline,lr3e4")
    parser.add_argument("--output", default="runs/maxvit_multilevel_ensemble/model/final_model.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-encoder-mismatch", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    paths = [
        Path(args.multilevel_checkpoint),
        Path(args.baseline_checkpoint),
        Path(args.lr3e4_checkpoint),
    ]
    checkpoints = [load_checkpoint(path, map_location="cpu") for path in paths]
    configs = [ExperimentConfig.from_dict(checkpoint["config"]) for checkpoint in checkpoints]

    weights = [float(part) for part in args.weights.split(",")]
    if len(weights) != 3 or any(weight < 0 for weight in weights) or sum(weights) <= 0:
        raise SystemExit("--weights must provide three non-negative values with a positive sum")

    reference_vocab = checkpoints[0]["vocabulary"]["tokens"]
    encoder_key = (configs[0].encoder.name, configs[0].encoder.image_size)
    for path, checkpoint, cfg in zip(paths, checkpoints, configs):
        if checkpoint["vocabulary"]["tokens"] != reference_vocab:
            raise SystemExit(f"{path} uses a different vocabulary")
        if (cfg.encoder.name, cfg.encoder.image_size) != encoder_key:
            raise SystemExit(f"{path} uses a different encoder configuration")

    output = Path(args.output)
    if output.exists() and not args.force:
        raise SystemExit(f"{output} already exists; pass --force to overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)

    print("[ensemble] members:")
    for path, cfg, weight in zip(paths, configs, weights):
        print(f"  {path} | {cfg.name} | feature={cfg.encoder.feature_mode} | weight={weight}")

    encoder = build_encoder(
        configs[0].encoder.name,
        pretrained=True,
        device=args.device,
        feature_mode="spatial_multilevel",
    )
    current_hash = encoder_state_sha256(encoder)
    for path, checkpoint in zip(paths, checkpoints):
        expected = checkpoint.get("feature_meta", {}).get("train_sha256")
        if expected and current_hash != expected:
            message = (
                f"Encoder weights for {path} do not match the feature-cache hash.\n"
                f"  cache : {expected}\n  now   : {current_hash}"
            )
            if not args.allow_encoder_mismatch:
                raise SystemExit(message + "\nPass --allow-encoder-mismatch to override.")
            print("[warn] " + message)

    members = []
    for path, checkpoint, cfg, weight in zip(paths, checkpoints, configs, weights):
        model = build_model_from_architecture(checkpoint["architecture"])
        model.load_state_dict(checkpoint["model_state"], strict=True)
        model.eval()
        members.append(
            {
                "name": cfg.name,
                "checkpoint": str(path),
                "architecture": checkpoint["architecture"],
                "model_state": model.state_dict(),
                "feature_mode": cfg.encoder.feature_mode,
                "weight": weight,
                "best_epoch": int(checkpoint.get("best_epoch", -1)) + 1,
                "best_score": checkpoint.get("best_score"),
            }
        )

    payload = {
        "format": "caption-ensemble-multifeature-v1",
        "created_at": iso_now(),
        "method": "weighted logit average (per-member feature modes)",
        "encoder_name": configs[0].encoder.name,
        "image_size": int(configs[0].encoder.image_size),
        "feature_mode": "spatial_multilevel",
        "encoder_state_sha256": current_hash,
        "encoder_state": encoder.state_dict(),
        "members": members,
        "vocabulary": checkpoints[0]["vocabulary"],
        "generation": checkpoints[0]["generation"],
        "config": checkpoints[0]["config"],
    }

    torch.save(payload, output)
    size = output.stat().st_size
    print(f"[ensemble] wrote {human_bytes(size)} ({size} bytes)")

    # -- verification -------------------------------------------------------
    reloaded = torch.load(output, map_location="cpu", weights_only=False)
    encoder_reload = build_encoder(
        reloaded["encoder_name"],
        pretrained=False,
        device="cpu",
        feature_mode="spatial_multilevel",
    )
    encoder_reload.load_state_dict(reloaded["encoder_state"], strict=True)
    if encoder_state_sha256(encoder_reload) != current_hash:
        raise SystemExit("Reloaded encoder hash does not match the exported hash")
    for member in reloaded["members"]:
        model = build_model_from_architecture(member["architecture"])
        model.load_state_dict(member["model_state"], strict=True)

    encoder_bytes = sum(t.numel() * t.element_size() for t in encoder.state_dict().values())
    decoder_bytes = sum(
        sum(t.numel() * t.element_size() for t in member["model_state"].values())
        for member in members
    )
    result = {
        "output": str(output),
        "bytes": size,
        "human": human_bytes(size),
        "limit_bytes": MODEL_SIZE_LIMIT,
        "within_limit": size < MODEL_SIZE_LIMIT,
        "members": len(members),
        "weights": weights,
        "encoder_bytes_fp32": encoder_bytes,
        "decoder_bytes_fp32": decoder_bytes,
        "seconds": round(time.perf_counter() - started, 1),
    }
    print(json.dumps(result, indent=2))
    if size >= MODEL_SIZE_LIMIT:
        raise SystemExit(f"Exported ensemble is {size} bytes, not below {MODEL_SIZE_LIMIT}")
    print("[ensemble] verified reload and <200,000,000-byte limit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
