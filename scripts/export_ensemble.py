#!/usr/bin/env python3
"""Export a single-file ensemble checkpoint.

The ensemble shares one frozen encoder and stores two (or more) complete
bridge+decoder heads.  It averages next-token logits at inference time.  This is
not weight splicing; every member remains a separately trained complete model.

Example
-------
    python3 scripts/export_ensemble.py \
        --checkpoint-a runs/maxvit_tiny_512/checkpoints/best.pt \
        --checkpoint-b runs/learning_rate_3e-4_maxvit/checkpoints/best.pt \
        --weights 0.4,0.6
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
    parser.add_argument("--checkpoint-a", required=True, help="first member best.pt")
    parser.add_argument("--checkpoint-b", required=True, help="second member best.pt")
    parser.add_argument("--weights", default="0.4,0.6", help="comma-separated member weights, e.g. 0.4,0.6")
    parser.add_argument(
        "--method",
        choices=["logit", "probability"],
        default="logit",
        help="combine next-token logits (predict.py default) or next-token probabilities "
        "(what the scored 0.655976 run used)",
    )
    parser.add_argument("--beam-size", type=int, default=1, help="decoding default stored in the artifact")
    parser.add_argument("--length-penalty", type=float, default=0.7, help="beam length penalty stored in the artifact")
    parser.add_argument("--output", default="runs/maxvit_ensemble/model/final_model.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--encoder-final-model",
        default=None,
        help="optional exported final_model.pt whose encoder_state is reused instead of "
        "downloading the pretrained encoder (offline export)",
    )
    parser.add_argument("--allow-encoder-mismatch", action="store_true")
    parser.add_argument("--force", action="store_true", help="overwrite an existing output")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    path_a, path_b = Path(args.checkpoint_a), Path(args.checkpoint_b)
    ck_a = load_checkpoint(path_a, map_location="cpu")
    ck_b = load_checkpoint(path_b, map_location="cpu")

    weights = [float(part) for part in args.weights.split(",")]
    if len(weights) != 2 or any(weight < 0 for weight in weights) or sum(weights) <= 0:
        raise SystemExit("--weights must provide two non-negative values with a positive sum")

    if ck_a["architecture"] != ck_b["architecture"]:
        raise SystemExit("The two checkpoints have different architectures; cannot ensemble")
    if ck_a["vocabulary"]["tokens"] != ck_b["vocabulary"]["tokens"]:
        raise SystemExit("The two checkpoints use different vocabularies; cannot ensemble")

    cfg_a = ExperimentConfig.from_dict(ck_a["config"])
    cfg_b = ExperimentConfig.from_dict(ck_b["config"])
    if (cfg_a.encoder.name, cfg_a.encoder.image_size) != (cfg_b.encoder.name, cfg_b.encoder.image_size):
        raise SystemExit("The two checkpoints use different encoder settings; cannot share an encoder")

    output = Path(args.output)
    if output.exists() and not args.force:
        raise SystemExit(f"{output} already exists; pass --force to overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"[ensemble] A={path_a}")
    print(f"[ensemble] B={path_b}")
    print(f"[ensemble] weights={weights} (A, B), method={args.method}")

    if args.encoder_final_model:
        source = torch.load(args.encoder_final_model, map_location="cpu", weights_only=False)
        if source.get("encoder_name") != cfg_a.encoder.name:
            raise SystemExit(
                f"{args.encoder_final_model} has encoder {source.get('encoder_name')!r}, "
                f"expected {cfg_a.encoder.name!r}"
            )
        encoder = build_encoder(cfg_a.encoder.name, pretrained=False, device=args.device)
        encoder.load_state_dict(source["encoder_state"], strict=True)
        print(f"[ensemble] encoder loaded from {args.encoder_final_model}")
    else:
        encoder = build_encoder(cfg_a.encoder.name, pretrained=True, device=args.device)
    current_hash = encoder_state_sha256(encoder)
    for label, checkpoint in (("A", ck_a), ("B", ck_b)):
        expected = checkpoint.get("feature_meta", {}).get("train_sha256")
        if expected and current_hash != expected:
            message = (
                f"Encoder weights for member {label} do not match the feature-cache hash.\n"
                f"  cache : {expected}\n  now   : {current_hash}"
            )
            if not args.allow_encoder_mismatch:
                raise SystemExit(message + "\nPass --allow-encoder-mismatch to override.")
            print("[warn] " + message)

    models = []
    for checkpoint in (ck_a, ck_b):
        model = build_model_from_architecture(checkpoint["architecture"])
        model.load_state_dict(checkpoint["model_state"], strict=True)
        model.eval()
        models.append(model)

    payload = {
        "format": "caption-ensemble-v1",
        "created_at": iso_now(),
        "method": (
            "next-token probability average"
            if args.method == "probability"
            else "weighted logit average"
        ),
        "decoding": {
            "beam_size": int(args.beam_size),
            "length_penalty": float(args.length_penalty),
        },
        "encoder_name": cfg_a.encoder.name,
        "image_size": int(cfg_a.encoder.image_size),
        "feature_mode": cfg_a.encoder.feature_mode,
        "encoder_state_sha256": current_hash,
        "encoder_state": encoder.state_dict(),
        "architecture": ck_a["architecture"],
        "model_states": [model.state_dict() for model in models],
        "ensemble_weights": weights,
        "config": ck_a["config"],
        "vocabulary": ck_a["vocabulary"],
        "generation": ck_a["generation"],
        "members": [
            {
                "checkpoint": str(path),
                "name": cfg.name,
                "best_epoch": int(ck.get("best_epoch", -1)) + 1,
                "best_score": ck.get("best_score"),
            }
            for path, cfg, ck in ((path_a, cfg_a, ck_a), (path_b, cfg_b, ck_b))
        ],
    }

    torch.save(payload, output)
    size = output.stat().st_size
    print(f"[ensemble] wrote {human_bytes(size)} ({size} bytes)")

    # -- verification -------------------------------------------------------
    reloaded = torch.load(output, map_location="cpu", weights_only=False)
    encoder_reload = build_encoder(cfg_a.encoder.name, pretrained=False, device="cpu")
    encoder_reload.load_state_dict(reloaded["encoder_state"], strict=True)
    if encoder_state_sha256(encoder_reload) != current_hash:
        raise SystemExit("Reloaded encoder hash does not match the exported hash")
    for state in reloaded["model_states"]:
        member = build_model_from_architecture(reloaded["architecture"])
        member.load_state_dict(state, strict=True)

    encoder_bytes = sum(t.numel() * t.element_size() for t in encoder.state_dict().values())
    model_bytes = sum(
        sum(t.numel() * t.element_size() for t in model.state_dict().values())
        for model in models
    )
    result = {
        "output": str(output),
        "bytes": size,
        "human": human_bytes(size),
        "limit_bytes": MODEL_SIZE_LIMIT,
        "within_limit": size < MODEL_SIZE_LIMIT,
        "members": len(models),
        "ensemble_weights": weights,
        "encoder_bytes_fp32": encoder_bytes,
        "decoder_bytes_fp32": model_bytes,
        "seconds": round(time.perf_counter() - started, 1),
    }
    print(json.dumps(result, indent=2))
    if size >= MODEL_SIZE_LIMIT:
        raise SystemExit(f"Exported ensemble is {size} bytes, not below {MODEL_SIZE_LIMIT}")
    print("[ensemble] verified reload and <200,000,000-byte limit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
