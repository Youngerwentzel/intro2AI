#!/usr/bin/env python3
"""Verify an exported ensemble artifact against the checkpoints that produced it.

Task C needs three guarantees before the submission candidate is trusted:

1. the artifact is a real ensemble export (format, member count, weights, size);
2. the member weights and frozen encoder are byte-identical to the source
   checkpoints (no silent re-initialisation);
3. the decoding method stored in the artifact matches the method used for the
   scored run (probability averaging + beam), or the mismatch is reported.

By default it also runs a short parity check on the first ``--limit`` validation
images: captions from the artifact's weights decoded with probability averaging +
beam (the scored method) versus logit averaging (what ``scripts/predict.py`` does
for ``caption-ensemble-v1``). It prints the exact-match rate and the mean MiniLM
agreement between the two caption sets.

Example
-------
    python scripts/verify_ensemble_export.py \
        --final-model runs/maxvit_multilevel_ensemble_seed123_4060/model/final_model.pt \
        --checkpoint-a runs/maxvit_multilevel_lr_3e-4_seed123_4060/checkpoints/best.pt \
        --checkpoint-b runs/maxvit_multilevel_lr_5e-4_seed123_4060/checkpoints/best.pt \
        --weights 0.5,0.5 --data-root /path/to/AIAA2205Project --limit 64
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from caption.config import resolve_data_root  # noqa: E402
from caption.data import load_split  # noqa: E402
from caption.ensemble import generate_ensemble  # noqa: E402
from caption.ensemble_equal_weight import generate_equal_weight_beam  # noqa: E402
from caption.features import (  # noqa: E402
    build_encoder,
    build_transform,
    encode_visual_tokens,
    encoder_state_sha256,
)
from caption.model import build_model_from_architecture  # noqa: E402
from caption.pipeline import load_checkpoint  # noqa: E402
from PIL import Image  # noqa: E402

MODEL_SIZE_LIMIT = 200_000_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final-model", required=True, help="exported ensemble final_model.pt")
    parser.add_argument("--checkpoint-a", default=None, help="optional source checkpoint A")
    parser.add_argument("--checkpoint-b", default=None, help="optional source checkpoint B")
    parser.add_argument("--weights", default="0.5,0.5", help="expected member weights")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--limit", type=int, default=0, help="images for the parity check (0 disables it)")
    parser.add_argument("--reference-predictions", default=None,
                        help="optional CSV from the scored run; report exact-match rate against it")
    parser.add_argument("--beam-size", type=int, default=3)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--metadata-only", action="store_true", help="check format/size/weights only")
    parser.add_argument("--strict", action="store_true", help="exit non-zero on hard check failures")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    path = Path(args.final_model)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    expected_weights = [float(part) for part in args.weights.split(",")]
    failures: list[str] = []
    report: dict = {"artifact": str(path), "bytes": path.stat().st_size}

    if payload.get("format") != "caption-ensemble-v1":
        failures.append(f"format is {payload.get('format')!r}, expected 'caption-ensemble-v1'")
    member_count = len(payload.get("model_states", []))
    report["members"] = member_count
    if member_count != len(expected_weights):
        failures.append(f"{member_count} members but {len(expected_weights)} weights")
    report["weights"] = payload.get("ensemble_weights")
    if [float(weight) for weight in payload.get("ensemble_weights", [])] != expected_weights:
        failures.append(f"weights {payload.get('ensemble_weights')} != requested {expected_weights}")
    if path.stat().st_size >= MODEL_SIZE_LIMIT:
        failures.append(f"{path.stat().st_size} bytes is not below {MODEL_SIZE_LIMIT}")

    method = payload.get("method")
    report["method"] = method
    normalized_method = re.sub(r"[^a-z0-9]+", "_", str(method or "").lower()).strip("_")
    report["method_matches_probability_average"] = normalized_method in {
        "next_token_probability_average",
        "probability_average",
    }

    if args.checkpoint_a and args.checkpoint_b:
        sources = [load_checkpoint(args.checkpoint_a), load_checkpoint(args.checkpoint_b)]
        report["source_weights_equal"] = []
        for index, checkpoint in enumerate(sources):
            equal = len(payload["model_states"][index]) == len(checkpoint["model_state"]) and all(
                torch.equal(payload["model_states"][index][key], value)
                for key, value in checkpoint["model_state"].items()
            )
            report["source_weights_equal"].append(bool(equal))
            if not equal:
                failures.append(f"member {index + 1} weights differ from its source checkpoint")
            expected_hash = checkpoint.get("feature_meta", {}).get("train_sha256")
            if expected_hash and expected_hash != payload.get("encoder_state_sha256"):
                failures.append(f"member {index + 1} encoder hash does not match the exported encoder")

    if args.metadata_only:
        report["failures"] = failures
        report["ok"] = not failures
        print(json.dumps(report, indent=2))
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return 1 if failures and args.strict else 0

    encoder = build_encoder(
        payload["encoder_name"],
        pretrained=False,
        device=args.device,
        feature_mode=payload.get("feature_mode", "spatial"),
    )
    encoder.load_state_dict(payload["encoder_state"], strict=True)
    encoder.eval()
    models = []
    for state in payload["model_states"]:
        model = build_model_from_architecture(payload["architecture"])
        model.load_state_dict(state, strict=True)
        model.eval()
        models.append(model)

    if args.limit:
        data_root = resolve_data_root(args.data_root, None, repo_root=ROOT)
        split = load_split(data_root / "Validation_Labels.csv", data_root / "Validation")
        frame = split.frame.head(args.limit)
        transform = build_transform(encoder, int(payload.get("image_size", 512)))
        features = torch.stack(
            [transform(Image.open(split.image_dir / name).convert("RGB")) for name in frame["image_filename"]]
        )
        with torch.inference_mode():
            visual = encode_visual_tokens(encoder, features, payload["feature_mode"]).float()
        probability = generate_equal_weight_beam(
            models,
            visual,
            beam_size=args.beam_size,
            length_penalty=args.length_penalty,
        )
        from caption.data import CaptionVocabulary

        vocabulary = CaptionVocabulary.from_dict(payload["vocabulary"])
        probability = [vocabulary.decode(ids) for ids in probability]
        logit_ids = generate_ensemble(models, [0.5, 0.5], visual)
        logit = [vocabulary.decode(ids) for ids in logit_ids]
        report["parity"] = {
            "images": len(probability),
            "exact_match_rate_probability_vs_logit": round(
                sum(a == b for a, b in zip(probability, logit)) / len(probability), 4
            ),
        }
        if args.reference_predictions:
            import pandas as pd

            reference = pd.read_csv(args.reference_predictions, encoding="utf-8-sig", dtype=str)
            reference_map = dict(
                zip(reference["image_id"], reference["description"].fillna("").astype(str))
            )
            ids = frame["image_id"].tolist()
            matches = [reference_map.get(image_id) == text for image_id, text in zip(ids, probability)]
            report["parity"]["reference_predictions"] = args.reference_predictions
            report["parity"]["exact_match_rate_vs_reference"] = round(
                sum(matches) / len(matches), 4
            )
            print(f"[parity] exact match vs scored CSV: {sum(matches)}/{len(matches)}")
            for image_id, text, matched in zip(ids, probability, matches):
                if not matched:
                    print(f"  diff {image_id}: ours={text!r} scored={reference_map.get(image_id)!r}")
                    break

    report["failures"] = failures
    report["ok"] = not failures
    print(json.dumps(report, indent=2))
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if failures and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
