#!/usr/bin/env python3
"""Generate a prediction CSV from a trained checkpoint or a self-contained model.

Examples
--------
    # Validation predictions + MiniLM score (uses a training checkpoint)
    python scripts/predict.py --checkpoint runs/maxvit_tiny_512/checkpoints/best.pt \
        --split validation --data-root /path/to/AIAA2205Project

    # Final Test predictions from the exported model (no encoder download needed)
    python scripts/predict.py --final-model runs/maxvit_tiny_512/model/final_model.pt \
        --split test --data-root /path/to/AIAA2205Project --output test_predictions.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from caption.config import ExperimentConfig, resolve_data_root  # noqa: E402
from caption.data import CaptionVocabulary, load_split  # noqa: E402
from caption.ensemble_equal_weight import generate_equal_weight_beam  # noqa: E402
from caption.evaluator import MiniLMEvaluator  # noqa: E402
from caption.features import (  # noqa: E402
    build_encoder,
    build_transform,
    encode_visual_tokens,
    encoder_state_sha256,
)
from caption.model import build_model_from_architecture  # noqa: E402
from caption.pipeline import load_checkpoint, write_predictions_csv  # noqa: E402
from caption.utils import (  # noqa: E402
    format_duration,
    get_device,
    json_dump,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", help="training checkpoint (best.pt or latest.pt)")
    source.add_argument("--ensemble-checkpoints", nargs=2, metavar=("A", "B"),
                        help="two compatible training checkpoints for 50/50 probability fusion")
    source.add_argument("--final-model", help="exported final_model.pt (encoder + bridge + decoder)")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--data-root", default=None, help="folder containing the course data")
    parser.add_argument("--output", default=None, help="output CSV path")
    parser.add_argument("--device", default="auto", help="auto|mps|cuda|cpu")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="images per forward pass (default: encoder.batch_size from the config)")
    parser.add_argument("--beam-size", type=int, choices=range(1, 9), default=1,
                        help="1 uses greedy decoding; 2-8 use beam search")
    parser.add_argument("--length-penalty", type=float, default=0.7,
                        help="Beam search length penalty (default: 0.7; 0 disables it)")
    parser.add_argument("--no-score", action="store_true", help="skip MiniLM scoring for validation")
    parser.add_argument("--limit", type=int, default=None, help="debug: only the first N images")
    parser.add_argument("--json-out", default=None)
    return parser.parse_args()


def load_inference_assets(args, cfg: ExperimentConfig | None):
    """Return (model, vocabulary, generation, encoder, image_size, expected_hash)."""
    if args.final_model:
        payload = torch.load(args.final_model, map_location="cpu", weights_only=False)
        if payload.get("format") != "caption-final-v1":
            raise ValueError(f"{args.final_model} is not a caption-final-v1 model")
        model = build_model_from_architecture(payload["architecture"])
        model.load_state_dict(payload["model_state"], strict=True)
        vocabulary = CaptionVocabulary.from_dict(payload["vocabulary"])
        encoder_name = payload["encoder_name"]
        image_size = int(payload.get("image_size", 224))
        expected_hash = payload.get("encoder_state_sha256")
        feature_mode = payload.get("feature_mode", cfg.encoder.feature_mode)
        if feature_mode != cfg.encoder.feature_mode:
            raise ValueError("Saved feature mode does not match the model configuration")
        encoder = build_encoder(encoder_name, pretrained=False, feature_mode=feature_mode)
        encoder.load_state_dict(payload["encoder_state"], strict=True)
        if expected_hash and encoder_state_sha256(encoder) != expected_hash:
            raise ValueError("Encoder weights in final_model.pt do not match their recorded hash")
        generation = payload["generation"]
        return [model], vocabulary, generation, encoder, image_size, expected_hash, cfg

    checkpoint_path = args.ensemble_checkpoints[0] if args.ensemble_checkpoints else args.checkpoint
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    cfg = ExperimentConfig.from_dict(checkpoint["config"])
    model = build_model_from_architecture(checkpoint["architecture"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    vocabulary = CaptionVocabulary.from_dict(checkpoint["vocabulary"])
    expected_hash = checkpoint.get("feature_meta", {}).get("train_sha256")
    models = [model]
    if args.ensemble_checkpoints:
        second = load_checkpoint(args.ensemble_checkpoints[1], map_location="cpu")
        second_cfg = ExperimentConfig.from_dict(second["config"])
        encoder_signature = lambda c: (c.encoder.name, c.encoder.image_size, c.encoder.feature_mode)
        if encoder_signature(cfg) != encoder_signature(second_cfg):
            raise ValueError("Ensemble members must use the same encoder, resolution, and feature mode")
        if not expected_hash or expected_hash != second.get("feature_meta", {}).get("train_sha256"):
            raise ValueError("Ensemble members must record matching encoder weight hashes")
        for field in ("architecture", "vocabulary", "generation"):
            if checkpoint[field] != second[field]:
                raise ValueError(f"Ensemble members have different {field}")
        second_model = build_model_from_architecture(second["architecture"])
        second_model.load_state_dict(second["model_state"], strict=True)
        models.append(second_model)
    encoder = build_encoder(
        cfg.encoder.name, pretrained=True, feature_mode=cfg.encoder.feature_mode
    )
    if expected_hash and encoder_state_sha256(encoder) != expected_hash:
        raise ValueError(
            "The pretrained encoder available now does not match the weights used to "
            "build the feature cache. Re-run feature extraction or pass the matching "
            "timm weights cache."
        )
    generation = checkpoint["generation"]
    return models, vocabulary, generation, encoder, int(cfg.encoder.image_size), expected_hash, cfg


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    device = get_device(args.device)
    print(f"[predict] device={device} | split={args.split}")

    cfg = None
    if args.final_model:
        payload = torch.load(args.final_model, map_location="cpu", weights_only=False)
        cfg = ExperimentConfig.from_dict(payload["config"])
    data_root = resolve_data_root(args.data_root, cfg.data_root if cfg else None, repo_root=ROOT)
    print(f"[predict] data root={data_root}")

    models, vocabulary, generation, encoder, image_size, _, cfg = load_inference_assets(args, cfg)
    for model in models:
        model.to(device).eval()
    encoder.to(device).eval()
    transform = build_transform(encoder, image_size)
    # A 512px MaxViT cannot encode 64 images at once on a 16 GB MPS machine.
    # Reuse the batch size recorded in the training config unless overridden.
    if args.batch_size is None:
        batch_size = int(cfg.encoder.batch_size) if cfg is not None else 8
    else:
        batch_size = int(args.batch_size)
    print(f"[predict] encoder batch size = {batch_size}")

    if args.split == "validation":
        info = load_split(
            data_root / cfg.data.val_labels if cfg else data_root / "Validation_Labels.csv",
            data_root / (cfg.data.val_dir if cfg else "Validation"),
        )
        image_ids = info.frame["image_id"].tolist()
        paths = [info.image_dir / name for name in info.frame["image_filename"]]
        references = info.frame["description"].tolist()
    else:
        test_dir = data_root / (cfg.data.test_dir if cfg else "Test")
        paths = sorted(test_dir.glob("*.jpg"))
        if not paths:
            raise FileNotFoundError(f"No .jpg images found in {test_dir}")
        image_ids = [path.stem for path in paths]
        references = None

    if args.limit is not None:
        paths = paths[: args.limit]
        image_ids = image_ids[: args.limit]
        if references is not None:
            references = references[: args.limit]

    descriptions: list[str] = []
    generated_token_counts: list[int] = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            images = torch.stack(
                [transform(Image.open(path).convert("RGB")) for path in chunk]
            ).to(device)
            features = encode_visual_tokens(
                encoder,
                images,
                cfg.encoder.feature_mode,
                dense_penultimate_grid=(
                    cfg.encoder.dense_penultimate_grid
                    if cfg.encoder.feature_mode == "spatial_multilevel_dense"
                    else None
                ),
            ).float()
            generate_options = dict(
                max_new_tokens=int(generation.get("max_new_tokens", 25)),
                min_new_tokens=int(generation.get("min_new_tokens", 1)),
                forbid_unk=bool(generation.get("forbid_unk", True)),
                beam_size=args.beam_size,
                length_penalty=args.length_penalty,
            )
            if args.ensemble_checkpoints:
                token_ids = generate_equal_weight_beam(models, features, **generate_options)
            else:
                token_ids = models[0].generate(features, **generate_options)
            descriptions.extend(vocabulary.decode(ids) for ids in token_ids)
            generated_token_counts.extend(len(ids) for ids in token_ids)
            print(
                f"\r  predicted {min(start + batch_size, len(paths)):>5}/{len(paths)} images",
                end="",
                flush=True,
            )
    print(flush=True)

    output = Path(args.output) if args.output else Path(
        "test_predictions.csv" if args.split == "test" else "val_predictions.csv"
    )
    expected = None if args.limit is not None else len(image_ids)
    write_predictions_csv(output, image_ids, descriptions, expected_count=expected)

    score = None
    if args.split == "validation" and not args.no_score and references is not None:
        evaluator = MiniLMEvaluator(
            data_root / (cfg.eval.model_dir if cfg else "Text_Embedding_Model"),
            device=device,
            batch_size=cfg.eval.batch_size if cfg else 64,
            max_length=cfg.eval.max_length if cfg else 64,
        )
        score = evaluator.score(descriptions, references)
        print(f"[score] mean MiniLM cosine similarity (n={len(descriptions)}): {score:.6f}")

    duration = time.perf_counter() - started
    summary = {
        "split": args.split,
        "source": args.final_model or args.checkpoint or args.ensemble_checkpoints,
        "output": str(output),
        "images": len(image_ids),
        "beam_size": args.beam_size,
        "length_penalty": args.length_penalty,
        "mean_generated_tokens": round(
            sum(generated_token_counts) / max(len(generated_token_counts), 1), 2
        ),
        "score": round(score, 6) if score is not None else None,
        "device": str(device),
        "seconds": round(duration, 1),
        "duration": format_duration(duration),
    }
    if args.ensemble_checkpoints:
        summary["ensemble_weights"] = [0.5, 0.5]
        summary["ensemble_method"] = "next_token_probability_average"
    print(json.dumps(summary, indent=2))
    if args.json_out:
        json_dump(args.json_out, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
