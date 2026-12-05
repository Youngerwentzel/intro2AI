#!/usr/bin/env python3
"""Score a prediction CSV with the frozen MiniLM evaluator (course metric).

Examples
--------
    # Validate the harness against the provided example predictions
    python scripts/evaluate.py --self-check --data-root /path/to/AIAA2205Project

    # Score our own validation predictions
    python scripts/evaluate.py --predictions runs/maxvit_tiny_512/val_predictions/best.csv \
        --data-root /path/to/AIAA2205Project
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
from caption.evaluator import MiniLMEvaluator  # noqa: E402
from caption.utils import get_device  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=None, help="CSV with image_id,description")
    parser.add_argument("--labels", default=None, help="reference CSV (default: Validation_Labels.csv)")
    parser.add_argument("--config", default=None, help="optional experiment YAML for evaluator settings")
    parser.add_argument("--data-root", default=None, help="folder containing the course data")
    parser.add_argument("--device", default="auto", help="auto|mps|cuda|cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--no-strict", action="store_true", help="score the id intersection instead of failing")
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="score Validation_Predictions_Example.csv (sanity check of the metric)",
    )
    parser.add_argument("--json-out", default=None, help="optional path for a JSON result")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = ExperimentConfig.from_yaml(args.config) if args.config else ExperimentConfig()
    data_root = resolve_data_root(args.data_root, cfg.data_root, repo_root=ROOT)
    device = get_device(args.device)

    if args.self_check:
        predictions = data_root / "Validation_Predictions_Example.csv"
        labels = data_root / "Validation_Labels.csv"
    else:
        if not args.predictions:
            raise SystemExit("Pass --predictions PATH, or --self-check")
        predictions = Path(args.predictions)
        labels = Path(args.labels) if args.labels else data_root / "Validation_Labels.csv"

    evaluator = MiniLMEvaluator(
        data_root / cfg.eval.model_dir,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    score = evaluator.score_csv(predictions, labels, strict=not args.no_strict)
    result = {
        "predictions": str(predictions),
        "labels": str(labels),
        "mean_cosine_similarity": round(score, 6),
        "device": str(device),
    }
    print(json.dumps(result, indent=2))
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
