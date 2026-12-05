#!/usr/bin/env python3
"""Print a friendly summary of a finished run (no GPU or course data needed).

Examples
--------
    python3 scripts/show_results.py
    python3 scripts/show_results.py --run runs/my_first_run --examples 10

It reads ``run_info.json``, ``metrics.jsonl`` and ``samples_best.json`` from the
run directory, so it only works after training has finished.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    minutes, secs = divmod(seconds, 60)
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="runs/maxvit_tiny_512", help="run directory to summarise")
    parser.add_argument("--examples", type=int, default=6, help="how many example captions to show")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = Path(args.run)
    info_path = run_dir / "run_info.json"
    samples_path = run_dir / "samples_best.json"
    metrics_path = run_dir / "metrics.jsonl"

    if not info_path.is_file():
        raise SystemExit(
            f"No run_info.json in {run_dir}. Train first with:\n"
            "  python3 scripts/train.py --config configs/baseline.yaml "
            "--data-root /path/to/AIAA2205Project --output-dir runs/my_first_run"
        )

    info = json.loads(info_path.read_text(encoding="utf-8"))
    samples = json.loads(samples_path.read_text(encoding="utf-8")) if samples_path.is_file() else []
    metrics = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line]

    print("=" * 78)
    print(f"Run:                    {info.get('name', run_dir.name)}")
    print(f"Best epoch:             {info.get('best_epoch')}")
    print(f"Validation MiniLM:      {float(info.get('best_val_similarity', 0)):.6f}  "
          "(higher is better; this is the course metric)")
    print(f"Epochs completed:       {info.get('epochs_completed')}")
    print(f"Training time:          {_duration(float(info.get('duration_seconds', 0)))} "
          f"({info.get('duration_seconds')} s)")
    print(f"Trainable parameters:   {int(info.get('parameter_count', 0)):,}")
    checkpoint_bytes = int(info.get("best_checkpoint_bytes", 0))
    print(f"Best checkpoint:        {info.get('best_checkpoint')}")
    print(f"                        {checkpoint_bytes / (1024 * 1024):.1f} MB")
    print(f"Validation predictions: {run_dir / 'val_predictions' / 'best.csv'}")

    if metrics:
        last = metrics[-1]
        print(
            f"\nLast epoch {last['epoch'] + 1}: "
            f"train loss {last['train_loss']:.4f} | "
            f"val loss {last.get('val_loss', float('nan')):.4f} | "
            f"val MiniLM {last.get('val_similarity', float('nan')):.4f}"
        )

    if samples:
        print("\nExample captions (reference vs. what the model generated):")
        for index, sample in enumerate(samples[: args.examples], start=1):
            print(f"\n{index}. {sample['image_id']}  (cosine {sample['similarity']:.3f})")
            print(f"   reference: {sample['reference']}")
            print(f"   generated: {sample['prediction']}")

    print("\nFiles you can open:")
    curve = run_dir / "learning_curve.png"
    if curve.is_file():
        print(f"  image of the learning curve : {curve}")
    print(f"  predictions spreadsheet      : {run_dir / 'val_predictions' / 'best.csv'}")
    print(f"  full per-epoch numbers       : {metrics_path}")
    print("\nOn macOS, 'open <path>' opens a file in its default app (Numbers/Excel for .csv).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
