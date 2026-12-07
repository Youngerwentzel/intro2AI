#!/usr/bin/env python3
"""Join validation predictions, score every image, and report error subsets.

This is the analysis half of task C: it puts any number of prediction CSVs on the
same 2,500 validation images, scores each one with the frozen MiniLM metric, and
writes a per-image table plus the comparisons needed for the report:

* full-validation mean per run;
* mean and ``count >= threshold`` on a fixed subset (e.g. the 85 low-score ids);
* images where every run is below the threshold (persistent failures);
* images where the last run (normally the ensemble) is worse than the best other run
  by more than ``--margin`` (ensemble dropped information).

Optionally renders a contact sheet (image + reference + all predictions) for manual
review of subject / key object / action correctness.

Examples
--------
    python scripts/analyze_predictions.py \
        --prediction single=runs/maxvit_multilevel_lr_3e-4_seed123_4060/val_predictions/best.csv \
        --prediction ensemble=runs/maxvit_multilevel_ensemble_seed123_4060/validation_predictions.csv \
        --subset analysis/low85_ids.csv \
        --data-root /path/to/AIAA2205Project \
        --output-dir analysis/c_report --preview 8
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from caption.config import resolve_data_root  # noqa: E402
from caption.data import load_split  # noqa: E402
from caption.evaluator import MiniLMEvaluator  # noqa: E402
from caption.utils import get_device  # noqa: E402


def parse_prediction(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("expected NAME=PATH, e.g. single=runs/x/val_predictions/best.csv")
    return name.strip(), Path(path.strip())


def read_predictions(path: Path) -> dict[str, str]:
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype={"image_id": str})
    missing = {"image_id", "description"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing column(s) {sorted(missing)}")
    frame["description"] = frame["description"].fillna("").astype(str).str.strip()
    if frame["image_id"].duplicated().any():
        raise ValueError(f"{path}: duplicate image_id values")
    return dict(zip(frame["image_id"], frame["description"]))


def read_subset(path: Path) -> list[str]:
    frame = pd.read_csv(path, dtype=str)
    column = "image_id" if "image_id" in frame.columns else frame.columns[0]
    return [Path(str(value).strip()).stem for value in frame[column]]


def wrap_text(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width=width) or [""]


def render_preview(
    rows: pd.DataFrame,
    image_dir: Path,
    names: list[str],
    output: Path,
    *,
    image_px: int = 260,
    text_width: int = 95,
) -> None:
    line_height = 17
    row_height = image_px + 20
    width = image_px + 20 + 980
    canvas = Image.new("RGB", (width, row_height * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (_, row) in enumerate(rows.iterrows()):
        top = index * row_height + 10
        try:
            with Image.open(image_dir / row["image_filename"]) as image:
                image = image.convert("RGB")
                image.thumbnail((image_px, image_px))
                canvas.paste(image, (10, top))
        except OSError:
            draw.text((10, top), "image missing", fill="red")
        y = top
        draw.text((image_px + 20, y), f"{row['image_id']}", fill="black")
        y += line_height + 2
        for line in wrap_text(f"ref: {row['reference']}", text_width):
            draw.text((image_px + 20, y), line, fill=(90, 90, 90))
            y += line_height
        for name in names:
            similarity = row.get(f"sim_{name}")
            for line in wrap_text(f"{name} [{similarity:.3f}]: {row[f'pred_{name}']}", text_width):
                draw.text((image_px + 20, y), line, fill="black")
                y += line_height
    canvas.save(output, quality=88)
    print(f"[preview] {len(rows)} images -> {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prediction", action="append", required=True, type=parse_prediction,
                        metavar="NAME=PATH", help="prediction CSV; repeat for each run")
    parser.add_argument("--labels", default="Validation_Labels.csv")
    parser.add_argument("--subset", default=None, help="optional CSV of image_ids (85-image set)")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output-dir", default="analysis/c_report")
    parser.add_argument("--threshold", type=float, default=0.30, help="low-score threshold (default 0.30)")
    parser.add_argument("--margin", type=float, default=0.02, help="ensemble-dropped margin (default 0.02)")
    parser.add_argument("--preview", type=int, default=0, help="render N worst images to a contact sheet")
    parser.add_argument("--write-low-subset", action="store_true",
                        help="write low_all_ids.csv (images below threshold in every run)")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    names = [name for name, _ in args.prediction]
    if len(set(names)) != len(names):
        raise SystemExit("Duplicate --prediction names")

    data_root = resolve_data_root(args.data_root, None, repo_root=ROOT)
    split = load_split(data_root / args.labels, data_root / "Validation")
    frame = split.frame
    ids = frame["image_id"].tolist()
    references = frame["description"].fillna("").astype(str).tolist()
    filename_by_id = dict(zip(frame["image_id"], frame["image_filename"]))

    evaluator = MiniLMEvaluator(
        data_root / "Text_Embedding_Model",
        device=get_device(args.device),
        batch_size=64,
        max_length=64,
    )

    table = pd.DataFrame({"image_id": ids, "image_filename": [filename_by_id[i] for i in ids], "reference": references})
    summary: dict = {"data_root": str(data_root), "images": len(ids), "runs": {}}
    for name, path in args.prediction:
        mapping = read_predictions(path)
        missing = [image_id for image_id in ids if image_id not in mapping]
        if missing:
            raise SystemExit(f"{path}: missing {len(missing)} validation ids, e.g. {missing[:5]}")
        predictions = [mapping[image_id] for image_id in ids]
        mean, per_image = evaluator.score_detailed(predictions, references)
        table[f"pred_{name}"] = predictions
        table[f"sim_{name}"] = per_image
        summary["runs"][name] = {"path": str(path), "full_mean": round(mean, 6)}

    first, last = names[0], names[-1]
    for name in names[1:]:
        table[f"delta_{name}_vs_{first}"] = table[f"sim_{name}"] - table[f"sim_{first}"]

    all_low = (table[[f"sim_{name}" for name in names]] < args.threshold).all(axis=1)
    others = [f"sim_{name}" for name in names[:-1]]
    if others:
        best_other = table[others].max(axis=1)
        dropped = (table[f"sim_{last}"] < best_other - args.margin)
    else:
        best_other = table[f"sim_{last}"]
        dropped = pd.Series(False, index=table.index)
    summary["low_all_count"] = int(all_low.sum())
    summary["dropped_by_last_count"] = int(dropped.sum())
    summary["threshold"] = args.threshold
    summary["margin"] = args.margin

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joined_path = output_dir / "joined.csv"
    table.to_csv(joined_path, index=False, encoding="utf-8-sig")
    table.sort_values(f"sim_{last}").to_csv(output_dir / f"worst_{last}.csv", index=False, encoding="utf-8-sig")
    table[dropped].sort_values(f"sim_{last}").to_csv(
        output_dir / f"dropped_by_{last}.csv", index=False, encoding="utf-8-sig"
    )
    if args.write_low_subset:
        low_path = output_dir / "low_all_ids.csv"
        table.loc[all_low, ["image_id"]].to_csv(low_path, index=False, encoding="utf-8-sig")
        summary["low_subset_path"] = str(low_path)
        print(f"[subset] wrote {int(all_low.sum())} low ids -> {low_path}")

    if args.subset:
        subset_ids = read_subset(Path(args.subset))
        missing = [image_id for image_id in subset_ids if image_id not in set(ids)]
        if missing:
            raise SystemExit(f"Subset ids not in validation labels: {missing[:5]}")
        subset_table = table[table["image_id"].isin(subset_ids)].copy()
        subset_table.to_csv(output_dir / "subset_joined.csv", index=False, encoding="utf-8-sig")
        summary["subset"] = {"path": str(args.subset), "images": len(subset_table), "runs": {}}
        for name in names:
            similarities = subset_table[f"sim_{name}"]
            summary["subset"]["runs"][name] = {
                "mean": round(float(similarities.mean()), 6),
                "count_at_or_above_threshold": int((similarities >= args.threshold).sum()),
            }
        print(f"[subset] {len(subset_table)} images")
        for name in names:
            info = summary["subset"]["runs"][name]
            print(f"  {name:>12}: mean {info['mean']:.4f} | >= {args.threshold:.2f}: {info['count_at_or_above_threshold']}/{info['images']}")

    if args.preview:
        chosen = table.sort_values(f"sim_{last}").head(args.preview)
        render_preview(chosen, split.image_dir, names, output_dir / "preview_worst.jpg")

    summary["outputs"] = {
        "joined": str(joined_path),
        "worst": str(output_dir / f"worst_{last}.csv"),
        "dropped": str(output_dir / f"dropped_by_{last}.csv"),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"[full] {len(ids)} validation images")
    for name in names:
        print(f"  {name:>12}: mean {summary['runs'][name]['full_mean']:.6f}")
    print(f"[low] all runs < {args.threshold:.2f}: {summary['low_all_count']}")
    print(f"[drop] {last} below best other by > {args.margin:.2f}: {summary['dropped_by_last_count']}")
    print(f"[done] {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
