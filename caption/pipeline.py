"""Shared plumbing: data preparation, model construction, checkpoints, prediction."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import torch

from .config import ExperimentConfig
from .data import CaptionVocabulary, SplitInfo, load_split
from .features import ensure_feature_cache
from .model import CaptionModel, DenseCaptionModel, build_model_from_architecture


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_splits(cfg: ExperimentConfig, data_root: Path) -> tuple[SplitInfo, SplitInfo]:
    train = load_split(
        data_root / cfg.data.train_labels, data_root / cfg.data.train_dir
    )
    validation = load_split(
        data_root / cfg.data.val_labels, data_root / cfg.data.val_dir
    )
    return train, validation


def build_vocabulary(cfg: ExperimentConfig, train: SplitInfo) -> CaptionVocabulary:
    vocabulary = CaptionVocabulary.build(
        train.frame["description"], min_freq=cfg.data.min_freq
    )
    print(
        f"[data] train={len(train.frame)} val captions | "
        f"vocab={len(vocabulary)} (min_freq={cfg.data.min_freq})"
    )
    return vocabulary


def prepare_feature_caches(
    cfg: ExperimentConfig,
    data_root: Path,
    train: SplitInfo,
    validation: SplitInfo,
    device: torch.device,
    *,
    force: bool = False,
    progress: bool = True,
) -> dict[str, dict]:
    """Build or reuse frozen encoder features for the training and validation splits."""
    cache_dir = Path(cfg.encoder.cache_dir)
    train_paths = [train.image_dir / name for name in train.frame["image_filename"]]
    val_paths = [validation.image_dir / name for name in validation.frame["image_filename"]]

    train_cache = ensure_feature_cache(
        cfg.encoder,
        "train",
        train_paths,
        train.frame["image_id"].tolist(),
        device=device,
        cache_dir=cache_dir,
        force=force,
        progress=progress,
    )
    val_cache = ensure_feature_cache(
        cfg.encoder,
        "val",
        val_paths,
        validation.frame["image_id"].tolist(),
        device=device,
        cache_dir=cache_dir,
        force=force,
        progress=progress,
    )

    channels = int(train_cache["features"].shape[2])
    if channels != int(val_cache["features"].shape[2]):
        raise ValueError("Train/val feature channel mismatch; rebuild both caches")
    if cfg.model.encoder_dim != channels:
        raise ValueError(
            f"config.model.encoder_dim={cfg.model.encoder_dim} but the feature cache "
            f"has {channels} channels. Update the config for this encoder."
        )
    if cfg.model.max_img_tokens < train_cache["features"].shape[1]:
        raise ValueError(
            f"max_img_tokens={cfg.model.max_img_tokens} is smaller than the "
            f"{train_cache['features'].shape[1]} cached visual positions"
        )
    if list(train_cache["image_ids"]) != train.frame["image_id"].tolist():
        raise ValueError("Train feature ids do not match Training_Labels.csv order")
    if list(val_cache["image_ids"]) != validation.frame["image_id"].tolist():
        raise ValueError("Validation feature ids do not match Validation_Labels.csv order")

    return {"train": train_cache, "val": val_cache}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model(
    cfg: ExperimentConfig,
    vocabulary_size: int,
    encoder_dim: int,
    num_positions: int,
    device: torch.device | str,
) -> CaptionModel:
    if cfg.encoder.feature_mode == "spatial_multilevel_dense":
        grid = int(cfg.encoder.dense_penultimate_grid)
        penultimate_tokens = grid * grid
        final_tokens = int(num_positions) - penultimate_tokens
        if final_tokens <= 0:
            raise ValueError("Dense cache has fewer tokens than the penultimate grid")
        model = DenseCaptionModel(
            vocab_size=vocabulary_size,
            final_channels=encoder_dim,
            penultimate_channels=cfg.model.dense_penultimate_channels,
            final_tokens=final_tokens,
            penultimate_tokens=penultimate_tokens,
            d_model=cfg.model.d_model,
            nhead=cfg.model.nhead,
            num_layers=cfg.model.num_layers,
            dim_feedforward=cfg.model.dim_feedforward,
            dropout=cfg.model.dropout,
            bridge=cfg.model.bridge,
            max_seq_len=cfg.model.max_seq_len,
            max_img_tokens=max(cfg.model.max_img_tokens, num_positions),
        )
    else:
        model = CaptionModel(
            vocab_size=vocabulary_size,
            encoder_dim=encoder_dim,
            d_model=cfg.model.d_model,
            nhead=cfg.model.nhead,
            num_layers=cfg.model.num_layers,
            dim_feedforward=cfg.model.dim_feedforward,
            dropout=cfg.model.dropout,
            bridge=cfg.model.bridge,
            max_seq_len=cfg.model.max_seq_len,
            max_img_tokens=max(cfg.model.max_img_tokens, num_positions),
        )
    return model.to(device)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    """Load one of this project's checkpoints (trusted local files)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    required = {"model_state", "architecture", "config", "vocabulary"}
    missing = required - set(checkpoint)
    if missing:
        raise ValueError(f"{path} is missing checkpoint fields: {sorted(missing)}")
    return checkpoint


def build_model_from_checkpoint(
    checkpoint: dict, device: torch.device | str
) -> tuple[CaptionModel, CaptionVocabulary]:
    model = build_model_from_architecture(checkpoint["architecture"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()
    vocabulary = CaptionVocabulary.from_dict(checkpoint["vocabulary"])
    return model, vocabulary


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def generate_descriptions(
    model: CaptionModel,
    features: torch.Tensor,
    vocabulary: CaptionVocabulary,
    generation: dict,
    *,
    device: torch.device,
    batch_size: int = 64,
) -> list[str]:
    """Greedy-decode every cached feature row into a printable description."""
    model.eval()
    descriptions: list[str] = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = features[start : start + batch_size].to(device=device, dtype=torch.float32)
            token_ids = model.generate(
                batch,
                max_new_tokens=int(generation.get("max_new_tokens", 25)),
                min_new_tokens=int(generation.get("min_new_tokens", 1)),
                forbid_unk=bool(generation.get("forbid_unk", True)),
            )
            descriptions.extend(vocabulary.decode(ids) for ids in token_ids)
    return descriptions


def write_predictions_csv(
    path: str | Path,
    image_ids: Sequence[str],
    descriptions: Sequence[str],
    *,
    expected_count: int | None = None,
) -> Path:
    """Write ``image_id,description`` (UTF-8, no index) with completeness checks."""
    path = Path(path)
    if len(image_ids) != len(descriptions):
        raise ValueError(
            f"image_ids/descriptions length mismatch: {len(image_ids)} vs {len(descriptions)}"
        )
    if expected_count is not None and len(image_ids) != expected_count:
        raise ValueError(
            f"Expected {expected_count} rows, got {len(image_ids)}"
        )
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("Duplicate image_id values in predictions")
    empty = [image_id for image_id, text in zip(image_ids, descriptions) if not text.strip()]
    if empty:
        raise ValueError(f"Empty descriptions for {len(empty)} image(s), e.g. {empty[:5]}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "description"])
        writer.writerows(zip(image_ids, descriptions))
    print(f"[predict] wrote {len(image_ids)} rows to {path}")
    return path


def read_predictions_csv(path: str | Path) -> tuple[list[str], list[str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        return [], []
    return (
        [row["image_id"] for row in rows],
        [row["description"] for row in rows],
    )
