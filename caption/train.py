"""Baseline training loop over cached frozen-encoder features.

One experiment = one bridge + one decoder, trained jointly from scratch on all
12,000 training captions.  After every epoch the model:
  * computes teacher-forced validation loss (diagnostic only),
  * greedily generates descriptions for all 2,500 validation images,
  * scores them with the frozen MiniLM evaluator (the course metric),
  * writes the latest state and, on improvement, the best checkpoint.
The encoder and the evaluator are always frozen; the validation captions never
produce gradients.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .data import (
    PAD_ID,
    FeatureCaptionDataset,
    captions_to_ids,
    collate_feature_captions,
)
from .evaluator import MiniLMEvaluator
from .model import CaptionModel, describe_model, parameter_groups
from .pipeline import (
    build_model,
    build_model_from_checkpoint,
    build_vocabulary,
    generate_descriptions,
    load_checkpoint,
    load_splits,
    prepare_feature_caches,
    write_predictions_csv,
)
from .utils import (
    JsonlWriter,
    empty_device_cache,
    format_duration,
    get_device,
    git_commit,
    git_dirty,
    human_bytes,
    iso_now,
    json_dump,
    package_versions,
    rng_restore,
    rng_snapshot,
    set_seed,
)

CHECKPOINT_FORMAT = 1


# ---------------------------------------------------------------------------
# Batch loops
# ---------------------------------------------------------------------------
def _learning_rate(step: int, base_lr: float, warmup_steps: int) -> float:
    if warmup_steps <= 0:
        return base_lr
    return base_lr * min(1.0, (step + 1) / float(warmup_steps))


def train_one_epoch(
    model: CaptionModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    pad_id: int = PAD_ID,
    grad_clip: float = 1.0,
    base_lr: float = 1e-3,
    warmup_steps: int = 0,
    global_step: int = 0,
    label_smoothing: float = 0.0,
) -> dict[str, Any]:
    model.train()
    total_loss_sum = 0.0
    total_tokens = 0
    steps = 0
    last_lr = base_lr
    started = time.perf_counter()

    for features, captions in loader:
        features = features.to(device=device, dtype=torch.float32)
        captions = captions.to(device=device)
        inputs, targets = captions[:, :-1], captions[:, 1:]
        valid_tokens = int(targets.ne(pad_id).sum().item())
        if valid_tokens == 0:
            continue

        last_lr = _learning_rate(global_step, base_lr, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = last_lr

        optimizer.zero_grad(set_to_none=True)
        logits = model(features, inputs)
        loss_sum = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=pad_id,
            reduction="sum",
            label_smoothing=label_smoothing,
        )
        loss = loss_sum / valid_tokens
        loss.backward()
        if grad_clip > 0:
            clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss_sum += float(loss_sum.detach().item())
        total_tokens += valid_tokens
        steps += 1
        global_step += 1

    if total_tokens == 0:
        raise RuntimeError("Training loader produced no valid tokens")
    seconds = time.perf_counter() - started
    return {
        "loss": total_loss_sum / total_tokens,
        "tokens": total_tokens,
        "steps": steps,
        "global_step": global_step,
        "lr": last_lr,
        "seconds": seconds,
        "tokens_per_second": total_tokens / max(seconds, 1e-9),
    }


@torch.no_grad()
def teacher_forcing_loss(
    model: CaptionModel,
    loader: DataLoader,
    device: torch.device,
    *,
    pad_id: int = PAD_ID,
) -> dict[str, float]:
    model.eval()
    total_loss_sum = 0.0
    total_tokens = 0
    started = time.perf_counter()
    for features, captions in loader:
        features = features.to(device=device, dtype=torch.float32)
        captions = captions.to(device=device)
        inputs, targets = captions[:, :-1], captions[:, 1:]
        valid_tokens = int(targets.ne(pad_id).sum().item())
        if valid_tokens == 0:
            continue
        logits = model(features, inputs)
        loss_sum = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=pad_id,
            reduction="sum",
        )
        total_loss_sum += float(loss_sum.item())
        total_tokens += valid_tokens
    if total_tokens == 0:
        raise RuntimeError("Validation loader produced no valid tokens")
    return {
        "loss": total_loss_sum / total_tokens,
        "tokens": total_tokens,
        "seconds": time.perf_counter() - started,
    }


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def save_training_checkpoint(
    path: str | Path,
    model: CaptionModel,
    optimizer: torch.optim.Optimizer,
    cfg: ExperimentConfig,
    vocabulary,
    *,
    epoch: int,
    global_step: int,
    best_score: float,
    best_epoch: int,
    bad_epochs: int,
    feature_meta: dict,
    include_optimizer: bool,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT,
        "architecture": model.config_dict(),
        "model_state": model.state_dict(),
        "config": cfg.to_dict(),
        "vocabulary": vocabulary.to_dict(),
        "generation": {
            "strategy": cfg.generation.strategy,
            "max_new_tokens": cfg.generation.max_new_tokens,
            "min_new_tokens": cfg.generation.min_new_tokens,
            "forbid_unk": cfg.generation.forbid_unk,
        },
        "epoch": epoch,
        "global_step": global_step,
        "best_score": best_score,
        "best_epoch": best_epoch,
        "bad_epochs": bad_epochs,
        "feature_meta": feature_meta,
        "rng": rng_snapshot(),
        "saved_at": iso_now(),
    }
    if include_optimizer:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)
    return path


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _select_samples(
    image_ids: list[str],
    references: list[str],
    predictions: list[str],
    per_image: list[float],
    limit: int = 12,
) -> list[dict[str, Any]]:
    """A fixed handful of examples plus the hardest/easiest ones for error analysis."""
    count = len(per_image)
    order = sorted(range(count), key=lambda index: per_image[index])
    chosen: list[int] = list(range(min(6, count)))
    chosen += order[:3]
    chosen += order[-3:]
    seen: set[int] = set()
    samples: list[dict[str, Any]] = []
    for index in chosen:
        if index in seen or len(samples) >= limit:
            continue
        seen.add(index)
        samples.append(
            {
                "image_id": image_ids[index],
                "reference": references[index],
                "prediction": predictions[index],
                "similarity": round(float(per_image[index]), 4),
            }
        )
    return samples


def _run_dir_guard(output_dir: Path, resume: bool) -> None:
    latest = output_dir / "checkpoints" / "latest.pt"
    if resume or not latest.is_file():
        return
    raise FileExistsError(
        f"{latest} already exists. Refusing to overwrite an existing run.\n"
        "Choose a new --output-dir, or pass --resume to continue that run."
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def run_training(
    cfg: ExperimentConfig,
    data_root: Path,
    *,
    output_dir: str | Path | None = None,
    resume: str | Path | None = None,
    force_features: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    started = time.perf_counter()

    cfg.validate()
    run_dir = Path(output_dir or cfg.output_dir)
    if overwrite and run_dir.exists():
        if (run_dir / "checkpoints").exists():
            shutil.rmtree(run_dir / "checkpoints")
        for name in ("metrics.jsonl", "train.log"):
            (run_dir / name).unlink(missing_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    _run_dir_guard(run_dir, resume is not None)

    device = get_device(cfg.device)
    set_seed(cfg.train.seed)
    print(f"[run] {cfg.name} -> {run_dir} | device={device}")
    print(f"[config] {json.dumps(cfg.to_dict(), sort_keys=True)}")

    # -- data ---------------------------------------------------------------
    train_split, val_split = load_splits(cfg, data_root)
    vocabulary = build_vocabulary(cfg, train_split)
    cfg.save(run_dir / "config.json")
    vocabulary.save(run_dir / "vocab.json")

    caches = prepare_feature_caches(
        cfg,
        data_root,
        train_split,
        val_split,
        device,
        force=force_features,
        progress=True,
    )
    train_features = caches["train"]["features"]
    val_features = caches["val"]["features"]
    feature_meta = {
        "train": caches["train"]["meta"],
        "val": caches["val"]["meta"],
    }
    empty_device_cache(device)

    train_captions = captions_to_ids(
        train_split.frame["description"], vocabulary, cfg.data.max_len
    )
    val_captions = captions_to_ids(
        val_split.frame["description"], vocabulary, cfg.data.max_len
    )
    train_dataset = FeatureCaptionDataset(train_features, train_captions)
    val_dataset = FeatureCaptionDataset(val_features, val_captions)

    # -- model + optimizer --------------------------------------------------
    model = build_model(
        cfg,
        len(vocabulary),
        int(train_features.shape[2]),
        int(train_features.shape[1]),
        device,
    )
    print(f"[model] {describe_model(model)}")
    optimizer = torch.optim.AdamW(
        parameter_groups(model, cfg.train.weight_decay),
        lr=cfg.train.lr,
    )

    start_epoch = 0
    best_score = float("-inf")
    best_epoch = -1
    bad_epochs = 0
    global_step = 0
    resumed_from = None

    if resume is not None:
        resume_path = (
            run_dir / "checkpoints" / "latest.pt"
            if str(resume) == "latest"
            else Path(resume)
        )
        checkpoint = load_checkpoint(resume_path, map_location="cpu")
        if checkpoint["architecture"] != model.config_dict():
            raise ValueError(
                "Checkpoint architecture does not match the current config:\n"
                f"  checkpoint: {checkpoint['architecture']}\n"
                f"  config    : {model.config_dict()}"
            )
        if len(checkpoint["vocabulary"]["tokens"]) != len(vocabulary):
            raise ValueError("Checkpoint vocabulary size differs from the current vocabulary")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint.get("best_score", float("-inf")))
        best_epoch = int(checkpoint.get("best_epoch", -1))
        bad_epochs = int(checkpoint.get("bad_epochs", 0))
        global_step = int(checkpoint.get("global_step", 0))
        rng_restore(checkpoint.get("rng"))
        resumed_from = str(resume_path)
        print(
            f"[resume] from {resume_path} at epoch {checkpoint['epoch']} "
            f"(best={best_score:.4f} @ {best_epoch})"
        )

    if start_epoch >= cfg.train.epochs:
        raise ValueError(
            f"Nothing to train: start epoch {start_epoch} >= epochs {cfg.train.epochs}"
        )

    # -- frozen evaluator ---------------------------------------------------
    evaluator = MiniLMEvaluator(
        data_root / cfg.eval.model_dir,
        device=device,
        batch_size=cfg.eval.batch_size,
        max_length=cfg.eval.max_length,
    )
    val_references = val_split.frame["description"].tolist()
    evaluator.prepare_references(val_references)  # cached for all epochs
    val_image_ids = val_split.frame["image_id"].tolist()
    print(f"[eval] MiniLM loaded from {data_root / cfg.eval.model_dir} (frozen)")

    # -- logging ------------------------------------------------------------
    metrics_path = run_dir / "metrics.jsonl"
    if resume is None:
        metrics_path.unlink(missing_ok=True)
    metrics_writer = JsonlWriter(metrics_path)
    run_info = {
        "name": cfg.name,
        "started_at": started_at,
        "output_dir": str(run_dir),
        "resumed_from": resumed_from,
        "device": str(device),
        "data_root": str(data_root),
        "train_images": len(train_split.frame),
        "val_images": len(val_split.frame),
        "vocab_size": len(vocabulary),
        "parameter_count": model.num_parameters(),
        "model_parameters_bytes": model.num_parameters() * 4,
        "feature_meta": feature_meta,
        "versions": package_versions(),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "config": cfg.to_dict(),
    }
    json_dump(run_dir / "run_info.json", run_info)

    best_samples: list[dict[str, Any]] = []
    completed_epochs = start_epoch - 1
    val_history: list[dict[str, Any]] = []

    # -- epoch loop ---------------------------------------------------------
    for epoch in range(start_epoch, cfg.train.epochs):
        epoch_started = time.perf_counter()

        loader_generator = torch.Generator()
        loader_generator.manual_seed(cfg.train.seed + epoch)
        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            generator=loader_generator,
            num_workers=cfg.train.num_workers,
            collate_fn=collate_feature_captions,
            drop_last=False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=cfg.train.batch_size,
            shuffle=False,
            num_workers=cfg.train.num_workers,
            collate_fn=collate_feature_captions,
            drop_last=False,
        )

        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            pad_id=PAD_ID,
            grad_clip=cfg.train.grad_clip,
            base_lr=cfg.train.lr,
            warmup_steps=cfg.train.warmup_steps,
            global_step=global_step,
            label_smoothing=cfg.train.label_smoothing,
        )
        global_step = train_metrics["global_step"]

        should_validate = (
            (epoch + 1) % cfg.train.val_every == 0
            or epoch == cfg.train.epochs - 1
            or (epoch - start_epoch + 1) == 1
        )

        val_metrics = None
        predictions: list[str] = []
        per_image: list[float] = []
        similarity_value = None
        if should_validate:
            val_metrics = teacher_forcing_loss(model, val_loader, device, pad_id=PAD_ID)
            predictions = generate_descriptions(
                model,
                val_features,
                vocabulary,
                {
                    "max_new_tokens": cfg.generation.max_new_tokens,
                    "min_new_tokens": cfg.generation.min_new_tokens,
                    "forbid_unk": cfg.generation.forbid_unk,
                },
                device=device,
                batch_size=cfg.train.batch_size,
            )
            similarity, per_image = evaluator.score_detailed(predictions, val_references)
            empty = sum(1 for text in predictions if not text.strip())
            if empty:
                raise RuntimeError(f"{empty} validation predictions are empty")
            val_metrics["similarity"] = similarity
            val_metrics["empty_predictions"] = empty
            val_metrics["unique_predictions"] = len(set(predictions))
            val_metrics["mean_length_words"] = sum(
                len(text.split()) for text in predictions
            ) / len(predictions)
            similarity_value = similarity
        epoch_seconds = time.perf_counter() - epoch_started
        completed_epochs = epoch

        improved = False
        if similarity_value is not None:
            improved = similarity_value > best_score + cfg.train.min_delta
            if improved:
                best_score = similarity_value
                best_epoch = epoch
                bad_epochs = 0
            else:
                bad_epochs += 1

        feature_meta_flat = {
            "train_sha256": feature_meta["train"].get("encoder_state_sha256"),
            "val_sha256": feature_meta["val"].get("encoder_state_sha256"),
            "encoder_name": feature_meta["train"].get("encoder_name"),
            "image_size": feature_meta["train"].get("image_size"),
            "num_positions": feature_meta["train"].get("num_positions"),
            "channels": feature_meta["train"].get("channels"),
        }

        save_training_checkpoint(
            run_dir / "checkpoints" / "latest.pt",
            model,
            optimizer,
            cfg,
            vocabulary,
            epoch=epoch,
            global_step=global_step,
            best_score=best_score,
            best_epoch=best_epoch,
            bad_epochs=bad_epochs,
            feature_meta=feature_meta_flat,
            include_optimizer=True,
        )
        if improved:
            save_training_checkpoint(
                run_dir / "checkpoints" / "best.pt",
                model,
                optimizer,
                cfg,
                vocabulary,
                epoch=epoch,
                global_step=global_step,
                best_score=best_score,
                best_epoch=best_epoch,
                bad_epochs=bad_epochs,
                feature_meta=feature_meta_flat,
                include_optimizer=False,
            )
            write_predictions_csv(
                run_dir / "val_predictions" / "best.csv",
                val_image_ids,
                predictions,
                expected_count=len(val_image_ids),
            )
            best_samples = _select_samples(
                val_image_ids, val_references, predictions, per_image
            )
            json_dump(run_dir / "samples_best.json", best_samples)

        if should_validate:
            write_predictions_csv(
                run_dir / "val_predictions" / "latest.csv",
                val_image_ids,
                predictions,
                expected_count=len(val_image_ids),
            )

        record = {
            "epoch": epoch,
            "global_step": global_step,
            "lr": train_metrics["lr"],
            "train_loss": train_metrics["loss"],
            "train_tokens": train_metrics["tokens"],
            "train_seconds": round(train_metrics["seconds"], 2),
            "epoch_seconds": round(epoch_seconds, 2),
            "best_similarity": best_score,
            "best_epoch": best_epoch,
            "bad_epochs": bad_epochs,
            "improved": improved,
        }
        if val_metrics is not None:
            record.update(
                {
                    "val_loss": val_metrics["loss"],
                    "val_seconds": round(val_metrics["seconds"], 2),
                    "val_similarity": similarity_value,
                    "empty_predictions": val_metrics["empty_predictions"],
                    "unique_predictions": val_metrics["unique_predictions"],
                    "mean_length_words": round(val_metrics["mean_length_words"], 2),
                }
            )
            val_history.append(record.copy())
        metrics_writer.write(record)

        sim_text = f"{similarity_value:.4f}" if similarity_value is not None else "   n/a"
        val_loss_text = f"{val_metrics['loss']:.4f}" if val_metrics is not None else " n/a"
        print(
            f"epoch {epoch + 1:02d}/{cfg.train.epochs} | "
            f"train {train_metrics['loss']:.4f} | val {val_loss_text} | "
            f"sim {sim_text} ({train_metrics['lr']:.2e}) | "
            f"{epoch_seconds:5.1f}s | best {best_score:.4f} @ {best_epoch + 1}"
            + ("  *" if improved else "")
        )

        if bad_epochs >= cfg.train.patience:
            print(
                f"[early-stop] no improvement for {bad_epochs} validation checks "
                f"(patience={cfg.train.patience})"
            )
            break

    # -- best checkpoint: final validation + artifacts ----------------------
    best_path = run_dir / "checkpoints" / "best.pt"
    if not best_path.is_file():
        # No validation ever ran or no finite score: fall back to latest weights.
        shutil.copyfile(run_dir / "checkpoints" / "latest.pt", best_path)

    best_checkpoint = load_checkpoint(best_path, map_location="cpu")
    best_model, best_vocabulary = build_model_from_checkpoint(best_checkpoint, device)

    final_predictions = generate_descriptions(
        best_model,
        val_features,
        best_vocabulary,
        best_checkpoint["generation"],
        device=device,
        batch_size=cfg.train.batch_size,
    )
    final_score, final_per_image = evaluator.score_detailed(
        final_predictions, val_references
    )
    write_predictions_csv(
        run_dir / "val_predictions" / "best.csv",
        val_image_ids,
        final_predictions,
        expected_count=len(val_image_ids),
    )
    best_samples = _select_samples(
        val_image_ids, val_references, final_predictions, final_per_image
    )
    json_dump(run_dir / "samples_best.json", best_samples)

    checkpoint_bytes = best_path.stat().st_size
    duration = time.perf_counter() - started
    summary = {
        "name": cfg.name,
        "run_dir": str(run_dir),
        "best_epoch": int(best_checkpoint["best_epoch"]) + 1,
        "best_val_similarity": round(float(final_score), 6),
        "best_val_similarity_recorded": round(float(best_checkpoint["best_score"]), 6),
        "epochs_completed": completed_epochs + 1,
        "duration_seconds": round(duration, 1),
        "duration": format_duration(duration),
        "device": str(device),
        "model_parameters": model.num_parameters(),
        "checkpoint_size_bytes": checkpoint_bytes,
        "checkpoint_size_human": human_bytes(checkpoint_bytes),
        "val_predictions": str(run_dir / "val_predictions" / "best.csv"),
        "samples": best_samples[:3],
    }
    if abs(final_score - float(best_checkpoint["best_score"])) > 1e-6:
        print(
            "[warn] recomputed best-checkpoint score differs from the recorded "
            f"score by {abs(final_score - float(best_checkpoint['best_score'])):.2e}"
        )

    run_info.update(
        {
            "finished_at": iso_now(),
            "duration_seconds": round(duration, 1),
            "epochs_completed": completed_epochs + 1,
            "best_epoch": int(best_checkpoint["best_epoch"]) + 1,
            "best_val_similarity": round(float(final_score), 6),
            "best_checkpoint": str(best_path),
            "best_checkpoint_bytes": checkpoint_bytes,
            "val_history": val_history,
        }
    )
    json_dump(run_dir / "run_info.json", run_info)

    print("\n[best] epoch %d | val similarity %.6f" % (summary["best_epoch"], final_score))
    print(f"[best] {best_path} ({human_bytes(checkpoint_bytes)})")
    print("[samples]")
    for sample in best_samples[:5]:
        print(f"  {sample['image_id']}  sim={sample['similarity']:.3f}")
        print(f"    ref: {sample['reference']}")
        print(f"    gen: {sample['prediction']}")
    print(f"[done] {format_duration(duration)}")
    return summary
