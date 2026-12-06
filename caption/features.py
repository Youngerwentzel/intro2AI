"""Frozen pretrained image encoder + on-disk feature cache.

The encoder is never trained.  Its outputs are extracted once per split and
cached as ``[N, positions, channels]`` (``[N, 256, 512]`` for MaxViT-T at
512x512; the legacy B0 cache is ``[N, 49, 320]``), so bridge/decoder experiments
only re-read small tensors instead of re-running the image encoder.  Cache metadata records the encoder name, preprocessing,
weights hash and tensor shapes; loading a cache with a different encoder
configuration raises instead of silently training on stale features.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Sequence

import torch
from torch.nn import functional as F
from PIL import Image

from .config import EncoderConfig
from .utils import empty_device_cache, iso_now, slugify


# ---------------------------------------------------------------------------
# Encoder / preprocessing
# ---------------------------------------------------------------------------
def build_encoder(
    name: str,
    *,
    pretrained: bool = True,
    device: torch.device | str = "cpu",
    feature_mode: str = "spatial",
):
    """Create a frozen timm feature extractor for the selected stages."""
    import timm

    model = timm.create_model(
        name,
        pretrained=pretrained,
        features_only=True,
        out_indices=(-2, -1) if feature_mode == "spatial_multilevel" else (-1,),
    )
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model


def resolve_transform_config(model, image_size: int = 224) -> dict:
    """Return the native evaluation preprocessing config for this encoder."""
    from timm.data import resolve_data_config

    overrides = {"input_size": (3, int(image_size), int(image_size))}
    config = resolve_data_config(overrides, model=model)
    return {
        "input_size": list(config["input_size"]),
        "interpolation": str(config["interpolation"]),
        "mean": list(config["mean"]),
        "std": list(config["std"]),
        "crop_pct": float(config["crop_pct"]),
        "crop_mode": str(config.get("crop_mode", "center")),
    }


def build_transform(model, image_size: int = 224):
    """Deterministic eval transform: aspect-preserving resize, center crop, normalise."""
    from timm.data import create_transform

    config = resolve_transform_config(model, image_size)
    return create_transform(
        input_size=tuple(config["input_size"]),
        interpolation=config["interpolation"],
        mean=tuple(config["mean"]),
        std=tuple(config["std"]),
        crop_pct=config["crop_pct"],
        crop_mode=config["crop_mode"],
        is_training=False,
    )


def encoder_state_sha256(model) -> str:
    """Hash the encoder weights so a cache can be tied to exact weights."""
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        try:
            raw = tensor.numpy().tobytes()
        except TypeError:  # bfloat16 has no numpy dtype on some versions
            raw = tensor.float().numpy().tobytes()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(raw)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Cache paths / metadata
# ---------------------------------------------------------------------------
def feature_cache_path(cache_dir: str | Path, encoder: EncoderConfig, split: str) -> Path:
    slug = slugify(encoder.name)
    return Path(cache_dir) / f"{slug}_{encoder.feature_mode}_{encoder.image_size}_{split}.pt"


def _cache_signature(encoder: EncoderConfig) -> dict:
    return {
        "encoder_name": encoder.name,
        "pretrained": bool(encoder.pretrained),
        "feature_mode": encoder.feature_mode,
        "image_size": int(encoder.image_size),
        "dtype": encoder.dtype,
    }


def validate_cache_meta(meta: dict, encoder: EncoderConfig) -> None:
    expected = _cache_signature(encoder)
    actual = {key: meta.get(key) for key in expected}
    if actual != expected:
        mismatches = {
            key: (actual[key], expected[key])
            for key in expected
            if actual[key] != expected[key]
        }
        raise ValueError(
            "Feature cache was built with a different encoder configuration: "
            f"{mismatches}. Delete the cache or rebuild it with "
            "'python scripts/prepare_features.py --force'."
        )


def feature_tokens_from_maps(feature_maps, feature_mode: str) -> torch.Tensor:
    """Convert an encoder feature-map list to ``[B, positions, channels]`` tokens."""
    last = feature_maps[-1]
    if feature_mode == "spatial_multilevel":
        if len(feature_maps) < 2:
            raise ValueError("spatial_multilevel needs two encoder feature stages")
        # Align shallower detail to the deeper stage's grid and keep its channels.
        earlier = F.adaptive_avg_pool2d(feature_maps[-2], last.shape[-2:])
        last = torch.cat((last, earlier), dim=1)
    elif feature_mode != "spatial":
        raise ValueError(f"Unknown feature_mode {feature_mode!r}")
    return last.flatten(2).transpose(1, 2)


def encode_visual_tokens(model, images: torch.Tensor, feature_mode: str) -> torch.Tensor:
    """Use the same feature layout for cache construction and image inference."""
    return feature_tokens_from_maps(model(images), feature_mode)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
@torch.inference_mode()
def extract_features(
    model,
    transform,
    image_paths: Sequence[Path],
    *,
    device: torch.device,
    batch_size: int = 64,
    dtype: str = "float16",
    progress: bool = True,
    feature_mode: str = "spatial",
) -> torch.Tensor:
    """Encode all images into ``[N, H*W, C]`` tokens on CPU."""
    if not image_paths:
        raise ValueError("No image paths supplied to extract_features")
    storage_dtype = torch.float16 if dtype == "float16" else torch.float32
    features: torch.Tensor | None = None
    started = time.perf_counter()
    total_batches = (len(image_paths) + batch_size - 1) // batch_size
    log_every = max(1, total_batches // 20)

    for batch_index, start in enumerate(range(0, len(image_paths), batch_size)):
        chunk = image_paths[start : start + batch_size]
        images = []
        for path in chunk:
            with Image.open(path) as image:
                images.append(transform(image.convert("RGB")))
        batch = torch.stack(images).to(device)
        tokens = encode_visual_tokens(model, batch, feature_mode).to(storage_dtype).cpu()
        if not torch.isfinite(tokens).all():
            raise ValueError("Encoder produced NaN/Inf features; check preprocessing")
        # Allocate the cache once to avoid duplicating the entire split at concatenation.
        if features is None:
            features = torch.empty((len(image_paths), *tokens.shape[1:]), dtype=storage_dtype)
        features[start : start + len(chunk)].copy_(tokens)

        if progress and (batch_index % log_every == 0 or batch_index == total_batches - 1):
            done = min(start + batch_size, len(image_paths))
            elapsed = time.perf_counter() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            print(
                f"\r  encoded {done:>5}/{len(image_paths)} images "
                f"({rate:6.1f} img/s)",
                end="",
                flush=True,
            )
    if progress:
        print(flush=True)

    assert features is not None
    return features


def build_feature_cache(
    encoder_config: EncoderConfig,
    image_paths: Sequence[Path],
    image_ids: Sequence[str],
    split: str,
    *,
    device: torch.device,
    cache_dir: str | Path,
    progress: bool = True,
) -> dict:
    """Extract, validate and save one split's feature cache.  Returns the payload."""
    if len(image_paths) != len(image_ids):
        raise ValueError("image_paths and image_ids must have the same length")

    path = feature_cache_path(cache_dir, encoder_config, split)
    path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[features] building {split} cache with {encoder_config.name} "
        f"(pretrained={encoder_config.pretrained}, {len(image_paths)} images)"
    )
    model = build_encoder(
        encoder_config.name,
        pretrained=encoder_config.pretrained,
        device=device,
        feature_mode=encoder_config.feature_mode,
    )
    transform = build_transform(model, encoder_config.image_size)
    transform_config = resolve_transform_config(model, encoder_config.image_size)
    weights_hash = encoder_state_sha256(model)

    started = time.perf_counter()
    features = extract_features(
        model,
        transform,
        image_paths,
        device=device,
        batch_size=encoder_config.batch_size,
        dtype=encoder_config.dtype,
        progress=progress,
        feature_mode=encoder_config.feature_mode,
    )
    elapsed = time.perf_counter() - started
    empty_device_cache(device)

    payload = {
        "features": features,
        "image_ids": list(image_ids),
        "meta": {
            **_cache_signature(encoder_config),
            "encoder_state_sha256": weights_hash,
            "transform": transform_config,
            "num_images": len(image_ids),
            "num_positions": int(features.shape[1]),
            "channels": int(features.shape[2]),
            "feature_shape": list(features.shape),
            "storage_dtype": str(features.dtype),
            "split": split,
            "created_at": iso_now(),
            "extract_seconds": round(elapsed, 2),
        },
    }

    # Publish the cache after the full write so an interrupted save can be retried.
    temporary_path = path.with_suffix(".pt.tmp")
    try:
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    size_mb = path.stat().st_size / (1024 * 1024)
    print(
        f"[features] saved {path} | shape={tuple(features.shape)} "
        f"dtype={features.dtype} size={size_mb:.1f} MB "
        f"in {elapsed:.1f}s ({len(image_paths) / max(elapsed, 1e-9):.1f} img/s)"
    )
    return payload


def load_feature_cache(path: str | Path, encoder_config: EncoderConfig | None = None) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Feature cache not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {"features", "image_ids", "meta"}
    if not required.issubset(payload):
        raise ValueError(f"{path} is not a caption feature cache")
    if encoder_config is not None:
        validate_cache_meta(payload["meta"], encoder_config)
    if not isinstance(payload["features"], torch.Tensor):
        raise ValueError(f"{path}: 'features' is not a tensor")
    if payload["features"].ndim != 3:
        raise ValueError(f"{path}: expected [N, positions, channels] features")
    if len(payload["features"]) != len(payload["image_ids"]):
        raise ValueError(f"{path}: features/image_ids length mismatch")
    return payload


def ensure_feature_cache(
    encoder_config: EncoderConfig,
    split: str,
    image_paths: Sequence[Path],
    image_ids: Sequence[str],
    *,
    device: torch.device,
    cache_dir: str | Path,
    force: bool = False,
    progress: bool = True,
) -> dict:
    """Load the split cache, rebuilding it if missing/forced or ids changed."""
    path = feature_cache_path(cache_dir, encoder_config, split)
    if path.is_file() and not force:
        payload = load_feature_cache(path, encoder_config)
        if list(payload["image_ids"]) == list(image_ids):
            print(
                f"[features] reusing {path} | shape={tuple(payload['features'].shape)} "
                f"({payload['features'].dtype})"
            )
            return payload
        print(
            f"[features] cache image ids do not match the current label file; "
            f"rebuilding {split}"
        )
    return build_feature_cache(
        encoder_config,
        image_paths,
        image_ids,
        split,
        device=device,
        cache_dir=cache_dir,
        progress=progress,
    )

