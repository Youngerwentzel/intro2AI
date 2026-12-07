"""Typed experiment configuration.

Every run is fully described by one YAML file (see ``configs/``).  The file is
loaded into the dataclasses below so that typos in key names fail loudly instead
of being silently ignored, and the resolved configuration is copied into the run
directory for reproducibility.
"""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import yaml

# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


@dataclass
class DataConfig:
    """Where the course data lives inside ``data_root`` and how captions are encoded."""

    train_labels: str = "Training_Labels.csv"
    val_labels: str = "Validation_Labels.csv"
    train_dir: str = "Training"
    val_dir: str = "Validation"
    test_dir: str = "Test"

    # Maximum caption length in *tokens*, including BOS and EOS.
    max_len: int = 36
    # Words/tokens seen fewer than min_freq times in the training captions map to <UNK>.
    min_freq: int = 2


@dataclass
class EncoderConfig:
    """Frozen pretrained image encoder and the feature cache it produces."""

    name: str = "maxvit_tiny_tf_512.in1k"
    pretrained: bool = True
    # "spatial" keeps the [C, H, W] feature map as C-major tokens,
    # e.g. [512, 16, 16] -> [256, 512].
    # "spatial_multilevel" aligns and concatenates the last two stages.
    feature_mode: str = "spatial"
    image_size: int = 512
    # Images per encoder forward pass (feature-cache construction only).
    batch_size: int = 8
    cache_dir: str = "features"
    # Storage dtype of the cached features. float16 halves disk/RAM use; the
    # trainer casts each batch back to float32 before the bridge.
    dtype: str = "float16"


@dataclass
class ModelConfig:
    """Bridge + Transformer decoder.  The encoder is not part of the trained model."""

    encoder_dim: int = 512  # MaxViT-T last stage; checked against the cache.
    d_model: int = 256
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 512
    dropout: float = 0.1
    # "linear_ln_dropout" (baseline), "linear_ln", or "linear".
    bridge: str = "linear_ln_dropout"
    # "single" reads the fused memory in every block (baseline). "gated_two_stage"
    # keeps the fused memory for the early blocks but makes the final block read the
    # final-stage and penultimate-stage tokens through two separate cross-attention
    # paths, mixed by a learned per-position gate (experiment B).
    cross_attention: str = "single"
    # Encoder channels of [final stage, penultimate stage]; required and summing to
    # encoder_dim when cross_attention == "gated_two_stage".
    stage_channels: list[int] | None = None
    max_seq_len: int = 40
    max_img_tokens: int = 256


@dataclass
class TrainConfig:
    batch_size: int = 32
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_steps: int = 100
    label_smoothing: float = 0.0
    seed: int = 42
    patience: int = 4
    min_delta: float = 1e-4
    # Run validation every N epochs (1 = after every epoch).
    val_every: int = 1
    num_workers: int = 0


@dataclass
class GenerationConfig:
    strategy: str = "greedy"
    max_new_tokens: int = 25
    # Force at least one generated token so a description is never empty.
    min_new_tokens: int = 1
    forbid_unk: bool = True


@dataclass
class EvalConfig:
    """Frozen MiniLM evaluator; ``model_dir`` is relative to ``data_root``."""

    model_dir: str = "Text_Embedding_Model"
    batch_size: int = 64
    max_length: int = 64


@dataclass
class ExperimentConfig:
    name: str = "maxvit_tiny_512"
    output_dir: str = "runs/maxvit_tiny_512"
    seed: int = 42
    device: str = "auto"  # auto | mps | cuda | cpu
    data_root: str | None = None
    data: DataConfig = field(default_factory=DataConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # -- construction -------------------------------------------------------
    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExperimentConfig":
        return _build(cls, raw, name=cls.__name__)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        path = Path(path)
        with path.open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        if not isinstance(raw, dict):
            raise TypeError(f"{path}: top level of a config must be a mapping")
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)
        return path

    # -- validation ---------------------------------------------------------
    def validate(self) -> None:
        if not self.output_dir:
            raise ValueError("output_dir must not be empty")
        if self.data.max_len < 3:
            raise ValueError("data.max_len must be at least 3 (BOS + token + EOS)")
        if self.data.min_freq < 1:
            raise ValueError("data.min_freq must be >= 1")
        if self.encoder.feature_mode not in {"spatial", "spatial_multilevel"}:
            raise ValueError("encoder.feature_mode must be 'spatial' or 'spatial_multilevel'")
        if self.encoder.dtype not in {"float16", "float32"}:
            raise ValueError("encoder.dtype must be 'float16' or 'float32'")
        if self.model.bridge not in {"linear", "linear_ln", "linear_ln_dropout"}:
            raise ValueError(
                "model.bridge must be 'linear', 'linear_ln', or 'linear_ln_dropout', "
                f"got {self.model.bridge!r}"
            )
        if self.model.cross_attention not in {"single", "gated_two_stage"}:
            raise ValueError(
                "model.cross_attention must be 'single' or 'gated_two_stage', "
                f"got {self.model.cross_attention!r}"
            )
        if self.model.cross_attention == "gated_two_stage":
            channels = self.model.stage_channels
            if not isinstance(channels, list) or len(channels) != 2 or any(int(c) <= 0 for c in channels):
                raise ValueError(
                    "model.stage_channels must be [final_stage_channels, "
                    f"penultimate_stage_channels] with two positive integers, got {channels!r}"
                )
            if sum(int(c) for c in channels) != int(self.model.encoder_dim):
                raise ValueError(
                    "model.stage_channels must sum to model.encoder_dim: "
                    f"{channels} vs {self.model.encoder_dim}"
                )
        elif self.model.stage_channels is not None:
            raise ValueError(
                "model.stage_channels is only valid when cross_attention == 'gated_two_stage'"
            )
        if self.model.d_model % self.model.nhead:
            raise ValueError("model.d_model must be divisible by model.nhead")
        if self.model.num_layers < 1:
            raise ValueError("model.num_layers must be >= 1")
        if self.model.max_seq_len <= self.data.max_len:
            raise ValueError(
                "model.max_seq_len must exceed data.max_len so <EOS> and the "
                "shifted decoder input always fit"
            )
        if self.train.batch_size < 1 or self.train.epochs < 1:
            raise ValueError("train.batch_size and train.epochs must be positive")
        if self.train.patience < 1:
            raise ValueError("train.patience must be >= 1")
        if self.train.val_every < 1:
            raise ValueError("train.val_every must be >= 1")
        if self.train.warmup_steps < 0:
            raise ValueError("train.warmup_steps must be >= 0")
        if not 0.0 <= self.train.label_smoothing < 1.0:
            raise ValueError("train.label_smoothing must be in [0, 1)")
        if self.generation.strategy != "greedy":
            raise ValueError("generation.strategy currently supports only 'greedy'")
        if self.generation.max_new_tokens < 1:
            raise ValueError("generation.max_new_tokens must be >= 1")
        if self.generation.min_new_tokens < 1:
            raise ValueError("generation.min_new_tokens must be >= 1")
        if self.data_root is not None and not Path(self.data_root).is_dir():
            raise FileNotFoundError(f"data_root does not exist: {self.data_root}")


# ---------------------------------------------------------------------------
# YAML -> dataclass conversion
# ---------------------------------------------------------------------------


def _build(cls: type, raw: Any, *, name: str) -> Any:
    if not isinstance(raw, dict):
        raise TypeError(f"{name}: expected a mapping, got {type(raw).__name__}")
    hints = get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(raw) - set(fields)
    if unknown:
        raise ValueError(
            f"{name}: unknown configuration key(s) {sorted(unknown)}; "
            f"allowed keys are {sorted(fields)}"
        )

    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        hint = hints[key]
        if dataclasses.is_dataclass(hint):
            kwargs[key] = _build(hint, value, name=f"{name}.{key}")
        else:
            kwargs[key] = value
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# Data-root discovery
# ---------------------------------------------------------------------------


def resolve_data_root(
    explicit: str | Path | None,
    config_value: str | None = None,
    *,
    repo_root: str | Path | None = None,
) -> Path:
    """Find the folder holding ``Training/``, ``Validation_Labels.csv``, etc.

    Priority: explicit CLI value, ``AIAA_DATA_ROOT`` environment variable,
    value from the YAML config, then a few conventional locations relative to
    the repository.  The data set itself is never copied into this repository.
    """
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_value = os.environ.get("AIAA_DATA_ROOT")
    if env_value:
        candidates.append(Path(env_value).expanduser())
    if config_value:
        candidates.append(Path(config_value).expanduser())

    repo = Path(repo_root) if repo_root else Path(__file__).resolve().parent.parent
    candidates += [
        repo / "data" / "AIAA2205Project",
        repo.parent / "AIAA2205Project",
        repo.parent / "intro2AI" / "AIAA2205Project",
        Path.cwd() / "AIAA2205Project",
        Path.home() / "Desktop" / "AIAA2205Project",
    ]

    tried: list[str] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in [Path(item) for item in tried]:
            continue
        tried.append(str(resolved))
        if (
            (resolved / "Training_Labels.csv").is_file()
            and (resolved / "Validation_Labels.csv").is_file()
            and (resolved / "Training").is_dir()
            and (resolved / "Validation").is_dir()
        ):
            return resolved

    raise FileNotFoundError(
        "Could not locate the course data folder (it must contain "
        "Training_Labels.csv, Validation_Labels.csv, Training/ and Validation/).\n"
        "Pass --data-root /path/to/AIAA2205Project or set AIAA_DATA_ROOT.\n"
        "Tried:\n  " + "\n  ".join(tried)
    )
