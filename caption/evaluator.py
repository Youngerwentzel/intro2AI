"""Frozen MiniLM semantic-similarity evaluator.

Implements exactly the course metric from ``Computing_Text_Similarity.ipynb``:

1. ``AutoModel`` last hidden state,
2. attention-mask weighted mean pooling,
3. L2 normalisation to 384 dimensions,
4. cosine similarity (dot product) per image,
5. arithmetic mean over images.

The embedding model is frozen and used for scoring only; it is never optimised
and never back-propagated through.  Scores are used for checkpoint selection and
hyper-parameter comparison, which the assignment explicitly permits.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .utils import get_device

EXPECTED_EMBEDDING_DIM = 384
DEFAULT_BATCH_SIZE = 64
DEFAULT_MAX_LENGTH = 64


class MiniLMEvaluator:
    """Loads ``Text_Embedding_Model/`` once and scores captions on demand."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str | torch.device = "auto",
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_length: int = DEFAULT_MAX_LENGTH,
    ):
        self.model_dir = Path(model_dir).expanduser()
        if not self.model_dir.is_dir():
            raise FileNotFoundError(
                f"MiniLM directory not found: {self.model_dir}. "
                "Pass the course data root with --data-root."
            )
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if max_length < 1:
            raise ValueError("max_length must be >= 1")

        self.device = (
            get_device(device if isinstance(device, str) else str(device))
            if not isinstance(device, torch.device)
            else device
        )
        self.batch_size = batch_size
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir), local_files_only=True
        )
        self.model = AutoModel.from_pretrained(
            str(self.model_dir), local_files_only=True
        )
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)

        self._reference_key: str | None = None
        self._reference_embeddings: torch.Tensor | None = None

    # -- encoding -----------------------------------------------------------
    @staticmethod
    def _validate_texts(texts: list[str], name: str) -> list[str]:
        if not isinstance(texts, (list, tuple)):
            raise TypeError(f"{name} must be a list of strings")
        cleaned: list[str] = []
        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(f"{name}[{index}] must be a string")
            text = text.strip()
            if not text:
                raise ValueError(f"{name}[{index}] is empty; captions must be non-empty")
            cleaned.append(text)
        if not cleaned:
            raise ValueError(f"{name} is empty")
        return cleaned

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        """Return L2-normalised ``[N, 384]`` float32 CPU embeddings."""
        texts = self._validate_texts(texts, "texts")
        batches: list[torch.Tensor] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            tokens = {name: tensor.to(self.device) for name, tensor in tokens.items()}
            hidden = self.model(**tokens).last_hidden_state
            mask = tokens["attention_mask"]
            pooled = (hidden * mask.unsqueeze(-1).to(hidden.dtype)).sum(dim=1) / torch.clamp(
                mask.sum(dim=1, keepdim=True).to(hidden.dtype), min=1e-9
            )
            batches.append(F.normalize(pooled.float(), p=2, dim=1).cpu())

        embeddings = torch.cat(batches, dim=0)
        if embeddings.shape[1] != EXPECTED_EMBEDDING_DIM:
            raise ValueError(
                f"Expected {EXPECTED_EMBEDDING_DIM}-dim embeddings, got "
                f"{tuple(embeddings.shape)}; check Text_Embedding_Model/"
            )
        return embeddings

    # -- scoring ------------------------------------------------------------
    @staticmethod
    def _fingerprint(texts: list[str]) -> str:
        digest = hashlib.sha256()
        for text in texts:
            digest.update(text.encode("utf-8"))
            digest.update(b"\x1f")
        return digest.hexdigest()

    def prepare_references(self, references: list[str]) -> torch.Tensor:
        """Encode and cache reference embeddings (they do not change per epoch)."""
        references = self._validate_texts(references, "references")
        key = self._fingerprint(references)
        if key != self._reference_key:
            self._reference_embeddings = self.encode_texts(references)
            self._reference_key = key
        assert self._reference_embeddings is not None
        return self._reference_embeddings

    def score_detailed(
        self,
        predictions: list[str],
        references: list[str],
    ) -> tuple[float, list[float]]:
        """Return ``(mean_similarity, per_image_similarities)``."""
        if len(predictions) != len(references):
            raise ValueError(
                f"predictions/references length mismatch: "
                f"{len(predictions)} vs {len(references)}"
            )
        predictions = self._validate_texts(predictions, "predictions")
        reference_embeddings = self.prepare_references(references)
        prediction_embeddings = self.encode_texts(predictions)
        per_image = torch.sum(prediction_embeddings * reference_embeddings, dim=1)
        return float(per_image.mean().item()), per_image.tolist()

    def score(
        self,
        predictions: list[str],
        references: list[str],
    ) -> float:
        """Mean cosine similarity between paired captions."""
        return self.score_detailed(predictions, references)[0]

    # -- CSV helpers --------------------------------------------------------
    def score_csv(
        self,
        predictions_csv: str | Path,
        references_csv: str | Path,
        *,
        strict: bool = True,
        verbose: bool = True,
    ) -> float:
        predictions = _read_predictions(predictions_csv)
        references = _read_references(references_csv)
        merged = _align(predictions, references, strict=strict)
        if verbose:
            print(
                f"Aligned {len(merged)} image(s) by image_id "
                f"({len(predictions)} predictions, {len(references)} references)."
            )
        return self.score(
            merged["predicted_description"].tolist(),
            merged["reference_description"].tolist(),
        )


# ---------------------------------------------------------------------------
# CSV alignment (also usable without loading MiniLM)
# ---------------------------------------------------------------------------
def _read_predictions(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Prediction CSV not found: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame.columns = [str(column).strip() for column in frame.columns]
    if "image_id" not in frame.columns or "description" not in frame.columns:
        raise ValueError(
            f"{path} must have 'image_id' and 'description' columns; "
            f"found {list(frame.columns)}"
        )
    frame = frame.copy()
    frame["image_id"] = frame["image_id"].map(_normalise_image_id)
    frame["description"] = frame["description"].map(_clean_description)
    if frame["image_id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate image_id values")
    return frame[["image_id", "description"]]


def _read_references(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Reference CSV not found: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame.columns = [str(column).strip() for column in frame.columns]
    if "image_filename" in frame.columns:
        id_column = "image_filename"
    elif "image_id" in frame.columns:
        id_column = "image_id"
    else:
        raise ValueError(f"{path} must contain 'image_filename' or 'image_id'")
    if "description" not in frame.columns:
        raise ValueError(f"{path} must contain 'description'")
    frame = frame.copy()
    frame["image_id"] = frame[id_column].map(_normalise_image_id)
    frame["description"] = frame["description"].map(_clean_description)
    if frame["image_id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate image_id values")
    return frame[["image_id", "description"]]


def _normalise_image_id(value) -> str:
    if pd.isna(value):
        raise ValueError("Found a missing image_id")
    text = str(value).strip().replace("\\", "/")
    if not text:
        raise ValueError("Found an empty image_id")
    return Path(text).stem


def _clean_description(value) -> str:
    if pd.isna(value):
        raise ValueError("Found a missing description")
    text = str(value).strip()
    if not text:
        raise ValueError("Found an empty description")
    return text


def _align(
    predictions: pd.DataFrame,
    references: pd.DataFrame,
    *,
    strict: bool = True,
) -> pd.DataFrame:
    merged = references.rename(columns={"description": "reference_description"}).merge(
        predictions.rename(columns={"description": "predicted_description"}),
        on="image_id",
        how="inner",
        validate="one_to_one",
    )
    merged = merged.sort_values("image_id", kind="stable").reset_index(drop=True)

    reference_ids = set(references["image_id"])
    prediction_ids = set(predictions["image_id"])
    missing = reference_ids - prediction_ids
    extra = prediction_ids - reference_ids
    if (missing or extra) and strict:
        problems = []
        if missing:
            problems.append(
                f"{len(missing)} reference id(s) have no prediction "
                f"(e.g. {sorted(missing)[:5]})"
            )
        if extra:
            problems.append(
                f"{len(extra)} prediction id(s) are not in the references "
                f"(e.g. {sorted(extra)[:5]})"
            )
        raise ValueError(
            "Prediction and reference image_ids do not match: "
            + "; ".join(problems)
        )
    if merged.empty:
        raise ValueError("No image_ids matched between predictions and references")
    return merged
