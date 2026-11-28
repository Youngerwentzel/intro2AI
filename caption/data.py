"""Caption labels, tokenisation, vocabulary, and the cached-feature dataset.

Only ``Training_Labels.csv`` is ever used to build the vocabulary.  Validation
captions are read for scoring/early stopping and Test captions do not exist in
the provided data.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import torch
from torch.utils.data import Dataset

SPECIAL_TOKENS: tuple[str, ...] = ("<PAD>", "<BOS>", "<EOS>", "<UNK>")
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3

# Same tokenisation as the team's preliminary encoder+decoder prototype:
# lowercase words/numbers/contractions and punctuation as separate tokens.
_TOKEN_PATTERN = re.compile(r"[a-z0-9']+|[.,!?;:]")


def tokenize(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(str(text).lower().strip())


class CaptionVocabulary:
    """Bidirectional token <-> id mapping with the four special tokens fixed at 0-3."""

    def __init__(self, tokens: Sequence[str], min_freq: int = 2):
        if list(tokens[:4]) != list(SPECIAL_TOKENS):
            raise ValueError(f"Vocabulary must start with {SPECIAL_TOKENS}")
        if len(set(tokens)) != len(tokens):
            raise ValueError("Vocabulary contains duplicate tokens")
        self.tokens: list[str] = list(tokens)
        self.min_freq = int(min_freq)
        self.word2idx: dict[str, int] = {word: i for i, word in enumerate(tokens)}
        self.idx2word: dict[int, str] = {i: word for i, word in enumerate(tokens)}

    # -- construction -------------------------------------------------------
    @classmethod
    def build(
        cls,
        descriptions: Iterable[str],
        min_freq: int = 2,
        max_size: int | None = None,
    ) -> "CaptionVocabulary":
        counter: Counter[str] = Counter()
        for description in descriptions:
            counter.update(tokenize(description))
        words = [
            word
            for word, count in counter.most_common()  # stable: frequency, then first seen
            if count >= min_freq and word not in SPECIAL_TOKENS
        ]
        if max_size is not None:
            words = words[: max(0, max_size - len(SPECIAL_TOKENS))]
        return cls(list(SPECIAL_TOKENS) + words, min_freq=min_freq)

    # -- ids ----------------------------------------------------------------
    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        """``[BOS] ... [EOS]``; truncate the body (never BOS/EOS) to ``max_len``."""
        ids = [BOS_ID]
        ids += [self.word2idx.get(token, UNK_ID) for token in tokenize(text)]
        if max_len is not None:
            if max_len < 3:
                raise ValueError("max_len must be >= 3")
            ids = ids[: max_len - 1]
        return ids + [EOS_ID]

    def decode(self, ids: Sequence[int], *, keep_special: bool = False) -> str:
        words: list[str] = []
        for index in ids:
            index = int(index)
            if index == EOS_ID:
                break
            if index in (PAD_ID, BOS_ID):
                continue
            if index == UNK_ID:
                if keep_special:
                    words.append("<UNK>")
                continue
            word = self.idx2word.get(index)
            if word is None:
                continue
            words.append(word)
        return format_caption(words)

    # -- serialisation ------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "special_tokens": list(SPECIAL_TOKENS),
            "min_freq": self.min_freq,
            "tokens": self.tokens,
            "size": len(self.tokens),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "CaptionVocabulary":
        return cls(payload["tokens"], min_freq=int(payload.get("min_freq", 2)))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, ensure_ascii=False)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "CaptionVocabulary":
        with Path(path).open(encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def __len__(self) -> int:
        return len(self.tokens)


def format_caption(words: Sequence[str]) -> str:
    """Join tokens into readable text (no space before punctuation)."""
    text = " ".join(words).strip()
    return re.sub(r"\s+([.,!?;:])", r"\1", text)


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SplitInfo:
    frame: pd.DataFrame
    labels_path: Path
    image_dir: Path


def load_split(
    labels_path: str | Path,
    image_dir: str | Path | None = None,
    *,
    require_images: bool = True,
) -> SplitInfo:
    """Read and validate one caption CSV.

    Returns a frame with columns ``image_id`` (filename stem), ``image_filename``
    and ``description``, in CSV order.  Image file existence is checked up front
    so a run never fails halfway through epoch 1 because of a missing file.
    """
    labels_path = Path(labels_path)
    if not labels_path.is_file():
        raise FileNotFoundError(f"Caption CSV not found: {labels_path}")

    frame = pd.read_csv(labels_path, encoding="utf-8-sig")
    frame.columns = [str(column).strip() for column in frame.columns]

    if "image_filename" in frame.columns:
        filename_column = "image_filename"
    elif "image_id" in frame.columns:
        filename_column = "image_id"
    else:
        raise ValueError(
            f"{labels_path} must contain 'image_filename' or 'image_id'; "
            f"found {list(frame.columns)}"
        )
    if "description" not in frame.columns:
        raise ValueError(f"{labels_path} must contain a 'description' column")

    if frame["description"].isna().any():
        raise ValueError(f"{labels_path} contains missing descriptions")
    frame["description"] = frame["description"].astype(str).str.strip()
    if (frame["description"] == "").any():
        raise ValueError(f"{labels_path} contains empty descriptions")

    image_ids = frame[filename_column].map(
        lambda value: Path(str(value).strip().replace("\\", "/")).stem
    )
    if image_ids.eq("").any():
        raise ValueError(f"{labels_path} contains empty image filenames")
    duplicates = image_ids[image_ids.duplicated()]
    if not duplicates.empty:
        raise ValueError(
            f"{labels_path} has duplicate image ids, e.g. {sorted(duplicates.unique())[:5]}"
        )

    frame = frame.copy()
    frame["image_id"] = image_ids
    frame["image_filename"] = frame[filename_column].astype(str).str.strip()

    image_dir_path = Path(image_dir) if image_dir is not None else labels_path.parent
    if require_images:
        missing = [
            name
            for name in frame["image_filename"]
            if not (image_dir_path / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} image(s) referenced by {labels_path.name} are "
                f"missing under {image_dir_path}, e.g. {missing[:5]}"
            )

    return SplitInfo(
        frame=frame[["image_id", "image_filename", "description"]].reset_index(drop=True),
        labels_path=labels_path,
        image_dir=image_dir_path,
    )


def captions_to_ids(
    descriptions: Iterable[str], vocabulary: CaptionVocabulary, max_len: int
) -> list[list[int]]:
    return [vocabulary.encode(text, max_len=max_len) for text in descriptions]


# ---------------------------------------------------------------------------
# Dataset over cached encoder features
# ---------------------------------------------------------------------------
class FeatureCaptionDataset(Dataset):
    """Pairs precomputed visual tokens ``[N, C]`` with encoded captions.

    Visual features stay in the cache dtype (float16) on CPU; the training loop
    casts each batch to float32 once it is on the accelerator.  Captions are
    padded per batch by ``collate_feature_captions``.
    """

    def __init__(self, features: torch.Tensor, captions: Sequence[Sequence[int]]):
        if features.ndim != 3:
            raise ValueError(f"features must be [N, positions, channels], got {tuple(features.shape)}")
        if len(features) != len(captions):
            raise ValueError(
                f"features/captions length mismatch: {len(features)} vs {len(captions)}"
            )
        self.features = features
        self.captions = [list(ids) for ids in captions]

    def __len__(self) -> int:
        return len(self.captions)

    def __getitem__(self, index: int):
        return self.features[index], torch.tensor(self.captions[index], dtype=torch.long)


def collate_feature_captions(batch):
    features, captions = zip(*batch)
    features = torch.stack(features, dim=0)
    max_len = max(len(caption) for caption in captions)
    padded = torch.full((len(captions), max_len), PAD_ID, dtype=torch.long)
    for row, caption in enumerate(captions):
        padded[row, : len(caption)] = caption
    return features, padded
