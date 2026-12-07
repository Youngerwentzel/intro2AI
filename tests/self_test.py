#!/usr/bin/env python3
"""Fast offline checks for the caption pipeline (no encoder download required).

Run from the repository root:

    python tests/self_test.py
    python tests/self_test.py --data-root /path/to/AIAA2205Project --with-minilm

The optional MiniLM check loads the 87 MB local evaluator and verifies that the
metric reproduces the course notebook/``eval.py`` value (0.512660) on the
provided example validation predictions.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from caption.config import ExperimentConfig, resolve_data_root  # noqa: E402
from caption.data import (  # noqa: E402
    BOS_ID,
    EOS_ID,
    PAD_ID,
    CaptionVocabulary,
    load_split,
)
from caption.ensemble import generate_ensemble, generate_ensemble_multifeature  # noqa: E402
from caption.evaluator import MiniLMEvaluator  # noqa: E402
from caption.model import CaptionModel  # noqa: E402
from caption.pipeline import (  # noqa: E402
    build_model_from_checkpoint,
    load_checkpoint,
    write_predictions_csv,
)
from caption.train import save_training_checkpoint  # noqa: E402

EXAMPLE_SCORE = 0.512660


def check_config() -> None:
    cfg = ExperimentConfig.from_yaml(ROOT / "configs" / "baseline.yaml")
    cfg.validate()
    assert cfg.model.num_layers == 2 and cfg.model.bridge == "linear_ln_dropout"
    assert cfg.data.max_len < cfg.model.max_seq_len
    for path in sorted((ROOT / "configs").rglob("*.yaml")):
        variant = ExperimentConfig.from_yaml(path)
        variant.validate()
    print("[ok] configs/*.yaml load and validate")


def check_vocabulary() -> CaptionVocabulary:
    descriptions = ["a dog runs.", "a dog runs!", "a cat sits."]
    vocab = CaptionVocabulary.build(descriptions, min_freq=2)
    assert vocab.tokens[:4] == ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
    assert "dog" in vocab.word2idx and "runs" in vocab.word2idx
    assert "cat" not in vocab.word2idx  # appears once, below min_freq=2
    ids = vocab.encode("a dog runs.", max_len=36)
    assert ids[0] == BOS_ID and ids[-1] == EOS_ID
    assert vocab.decode(ids) == "a dog runs."
    truncated = vocab.encode("a dog runs.", max_len=4)
    assert len(truncated) == 4 and truncated[-1] == EOS_ID
    print(f"[ok] vocabulary build/encode/decode/truncate (size={len(vocab)})")
    return vocab


def check_model(vocab_size: int = 25) -> None:
    torch.manual_seed(0)
    model = CaptionModel(
        vocab_size=vocab_size,
        encoder_dim=8,
        d_model=32,
        nhead=2,
        num_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_seq_len=16,
        max_img_tokens=16,
    )
    features = torch.randn(3, 9, 8)
    tokens = torch.tensor([[BOS_ID, 5, 6, EOS_ID], [BOS_ID, 7, EOS_ID, PAD_ID]])
    logits = model(features[:2], tokens)
    assert logits.shape == (2, 4, vocab_size)
    assert torch.isfinite(logits).all()

    generated = model.generate(features[:2], max_new_tokens=6, min_new_tokens=1)
    assert len(generated) == 2
    for ids in generated:
        assert ids, "greedy generation must not be empty"
        assert all(token not in (BOS_ID, PAD_ID, EOS_ID, 3) for token in ids)
    print("[ok] model forward shape/finite + greedy generation is non-empty")


def check_ensemble(vocab_size: int = 25) -> None:
    torch.manual_seed(0)
    models = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        models.append(
            CaptionModel(
                vocab_size=vocab_size,
                encoder_dim=8,
                d_model=32,
                nhead=2,
                num_layers=1,
                dim_feedforward=64,
                dropout=0.0,
                max_seq_len=16,
                max_img_tokens=16,
            )
        )
    features = torch.randn(3, 9, 8)
    generated = generate_ensemble(models, [0.5, 0.5], features, max_new_tokens=6)
    assert len(generated) == 3
    for ids in generated:
        assert ids
        assert all(token not in (BOS_ID, PAD_ID, EOS_ID, 3) for token in ids)
    print("[ok] two-model ensemble generation is non-empty and special-token free")

    torch.manual_seed(2)
    mixed_model = CaptionModel(
        vocab_size=vocab_size,
        encoder_dim=12,
        d_model=32,
        nhead=2,
        num_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_seq_len=16,
        max_img_tokens=16,
    )
    mixed = generate_ensemble_multifeature(
        [models[0], mixed_model],
        [0.6, 0.4],
        [features, torch.randn(3, 9, 12)],
        max_new_tokens=6,
    )
    assert len(mixed) == 3 and all(mixed)
    print("[ok] mixed-feature ensemble generation is non-empty")


def check_gated_model(vocab_size: int = 25) -> None:
    from caption.ensemble_equal_weight import generate_equal_weight_beam
    from caption.model import build_model_from_architecture

    torch.manual_seed(0)
    model = CaptionModel(
        vocab_size=vocab_size,
        encoder_dim=12,
        d_model=32,
        nhead=2,
        num_layers=2,
        dim_feedforward=64,
        dropout=0.0,
        max_seq_len=16,
        max_img_tokens=16,
        cross_attention="gated_two_stage",
        stage_channels=[8, 4],
    )
    features = torch.randn(3, 9, 12)
    tokens = torch.tensor([[BOS_ID, 5, 6, EOS_ID], [BOS_ID, 7, EOS_ID, PAD_ID]])
    logits = model(features[:2], tokens)
    assert logits.shape == (2, 4, vocab_size) and torch.isfinite(logits).all()

    deep, shallow = model.encode_visual_stages(features)
    assert deep.shape == (3, 9, 32) and shallow.shape == (3, 9, 32)
    assert torch.count_nonzero(model.decoder.final_layer.gate.weight) == 0
    assert torch.count_nonzero(model.decoder.final_layer.gate.bias) == 0

    greedy = model.generate(features[:2], max_new_tokens=6, min_new_tokens=1)
    beam = model.generate(
        features[:2], max_new_tokens=6, min_new_tokens=1, beam_size=3, length_penalty=1.0
    )
    for ids in greedy + beam:
        assert ids, "generation must not be empty"
        assert all(token not in (BOS_ID, PAD_ID, EOS_ID, 3) for token in ids)

    clone = build_model_from_architecture(model.config_dict())
    clone.load_state_dict(model.state_dict())
    clone.eval()
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(features[:2], tokens), clone(features[:2], tokens))

    pair = generate_equal_weight_beam(
        [model, clone], features[:2], beam_size=2, length_penalty=1.0, max_new_tokens=6
    )
    assert len(pair) == 2 and all(pair)
    print("[ok] gated two-stage cross-attention: forward/greedy/beam/ensemble, gate=0.5")


def check_checkpoint(vocab: CaptionVocabulary) -> None:
    torch.manual_seed(0)
    model = CaptionModel(
        vocab_size=len(vocab),
        encoder_dim=8,
        d_model=32,
        nhead=2,
        num_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        max_seq_len=16,
        max_img_tokens=16,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    cfg = ExperimentConfig()
    features = torch.randn(2, 9, 8)
    tokens = torch.tensor([[BOS_ID, 4, EOS_ID, PAD_ID], [BOS_ID, 5, 6, EOS_ID]])
    model.eval()
    with torch.no_grad():
        expected = model(features, tokens[:, :-1])

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.pt"
        save_training_checkpoint(
            path,
            model,
            optimizer,
            cfg,
            vocab,
            epoch=0,
            global_step=1,
            best_score=0.0,
            best_epoch=0,
            bad_epochs=0,
            feature_meta={},
            include_optimizer=True,
        )
        assert path.stat().st_size > 0
        checkpoint = load_checkpoint(path)
        restored, restored_vocab = build_model_from_checkpoint(checkpoint, "cpu")
        with torch.no_grad():
            actual = restored(features, tokens[:, :-1])
        torch.testing.assert_close(expected, actual)
        assert restored_vocab.decode(tokens[0]) == vocab.decode(tokens[0])
    print("[ok] checkpoint save/load reproduces logits (optimizer state included)")


def check_prediction_csv() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "predictions.csv"
        write_predictions_csv(path, ["validation_00001", "validation_00002"], ["a dog.", "a cat."])
        text = path.read_text(encoding="utf-8").strip().splitlines()
        assert text[0] == "image_id,description"
        assert len(text) == 3
        try:
            write_predictions_csv(path, ["a", "b"], ["ok", ""])
        except ValueError:
            pass
        else:
            raise AssertionError("empty descriptions must be rejected")
        try:
            write_predictions_csv(path, ["a", "a"], ["x", "y"])
        except ValueError:
            pass
        else:
            raise AssertionError("duplicate image ids must be rejected")
    print("[ok] prediction CSV writer enforces header, non-empty text, unique ids")


def check_data(data_root: Path) -> None:
    train = load_split(data_root / "Training_Labels.csv", data_root / "Training")
    val = load_split(data_root / "Validation_Labels.csv", data_root / "Validation")
    assert len(train.frame) == 12000, len(train.frame)
    assert len(val.frame) == 2500, len(val.frame)
    assert train.frame["image_id"].is_unique and val.frame["image_id"].is_unique
    vocab = CaptionVocabulary.build(train.frame["description"], min_freq=2)
    lengths = [len(vocab.encode(text, max_len=None)) for text in train.frame["description"]]
    print(
        f"[ok] data: {len(train.frame)} train / {len(val.frame)} val images, "
        f"vocab={len(vocab)}, max caption={max(lengths)} tokens"
    )
    assert max(lengths) <= 36, "update data.max_len if captions get longer"


def check_minilm(data_root: Path) -> None:
    evaluator = MiniLMEvaluator(data_root / "Text_Embedding_Model", device="cpu")
    score = evaluator.score_csv(
        data_root / "Validation_Predictions_Example.csv",
        data_root / "Validation_Labels.csv",
    )
    print(f"[ok] MiniLM example score = {score:.6f} (expected {EXAMPLE_SCORE:.6f})")
    assert abs(score - EXAMPLE_SCORE) < 1e-3, score
    assert abs(evaluator.score(["a dog."], ["a dog."]) - 1.0) < 1e-5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--with-minilm", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    check_config()
    vocab = check_vocabulary()
    check_model()
    check_gated_model()
    check_ensemble()
    check_checkpoint(vocab)
    check_prediction_csv()
    if args.data_root or args.with_minilm:
        data_root = resolve_data_root(args.data_root, repo_root=ROOT)
        check_data(data_root)
        if args.with_minilm:
            check_minilm(data_root)
    else:
        print("[skip] data/MiniLM checks (pass --data-root ... --with-minilm)")
    print("\nAll self-tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
