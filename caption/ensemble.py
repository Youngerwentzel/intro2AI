"""Output-level ensemble of complete captioning models.

The ensemble averages the **next-token logits** of several independently trained
models and picks the argmax.  Each model keeps its own bridge and decoder; they may
share one frozen encoder.  This is not weight splicing: every member is a complete
model trained on its own.

Two entry points are provided:

* :func:`generate_ensemble` — all members use the same visual feature tensor.
* :func:`generate_ensemble_multifeature` — each member gets its own feature tensor,
  which is needed when members use different encoder feature modes
  (e.g. ``spatial`` and ``spatial_multilevel``).
"""

from __future__ import annotations

import torch

from .data import BOS_ID, EOS_ID, PAD_ID, UNK_ID


@torch.no_grad()
def generate_ensemble_multifeature(
    models: list,
    weights: list[float],
    features_list: list[torch.Tensor],
    *,
    bos_id: int = BOS_ID,
    eos_id: int = EOS_ID,
    pad_id: int = PAD_ID,
    unk_id: int = UNK_ID,
    max_new_tokens: int = 25,
    min_new_tokens: int = 1,
    forbid_unk: bool = True,
) -> list[list[int]]:
    """Greedy-decode with a weighted average of member logits.

    ``models`` are :class:`caption.model.CaptionModel` instances; ``features_list``
    contains one ``[B, positions, channels]`` tensor per model.  Returns token ids
    without BOS/EOS/PAD, exactly like ``CaptionModel.generate``.
    """
    if not models:
        raise ValueError("At least one ensemble member is required")
    if len(models) != len(weights) or len(models) != len(features_list):
        raise ValueError("models, weights and features_list must have the same length")
    total_weight = float(sum(weights))
    if total_weight <= 0:
        raise ValueError("Ensemble weights must sum to a positive value")

    was_training = [model.training for model in models]
    for model in models:
        model.eval()
    try:
        memories = [
            model.encode_visual(features)
            for model, features in zip(models, features_list)
        ]
        stage_memories = [
            model.encode_visual_stages(features)
            for model, features in zip(models, features_list)
        ]
        batch = features_list[0].shape[0]
        if any(features.shape[0] != batch for features in features_list):
            raise ValueError("All ensemble feature tensors must have the same batch size")
        device = features_list[0].device
        tokens = torch.full((batch, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(batch, dtype=torch.bool, device=device)
        generated: list[list[int]] = [[] for _ in range(batch)]

        for step in range(max_new_tokens):
            length = tokens.shape[1]
            positions = torch.arange(length, device=device).unsqueeze(0)
            causal_mask = torch.ones(
                length, length, dtype=torch.bool, device=device
            ).triu(1)
            logits = 0.0
            for model, memory, stages, weight in zip(models, memories, stage_memories, weights):
                if weight == 0:
                    continue
                target = (
                    model.decoder.token_embedding(tokens)
                    + model.decoder.position_embedding(positions)
                )
                hidden = model.decoder.decode_hidden(
                    target, memory, stages, tgt_mask=causal_mask
                )
                logits = logits + weight * model.decoder.output(hidden[:, -1, :])
            logits = logits / total_weight
            logits = logits.clone()
            logits[:, bos_id] = float("-inf")
            logits[:, pad_id] = float("-inf")
            if forbid_unk:
                logits[:, unk_id] = float("-inf")
            if step < min_new_tokens:
                logits[:, eos_id] = float("-inf")

            next_token = logits.argmax(dim=-1)
            next_token = torch.where(
                finished, torch.full_like(next_token, eos_id), next_token
            )
            tokens = torch.cat([tokens, next_token.unsqueeze(1)], dim=1)
            finished = finished | next_token.eq(eos_id)

            for row, token in enumerate(next_token.tolist()):
                if not finished[row] and token != eos_id:
                    generated[row].append(token)
            if finished.all():
                break
        return generated
    finally:
        for model, training in zip(models, was_training):
            model.train(training)


def generate_ensemble(
    models: list,
    weights: list[float],
    features: torch.Tensor,
    **kwargs,
) -> list[list[int]]:
    """Convenience wrapper when all members share one feature tensor."""
    return generate_ensemble_multifeature(
        models, weights, [features] * len(models), **kwargs
    )
