"""Output-level ensemble of complete captioning models.

The ensemble averages the **next-token logits** of several independently trained
models and picks the argmax.  Each model keeps its own bridge and decoder; they may
share one frozen encoder.  This is not weight splicing: every member is a complete
model trained on its own.
"""

from __future__ import annotations

import torch

from .data import BOS_ID, EOS_ID, PAD_ID, UNK_ID


@torch.no_grad()
def generate_ensemble(
    models: list,
    weights: list[float],
    features: torch.Tensor,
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

    ``models`` are :class:`caption.model.CaptionModel` instances; ``features`` is
    ``[B, positions, channels]``.  Returns token ids without BOS/EOS/PAD, exactly
    like ``CaptionModel.generate``.
    """
    if not models:
        raise ValueError("At least one ensemble member is required")
    if len(models) != len(weights):
        raise ValueError("models and weights must have the same length")
    total_weight = float(sum(weights))
    if total_weight <= 0:
        raise ValueError("Ensemble weights must sum to a positive value")

    was_training = [model.training for model in models]
    for model in models:
        model.eval()
    try:
        memories = [model.encode_visual(features) for model in models]
        batch = features.shape[0]
        device = features.device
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
            for model, memory, weight in zip(models, memories, weights):
                if weight == 0:
                    continue
                target = (
                    model.decoder.token_embedding(tokens)
                    + model.decoder.position_embedding(positions)
                )
                hidden = model.decoder.transformer(
                    target, memory, tgt_mask=causal_mask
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
