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
        stage_memories = [model.encode_visual_stages(features) for model in models]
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


@torch.no_grad()
def generate_equal_weight_beam(
    models: list,
    features: torch.Tensor,
    *,
    beam_size: int,
    length_penalty: float,
    max_new_tokens: int = 25,
    min_new_tokens: int = 1,
    forbid_unk: bool = True,
) -> list[list[int]]:
    """Decode two models with an equal mixture of their next-token probabilities."""
    from math import isfinite, log

    from .model import search_beam

    if len(models) != 2:
        raise ValueError("Exactly two models are required")
    vocab_size = models[0].decoder.output.out_features
    if not 1 <= beam_size <= vocab_size - 3 - int(forbid_unk):
        raise ValueError("Invalid beam size for this vocabulary")
    if not isfinite(length_penalty):
        raise ValueError("length_penalty must be finite")

    memories = [model.encode_visual(features).repeat_interleave(beam_size, dim=0)
                for model in models]
    stage_memories = []
    for model in models:
        stages = model.encode_visual_stages(features)
        stage_memories.append(
            None
            if stages is None
            else tuple(stage.repeat_interleave(beam_size, dim=0) for stage in stages)
        )

    def next_log_probs(tokens):
        first, second = [
            model.decoder(memory, tokens, stages)[:, -1].float().log_softmax(-1)
            for model, memory, stages in zip(models, memories, stage_memories)
        ]
        return torch.logaddexp(first, second) - log(2.0)

    return search_beam(
        next_log_probs, features.size(0), features.device, vocab_size, beam_size,
        BOS_ID, EOS_ID, PAD_ID, UNK_ID, max_new_tokens, min_new_tokens,
        forbid_unk, length_penalty,
    )
