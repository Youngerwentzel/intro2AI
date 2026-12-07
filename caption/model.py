"""Trainable captioning model: visual bridge + Transformer decoder.

The frozen image encoder runs offline (see ``caption.features``); this module maps
its cached tokens to decoder memory and performs teacher-forced next-token
prediction and greedy generation.

Shapes
------
B batch, S visual positions (256 for MaxViT-T at 512x512; 49 for legacy B0),
C encoder channels (512), D model width (256), T tokens, V vocabulary size.
"""

from __future__ import annotations

from math import isfinite

import torch
from torch import nn

from .data import BOS_ID, EOS_ID, PAD_ID, UNK_ID


class VisualBridge(nn.Module):
    """Project encoder tokens ``[B, S, C]`` to decoder width ``[B, S, D]``.

    Supported variants: ``linear``, ``linear_ln``, and ``linear_ln_dropout`` (baseline).
    """

    def __init__(self, encoder_dim: int, d_model: int, kind: str = "linear_ln_dropout", dropout: float = 0.1):
        super().__init__()
        if kind == "linear":
            self.projection = nn.Linear(encoder_dim, d_model)
        elif kind in {"linear_ln", "linear_ln_dropout"}:
            layers = [nn.Linear(encoder_dim, d_model), nn.LayerNorm(d_model)]
            if kind == "linear_ln_dropout":
                layers.append(nn.Dropout(dropout))
            self.projection = nn.Sequential(*layers)
        else:
            raise ValueError(f"Unknown bridge kind {kind!r}")
        self.encoder_dim = int(encoder_dim)
        self.d_model = int(d_model)
        self.kind = kind

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != self.encoder_dim:
            raise ValueError(
                f"Bridge expects [B, S, {self.encoder_dim}] features, "
                f"got {tuple(features.shape)}"
            )
        return self.projection(features)


class CaptionDecoder(nn.Module):
    """Pre-LN Transformer decoder over token embeddings, cross-attending to visual memory."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_seq_len: int = 40,
        pad_idx: int = PAD_ID,
    ):
        super().__init__()
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pad_idx = pad_idx

        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.output = nn.Linear(d_model, vocab_size)

        self._reset_parameters(vocab_size, pad_idx)

    def _reset_parameters(self, vocab_size: int, pad_idx: int) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        with torch.no_grad():
            self.token_embedding.weight[pad_idx].fill_(0.0)

    def _causal_mask(self, length: int, device: torch.device) -> torch.Tensor:
        # bool mask: True means "not allowed"; same dtype as the padding mask.
        return torch.ones(length, length, dtype=torch.bool, device=device).triu(1)

    def forward(self, memory: torch.Tensor, input_tokens: torch.Tensor) -> torch.Tensor:
        if input_tokens.ndim != 2:
            raise ValueError(f"input_tokens must be [B, T], got {tuple(input_tokens.shape)}")
        batch, length = input_tokens.shape
        if length > self.max_seq_len:
            raise ValueError(
                f"Sequence length {length} exceeds max_seq_len {self.max_seq_len}"
            )
        positions = torch.arange(length, device=input_tokens.device).unsqueeze(0)
        target = self.dropout(
            self.token_embedding(input_tokens) + self.position_embedding(positions)
        )
        padding_mask = input_tokens.eq(self.pad_idx)
        hidden = self.transformer(
            target,
            memory,
            tgt_mask=self._causal_mask(length, input_tokens.device),
            tgt_key_padding_mask=padding_mask,
        )
        return self.output(hidden)


class CaptionModel(nn.Module):
    """Bridge + decoder with cached visual features as input."""

    def __init__(
        self,
        vocab_size: int,
        encoder_dim: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        bridge: str = "linear_ln_dropout",
        max_seq_len: int = 40,
        max_img_tokens: int = 196,
        pad_idx: int = PAD_ID,
    ):
        super().__init__()
        self.encoder_dim = int(encoder_dim)
        self.d_model = int(d_model)
        self.max_seq_len = int(max_seq_len)
        self.pad_idx = int(pad_idx)
        self.bridge = VisualBridge(encoder_dim, d_model, kind=bridge, dropout=dropout)
        self.image_position_embedding = nn.Embedding(max_img_tokens, d_model)
        nn.init.normal_(self.image_position_embedding.weight, mean=0.0, std=0.02)
        self.decoder = CaptionDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_seq_len=max_seq_len,
            pad_idx=pad_idx,
        )
        # Make the architecture easy to reconstruct from a checkpoint.
        self.architecture = {
            "vocab_size": int(vocab_size),
            "encoder_dim": int(encoder_dim),
            "d_model": int(d_model),
            "nhead": int(nhead),
            "num_layers": int(num_layers),
            "dim_feedforward": int(dim_feedforward),
            "dropout": float(dropout),
            "bridge": bridge,
            "max_seq_len": int(max_seq_len),
            "max_img_tokens": int(max_img_tokens),
            "pad_idx": int(pad_idx),
        }

    # -- visual memory ------------------------------------------------------
    def encode_visual(self, features: torch.Tensor) -> torch.Tensor:
        """``[B, S, C]`` encoder tokens -> ``[B, S, D]`` cross-attention memory."""
        if features.ndim != 3:
            raise ValueError(f"Expected [B, S, C] features, got {tuple(features.shape)}")
        positions = torch.arange(features.shape[1], device=features.device)
        memory = self.bridge(features)
        return memory + self.image_position_embedding(positions).unsqueeze(0)

    # -- training / scoring forward ----------------------------------------
    def forward(self, features: torch.Tensor, input_tokens: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encode_visual(features), input_tokens)

    # -- greedy generation --------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        features: torch.Tensor,
        *,
        bos_id: int = BOS_ID,
        eos_id: int = EOS_ID,
        pad_id: int = PAD_ID,
        unk_id: int = UNK_ID,
        max_new_tokens: int = 25,
        min_new_tokens: int = 1,
        forbid_unk: bool = True,
        beam_size: int = 1,
        length_penalty: float = 0.7,
    ) -> list[list[int]]:
        """Decode without reference prefixes using greedy search or a beam.

        BOS/PAD are always forbidden, EOS is forbidden for the first
        ``min_new_tokens`` steps and UNK is forbidden by default, so the output
        is always a non-empty, printable description. Length penalty only
        affects beam search. A value of zero uses cumulative log probability.
        """
        was_training = self.training
        self.eval()
        try:
            if beam_size > 1 and not isfinite(length_penalty):
                raise ValueError("length_penalty must be finite")
            memory = self.encode_visual(features)
            if beam_size < 1:
                raise ValueError("beam_size must be positive")
            if beam_size > 1:
                return self._generate_beam(
                    memory, beam_size, bos_id, eos_id, pad_id, unk_id,
                    max_new_tokens, min_new_tokens, forbid_unk, length_penalty,
                )
            batch = memory.shape[0]
            device = memory.device
            tokens = torch.full((batch, 1), bos_id, dtype=torch.long, device=device)
            finished = torch.zeros(batch, dtype=torch.bool, device=device)
            generated: list[list[int]] = [[] for _ in range(batch)]

            for step in range(max_new_tokens):
                length = tokens.shape[1]
                positions = torch.arange(length, device=device).unsqueeze(0)
                target = self.decoder.token_embedding(tokens) + self.decoder.position_embedding(positions)
                hidden = self.decoder.transformer(
                    target,
                    memory,
                    tgt_mask=self.decoder._causal_mask(length, device),
                )
                logits = self.decoder.output(hidden[:, -1, :]).clone()

                logits[:, bos_id] = float("-inf")
                logits[:, pad_id] = float("-inf")
                if forbid_unk:
                    logits[:, unk_id] = float("-inf")
                if step < min_new_tokens:
                    logits[:, eos_id] = float("-inf")

                next_token = logits.argmax(dim=-1)
                next_token = torch.where(
                    finished,
                    torch.full_like(next_token, eos_id),
                    next_token,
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
            self.train(was_training)

    def _generate_beam(
        self, memory, beam_size, bos_id, eos_id, pad_id, unk_id,
        max_new_tokens, min_new_tokens, forbid_unk, length_penalty,
    ) -> list[list[int]]:
        """Keep the top sequences by length-adjusted log probability."""
        batch, positions, width = memory.shape
        device = memory.device
        vocab = self.decoder.output.out_features
        if beam_size > vocab - 3 - int(forbid_unk):
            raise ValueError("beam_size exceeds the number of allowed initial tokens")
        memory = memory.unsqueeze(1).expand(-1, beam_size, -1, -1)
        memory = memory.reshape(batch * beam_size, positions, width)
        def next_log_probs(tokens):
            return self.decoder(memory, tokens)[:, -1].float().log_softmax(-1)

        return search_beam(
            next_log_probs, batch, device, vocab, beam_size, bos_id, eos_id, pad_id,
            unk_id, max_new_tokens, min_new_tokens, forbid_unk, length_penalty,
        )

    # -- helpers ------------------------------------------------------------
    def trainable_parameters(self):
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def config_dict(self) -> dict:
        return dict(self.architecture)


def search_beam(
    next_log_probs, batch, device, vocab, beam_size, bos_id, eos_id, pad_id,
    unk_id, max_new_tokens, min_new_tokens, forbid_unk, length_penalty,
) -> list[list[int]]:
    """Rank beam candidates using next-token log probabilities from a scorer."""
    tokens = torch.full((batch, beam_size, 1), bos_id, dtype=torch.long, device=device)
    scores = torch.full((batch, beam_size), -torch.inf, device=device)
    scores[:, 0] = 0
    lengths = torch.zeros((batch, beam_size), dtype=torch.long, device=device)
    finished = torch.zeros_like(lengths, dtype=torch.bool)
    for step in range(max_new_tokens):
        log_probs = next_log_probs(tokens.flatten(0, 1))
        log_probs = log_probs.reshape(batch, beam_size, vocab)
        log_probs[..., [bos_id, pad_id]] = -torch.inf
        if forbid_unk:
            log_probs[..., unk_id] = -torch.inf
        if step < min_new_tokens:
            log_probs[..., eos_id] = -torch.inf
        # Completed hypotheses retain their score and length.
        log_probs = log_probs.masked_fill(finished.unsqueeze(-1), -torch.inf)
        log_probs[..., eos_id] = torch.where(finished, 0.0, log_probs[..., eos_id])
        candidates = scores.unsqueeze(-1) + log_probs
        next_lengths = lengths + (~finished).long()
        penalty = ((5 + next_lengths.float()) / 6).pow(length_penalty)
        ranked = (candidates / penalty.unsqueeze(-1)).flatten(1)
        choices = ranked.topk(beam_size, dim=1).indices
        parents = choices // vocab
        next_ids = choices % vocab
        scores = candidates.flatten(1).gather(1, choices)
        lengths = next_lengths.gather(1, parents)
        finished = finished.gather(1, parents) | next_ids.eq(eos_id)
        prefix = tokens.gather(1, parents.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))
        tokens = torch.cat((prefix, next_ids.unsqueeze(-1)), dim=-1)
        if finished.all():
            break

    return [[token for token in sequence[1:] if token != eos_id]
            for sequence in tokens[:, 0].tolist()]



class DenseCaptionModel(CaptionModel):
    """Dual-stage dense visual memory with one Linear→LayerNorm bridge per stage.

    The cached layout is: ``final`` tokens first, then a denser ``penultimate``
    grid.  Penultimate channels are zero-padded to the final channel count in the
    cache so the shared trainer can treat the cache as one tensor.  This class
    slices the two groups, projects each with its own bridge, adds separate 2-D
    position embeddings and a stage embedding, then concatenates the projected
    tokens for the unchanged Transformer decoder.
    """

    def __init__(
        self,
        vocab_size: int,
        final_channels: int = 512,
        encoder_dim: int | None = None,
        penultimate_channels: int = 256,
        final_tokens: int = 256,
        penultimate_tokens: int = 400,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        bridge: str = "separate_linear_ln",
        max_seq_len: int = 40,
        max_img_tokens: int | None = None,
        pad_idx: int = PAD_ID,
        model_type: str = "dense_multilevel",
        layout: str = "final_then_penultimate_padded_channels",
    ):
        nn.Module.__init__(self)
        self.model_type = model_type
        self.final_channels = int(final_channels)
        self.penultimate_channels = int(penultimate_channels)
        self.final_tokens = int(final_tokens)
        self.penultimate_tokens = int(penultimate_tokens)
        self.encoder_dim = self.final_channels
        self.d_model = int(d_model)
        self.max_seq_len = int(max_seq_len)
        self.pad_idx = int(pad_idx)
        self.max_img_tokens = int(max_img_tokens or (self.final_tokens + self.penultimate_tokens))

        self.bridge_final = VisualBridge(
            self.final_channels, d_model, kind="linear_ln", dropout=dropout
        )
        self.bridge_penultimate = VisualBridge(
            self.penultimate_channels, d_model, kind="linear_ln", dropout=dropout
        )
        self.final_position_embedding = nn.Embedding(self.final_tokens, d_model)
        self.penultimate_position_embedding = nn.Embedding(self.penultimate_tokens, d_model)
        self.stage_embedding = nn.Embedding(2, d_model)
        nn.init.normal_(self.final_position_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.penultimate_position_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.stage_embedding.weight, mean=0.0, std=0.02)
        self.decoder = CaptionDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_seq_len=max_seq_len,
            pad_idx=pad_idx,
        )
        self.architecture = {
            "model_type": model_type,
            "vocab_size": int(vocab_size),
            "encoder_dim": self.final_channels,
            "final_channels": self.final_channels,
            "penultimate_channels": self.penultimate_channels,
            "final_tokens": self.final_tokens,
            "penultimate_tokens": self.penultimate_tokens,
            "d_model": int(d_model),
            "nhead": int(nhead),
            "num_layers": int(num_layers),
            "dim_feedforward": int(dim_feedforward),
            "dropout": float(dropout),
            "bridge": "separate_linear_ln",
            "max_seq_len": int(max_seq_len),
            "max_img_tokens": self.max_img_tokens,
            "pad_idx": int(pad_idx),
            "layout": layout,
        }

    def encode_visual(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3:
            raise ValueError(f"Expected [B, S, {self.final_channels}] features, got {tuple(features.shape)}")
        if features.shape[-1] != self.final_channels:
            raise ValueError(
                f"Dense model expects {self.final_channels} channels, got {features.shape[-1]}"
            )
        total_tokens = self.final_tokens + self.penultimate_tokens
        if features.shape[1] < total_tokens:
            raise ValueError(
                f"Dense model expects at least {total_tokens} tokens, got {features.shape[1]}"
            )

        final = features[:, : self.final_tokens, :]
        penultimate = features[
            :, self.final_tokens : total_tokens, : self.penultimate_channels
        ]
        final_memory = self.bridge_final(final) + self.final_position_embedding(
            torch.arange(self.final_tokens, device=features.device)
        ).unsqueeze(0)
        penultimate_memory = self.bridge_penultimate(
            penultimate
        ) + self.penultimate_position_embedding(
            torch.arange(self.penultimate_tokens, device=features.device)
        ).unsqueeze(0)
        stage_ids = torch.tensor([0, 1], device=features.device)
        stage_vectors = self.stage_embedding(stage_ids)
        final_memory = final_memory + stage_vectors[0].view(1, 1, -1)
        penultimate_memory = penultimate_memory + stage_vectors[1].view(1, 1, -1)
        return torch.cat((final_memory, penultimate_memory), dim=1)


def build_model_from_architecture(architecture: dict, device: torch.device | str = "cpu") -> CaptionModel:
    """Reconstruct a saved model, including the opt-in dense multilevel variant."""
    if architecture.get("model_type") == "dense_multilevel":
        model = DenseCaptionModel(**architecture)
    else:
        model = CaptionModel(**architecture)
    return model.to(device)


def parameter_groups(model: nn.Module, weight_decay: float):
    """No weight decay for biases, LayerNorm and embeddings (standard practice)."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim <= 1 or name.endswith(".bias") or "embedding" in name:
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def describe_model(model: CaptionModel) -> str:
    total = model.num_parameters()
    return (
        f"bridge={model.architecture['bridge']} "
        f"layers={model.architecture['num_layers']} "
        f"d_model={model.architecture['d_model']} "
        f"heads={model.architecture['nhead']} "
        f"params={total / 1e6:.2f}M"
    )
