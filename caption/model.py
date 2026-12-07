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


class GatedCrossAttentionLayer(nn.Module):
    """Final decoder block with one cross-attention path per visual stage.

    The fused memory still feeds the early blocks; this block instead attends to the
    projected final-stage tokens (``deep``) and the projected intermediate-stage
    tokens (``mid``) separately. The two attended summaries are mixed by a learned
    gate per text position, ``sigmoid(W [query, mid, deep] + b)``, initialised to
    exactly 0.5 so training starts from the average of both paths instead of
    favouring one. The gate multiplies the intermediate context and ``1 - g`` the
    final-stage context, so ``g`` is the weight on local detail.
    """

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.deep_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.mid_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.gate = nn.Linear(3 * d_model, 1)
        self.activation = nn.GELU()
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        # sigmoid(0) == 0.5: the two stages start with equal weight.
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(
        self,
        x: torch.Tensor,
        deep_memory: torch.Tensor,
        mid_memory: torch.Tensor,
        *,
        tgt_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.norm1(x)
        x = x + self.dropout1(
            self.self_attn(
                x,
                x,
                x,
                attn_mask=tgt_mask,
                key_padding_mask=tgt_key_padding_mask,
                need_weights=False,
            )[0]
        )
        query = self.norm2(x)
        deep = self.deep_attn(query, deep_memory, deep_memory, need_weights=False)[0]
        mid = self.mid_attn(query, mid_memory, mid_memory, need_weights=False)[0]
        gate = torch.sigmoid(self.gate(torch.cat((query, mid, deep), dim=-1)))
        x = x + self.dropout2(gate * mid + (1.0 - gate) * deep)
        x = self.norm3(x)
        x = x + self.dropout3(self.linear2(self.dropout(self.activation(self.linear1(x)))))
        return x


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
        cross_attention: str = "single",
    ):
        super().__init__()
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        if cross_attention not in {"single", "gated_two_stage"}:
            raise ValueError(f"Unknown cross_attention mode {cross_attention!r}")
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pad_idx = pad_idx
        self.cross_attention = cross_attention

        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

        layer_kwargs = dict(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        if cross_attention == "single":
            layer = nn.TransformerDecoderLayer(**layer_kwargs)
            self.transformer = nn.TransformerDecoder(layer, num_layers=num_layers)
            self.early_layers = None
            self.final_layer = None
            self.final_norm = None
        else:
            # Early blocks keep the fused memory; only the last block reads the two
            # stages through separate paths.
            self.transformer = None
            self.early_layers = nn.ModuleList(
                [nn.TransformerDecoderLayer(**layer_kwargs) for _ in range(num_layers - 1)]
            )
            self.final_layer = GatedCrossAttentionLayer(
                d_model, nhead, dim_feedforward, dropout
            )
            self.final_norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size)

        self._reset_parameters(vocab_size, pad_idx)
        if self.final_layer is not None:
            # The generic reset above would re-initialise the gate; keep exactly 0.5.
            nn.init.zeros_(self.final_layer.gate.weight)
            nn.init.zeros_(self.final_layer.gate.bias)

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

    def decode_hidden(
        self,
        target: torch.Tensor,
        memory: torch.Tensor,
        stage_memories: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        tgt_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the decoder blocks. Gated mode needs ``(deep, mid)`` memories."""
        if self.cross_attention == "single":
            return self.transformer(
                target,
                memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
            )
        if stage_memories is None:
            raise ValueError(
                "gated_two_stage decoder requires (deep, mid) stage memories"
            )
        deep_memory, mid_memory = stage_memories
        hidden = target
        for layer in self.early_layers:
            hidden = layer(
                hidden,
                memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
            )
        hidden = self.final_layer(
            hidden,
            deep_memory,
            mid_memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        return self.final_norm(hidden)

    def forward(
        self,
        memory: torch.Tensor,
        input_tokens: torch.Tensor,
        stage_memories: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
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
        hidden = self.decode_hidden(
            target,
            memory,
            stage_memories,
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
        cross_attention: str = "single",
        stage_channels: list[int] | None = None,
    ):
        super().__init__()
        if cross_attention not in {"single", "gated_two_stage"}:
            raise ValueError(f"Unknown cross_attention mode {cross_attention!r}")
        self.encoder_dim = int(encoder_dim)
        self.d_model = int(d_model)
        self.max_seq_len = int(max_seq_len)
        self.pad_idx = int(pad_idx)
        self.cross_attention = cross_attention
        self.bridge = VisualBridge(encoder_dim, d_model, kind=bridge, dropout=dropout)
        self.image_position_embedding = nn.Embedding(max_img_tokens, d_model)
        nn.init.normal_(self.image_position_embedding.weight, mean=0.0, std=0.02)
        if cross_attention == "gated_two_stage":
            if not isinstance(stage_channels, (list, tuple)) or len(stage_channels) != 2:
                raise ValueError(
                    "gated_two_stage needs stage_channels=[final, penultimate]"
                )
            self.stage_channels = [int(channel) for channel in stage_channels]
            if sum(self.stage_channels) != self.encoder_dim:
                raise ValueError(
                    f"stage_channels {self.stage_channels} do not sum to "
                    f"encoder_dim {self.encoder_dim}"
                )
            self.deep_projection = VisualBridge(
                self.stage_channels[0], d_model, kind=bridge, dropout=dropout
            )
            self.mid_projection = VisualBridge(
                self.stage_channels[1], d_model, kind=bridge, dropout=dropout
            )
        else:
            self.stage_channels = None
            self.deep_projection = None
            self.mid_projection = None
        self.decoder = CaptionDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_seq_len=max_seq_len,
            pad_idx=pad_idx,
            cross_attention=cross_attention,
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
            "cross_attention": cross_attention,
            "stage_channels": self.stage_channels,
        }

    # -- visual memory ------------------------------------------------------
    def encode_visual(self, features: torch.Tensor) -> torch.Tensor:
        """``[B, S, C]`` encoder tokens -> ``[B, S, D]`` cross-attention memory."""
        if features.ndim != 3:
            raise ValueError(f"Expected [B, S, C] features, got {tuple(features.shape)}")
        positions = torch.arange(features.shape[1], device=features.device)
        memory = self.bridge(features)
        return memory + self.image_position_embedding(positions).unsqueeze(0)

    def encode_visual_stages(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Project the two cached stages separately for the gated final block.

        The cache stores channels as ``[final stage, penultimate stage]``; the split
        point is the recorded final-stage channel count. Returns ``None`` for the
        baseline ``single`` architecture.
        """
        if self.deep_projection is None:
            return None
        if features.ndim != 3 or features.shape[-1] != self.encoder_dim:
            raise ValueError(
                f"Gated model expects [B, S, {self.encoder_dim}] features, "
                f"got {tuple(features.shape)}"
            )
        positions = torch.arange(features.shape[1], device=features.device)
        position = self.image_position_embedding(positions).unsqueeze(0)
        deep_channels = self.stage_channels[0]
        deep = self.deep_projection(features[..., :deep_channels])
        mid = self.mid_projection(features[..., deep_channels:])
        return deep + position, mid + position

    # -- training / scoring forward ----------------------------------------
    def forward(self, features: torch.Tensor, input_tokens: torch.Tensor) -> torch.Tensor:
        memory = self.encode_visual(features)
        return self.decoder(memory, input_tokens, self.encode_visual_stages(features))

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
            stage_memories = self.encode_visual_stages(features)
            if beam_size < 1:
                raise ValueError("beam_size must be positive")
            if beam_size > 1:
                return self._generate_beam(
                    memory, stage_memories, beam_size, bos_id, eos_id, pad_id, unk_id,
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
                hidden = self.decoder.decode_hidden(
                    target,
                    memory,
                    stage_memories,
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
        self, memory, stage_memories, beam_size, bos_id, eos_id, pad_id, unk_id,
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
        if stage_memories is not None:
            stage_memories = tuple(
                stage.unsqueeze(1)
                .expand(-1, beam_size, -1, -1)
                .reshape(batch * beam_size, positions, width)
                for stage in stage_memories
            )

        def next_log_probs(tokens):
            return self.decoder(memory, tokens, stage_memories)[:, -1].float().log_softmax(-1)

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



def build_model_from_architecture(architecture: dict, device: torch.device | str = "cpu") -> CaptionModel:
    """Reconstruct a :class:`CaptionModel` from a saved architecture dict."""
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
        f"cross_attn={model.architecture['cross_attention']} "
        f"params={total / 1e6:.2f}M"
    )

