"""DETR-style Transformer decoder used by FILTR to cross-attend queries to point features."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Transformer(nn.Module):
    """Multi-layer Transformer decoder mapping learned queries and encoder memory to query states."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_decoder_layers: int,
        dim_feedforward: int,
        dropout: float,
        activation: str,
        normalize_before: bool,
        return_intermediate_dec: bool,
    ):
        super().__init__()
        if num_decoder_layers < 1:
            raise ValueError(f"num_decoder_layers must be >= 1, got {num_decoder_layers}.")
        decoder_layer = TransformerDecoderLayer(
            d_model, nhead, dim_feedforward, dropout, activation, normalize_before
        )
        self.decoder = TransformerDecoder(
            decoder_layer,
            num_decoder_layers,
            norm=nn.LayerNorm(d_model),
            return_intermediate=return_intermediate_dec,
        )
        self._reset_parameters()
        self.d_model = d_model
        self.nhead = nhead

    def _reset_parameters(self) -> None:
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(self, src: Tensor, query_embed: Tensor, pos_embed: Tensor):
        """Decode ``src [B, S, C]`` with ``query_embed [Q, C]`` into ``([L, B, Q, C], [B, S, C])``."""
        bs = src.shape[0]
        memory = src.permute(1, 0, 2)
        pos = pos_embed.permute(1, 0, 2)
        queries = query_embed.unsqueeze(1).repeat(1, bs, 1)
        tgt = torch.zeros_like(queries)
        hs = self.decoder(tgt, memory, pos=pos, query_pos=queries)
        return hs.transpose(1, 2), memory.permute(1, 0, 2)


class TransformerDecoder(nn.Module):
    """Stack of ``TransformerDecoderLayer`` blocks with optional intermediate outputs."""

    def __init__(self, decoder_layer: nn.Module, num_layers: int, norm=None, return_intermediate: bool = False):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
        pos=None,
        query_pos=None,
    ) -> Tensor:
        output = tgt
        intermediate = []
        for layer in self.layers:
            output = layer(
                output,
                memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                pos=pos,
                query_pos=query_pos,
            )
            if self.return_intermediate:
                intermediate.append(self.norm(output) if self.norm is not None else output)

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate[-1] = output

        if self.return_intermediate:
            return torch.stack(intermediate)
        return output.unsqueeze(0)


class TransformerDecoderLayer(nn.Module):
    """Single pre-norm or post-norm self-attention + cross-attention + FFN decoder layer."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    @staticmethod
    def _with_pos(tensor: Tensor, pos: Tensor | None) -> Tensor:
        return tensor if pos is None else tensor + pos

    def forward_post(
        self, tgt, memory, tgt_mask=None, memory_mask=None,
        tgt_key_padding_mask=None, memory_key_padding_mask=None, pos=None, query_pos=None,
    ):
        q = k = self._with_pos(tgt, query_pos)
        tgt = self.norm1(tgt + self.dropout1(
            self.self_attn(q, k, value=tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)[0]
        ))
        tgt = self.norm2(tgt + self.dropout2(
            self.multihead_attn(
                query=self._with_pos(tgt, query_pos),
                key=self._with_pos(memory, pos),
                value=memory,
                attn_mask=memory_mask,
                key_padding_mask=memory_key_padding_mask,
            )[0]
        ))
        ffn = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        return self.norm3(tgt + self.dropout3(ffn))

    def forward_pre(
        self, tgt, memory, tgt_mask=None, memory_mask=None,
        tgt_key_padding_mask=None, memory_key_padding_mask=None, pos=None, query_pos=None,
    ):
        tgt_norm = self.norm1(tgt)
        q = k = self._with_pos(tgt_norm, query_pos)
        tgt = tgt + self.dropout1(
            self.self_attn(q, k, value=tgt_norm, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)[0]
        )
        tgt_norm = self.norm2(tgt)
        tgt = tgt + self.dropout2(
            self.multihead_attn(
                query=self._with_pos(tgt_norm, query_pos),
                key=self._with_pos(memory, pos),
                value=memory,
                attn_mask=memory_mask,
                key_padding_mask=memory_key_padding_mask,
            )[0]
        )
        ffn = self.linear2(self.dropout(self.activation(self.linear1(self.norm3(tgt)))))
        return tgt + self.dropout3(ffn)

    def forward(
        self, tgt, memory, tgt_mask=None, memory_mask=None,
        tgt_key_padding_mask=None, memory_key_padding_mask=None, pos=None, query_pos=None,
    ):
        fn = self.forward_pre if self.normalize_before else self.forward_post
        return fn(
            tgt, memory, tgt_mask, memory_mask,
            tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos,
        )


def _get_activation_fn(activation: str):
    activations = {"relu": F.relu, "gelu": F.gelu, "glu": F.glu}
    if activation not in activations:
        raise ValueError(f"Unsupported activation '{activation}'; choose from {sorted(activations)}.")
    return activations[activation]
