"""FILTR neural architectures for feed-forward persistence diagram prediction."""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)


class MLP(nn.Module):
    """Feed-forward MLP with ReLU activations on hidden layers."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
        self.num_layers = num_layers
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList(
            nn.Linear(in_d, out_d) for in_d, out_d in zip(dims[:-1], dims[1:], strict=True)
        )

    def forward(self, x: Tensor) -> Tensor:
        for idx, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if idx < self.num_layers - 1 else layer(x)
        return x


def format_persistence_pairs(raw_pairs: Tensor) -> Tensor:
    """Map raw ``(..., 2)`` logits to valid ``(birth, death)`` pairs with ``birth in (0, 1)`` and ``death > birth``."""
    birth = torch.sigmoid(raw_pairs[..., 0])
    death = birth + F.softplus(raw_pairs[..., 1])
    return torch.stack([birth, death], dim=-1)


class _BaseFILTR(nn.Module):
    """Shared query embeddings, decoder invocation, and prediction heads for FILTR variants."""

    def __init__(self, decoder: nn.Module, num_queries: int, aux_loss: bool):
        super().__init__()
        if num_queries < 1:
            raise ValueError(f"num_queries must be >= 1, got {num_queries}.")
        if aux_loss and not getattr(getattr(decoder, "decoder", None), "return_intermediate", False):
            raise ValueError(
                "aux_loss=True requires decoder.return_intermediate_dec=True so intermediate layers are returned."
            )

        self.num_queries = num_queries
        self.decoder = decoder
        self.aux_loss = aux_loss

        hidden_dim = decoder.d_model
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.pairs_embed = MLP(hidden_dim, hidden_dim, 2, num_layers=3)
        self.exist_embed = nn.Linear(hidden_dim, 1)
        logger.info("%s initialized with %s queries", type(self).__name__, num_queries)

    def _format_pairs(self, raw_pairs: Tensor) -> Tensor:
        return format_persistence_pairs(raw_pairs)

    def _decode_outputs(self, src: Tensor, pos: Tensor) -> Dict[str, Union[Tensor, List[Dict[str, Tensor]]]]:
        hs, _ = self.decoder(src, self.query_embed.weight, pos)
        outputs_pairs = format_persistence_pairs(self.pairs_embed(hs))
        exist_logits = self.exist_embed(hs).squeeze(-1)

        out: Dict[str, Union[Tensor, List[Dict[str, Tensor]]]] = {
            "pred_pairs": outputs_pairs[-1],
            "pred_exist": exist_logits[-1],
        }
        if self.aux_loss:
            out["aux_outputs"] = [
                {"pred_pairs": pairs, "pred_exist": logits}
                for pairs, logits in zip(outputs_pairs[:-1], exist_logits[:-1], strict=True)
            ]
        return out


class FILTR(_BaseFILTR):
    """Predict persistence diagrams from frozen pretrained 3D encoder patch features."""

    def __init__(
        self,
        decoder: nn.Module,
        num_queries: int,
        in_feature_dim: int,
        aux_loss: bool,
        use_layer_norm_adapter: bool,
    ):
        if in_feature_dim < 1:
            raise ValueError(f"in_feature_dim must be >= 1, got {in_feature_dim}.")
        super().__init__(decoder=decoder, num_queries=num_queries, aux_loss=aux_loss)

        hidden_dim = decoder.d_model
        self.use_layer_norm_adapter = use_layer_norm_adapter
        self.input_proj_seq = nn.Linear(in_feature_dim, hidden_dim)
        self.pos_proj_seq = nn.Linear(in_feature_dim, hidden_dim)
        if self.use_layer_norm_adapter:
            self.src_proj_norm = nn.LayerNorm(hidden_dim, eps=1e-6)

    def forward(self, features: Tensor, pos: Tensor) -> Dict[str, Union[Tensor, List[Dict[str, Tensor]]]]:
        """Project ``[B, S, C_in]`` features and positional encodings and decode ``[B, Q, 2]`` pairs."""
        src = self.input_proj_seq(features)
        if self.use_layer_norm_adapter:
            src = self.src_proj_norm(src)
        pos_proj = self.pos_proj_seq(pos)
        return self._decode_outputs(src, pos_proj)


def _unpack_backbone_output(
    backbone_output: Union[Tensor, Tuple[Tensor, Tensor]], input_pts: Tensor
) -> Tuple[Tensor, Tensor]:
    """Normalize per-point ``Tensor`` and downsampling ``(features, coords)`` backbone outputs."""
    if isinstance(backbone_output, tuple):
        if len(backbone_output) != 2:
            raise ValueError(
                f"Downsampling backbone must return (features, coords), got tuple of length {len(backbone_output)}."
            )
        features, coords = backbone_output
    else:
        features, coords = backbone_output, input_pts

    if features.ndim != 3 or coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError(
            f"Unexpected backbone output shapes: features={tuple(features.shape)}, coords={tuple(coords.shape)}."
        )
    if features.shape[:2] != coords.shape[:2]:
        raise ValueError(
            f"Backbone features/coords length mismatch: {tuple(features.shape[:2])} vs {tuple(coords.shape[:2])}."
        )
    return features, coords


class FILTREnd2End(_BaseFILTR):
    """End-to-end baseline combining a trainable point backbone, transformer encoder, and FILTR decoder."""

    def __init__(
        self,
        backbone: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        num_queries: int,
        aux_loss: bool,
    ):
        super().__init__(decoder=decoder, num_queries=num_queries, aux_loss=aux_loss)
        self.backbone = backbone
        self.encoder = encoder

    def forward(self, pts: Tensor) -> Dict[str, Union[Tensor, List[Dict[str, Tensor]]]]:
        """Encode raw ``[B, N, 3]`` point clouds and decode ``[B, Q, 2]`` persistence pairs."""
        features, coords = _unpack_backbone_output(self.backbone(pts), pts)
        pos_embed = self.encoder.pos_embed(coords)
        encoded = self.encoder(features, pos_embed)
        return self._decode_outputs(encoded, pos_embed)
