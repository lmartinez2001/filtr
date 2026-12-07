"""Per-point PointNet feature extractor (prior to global pooling)."""

from __future__ import annotations

import torch.nn as nn


def _shared_mlp_layer(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size=1),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(inplace=True),
    )


class PointNet(nn.Module):
    """Extract per-point embeddings ``[B, N, feature_dim]`` from raw ``[B, N, input_dim]`` clouds."""

    def __init__(self, dropout: float, input_dim: int, intermediate_dim: int, feature_dim: int):
        super().__init__()
        self.dropout = dropout
        self.shared1 = nn.Sequential(
            _shared_mlp_layer(input_dim, 64),
            _shared_mlp_layer(64, intermediate_dim),
        )
        self.shared2 = nn.Sequential(
            _shared_mlp_layer(intermediate_dim, 64),
            _shared_mlp_layer(64, 128),
            _shared_mlp_layer(128, feature_dim),
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.shared2(self.shared1(x))
        return x.transpose(1, 2)
