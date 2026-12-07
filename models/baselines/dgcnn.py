"""Per-point DGCNN EdgeConv feature extractor (adapted from Wang et al., 2019)."""

from __future__ import annotations

import torch
import torch.nn as nn


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    """Return indices of the ``k`` nearest neighbors in feature space ``[B, C, N]``."""
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    neg_dist = -xx - inner - xx.transpose(2, 1)
    return neg_dist.topk(k=k, dim=-1)[1]


def get_graph_feature(x: torch.Tensor, k: int = 20, idx: torch.Tensor | None = None) -> torch.Tensor:
    """Build local edge features ``[B, 2C, N, k]`` concatenating ``(x_j - x_i, x_i)``."""
    batch_size, num_dims, num_points = x.size()
    if idx is None:
        idx = knn(x, k=k)

    idx_base = torch.arange(0, batch_size, device=x.device).view(-1, 1, 1) * num_points
    flat_idx = (idx + idx_base).view(-1)

    pts = x.transpose(2, 1).contiguous()
    neighbors = pts.view(batch_size * num_points, -1)[flat_idx, :].view(batch_size, num_points, k, num_dims)
    centers = pts.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    return torch.cat((neighbors - centers, centers), dim=3).permute(0, 3, 1, 2).contiguous()


class DGCNN(nn.Module):
    """Extract per-point multi-scale EdgeConv features ``[B, N, emb_dims]``."""

    def __init__(self, k: int, emb_dims: int, dropout: float):
        super().__init__()
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        self.k = k
        self.emb_dims = emb_dims
        self.dropout = dropout

        self.conv1 = nn.Sequential(nn.Conv2d(6, 64, 1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(128, 64, 1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(128, 128, 1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(256, 256, 1, bias=False), nn.BatchNorm2d(256), nn.LeakyReLU(0.2))
        self.conv5 = nn.Sequential(nn.Conv1d(512, emb_dims, 1, bias=False), nn.BatchNorm1d(emb_dims), nn.LeakyReLU(0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x1 = self.conv1(get_graph_feature(x, k=self.k)).max(dim=-1)[0]
        x2 = self.conv2(get_graph_feature(x1, k=self.k)).max(dim=-1)[0]
        x3 = self.conv3(get_graph_feature(x2, k=self.k)).max(dim=-1)[0]
        x4 = self.conv4(get_graph_feature(x3, k=self.k)).max(dim=-1)[0]
        feat = self.conv5(torch.cat((x1, x2, x3, x4), dim=1))
        return feat.transpose(1, 2)
