"""PointNet++ Set-Abstraction backbone returning sampled region features and coordinates."""

from __future__ import annotations

import logging
from typing import Tuple

import torch
import torch.nn as nn

from .pointnet2_utils import PointNetSetAbstraction

logger = logging.getLogger(__name__)


class PointNet2(nn.Module):
    """Extract regional features ``([B, S, 256], [B, S, 3])`` after SA2 (S=128) or SA3 (S=1)."""

    def __init__(self, in_channels: int, full: bool):
        super().__init__()
        self.full = full
        logger.info("Initializing PointNet2 backbone (full=%s)", full)

        self.sa1 = PointNetSetAbstraction(
            npoint=512, radius=0.2, nsample=32, in_channel=in_channels, mlp=[64, 64, 128], group_all=False
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=128, radius=0.4, nsample=64, in_channel=128 + 3, mlp=[128, 128, 256], group_all=False
        )
        if full:
            self.sa3 = PointNetSetAbstraction(
                npoint=None, radius=None, nsample=None, in_channel=256 + 3, mlp=[256, 512, 1024], group_all=True
            )
            self.proj = nn.Linear(1024, 256)

    def forward(self, xyz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xyz_t = xyz.transpose(1, 2)
        batch_size = xyz_t.shape[0]
        l1_xyz, l1_points = self.sa1(xyz_t, None)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)

        if self.full:
            l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
            return self.proj(l3_points.view(batch_size, 1, -1)), l3_xyz.transpose(1, 2)
        return l2_points.transpose(1, 2), l2_xyz.transpose(1, 2)
