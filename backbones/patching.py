"""Pure-PyTorch point-cloud patching primitives (FPS, kNN, and PointGPT greedy sorting)."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor


def farthest_point_sample(xyz: Tensor, num_samples: int) -> Tensor:
    """Deterministic farthest-point sampling starting at index 0 (matches CUDA pointnet2_ops).

    Args:
        xyz: Point cloud batch of shape ``[B, N, 3]``.
        num_samples: Number of centers ``G`` to sample (``1 <= G <= N``).

    Returns:
        Indices of sampled centers with shape ``[B, G]``.
    """
    if xyz.ndim != 3 or xyz.shape[-1] != 3:
        raise ValueError(f"Expected xyz of shape [B, N, 3], got {tuple(xyz.shape)}.")
    batch_size, num_points, _ = xyz.shape
    if not (1 <= num_samples <= num_points):
        raise ValueError(f"num_samples must be in [1, {num_points}], got {num_samples}.")

    device = xyz.device
    centroids = torch.zeros(batch_size, num_samples, dtype=torch.long, device=device)
    distances = torch.full((batch_size, num_points), float("inf"), dtype=xyz.dtype, device=device)
    # Index 0 matches pointnet2_utils.furthest_point_sample deterministic seed behavior.
    farthest = torch.zeros(batch_size, dtype=torch.long, device=device)
    batch_indices = torch.arange(batch_size, dtype=torch.long, device=device)

    for i in range(num_samples):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest].unsqueeze(1)
        sq_dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        distances = torch.minimum(distances, sq_dist)
        farthest = torch.argmax(distances, dim=-1)

    return centroids


def knn_indices(xyz: Tensor, centers: Tensor, k: int) -> Tensor:
    """Return ``[B, G, k]`` indices of the ``k`` nearest points in ``xyz`` to each center."""
    num_points = xyz.shape[1]
    if not (1 <= k <= num_points):
        raise ValueError(f"k must be in [1, {num_points}], got {k}.")
    dists = torch.cdist(centers.float(), xyz.float(), p=2)
    return dists.topk(k=k, dim=-1, largest=False).indices


def simplified_morton_sort(centers: Tensor) -> Tensor:
    """Order patch centers greedily by nearest unvisited neighbor (matches PointGPT)."""
    batch_size, num_groups, _ = centers.shape
    device = centers.device

    dists = torch.cdist(centers.float(), centers.float(), p=2)
    eye = torch.eye(num_groups, dtype=torch.bool, device=device).unsqueeze(0)
    dists = dists.masked_fill(eye, float("inf"))

    order = torch.zeros(batch_size, num_groups, dtype=torch.long, device=device)
    current = torch.zeros(batch_size, dtype=torch.long, device=device)
    batch_idx = torch.arange(batch_size, dtype=torch.long, device=device)
    dists[batch_idx, :, current] = float("inf")

    for step in range(1, num_groups):
        next_idx = torch.argmin(dists[batch_idx, current], dim=-1)
        order[:, step] = next_idx
        dists[batch_idx, :, next_idx] = float("inf")
        current = next_idx

    return order


def group_point_cloud(
    xyz: Tensor,
    num_groups: int,
    group_size: int,
    sort_centers: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Partition ``[B, N, 3]`` point clouds into centered ``[B, G, M, 3]`` patches and ``[B, G, 3]`` centers."""
    batch_size, num_points, _ = xyz.shape
    center_idx = farthest_point_sample(xyz, num_groups)
    batch_idx = torch.arange(batch_size, device=xyz.device).unsqueeze(1)
    centers = xyz[batch_idx, center_idx]  # [B, G, 3]

    idx = knn_indices(xyz, centers, group_size)  # [B, G, M]
    idx_base = torch.arange(batch_size, device=xyz.device).view(-1, 1, 1) * num_points
    neighborhood = xyz.reshape(batch_size * num_points, 3)[(idx + idx_base).reshape(-1)]
    neighborhood = neighborhood.reshape(batch_size, num_groups, group_size, 3) - centers.unsqueeze(2)

    if sort_centers:
        order = simplified_morton_sort(centers)
        neighborhood = neighborhood[batch_idx, order]
        centers = centers[batch_idx, order]

    return neighborhood.contiguous(), centers.contiguous()
