from __future__ import annotations

import hashlib
from typing import Optional, Union

import numpy as np
import torch

ArrayLike = Union[np.ndarray, torch.Tensor]


def pc_norm(pc: ArrayLike, eps: float = 1e-12) -> ArrayLike:
    """Center a point cloud at the origin and scale it inside the unit sphere.

    Supports both ``np.ndarray`` and ``torch.Tensor`` inputs of shape ``(N, 3)``
    and preserves the input container type.
    """
    if isinstance(pc, np.ndarray):
        pc_arr = np.asarray(pc, dtype=np.float32)
        centroid = np.mean(pc_arr, axis=0)
        centered = pc_arr - centroid
        m = float(np.max(np.linalg.norm(centered, axis=1)))
        if m > eps:
            centered = centered / m
        return centered

    if isinstance(pc, torch.Tensor):
        centroid = torch.mean(pc, dim=0)
        centered = pc - centroid
        m = torch.max(torch.norm(centered, dim=1))
        if m.item() > eps:
            centered = centered / m
        return centered

    raise TypeError(f"pc_norm expected np.ndarray or torch.Tensor, got {type(pc)!r}")


def sample_seed_for_id(sample_id: str, base_seed: int = 0) -> int:
    """Derive a deterministic 32-bit seed from a sample identifier and base seed."""
    digest = hashlib.blake2b(f"{base_seed}:{sample_id}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little") % (2**32)


def subsample_point_cloud(
    points: np.ndarray,
    num_points: Optional[int],
    sample_id: str = "",
    seed: int = 0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Deterministically subsample a point cloud to ``num_points`` without replacement.

    When ``num_points`` is ``None`` or greater than or equal to ``len(points)``,
    the point cloud is returned unchanged.
    """
    if num_points is None:
        return points
    if num_points < 1:
        raise ValueError(f"num_points must be >= 1, got {num_points}")
    n_available = len(points)
    if n_available <= num_points:
        return points
    if rng is None:
        rng = np.random.default_rng(sample_seed_for_id(sample_id, base_seed=seed))
    indices = rng.choice(n_available, size=num_points, replace=False)
    return points[indices]
