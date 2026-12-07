"""Point-cloud validation, unit-sphere normalization, and deterministic subsampling."""

from __future__ import annotations

import hashlib
from typing import Any, Optional

import numpy as np


def validate_point_cloud(points: Any, sample_name: str = "") -> np.ndarray:
    """Validate and return a finite float32 ``(N, 3)`` point-cloud array."""
    arr = np.asarray(points)
    label = f" for '{sample_name}'" if sample_name else ""
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected point cloud of shape (N, 3){label}, got {arr.shape}.")
    if arr.shape[0] == 0:
        raise ValueError(f"Point cloud{label} is empty.")
    if not np.isfinite(arr).all():
        raise ValueError(f"Point cloud{label} contains non-finite values.")
    return arr.astype(np.float32, copy=False)


def normalize_point_cloud(points: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Center a validated ``(N, 3)`` point cloud and scale it into the unit sphere."""
    arr = validate_point_cloud(points)
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    radius = float(np.max(np.linalg.norm(centered, axis=1)))
    if radius > eps:
        centered = centered / radius
    return centered


def sample_seed_for_id(sample_id: str, base_seed: int = 0) -> int:
    """Derive a stable 32-bit seed from a sample identifier and base seed."""
    digest = hashlib.blake2b(f"{base_seed}:{sample_id}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little") % (2**32)


def subsample_point_cloud(
    points: np.ndarray,
    num_points: Optional[int],
    sample_id: str = "",
    seed: int = 0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Deterministically subsample ``points`` without replacement when ``len(points) > num_points``."""
    if num_points is None:
        return points
    if num_points < 1:
        raise ValueError(f"num_points must be >= 1, got {num_points}.")
    n_available = len(points)
    if n_available <= num_points:
        return points
    generator = rng or np.random.default_rng(sample_seed_for_id(sample_id, base_seed=seed))
    indices = generator.choice(n_available, size=num_points, replace=False)
    return points[indices]
