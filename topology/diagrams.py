"""Persistence diagram computation, filtering, rescaling, and atomic persistence."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

try:
    from gudhi import AlphaComplex, RipsComplex
except ImportError:
    AlphaComplex = None
    RipsComplex = None

logger = logging.getLogger(__name__)


def _require_gudhi() -> None:
    if AlphaComplex is None or RipsComplex is None:
        raise ImportError("gudhi is required to compute persistence diagrams.")


def filter_persistence_quantile(
    diagram: np.ndarray, alpha: Optional[float]
) -> Tuple[np.ndarray, float]:
    """Keep the top ``alpha`` fraction of pairs ranked by persistence ``(death - birth)``.

    Pass ``alpha=None`` or ``alpha=1.0`` to keep all pairs without filtering.
    """
    arr = np.asarray(diagram)
    if arr.size == 0:
        return arr.reshape(0, 2), 0.0
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected diagram of shape (N, 2), got {arr.shape}.")

    if alpha is None or alpha == 1.0:
        return arr, 0.0
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"quantile alpha must be in (0, 1] or None, got {alpha}.")

    lifetimes = arr[:, 1] - arr[:, 0]
    threshold = float(np.quantile(lifetimes, 1.0 - alpha))
    return arr[lifetimes >= threshold], threshold


def compute_alpha_diagrams(
    points: np.ndarray, rescale: bool = True
) -> Dict[int, np.ndarray]:
    """Compute H0, H1, H2 persistence diagrams using the 3D Alpha complex."""
    _require_gudhi()
    simplex_tree = AlphaComplex(points=points).create_simplex_tree()
    simplex_tree.compute_persistence()
    diagrams = {dim: simplex_tree.persistence_intervals_in_dimension(dim) for dim in range(3)}

    if not rescale:
        return diagrams

    finite_chunks = [
        pd[np.isfinite(pd).all(axis=1)]
        for pd in diagrams.values()
        if len(pd) > 0
    ]
    finite_chunks = [chunk for chunk in finite_chunks if len(chunk) > 0]
    if not finite_chunks:
        return diagrams

    finite_vals = np.concatenate(finite_chunks, axis=0)
    bmin, bmax = float(finite_vals[:, 0].min()), float(finite_vals[:, 1].max())
    scale = bmax - bmin if bmax > bmin else 1.0
    return {
        dim: (np.where(np.isfinite(pd), (pd - bmin) / scale, pd) if len(pd) > 0 else pd)
        for dim, pd in diagrams.items()
    }


def compute_rips_diagrams(
    points: np.ndarray,
    max_edge_length: float,
    max_dimension: int = 2,
    sparse: Optional[float] = None,
    rescale: bool = False,
) -> Dict[int, np.ndarray]:
    """Compute Vietoris-Rips persistence diagrams up to homology dimension ``max_dimension - 1``."""
    _require_gudhi()
    if max_edge_length <= 0:
        raise ValueError(f"max_edge_length must be > 0, got {max_edge_length}.")
    if max_dimension < 1:
        raise ValueError(f"max_dimension must be >= 1, got {max_dimension}.")
    if sparse is not None and sparse <= 0:
        raise ValueError(f"sparse must be > 0 when set, got {sparse}.")

    rips_kwargs: Dict[str, object] = {"points": points, "max_edge_length": max_edge_length}
    if sparse is not None:
        rips_kwargs["sparse"] = sparse

    simplex_tree = RipsComplex(**rips_kwargs).create_simplex_tree(max_dimension=max_dimension)
    simplex_tree.compute_persistence()
    diagrams = {
        dim: simplex_tree.persistence_intervals_in_dimension(dim)
        for dim in range(max_dimension)
    }

    if rescale:
        scale = float(max_edge_length)
        diagrams = {
            dim: (np.where(np.isfinite(pd), pd / scale, pd) if len(pd) > 0 else pd)
            for dim, pd in diagrams.items()
        }
    return diagrams


def save_persistence_diagrams(
    output_path: str | Path,
    diagrams: Dict[int, np.ndarray],
    dimensions: Tuple[int, ...],
) -> None:
    """Atomically write ``pd{dim}`` arrays to a compressed ``.npz`` file."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"pd{dim}": diagrams[dim] for dim in dimensions}

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=str(target.parent), suffix=".npz", prefix=".tmp_", delete=False
        ) as handle:
            temp_path = handle.name
        np.savez_compressed(temp_path, **arrays)
        os.replace(temp_path, target)
    except Exception:
        if temp_path is not None and os.path.exists(temp_path):
            os.remove(temp_path)
        raise


def rescale_diagrams_dataset_wise(
    output_dir: Path, dimensions: Tuple[int, ...] = (0, 1, 2)
) -> None:
    """Rescale all saved diagrams in ``output_dir`` globally into ``[0, 1]``."""
    npz_paths = sorted(output_dir.glob("*.npz"))
    if not npz_paths:
        return

    global_min = float("inf")
    global_max = float("-inf")
    for path in npz_paths:
        with np.load(path) as data:
            for dim in dimensions:
                key = f"pd{dim}"
                if key not in data or data[key].size == 0:
                    continue
                pd = data[key]
                finite = pd[np.isfinite(pd).all(axis=1)]
                if finite.size > 0:
                    global_min = min(global_min, float(finite[:, 0].min()))
                    global_max = max(global_max, float(finite[:, 1].max()))

    if not (np.isfinite(global_min) and np.isfinite(global_max)):
        return

    scale = global_max - global_min if global_max > global_min else 1.0
    logger.info(
        "Dataset-wise rescaling %s diagrams (min=%.6f, max=%.6f)",
        len(npz_paths),
        global_min,
        global_max,
    )
    for path in npz_paths:
        with np.load(path) as data:
            scaled = {
                dim: (
                    np.where(np.isfinite(data[f"pd{dim}"]), (data[f"pd{dim}"] - global_min) / scale, data[f"pd{dim}"])
                    if data[f"pd{dim}"].size > 0
                    else data[f"pd{dim}"]
                )
                for dim in dimensions
            }
        save_persistence_diagrams(path, scaled, dimensions=dimensions)
