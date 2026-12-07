"""Persistence diagram evaluation metrics: 2-Wasserstein (W2), Bottleneck (dB), and PIE."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    import gudhi
except ImportError:
    gudhi = None


def _as_finite_diagram(diagram: np.ndarray) -> np.ndarray:
    arr = np.asarray(diagram, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected persistence diagram of shape (N, 2), got {arr.shape}.")
    return arr[np.isfinite(arr).all(axis=1)]


def _validate_pi_params(
    resolution: Tuple[int, int],
    bandwidth: float,
    im_range: Tuple[float, float, float, float],
) -> None:
    if len(resolution) != 2 or resolution[0] < 1 or resolution[1] < 1:
        raise ValueError(f"resolution must be two positive integers, got {resolution}.")
    if bandwidth <= 0:
        raise ValueError(f"bandwidth must be > 0, got {bandwidth}.")
    bx_min, bx_max, py_min, py_max = im_range
    if not (bx_min < bx_max and py_min < py_max):
        raise ValueError(f"Invalid im_range bounds: {im_range}.")


def wasserstein2_distance(diagram_1: np.ndarray, diagram_2: np.ndarray) -> float:
    """Exact 2-Wasserstein distance W2 under the Euclidean ground metric."""
    d1 = _as_finite_diagram(diagram_1)
    d2 = _as_finite_diagram(diagram_2)
    m, n = len(d1), len(d2)
    if m == 0 and n == 0:
        return 0.0

    td = 0.5 * (d1[:, 1] - d1[:, 0]) ** 2 if m > 0 else np.empty((0,), dtype=np.float64)
    pd = 0.5 * (d2[:, 1] - d2[:, 0]) ** 2 if n > 0 else np.empty((0,), dtype=np.float64)
    if m == 0:
        return float(np.sqrt(np.sum(pd)))
    if n == 0:
        return float(np.sqrt(np.sum(td)))

    cost = np.full((m + n, m + n), np.inf, dtype=np.float64)
    diff = d1[:, None, :] - d2[None, :, :]
    cost[:m, :n] = np.sum(diff * diff, axis=-1)
    cost[np.arange(m), n + np.arange(m)] = td
    cost[m + np.arange(n), np.arange(n)] = pd
    cost[m:, n:] = 0.0

    row, col = linear_sum_assignment(cost)
    return float(np.sqrt(max(float(np.sum(cost[row, col])), 0.0)))


def bottleneck_distance(diagram_1: np.ndarray, diagram_2: np.ndarray) -> float:
    """Bottleneck distance dB between two persistence diagrams."""
    d1 = _as_finite_diagram(diagram_1)
    d2 = _as_finite_diagram(diagram_2)
    if len(d1) == 0 and len(d2) == 0:
        return 0.0
    if gudhi is not None:
        return float(gudhi.bottleneck_distance(d1, d2))
    if len(d1) == 0:
        return float(0.5 * np.max(np.abs(d2[:, 1] - d2[:, 0])))
    if len(d2) == 0:
        return float(0.5 * np.max(np.abs(d1[:, 1] - d1[:, 0])))

    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    m, n = len(d1), len(d2)
    pair_dist = np.max(np.abs(d1[:, None, :] - d2[None, :, :]), axis=-1)
    d1_diag = 0.5 * np.abs(d1[:, 1] - d1[:, 0])
    d2_diag = 0.5 * np.abs(d2[:, 1] - d2[:, 0])
    candidates = np.unique(np.concatenate([pair_dist.ravel(), d1_diag, d2_diag]))

    lo, hi = 0, len(candidates) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        thr = candidates[mid]
        adj = np.zeros((m + n, m + n), dtype=np.int8)
        adj[:m, :n] = (pair_dist <= thr).astype(np.int8)
        adj[np.arange(m), n + np.arange(m)] = (d1_diag <= thr).astype(np.int8)
        adj[m + np.arange(n), np.arange(n)] = (d2_diag <= thr).astype(np.int8)
        adj[m:, n:] = 1
        matching = maximum_bipartite_matching(csr_matrix(adj), perm_type="column")
        if np.all(matching >= 0):
            hi = mid
        else:
            lo = mid + 1
    return float(candidates[lo])


def persistence_image(
    diagram: np.ndarray,
    resolution: Tuple[int, int] = (20, 20),
    bandwidth: float = 0.05,
    im_range: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0),
) -> np.ndarray:
    """Vectorize a diagram into a linear-weighted Gaussian persistence image."""
    _validate_pi_params(resolution, bandwidth, im_range)
    d = _as_finite_diagram(diagram)
    nx, ny = resolution
    if len(d) == 0:
        return np.zeros((nx, ny), dtype=np.float64)

    births = d[:, 0]
    pers = np.maximum(d[:, 1] - d[:, 0], 0.0)
    bx_min, bx_max, py_min, py_max = im_range
    xs = np.linspace(bx_min, bx_max, nx, dtype=np.float64)
    ys = np.linspace(py_min, py_max, ny, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")

    inv_two_sigma2 = 1.0 / (2.0 * (bandwidth**2))
    norm_const = 1.0 / (2.0 * np.pi * (bandwidth**2))
    dx2 = (grid_x[:, :, None] - births[None, None, :]) ** 2
    dy2 = (grid_y[:, :, None] - pers[None, None, :]) ** 2
    return np.sum(pers[None, None, :] * norm_const * np.exp(-(dx2 + dy2) * inv_two_sigma2), axis=-1)


def persistence_image_error(
    gt_diagram: np.ndarray,
    pred_diagram: np.ndarray,
    resolution: Tuple[int, int] = (20, 20),
    bandwidth: float = 0.05,
    im_range: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0),
) -> float:
    """Total squared error (PIE) between ground-truth and predicted persistence images."""
    gt_img = persistence_image(gt_diagram, resolution=resolution, bandwidth=bandwidth, im_range=im_range)
    pred_img = persistence_image(pred_diagram, resolution=resolution, bandwidth=bandwidth, im_range=im_range)
    return float(np.sum((gt_img - pred_img) ** 2))


def evaluate_diagram_pair(
    gt_pairs: np.ndarray,
    pred_pairs: np.ndarray,
    pred_exist_probs: Optional[np.ndarray] = None,
    exist_threshold: float = 0.5,
    pi_resolution: Tuple[int, int] = (20, 20),
    pi_bandwidth: float = 0.05,
) -> Dict[str, float]:
    """Evaluate one predicted diagram with and without existence thresholding."""
    if not (0.0 <= exist_threshold <= 1.0):
        raise ValueError(f"exist_threshold must be in [0, 1], got {exist_threshold}.")

    gt = _as_finite_diagram(gt_pairs)
    pred_all = _as_finite_diagram(pred_pairs)
    if pred_exist_probs is not None:
        probs = np.asarray(pred_exist_probs, dtype=np.float64)
        if probs.shape != (len(pred_pairs),):
            raise ValueError(
                f"pred_exist_probs shape {probs.shape} does not match {len(pred_pairs)} predictions."
            )
        pred_thresh = _as_finite_diagram(np.asarray(pred_pairs)[probs > exist_threshold])
    else:
        pred_thresh = pred_all

    return {
        "w2": wasserstein2_distance(gt, pred_thresh),
        "bottleneck": bottleneck_distance(gt, pred_thresh),
        "pie": persistence_image_error(gt, pred_thresh, resolution=pi_resolution, bandwidth=pi_bandwidth),
        "w2_raw": wasserstein2_distance(gt, pred_all),
        "bottleneck_raw": bottleneck_distance(gt, pred_all),
    }
