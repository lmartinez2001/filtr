"""Shared batch execution and CLI argument validators for persistence-diagram preprocessing."""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, List, NamedTuple, Optional

import numpy as np
from tqdm import tqdm

from topology.point_cloud import (
    normalize_point_cloud,
    subsample_point_cloud,
    validate_point_cloud,
)

LOGGER = logging.getLogger("topology_pipeline")


class SampleResult(NamedTuple):
    is_success: bool
    sample_name: str


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise ValueError("Value must be a positive integer.")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise ValueError("Value must be a non-negative integer.")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise ValueError("Value must be a strictly positive float.")
    return parsed


def load_prepared_point_cloud(
    pcd_path: str | Path, n_points: Optional[int], seed: int
) -> np.ndarray:
    """Load, validate, unit-sphere normalize, and optionally subsample one ``.npy`` point cloud."""
    sample_name = Path(pcd_path).stem
    points = validate_point_cloud(np.load(pcd_path), sample_name=sample_name)
    points = normalize_point_cloud(points)
    if n_points is not None and n_points > 0:
        points = subsample_point_cloud(points, num_points=n_points, sample_id=sample_name, seed=seed)
    return points


def filter_pending_inputs(
    pcd_paths: List[Path], output_dir: Path, overwrite: bool
) -> List[Path]:
    """Skip point clouds whose ``<stem>.npz`` already exists unless ``overwrite=True``."""
    if overwrite:
        return pcd_paths
    existing = {path.stem for path in output_dir.glob("*.npz")}
    if existing:
        LOGGER.info("Skipping %s already processed samples", len(existing))
    return [path for path in pcd_paths if path.stem not in existing]


def run_diagram_batch(
    worker_fn: Callable[..., SampleResult],
    pcd_paths: List[Path],
    worker_args: tuple,
    n_workers: int,
) -> tuple[int, List[str]]:
    """Run ``worker_fn(str(pcd_path), *worker_args)`` in parallel and return ``(success, failed_names)``."""
    success = 0
    failed_samples: List[str] = []

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [
            executor.submit(worker_fn, str(pcd_path), *worker_args)
            for pcd_path in pcd_paths
        ]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing samples"):
            result = future.result()
            if result.is_success:
                success += 1
            else:
                failed_samples.append(result.sample_name)

    LOGGER.info("Processed %s samples successfully (%s failed).", success, len(failed_samples))
    return success, failed_samples
