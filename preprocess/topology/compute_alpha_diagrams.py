from __future__ import annotations

import logging
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
from gudhi import AlphaComplex
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.utils import pc_norm, subsample_point_cloud
from preprocess.topology.utils import (
    positive_int,
    save_persistence_diagrams,
    validate_point_cloud_array,
)
from util.logging_utils import configure_logging

LOGGER = logging.getLogger("compute_alpha_diagrams")


class SampleResult(NamedTuple):
    is_success: bool
    sample_name: str


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise ValueError("Value must be a non-negative integer.")
    return parsed


def compute_alpha_diagrams(points: np.ndarray, rescale: bool = True):
    alpha_complex = AlphaComplex(points=points)
    st = alpha_complex.create_simplex_tree()
    st.compute_persistence()

    # Extract diagrams by dimension
    pds = {dim: st.persistence_intervals_in_dimension(dim) for dim in range(3)}

    if not rescale:
        return pds

    # Collect all finite pairs to compute per-sample normalization
    finite_chunks = [
        pds[dim][np.isfinite(pds[dim]).all(axis=1)]
        for dim in pds
        if len(pds[dim]) > 0
    ]
    finite_chunks = [chunk for chunk in finite_chunks if len(chunk) > 0]
    if not finite_chunks:
        return pds

    finite_vals = np.concatenate(finite_chunks, axis=0)
    bmin, bmax = float(finite_vals[:, 0].min()), float(finite_vals[:, 1].max())
    scale = bmax - bmin if bmax > bmin else 1.0

    for dim in pds:
        if len(pds[dim]) > 0:
            pd = pds[dim]
            pds[dim] = np.where(np.isfinite(pd), (pd - bmin) / scale, pd)

    return pds


def rescale_diagrams_dataset_wise(output_dir: Path, dimensions: tuple[int, ...] = (0, 1, 2)) -> None:
    """Rescale all saved diagrams in ``output_dir`` globally into [0, 1] (paper Section 5)."""
    npz_paths = sorted(output_dir.glob("*.npz"))
    if not npz_paths:
        return

    global_min = float("inf")
    global_max = float("-inf")
    for path in npz_paths:
        with np.load(path) as data:
            for dim in dimensions:
                key = f"pd{dim}"
                if key not in data:
                    continue
                pd = data[key]
                if pd.size == 0:
                    continue
                finite = pd[np.isfinite(pd).all(axis=1)]
                if finite.size > 0:
                    global_min = min(global_min, float(finite[:, 0].min()))
                    global_max = max(global_max, float(finite[:, 1].max()))

    if not np.isfinite(global_min) or not np.isfinite(global_max):
        return

    scale = global_max - global_min if global_max > global_min else 1.0
    LOGGER.info(
        "Applying dataset-wise rescaling to %s diagrams (min=%.6f, max=%.6f)",
        len(npz_paths),
        global_min,
        global_max,
    )
    for path in npz_paths:
        with np.load(path) as data:
            pds = {}
            for dim in dimensions:
                key = f"pd{dim}"
                pd = data[key]
                if pd.size > 0:
                    pd = np.where(np.isfinite(pd), (pd - global_min) / scale, pd)
                pds[dim] = pd
        save_persistence_diagrams(str(path), pds, dimensions=dimensions)


def process_sample(
    pcd_path: str,
    output_dir: str,
    rescale: bool,
    n_points: Optional[int] = 1024,
    seed: int = 0,
) -> SampleResult:
    sample_name = Path(pcd_path).stem
    try:
        points = np.load(pcd_path)
        validate_point_cloud_array(points, sample_name)
        points = pc_norm(points)
        if n_points is not None and n_points > 0:
            points = subsample_point_cloud(
                points,
                num_points=n_points,
                sample_id=sample_name,
                seed=seed,
            )

        pds = compute_alpha_diagrams(points, rescale=rescale)

        save_persistence_diagrams(
            str(Path(output_dir) / f"{sample_name}.npz"),
            pds,
            dimensions=(0, 1, 2),
        )

    except Exception as e:
        LOGGER.error("Failed to process sample %s: %s", sample_name, e)
        return SampleResult(False, sample_name)

    return SampleResult(True, "")


def main(args) -> None:
    input_dir = Path(args.pcd_dir)
    output_dir = Path(args.output_dir)
    rescale = args.rescale
    rescale_mode = args.rescale_mode
    n_workers = args.n_workers
    n_points = args.n_points if args.n_points > 0 else None
    seed = args.seed

    output_dir.mkdir(parents=True, exist_ok=True)
    pcd_paths = sorted(input_dir.glob("*.npy"))

    if not args.overwrite:
        existing_stems = {path.stem for path in output_dir.glob("*.npz")}
        if existing_stems:
            LOGGER.info("Skipping %s already processed samples", len(existing_stems))
            pcd_paths = [p for p in pcd_paths if p.stem not in existing_stems]

    per_sample_rescale = rescale and rescale_mode == "sample"
    LOGGER.info(
        "Computing Alpha persistence diagrams for %s samples (n_points=%s, rescale=%s, mode=%s)",
        len(pcd_paths),
        n_points or "all",
        rescale,
        rescale_mode,
    )
    failed, success = 0, 0
    failed_samples = []

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [
            executor.submit(
                process_sample,
                str(pcd_path),
                str(output_dir),
                per_sample_rescale,
                n_points,
                seed,
            )
            for pcd_path in pcd_paths
        ]

        for future in tqdm(
            as_completed(futures), total=len(futures), desc="Processing samples"
        ):
            result = future.result()
            if result.is_success:
                success += 1
            else:
                failed += 1
                failed_samples.append(result.sample_name)

    if rescale and rescale_mode == "dataset":
        rescale_diagrams_dataset_wise(output_dir, dimensions=(0, 1, 2))

    LOGGER.info(
        "Failed to process %s samples, successfully processed %s samples.",
        failed,
        success,
    )


def parse_arguments():
    import argparse

    parser = argparse.ArgumentParser(
        description="Compute topological features using Alpha complex for any dataset"
    )
    parser.add_argument(
        "--pcd_dir",
        required=True,
        type=str,
        help="Path to the input directory. Point clouds should be in .npy format",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        type=str,
        help="Path to the output directory. Created if it does not exist",
    )
    parser.add_argument(
        "--n_points",
        type=_non_negative_int,
        default=1024,
        help="Subsample point clouds to this many points (paper default: 1024; 0 keeps all points).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base seed for deterministic per-sample subsampling.",
    )
    parser.add_argument(
        "--rescale",
        action="store_true",
        help="If set, rescales persistence diagrams to [0, 1]. If omitted, keeps original scales.",
    )
    parser.add_argument(
        "--rescale_mode",
        choices=("sample", "dataset"),
        default="sample",
        help="Rescaling scope when --rescale is enabled ('sample' or paper 'dataset').",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute diagrams even if output .npz files already exist.",
    )
    parser.add_argument(
        "--n_workers",
        type=positive_int,
        default=8,
        help="Number of parallel workers to use for processing samples.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    args = parse_arguments()
    main(args)
