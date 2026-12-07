from __future__ import annotations

import logging
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
from gudhi import RipsComplex
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.utils import pc_norm, subsample_point_cloud
from preprocess.topology.utils import (
    positive_float,
    positive_int,
    save_persistence_diagrams,
    validate_point_cloud_array,
)
from util.logging_utils import configure_logging

LOGGER = logging.getLogger("compute_rips_diagrams")


class SampleResult(NamedTuple):
    is_success: bool
    sample_name: str


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise ValueError("Value must be a non-negative integer.")
    return parsed


def compute_rips_diagrams(
    points: np.ndarray,
    max_edge_length: float,
    max_dimension: int,
    sparse: Optional[float] = None,
    rescale: bool = False,
):
    rips_kwargs = {"points": points, "max_edge_length": max_edge_length}
    if sparse is not None:
        rips_kwargs["sparse"] = sparse

    rips_complex = RipsComplex(**rips_kwargs)
    # max_dimension=2 builds up to 2-simplices so H0 and H1 persistence are exact
    st = rips_complex.create_simplex_tree(max_dimension=max_dimension)
    st.compute_persistence()

    pds = {
        dim: st.persistence_intervals_in_dimension(dim) for dim in range(max_dimension)
    }

    if rescale:
        scale = float(max_edge_length) if max_edge_length > 0 else 1.0
        for dim in pds:
            if len(pds[dim]) > 0:
                pd = pds[dim]
                pds[dim] = np.where(np.isfinite(pd), pd / scale, pd)

    return pds


def process_sample(
    pcd_path: str,
    output_dir: str,
    max_edge_length: float,
    max_dimension: int,
    n_points: Optional[int] = 1024,
    seed: int = 0,
    sparse: Optional[float] = None,
    rescale: bool = False,
) -> SampleResult:
    """Process a single point cloud, subsampling to ``n_points`` before Rips persistence."""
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

        if len(points) > 2048 and sparse is None and max_dimension >= 2:
            LOGGER.warning(
                "Sample '%s' has %s points with dense Rips (max_dimension=%s, max_edge_length=%s); "
                "this can exhaust hundreds of GB of RAM. Use --n_points 1024 and/or --sparse 0.1.",
                sample_name,
                len(points),
                max_dimension,
                max_edge_length,
            )

        pds = compute_rips_diagrams(
            points,
            max_edge_length=max_edge_length,
            max_dimension=max_dimension,
            sparse=sparse,
            rescale=rescale,
        )

        save_persistence_diagrams(
            str(Path(output_dir) / f"{sample_name}.npz"),
            pds,
            dimensions=(0, 1),
        )

    except Exception as e:
        LOGGER.error("Failed to process sample %s: %s", sample_name, e)
        return SampleResult(False, sample_name)

    return SampleResult(True, "")


def _read_split_filenames(split_file: str) -> list[str]:
    with open(split_file, "r", encoding="utf-8") as handle:
        return [
            line.strip() if line.strip().endswith(".npy") else f"{line.strip()}.npy"
            for line in handle
            if line.strip()
        ]


def main(args) -> None:
    input_dir = Path(args.pcd_dir)
    output_dir = Path(args.output_dir)
    max_edge_length = args.max_edge_length
    max_dimension = args.max_dimension
    split_file = args.split_file
    n_points = args.n_points if args.n_points > 0 else None
    seed = args.seed
    sparse = args.sparse
    rescale = args.rescale

    output_dir.mkdir(parents=True, exist_ok=True)
    if split_file is None:
        points = [path.name for path in sorted(input_dir.glob("*.npy"))]
    else:
        points = _read_split_filenames(split_file)

    if not args.overwrite:
        existing_files = {path.name for path in output_dir.glob("*.npz")}
        points = [p for p in points if (p.replace(".npy", ".npz") not in existing_files)]
        LOGGER.info("Ignoring already processed files: %s", len(existing_files))

    pcd_paths = [input_dir / p for p in points if p.endswith(".npy")]

    LOGGER.info(
        "Computing Rips persistence diagrams for %s samples (n_points=%s, max_edge_length=%s, max_dimension=%s, sparse=%s, rescale=%s)",
        len(pcd_paths),
        n_points or "all",
        max_edge_length,
        max_dimension,
        sparse,
        rescale,
    )

    failed, success = 0, 0
    failed_samples = []

    with ProcessPoolExecutor(max_workers=args.n_workers) as executor:
        futures = [
            executor.submit(
                process_sample,
                str(pcd_path),
                str(output_dir),
                max_edge_length,
                max_dimension,
                n_points,
                seed,
                sparse,
                rescale,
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

    LOGGER.info(
        "Failed to process %s samples, successfully processed %s samples.",
        failed,
        success,
    )


def parse_arguments():
    import argparse

    parser = argparse.ArgumentParser(
        description="Compute topological features using Vietoris-Rips complex for any dataset"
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
        help=(
            "Subsample point clouds to this many points before building the Rips complex "
            "(paper default: 1024; 0 keeps all points but can OOM on 8192-point clouds)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base seed for deterministic per-sample subsampling.",
    )
    parser.add_argument(
        "--max_edge_length",
        type=positive_float,
        default=0.5,
        help=(
            "Maximum edge length for Rips complex construction on unit-sphere point clouds. "
            "Large values (e.g. 2.0) create dense clique complexes with high RAM usage."
        ),
    )
    parser.add_argument(
        "--max_dimension",
        type=positive_int,
        default=2,
        choices=(2,),
        help="Maximum simplex dimension to build (2 computes H0 and H1 persistence).",
    )
    parser.add_argument(
        "--sparse",
        type=positive_float,
        default=None,
        help="Optional Gudhi sparse-Rips approximation parameter (e.g. 0.1) to sharply reduce memory.",
    )
    parser.add_argument(
        "--rescale",
        action="store_true",
        help="Rescale finite birth/death values by max_edge_length into [0, 1].",
    )
    parser.add_argument(
        "--split_file",
        type=str,
        default=None,
        help="List of sample IDs to process (one per line). If omitted, processes all .npy files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute diagrams even if output .npz files already exist.",
    )
    parser.add_argument(
        "--n_workers",
        type=positive_int,
        default=2,
        help="Number of parallel workers to use for processing samples (default: 2).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    args = parse_arguments()
    main(args)
