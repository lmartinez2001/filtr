"""Compute 3D Alpha-complex persistence diagrams (.npz) from .npy point clouds."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from preprocess.topology.pipeline import (
    SampleResult,
    filter_pending_inputs,
    load_prepared_point_cloud,
    non_negative_int,
    positive_int,
    run_diagram_batch,
)
from topology.diagrams import (
    compute_alpha_diagrams,
    rescale_diagrams_dataset_wise,
    save_persistence_diagrams,
)

LOGGER = logging.getLogger("compute_alpha_diagrams")


def process_sample(
    pcd_path: str,
    output_dir: str,
    rescale: bool,
    n_points: Optional[int],
    seed: int,
) -> SampleResult:
    """Compute and save Alpha persistence diagrams (H0, H1, H2) for a single point cloud."""
    sample_name = Path(pcd_path).stem
    try:
        points = load_prepared_point_cloud(pcd_path, n_points=n_points, seed=seed)
        diagrams = compute_alpha_diagrams(points, rescale=rescale)
        save_persistence_diagrams(Path(output_dir) / f"{sample_name}.npz", diagrams, (0, 1, 2))
        return SampleResult(True, "")
    except Exception as exc:
        LOGGER.error("Failed to process sample %s: %s", sample_name, exc)
        return SampleResult(False, sample_name)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute Alpha-complex persistence diagrams.")
    parser.add_argument("--pcd_dir", required=True, type=Path, help="Input directory of .npy point clouds.")
    parser.add_argument("--output_dir", required=True, type=Path, help="Output directory for .npz diagrams.")
    parser.add_argument(
        "--n_points", type=non_negative_int, default=1024,
        help="Points sampled per cloud (paper default: 1024; 0 keeps all points).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base seed for deterministic subsampling.")
    parser.add_argument("--rescale", action="store_true", help="Rescale diagrams into [0, 1].")
    parser.add_argument(
        "--rescale_mode", choices=("sample", "dataset"), default="sample",
        help="Rescaling scope when --rescale is enabled.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing outputs.")
    parser.add_argument("--n_workers", type=positive_int, default=8, help="Parallel worker count.")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    if not args.pcd_dir.is_dir():
        raise NotADirectoryError(f"Point cloud directory not found: {args.pcd_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    n_points = args.n_points if args.n_points > 0 else None
    pcd_paths = filter_pending_inputs(sorted(args.pcd_dir.glob("*.npy")), args.output_dir, args.overwrite)
    per_sample_rescale = args.rescale and args.rescale_mode == "sample"

    LOGGER.info(
        "Computing Alpha diagrams for %s samples (n_points=%s, rescale=%s, mode=%s)",
        len(pcd_paths),
        n_points or "all",
        args.rescale,
        args.rescale_mode,
    )
    run_diagram_batch(
        worker_fn=process_sample,
        pcd_paths=pcd_paths,
        worker_args=(str(args.output_dir), per_sample_rescale, n_points, args.seed),
        n_workers=args.n_workers,
    )

    if args.rescale and args.rescale_mode == "dataset":
        rescale_diagrams_dataset_wise(args.output_dir, dimensions=(0, 1, 2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    main(parse_arguments())
