"""Compute Vietoris-Rips persistence diagrams (.npz) from .npy point clouds."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from preprocess.topology.pipeline import (
    SampleResult,
    filter_pending_inputs,
    load_prepared_point_cloud,
    non_negative_int,
    positive_float,
    positive_int,
    run_diagram_batch,
)
from topology.diagrams import compute_rips_diagrams, save_persistence_diagrams

LOGGER = logging.getLogger("compute_rips_diagrams")


def process_sample(
    pcd_path: str,
    output_dir: str,
    max_edge_length: float,
    max_dimension: int,
    n_points: Optional[int],
    seed: int,
    sparse: Optional[float],
    rescale: bool,
) -> SampleResult:
    """Compute and save Vietoris-Rips persistence diagrams (H0, H1) for a single point cloud."""
    sample_name = Path(pcd_path).stem
    try:
        points = load_prepared_point_cloud(pcd_path, n_points=n_points, seed=seed)
        if len(points) > 2048 and sparse is None and max_dimension >= 2:
            LOGGER.warning(
                "Sample '%s' has %s points with dense Rips (max_edge_length=%s); "
                "use --n_points 1024 and/or --sparse 0.1 to avoid OOM.",
                sample_name,
                len(points),
                max_edge_length,
            )

        diagrams = compute_rips_diagrams(
            points,
            max_edge_length=max_edge_length,
            max_dimension=max_dimension,
            sparse=sparse,
            rescale=rescale,
        )
        save_persistence_diagrams(Path(output_dir) / f"{sample_name}.npz", diagrams, (0, 1))
        return SampleResult(True, "")
    except Exception as exc:
        LOGGER.error("Failed to process sample %s: %s", sample_name, exc)
        return SampleResult(False, sample_name)


def _read_split_paths(pcd_dir: Path, split_file: Optional[Path]) -> List[Path]:
    if split_file is None:
        return sorted(pcd_dir.glob("*.npy"))
    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")
    names = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [pcd_dir / (name if name.endswith(".npy") else f"{name}.npy") for name in names]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute Vietoris-Rips persistence diagrams.")
    parser.add_argument("--pcd_dir", required=True, type=Path, help="Input directory of .npy point clouds.")
    parser.add_argument("--output_dir", required=True, type=Path, help="Output directory for .npz diagrams.")
    parser.add_argument(
        "--n_points", type=non_negative_int, default=1024,
        help="Points sampled per cloud (paper default: 1024; 0 keeps all points).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base seed for deterministic subsampling.")
    parser.add_argument(
        "--max_edge_length", type=positive_float, default=0.5,
        help="Maximum edge length on unit-sphere clouds (large values increase memory sharply).",
    )
    parser.add_argument(
        "--max_dimension", type=positive_int, default=2, choices=(2,),
        help="Simplex skeleton dimension (2 computes exact H0 and H1).",
    )
    parser.add_argument(
        "--sparse", type=positive_float, default=None,
        help="Optional Gudhi sparse-Rips parameter (e.g. 0.1) to sharply reduce RAM.",
    )
    parser.add_argument("--rescale", action="store_true", help="Divide finite values by max_edge_length into [0, 1].")
    parser.add_argument("--split_file", type=Path, default=None, help="Optional .txt file listing sample IDs.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing outputs.")
    parser.add_argument("--n_workers", type=positive_int, default=2, help="Parallel worker count (default: 2).")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    if not args.pcd_dir.is_dir():
        raise NotADirectoryError(f"Point cloud directory not found: {args.pcd_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    n_points = args.n_points if args.n_points > 0 else None
    pcd_paths = filter_pending_inputs(_read_split_paths(args.pcd_dir, args.split_file), args.output_dir, args.overwrite)

    LOGGER.info(
        "Computing Rips diagrams for %s samples (n_points=%s, max_edge=%s, sparse=%s, rescale=%s)",
        len(pcd_paths),
        n_points or "all",
        args.max_edge_length,
        args.sparse,
        args.rescale,
    )
    run_diagram_batch(
        worker_fn=process_sample,
        pcd_paths=pcd_paths,
        worker_args=(
            str(args.output_dir),
            args.max_edge_length,
            args.max_dimension,
            n_points,
            args.seed,
            args.sparse,
            args.rescale,
        ),
        n_workers=args.n_workers,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    main(parse_arguments())
