"""Summarize length, min, and max statistics across a directory of persistence diagrams."""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from tqdm import tqdm

from topology.diagrams import filter_persistence_quantile

logger = logging.getLogger(__name__)


def process_sample(
    sample_path: str, quantile: Optional[float] = None
) -> Tuple[str, Dict[str, float]]:
    """Compute pair count and min/max values for one diagram file."""
    with np.load(sample_path) as data:
        pd = data["pd1"]
    if quantile is not None:
        pd, _ = filter_persistence_quantile(pd, quantile)

    if len(pd) == 0:
        return sample_path, {"length": 0, "max": np.nan, "min": np.nan}
    return sample_path, {
        "length": len(pd),
        "max": float(np.max(pd)),
        "min": float(np.min(pd)),
    }


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")

    paths = sorted(str(p) for p in input_dir.glob("*.npz"))
    logger.info("Found %s diagram files in %s", len(paths), input_dir)

    all_stats = defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.n_workers) as executor:
        futures = [executor.submit(process_sample, path, args.quantile) for path in paths]
        for future in tqdm(as_completed(futures), total=len(futures)):
            _, stats = future.result()
            for key, value in stats.items():
                all_stats[key].append(value)

    logger.info("Saving statistics to %s", args.output_file)
    np.savez_compressed(args.output_file, **all_stats)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute summary statistics over H1 persistence diagrams.")
    parser.add_argument("--input_dir", required=True, type=str, help="Directory of .npz diagram files.")
    parser.add_argument("--output_file", required=True, type=str, help="Destination .npz summary file.")
    parser.add_argument("--quantile", type=float, default=None, help="Optional top-alpha persistence fraction in (0, 1].")
    parser.add_argument("--n_workers", type=int, default=8, help="Number of worker processes.")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
