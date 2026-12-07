"""Build per-split JSON manifests linking point clouds, persistence diagrams, and optional tokens."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

LOGGER = logging.getLogger("create_splits")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create per-split JSON dataset manifests.")
    parser.add_argument("--diagram_dir", required=True, type=Path, help="Directory of .npz persistence diagrams.")
    parser.add_argument("--pcd_dir", required=True, type=Path, help="Directory of .npy point clouds.")
    parser.add_argument("--tokens_dir", type=Path, default=None, help="Optional directory of .npz backbone tokens.")
    parser.add_argument("--split_dir", required=True, type=Path, help="Directory of split .txt ID lists.")
    parser.add_argument("--output_dir", required=True, type=Path, help="Destination directory for JSON manifests.")
    parser.add_argument("--pcd_suffix", default=".npy", type=str, help="Point-cloud filename suffix.")
    parser.add_argument("--diagram_suffix", default=".npz", type=str, help="Diagram filename suffix.")
    parser.add_argument("--tokens_suffix", default=".npz", type=str, help="Token filename suffix.")
    parser.add_argument("--output_prefix", default="", type=str, help="Prefix prepended to output filenames.")
    parser.add_argument("--output_suffix", default="", type=str, help="Suffix appended before .json.")
    parser.add_argument(
        "--relative_to",
        type=Path,
        default=None,
        help="Store paths relative to this root for portable manifests (e.g. data/donut).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing JSON manifests.")
    return parser.parse_args()


def _ensure_dot(suffix: str) -> str:
    return suffix if suffix.startswith(".") else f".{suffix}"


def _read_split_ids(split_path: Path) -> List[str]:
    ids = [line.strip() for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not ids:
        raise ValueError(f"Split file is empty: {split_path}")
    return ids


def _format_path(path: Path, relative_to: Optional[Path]) -> str:
    if relative_to is not None:
        try:
            return path.relative_to(relative_to).as_posix()
        except ValueError:
            pass
    return str(path)


def build_record(
    sample_id: str,
    pcd_dir: Path,
    diagram_dir: Path,
    tokens_dir: Optional[Path],
    pcd_suffix: str,
    diagram_suffix: str,
    tokens_suffix: str,
    relative_to: Optional[Path] = None,
) -> Dict[str, str]:
    """Validate file existence for ``sample_id`` and return its manifest record."""
    pcd_path = pcd_dir / f"{sample_id}{pcd_suffix}"
    diagram_path = diagram_dir / f"{sample_id}{diagram_suffix}"
    if not pcd_path.exists():
        raise FileNotFoundError(f"Point cloud not found for '{sample_id}': {pcd_path}")
    if not diagram_path.exists():
        raise FileNotFoundError(f"Persistence diagram not found for '{sample_id}': {diagram_path}")

    record = {
        "id": sample_id,
        "pcd_path": _format_path(pcd_path, relative_to),
        "diagram_path": _format_path(diagram_path, relative_to),
    }
    if tokens_dir is not None:
        tokens_path = tokens_dir / f"{sample_id}{tokens_suffix}"
        if not tokens_path.exists():
            raise FileNotFoundError(f"Token features not found for '{sample_id}': {tokens_path}")
        record["tokens_path"] = _format_path(tokens_path, relative_to)
    return record


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = parse_args()

    diagram_dir = args.diagram_dir.expanduser().resolve()
    pcd_dir = args.pcd_dir.expanduser().resolve()
    tokens_dir = args.tokens_dir.expanduser().resolve() if args.tokens_dir else None
    split_dir = args.split_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    relative_to = args.relative_to.expanduser().resolve() if args.relative_to else None

    for required_dir in [d for d in (diagram_dir, pcd_dir, split_dir, tokens_dir) if d is not None]:
        if not required_dir.is_dir():
            raise NotADirectoryError(f"Required directory not found: {required_dir}")

    split_paths = sorted(split_dir.glob("*.txt"))
    if not split_paths:
        raise FileNotFoundError(f"No split .txt files found in: {split_dir}")

    pcd_suffix = _ensure_dot(args.pcd_suffix)
    diagram_suffix = _ensure_dot(args.diagram_suffix)
    tokens_suffix = _ensure_dot(args.tokens_suffix)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_path in split_paths:
        records = [
            build_record(
                sample_id, pcd_dir, diagram_dir, tokens_dir,
                pcd_suffix, diagram_suffix, tokens_suffix, relative_to,
            )
            for sample_id in _read_split_ids(split_path)
        ]
        output_path = output_dir / f"{args.output_prefix}{split_path.stem}{args.output_suffix}.json"
        if output_path.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite {output_path}. Pass --overwrite.")
        output_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        LOGGER.info("Wrote %s records to %s", len(records), output_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
