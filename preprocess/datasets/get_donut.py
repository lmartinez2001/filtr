"""Download and materialize the DONUT dataset from Hugging Face."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from huggingface_hub import HfApi, snapshot_download
except ImportError as exc:
    raise ImportError("huggingface_hub is required. Install with `pip install huggingface_hub`.") from exc

from preprocess.datasets.donut_webdataset import (
    METADATA_PATTERNS,
    REPO_ID,
    copy_metadata_and_splits,
    extract_samples_from_tar,
    retry_on_rate_limit,
    stream_tar_shard,
)

LOGGER = logging.getLogger("get_donut")


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Value must be a positive integer.")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download DONUT from Hugging Face into pcd/obj/splits.")
    parser.add_argument("destination", type=Path, help="Local dataset root directory.")
    parser.add_argument("--revision", type=str, default="main", help="HF revision ('main' or 'v1-legacy').")
    parser.add_argument("--only", choices=("all", "pcd", "obj", "metadata"), default="all", help="Subset of files to materialize.")
    parser.add_argument("--splits", nargs="+", choices=("train", "test"), default=["train", "test"], help="Splits to download.")
    parser.add_argument("--max_workers", type=_positive_int, default=1, help="Parallel download workers (default: 1).")
    parser.add_argument("--max_samples", type=_positive_int, default=None, help="Stream only N samples per split.")
    parser.add_argument("--retries", type=_positive_int, default=3, help="Retries on HTTP 429 rate limits.")
    parser.add_argument("--force_download", action="store_true", help="Ignore local HF cache.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing local files.")
    return parser.parse_args()


def _download_webdataset_subset(args: argparse.Namespace, destination: Path) -> None:
    repo_files = sorted(HfApi().list_repo_files(repo_id=REPO_ID, repo_type="dataset", revision=args.revision))

    with TemporaryDirectory(prefix="donut_meta_", dir=destination.parent) as tmp_dir:
        staging = Path(tmp_dir) / "meta"
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=args.revision,
            local_dir=staging,
            allow_patterns=list(METADATA_PATTERNS),
            force_download=args.force_download,
            max_workers=1,
        )
        copy_metadata_and_splits(staging, destination, overwrite=args.overwrite)

    if args.only == "metadata":
        return

    extracted: Dict[str, List[str]] = {}
    for split_name in args.splits:
        shards = [f for f in repo_files if f.startswith(f"{split_name}/") and f.endswith(".tar")]
        collected: List[str] = []
        for shard in shards:
            remaining = args.max_samples - len(collected)
            if remaining <= 0:
                break
            LOGGER.info("Streaming up to %s %s samples from %s", remaining, split_name, shard)
            collected.extend(
                stream_tar_shard(
                    shard, args.revision, destination, args.only, args.overwrite, remaining, args.retries
                )
            )
        extracted[split_name] = collected
        LOGGER.info("Extracted %s samples for split '%s'", len(collected), split_name)

    subset_dir = destination / "subset_splits"
    subset_dir.mkdir(exist_ok=True)
    for split_name, ids in extracted.items():
        if ids:
            filename = "val.txt" if split_name == "test" else f"{split_name}.txt"
            (subset_dir / filename).write_text("\n".join(ids) + "\n", encoding="utf-8")


def _download_webdataset_full(args: argparse.Namespace, destination: Path) -> None:
    allow_patterns = list(METADATA_PATTERNS)
    if args.only != "metadata":
        allow_patterns.extend(f"{split}/*.tar" for split in args.splits)

    with TemporaryDirectory(prefix="donut_download_", dir=destination.parent) as tmp_dir:
        staging = Path(tmp_dir) / "snapshot"
        retry_on_rate_limit(
            lambda: snapshot_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                revision=args.revision,
                local_dir=staging,
                allow_patterns=allow_patterns,
                force_download=args.force_download,
                max_workers=args.max_workers,
            ),
            retries=args.retries,
            backoff_base=5.0,
            label=REPO_ID,
        )
        copy_metadata_and_splits(staging, destination, overwrite=args.overwrite)

        if args.only != "metadata":
            tar_files = sorted(staging.rglob("*.tar"))
            total = 0
            for tar_path in tar_files:
                LOGGER.info("Extracting shard %s", tar_path.name)
                with tarfile.open(tar_path, mode="r") as tar:
                    total += len(extract_samples_from_tar(tar, destination, args.only, args.overwrite))
            LOGGER.info("Extracted %s samples from %s shards", total, len(tar_files))


def _download_legacy(args: argparse.Namespace, destination: Path) -> None:
    patterns = {
        "all": ["obj/**", "pcd/**", "*.csv", "*.md", "*.txt", "*.json"],
        "pcd": ["pcd/**", "*.csv", "*.md", "*.txt", "*.json"],
        "obj": ["obj/**", "*.csv", "*.md", "*.txt", "*.json"],
        "metadata": ["*.csv", "*.md", "*.txt", "*.json"],
    }[args.only]

    with TemporaryDirectory(prefix="donut_legacy_", dir=destination.parent) as tmp_dir:
        staging = Path(tmp_dir) / "snapshot"
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=args.revision,
            local_dir=staging,
            allow_patterns=patterns,
            force_download=args.force_download,
            max_workers=args.max_workers,
        )
        copy_metadata_and_splits(staging, destination, overwrite=args.overwrite)
        for folder, glob_pat in (("obj", "*.npz"), ("pcd", "*.npy")):
            src_dir, dst_dir = staging / folder, destination / folder
            if not src_dir.exists():
                continue
            for src_file in sorted(src_dir.rglob(glob_pat)):
                dst_file = dst_dir / src_file.name
                if dst_file.exists() and not args.overwrite:
                    continue
                shutil.move(str(src_file), str(dst_file))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = parse_args()

    destination = args.destination.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "obj").mkdir(exist_ok=True)
    (destination / "pcd").mkdir(exist_ok=True)

    LOGGER.info("Downloading %s (revision=%s) into %s", REPO_ID, args.revision, destination)
    if args.revision == "v1-legacy":
        _download_legacy(args, destination)
    elif args.max_samples is not None:
        _download_webdataset_subset(args, destination)
    else:
        _download_webdataset_full(args, destination)

    LOGGER.info("DONUT dataset download complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
