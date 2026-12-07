from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List, Optional

try:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
except ImportError as exc:
    raise ImportError(
        "huggingface_hub is required to download DONUT. "
        "Install it with `pip install huggingface_hub`."
    ) from exc


LOGGER = logging.getLogger("get_donut")
REPO_ID = "LouisM2001/donut"

METADATA_PATTERNS = ["*.csv", "*.md", "*.txt", "*.json"]
ONLY_PATTERNS = {
    "all": ["obj/**", "pcd/**", *METADATA_PATTERNS],
    "pcd": ["pcd/**", *METADATA_PATTERNS],
    "obj": ["obj/**", *METADATA_PATTERNS],
    "metadata": list(METADATA_PATTERNS),
}


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Value must be a positive integer.")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the DONUT dataset from Hugging Face and flatten shard directories.",
    )
    parser.add_argument(
        "destination",
        type=Path,
        help="Destination directory where the dataset should be materialized.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default="main",
        help="Dataset revision to download (branch, tag, or commit hash). Default: main.",
    )
    parser.add_argument(
        "--only",
        choices=("all", "pcd", "obj", "metadata"),
        default="all",
        help="Restrict download to point clouds ('pcd'), meshes ('obj'), root metadata, or 'all'.",
    )
    parser.add_argument(
        "--max_workers",
        type=_positive_int,
        default=1,
        help="Maximum parallel workers for snapshot_download (default: 1 to avoid HF rate limits).",
    )
    parser.add_argument(
        "--max_samples",
        type=_positive_int,
        default=None,
        help="Download only the first N samples (plus root metadata/splits) for quick testing.",
    )
    parser.add_argument(
        "--retries",
        type=_positive_int,
        default=3,
        help="Number of retries with exponential backoff when hitting transient HF rate limits.",
    )
    parser.add_argument(
        "--force_download",
        action="store_true",
        help="Force re-download even if files are already cached by huggingface_hub.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing local files in the destination directory.",
    )
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def ensure_destination(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "obj").mkdir(exist_ok=True)
    (path / "pcd").mkdir(exist_ok=True)


def copy_root_metadata(staging_dir: Path, destination: Path, overwrite: bool) -> None:
    LOGGER.info("Copying repository metadata files")
    for item in staging_dir.iterdir():
        if item.name in {"obj", "pcd", ".cache"}:
            continue

        target = destination / item.name
        if item.is_dir():
            if target.exists():
                if not overwrite:
                    raise FileExistsError(
                        f"Refusing to overwrite existing directory: {target}. "
                        "Use --overwrite to replace it."
                    )
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            if target.exists() and not overwrite:
                raise FileExistsError(
                    f"Refusing to overwrite existing file: {target}. "
                    "Use --overwrite to replace it."
                )
            shutil.copy2(item, target)


def move_files(
    flat_source_dir: Path, pattern: str, flat_target_dir: Path, overwrite: bool
) -> int:
    if not flat_source_dir.exists():
        return 0
    moved = 0
    for source_path in sorted(flat_source_dir.rglob(pattern)):
        target_path = flat_target_dir / source_path.name
        if target_path.exists():
            if not overwrite:
                raise FileExistsError(
                    f"Refusing to overwrite existing file: {target_path}. "
                    "Use --overwrite to replace it."
                )
            target_path.unlink()

        shutil.move(str(source_path), str(target_path))
        moved += 1
    return moved


def remove_empty_shard_dirs(root: Path) -> None:
    if not root.exists():
        return
    for path in sorted(root.rglob("*"), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def flatten_shards(staging_dir: Path, destination: Path, overwrite: bool) -> None:
    LOGGER.info("Flattening shard directories into %s", destination)

    obj_source_dir = staging_dir / "obj"
    pcd_source_dir = staging_dir / "pcd"
    obj_target_dir = destination / "obj"
    pcd_target_dir = destination / "pcd"

    obj_count = move_files(obj_source_dir, "*.npz", obj_target_dir, overwrite=overwrite)
    LOGGER.info("Moved %s object files into %s", obj_count, obj_target_dir)

    pcd_count = move_files(pcd_source_dir, "*.npy", pcd_target_dir, overwrite=overwrite)
    LOGGER.info("Moved %s point-cloud files into %s", pcd_count, pcd_target_dir)

    remove_empty_shard_dirs(obj_source_dir)
    remove_empty_shard_dirs(pcd_source_dir)


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "too many requests" in msg


def _log_rate_limit_guidance() -> None:
    LOGGER.error(
        "Hit Hugging Face rate limits. Recommendations:\n"
        "  1. Authenticate first with `hf auth login` (or `huggingface-cli login`).\n"
        "  2. Keep `--max_workers 1` and rerun the same command to resume from cache.\n"
        "  3. Download only what you need via `--only pcd` or `--max_samples N`.\n"
        "  4. As a fallback, clone via Git LFS: "
        "`git lfs install && git clone https://huggingface.co/datasets/%s`.",
        REPO_ID,
    )


def _download_subset(
    destination: Path,
    revision: str,
    only: str,
    max_samples: int,
    force_download: bool,
    overwrite: bool,
    retries: int,
) -> None:
    api = HfApi()
    repo_files = sorted(api.list_repo_files(repo_id=REPO_ID, repo_type="dataset", revision=revision))

    root_meta = [
        f
        for f in repo_files
        if "/" not in f and Path(f).suffix in {".csv", ".md", ".txt", ".json"}
    ]
    selected_files: List[str] = list(root_meta)

    if only in {"all", "pcd"}:
        pcd_files = [f for f in repo_files if f.startswith("pcd/") and f.endswith(".npy")]
        selected_files.extend(pcd_files[:max_samples])

    if only in {"all", "obj"}:
        obj_files = [f for f in repo_files if f.startswith("obj/") and f.endswith(".npz")]
        selected_files.extend(obj_files[:max_samples])

    LOGGER.info(
        "Downloading %s files (only=%s, max_samples=%s) from %s",
        len(selected_files),
        only,
        max_samples,
        REPO_ID,
    )

    for rel_path in selected_files:
        for attempt in range(1, retries + 1):
            try:
                cached_path = Path(
                    hf_hub_download(
                        repo_id=REPO_ID,
                        repo_type="dataset",
                        filename=rel_path,
                        revision=revision,
                        force_download=force_download,
                    )
                )
                break
            except Exception as exc:
                if _is_rate_limit_error(exc) and attempt < retries:
                    wait_s = 2**attempt
                    LOGGER.warning(
                        "Rate-limited on %s (attempt %s/%s); retrying in %ss...",
                        rel_path,
                        attempt,
                        retries,
                        wait_s,
                    )
                    time.sleep(wait_s)
                    continue
                if _is_rate_limit_error(exc):
                    _log_rate_limit_guidance()
                raise

        if rel_path.startswith("pcd/"):
            target = destination / "pcd" / Path(rel_path).name
        elif rel_path.startswith("obj/"):
            target = destination / "obj" / Path(rel_path).name
        else:
            target = destination / Path(rel_path).name

        if target.exists():
            if not overwrite:
                LOGGER.info("Skipping existing file: %s", target)
                continue
            target.unlink()
        shutil.copy2(cached_path, target)


def main() -> int:
    args = parse_args()
    configure_logging()

    destination = args.destination.expanduser().resolve()
    ensure_destination(destination)

    LOGGER.info("Preparing to download dataset %s into %s", REPO_ID, destination)

    if args.max_samples is not None:
        _download_subset(
            destination=destination,
            revision=args.revision,
            only=args.only,
            max_samples=args.max_samples,
            force_download=args.force_download,
            overwrite=args.overwrite,
            retries=args.retries,
        )
        LOGGER.info("DONUT subset download complete (%s samples)", args.max_samples)
        return 0

    allow_patterns = ONLY_PATTERNS[args.only]
    LOGGER.info(
        "Using Hugging Face Hub snapshot_download (only=%s, max_workers=%s)",
        args.only,
        args.max_workers,
    )

    with TemporaryDirectory(
        prefix="donut_download_", dir=destination.parent
    ) as tmp_dir:
        staging_dir = Path(tmp_dir) / "snapshot"
        LOGGER.info(
            "Downloading dataset snapshot to temporary staging directory %s",
            staging_dir,
        )
        for attempt in range(1, args.retries + 1):
            try:
                snapshot_download(
                    repo_id=REPO_ID,
                    repo_type="dataset",
                    revision=args.revision,
                    local_dir=staging_dir,
                    allow_patterns=allow_patterns,
                    force_download=args.force_download,
                    max_workers=args.max_workers,
                )
                break
            except Exception as exc:
                if _is_rate_limit_error(exc) and attempt < args.retries:
                    wait_s = 5 * attempt
                    LOGGER.warning(
                        "Hit Hugging Face rate limit (attempt %s/%s); retrying in %ss...",
                        attempt,
                        args.retries,
                        wait_s,
                    )
                    time.sleep(wait_s)
                    continue
                if _is_rate_limit_error(exc):
                    _log_rate_limit_guidance()
                raise

        copy_root_metadata(staging_dir, destination, overwrite=args.overwrite)
        flatten_shards(staging_dir, destination, overwrite=args.overwrite)

    LOGGER.info("DONUT dataset download and unsharding complete")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        LOGGER.error("Failed to download DONUT: %s", exc)
        raise
