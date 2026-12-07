from __future__ import annotations

import argparse
import io
import logging
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from huggingface_hub import HfApi, hf_hub_url, snapshot_download
    from huggingface_hub.utils import build_hf_headers
except ImportError as exc:
    raise ImportError(
        "huggingface_hub is required to download DONUT. "
        "Install it with `pip install huggingface_hub`."
    ) from exc


LOGGER = logging.getLogger("get_donut")
REPO_ID = "LouisM2001/donut"

METADATA_PATTERNS = ["metadata.csv", "README.md", "splits/**"]


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Value must be a positive integer.")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download the DONUT dataset from Hugging Face (WebDataset tar shards on "
            "main, or legacy v1-legacy layout) and materialize pcd/obj/splits locally."
        ),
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
        help="Dataset revision to download (default: main; legacy layout is at v1-legacy).",
    )
    parser.add_argument(
        "--only",
        choices=("all", "pcd", "obj", "metadata"),
        default="all",
        help="Restrict extraction to point clouds ('pcd'), meshes ('obj'), metadata/splits, or 'all'.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "test"),
        default=["train", "test"],
        help="Which WebDataset shard splits to download (default: train test).",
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
        help=(
            "Stream and materialize only the first N samples per requested split "
            "(fast, avoids downloading full 1 GB shards; ideal for smoke testing)."
        ),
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


def _write_mesh_npz(
    output_path: Path, vertices_bytes: bytes, faces_bytes: bytes, overwrite: bool
) -> None:
    if output_path.exists() and not overwrite:
        return
    vertices = np.load(io.BytesIO(vertices_bytes))
    faces = np.load(io.BytesIO(faces_bytes))
    np.savez_compressed(output_path, vertices=vertices, faces=faces)


def _extract_samples_from_tar_stream(
    tar: tarfile.TarFile,
    destination: Path,
    only: str,
    overwrite: bool,
    max_samples: Optional[int] = None,
) -> List[str]:
    """Extract WebDataset tar entries into ``destination/pcd/{id}.npy`` and ``obj/{id}.npz``."""
    pcd_dir = destination / "pcd"
    obj_dir = destination / "obj"

    pending_mesh: Dict[str, Dict[str, bytes]] = {}
    extracted_ids: List[str] = []
    seen_ids: set[str] = set()

    for member in tar:
        if not member.isfile():
            continue
        name = Path(member.name).name
        if "." not in name:
            continue

        sample_id = name.split(".", 1)[0]
        suffix = name.split(".", 1)[1]

        if max_samples is not None and sample_id not in seen_ids and len(seen_ids) >= max_samples:
            break

        if suffix == "pcd.npy" and only in {"all", "pcd"}:
            extracted_file = tar.extractfile(member)
            if extracted_file is None:
                continue
            target_path = pcd_dir / f"{sample_id}.npy"
            if not target_path.exists() or overwrite:
                target_path.write_bytes(extracted_file.read())
            if sample_id not in seen_ids:
                seen_ids.add(sample_id)
                extracted_ids.append(sample_id)

        elif suffix in {"vertices.npy", "faces.npy"} and only in {"all", "obj"}:
            extracted_file = tar.extractfile(member)
            if extracted_file is None:
                continue
            mesh_buf = pending_mesh.setdefault(sample_id, {})
            mesh_buf[suffix] = extracted_file.read()
            if "vertices.npy" in mesh_buf and "faces.npy" in mesh_buf:
                _write_mesh_npz(
                    obj_dir / f"{sample_id}.npz",
                    mesh_buf["vertices.npy"],
                    mesh_buf["faces.npy"],
                    overwrite=overwrite,
                )
                del pending_mesh[sample_id]
                if sample_id not in seen_ids:
                    seen_ids.add(sample_id)
                    extracted_ids.append(sample_id)

    return extracted_ids


def _stream_tar_shard(
    repo_filename: str,
    revision: str,
    destination: Path,
    only: str,
    overwrite: bool,
    max_samples: int,
    retries: int,
) -> List[str]:
    url = hf_hub_url(
        repo_id=REPO_ID,
        filename=repo_filename,
        repo_type="dataset",
        revision=revision,
    )
    headers = build_hf_headers()

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as response:
                with tarfile.open(fileobj=response, mode="r|") as tar:
                    return _extract_samples_from_tar_stream(
                        tar=tar,
                        destination=destination,
                        only=only,
                        overwrite=overwrite,
                        max_samples=max_samples,
                    )
        except Exception as exc:
            if _is_rate_limit_error(exc) and attempt < retries:
                wait_s = 2**attempt
                LOGGER.warning(
                    "Rate-limited streaming %s (attempt %s/%s); retrying in %ss...",
                    repo_filename,
                    attempt,
                    retries,
                    wait_s,
                )
                time.sleep(wait_s)
                continue
            if _is_rate_limit_error(exc):
                _log_rate_limit_guidance()
            raise
    return []


def _copy_metadata_and_splits(
    staging_dir: Path, destination: Path, overwrite: bool
) -> None:
    for item in staging_dir.iterdir():
        if item.name in {"train", "test", "obj", "pcd", ".cache", ".gitattributes"}:
            continue
        target = destination / item.name
        if item.is_dir():
            if target.exists():
                if not overwrite:
                    continue
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            if target.exists() and not overwrite:
                continue
            shutil.copy2(item, target)

    # Expose full train/val split .txt files at destination root for create_splits.py
    full_splits_dir = destination / "splits" / "full"
    if full_splits_dir.exists():
        for src_name, dst_name in (("train.txt", "train.txt"), ("test.txt", "val.txt")):
            src = full_splits_dir / src_name
            dst = destination / dst_name
            if src.exists() and (not dst.exists() or overwrite):
                shutil.copy2(src, dst)


def _download_webdataset_subset(
    destination: Path,
    revision: str,
    only: str,
    splits: List[str],
    max_samples: int,
    force_download: bool,
    overwrite: bool,
    retries: int,
) -> None:
    api = HfApi()
    repo_files = sorted(
        api.list_repo_files(repo_id=REPO_ID, repo_type="dataset", revision=revision)
    )

    with TemporaryDirectory(prefix="donut_meta_", dir=destination.parent) as tmp_dir:
        staging_dir = Path(tmp_dir) / "meta"
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=revision,
            local_dir=staging_dir,
            allow_patterns=METADATA_PATTERNS,
            force_download=force_download,
            max_workers=1,
        )
        _copy_metadata_and_splits(staging_dir, destination, overwrite=overwrite)

    if only == "metadata":
        return

    extracted_by_split: Dict[str, List[str]] = {}
    for split_name in splits:
        shards = [
            f
            for f in repo_files
            if f.startswith(f"{split_name}/") and f.endswith(".tar")
        ]
        if not shards:
            LOGGER.warning("No tar shards found for split '%s'", split_name)
            continue
        collected: List[str] = []
        for shard in shards:
            remaining = max_samples - len(collected)
            if remaining <= 0:
                break
            LOGGER.info(
                "Streaming up to %s %s samples from %s",
                remaining,
                split_name,
                shard,
            )
            ids = _stream_tar_shard(
                repo_filename=shard,
                revision=revision,
                destination=destination,
                only=only,
                overwrite=overwrite,
                max_samples=remaining,
                retries=retries,
            )
            collected.extend(ids)
        extracted_by_split[split_name] = collected
        LOGGER.info("Extracted %s samples for split '%s'", len(collected), split_name)

    # Write subset split .txt files so create_splits.py works immediately on the subset
    subset_splits_dir = destination / "subset_splits"
    subset_splits_dir.mkdir(exist_ok=True)
    for split_name, ids in extracted_by_split.items():
        if not ids:
            continue
        out_name = "val.txt" if split_name == "test" else f"{split_name}.txt"
        (subset_splits_dir / out_name).write_text("\n".join(ids) + "\n", encoding="utf-8")


def _download_webdataset_full(
    destination: Path,
    revision: str,
    only: str,
    splits: List[str],
    max_workers: int,
    force_download: bool,
    overwrite: bool,
    retries: int,
) -> None:
    allow_patterns = list(METADATA_PATTERNS)
    if only != "metadata":
        for split_name in splits:
            allow_patterns.append(f"{split_name}/*.tar")

    with TemporaryDirectory(prefix="donut_download_", dir=destination.parent) as tmp_dir:
        staging_dir = Path(tmp_dir) / "snapshot"
        for attempt in range(1, retries + 1):
            try:
                snapshot_download(
                    repo_id=REPO_ID,
                    repo_type="dataset",
                    revision=revision,
                    local_dir=staging_dir,
                    allow_patterns=allow_patterns,
                    force_download=force_download,
                    max_workers=max_workers,
                )
                break
            except Exception as exc:
                if _is_rate_limit_error(exc) and attempt < retries:
                    wait_s = 5 * attempt
                    LOGGER.warning(
                        "Hit Hugging Face rate limit (attempt %s/%s); retrying in %ss...",
                        attempt,
                        retries,
                        wait_s,
                    )
                    time.sleep(wait_s)
                    continue
                if _is_rate_limit_error(exc):
                    _log_rate_limit_guidance()
                raise

        _copy_metadata_and_splits(staging_dir, destination, overwrite=overwrite)

        if only != "metadata":
            tar_files = sorted(staging_dir.rglob("*.tar"))
            total_extracted = 0
            for tar_path in tar_files:
                LOGGER.info("Extracting shard %s", tar_path.name)
                with tarfile.open(tar_path, mode="r") as tar:
                    ids = _extract_samples_from_tar_stream(
                        tar=tar,
                        destination=destination,
                        only=only,
                        overwrite=overwrite,
                    )
                    total_extracted += len(ids)
            LOGGER.info("Extracted %s samples from %s shards", total_extracted, len(tar_files))


def _download_legacy_layout(
    destination: Path,
    revision: str,
    only: str,
    max_workers: int,
    force_download: bool,
    overwrite: bool,
) -> None:
    legacy_patterns = {
        "all": ["obj/**", "pcd/**", "*.csv", "*.md", "*.txt", "*.json"],
        "pcd": ["pcd/**", "*.csv", "*.md", "*.txt", "*.json"],
        "obj": ["obj/**", "*.csv", "*.md", "*.txt", "*.json"],
        "metadata": ["*.csv", "*.md", "*.txt", "*.json"],
    }[only]

    with TemporaryDirectory(prefix="donut_legacy_", dir=destination.parent) as tmp_dir:
        staging_dir = Path(tmp_dir) / "snapshot"
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=revision,
            local_dir=staging_dir,
            allow_patterns=legacy_patterns,
            force_download=force_download,
            max_workers=max_workers,
        )
        _copy_metadata_and_splits(staging_dir, destination, overwrite=overwrite)

        for folder, pattern in (("obj", "*.npz"), ("pcd", "*.npy")):
            src_dir = staging_dir / folder
            dst_dir = destination / folder
            if not src_dir.exists():
                continue
            for src_file in sorted(src_dir.rglob(pattern)):
                dst_file = dst_dir / src_file.name
                if dst_file.exists():
                    if not overwrite:
                        continue
                    dst_file.unlink()
                shutil.move(str(src_file), str(dst_file))


def main() -> int:
    args = parse_args()
    configure_logging()

    destination = args.destination.expanduser().resolve()
    ensure_destination(destination)

    LOGGER.info(
        "Preparing to download dataset %s (revision=%s) into %s",
        REPO_ID,
        args.revision,
        destination,
    )

    if args.revision == "v1-legacy":
        _download_legacy_layout(
            destination=destination,
            revision=args.revision,
            only=args.only,
            max_workers=args.max_workers,
            force_download=args.force_download,
            overwrite=args.overwrite,
        )
    elif args.max_samples is not None:
        _download_webdataset_subset(
            destination=destination,
            revision=args.revision,
            only=args.only,
            splits=args.splits,
            max_samples=args.max_samples,
            force_download=args.force_download,
            overwrite=args.overwrite,
            retries=args.retries,
        )
    else:
        _download_webdataset_full(
            destination=destination,
            revision=args.revision,
            only=args.only,
            splits=args.splits,
            max_workers=args.max_workers,
            force_download=args.force_download,
            overwrite=args.overwrite,
            retries=args.retries,
        )

    LOGGER.info("DONUT dataset download complete")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        LOGGER.error("Failed to download DONUT: %s", exc)
        raise
