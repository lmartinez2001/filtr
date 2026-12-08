"""WebDataset tar streaming, extraction, and metadata syncing for DONUT."""

from __future__ import annotations

import io
import logging
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, TypeVar

import numpy as np
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers

LOGGER = logging.getLogger("donut_webdataset")
REPO_ID = "LouisM2001/donut"
METADATA_PATTERNS = ("metadata.csv", "README.md", "splits/**")

T = TypeVar("T")


def is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "too many requests" in msg


def log_rate_limit_guidance() -> None:
    LOGGER.error(
        "Hit Hugging Face rate limits. Try:\n"
        "  1. Authenticate with `hf auth login`.\n"
        "  2. Keep `--max_workers 1` and rerun to resume from cache.\n"
        "  3. Restrict scope with `--only pcd` or `--max_samples N`.\n"
        "  4. Fallback via Git LFS: `git lfs install && git clone https://huggingface.co/datasets/%s`.",
        REPO_ID,
    )


def retry_on_rate_limit(fn: Callable[[], T], retries: int, backoff_base: float, label: str) -> T:
    """Execute ``fn`` with linear/exponential backoff on Hugging Face 429 rate-limit errors."""
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as exc:
            if is_rate_limit_error(exc) and attempt < retries:
                wait_s = backoff_base * attempt
                LOGGER.warning("Rate-limited on %s (attempt %s/%s); retrying in %.0fs...", label, attempt, retries, wait_s)
                time.sleep(wait_s)
                continue
            if is_rate_limit_error(exc):
                log_rate_limit_guidance()
            raise
    raise RuntimeError(f"Exhausted {retries} retries for {label}.")


def _write_mesh_npz(output_path: Path, vertices_bytes: bytes, faces_bytes: bytes, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        return
    vertices = np.load(io.BytesIO(vertices_bytes))
    faces = np.load(io.BytesIO(faces_bytes))
    np.savez_compressed(output_path, vertices=vertices, faces=faces)


def extract_samples_from_tar(
    tar: tarfile.TarFile,
    destination: Path,
    only: str,
    overwrite: bool,
    max_samples: Optional[int] = None,
) -> List[str]:
    """Extract point clouds (``pcd/{id}.npy``) and/or meshes (``obj/{id}.npz``) from a tar stream."""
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
        sample_id, suffix = name.split(".", 1)

        if max_samples is not None and sample_id not in seen_ids and len(seen_ids) >= max_samples:
            break

        if suffix == "pcd.npy" and only in {"all", "pcd"}:
            stream = tar.extractfile(member)
            if stream is None:
                continue
            target = pcd_dir / f"{sample_id}.npy"
            if not target.exists() or overwrite:
                target.write_bytes(stream.read())
            if sample_id not in seen_ids:
                seen_ids.add(sample_id)
                extracted_ids.append(sample_id)

        elif suffix in {"vertices.npy", "faces.npy"} and only in {"all", "obj"}:
            stream = tar.extractfile(member)
            if stream is None:
                continue
            buf = pending_mesh.setdefault(sample_id, {})
            buf[suffix] = stream.read()
            if "vertices.npy" in buf and "faces.npy" in buf:
                _write_mesh_npz(obj_dir / f"{sample_id}.npz", buf["vertices.npy"], buf["faces.npy"], overwrite)
                del pending_mesh[sample_id]
                if sample_id not in seen_ids:
                    seen_ids.add(sample_id)
                    extracted_ids.append(sample_id)

    return extracted_ids


def stream_tar_shard(
    repo_filename: str,
    revision: str,
    destination: Path,
    only: str,
    overwrite: bool,
    max_samples: int,
    retries: int,
) -> List[str]:
    """Stream only the leading ``max_samples`` entries from a remote Hugging Face WebDataset shard."""
    url = hf_hub_url(repo_id=REPO_ID, filename=repo_filename, repo_type="dataset", revision=revision)
    headers = build_hf_headers()

    def _run() -> List[str]:
        req = urllib.request.Request(url, headers=headers)
        with (
            urllib.request.urlopen(req, timeout=60) as response,
            tarfile.open(fileobj=response, mode="r|") as tar,
        ):
            return extract_samples_from_tar(tar, destination, only, overwrite, max_samples=max_samples)

    return retry_on_rate_limit(_run, retries=retries, backoff_base=2.0, label=repo_filename)


def copy_metadata_and_splits(staging_dir: Path, destination: Path, overwrite: bool) -> None:
    """Copy metadata files and expose ``splits/full/{train,test}.txt`` at ``destination/{train,val}.txt``."""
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
        elif not target.exists() or overwrite:
            shutil.copy2(item, target)

    full_splits = destination / "splits" / "full"
    if full_splits.exists():
        for src_name, dst_name in (("train.txt", "train.txt"), ("test.txt", "val.txt")):
            src, dst = full_splits / src_name, destination / dst_name
            if src.exists() and (not dst.exists() or overwrite):
                shutil.copy2(src, dst)
