"""Download or verify pretrained 3D backbone checkpoints using the central backbone registry."""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import urllib.request
from pathlib import Path

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backbones import CHECKPOINT_SPECS

LOGGER = logging.getLogger("download_checkpoints")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download or verify pretrained backbone checkpoints.")
    parser.add_argument("destination", type=Path, nargs="?", default=Path("ckpts"), help="Target directory.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing checkpoint files.")
    parser.add_argument("--skip-google-drive", action="store_true", help="Skip Google Drive checkpoints.")
    parser.add_argument("--list", action="store_true", help="Print expected checkpoint mapping and exit.")
    parser.add_argument("--verify", action="store_true", help="Verify downloaded checkpoints and print SHA256.")
    return parser.parse_args()


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def print_checkpoint_table() -> None:
    header = f"{'Backbone':<10} {'Filename':<26} {'Transport':<10} {'License':<8} Upstream"
    print(header)
    print("-" * len(header))
    for spec in CHECKPOINT_SPECS:
        print(
            f"{spec.backbone:<10} {spec.filename:<26} {spec.transport:<10} "
            f"{spec.license:<8} {spec.upstream_repo}"
        )


def verify_checkpoints(destination: Path) -> int:
    missing, mismatched = 0, 0
    for spec in CHECKPOINT_SPECS:
        path = destination / spec.filename
        if not path.exists():
            LOGGER.warning("MISSING  | %-24s | expected at %s", spec.name, path)
            missing += 1
            continue
        digest = compute_sha256(path)
        size_mb = path.stat().st_size / (1024 * 1024)
        if spec.sha256 is not None and digest != spec.sha256:
            LOGGER.error("MISMATCH | %-24s | expected=%s got=%s", spec.name, spec.sha256, digest)
            mismatched += 1
        else:
            LOGGER.info("OK       | %-24s | %.1f MB | sha256=%s", spec.name, size_mb, digest)

    if missing or mismatched:
        LOGGER.error("Verification failed: %s missing, %s mismatches.", missing, mismatched)
        return 1
    LOGGER.info("All checkpoints verified.")
    return 0


class _ProgressBar(tqdm):
    def update_to(self, block_num: int = 1, block_size: int = 1, total_size=None):
        if total_size is not None:
            self.total = total_size
        self.update(block_num * block_size - self.n)


def _download_direct(name: str, url: str, output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        LOGGER.info("Skipping %s (already exists): %s", name, output_path)
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading %s -> %s", name, output_path)
    with _ProgressBar(unit="B", unit_scale=True, miniters=1, desc=output_path.name) as bar:
        urllib.request.urlretrieve(url, output_path, reporthook=bar.update_to)


def _download_gdrive(destination: Path, overwrite: bool) -> None:
    try:
        import gdown
    except ImportError as exc:
        raise ImportError(
            "gdown is required for Google Drive checkpoints (`pip install gdown`) or pass --skip-google-drive."
        ) from exc

    for spec in CHECKPOINT_SPECS:
        if spec.transport != "gdrive":
            continue
        target = destination / spec.filename
        if target.exists() and not overwrite:
            LOGGER.info("Skipping %s (already exists): %s", spec.name, target)
            continue
        LOGGER.info("Downloading %s -> %s", spec.name, target)
        gdown.download(url=spec.url, output=str(target), quiet=False, fuzzy=True)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = parse_args()

    if args.list:
        print_checkpoint_table()
        return 0

    destination = args.destination.expanduser().resolve()
    if args.verify:
        return verify_checkpoints(destination)

    destination.mkdir(parents=True, exist_ok=True)
    for spec in CHECKPOINT_SPECS:
        if spec.transport == "direct":
            _download_direct(spec.name, spec.url, destination / spec.filename, args.overwrite)

    if not args.skip_google_drive:
        _download_gdrive(destination, args.overwrite)

    LOGGER.info("Checkpoint download complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
