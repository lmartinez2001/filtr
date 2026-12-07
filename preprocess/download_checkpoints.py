from __future__ import annotations

import argparse
import hashlib
import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from tqdm import tqdm


LOGGER = logging.getLogger("download_checkpoints")

POINTBERT_DVAE_URL = "https://cloud.tsinghua.edu.cn/f/c76274f9afb34cdbb57e/?dl=1"
POINTBERT_TRANSFORMER_URL = "https://cloud.tsinghua.edu.cn/f/202b29805eea45d7be92/?dl=1"
POINTMAE_URL = "https://github.com/Pang-Yatian/Point-MAE/releases/download/main/pretrain.pth"
PCPMAE_URL = "https://drive.google.com/file/d/184PgZnPUIlxVB4Ipmw3UXMeGLimyiTr7/view?usp=drive_link"
POINTGPT_URL = "https://drive.google.com/file/d/1gTFI327kXVDFQ90JfYX0zIS4opM1EkqX/view?usp=drive_link"


@dataclass(frozen=True)
class CheckpointSpec:
    name: str
    backbone: str
    filename: str
    url: str
    transport: str  # "direct" or "gdrive"
    upstream_repo: str
    license: str
    sha256: Optional[str] = None


CHECKPOINT_SPECS = (
    CheckpointSpec(
        name="Point-BERT dVAE",
        backbone="pbert",
        filename="dvae.pth",
        url=POINTBERT_DVAE_URL,
        transport="direct",
        upstream_repo="https://github.com/lulutang0608/Point-BERT",
        license="MIT",
    ),
    CheckpointSpec(
        name="Point-BERT transformer",
        backbone="pbert",
        filename="Point-BERT.pth",
        url=POINTBERT_TRANSFORMER_URL,
        transport="direct",
        upstream_repo="https://github.com/lulutang0608/Point-BERT",
        license="MIT",
    ),
    CheckpointSpec(
        name="Point-MAE",
        backbone="pmae",
        filename="pointmae_pretrain.pth",
        url=POINTMAE_URL,
        transport="direct",
        upstream_repo="https://github.com/Pang-Yatian/Point-MAE",
        license="MIT",
    ),
    CheckpointSpec(
        name="PCP-MAE",
        backbone="pcpmae",
        filename="PCP-MAE-300.pth",
        url=PCPMAE_URL,
        transport="gdrive",
        upstream_repo="https://github.com/aHapBean/PCP-MAE",
        license="MIT",
    ),
    CheckpointSpec(
        name="PointGPT",
        backbone="pgpt",
        filename="pointgpt_pretrained.pth",
        url=POINTGPT_URL,
        transport="gdrive",
        upstream_repo="https://github.com/CGuangyan-BIT/PointGPT",
        license="MIT",
    ),
)

DIRECT_CHECKPOINTS = tuple(
    (spec.name, spec.url, spec.filename)
    for spec in CHECKPOINT_SPECS
    if spec.transport == "direct"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download or verify pretrained point-cloud backbone checkpoints."
    )
    parser.add_argument(
        "destination",
        type=Path,
        nargs="?",
        default=Path("ckpts"),
        help="Directory where checkpoints will be downloaded (default: ckpts).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing checkpoint files.",
    )
    parser.add_argument(
        "--skip-google-drive",
        action="store_true",
        help="Skip Google Drive checkpoints that require gdown.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print the expected checkpoint filename mapping and exit.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify downloaded checkpoints in destination and report SHA256 digests.",
    )
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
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
    missing = 0
    mismatched = 0
    for spec in CHECKPOINT_SPECS:
        path = destination / spec.filename
        if not path.exists():
            LOGGER.warning("MISSING  | %-24s | expected at %s", spec.name, path)
            missing += 1
            continue
        size_mb = path.stat().st_size / (1024 * 1024)
        digest = compute_sha256(path)
        if spec.sha256 is not None and digest != spec.sha256:
            LOGGER.error(
                "MISMATCH | %-24s | expected=%s got=%s",
                spec.name,
                spec.sha256,
                digest,
            )
            mismatched += 1
        else:
            LOGGER.info(
                "OK       | %-24s | %.1f MB | sha256=%s",
                spec.name,
                size_mb,
                digest,
            )
    if missing or mismatched:
        LOGGER.error(
            "Verification failed: %s missing, %s checksum mismatches.",
            missing,
            mismatched,
        )
        return 1
    LOGGER.info("All checkpoints verified successfully.")
    return 0


class DownloadProgressBar(tqdm):
    def update_to(self, block_num: int = 1, block_size: int = 1, total_size=None):
        if total_size is not None:
            self.total = total_size
        self.update(block_num * block_size - self.n)


def download_direct(name: str, url: str, output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        LOGGER.info("Skipping %s; file already exists: %s", name, output_path)
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading %s to %s", name, output_path)
    with DownloadProgressBar(
        unit="B",
        unit_scale=True,
        miniters=1,
        desc=output_path.name,
    ) as progress:
        urllib.request.urlretrieve(url, output_path, reporthook=progress.update_to)


def require_gdown():
    try:
        import gdown
    except ImportError as exc:
        raise ImportError(
            "gdown is required to download Google Drive checkpoints. "
            "Install it with `python3 -m pip install --user gdown`, "
            "or rerun with `--skip-google-drive`."
        ) from exc
    return gdown


def download_google_drive(destination: Path, overwrite: bool) -> None:
    gdown = require_gdown()
    for spec in CHECKPOINT_SPECS:
        if spec.transport != "gdrive":
            continue
        target_path = destination / spec.filename
        if target_path.exists() and not overwrite:
            LOGGER.info("Skipping %s; file already exists: %s", spec.name, target_path)
            continue
        LOGGER.info("Downloading %s to %s", spec.name, target_path)
        gdown.download(
            url=spec.url,
            output=str(target_path),
            quiet=False,
            fuzzy=True,
        )


def main() -> int:
    args = parse_args()
    configure_logging()

    if args.list:
        print_checkpoint_table()
        return 0

    destination = args.destination.expanduser().resolve()
    if args.verify:
        return verify_checkpoints(destination)

    destination.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading checkpoints into %s", destination)

    for name, url, filename in DIRECT_CHECKPOINTS:
        download_direct(
            name=name,
            url=url,
            output_path=destination / filename,
            overwrite=args.overwrite,
        )

    if args.skip_google_drive:
        LOGGER.info("Skipping Google Drive checkpoints")
    else:
        download_google_drive(destination=destination, overwrite=args.overwrite)

    LOGGER.info("Checkpoint download complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
