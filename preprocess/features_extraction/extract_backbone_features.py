"""Unified pure-PyTorch CLI for extracting standardized patch/block features from pretrained 3D backbones."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backbones import BACKBONE_SPECS, get_backbone_spec
from backbones.encoders import load_backbone_extractor
from topology.point_cloud import (
    normalize_point_cloud,
    subsample_point_cloud,
    validate_point_cloud,
)

LOGGER = logging.getLogger("extract_backbone_features")


def resolve_output_subdir(output_dir: Path, backbone: str, out_points: int, in_points: int) -> Path:
    return output_dir / backbone / f"out_{out_points}" / f"in_{in_points}"


def load_normalized_pcd(sample_path: Path, n_points: int, seed: int = 0) -> torch.Tensor:
    """Load, normalize, and deterministically subsample a ``.npy`` point cloud to ``(n_points, 3)``."""
    pcd = validate_point_cloud(np.load(sample_path), sample_name=sample_path.stem)
    if len(pcd) < n_points:
        raise ValueError(f"{sample_path.name} has {len(pcd)} points, fewer than required {n_points}.")
    pcd = normalize_point_cloud(pcd)
    pcd = subsample_point_cloud(pcd, num_points=n_points, sample_id=sample_path.stem, seed=seed)
    return torch.from_numpy(np.ascontiguousarray(pcd)).float()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract standardized backbone features for FILTR.")
    parser.add_argument("--backbone", choices=tuple(BACKBONE_SPECS.keys()), required=True, help="Backbone key.")
    parser.add_argument("--model_ckpt", type=Path, default=None, help="Override backbone checkpoint path.")
    parser.add_argument("--dvae_ckpt", type=Path, default=None, help="Optional Point-BERT dVAE checkpoint.")
    parser.add_argument("--pcd_dir", type=Path, required=True, help="Directory of .npy point clouds.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Base output directory.")
    parser.add_argument("--in_points", type=int, default=1024, help="Input points sampled per cloud.")
    parser.add_argument("--out_points", type=int, default=2048, help="Effective resolution for patch count (G = out_points // group_size).")
    parser.add_argument("--seed", type=int, default=0, help="Base seed for deterministic subsampling.")
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16"),
        default="float32",
        help="Floating-point storage precision for saved .npz feature arrays (default: float32).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device (default: cuda if available, else cpu).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing .npz files.")
    parser.add_argument("--dry_run", action="store_true", help="Validate inputs without loading weights.")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = parse_arguments()
    spec = get_backbone_spec(args.backbone)

    if args.in_points < 1 or args.out_points < spec.group_size:
        raise ValueError(f"in_points must be >= 1 and out_points >= {spec.group_size}.")
    if not args.pcd_dir.is_dir():
        raise NotADirectoryError(f"Point cloud directory not found: {args.pcd_dir}")

    sample_paths = sorted(args.pcd_dir.glob("*.npy"))
    out_subdir = resolve_output_subdir(args.output_dir, spec.key, args.out_points, args.in_points)
    ckpt_path = args.model_ckpt or Path(spec.default_ckpt)
    num_groups = args.out_points // spec.group_size

    LOGGER.info(
        "Backbone=%s (%s) | samples=%s | groups=%sx%s | output=%s",
        spec.key,
        spec.display_name,
        len(sample_paths),
        num_groups,
        spec.group_size,
        out_subdir,
    )

    if args.dry_run:
        if sample_paths:
            sample = load_normalized_pcd(sample_paths[0], args.in_points, seed=args.seed)
            LOGGER.info("[DRY RUN] Verified %s shape=%s (ckpt=%s)", sample_paths[0].name, tuple(sample.shape), ckpt_path)
        else:
            LOGGER.warning("[DRY RUN] No .npy files found in %s", args.pcd_dir)
        return 0

    extractor = load_backbone_extractor(
        backbone_key=spec.key,
        checkpoint_path=ckpt_path,
        num_groups=num_groups,
        group_size=spec.group_size,
        device=args.device,
        dvae_ckpt=args.dvae_ckpt,
    )
    device = torch.device(args.device)
    out_subdir.mkdir(parents=True, exist_ok=True)

    failed: List[Tuple[str, str]] = []
    for sample_path in tqdm(sample_paths, desc=f"Extracting {spec.display_name}"):
        out_path = out_subdir / f"{sample_path.stem}.npz"
        if out_path.exists() and not args.overwrite:
            continue
        try:
            pcd = load_normalized_pcd(sample_path, args.in_points, seed=args.seed).unsqueeze(0).to(device)
            payload = extractor.extract(pcd)
            if args.dtype == "float16":
                payload = {
                    k: (v.astype(np.float16) if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.floating) else v)
                    for k, v in payload.items()
                }
            payload["sample_name"] = sample_path.stem
            np.savez(out_path, **payload)
        except Exception as exc:
            failed.append((str(sample_path), str(exc)))

    if failed:
        LOGGER.error("Extraction finished with %s failures:", len(failed))
        for path, err in failed[:10]:
            LOGGER.error("  - %s: %s", path, err)
        return 1

    LOGGER.info("Feature extraction completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
