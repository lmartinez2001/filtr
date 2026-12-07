"""Unified feature extraction CLI for pretrained 3D point-cloud backbones.

Standardizes output directory layout and `.npz` feature keys across all
backbones supported by ``datasets.donut.Donut``:
  - ``pbert``  (Point-BERT)
  - ``pmae``   (Point-MAE)
  - ``pcpmae`` (PCP-MAE)
  - ``pgpt``   (PointGPT)
  - ``p2vec``  (point2vec)

Standardized output path:
    <output_dir>/<backbone>/out_<out_points>/in_<in_points>/<sample_name>.npz

Standardized keys written to every `.npz`:
    - ``patch_tokens``         : [G, C] final normalized patch tokens
    - ``patch_pos_embeddings`` : [G, C] patch positional embeddings
    - ``group_centers``        : [G, 3] 3D patch centroids
    - ``layer_features_0..L-1``: [G (+1 for pbert), C] per-block outputs
    - ``sample_name``          : str
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.utils import pc_norm, subsample_point_cloud
from util.logging_utils import configure_logging

LOGGER = logging.getLogger("extract_backbone_features")


@dataclass(frozen=True)
class BackboneSpec:
    key: str
    display_name: str
    submodule_dir: str
    default_ckpt: str
    default_config: Optional[str]
    has_cls_token: bool
    n_blocks: int = 12


BACKBONE_SPECS: Dict[str, BackboneSpec] = {
    "pbert": BackboneSpec(
        key="pbert",
        display_name="Point-BERT",
        submodule_dir="third_party/pointbert",
        default_ckpt="ckpts/Point-BERT.pth",
        default_config="third_party/pointbert/cfgs/Mixup_models/Point-BERT.yaml",
        has_cls_token=True,
    ),
    "pmae": BackboneSpec(
        key="pmae",
        display_name="Point-MAE",
        submodule_dir="third_party/pointmae",
        default_ckpt="ckpts/pointmae_pretrain.pth",
        default_config="third_party/pointmae/cfgs/pretrain.yaml",
        has_cls_token=False,
    ),
    "pcpmae": BackboneSpec(
        key="pcpmae",
        display_name="PCP-MAE",
        submodule_dir="third_party/pcpmae",
        default_ckpt="ckpts/PCP-MAE-300.pth",
        default_config="third_party/pcpmae/cfgs/pretrain.yaml",
        has_cls_token=False,
    ),
    "pgpt": BackboneSpec(
        key="pgpt",
        display_name="PointGPT",
        submodule_dir="third_party/pointgpt",
        default_ckpt="ckpts/pointgpt_pretrained.pth",
        default_config="third_party/pointgpt/cfgs/PointGPT-S/pretrain.yaml",
        has_cls_token=False,
    ),
    "p2vec": BackboneSpec(
        key="p2vec",
        display_name="point2vec",
        submodule_dir="third_party/point2vec",
        default_ckpt="ckpts/point2vec_pretrained.pth",
        default_config=None,
        has_cls_token=False,
    ),
}


def resolve_output_subdir(
    output_dir: Path, backbone: str, out_points: int, in_points: int
) -> Path:
    return output_dir / backbone / f"out_{out_points}" / f"in_{in_points}"


def load_normalized_pcd(
    sample_path: Path, n_points: int, seed: int = 0
) -> torch.Tensor:
    pcd = np.load(sample_path)
    if not isinstance(pcd, np.ndarray) or pcd.ndim != 2 or pcd.shape[1] != 3:
        raise ValueError(f"Expected point cloud array of shape [N, 3], got {getattr(pcd, 'shape', type(pcd))}")
    if len(pcd) < n_points:
        raise ValueError(
            f"Point cloud {sample_path.name} has {len(pcd)} points, fewer than required {n_points}."
        )
    pcd = pc_norm(pcd)
    pcd = subsample_point_cloud(
        pcd,
        num_points=n_points,
        sample_id=sample_path.stem,
        seed=seed,
    )
    return torch.from_numpy(pcd).float()


def _load_clean_state_dict(checkpoint_path: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict):
        for key in ("base_model", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    return {
        (k[7:] if k.startswith("module.") else k): v for k, v in ckpt.items()
    }


def _ensure_submodule(spec: BackboneSpec) -> Path:
    submodule_root = REPO_ROOT / spec.submodule_dir
    if not submodule_root.exists() or not any(submodule_root.iterdir()):
        raise FileNotFoundError(
            f"Submodule for {spec.display_name} is not initialized at {submodule_root}. "
            f"Run `git submodule update --init --recursive {spec.submodule_dir}`."
        )
    return submodule_root


def _load_upstream_yaml(submodule_root: Path, config_path: Path):
    if str(submodule_root) not in sys.path:
        sys.path.insert(0, str(submodule_root))
    from utils.config import cfg_from_yaml_file

    original_cwd = Path.cwd()
    try:
        os.chdir(submodule_root)
        return cfg_from_yaml_file(str(config_path.resolve()))
    finally:
        os.chdir(original_cwd)


class _MAEStyleExtractor:
    """Feature extractor for MAE-family submodules (Point-MAE, PCP-MAE, PointGPT)."""

    def __init__(
        self,
        spec: BackboneSpec,
        config_path: Path,
        ckpt_path: Path,
        out_points: int,
        device: torch.device,
    ):
        self.spec = spec
        self.device = device
        submodule_root = _ensure_submodule(spec)
        cfg = _load_upstream_yaml(submodule_root, config_path)
        model_cfg = cfg.model

        if hasattr(model_cfg, "group_size") and hasattr(model_cfg, "num_group"):
            model_cfg.num_group = out_points // model_cfg.group_size

        if spec.key == "pmae":
            from models.Point_MAE import Point_MAE

            self.model = Point_MAE(model_cfg).to(device)
            self.encoder_attr = "MAE_encoder"
        elif spec.key == "pcpmae":
            from models.PCP_MAE import PCP_MAE

            self.model = PCP_MAE(model_cfg).to(device)
            self.encoder_attr = "MAE_encoder"
        elif spec.key == "pgpt":
            from models.PointGPT import PointGPT

            self.model = PointGPT(model_cfg).to(device)
            self.encoder_attr = "GPT_Transformer"
        else:
            raise ValueError(f"Unsupported MAE-style backbone: {spec.key}")

        state_dict = _load_clean_state_dict(ckpt_path, device=device)
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing:
            LOGGER.warning("[%s] Missing keys: %s", spec.display_name, len(missing))
        if unexpected:
            LOGGER.warning("[%s] Unexpected keys: %s", spec.display_name, len(unexpected))
        self.model.eval()

    @torch.no_grad()
    def extract(self, pts: torch.Tensor) -> Dict[str, np.ndarray]:
        pts = pts.to(self.device)
        neighborhood, center = self.model.group_divider(pts)
        enc = getattr(self.model, self.encoder_attr)

        if hasattr(enc, "encoder"):
            x = enc.encoder(neighborhood)
        else:
            x = self.model.encoder(neighborhood)

        pos = enc.pos_embed(center)
        layer_features = []
        blocks = enc.blocks.blocks if hasattr(enc.blocks, "blocks") else enc.blocks
        for block in blocks:
            x = block(x + pos)
            layer_features.append(x.clone())

        if hasattr(enc, "norm"):
            x = enc.norm(x)

        out: Dict[str, np.ndarray] = {
            "patch_tokens": x.squeeze(0).cpu().numpy(),
            "patch_pos_embeddings": pos.squeeze(0).cpu().numpy(),
            "group_centers": center.squeeze(0).cpu().numpy(),
        }
        for i, feat in enumerate(layer_features):
            out[f"layer_features_{i}"] = feat.squeeze(0).cpu().numpy()
        return out


class _Point2VecExtractor:
    """Feature extractor for the vendored point2vec submodule."""

    def __init__(self, spec: BackboneSpec, ckpt_path: Path, device: torch.device):
        self.spec = spec
        self.device = device
        submodule_root = _ensure_submodule(spec)
        if str(submodule_root) not in sys.path:
            sys.path.insert(0, str(submodule_root))

        from point2vec.models.point2vec import Point2Vec

        self.model = Point2Vec.load_from_checkpoint(str(ckpt_path), map_location=device)
        self.model.to(device)
        self.model.eval()

    @torch.no_grad()
    def extract(self, pts: torch.Tensor) -> Dict[str, np.ndarray]:
        pts = pts.to(self.device)
        tokens, centers = self.model.tokenizer(pts)
        pos = self.model.positional_encoding(centers)
        x = tokens
        layer_features = []
        for layer in self.model.student.layers:
            x = layer(x + pos)
            layer_features.append(x.clone())
        if hasattr(self.model.student, "norm") and self.model.student.norm is not None:
            x = self.model.student.norm(x)

        out: Dict[str, np.ndarray] = {
            "patch_tokens": x.squeeze(0).cpu().numpy(),
            "patch_pos_embeddings": pos.squeeze(0).cpu().numpy(),
            "group_centers": centers.squeeze(0).cpu().numpy(),
        }
        for i, feat in enumerate(layer_features):
            out[f"layer_features_{i}"] = feat.squeeze(0).cpu().numpy()
        return out


def build_extractor(args: argparse.Namespace):
    spec = BACKBONE_SPECS[args.backbone]
    device = torch.device(args.device)
    ckpt_path = Path(args.model_ckpt or spec.default_ckpt)

    if spec.key == "pbert":
        from preprocess.features_extraction.extract_pointbert_features import (
            PointBERTFeatureExtractor,
            load_pointbert_config,
        )

        if not args.dvae_ckpt:
            raise ValueError("--dvae_ckpt is required when --backbone pbert.")
        cfg = load_pointbert_config(args.model_config or spec.default_config)
        cfg.model.dvae_config.ckpt = args.dvae_ckpt
        cfg.model.dvae_config.num_group = args.out_points // cfg.model.dvae_config.group_size
        extractor = PointBERTFeatureExtractor(cfg.model, str(ckpt_path), device=args.device)

        def _extract_pbert(pts: torch.Tensor) -> Dict[str, np.ndarray]:
            feats = extractor.extract_features(pts, return_all_layers=True)
            out = {
                "final_features": feats.final_features.squeeze(0).cpu().numpy(),
                "cls_token": feats.cls_token.squeeze(0).cpu().numpy(),
                "patch_tokens": feats.patch_tokens.squeeze(0).cpu().numpy(),
                "patch_pos_embeddings": feats.patch_pos_embeddings.squeeze(0).cpu().numpy(),
                "cls_pos_embeddings": feats.cls_pos_embeddings.squeeze(0).cpu().numpy(),
                "group_centers": feats.group_centers.squeeze(0).cpu().numpy(),
            }
            for i in range(extractor.n_transformer_layers):
                out[f"layer_features_{i}"] = feats[f"layer_features_{i}"].squeeze(0).cpu().numpy()
            return out

        return _extract_pbert

    if spec.key == "p2vec":
        extractor = _Point2VecExtractor(spec=spec, ckpt_path=ckpt_path, device=device)
        return extractor.extract

    config_path = Path(args.model_config or spec.default_config)
    extractor = _MAEStyleExtractor(
        spec=spec,
        config_path=config_path,
        ckpt_path=ckpt_path,
        out_points=args.out_points,
        device=device,
    )
    return extractor.extract


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract standardized patch/block features for FILTR backbones."
    )
    parser.add_argument(
        "--backbone",
        choices=tuple(BACKBONE_SPECS.keys()),
        required=True,
        help="Pretrained backbone key matching datasets.donut.Donut.",
    )
    parser.add_argument(
        "--model_ckpt",
        type=str,
        default=None,
        help="Path to pretrained backbone checkpoint (defaults to backbone spec under ckpts/).",
    )
    parser.add_argument(
        "--model_config",
        type=str,
        default=None,
        help="Optional upstream model YAML config path.",
    )
    parser.add_argument(
        "--dvae_ckpt",
        type=str,
        default=None,
        help="Path to Point-BERT dVAE checkpoint (required only for --backbone pbert).",
    )
    parser.add_argument(
        "--pcd_dir",
        type=Path,
        required=True,
        help="Directory containing input .npy point clouds.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Base output directory (features written to <output_dir>/<backbone>/out_<out>/in_<in>).",
    )
    parser.add_argument(
        "--in_points",
        type=int,
        default=1024,
        help="Number of points sampled per input cloud (paper default: 1024).",
    )
    parser.add_argument(
        "--out_points",
        type=int,
        default=2048,
        help="Effective resolution for patch count (num_group = out_points // group_size).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base seed for deterministic per-sample point cloud subsampling.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device for extraction (default: cuda).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute features even if output .npz already exists.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate arguments, sample loading, and output layout without loading model weights.",
    )
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_arguments()
    spec = BACKBONE_SPECS[args.backbone]

    if not args.pcd_dir.exists():
        raise FileNotFoundError(f"Point cloud directory not found: {args.pcd_dir}")

    sample_paths = sorted(args.pcd_dir.glob("*.npy"))
    out_subdir = resolve_output_subdir(
        args.output_dir, args.backbone, args.out_points, args.in_points
    )
    LOGGER.info(
        "Backbone=%s (%s) | samples=%s | output=%s",
        spec.key,
        spec.display_name,
        len(sample_paths),
        out_subdir,
    )

    if args.dry_run:
        if sample_paths:
            sample = load_normalized_pcd(sample_paths[0], args.in_points, seed=args.seed)
            LOGGER.info(
                "[DRY RUN] Verified sample %s with shape %s (expected ckpt=%s)",
                sample_paths[0].name,
                tuple(sample.shape),
                args.model_ckpt or spec.default_ckpt,
            )
        else:
            LOGGER.warning("[DRY RUN] No .npy files found in %s", args.pcd_dir)
        return 0

    extract_fn = build_extractor(args)
    out_subdir.mkdir(parents=True, exist_ok=True)

    failed: list[Tuple[str, str]] = []
    for sample_path in tqdm(sample_paths, desc=f"Extracting {spec.display_name}"):
        sample_name = sample_path.stem
        out_path = out_subdir / f"{sample_name}.npz"
        if out_path.exists() and not args.overwrite:
            continue
        try:
            pcd = load_normalized_pcd(sample_path, args.in_points, seed=args.seed)
            payload = extract_fn(pcd.unsqueeze(0))
            payload["sample_name"] = sample_name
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
