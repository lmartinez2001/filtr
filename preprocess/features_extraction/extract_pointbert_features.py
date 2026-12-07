from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from easydict import EasyDict as edict
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.utils import pc_norm, subsample_point_cloud


def _find_pointbert_root() -> Path:
    """Locate the vendored PointBERT checkout without modifying the submodule."""
    candidate = REPO_ROOT / "third_party" / "pointbert"
    if (candidate / "models" / "Point_BERT.py").exists():
        return candidate
    raise FileNotFoundError(
        "Could not locate the PointBERT submodule under third_party/pointbert. "
        "Run `git submodule update --init --recursive third_party/pointbert`."
    )


def _import_pointbert():
    pointbert_root = _find_pointbert_root()
    if str(pointbert_root) not in sys.path:
        sys.path.insert(0, str(pointbert_root))
    from models.Point_BERT import Point_BERT
    from utils.config import cfg_from_yaml_file

    return pointbert_root, Point_BERT, cfg_from_yaml_file


def resolve_model_config_path(model_config: str, pointbert_root: Optional[Path] = None) -> Path:
    config_path = Path(model_config).expanduser()
    if config_path.is_absolute():
        return config_path

    cwd_config = Path.cwd() / config_path
    if cwd_config.exists():
        return cwd_config.resolve()

    if pointbert_root is not None:
        pointbert_config = pointbert_root / config_path
        if pointbert_config.exists():
            return pointbert_config.resolve()

    return cwd_config.resolve()


def load_pointbert_config(model_config: str):
    """Load PointBERT config while resolving upstream _base_ paths correctly."""
    pointbert_root, _, cfg_from_yaml_file = _import_pointbert()
    config_path = resolve_model_config_path(model_config, pointbert_root=pointbert_root)
    original_cwd = Path.cwd()
    try:
        os.chdir(pointbert_root)
        return cfg_from_yaml_file(str(config_path))
    finally:
        os.chdir(original_cwd)


class PointBERTFeatureExtractor:
    def __init__(self, config, pretrained_path: str, device: str = "cuda"):
        _, Point_BERT, _ = _import_pointbert()
        self.config = config
        self.device = torch.device(device)
        self.model = Point_BERT(config).to(self.device)
        self.load_pretrained_weights(pretrained_path)
        self.model.eval()
        self.n_transformer_layers = len(self.model.transformer_q.blocks.blocks)

    def load_pretrained_weights(self, checkpoint_path: str):
        print(f"Loading pretrained weights from {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=self.device)

        if "base_model" in ckpt:
            state_dict = ckpt["base_model"]
        elif "model" in ckpt:
            state_dict = ckpt["model"]
        else:
            state_dict = ckpt

        cleaned_state_dict = {
            (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
        }

        missing_keys, unexpected_keys = self.model.load_state_dict(
            cleaned_state_dict, strict=False
        )
        if missing_keys:
            print(f"Missing keys: {missing_keys}")
        if unexpected_keys:
            print(f"Unexpected keys: {unexpected_keys}")

        print("Pretrained weights loaded successfully")

    @torch.no_grad()
    def extract_features(self, pts: torch.Tensor, return_all_layers: bool = False):
        self.model.eval()
        pts = pts.to(self.device)

        transformer = self.model.transformer_q
        neighborhood, center = self.model.group_divider(pts)
        group_input_tokens = transformer.encoder(neighborhood)
        encoder_features = group_input_tokens.clone()

        group_input_tokens = transformer.reduce_dim(group_input_tokens)
        reduced_features = group_input_tokens.clone()

        batch_size = group_input_tokens.size(0)
        cls_tokens = transformer.cls_token.expand(batch_size, -1, -1)
        cls_pos = transformer.cls_pos.expand(batch_size, -1, -1)

        pos = transformer.pos_embed(center)
        x = torch.cat((cls_tokens, group_input_tokens), dim=1)
        pos = torch.cat((cls_pos, pos), dim=1)

        layer_features = []
        if return_all_layers:
            for block in transformer.blocks.blocks:
                x = block(x + pos)
                layer_features.append(x.clone())
        else:
            x = transformer.blocks(x, pos)

        x = transformer.norm(x)
        transformer_features = x.clone()

        cls_token = x[:, 0]
        patch_tokens = x[:, 1:]
        cls_pos = pos[:, 0, :]
        patch_pos = pos[:, 1:, :]
        concat_features = torch.cat([cls_token, patch_tokens.max(1)[0]], dim=-1)

        features = {
            "encoder_features": encoder_features,
            "reduced_features": reduced_features,
            "transformer_features": transformer_features,
            "cls_token": cls_token,
            "patch_tokens": patch_tokens,
            "final_features": concat_features,
            "cls_pos_embeddings": cls_pos,
            "patch_pos_embeddings": patch_pos,
            "group_centers": center,
        }

        if return_all_layers:
            for i, layer_feature in enumerate(layer_features):
                features[f"layer_features_{i}"] = layer_feature

        return edict(features)

    @torch.no_grad()
    def extract_cls_features_only(self, pts: torch.Tensor):
        features = self.extract_features(pts, return_all_layers=False)
        return features.cls_token


def load_pcd(
    sample_path: str,
    n_points: int,
    seed: int = 0,
    rng: Optional[np.random.Generator] = None,
) -> torch.Tensor:
    pcd = np.load(sample_path)
    if not isinstance(pcd, np.ndarray):
        raise ValueError(f"Loaded object is not a numpy array: {type(pcd)!r}")
    if pcd.ndim != 2 or pcd.shape[1] != 3:
        raise ValueError(f"Expected point cloud array of shape [N, 3], got {pcd.shape}")
    if len(pcd) < n_points:
        raise ValueError(
            f"Not enough points to sample {n_points} points. Available: {len(pcd)}"
        )
    pcd = pc_norm(pcd)
    sample_id = Path(sample_path).stem
    pcd = subsample_point_cloud(
        pcd,
        num_points=n_points,
        sample_id=sample_id,
        seed=seed,
        rng=rng,
    )
    return torch.from_numpy(pcd).float()


def parse_arguments():
    import argparse

    default_cfg = REPO_ROOT / "third_party" / "pointbert" / "cfgs" / "Mixup_models" / "Point-BERT.yaml"
    parser = argparse.ArgumentParser(description="Extract Point-BERT features")
    parser.add_argument(
        "--model_config",
        type=str,
        default=str(default_cfg),
        help="Path to the configuration file",
    )
    parser.add_argument(
        "--model_ckpt",
        type=str,
        default="ckpts/Point-BERT.pth",
        help="Path to the model checkpoint",
    )
    parser.add_argument(
        "--dvae_ckpt",
        type=str,
        required=True,
        help="Path to the dVAE checkpoint used to initialize Point-BERT",
    )
    parser.add_argument(
        "--pcd_dir",
        type=str,
        required=True,
        help="Point cloud directory (Only processes .npy files)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory",
    )
    parser.add_argument(
        "--in_points",
        type=int,
        default=1024,
        help="Input points for feature extraction",
    )
    parser.add_argument(
        "--out_points",
        type=int,
        default=2048,
        help="Output resolution used to determine num_group = out_points // group_size",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used for deterministic per-sample point sampling",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate inputs and point-cloud loading without loading GPU weights.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    pcd_dir = Path(args.pcd_dir)
    output_dir = Path(args.output_dir)
    out_subdir = output_dir / f"out_{args.out_points}" / f"in_{args.in_points}"

    all_samples = sorted(s for s in os.listdir(pcd_dir) if s.endswith(".npy"))
    all_sample_paths = [str(pcd_dir / s) for s in all_samples]

    if args.dry_run:
        print(f"[DRY RUN] Found {len(all_sample_paths)} .npy point clouds in {pcd_dir}")
        print(f"[DRY RUN] Target output directory: {out_subdir}")
        if all_sample_paths:
            sample = load_pcd(all_sample_paths[0], args.in_points, seed=args.seed)
            print(f"[DRY RUN] Verified first sample shape={tuple(sample.shape)}")
        raise SystemExit(0)

    config = load_pointbert_config(args.model_config)
    config.model.dvae_config.ckpt = args.dvae_ckpt
    output_resolution = args.out_points
    config.model.dvae_config.num_group = (
        output_resolution // config.model.dvae_config.group_size
    )

    feature_extractor = PointBERTFeatureExtractor(config.model, args.model_ckpt)
    out_subdir.mkdir(parents=True, exist_ok=True)
    n_layers = feature_extractor.n_transformer_layers
    failed_samples = []

    for sample_path in tqdm(all_sample_paths, desc="Extracting features"):
        sample_name = Path(sample_path).stem
        try:
            pcd = load_pcd(sample_path, args.in_points, seed=args.seed)
            features = feature_extractor.extract_features(
                pcd.unsqueeze(0), return_all_layers=True
            )

            layer_features = {
                f"layer_features_{i}": features[f"layer_features_{i}"]
                .squeeze(0)
                .cpu()
                .numpy()
                for i in range(n_layers)
            }

            res = {
                "final_features": features.final_features.squeeze(0).cpu().numpy(),
                "cls_token": features.cls_token.squeeze(0).cpu().numpy(),
                "patch_tokens": features.patch_tokens.squeeze(0).cpu().numpy(),
                "sample_name": sample_name,
                "patch_pos_embeddings": features.patch_pos_embeddings.squeeze(0)
                .cpu()
                .numpy(),
                "cls_pos_embeddings": features.cls_pos_embeddings.squeeze(0)
                .cpu()
                .numpy(),
                "group_centers": features.group_centers.squeeze(0).cpu().numpy(),
            }

            np.savez(out_subdir / f"{sample_name}.npz", **res, **layer_features)
        except Exception as exc:
            failed_samples.append((sample_path, str(exc)))

    if failed_samples:
        print("==> Feature extraction completed with failures:")
        for sample_path, error in failed_samples:
            print(f"  - {sample_path}: {error}")
    else:
        print("==> Feature extraction completed successfully with no failures")
