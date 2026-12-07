"""Backbone-specific feature extractor adapters producing standardized FILTR `.npz` keys."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import torch

from backbones import BackboneSpec

LOGGER = logging.getLogger("backbone_extractors")
REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_clean_state_dict(checkpoint_path: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict):
        for key in ("base_model", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    return {(k[7:] if k.startswith("module.") else k): v for k, v in ckpt.items()}


def _ensure_submodule(spec: BackboneSpec) -> Path:
    root = REPO_ROOT / spec.submodule_dir
    if not root.exists() or not any(root.iterdir()):
        raise FileNotFoundError(
            f"Submodule for {spec.display_name} is not initialized at {root}. "
            f"Run `git submodule update --init --recursive {spec.submodule_dir}`."
        )
    return root


def _load_upstream_yaml(submodule_root: Path, config_path: Path):
    if not config_path.exists():
        raise FileNotFoundError(f"Backbone config not found: {config_path}")
    if str(submodule_root) not in sys.path:
        sys.path.insert(0, str(submodule_root))
    from utils.config import cfg_from_yaml_file

    original_cwd = Path.cwd()
    try:
        os.chdir(submodule_root)
        return cfg_from_yaml_file(str(config_path.resolve()))
    finally:
        os.chdir(original_cwd)


class PointBERTExtractor:
    """Extract CLS, patch, positional, and per-block features from Point-BERT."""

    def __init__(
        self,
        spec: BackboneSpec,
        config_path: Path,
        ckpt_path: Path,
        dvae_ckpt: Path,
        out_points: int,
        device: torch.device,
    ):
        self.device = device
        submodule_root = _ensure_submodule(spec)
        cfg = _load_upstream_yaml(submodule_root, config_path)
        cfg.model.dvae_config.ckpt = str(dvae_ckpt)
        cfg.model.dvae_config.num_group = out_points // cfg.model.dvae_config.group_size

        from models.Point_BERT import Point_BERT

        self.model = Point_BERT(cfg.model).to(device)
        missing, unexpected = self.model.load_state_dict(
            _load_clean_state_dict(ckpt_path, device), strict=False
        )
        if missing or unexpected:
            LOGGER.warning("[Point-BERT] missing=%s unexpected=%s", len(missing), len(unexpected))
        self.model.eval()

    @torch.no_grad()
    def __call__(self, pts: torch.Tensor) -> Dict[str, np.ndarray]:
        pts = pts.to(self.device)
        transformer = self.model.transformer_q
        neighborhood, center = self.model.group_divider(pts)
        tokens = transformer.reduce_dim(transformer.encoder(neighborhood))

        bs = tokens.size(0)
        x = torch.cat((transformer.cls_token.expand(bs, -1, -1), tokens), dim=1)
        pos = torch.cat((transformer.cls_pos.expand(bs, -1, -1), transformer.pos_embed(center)), dim=1)

        layer_features = []
        for block in transformer.blocks.blocks:
            x = block(x + pos)
            layer_features.append(x.clone())
        x = transformer.norm(x)

        cls_token, patch_tokens = x[:, 0], x[:, 1:]
        out: Dict[str, np.ndarray] = {
            "final_features": torch.cat([cls_token, patch_tokens.max(1)[0]], dim=-1).squeeze(0).cpu().numpy(),
            "cls_token": cls_token.squeeze(0).cpu().numpy(),
            "patch_tokens": patch_tokens.squeeze(0).cpu().numpy(),
            "cls_pos_embeddings": pos[:, 0, :].squeeze(0).cpu().numpy(),
            "patch_pos_embeddings": pos[:, 1:, :].squeeze(0).cpu().numpy(),
            "group_centers": center.squeeze(0).cpu().numpy(),
        }
        for i, feat in enumerate(layer_features):
            out[f"layer_features_{i}"] = feat.squeeze(0).cpu().numpy()
        return out


class MAEStyleExtractor:
    """Extract patch, positional, and per-block features from Point-MAE, PCP-MAE, or PointGPT."""

    def __init__(
        self,
        spec: BackboneSpec,
        config_path: Path,
        ckpt_path: Path,
        out_points: int,
        device: torch.device,
    ):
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

        missing, unexpected = self.model.load_state_dict(
            _load_clean_state_dict(ckpt_path, device), strict=False
        )
        if missing or unexpected:
            LOGGER.warning("[%s] missing=%s unexpected=%s", spec.display_name, len(missing), len(unexpected))
        self.model.eval()

    @torch.no_grad()
    def __call__(self, pts: torch.Tensor) -> Dict[str, np.ndarray]:
        pts = pts.to(self.device)
        neighborhood, center = self.model.group_divider(pts)
        enc = getattr(self.model, self.encoder_attr)
        x = enc.encoder(neighborhood) if hasattr(enc, "encoder") else self.model.encoder(neighborhood)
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


class Point2VecExtractor:
    """Extract patch, positional, and per-block features from point2vec."""

    def __init__(self, spec: BackboneSpec, ckpt_path: Path, device: torch.device):
        self.device = device
        submodule_root = _ensure_submodule(spec)
        if str(submodule_root) not in sys.path:
            sys.path.insert(0, str(submodule_root))

        from point2vec.models.point2vec import Point2Vec

        self.model = Point2Vec.load_from_checkpoint(str(ckpt_path), map_location=device).to(device)
        self.model.eval()

    @torch.no_grad()
    def __call__(self, pts: torch.Tensor) -> Dict[str, np.ndarray]:
        pts = pts.to(self.device)
        x, centers = self.model.tokenizer(pts)
        pos = self.model.positional_encoding(centers)

        layer_features = []
        for layer in self.model.student.layers:
            x = layer(x + pos)
            layer_features.append(x.clone())
        if getattr(self.model.student, "norm", None) is not None:
            x = self.model.student.norm(x)

        out: Dict[str, np.ndarray] = {
            "patch_tokens": x.squeeze(0).cpu().numpy(),
            "patch_pos_embeddings": pos.squeeze(0).cpu().numpy(),
            "group_centers": centers.squeeze(0).cpu().numpy(),
        }
        for i, feat in enumerate(layer_features):
            out[f"layer_features_{i}"] = feat.squeeze(0).cpu().numpy()
        return out


def build_extractor(
    spec: BackboneSpec,
    ckpt_path: Path,
    config_path: Optional[Path],
    dvae_ckpt: Optional[Path],
    out_points: int,
    device: torch.device,
) -> Callable[[torch.Tensor], Dict[str, np.ndarray]]:
    """Construct the feature extraction callable for ``spec``."""
    if spec.key == "pbert":
        if dvae_ckpt is None:
            raise ValueError("--dvae_ckpt is required when --backbone pbert.")
        resolved_cfg = config_path or (REPO_ROOT / spec.default_config)
        return PointBERTExtractor(spec, resolved_cfg, ckpt_path, dvae_ckpt, out_points, device)

    if spec.key == "p2vec":
        return Point2VecExtractor(spec, ckpt_path, device)

    resolved_cfg = config_path or (REPO_ROOT / spec.default_config)
    return MAEStyleExtractor(spec, resolved_cfg, ckpt_path, out_points, device)
