"""Pure-PyTorch pretrained 3D backbone extractors and strict checkpoint loader."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from .blocks import (
    GPTStack,
    MiniPointNet,
    ViTStack,
    mlp_pos_embed,
    sinusoidal_pos_embed_gpt,
    sinusoidal_pos_embed_pcp,
)
from .patching import group_point_cloud
from .registry import get_backbone_spec

LOGGER = logging.getLogger(__name__)


class _BaseBackboneExtractor(nn.Module):
    """Shared patching and standardized numpy `.npz` dictionary formatting."""

    def __init__(self, num_groups: int, group_size: int, sort_centers: bool = False):
        super().__init__()
        if num_groups < 1 or group_size < 1:
            raise ValueError(f"num_groups and group_size must be >= 1, got {num_groups}, {group_size}.")
        self.num_groups = num_groups
        self.group_size = group_size
        self.sort_centers = sort_centers

    @torch.no_grad()
    def extract(self, pts: Tensor) -> Dict[str, np.ndarray]:
        """Extract standardized numpy arrays for a single ``[1, N, 3]`` point cloud."""
        self.eval()
        neighborhood, centers = group_point_cloud(
            pts, self.num_groups, self.group_size, sort_centers=self.sort_centers
        )
        tensors = self.forward_patches(neighborhood, centers)
        return {k: v.squeeze(0).detach().cpu().numpy() for k, v in tensors.items()}

    def forward_patches(self, neighborhood: Tensor, centers: Tensor) -> Dict[str, Tensor]:
        raise NotImplementedError


class _PatchViTBackbone(_BaseBackboneExtractor):
    """Shared ViT-without-CLS encoder for Point-MAE, PCP-MAE, and point2vec."""

    def __init__(
        self,
        num_groups: int,
        group_size: int,
        depth: int,
        embed_dim: int,
        num_heads: int,
        *,
        conv_bias: bool,
        qkv_bias: bool,
        use_sinusoidal_pcp_pos: bool,
    ):
        super().__init__(num_groups=num_groups, group_size=group_size)
        self.embed_dim = embed_dim
        self.use_sinusoidal_pcp_pos = use_sinusoidal_pcp_pos
        self.encoder = MiniPointNet(encoder_channel=embed_dim, conv_bias=conv_bias)
        self.pos_embed = (
            mlp_pos_embed(embed_dim, embed_dim, embed_dim)
            if use_sinusoidal_pcp_pos
            else mlp_pos_embed(3, 128, embed_dim)
        )
        self.blocks = ViTStack(embed_dim=embed_dim, depth=depth, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm = nn.LayerNorm(embed_dim)

    def forward_patches(self, neighborhood: Tensor, centers: Tensor) -> Dict[str, Tensor]:
        x = self.encoder(neighborhood)
        pos_in = sinusoidal_pos_embed_pcp(self.embed_dim, centers) if self.use_sinusoidal_pcp_pos else centers
        pos = self.pos_embed(pos_in)
        x, layers = self.blocks.forward_with_layers(x, pos)
        x = self.norm(x)
        out: Dict[str, Tensor] = {
            "patch_tokens": x,
            "patch_pos_embeddings": pos,
            "group_centers": centers,
        }
        for i, feat in enumerate(layers):
            out[f"layer_features_{i}"] = feat
        return out


class PointBERTBackbone(_BaseBackboneExtractor):
    """Pure-PyTorch Point-BERT encoder matching ``transformer_q.*`` checkpoint keys."""

    def __init__(self, num_groups: int = 64, group_size: int = 32, depth: int = 12, embed_dim: int = 384, num_heads: int = 6):
        super().__init__(num_groups=num_groups, group_size=group_size)
        self.encoder = MiniPointNet(encoder_channel=256, conv_bias=True)
        self.reduce_dim = nn.Linear(256, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cls_pos = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = mlp_pos_embed(3, 128, embed_dim)
        self.blocks = ViTStack(embed_dim=embed_dim, depth=depth, num_heads=num_heads, qkv_bias=False)
        self.norm = nn.LayerNorm(embed_dim)

    def forward_patches(self, neighborhood: Tensor, centers: Tensor) -> Dict[str, Tensor]:
        tokens = self.reduce_dim(self.encoder(neighborhood))
        bs = tokens.shape[0]
        x = torch.cat([self.cls_token.expand(bs, -1, -1), tokens], dim=1)
        pos = torch.cat([self.cls_pos.expand(bs, -1, -1), self.pos_embed(centers)], dim=1)

        x, layers = self.blocks.forward_with_layers(x, pos)
        x = self.norm(x)
        cls_token, patch_tokens = x[:, 0], x[:, 1:]
        out: Dict[str, Tensor] = {
            "final_features": torch.cat([cls_token, patch_tokens.max(dim=1).values], dim=-1),
            "cls_token": cls_token,
            "patch_tokens": patch_tokens,
            "cls_pos_embeddings": pos[:, 0],
            "patch_pos_embeddings": pos[:, 1:],
            "group_centers": centers,
        }
        for i, feat in enumerate(layers):
            out[f"layer_features_{i}"] = feat
        return out


class PointGPTBackbone(_BaseBackboneExtractor):
    """Pure-PyTorch PointGPT encoder matching ``GPT_Transformer.*`` checkpoint keys."""

    def __init__(self, num_groups: int = 64, group_size: int = 32, depth: int = 12, embed_dim: int = 384, num_heads: int = 6):
        super().__init__(num_groups=num_groups, group_size=group_size, sort_centers=True)
        self.embed_dim = embed_dim
        self.encoder = MiniPointNet(encoder_channel=embed_dim, conv_bias=True)
        self.sos_pos = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.blocks = GPTStack(embed_dim=embed_dim, num_heads=num_heads, num_layers=depth)

    def forward_patches(self, neighborhood: Tensor, centers: Tensor) -> Dict[str, Tensor]:
        tokens = self.encoder(neighborhood)
        bs = tokens.shape[0]
        pos_abs = torch.cat(
            [self.sos_pos.expand(bs, -1, -1), sinusoidal_pos_embed_gpt(self.embed_dim, centers[:, :-1])],
            dim=1,
        )
        x, layers = self.blocks.forward_with_layers(tokens, pos_abs)
        out: Dict[str, Tensor] = {
            "patch_tokens": x,
            "patch_pos_embeddings": pos_abs,
            "group_centers": centers,
        }
        for i, feat in enumerate(layers):
            out[f"layer_features_{i}"] = feat
        return out


def _extract_raw_state_dict(ckpt_path: Path, device: torch.device) -> Dict[str, Tensor]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict):
        for key in ("base_model", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    return {(k[7:] if k.startswith("module.") else k): v for k, v in ckpt.items()}


def _strip_prefix(state_dict: Dict[str, Tensor], prefix: str) -> Dict[str, Tensor]:
    stripped = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    return stripped if stripped else state_dict


def _remap_point2vec_state(state_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
    remapped: Dict[str, Tensor] = {}
    for key, val in state_dict.items():
        if key.startswith("tokenizer.embedding."):
            remapped["encoder." + key[len("tokenizer.embedding."):]] = val
        elif key.startswith("positional_encoding."):
            remapped["pos_embed." + key[len("positional_encoding."):]] = val
        elif key.startswith("student.blocks."):
            remapped["blocks.blocks." + key[len("student.blocks."):]] = val
        elif key.startswith("student.norm."):
            remapped["norm." + key[len("student.norm."):]] = val
    return remapped if remapped else state_dict


def _load_strict_encoder_weights(module: nn.Module, candidate_state: Dict[str, Tensor], label: str) -> None:
    expected = set(module.state_dict().keys())
    filtered = {k: v for k, v in candidate_state.items() if k in expected}
    missing = sorted(expected - set(filtered.keys()))
    if missing:
        raise RuntimeError(
            f"[{label}] Checkpoint is missing {len(missing)} required encoder keys (e.g. {missing[:5]})."
        )
    module.load_state_dict(filtered, strict=True)


def build_backbone_model(
    backbone_key: str,
    num_groups: int = 64,
    group_size: Optional[int] = None,
) -> _BaseBackboneExtractor:
    """Instantiate a pure-PyTorch backbone model without loading weights."""
    spec = get_backbone_spec(backbone_key)
    gsize = spec.group_size if group_size is None else group_size
    common = {
        "num_groups": num_groups,
        "group_size": gsize,
        "depth": spec.n_blocks,
        "embed_dim": spec.embed_dim,
        "num_heads": spec.num_heads,
    }

    if spec.key == "pbert":
        return PointBERTBackbone(**common)
    if spec.key == "pgpt":
        return PointGPTBackbone(**common)
    if spec.key == "pmae":
        return _PatchViTBackbone(**common, conv_bias=True, qkv_bias=False, use_sinusoidal_pcp_pos=False)
    if spec.key == "pcpmae":
        return _PatchViTBackbone(**common, conv_bias=True, qkv_bias=False, use_sinusoidal_pcp_pos=True)
    if spec.key == "p2vec":
        return _PatchViTBackbone(**common, conv_bias=False, qkv_bias=True, use_sinusoidal_pcp_pos=False)
    raise ValueError(f"Unsupported backbone key: {spec.key}")


def load_backbone_extractor(
    backbone_key: str,
    checkpoint_path: Path,
    num_groups: int = 64,
    group_size: Optional[int] = None,
    device: str = "cpu",
    dvae_ckpt: Optional[Path] = None,
) -> _BaseBackboneExtractor:
    """Build and strictly load pretrained weights into a pure-PyTorch backbone extractor."""
    spec = get_backbone_spec(backbone_key)
    torch_device = torch.device(device)
    model = build_backbone_model(spec.key, num_groups=num_groups, group_size=group_size).to(torch_device)
    raw_state = _extract_raw_state_dict(Path(checkpoint_path), torch_device)

    prefix_map = {
        "pbert": "transformer_q.",
        "pmae": "MAE_encoder.",
        "pcpmae": "MAE_encoder.",
        "pgpt": "GPT_Transformer.",
    }
    mapped = _remap_point2vec_state(raw_state) if spec.key == "p2vec" else _strip_prefix(raw_state, prefix_map[spec.key])

    if spec.key == "pbert" and dvae_ckpt is not None and not any(k.startswith("encoder.") for k in mapped):
        for k, v in _extract_raw_state_dict(Path(dvae_ckpt), torch_device).items():
            if k.startswith("encoder."):
                mapped[k] = v

    _load_strict_encoder_weights(model, mapped, label=spec.display_name)
    model.eval()
    LOGGER.info("Loaded %s weights strictly from %s", spec.display_name, checkpoint_path)
    return model
