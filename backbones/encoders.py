"""Pure-PyTorch pretrained 3D point-cloud backbone feature extractors.

Reimplements the exact inference graphs and checkpoint parameter names of
Point-BERT, Point-MAE, PCP-MAE, PointGPT, and point2vec without CUDA extensions,
timm, pytorch3d, or third-party submodules.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .patching import group_point_cloud
from .registry import get_backbone_spec

LOGGER = logging.getLogger(__name__)


class MiniPointNet(nn.Module):
    """Shared 2-stage mini-PointNet embedding local ``[B, G, M, 3]`` patches to ``[B, G, C]``."""

    def __init__(self, encoder_channel: int, conv_bias: bool = True):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1, bias=conv_bias),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1),
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1, bias=conv_bias),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, encoder_channel, 1),
        )

    def forward(self, point_groups: Tensor) -> Tensor:
        bs, n_groups, group_size, _ = point_groups.shape
        x = point_groups.reshape(bs * n_groups, group_size, 3).transpose(2, 1)
        feat = self.first_conv(x)
        feat_global = feat.max(dim=2, keepdim=True).values
        feat = torch.cat([feat_global.expand(-1, -1, group_size), feat], dim=1)
        out = self.second_conv(feat).max(dim=2).values
        return out.reshape(bs, n_groups, self.encoder_channel)


class _ViTMlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _ViTAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        bs, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(bs, seq_len, 3, self.num_heads, dim // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(bs, seq_len, dim))


class ViTBlock(nn.Module):
    """Pre-norm ViT block matching Point-BERT, Point-MAE, PCP-MAE, and point2vec keys."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, qkv_bias: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _ViTAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _ViTMlp(dim, int(dim * mlp_ratio))

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ViTStack(nn.Module):
    """Stack of ViT blocks adding positional embeddings before every layer."""

    def __init__(self, embed_dim: int, depth: int, num_heads: int, qkv_bias: bool = False):
        super().__init__()
        self.blocks = nn.ModuleList(
            [ViTBlock(embed_dim, num_heads=num_heads, qkv_bias=qkv_bias) for _ in range(depth)]
        )

    def forward_with_layers(self, x: Tensor, pos: Tensor) -> Tuple[Tensor, List[Tensor]]:
        layers: List[Tensor] = []
        for block in self.blocks:
            x = block(x + pos)
            layers.append(x)
        return x, layers


class _GPTBlock(nn.Module):
    """Causal pre-norm Transformer block matching PointGPT ``GPT.py::Block`` keys."""

    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.ln_2 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )

    def forward(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        x_norm = self.ln_1(x)
        a, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=attn_mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln_2(x))


class GPTStack(nn.Module):
    """Causal GPT extractor stack matching PointGPT ``GPT_extractor`` keys."""

    def __init__(self, embed_dim: int, num_heads: int, num_layers: int):
        super().__init__()
        self.sos = nn.Parameter(torch.zeros(embed_dim))
        self.layers = nn.ModuleList([_GPTBlock(embed_dim, num_heads) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(embed_dim)

    def forward_with_layers(self, h: Tensor, pos: Tensor) -> Tuple[Tensor, List[Tensor]]:
        bs, seq_len, _ = h.shape
        h_seq = h.transpose(0, 1)
        pos_seq = pos.transpose(0, 1)
        sos = self.sos.view(1, 1, -1).expand(1, bs, -1)
        h_seq = torch.cat([sos, h_seq[:-1]], dim=0)

        attn_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=h.device), diagonal=1
        )
        layers: List[Tensor] = []
        for layer in self.layers:
            h_seq = layer(h_seq + pos_seq, attn_mask)
            layers.append(h_seq.transpose(0, 1))
        return self.ln_f(h_seq).transpose(0, 1), layers


def sinusoidal_pos_embed_pcp(embed_dim: int, centers: Tensor) -> Tensor:
    """Sinusoidal 3D embedding matching PCP-MAE ``models/pos.py::get_pos_embed``."""
    if embed_dim % 6 != 0:
        raise ValueError(f"PCP-MAE embed_dim must be divisible by 6, got {embed_dim}.")
    omega = torch.arange(embed_dim // 6, dtype=torch.float32, device=centers.device)
    omega = 1.0 / (10000.0 ** (omega / (embed_dim / 6.0)))
    parts = []
    for axis in range(3):
        angles = torch.einsum("bg,d->bgd", centers[:, :, axis], omega)
        parts.extend((torch.sin(angles), torch.cos(angles)))
    return torch.cat(parts, dim=-1)


def sinusoidal_pos_embed_gpt(embed_dim: int, centers: Tensor, temperature: float = 1.0) -> Tensor:
    """Sinusoidal 3D embedding matching PointGPT ``PositionEmbeddingCoordsSine(3, D, 1.0)``."""
    num_pos_feats = (embed_dim // 3 // 2) * 2
    padding = embed_dim - num_pos_feats * 3
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=centers.device)
    dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode="trunc") / num_pos_feats)

    scaled = (centers * (2.0 * math.pi)).unsqueeze(-1) / dim_t
    emb = torch.stack([scaled[..., 0::2].sin(), scaled[..., 1::2].cos()], dim=-1).reshape(*centers.shape[:-1], -1)
    return F.pad(emb, (0, padding)) if padding > 0 else emb


def _mlp_pos_embed(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, out_dim))


class _BaseBackboneExtractor(nn.Module):
    """Shared patching and standardized `.npz` dictionary formatting."""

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


class PointBERTBackbone(_BaseBackboneExtractor):
    """Pure-PyTorch Point-BERT encoder matching ``transformer_q.*`` checkpoint keys."""

    def __init__(self, num_groups: int = 64, group_size: int = 32, depth: int = 12, embed_dim: int = 384, num_heads: int = 6):
        super().__init__(num_groups=num_groups, group_size=group_size)
        self.encoder = MiniPointNet(encoder_channel=256, conv_bias=True)
        self.reduce_dim = nn.Linear(256, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cls_pos = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = _mlp_pos_embed(3, 128, embed_dim)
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


class PointMAEBackbone(_BaseBackboneExtractor):
    """Pure-PyTorch Point-MAE encoder matching ``MAE_encoder.*`` checkpoint keys."""

    def __init__(self, num_groups: int = 64, group_size: int = 32, depth: int = 12, embed_dim: int = 384, num_heads: int = 6):
        super().__init__(num_groups=num_groups, group_size=group_size)
        self.encoder = MiniPointNet(encoder_channel=embed_dim, conv_bias=True)
        self.pos_embed = _mlp_pos_embed(3, 128, embed_dim)
        self.blocks = ViTStack(embed_dim=embed_dim, depth=depth, num_heads=num_heads, qkv_bias=False)
        self.norm = nn.LayerNorm(embed_dim)

    def forward_patches(self, neighborhood: Tensor, centers: Tensor) -> Dict[str, Tensor]:
        x = self.encoder(neighborhood)
        pos = self.pos_embed(centers)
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


class PCPMAEBackbone(_BaseBackboneExtractor):
    """Pure-PyTorch PCP-MAE encoder matching ``MAE_encoder.*`` checkpoint keys."""

    def __init__(self, num_groups: int = 64, group_size: int = 32, depth: int = 12, embed_dim: int = 384, num_heads: int = 6):
        super().__init__(num_groups=num_groups, group_size=group_size)
        self.embed_dim = embed_dim
        self.encoder = MiniPointNet(encoder_channel=embed_dim, conv_bias=True)
        self.pos_embed = _mlp_pos_embed(embed_dim, embed_dim, embed_dim)
        self.blocks = ViTStack(embed_dim=embed_dim, depth=depth, num_heads=num_heads, qkv_bias=False)
        self.norm = nn.LayerNorm(embed_dim)

    def forward_patches(self, neighborhood: Tensor, centers: Tensor) -> Dict[str, Tensor]:
        x = self.encoder(neighborhood)
        pos = self.pos_embed(sinusoidal_pos_embed_pcp(self.embed_dim, centers))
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


class Point2VecBackbone(_BaseBackboneExtractor):
    """Pure-PyTorch point2vec student encoder matching Lightning ``state_dict`` keys."""

    def __init__(self, num_groups: int = 64, group_size: int = 32, depth: int = 12, embed_dim: int = 384, num_heads: int = 6):
        super().__init__(num_groups=num_groups, group_size=group_size)
        self.encoder = MiniPointNet(encoder_channel=embed_dim, conv_bias=False)
        self.pos_embed = _mlp_pos_embed(3, 128, embed_dim)
        self.blocks = ViTStack(embed_dim=embed_dim, depth=depth, num_heads=num_heads, qkv_bias=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward_patches(self, neighborhood: Tensor, centers: Tensor) -> Dict[str, Tensor]:
        x = self.encoder(neighborhood)
        pos = self.pos_embed(centers)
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


def _extract_raw_state_dict(ckpt_path: Path, device: torch.device) -> Dict[str, Tensor]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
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
    resolved_group_size = spec.group_size if group_size is None else group_size
    cls_map = {
        "pbert": PointBERTBackbone,
        "pmae": PointMAEBackbone,
        "pcpmae": PCPMAEBackbone,
        "pgpt": PointGPTBackbone,
        "p2vec": Point2VecBackbone,
    }
    return cls_map[spec.key](
        num_groups=num_groups,
        group_size=resolved_group_size,
        depth=spec.n_blocks,
        embed_dim=spec.embed_dim,
        num_heads=spec.num_heads,
    )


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
    if spec.key == "p2vec":
        mapped = _remap_point2vec_state(raw_state)
    else:
        mapped = _strip_prefix(raw_state, prefix_map[spec.key])

    # Point-BERT checkpoints may store patch encoder weights either inline or in a separate dVAE ckpt.
    if spec.key == "pbert" and dvae_ckpt is not None:
        if not any(k.startswith("encoder.") for k in mapped):
            dvae_raw = _extract_raw_state_dict(Path(dvae_ckpt), torch_device)
            for k, v in dvae_raw.items():
                if k.startswith("encoder."):
                    mapped[k] = v

    _load_strict_encoder_weights(model, mapped, label=spec.display_name)
    model.eval()
    LOGGER.info("Loaded %s weights strictly from %s", spec.display_name, checkpoint_path)
    return model
