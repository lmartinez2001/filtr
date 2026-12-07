"""Reusable pure-PyTorch encoder building blocks matching upstream 3D backbone state dicts."""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MiniPointNet(nn.Module):
    """Two-stage mini-PointNet embedding ``[B, G, M, 3]`` local patches to ``[B, G, C]``."""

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
    """Pre-norm ViT block matching Point-BERT, Point-MAE, PCP-MAE, and point2vec parameter names."""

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
    """Causal pre-norm Transformer block matching PointGPT ``GPT.py::Block`` parameter names."""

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
    """Causal GPT stack matching PointGPT ``GPT_extractor`` parameter names."""

    def __init__(self, embed_dim: int, num_heads: int, num_layers: int):
        super().__init__()
        self.sos = nn.Parameter(torch.zeros(embed_dim))
        self.layers = nn.ModuleList([_GPTBlock(embed_dim, num_heads) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(embed_dim)

    def forward_with_layers(self, h: Tensor, pos: Tensor) -> Tuple[Tensor, List[Tensor]]:
        bs, seq_len, _ = h.shape
        h_seq = torch.cat([self.sos.view(1, 1, -1).expand(1, bs, -1), h.transpose(0, 1)[:-1]], dim=0)
        pos_seq = pos.transpose(0, 1)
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


def mlp_pos_embed(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, out_dim))
