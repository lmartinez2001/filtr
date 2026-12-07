"""Numerical and checkpoint-schema parity tests for pure-PyTorch pretrained backbones."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from backbones.blocks import sinusoidal_pos_embed_gpt, sinusoidal_pos_embed_pcp
from backbones.encoders import build_backbone_model, load_backbone_extractor
from backbones.patching import (
    farthest_point_sample,
    group_point_cloud,
    knn_indices,
    simplified_morton_sort,
)
from datasets import TokenPersistenceDataset
from models import FILTR, Transformer


def _ref_fps(xyz: torch.Tensor, k: int) -> torch.Tensor:
    out = []
    for pts in xyz:
        chosen = [0]
        dists = torch.sum((pts - pts[0]) ** 2, dim=-1)
        for _ in range(1, k):
            nxt = int(torch.argmax(dists).item())
            chosen.append(nxt)
            dists = torch.minimum(dists, torch.sum((pts - pts[nxt]) ** 2, dim=-1))
        out.append(chosen)
    return torch.tensor(out, dtype=torch.long)


def _ref_morton_sort_pointgpt(centers: torch.Tensor) -> torch.Tensor:
    """Verbatim greedy nearest-neighbor ordering from upstream PointGPT.Group.simplied_morton_sorting."""
    bs, g, _ = centers.shape
    dists = torch.cdist(centers, centers)
    dists[:, torch.eye(g, dtype=torch.bool)] = float("inf")
    idx_base = torch.arange(0, bs) * g
    order = [idx_base]
    dists = dists.transpose(1, 2).contiguous().view(bs * g, g)
    dists[idx_base] = float("inf")
    dists = dists.view(bs, g, g).transpose(1, 2).contiguous()
    for _ in range(g - 1):
        flat = dists.view(bs * g, g)
        closest = torch.argmin(flat[order[-1]], dim=-1) + idx_base
        order.append(closest)
        dists = dists.transpose(1, 2).contiguous().view(bs * g, g)
        dists[closest] = float("inf")
        dists = dists.view(bs, g, g).transpose(1, 2).contiguous()
    stacked = torch.stack(order, dim=-1) - idx_base.unsqueeze(1)
    return stacked


def _ref_pcp_pos_embed(embed_dim: int, centers: torch.Tensor) -> torch.Tensor:
    omega = torch.arange(embed_dim // 6, dtype=torch.float32) / (embed_dim / 6.0)
    omega = 1.0 / (10000.0**omega)
    rpe = []
    for axis in range(3):
        out = torch.einsum("bg,d->bgd", centers[:, :, axis], omega)
        rpe.extend([torch.sin(out), torch.cos(out)])
    return torch.cat(rpe, dim=-1)


def _ref_gpt_pos_embed(embed_dim: int, centers: torch.Tensor) -> torch.Tensor:
    num_pos_feats = embed_dim // 3 // 2 * 2
    padding = embed_dim - num_pos_feats * 3
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32)
    dim_t = 1.0 ** (2 * torch.div(dim_t, 2, rounding_mode="trunc") / num_pos_feats)
    pos_div = (centers * 2 * math.pi).unsqueeze(-1) / dim_t
    emb = torch.stack([pos_div[..., 0::2].sin(), pos_div[..., 1::2].cos()], dim=-1).reshape(*centers.shape[:-1], -1)
    return F.pad(emb, (0, padding))


def test_patching_primitives_match_reference_implementations():
    torch.manual_seed(0)
    xyz = torch.randn(2, 48, 3)

    fps_idx = farthest_point_sample(xyz, 8)
    assert torch.equal(fps_idx, _ref_fps(xyz, 8))

    centers = torch.stack([xyz[b, fps_idx[b]] for b in range(2)])
    knn = knn_indices(xyz, centers, 6)
    brute = torch.cdist(centers, xyz).argsort(dim=-1)[:, :, :6]
    # Distances to k-th neighbor must match exactly (tie-safe)
    for b in range(2):
        for g in range(8):
            d_fast = torch.norm(xyz[b, knn[b, g]] - centers[b, g], dim=-1).sort().values
            d_ref = torch.norm(xyz[b, brute[b, g]] - centers[b, g], dim=-1).sort().values
            assert torch.allclose(d_fast, d_ref, atol=1e-6)

    assert torch.equal(simplified_morton_sort(centers), _ref_morton_sort_pointgpt(centers))

    patches, grouped_centers = group_point_cloud(xyz, num_groups=8, group_size=6, sort_centers=True)
    assert patches.shape == (2, 8, 6, 3)
    assert grouped_centers.shape == (2, 8, 3)


def test_sinusoidal_positional_encodings_match_upstream():
    torch.manual_seed(1)
    centers = torch.randn(2, 16, 3)
    assert torch.allclose(sinusoidal_pos_embed_pcp(384, centers), _ref_pcp_pos_embed(384, centers), atol=1e-6)
    assert torch.allclose(sinusoidal_pos_embed_gpt(384, centers), _ref_gpt_pos_embed(384, centers), atol=1e-6)


def _export_upstream_checkpoint(backbone_key: str, model: nn.Module, path, dvae_path=None):
    """Save model weights using the exact upstream checkpoint container and key prefixes."""
    sd = model.state_dict()
    if backbone_key == "pbert":
        if dvae_path is not None:
            torch.save(
                {"base_model": {f"module.{k}": v for k, v in sd.items() if k.startswith("encoder.")}},
                dvae_path,
            )
            main_sd = {f"module.transformer_q.{k}": v for k, v in sd.items() if not k.startswith("encoder.")}
        else:
            main_sd = {f"module.transformer_q.{k}": v for k, v in sd.items()}
        torch.save({"base_model": main_sd}, path)
    elif backbone_key in ("pmae", "pcpmae"):
        torch.save({"base_model": {f"module.MAE_encoder.{k}": v for k, v in sd.items()}}, path)
    elif backbone_key == "pgpt":
        torch.save({"base_model": {f"module.GPT_Transformer.{k}": v for k, v in sd.items()}}, path)
    elif backbone_key == "p2vec":
        p2v = {}
        for k, v in sd.items():
            if k.startswith("encoder."):
                p2v["tokenizer.embedding." + k[len("encoder."):]] = v
            elif k.startswith("pos_embed."):
                p2v["positional_encoding." + k[len("pos_embed."):]] = v
            elif k.startswith("blocks.blocks."):
                p2v["student.blocks." + k[len("blocks.blocks."):]] = v
            elif k.startswith("norm."):
                p2v["student.norm." + k[len("norm."):]] = v
        torch.save({"state_dict": p2v}, path)
    else:
        raise ValueError(backbone_key)


@pytest.mark.parametrize("backbone_key", ("pbert", "pmae", "pcpmae", "pgpt", "p2vec"))
def test_all_five_backbones_strict_load_parity_and_filtr_compatibility(backbone_key, tmp_path):
    torch.manual_seed(42)
    ref_model = build_backbone_model(backbone_key, num_groups=8, group_size=6)
    ref_model.eval()

    ckpt_path = tmp_path / f"{backbone_key}.pth"
    dvae_path = tmp_path / "dvae.pth" if backbone_key == "pbert" else None
    _export_upstream_checkpoint(backbone_key, ref_model, ckpt_path, dvae_path=dvae_path)

    loaded = load_backbone_extractor(
        backbone_key=backbone_key,
        checkpoint_path=ckpt_path,
        num_groups=8,
        group_size=6,
        device="cpu",
        dvae_ckpt=dvae_path,
    )

    pts = torch.randn(1, 48, 3)
    ref_out = ref_model.extract(pts)
    loaded_out = loaded.extract(pts)

    assert set(ref_out) == set(loaded_out)
    for key in ref_out:
        assert np.allclose(ref_out[key], loaded_out[key], atol=1e-6), f"Parity mismatch on {backbone_key}.{key}"

    assert loaded_out["patch_tokens"].shape == (8, 384)
    assert loaded_out["patch_pos_embeddings"].shape == (8, 384)
    assert loaded_out["group_centers"].shape == (8, 3)
    expected_seq = 9 if backbone_key == "pbert" else 8
    assert loaded_out["layer_features_0"].shape == (expected_seq, 384)
    assert loaded_out["layer_features_11"].shape == (expected_seq, 384)

    # Verify extracted .npz loads directly into TokenPersistenceDataset and feeds FILTR
    tokens_file = tmp_path / "s0.npz"
    diag_file = tmp_path / "s0_diag.npz"
    np.savez(tokens_file, **loaded_out)
    np.savez(diag_file, pd1=np.array([[0.1, 0.5], [0.2, 0.7]], dtype=np.float32))
    manifest = tmp_path / "split.json"
    manifest.write_text(
        json.dumps([{"id": "s0", "tokens_path": "s0.npz", "diagram_path": "s0_diag.npz"}]),
        encoding="utf-8",
    )

    ds = TokenPersistenceDataset(
        root=str(tmp_path),
        split="val",
        index_filename="split.json",
        token_key="patch_tokens",
        pos_embed_key="patch_pos_embeddings",
        diagram_key="pd1",
        quantile_alpha=1.0,
        block_features_key="layer_features",
        use_intermediate_blocks=True,
        backbone=backbone_key,
    )
    sample = ds[0]
    assert sample["tokens"].shape == (8, 384)
    assert sample["pos_embeddings"].shape == (8, 384)

    filtr = FILTR(
        decoder=Transformer(
            d_model=32, nhead=4, num_decoder_layers=1, dim_feedforward=64,
            dropout=0.0, activation="relu", normalize_before=True, return_intermediate_dec=False,
        ),
        num_queries=4,
        in_feature_dim=384,
        aux_loss=False,
        use_layer_norm_adapter=True,
    )
    preds = filtr(sample["tokens"].unsqueeze(0), sample["pos_embeddings"].unsqueeze(0))
    assert preds["pred_pairs"].shape == (1, 4, 2)
    assert torch.all(preds["pred_pairs"][..., 1] > preds["pred_pairs"][..., 0])


def test_load_backbone_extractor_rejects_incomplete_checkpoint(tmp_path):
    bad_ckpt = tmp_path / "incomplete.pth"
    torch.save({"base_model": {"module.MAE_encoder.norm.weight": torch.ones(384)}}, bad_ckpt)
    with pytest.raises(RuntimeError, match="missing"):
        load_backbone_extractor("pmae", bad_ckpt, num_groups=8, group_size=6, device="cpu")


def test_load_backbone_extractor_handles_legacy_numpy_metadata(tmp_path):
    model = build_backbone_model("pmae", num_groups=8, group_size=6)
    state = {f"module.MAE_encoder.{k}": v for k, v in model.state_dict().items()}
    ckpt = tmp_path / "legacy_numpy_meta.pth"
    torch.save({"base_model": state, "best_metrics": np.float64(0.95)}, ckpt)
    loaded = load_backbone_extractor("pmae", ckpt, num_groups=8, group_size=6, device="cpu")
    assert loaded.num_groups == 8
