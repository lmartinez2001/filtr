"""Central registry of supported pretrained backbones and their checkpoint metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

HF_CHECKPOINT_REPO = "LouisM2001/filtr"


@dataclass(frozen=True)
class CheckpointSpec:
    name: str
    backbone: str
    filename: str
    hf_path: str
    url: str
    transport: str  # "direct" or "gdrive"
    upstream_repo: str
    license: str = "MIT"
    sha256: Optional[str] = None


@dataclass(frozen=True)
class BackboneSpec:
    key: str
    display_name: str
    default_ckpt: str
    has_cls_token: bool
    n_blocks: int = 12
    embed_dim: int = 384
    num_heads: int = 6
    group_size: int = 32


BACKBONE_SPECS: Dict[str, BackboneSpec] = {
    "pbert": BackboneSpec(
        key="pbert",
        display_name="Point-BERT",
        default_ckpt="ckpts/Point-BERT.pth",
        has_cls_token=True,
    ),
    "pmae": BackboneSpec(
        key="pmae",
        display_name="Point-MAE",
        default_ckpt="ckpts/pointmae_pretrain.pth",
        has_cls_token=False,
    ),
    "pcpmae": BackboneSpec(
        key="pcpmae",
        display_name="PCP-MAE",
        default_ckpt="ckpts/PCP-MAE-300.pth",
        has_cls_token=False,
    ),
    "pgpt": BackboneSpec(
        key="pgpt",
        display_name="PointGPT",
        default_ckpt="ckpts/pointgpt_pretrained.pth",
        has_cls_token=False,
    ),
    "p2vec": BackboneSpec(
        key="p2vec",
        display_name="point2vec",
        default_ckpt="ckpts/point2vec_pretrained.pth",
        has_cls_token=False,
    ),
}

CHECKPOINT_SPECS: Tuple[CheckpointSpec, ...] = (
    CheckpointSpec(
        name="Point-BERT dVAE",
        backbone="pbert",
        filename="dvae.pth",
        hf_path="backbones/dvae.pth",
        url="https://cloud.tsinghua.edu.cn/f/c76274f9afb34cdbb57e/?dl=1",
        transport="direct",
        upstream_repo="https://github.com/lulutang0608/Point-BERT",
        sha256="f0fccecf5402aa47347cde4d58ccfacd4f646063a7c55851fd66d8996ebea002",
    ),
    CheckpointSpec(
        name="Point-BERT transformer",
        backbone="pbert",
        filename="Point-BERT.pth",
        hf_path="backbones/Point-BERT.pth",
        url="https://cloud.tsinghua.edu.cn/f/202b29805eea45d7be92/?dl=1",
        transport="direct",
        upstream_repo="https://github.com/lulutang0608/Point-BERT",
        sha256="4d595a2d4a4d5755d2b10104634f851e2878bc07dc7fc26c0e9f99f162de504f",
    ),
    CheckpointSpec(
        name="Point-MAE",
        backbone="pmae",
        filename="pointmae_pretrain.pth",
        hf_path="backbones/pointmae_pretrain.pth",
        url="https://github.com/Pang-Yatian/Point-MAE/releases/download/main/pretrain.pth",
        transport="direct",
        upstream_repo="https://github.com/Pang-Yatian/Point-MAE",
        sha256="27ded932bb0a2625d5a8eb006df199b2578598c774aee6d86b985300b6a5fd20",
    ),
    CheckpointSpec(
        name="PCP-MAE",
        backbone="pcpmae",
        filename="PCP-MAE-300.pth",
        hf_path="backbones/PCP-MAE-300.pth",
        url="https://drive.google.com/file/d/184PgZnPUIlxVB4Ipmw3UXMeGLimyiTr7/view?usp=drive_link",
        transport="gdrive",
        upstream_repo="https://github.com/aHapBean/PCP-MAE",
        sha256="17899e615501e4b075a4c8bc714ed5f18da6d69e79f2a837027a71c3296f6c03",
    ),
    CheckpointSpec(
        name="PointGPT",
        backbone="pgpt",
        filename="pointgpt_pretrained.pth",
        hf_path="backbones/pointgpt_pretrained.pth",
        url="https://drive.google.com/file/d/1gTFI327kXVDFQ90JfYX0zIS4opM1EkqX/view?usp=drive_link",
        transport="gdrive",
        upstream_repo="https://github.com/CGuangyan-BIT/PointGPT",
        sha256="54662c7adcc97eb6f57922989119ba5353c16b590ea281ce7404f8e740959e89",
    ),
    CheckpointSpec(
        name="point2vec",
        backbone="p2vec",
        filename="point2vec_pretrained.pth",
        hf_path="backbones/point2vec_pretrained.pth",
        url="https://github.com/karimknaebel/point2vec/releases/download/paper/pre_point2vec-epoch.799-step.64800.ckpt",
        transport="direct",
        upstream_repo="https://github.com/karimknaebel/point2vec",
        sha256="2c6b5b126ff3e67f60f160a0a2d114af0945bfeeca55b9cba917c30b2c9c3cd6",
    ),
)


def get_backbone_spec(key: str) -> BackboneSpec:
    """Look up a backbone specification or raise a clear ValueError at the boundary."""
    if key not in BACKBONE_SPECS:
        supported = ", ".join(sorted(BACKBONE_SPECS))
        raise ValueError(f"Unknown backbone '{key}'. Supported backbones: {supported}.")
    return BACKBONE_SPECS[key]
