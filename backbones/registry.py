"""Central registry of supported pretrained backbones and their checkpoint metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class CheckpointSpec:
    name: str
    backbone: str
    filename: str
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
        url="https://cloud.tsinghua.edu.cn/f/c76274f9afb34cdbb57e/?dl=1",
        transport="direct",
        upstream_repo="https://github.com/lulutang0608/Point-BERT",
    ),
    CheckpointSpec(
        name="Point-BERT transformer",
        backbone="pbert",
        filename="Point-BERT.pth",
        url="https://cloud.tsinghua.edu.cn/f/202b29805eea45d7be92/?dl=1",
        transport="direct",
        upstream_repo="https://github.com/lulutang0608/Point-BERT",
    ),
    CheckpointSpec(
        name="Point-MAE",
        backbone="pmae",
        filename="pointmae_pretrain.pth",
        url="https://github.com/Pang-Yatian/Point-MAE/releases/download/main/pretrain.pth",
        transport="direct",
        upstream_repo="https://github.com/Pang-Yatian/Point-MAE",
    ),
    CheckpointSpec(
        name="PCP-MAE",
        backbone="pcpmae",
        filename="PCP-MAE-300.pth",
        url="https://drive.google.com/file/d/184PgZnPUIlxVB4Ipmw3UXMeGLimyiTr7/view?usp=drive_link",
        transport="gdrive",
        upstream_repo="https://github.com/aHapBean/PCP-MAE",
    ),
    CheckpointSpec(
        name="PointGPT",
        backbone="pgpt",
        filename="pointgpt_pretrained.pth",
        url="https://drive.google.com/file/d/1gTFI327kXVDFQ90JfYX0zIS4opM1EkqX/view?usp=drive_link",
        transport="gdrive",
        upstream_repo="https://github.com/CGuangyan-BIT/PointGPT",
    ),
)


def get_backbone_spec(key: str) -> BackboneSpec:
    """Look up a backbone specification or raise a clear ValueError at the boundary."""
    if key not in BACKBONE_SPECS:
        supported = ", ".join(sorted(BACKBONE_SPECS))
        raise ValueError(f"Unknown backbone '{key}'. Supported backbones: {supported}.")
    return BACKBONE_SPECS[key]
