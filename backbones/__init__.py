"""Single source of truth for pretrained point-cloud backbone specifications."""

from .registry import (
    BACKBONE_SPECS,
    CHECKPOINT_SPECS,
    HF_CHECKPOINT_REPO,
    BackboneSpec,
    CheckpointSpec,
    get_backbone_spec,
)

__all__ = [
    "BACKBONE_SPECS",
    "CHECKPOINT_SPECS",
    "HF_CHECKPOINT_REPO",
    "BackboneSpec",
    "CheckpointSpec",
    "get_backbone_spec",
]
