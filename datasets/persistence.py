"""Persistence diagram datasets for frozen-feature and end-to-end training."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from backbones import get_backbone_spec
from topology.diagrams import filter_persistence_quantile
from topology.point_cloud import normalize_point_cloud, subsample_point_cloud

logger = logging.getLogger(__name__)


def _validate_quantile_alpha(quantile_alpha: Optional[float]) -> None:
    if quantile_alpha is not None and not (0.0 < quantile_alpha <= 1.0):
        raise ValueError(
            f"quantile_alpha must be in (0, 1] or None, got {quantile_alpha}."
        )


def _load_manifest(
    root: Path, index_filename: str, required_keys: Tuple[str, ...]
) -> List[Dict[str, Any]]:
    index_path = root / index_filename
    if not index_path.exists():
        raise FileNotFoundError(f"Index file not found: {index_path}")

    with index_path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)

    if not isinstance(records, list) or len(records) == 0:
        raise ValueError(f"Manifest {index_path} must be a non-empty JSON list.")

    required = set(required_keys)
    for i, rec in enumerate(records):
        if not isinstance(rec, dict) or not required.issubset(rec):
            missing = sorted(required - set(rec.keys())) if isinstance(rec, dict) else required_keys
            raise ValueError(f"Manifest {index_path} record {i} missing required keys: {missing}")
    return records


class _BasePersistenceDataset(Dataset):
    """Shared manifest loading and persistence-pair loading for FILTR datasets."""

    def __init__(
        self,
        root: str,
        split: str,
        index_filename: Optional[str],
        diagram_key: str,
        quantile_alpha: Optional[float],
        required_keys: Tuple[str, ...],
    ) -> None:
        _validate_quantile_alpha(quantile_alpha)
        self.root = Path(root)
        self.split = split
        self.diagram_key = diagram_key
        self.quantile_alpha = quantile_alpha
        resolved_index = index_filename or f"{split}.json"
        self.index_path = self.root / resolved_index
        self.records = _load_manifest(self.root, resolved_index, required_keys)

    def __len__(self) -> int:
        return len(self.records)

    def get_record(self, idx: int) -> Dict[str, Any]:
        return self.records[idx]

    def _load_pairs(self, rec: Dict[str, Any], sample_id: str) -> torch.Tensor:
        diag_path = self.root / rec["diagram_path"]
        with np.load(diag_path) as data:
            if self.diagram_key not in data:
                raise KeyError(
                    f"Diagram key '{self.diagram_key}' not found in {diag_path} (id={sample_id})."
                )
            pairs = data[self.diagram_key]

        pairs, _ = filter_persistence_quantile(pairs, self.quantile_alpha)
        tensor = torch.from_numpy(np.ascontiguousarray(pairs)).float()
        return tensor if tensor.numel() > 0 else tensor.reshape(0, 2)


class TokenPersistenceDataset(_BasePersistenceDataset):
    """Dataset yielding precomputed backbone tokens, positional embeddings, and target pairs."""

    def __init__(
        self,
        root: str,
        split: str,
        index_filename: Optional[str],
        token_key: str,
        pos_embed_key: str,
        diagram_key: str,
        quantile_alpha: Optional[float],
        block_features_key: str,
        use_intermediate_blocks: bool,
        backbone: str,
        n_blocks: Optional[int] = None,
    ) -> None:
        super().__init__(
            root=root,
            split=split,
            index_filename=index_filename,
            diagram_key=diagram_key,
            quantile_alpha=quantile_alpha,
            required_keys=("diagram_path", "tokens_path"),
        )
        self.backbone_spec = get_backbone_spec(backbone)
        self.backbone = self.backbone_spec.key
        resolved_blocks = self.backbone_spec.n_blocks if n_blocks is None else n_blocks
        if resolved_blocks < 1:
            raise ValueError(f"n_blocks must be >= 1, got {resolved_blocks}.")

        self.token_key = token_key
        self.pos_embed_key = pos_embed_key
        self.block_features_key = block_features_key
        self.use_intermediate_blocks = use_intermediate_blocks
        self.n_blocks = resolved_blocks

        logger.info(
            "(%s) Loaded %s samples for backbone '%s' (intermediate_blocks=%s)",
            split,
            len(self.records),
            self.backbone,
            use_intermediate_blocks,
        )

    def _aggregate_block_features(self, features: Any) -> torch.Tensor:
        blocks = []
        for idx in range(self.n_blocks):
            feat = features[f"{self.block_features_key}_{idx}"]
            # Strip leading CLS token so patch sequence length matches positional embeddings.
            blocks.append(feat[1:, :] if self.backbone_spec.has_cls_token else feat)
        mean_feat = np.mean(blocks, axis=0)
        return torch.from_numpy(np.ascontiguousarray(mean_feat)).float()

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        sample_id = rec.get("id", str(idx))

        with np.load(self.root / rec["tokens_path"]) as features:
            if self.use_intermediate_blocks:
                tokens = self._aggregate_block_features(features)
            else:
                tokens = torch.from_numpy(np.ascontiguousarray(features[self.token_key])).float()
            pos_embeddings = torch.from_numpy(
                np.ascontiguousarray(features[self.pos_embed_key])
            ).float()

        return {
            "tokens": tokens,
            "pos_embeddings": pos_embeddings,
            "pairs": self._load_pairs(rec, sample_id),
        }

    @staticmethod
    def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, Any]:
        return {
            "tokens": torch.stack([item["tokens"] for item in batch], dim=0),
            "pos_embeddings": torch.stack([item["pos_embeddings"] for item in batch], dim=0),
            "pairs": [item["pairs"] for item in batch],
        }


class PointCloudPersistenceDataset(_BasePersistenceDataset):
    """Dataset yielding normalized (and optionally subsampled) point clouds and target pairs."""

    def __init__(
        self,
        root: str,
        split: str,
        index_filename: Optional[str],
        diagram_key: str,
        quantile_alpha: Optional[float],
        num_points: Optional[int] = None,
        sample_seed: int = 0,
    ) -> None:
        if num_points is not None and num_points < 1:
            raise ValueError(f"num_points must be >= 1 or None, got {num_points}.")
        super().__init__(
            root=root,
            split=split,
            index_filename=index_filename,
            diagram_key=diagram_key,
            quantile_alpha=quantile_alpha,
            required_keys=("diagram_path", "pcd_path"),
        )
        self.num_points = num_points
        self.sample_seed = sample_seed

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        sample_id = rec.get("id", str(idx))

        pcd = np.load(self.root / rec["pcd_path"])
        pcd = normalize_point_cloud(pcd)
        pcd = subsample_point_cloud(
            pcd,
            num_points=self.num_points,
            sample_id=sample_id,
            seed=self.sample_seed,
        )
        return {
            "pcd": torch.from_numpy(np.ascontiguousarray(pcd)).float(),
            "pairs": self._load_pairs(rec, sample_id),
        }

    @staticmethod
    def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, Any]:
        return {
            "pcd": torch.stack([item["pcd"] for item in batch], dim=0),
            "pairs": [item["pairs"] for item in batch],
        }
