"""Hungarian-matched set-prediction loss for persistence diagrams."""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import Tensor

SUPPORTED_LOSSES = frozenset({"existence", "recon", "diag", "w2"})


class SetCriterion(nn.Module):
    """Compute weighted set-prediction losses over matched predicted and target diagrams.

    Uses DETR-style global normalization by total target pairs in the batch so loss
    magnitudes remain stable across variable-size diagrams.
    """

    def __init__(self, matcher: nn.Module, weight_dict: Dict[str, float], losses: List[str]):
        super().__init__()
        if not losses:
            raise ValueError("losses must be a non-empty list.")
        unknown = set(losses) - SUPPORTED_LOSSES
        if unknown:
            raise ValueError(
                f"Losses {sorted(unknown)} not recognized; supported: {sorted(SUPPORTED_LOSSES)}."
            )
        missing_weights = [name for name in losses if name not in weight_dict]
        if missing_weights:
            raise ValueError(f"weight_dict is missing weights for losses: {missing_weights}.")
        negative_weights = {k: v for k, v in weight_dict.items() if k in losses and v < 0}
        if negative_weights:
            raise ValueError(f"Loss weights must be non-negative, got {negative_weights}.")

        self.matcher = matcher
        self.weight_dict = dict(weight_dict)
        self.losses = list(losses)
        self._loss_fns: Dict[str, Callable[..., Tensor]] = {
            "existence": self._existence_loss,
            "recon": self._reconstruction_loss,
            "diag": self._diagonal_loss,
            "w2": self._wasserstein2_loss,
        }

    def forward(self, outputs: Dict[str, Tensor], targets: List[Dict[str, Tensor]]) -> Dict[str, Tensor]:
        """Return weighted loss components for final (and optional auxiliary) decoder outputs."""
        device = outputs["pred_pairs"].device
        total_gt_pairs = sum(t["pairs"].shape[0] for t in targets)
        normalizer = torch.tensor(total_gt_pairs, dtype=torch.float, device=device).clamp_min(1.0)

        indices = self.matcher(outputs, targets)
        losses = {
            name: self._loss_fns[name](outputs, targets, indices, normalizer) * self.weight_dict[name]
            for name in self.losses
        }

        for layer_idx, aux_outputs in enumerate(outputs.get("aux_outputs", [])):
            aux_indices = self.matcher(aux_outputs, targets)
            for name in self.losses:
                losses[f"{name}_{layer_idx}"] = (
                    self._loss_fns[name](aux_outputs, targets, aux_indices, normalizer)
                    * self.weight_dict[name]
                )
        return losses

    def _existence_loss(
        self,
        outputs: Dict[str, Tensor],
        targets: List[Dict[str, Tensor]],
        indices: List[Tuple[Tensor, Tensor]],
        num_pairs: Tensor,
    ) -> Tensor:
        pred_exist = outputs["pred_exist"]
        _, num_queries = pred_exist.shape

        target_exist = torch.zeros_like(pred_exist)
        src_idx = self._flatten_src_indices(indices, pred_exist.device)
        if src_idx[0].numel() > 0:
            target_exist[src_idx] = 1.0

        # Per-sample class balancing keeps negative-only samples well-conditioned.
        pos_count = target_exist.sum(dim=1)
        neg_count = num_queries - pos_count
        w_neg = torch.where(
            pos_count > 0,
            pos_count / (neg_count + 1e-6),
            torch.ones_like(pos_count),
        )
        weights = torch.ones_like(pred_exist)
        neg_mask = target_exist == 0
        weights[neg_mask] = w_neg.unsqueeze(1).expand_as(weights)[neg_mask]

        loss = F.binary_cross_entropy_with_logits(
            pred_exist, target_exist, weight=weights, reduction="none"
        )
        return loss.sum() / num_pairs

    def _reconstruction_loss(
        self,
        outputs: Dict[str, Tensor],
        targets: List[Dict[str, Tensor]],
        indices: List[Tuple[Tensor, Tensor]],
        num_pairs: Tensor,
    ) -> Tensor:
        src_idx = self._flatten_src_indices(indices, outputs["pred_pairs"].device)
        if src_idx[0].numel() == 0:
            return outputs["pred_pairs"].sum() * 0.0

        src_pairs = outputs["pred_pairs"][src_idx]
        target_pairs = torch.cat(
            [t["pairs"][tgt_idx] for t, (_, tgt_idx) in zip(targets, indices, strict=True)], dim=0
        )
        return F.mse_loss(src_pairs, target_pairs, reduction="sum") / num_pairs

    def _diagonal_loss(
        self,
        outputs: Dict[str, Tensor],
        targets: List[Dict[str, Tensor]],
        indices: List[Tuple[Tensor, Tensor]],
        num_pairs: Tensor,
    ) -> Tensor:
        pred_pairs = outputs["pred_pairs"]
        src_idx = self._flatten_src_indices(indices, pred_pairs.device)

        unmatched_mask = torch.ones(pred_pairs.shape[:2], dtype=torch.bool, device=pred_pairs.device)
        unmatched_mask[src_idx] = False
        unmatched = pred_pairs[unmatched_mask]
        if unmatched.numel() == 0:
            return pred_pairs.sum() * 0.0

        persistence = unmatched[:, 1] - unmatched[:, 0]
        return (persistence**2).sum() / num_pairs

    def _wasserstein2_loss(
        self,
        outputs: Dict[str, Tensor],
        targets: List[Dict[str, Tensor]],
        indices: List[Tuple[Tensor, Tensor]],
        num_pairs: Tensor,
    ) -> Tensor:
        pred_pairs = outputs["pred_pairs"]
        loss_sum = pred_pairs.new_tensor(0.0)

        for b in range(pred_pairs.shape[0]):
            preds = pred_pairs[b]
            gt = targets[b]["pairs"].to(preds.device)
            n, m = preds.shape[0], gt.shape[0]
            if n == 0 and m == 0:
                continue

            pair_cost = (
                torch.cdist(gt, preds, p=2) ** 2
                if (m > 0 and n > 0)
                else pred_pairs.new_zeros((m, n))
            )
            gt_diag = 0.5 * (gt[:, 1] - gt[:, 0]) ** 2 if m > 0 else pred_pairs.new_zeros((0,))
            pred_diag = 0.5 * (preds[:, 1] - preds[:, 0]) ** 2 if n > 0 else pred_pairs.new_zeros((0,))

            big = pred_pairs.new_zeros((m + n, m + n))
            if m > 0 and n > 0:
                big[:m, :n] = pair_cost
            if m > 0:
                big[:m, n : n + m] = torch.diag(gt_diag)
            if n > 0:
                big[m : m + n, :n] = torch.diag(pred_diag)

            # Forbid off-diagonal matches to diagonal projections during Hungarian matching.
            cost_np = big.detach().cpu().numpy().copy()
            if m > 0:
                cost_np[:m, n : n + m][~torch.eye(m, dtype=torch.bool).numpy()] = float("inf")
            if n > 0:
                cost_np[m : m + n, :n][~torch.eye(n, dtype=torch.bool).numpy()] = float("inf")

            row, col = linear_sum_assignment(cost_np)
            row_t = torch.as_tensor(row, dtype=torch.long, device=preds.device)
            col_t = torch.as_tensor(col, dtype=torch.long, device=preds.device)
            loss_sum = loss_sum + big[row_t, col_t].sum()

        return loss_sum / num_pairs

    @staticmethod
    def _flatten_src_indices(
        indices: List[Tuple[Tensor, Tensor]], device: torch.device
    ) -> Tuple[Tensor, Tensor]:
        non_empty = [(i, src) for i, (src, _) in enumerate(indices) if src.numel() > 0]
        if not non_empty:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty

        batch_idx = torch.cat([torch.full_like(src, i) for i, src in non_empty])
        src_idx = torch.cat([src for _, src in non_empty])
        return batch_idx, src_idx
