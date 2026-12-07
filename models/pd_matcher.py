"""Hungarian bipartite matcher between predicted and target persistence pairs."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn

try:
    from torch_linear_assignment import assignment_to_indices, batch_linear_assignment
except ImportError:
    batch_linear_assignment = None
    assignment_to_indices = None


class HungarianMatcherPersistence(nn.Module):
    """Compute minimum-cost one-to-one assignments between target and predicted pairs."""

    def __init__(
        self,
        cost_coord: float,
        cost_no_exist: float,
        use_exist_in_assignment: bool,
        use_cpu: bool,
    ):
        super().__init__()
        if cost_coord < 0 or cost_no_exist < 0:
            raise ValueError(
                f"Matcher costs must be non-negative, got cost_coord={cost_coord}, cost_no_exist={cost_no_exist}."
            )
        if cost_coord == 0 and not (use_exist_in_assignment and cost_no_exist > 0):
            raise ValueError(
                "At least one active assignment cost term must be strictly positive."
            )
        if not use_cpu and (batch_linear_assignment is None or assignment_to_indices is None):
            raise ImportError("torch_linear_assignment is required when use_cpu=False.")

        self.cost_coord = cost_coord
        self.cost_no_exist = cost_no_exist
        self.use_exist_in_assignment = use_exist_in_assignment
        self.use_cpu = use_cpu

    @torch.no_grad()
    def forward(
        self, outputs: Dict[str, Tensor], targets: List[Dict[str, Tensor]]
    ) -> List[Tuple[Tensor, Tensor]]:
        """Return ``(pred_idx, gt_idx)`` index pairs for each sample in the batch."""
        out_pairs = outputs["pred_pairs"]
        out_exist_logits = outputs.get("pred_exist")
        device = out_pairs.device
        indices: List[Tuple[Tensor, Tensor]] = []

        for sample_idx in range(out_pairs.shape[0]):
            gt_pairs = targets[sample_idx]["pairs"]
            pred_pairs = out_pairs[sample_idx]
            n_gt, n_pred = gt_pairs.shape[0], pred_pairs.shape[0]

            if n_gt == 0 or n_pred == 0:
                empty = torch.empty(0, dtype=torch.long, device=device)
                indices.append((empty, empty))
                continue

            cost = self.cost_coord * (torch.cdist(gt_pairs, pred_pairs, p=2) ** 2)
            if self.use_exist_in_assignment and out_exist_logits is not None:
                exist_prob = torch.sigmoid(out_exist_logits[sample_idx]).unsqueeze(0)
                cost = cost + self.cost_no_exist * (1.0 - exist_prob)

            if self.use_cpu:
                gt_idx, pred_idx = linear_sum_assignment(cost.cpu().numpy())
            else:
                assignment = batch_linear_assignment(cost.unsqueeze(0))
                gt_idx, pred_idx = assignment_to_indices(assignment)
                gt_idx = gt_idx.squeeze(0)
                pred_idx = pred_idx.squeeze(0)

            indices.append(
                (
                    torch.as_tensor(pred_idx, dtype=torch.long, device=device),
                    torch.as_tensor(gt_idx, dtype=torch.long, device=device),
                )
            )
        return indices
