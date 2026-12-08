"""Hungarian bipartite matcher between predicted and target persistence pairs."""

from __future__ import annotations

import atexit
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn

try:
    from torch_linear_assignment import assignment_to_indices, batch_linear_assignment
except ImportError:
    batch_linear_assignment = None
    assignment_to_indices = None

_POOLS: Dict[int, ThreadPoolExecutor] = {}


def _get_matcher_pool(num_workers: int) -> ThreadPoolExecutor:
    pool = _POOLS.get(num_workers)
    if pool is None:
        pool = ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix="hungarian")
        _POOLS[num_workers] = pool
        atexit.register(pool.shutdown, False)
    return pool


class HungarianMatcherPersistence(nn.Module):
    """Compute minimum-cost one-to-one assignments between target and predicted pairs."""

    def __init__(
        self,
        cost_coord: float,
        cost_no_exist: float,
        use_exist_in_assignment: bool,
        use_cpu: bool,
        num_workers: Optional[int] = None,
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
        resolved_workers = min(8, os.cpu_count() or 1) if num_workers is None else int(num_workers)
        if resolved_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {resolved_workers}.")

        self.cost_coord = cost_coord
        self.cost_no_exist = cost_no_exist
        self.use_exist_in_assignment = use_exist_in_assignment
        self.use_cpu = use_cpu
        self.num_workers = resolved_workers

    def _build_cost(
        self, gt_pairs: Tensor, pred_pairs: Tensor, exist_logits: Optional[Tensor]
    ) -> Tensor:
        cost = self.cost_coord * (torch.cdist(gt_pairs, pred_pairs, p=2) ** 2)
        if self.use_exist_in_assignment and exist_logits is not None:
            exist_prob = torch.sigmoid(exist_logits).unsqueeze(0)
            cost = cost + self.cost_no_exist * (1.0 - exist_prob)
        return cost

    @torch.no_grad()
    def forward(
        self, outputs: Dict[str, Tensor], targets: List[Dict[str, Tensor]]
    ) -> List[Tuple[Tensor, Tensor]]:
        """Return ``(pred_idx, gt_idx)`` index pairs for each sample in the batch."""
        out_pairs = outputs["pred_pairs"]
        out_exist_logits = outputs.get("pred_exist")
        device = out_pairs.device
        batch_size = out_pairs.shape[0]
        empty = torch.empty(0, dtype=torch.long, device=device)

        if self.use_cpu:
            indices: List[Tuple[Tensor, Tensor]] = [(empty, empty)] * batch_size
            non_empty_slots: List[int] = []
            cost_matrices: List[np.ndarray] = []

            for sample_idx in range(batch_size):
                gt_pairs = targets[sample_idx]["pairs"]
                pred_pairs = out_pairs[sample_idx]
                if gt_pairs.shape[0] == 0 or pred_pairs.shape[0] == 0:
                    continue
                exist_logits = out_exist_logits[sample_idx] if out_exist_logits is not None else None
                cost = self._build_cost(gt_pairs, pred_pairs, exist_logits)
                non_empty_slots.append(sample_idx)
                cost_matrices.append(cost.detach().to(device="cpu", dtype=torch.float64).numpy())

            if len(cost_matrices) > 1 and self.num_workers > 1:
                pool = _get_matcher_pool(self.num_workers)
                solved = list(pool.map(linear_sum_assignment, cost_matrices))
            else:
                solved = [linear_sum_assignment(mat) for mat in cost_matrices]

            for sample_idx, (gt_idx, pred_idx) in zip(non_empty_slots, solved, strict=True):
                indices[sample_idx] = (
                    torch.as_tensor(pred_idx, dtype=torch.long, device=device),
                    torch.as_tensor(gt_idx, dtype=torch.long, device=device),
                )
            return indices

        indices = []
        for sample_idx in range(batch_size):
            gt_pairs = targets[sample_idx]["pairs"]
            pred_pairs = out_pairs[sample_idx]
            if gt_pairs.shape[0] == 0 or pred_pairs.shape[0] == 0:
                indices.append((empty, empty))
                continue
            exist_logits = out_exist_logits[sample_idx] if out_exist_logits is not None else None
            cost = self._build_cost(gt_pairs, pred_pairs, exist_logits)
            assignment = batch_linear_assignment(cost.unsqueeze(0))
            gt_idx, pred_idx = assignment_to_indices(assignment)
            indices.append((pred_idx.squeeze(0).long(), gt_idx.squeeze(0).long()))
        return indices
