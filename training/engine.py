"""Unified training and evaluation loops for both feature-based and end-to-end FILTR models."""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import torch
from torch.nn import Module
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from .plotting import plot_persistence_diagrams

logger = logging.getLogger(__name__)


class NonFiniteLossError(RuntimeError):
    """Raised when training encounters NaN or infinite loss values."""


def forward_batch(model: Module, batch: Dict[str, object], device: torch.device) -> Dict[str, torch.Tensor]:
    """Run one forward pass for either a token batch or a raw point-cloud batch."""
    if "pcd" in batch:
        return model(batch["pcd"].to(device))
    if "tokens" in batch and "pos_embeddings" in batch:
        return model(
            features=batch["tokens"].to(device),
            pos=batch["pos_embeddings"].to(device),
        )
    raise ValueError(
        f"Batch must contain either 'pcd' or ('tokens', 'pos_embeddings'); got keys {sorted(batch)}."
    )


def train_one_epoch(
    model: Module,
    criterion: Module,
    data_loader: Iterable,
    optimizer: Optimizer,
    scheduler: Optional[_LRScheduler],
    device: torch.device,
    epoch: int,
    max_norm: float,
    log_batch_metrics: Callable[[Dict[str, float]], None],
) -> Dict[str, float]:
    """Train ``model`` for one epoch and return mean per-batch loss metrics."""
    model.train()
    criterion.train()

    n_batches = len(data_loader)
    meters: Dict[str, float] = defaultdict(float)

    for batch in tqdm(data_loader, desc=f"Epoch {epoch + 1}", unit="batch", total=n_batches):
        targets = [{"pairs": pairs.to(device)} for pairs in batch["pairs"]]
        outputs = forward_batch(model, batch, device)
        loss_dict = criterion(outputs, targets)
        total_loss = sum(loss_dict.values())

        batch_stats = {k: v.item() for k, v in loss_dict.items()}
        batch_stats["total_loss"] = total_loss.item()

        if not math.isfinite(batch_stats["total_loss"]):
            logger.error("Non-finite loss at epoch %s: %s", epoch + 1, batch_stats)
            raise NonFiniteLossError(
                f"Non-finite loss during training at epoch {epoch + 1}: {batch_stats['total_loss']}"
            )

        optimizer.zero_grad()
        total_loss.backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        for k, v in batch_stats.items():
            meters[k] += v

        batch_stats["lr"] = optimizer.param_groups[0]["lr"]
        log_batch_metrics(batch_stats)

    return {k: v / max(1, n_batches) for k, v in meters.items()}


@torch.no_grad()
def evaluate(
    model: Module,
    criterion: Module,
    data_loader: DataLoader,
    device: torch.device,
    max_n_figs: int = 32,
) -> Tuple[Dict[str, float], List]:
    """Evaluate ``model`` on ``data_loader`` and return mean losses plus sample figures."""
    model.eval()
    criterion.eval()

    figs: List = []
    n_batches = len(data_loader)
    meters: Dict[str, float] = defaultdict(float)

    for batch in tqdm(data_loader, desc="Evaluation", unit="batch", total=n_batches):
        targets = [{"pairs": pairs.to(device)} for pairs in batch["pairs"]]
        outputs = forward_batch(model, batch, device)
        loss_dict = criterion(outputs, targets)
        total_loss = sum(loss_dict.values())

        batch_stats = {k: v.item() for k, v in loss_dict.items()}
        batch_stats["total_loss"] = total_loss.item()
        for k, v in batch_stats.items():
            meters[k] += v

        if len(figs) < max_n_figs:
            figs.append(plot_persistence_diagrams(outputs, targets, idx=0))

    return {k: v / max(1, n_batches) for k, v in meters.items()}, figs
