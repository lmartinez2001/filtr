"""Learning-rate scheduler construction and deterministic seeding utilities."""

from __future__ import annotations

import logging
import random

import numpy as np
import torch
from omegaconf import DictConfig
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

logger = logging.getLogger(__name__)


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: DictConfig, steps_per_epoch: int
):
    """Build per-step LR scheduler from ``cfg.scheduler`` (cosine with optional warmup, or none)."""
    sched_type = cfg.scheduler.type
    if sched_type == "none":
        logger.info("No LR scheduler configured.")
        return None
    if sched_type != "cosine":
        raise ValueError(f"Unknown scheduler type '{sched_type}'; expected 'cosine' or 'none'.")

    total_steps = cfg.training.epochs * steps_per_epoch
    if total_steps <= 0:
        raise ValueError(
            f"Cosine scheduler requires positive total_steps, got {total_steps} "
            f"(epochs={cfg.training.epochs}, steps_per_epoch={steps_per_epoch})."
        )

    warmup_steps = cfg.scheduler.warmup_epochs * steps_per_epoch
    if warmup_steps < 0:
        raise ValueError(f"warmup_epochs must be >= 0, got {cfg.scheduler.warmup_epochs}.")
    if warmup_steps == 0:
        return CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=cfg.scheduler.eta_min)
    if warmup_steps >= total_steps:
        logger.warning(
            "warmup_steps (%s) >= total_steps (%s); using linear warmup only.",
            warmup_steps,
            total_steps,
        )
        return LinearLR(
            optimizer,
            start_factor=cfg.scheduler.start_factor,
            end_factor=1.0,
            total_iters=total_steps,
        )

    warmup = LinearLR(
        optimizer,
        start_factor=cfg.scheduler.start_factor,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    cosine = CosineAnnealingLR(
        optimizer, T_max=total_steps - warmup_steps, eta_min=cfg.scheduler.eta_min
    )
    return SequentialLR(optimizer=optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs and configure cuDNN determinism."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """Seed DataLoader worker processes deterministically from PyTorch's worker seed."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
