"""Checkpoint serialization, resume state restoration, and periodic retention pruning."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import torch

logger = logging.getLogger(__name__)

VALID_BEST_MODES = frozenset({"min", "max"})
PERIODIC_CKPT_PATTERN = re.compile(r"^checkpoint(\d+)\.pth$")


@dataclass(frozen=True)
class ResumeState:
    start_epoch: int
    global_step: int
    best_metric_value: Optional[float]


def validate_best_mode(mode: str) -> None:
    if mode not in VALID_BEST_MODES:
        raise ValueError(f"best_mode must be one of {sorted(VALID_BEST_MODES)}, got '{mode}'.")


def initial_best_metric(mode: str) -> float:
    validate_best_mode(mode)
    return float("inf") if mode == "min" else float("-inf")


def is_better_metric(current_value: float, best_value: float, mode: str) -> bool:
    """Return True if ``current_value`` improves on ``best_value`` under ``mode``."""
    validate_best_mode(mode)
    return current_value < best_value if mode == "min" else current_value > best_value


def save_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    global_step: int,
    best_metric_name: str,
    best_mode: str,
    best_metric_value: float,
) -> None:
    """Persist model, optimizer, scheduler, and best-metric state to ``checkpoint_path``."""
    validate_best_mode(best_mode)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": scheduler.state_dict() if scheduler is not None else None,
            "lr_scheduler_type": type(scheduler).__name__ if scheduler is not None else None,
            "epoch": epoch,
            "global_step": global_step,
            "best_metric_name": best_metric_name,
            "best_metric_mode": best_mode,
            "best_metric_value": best_metric_value,
        },
        checkpoint_path,
    )


def load_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    weights_only: bool,
    strict: bool,
    expected_best_metric_name: Optional[str] = None,
    expected_best_mode: Optional[str] = None,
) -> ResumeState:
    """Restore model (and optionally full training state) from ``checkpoint_path``."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info("Loading checkpoint from %s", checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(f"Invalid checkpoint format in {checkpoint_path}: missing 'model' key.")

    model.load_state_dict(checkpoint["model"], strict=strict)
    if weights_only:
        logger.info("Loaded model weights only.")
        return ResumeState(start_epoch=0, global_step=0, best_metric_value=None)

    optimizer_state = checkpoint.get("optimizer")
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)

    scheduler_state = checkpoint.get("lr_scheduler")
    saved_sched_type = checkpoint.get("lr_scheduler_type")
    if scheduler_state is not None:
        if scheduler is None:
            logger.warning("Checkpoint has scheduler state, but scheduler is disabled; skipping.")
        elif saved_sched_type is not None and saved_sched_type != type(scheduler).__name__:
            logger.warning(
                "Checkpoint scheduler (%s) differs from current (%s); starting scheduler fresh.",
                saved_sched_type,
                type(scheduler).__name__,
            )
        else:
            try:
                scheduler.load_state_dict(scheduler_state)
            except (KeyError, ValueError) as exc:
                logger.warning("Could not restore scheduler state (%s); starting scheduler fresh.", exc)
    elif scheduler is not None:
        logger.warning("Checkpoint has no scheduler state; starting scheduler fresh.")

    best_value = checkpoint.get("best_metric_value")
    saved_name = checkpoint.get("best_metric_name")
    saved_mode = checkpoint.get("best_metric_mode")

    best_path = checkpoint_path.parent / "best.pth"
    if best_path.exists() and best_path.resolve() != checkpoint_path.resolve():
        best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        if isinstance(best_ckpt, dict) and best_ckpt.get("best_metric_value") is not None:
            best_value = best_ckpt["best_metric_value"]
            saved_name = best_ckpt.get("best_metric_name", saved_name)
            saved_mode = best_ckpt.get("best_metric_mode", saved_mode)

    if (
        expected_best_metric_name is not None
        and saved_name is not None
        and saved_name != expected_best_metric_name
    ) or (
        expected_best_mode is not None
        and saved_mode is not None
        and saved_mode != expected_best_mode
    ):
        logger.warning(
            "Resumed best metric (%s/%s) differs from config (%s/%s); resetting best tracking.",
            saved_name,
            saved_mode,
            expected_best_metric_name,
            expected_best_mode,
        )
        best_value = None

    start_epoch = int(checkpoint.get("epoch", -1)) + 1
    global_step = int(checkpoint.get("global_step", 0))
    logger.info("Resuming from epoch %s at global step %s", start_epoch, global_step)
    return ResumeState(
        start_epoch=start_epoch,
        global_step=global_step,
        best_metric_value=best_value,
    )


def prune_periodic_checkpoints(output_dir: Path, keep_last_n: Optional[int]) -> List[Path]:
    """Delete oldest ``checkpointXXXX.pth`` files beyond ``keep_last_n`` without touching ``last.pth``/``best.pth``."""
    if keep_last_n is None:
        return []
    if keep_last_n < 0:
        raise ValueError(f"keep_last_n must be >= 0 or None, got {keep_last_n}.")

    periodic = []
    for path in output_dir.iterdir():
        match = PERIODIC_CKPT_PATTERN.match(path.name)
        if match and path.is_file():
            periodic.append((int(match.group(1)), path))

    periodic.sort(key=lambda item: item[0])
    to_remove = periodic if keep_last_n == 0 else periodic[:-keep_last_n]
    removed: List[Path] = []
    for _, path in to_remove:
        path.unlink(missing_ok=True)
        removed.append(path)
    return removed
