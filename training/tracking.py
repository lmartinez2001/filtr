"""Logging configuration and experiment tracking backends (local default and W&B)."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Iterable, Optional

from omegaconf import DictConfig, OmegaConf

try:
    import wandb
except ImportError:
    wandb = None

logger = logging.getLogger(__name__)
VALID_WANDB_MODES = frozenset({"online", "offline", "disabled"})


def configure_logging(level: int = logging.INFO) -> None:
    """Initialize concise timestamped console logging once per process."""
    root_logger = logging.getLogger()
    if root_logger.handlers:
        root_logger.setLevel(level)
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


class StepLogger:
    """Incrementally log per-batch training metrics under ``train_step/*``."""

    def __init__(self, run_logger):
        self.global_step = 0
        self.run_logger = run_logger

    def __call__(self, stats: Dict[str, float]) -> None:
        self.run_logger.log({f"train_step/{k}": v for k, v in stats.items()}, step=self.global_step)
        self.global_step += 1


class DefaultLogger:
    """No-op experiment logger used when external tracking is disabled."""

    def __init__(self) -> None:
        self.summary: Dict[str, Any] = {}

    def log(self, payload: dict, step: Optional[int] = None, commit: bool = True) -> None:
        return None

    def image(self, figure):
        return figure

    def finish(self) -> None:
        return None


class WandbLogger:
    """Weights & Biases experiment logger with environment-variable fallbacks."""

    def __init__(
        self,
        project: Optional[str],
        config: dict,
        run_name: str,
        entity: Optional[str] = None,
        group: Optional[str] = None,
        tags: Optional[Iterable[str]] = None,
        notes: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> None:
        if wandb is None:
            raise ImportError(
                "Weights & Biases is not installed. Install `wandb` or set logger=default."
            )

        resolved_mode = mode or os.environ.get("WANDB_MODE")
        if resolved_mode is not None and resolved_mode not in VALID_WANDB_MODES:
            raise ValueError(
                f"Invalid W&B mode '{resolved_mode}'; expected one of {sorted(VALID_WANDB_MODES)}."
            )

        init_kwargs: Dict[str, Any] = {
            "project": project or os.environ.get("WANDB_PROJECT") or "FILTR",
            "config": config,
            "name": run_name,
        }
        resolved_entity = entity or os.environ.get("WANDB_ENTITY")
        if resolved_entity:
            init_kwargs["entity"] = resolved_entity
        if group:
            init_kwargs["group"] = group
        if tags:
            init_kwargs["tags"] = list(tags)
        if notes:
            init_kwargs["notes"] = notes
        if resolved_mode:
            init_kwargs["mode"] = resolved_mode

        self.run = wandb.init(**init_kwargs)
        self.summary = self.run.summary

    def log(self, payload: dict, step: Optional[int] = None, commit: bool = True) -> None:
        wandb.log(payload, step=step, commit=commit)

    def image(self, figure):
        return wandb.Image(figure)

    def finish(self) -> None:
        wandb.finish()


def build_logger(cfg: DictConfig):
    """Instantiate the configured experiment tracker from ``cfg.logger``."""
    logger_name = cfg.logger.name
    if logger_name == "default":
        logger.info("Using default logger (no external tracking).")
        return DefaultLogger()
    if logger_name == "wandb":
        return WandbLogger(
            project=cfg.logger.get("project", None),
            config=OmegaConf.to_container(cfg, resolve=True),
            run_name=cfg.exp_name,
            entity=cfg.logger.get("entity", None),
            group=cfg.logger.get("group", None),
            tags=cfg.logger.get("tags", None),
            notes=cfg.logger.get("notes", None),
            mode=cfg.logger.get("mode", None),
        )
    raise ValueError(f"Unknown logger type '{logger_name}'; expected 'default' or 'wandb'.")
