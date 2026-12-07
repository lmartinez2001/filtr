from __future__ import annotations

import logging
import os
from typing import Iterable, Optional

try:
    import wandb
except ImportError:
    wandb = None


def configure_logging(level: int = logging.INFO) -> None:
    root_logger = logging.getLogger()
    if root_logger.handlers:
        root_logger.setLevel(level)
        return

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


class StepLogger:
    def __init__(self, run_logger):
        self.global_step = 0
        self.run_logger = run_logger

    def __call__(self, stats: dict):
        log_payload = {f"train_step/{k}": v for k, v in stats.items()}
        self.run_logger.log(log_payload, step=self.global_step)
        self.global_step += 1


class DefaultLogger:
    def __init__(self):
        self.summary = {}

    def log(self, payload: dict, step: int | None = None, commit: bool = True):
        return None

    def image(self, figure):
        return figure

    def finish(self):
        return None


class WandbLogger:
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
    ):
        if wandb is None:
            raise ImportError(
                "Weights & Biases is not installed. Install `wandb` or set logger=default."
            )

        resolved_project = project or os.environ.get("WANDB_PROJECT") or "FILTR"
        resolved_entity = entity or os.environ.get("WANDB_ENTITY")
        resolved_mode = mode or os.environ.get("WANDB_MODE")

        init_kwargs = {
            "project": resolved_project,
            "config": config,
            "name": run_name,
        }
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

    def log(self, payload: dict, step: int | None = None, commit: bool = True):
        wandb.log(payload, step=step, commit=commit)

    def image(self, figure):
        return wandb.Image(figure)

    def finish(self):
        wandb.finish()
