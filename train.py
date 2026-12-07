"""Hydra entrypoint for training FILTR (frozen pretrained features or end-to-end baselines)."""

from __future__ import annotations

import datetime
import logging
import time
from pathlib import Path

import hydra
import torch
import yaml
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from datasets import PointCloudPersistenceDataset, TokenPersistenceDataset
from training.checkpointing import (
    initial_best_metric,
    is_better_metric,
    load_checkpoint,
    prune_periodic_checkpoints,
    save_checkpoint,
    validate_best_mode,
)
from training.engine import evaluate, train_one_epoch
from training.profiler import audit_model_complexity
from training.scheduler import build_scheduler, seed_worker, set_seed
from training.tracking import StepLogger, build_logger, configure_logging

logger = logging.getLogger(__name__)


def validate_training_config(cfg: DictConfig, train_set, val_set) -> None:
    """Validate hyperparameters and model/dataset compatibility before training starts."""
    if cfg.training.epochs < 1:
        raise ValueError(f"training.epochs must be >= 1, got {cfg.training.epochs}.")
    if cfg.training.batch_size < 1:
        raise ValueError(f"training.batch_size must be >= 1, got {cfg.training.batch_size}.")
    if cfg.training.eval_every < 0:
        raise ValueError(f"training.eval_every must be >= 0, got {cfg.training.eval_every}.")
    validate_best_mode(cfg.training.best_mode)

    keep_last_n = cfg.training.get("keep_last_n", None)
    if keep_last_n is not None and keep_last_n < 0:
        raise ValueError(f"training.keep_last_n must be >= 0 or None, got {keep_last_n}.")

    is_end2end = bool(cfg.model.get("is_end2end", False))
    expected_cls = PointCloudPersistenceDataset if is_end2end else TokenPersistenceDataset
    for split_name, ds in (("train", train_set), ("val", val_set)):
        if not isinstance(ds, expected_cls):
            raise TypeError(
                f"Model is_end2end={is_end2end} requires {expected_cls.__name__} for '{split_name}', "
                f"got {type(ds).__name__}. Select a matching `dataset=` and `model=` config."
            )


def _build_complexity_inputs(cfg: DictConfig, train_set, device: torch.device):
    sample = train_set[0]
    if cfg.model.get("is_end2end", False):
        return torch.randn(1, *sample["pcd"].shape, device=device)

    token_shape = sample["tokens"].shape
    pos_shape = sample["pos_embeddings"].shape
    if token_shape[-1] != cfg.model.network.in_feature_dim:
        raise ValueError(
            "Configured in_feature_dim does not match dataset features: "
            f"config={cfg.model.network.in_feature_dim}, dataset={token_shape[-1]}."
        )
    if pos_shape[-1] != token_shape[-1]:
        raise ValueError(
            "Token and positional embedding feature dimensions must match: "
            f"tokens={token_shape[-1]}, pos={pos_shape[-1]}."
        )
    return (
        torch.randn(1, *token_shape, device=device),
        torch.randn(1, *pos_shape, device=device),
    )


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    configure_logging()
    device = torch.device(cfg.device)
    set_seed(cfg.seed, deterministic=cfg.training.deterministic)

    train_set = instantiate(cfg.dataset.train)
    val_set = instantiate(cfg.dataset.val)
    validate_training_config(cfg, train_set, val_set)

    model = instantiate(cfg.model.network).to(device)
    criterion = instantiate(cfg.model.criterion)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay
    )

    loader_gen = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        drop_last=len(train_set) >= cfg.training.batch_size,
        collate_fn=train_set.collate_fn,
        num_workers=cfg.training.num_workers,
        worker_init_fn=seed_worker,
        generator=loader_gen,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=val_set.collate_fn,
        num_workers=cfg.training.num_workers,
        worker_init_fn=seed_worker,
        generator=loader_gen,
    )

    lr_scheduler = build_scheduler(optimizer=optimizer, cfg=cfg, steps_per_epoch=len(train_loader))
    run_logger = build_logger(cfg)
    step_logger = StepLogger(run_logger)

    best_metric_name = cfg.training.best_metric
    best_mode = cfg.training.best_mode
    best_metric_value = initial_best_metric(best_mode)
    start_epoch = 0

    if cfg.training.resume_from is not None:
        resume = load_checkpoint(
            checkpoint_path=Path(to_absolute_path(cfg.training.resume_from)),
            model=model,
            optimizer=optimizer,
            scheduler=lr_scheduler,
            device=device,
            weights_only=cfg.training.load_weights_only,
            strict=cfg.training.strict_checkpoint_load,
            expected_best_metric_name=best_metric_name,
            expected_best_mode=best_mode,
        )
        start_epoch = resume.start_epoch
        step_logger.global_step = resume.global_step
        if resume.best_metric_value is not None:
            best_metric_value = resume.best_metric_value

    output_dir = Path(cfg.output_dir) / cfg.exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.dump(OmegaConf.to_container(cfg, resolve=True), handle)

    audit_model_complexity(model=model, inputs=_build_complexity_inputs(cfg, train_set, device))
    logger.info("Using losses: %s", ", ".join(criterion.losses))
    logger.info("Starting training for %s epochs", cfg.training.epochs)

    start_time = time.time()
    total_epochs = cfg.training.epochs
    eval_every = cfg.training.eval_every
    save_every = cfg.training.get("save_every", eval_every)
    keep_last_n = cfg.training.get("keep_last_n", None)
    save_best_only = cfg.training.get("save_best_only", False)
    track_cuda_memory = device.type == "cuda"

    for epoch in range(start_epoch, total_epochs):
        if track_cuda_memory:
            torch.cuda.reset_accumulated_memory_stats(device)
        epoch_start = time.time()

        train_stats = train_one_epoch(
            model=model,
            criterion=criterion,
            data_loader=train_loader,
            optimizer=optimizer,
            scheduler=lr_scheduler,
            device=device,
            epoch=epoch,
            max_norm=cfg.training.clip_max_norm,
            log_batch_metrics=step_logger,
        )

        log_payload = {f"train_epoch/{k}": v for k, v in train_stats.items()}
        log_payload["train_epoch/epoch_duration"] = time.time() - epoch_start
        if epoch == 0 and track_cuda_memory:
            logger.info("Max memory allocated: %.2f GB", torch.cuda.max_memory_allocated(device) / (1024**3))
        run_logger.log(log_payload, step=step_logger.global_step)

        is_last_epoch = epoch == total_epochs - 1
        if (eval_every > 0 and epoch % eval_every == 0) or is_last_epoch:
            logger.info("Starting evaluation")
            val_stats, figs = evaluate(
                model=model,
                criterion=criterion,
                data_loader=val_loader,
                device=device,
            )
            run_logger.log(
                {f"val/{k}": v for k, v in val_stats.items()},
                step=step_logger.global_step,
                commit=False,
            )
            run_logger.log(
                {"val/diagrams": [run_logger.image(fig) for fig in figs]},
                step=step_logger.global_step,
            )

            current_metric = val_stats.get(best_metric_name)
            if current_metric is None:
                logger.warning("Best metric '%s' missing from validation stats.", best_metric_name)
            elif is_better_metric(current_metric, best_metric_value, best_mode):
                best_metric_value = current_metric
                save_checkpoint(
                    output_dir / "best.pth",
                    model, optimizer, lr_scheduler, epoch, step_logger.global_step,
                    best_metric_name, best_mode, best_metric_value,
                )
                logger.info("Saved new best checkpoint (%s=%.6f)", best_metric_name, best_metric_value)

        if not save_best_only:
            targets = [output_dir / "last.pth"]
            if save_every is not None and save_every > 0 and (epoch % save_every == 0 or is_last_epoch):
                targets.append(output_dir / f"checkpoint{epoch:04}.pth")
            for ckpt_path in targets:
                save_checkpoint(
                    ckpt_path,
                    model, optimizer, lr_scheduler, epoch, step_logger.global_step,
                    best_metric_name, best_mode, best_metric_value,
                )
            prune_periodic_checkpoints(output_dir, keep_last_n)

    total_time_str = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    run_logger.summary["total_training_time"] = total_time_str
    logger.info("Training finished in %s", total_time_str)
    run_logger.finish()


if __name__ == "__main__":
    main()
