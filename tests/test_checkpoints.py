from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from train import (
    build_logger,
    build_scheduler,
    load_best_metric,
    load_checkpoint,
    prune_periodic_checkpoints,
    save_checkpoint,
)
from util.logging_utils import DefaultLogger


def test_save_and_load_checkpoint_restores_training_state(tmp_path):
    checkpoint_path = tmp_path / "last.pth"
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)

    save_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=4,
        global_step=12,
        best_metric_name="total_loss",
        best_mode="min",
        best_metric_value=0.25,
    )

    restored_model = torch.nn.Linear(2, 1)
    restored_optimizer = torch.optim.SGD(restored_model.parameters(), lr=0.1)
    restored_scheduler = torch.optim.lr_scheduler.StepLR(
        restored_optimizer,
        step_size=1,
    )
    step_logger = SimpleNamespace(global_step=0)

    start_epoch = load_checkpoint(
        checkpoint_path=checkpoint_path,
        model=restored_model,
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
        step_logger=step_logger,
        device=torch.device("cpu"),
        weights_only=False,
        strict=True,
    )

    assert start_epoch == 5
    assert step_logger.global_step == 12
    for original, restored in zip(model.parameters(), restored_model.parameters()):
        assert torch.equal(original, restored)


def test_load_checkpoint_weights_only_does_not_resume_epoch_or_step(tmp_path):
    checkpoint_path = tmp_path / "weights.pth"
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    save_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        epoch=4,
        global_step=12,
        best_metric_name="total_loss",
        best_mode="min",
        best_metric_value=0.25,
    )

    restored_model = torch.nn.Linear(2, 1)
    restored_optimizer = torch.optim.SGD(restored_model.parameters(), lr=0.1)
    step_logger = SimpleNamespace(global_step=0)

    start_epoch = load_checkpoint(
        checkpoint_path=checkpoint_path,
        model=restored_model,
        optimizer=restored_optimizer,
        scheduler=None,
        step_logger=step_logger,
        device=torch.device("cpu"),
        weights_only=True,
        strict=True,
    )

    assert start_epoch == 0
    assert step_logger.global_step == 0
    for original, restored in zip(model.parameters(), restored_model.parameters()):
        assert torch.equal(original, restored)


def test_load_checkpoint_missing_file_raises(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        load_checkpoint(
            checkpoint_path=tmp_path / "missing.pth",
            model=model,
            optimizer=optimizer,
            scheduler=None,
            step_logger=SimpleNamespace(global_step=0),
            device=torch.device("cpu"),
            weights_only=False,
            strict=True,
        )


def test_load_best_metric_prefers_best_checkpoint_when_present(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    last_path = tmp_path / "last.pth"
    best_path = tmp_path / "best.pth"

    save_checkpoint(
        checkpoint_path=last_path,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        epoch=1,
        global_step=3,
        best_metric_name="total_loss",
        best_mode="min",
        best_metric_value=0.50,
    )
    save_checkpoint(
        checkpoint_path=best_path,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        epoch=2,
        global_step=6,
        best_metric_name="total_loss",
        best_mode="min",
        best_metric_value=0.25,
    )

    assert load_best_metric(last_path) == 0.25


def test_prune_periodic_checkpoints_keeps_last_n_and_preserves_special_files(tmp_path):
    for name in (
        "last.pth",
        "best.pth",
        "checkpoint0000.pth",
        "checkpoint0010.pth",
        "checkpoint0020.pth",
        "checkpoint0030.pth",
    ):
        (tmp_path / name).write_bytes(b"ckpt")

    removed = prune_periodic_checkpoints(tmp_path, keep_last_n=2)
    assert [p.name for p in removed] == ["checkpoint0000.pth", "checkpoint0010.pth"]
    remaining = sorted(p.name for p in tmp_path.iterdir())
    assert remaining == ["best.pth", "checkpoint0020.pth", "checkpoint0030.pth", "last.pth"]

    removed_all = prune_periodic_checkpoints(tmp_path, keep_last_n=0)
    assert len(removed_all) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best.pth", "last.pth"]


def test_build_logger_default_and_unknown():
    default_cfg = OmegaConf.create({"logger": {"name": "default"}, "exp_name": "smoke"})
    assert isinstance(build_logger(default_cfg), DefaultLogger)

    bad_cfg = OmegaConf.create({"logger": {"name": "unknown"}, "exp_name": "smoke"})
    with pytest.raises(ValueError, match="Unknown logger type"):
        build_logger(bad_cfg)


def test_build_scheduler_handles_short_runs_and_no_warmup():
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

    cfg_short = OmegaConf.create(
        {
            "training": {"epochs": 2},
            "scheduler": {
                "type": "cosine",
                "warmup_epochs": 5,
                "start_factor": 0.1,
                "eta_min": 1e-6,
            },
        }
    )
    sched = build_scheduler(optimizer, cfg_short, steps_per_epoch=2)
    assert sched is not None
    optimizer.step()
    sched.step()

    cfg_no_warmup = OmegaConf.create(
        {
            "training": {"epochs": 3},
            "scheduler": {
                "type": "cosine",
                "warmup_epochs": 0,
                "start_factor": 0.1,
                "eta_min": 1e-6,
            },
        }
    )
    sched_cos = build_scheduler(optimizer, cfg_no_warmup, steps_per_epoch=2)
    assert sched_cos is not None
    optimizer.step()
    sched_cos.step()
