import pytest
import torch
from omegaconf import OmegaConf

from training import (
    DefaultLogger,
    audit_model_complexity,
    build_logger,
    build_scheduler,
    load_checkpoint,
    prune_periodic_checkpoints,
    save_checkpoint,
)


def test_save_and_load_checkpoint_restores_full_state_and_best_metric(tmp_path):
    last_path = tmp_path / "last.pth"
    best_path = tmp_path / "best.pth"
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)

    save_checkpoint(last_path, model, optimizer, scheduler, 4, 12, "total_loss", "min", 0.50)
    save_checkpoint(best_path, model, optimizer, scheduler, 3, 9, "total_loss", "min", 0.25)

    restored = torch.nn.Linear(2, 1)
    restored_opt = torch.optim.SGD(restored.parameters(), lr=0.1)
    restored_sched = torch.optim.lr_scheduler.StepLR(restored_opt, step_size=1)

    resume = load_checkpoint(
        last_path, restored, restored_opt, restored_sched, torch.device("cpu"),
        weights_only=False, strict=True,
        expected_best_metric_name="total_loss", expected_best_mode="min",
    )
    assert resume.start_epoch == 5
    assert resume.global_step == 12
    assert resume.best_metric_value == 0.25
    for orig, new in zip(model.parameters(), restored.parameters(), strict=True):
        assert torch.equal(orig, new)

    # Metric mismatch resets best_metric_value safely
    resume_mismatch = load_checkpoint(
        last_path, restored, restored_opt, restored_sched, torch.device("cpu"),
        weights_only=False, strict=True,
        expected_best_metric_name="recon", expected_best_mode="min",
    )
    assert resume_mismatch.best_metric_value is None


def test_load_checkpoint_weights_only_and_missing_file(tmp_path):
    ckpt_path = tmp_path / "weights.pth"
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    save_checkpoint(ckpt_path, model, optimizer, None, 4, 12, "total_loss", "min", 0.25)

    restored = torch.nn.Linear(2, 1)
    resume = load_checkpoint(
        ckpt_path, restored, torch.optim.SGD(restored.parameters(), lr=0.1),
        None, torch.device("cpu"), weights_only=True, strict=True,
    )
    assert resume.start_epoch == 0 and resume.global_step == 0 and resume.best_metric_value is None

    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        load_checkpoint(
            tmp_path / "missing.pth", restored, optimizer, None,
            torch.device("cpu"), weights_only=False, strict=True,
        )


def test_prune_periodic_checkpoints_keeps_last_n_and_preserves_special_files(tmp_path):
    for name in ("last.pth", "best.pth", "checkpoint0000.pth", "checkpoint0010.pth", "checkpoint0020.pth", "checkpoint0030.pth"):
        (tmp_path / name).write_bytes(b"ckpt")

    removed = prune_periodic_checkpoints(tmp_path, keep_last_n=2)
    assert [p.name for p in removed] == ["checkpoint0000.pth", "checkpoint0010.pth"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best.pth", "checkpoint0020.pth", "checkpoint0030.pth", "last.pth"]

    prune_periodic_checkpoints(tmp_path, keep_last_n=0)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best.pth", "last.pth"]

    with pytest.raises(ValueError, match="keep_last_n"):
        prune_periodic_checkpoints(tmp_path, keep_last_n=-1)


def test_build_logger_scheduler_and_complexity_audit():
    assert isinstance(build_logger(OmegaConf.create({"logger": {"name": "default"}, "exp_name": "s"})), DefaultLogger)
    with pytest.raises(ValueError, match="Unknown logger"):
        build_logger(OmegaConf.create({"logger": {"name": "unknown"}, "exp_name": "s"}))

    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    for warmup in (0, 5):
        cfg = OmegaConf.create({
            "training": {"epochs": 2},
            "scheduler": {"type": "cosine", "warmup_epochs": warmup, "start_factor": 0.1, "eta_min": 1e-6},
        })
        sched = build_scheduler(optimizer, cfg, steps_per_epoch=2)
        optimizer.step()
        sched.step()

    assert build_scheduler(optimizer, OmegaConf.create({"training": {"epochs": 2}, "scheduler": {"type": "none"}}), 2) is None

    flops, params = audit_model_complexity(model, torch.randn(1, 4))
    assert params == 10
    assert flops is None or flops > 0


def test_backbone_checkpoint_registry_has_hf_paths_and_sha256(tmp_path):
    from backbones import BACKBONE_SPECS, CHECKPOINT_SPECS
    from preprocess.download_checkpoints import select_specs, verify_checkpoints

    assert {spec.backbone for spec in CHECKPOINT_SPECS} == set(BACKBONE_SPECS)
    for spec in CHECKPOINT_SPECS:
        assert spec.hf_path.startswith("backbones/")
        assert spec.sha256 is not None and len(spec.sha256) == 64

    pmae_specs = select_specs(["pmae"])
    assert len(pmae_specs) == 1 and pmae_specs[0].filename == "pointmae_pretrain.pth"
    (tmp_path / "pointmae_pretrain.pth").write_bytes(b"corrupted")
    assert verify_checkpoints(tmp_path, pmae_specs) == 1


def test_load_checkpoint_handles_numpy_scalar_metadata(tmp_path):
    import numpy as np

    ckpt_path = tmp_path / "legacy_meta.pth"
    model = torch.nn.Linear(2, 1)
    torch.save({"model": model.state_dict(), "best_metric_value": np.float64(0.12)}, ckpt_path)
    restored = torch.nn.Linear(2, 1)
    resume = load_checkpoint(
        ckpt_path, restored, torch.optim.SGD(restored.parameters(), lr=0.1),
        None, torch.device("cpu"), weights_only=True, strict=True,
    )
    assert resume.start_epoch == 0
