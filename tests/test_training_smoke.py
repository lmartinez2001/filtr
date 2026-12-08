import json
import subprocess
import sys

import torch
import yaml
from torch.utils.data import DataLoader

from datasets import TokenPersistenceDataset
from models import FILTR, SetCriterion, Transformer
from training import NonFiniteLossError, evaluate, save_checkpoint, train_one_epoch


class DummyMatcher:
    def __call__(self, outputs, targets):
        indices = []
        num_queries = outputs["pred_pairs"].shape[1]
        device = outputs["pred_pairs"].device
        for target in targets:
            n = min(target["pairs"].shape[0], num_queries)
            idx = torch.arange(n, dtype=torch.long, device=device)
            indices.append((idx, idx))
        return indices


def _make_token_setup(toy_dataset_root):
    dataset = TokenPersistenceDataset(
        root=str(toy_dataset_root),
        split="train",
        index_filename="train.json",
        token_key="patch_tokens",
        pos_embed_key="patch_pos_embeddings",
        diagram_key="pd1",
        quantile_alpha=1.0,
        block_features_key="layer_features",
        use_intermediate_blocks=False,
        backbone="pbert",
        n_blocks=12,
    )
    loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=dataset.collate_fn)
    model = FILTR(
        decoder=Transformer(
            d_model=16, nhead=4, num_decoder_layers=1, dim_feedforward=32,
            dropout=0.0, activation="relu", normalize_before=True, return_intermediate_dec=False,
        ),
        num_queries=4,
        in_feature_dim=16,
        aux_loss=False,
        use_layer_norm_adapter=False,
    )
    criterion = SetCriterion(
        matcher=DummyMatcher(),
        weight_dict={"existence": 0.1, "recon": 1.0, "diag": 0.1},
        losses=["existence", "recon", "diag"],
    )
    return dataset, loader, model, criterion


def test_train_evaluate_and_eval_cli_smoke(toy_dataset_root, tmp_path):
    _, loader, model, criterion = _make_token_setup(toy_dataset_root)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    logged = []

    train_stats = train_one_epoch(
        model, criterion, loader, optimizer, None, torch.device("cpu"), 0, 0.0, logged.append
    )
    assert torch.isfinite(torch.tensor(train_stats["total_loss"])) and logged

    val_stats, figs = evaluate(model, criterion, loader, torch.device("cpu"), max_n_figs=1)
    assert "total_loss" in val_stats and len(figs) == 1

    # Save checkpoint + config.yaml and run eval.py CLI end-to-end
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    ckpt_path = exp_dir / "best.pth"
    save_checkpoint(ckpt_path, model, optimizer, None, 0, 1, "total_loss", "min", val_stats["total_loss"])

    cfg = {
        "device": "cpu",
        "model": {
            "is_end2end": False,
            "network": {
                "_target_": "models.filtr.FILTR",
                "num_queries": 4,
                "in_feature_dim": 16,
                "aux_loss": False,
                "use_layer_norm_adapter": False,
                "decoder": {
                    "_target_": "models.pd_transformer.Transformer",
                    "d_model": 16,
                    "nhead": 4,
                    "num_decoder_layers": 1,
                    "dim_feedforward": 32,
                    "dropout": 0.0,
                    "activation": "relu",
                    "normalize_before": True,
                    "return_intermediate_dec": False,
                },
            },
        },
        "dataset": {
            "val": {
                "_target_": "datasets.TokenPersistenceDataset",
                "root": str(toy_dataset_root),
                "split": "val",
                "index_filename": "val.json",
                "token_key": "patch_tokens",
                "pos_embed_key": "patch_pos_embeddings",
                "diagram_key": "pd1",
                "quantile_alpha": 1.0,
                "block_features_key": "layer_features",
                "use_intermediate_blocks": False,
                "backbone": "pbert",
                "n_blocks": 12,
            }
        },
        "training": {"batch_size": 2},
    }
    (exp_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out_json = exp_dir / "metrics.json"

    subprocess.run(
        [sys.executable, "eval.py", "--checkpoint", str(ckpt_path), "--device", "cpu", "--output_json", str(out_json)],
        check=True,
    )
    metrics = json.loads(out_json.read_text(encoding="utf-8"))
    assert metrics["n_samples"] == 1
    assert {"w1_l2", "w1_l2_raw", "w2", "bottleneck", "pie", "w2_raw", "bottleneck_raw"} <= set(metrics)


def test_train_one_epoch_raises_on_non_finite_loss(toy_dataset_root):
    import pytest

    _, loader, model, _ = _make_token_setup(toy_dataset_root)

    class NaNCriterion(torch.nn.Module):
        def forward(self, outputs, targets):
            return {"recon": outputs["pred_pairs"].sum() * float("nan")}

    with pytest.raises(NonFiniteLossError):
        train_one_epoch(
            model, NaNCriterion(), loader, torch.optim.SGD(model.parameters(), lr=1e-3),
            None, torch.device("cpu"), 0, 0.0, lambda _: None,
        )
