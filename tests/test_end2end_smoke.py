from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from datasets.donut import DonutEnd2End
from engine import evaluate_end2end, train_one_epoch_end2end
from models.baselines import PointNet, PointNet2
from models.encoder import SimplePointTransformer
from models.filtr import FILTREnd2End, SetCriterion
from models.pd_matcher import HungarianMatcherPersistence
from models.pd_transformer import Transformer


def test_all_baseline_configs_instantiate():
    for name in ("pointnet", "pointnet2", "dgcnn", "repsurf"):
        cfg = OmegaConf.load(Path("conf/baseline") / f"{name}.yaml")
        backbone = instantiate(cfg)
        assert isinstance(backbone, torch.nn.Module)


def test_end2end_reduced_configs_have_consistent_manifest_names():
    alpha_cfg = OmegaConf.load("conf/dataset/donut_end2end_reduced.yaml")
    rips_cfg = OmegaConf.load("conf/dataset/donut_end2end_rips_reduced.yaml")

    assert "rips" not in alpha_cfg.train.index_filename
    assert "rips" not in alpha_cfg.val.index_filename
    assert "rips" in rips_cfg.train.index_filename
    assert "rips" in rips_cfg.val.index_filename


def test_filtr_end2end_batch_size_two_with_tensor_backbone_and_pointnet2_full():
    pts = torch.randn(2, 64, 3)

    for backbone in (
        PointNet(dropout=0.0, input_dim=3, intermediate_dim=64, feature_dim=32),
        PointNet2(in_channels=3, full=False),
        PointNet2(in_channels=3, full=True),
    ):
        # PointNet2 outputs 256 channels; PointNet outputs 32
        embed_dim = 32 if isinstance(backbone, PointNet) else 256
        model = FILTREnd2End(
            backbone=backbone,
            encoder=SimplePointTransformer(embed_dim=embed_dim, depth=1, n_heads=4),
            decoder=Transformer(
                d_model=embed_dim,
                nhead=4,
                num_decoder_layers=1,
                dim_feedforward=64,
                dropout=0.0,
                activation="relu",
                normalize_before=True,
                return_intermediate_dec=False,
            ),
            num_queries=6,
            aux_loss=False,
        )
        # Skip PointNet2 with 64 pts if SA1 requests 512 points
        test_pts = pts if isinstance(backbone, PointNet) else torch.randn(2, 512, 3)
        out = model(test_pts)
        assert out["pred_pairs"].shape == (2, 6, 2)
        assert out["pred_exist"].shape == (2, 6)
        assert torch.all(out["pred_pairs"][..., 1] > out["pred_pairs"][..., 0])


def test_train_and_evaluate_end2end_smoke(toy_dataset_root):
    dataset = DonutEnd2End(
        root=str(toy_dataset_root),
        split="train",
        index_filename="train.json",
        diagram_key="pd1",
        quantile_alpha=1.0,
        num_points=4,
    )
    assert dataset[0]["pcd"].shape == (4, 3)

    loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=dataset.collate_fn)
    model = FILTREnd2End(
        backbone=PointNet(dropout=0.0, input_dim=3, intermediate_dim=16, feature_dim=16),
        encoder=SimplePointTransformer(embed_dim=16, depth=1, n_heads=4),
        decoder=Transformer(
            d_model=16,
            nhead=4,
            num_decoder_layers=1,
            dim_feedforward=32,
            dropout=0.0,
            activation="relu",
            normalize_before=True,
            return_intermediate_dec=False,
        ),
        num_queries=4,
        aux_loss=False,
    )
    criterion = SetCriterion(
        matcher=HungarianMatcherPersistence(
            cost_coord=1.0,
            cost_no_exist=0.1,
            use_exist_in_assignment=True,
            use_cpu=True,
        ),
        weight_dict={"existence": 0.1, "recon": 1.0, "diag": 0.1},
        losses=["existence", "recon", "diag"],
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    logged = []

    train_stats = train_one_epoch_end2end(
        model=model,
        criterion=criterion,
        data_loader=loader,
        optimizer=optimizer,
        scheduler=None,
        device=torch.device("cpu"),
        epoch=0,
        max_norm=1.0,
        log_batch_metrics=logged.append,
    )
    assert "total_loss" in train_stats
    assert torch.isfinite(torch.tensor(train_stats["total_loss"]))
    assert len(logged) == 1

    val_stats, figs = evaluate_end2end(
        model=model,
        criterion=criterion,
        data_loader=loader,
        device=torch.device("cpu"),
        max_n_figs=1,
    )
    assert "total_loss" in val_stats
    assert len(figs) == 1
