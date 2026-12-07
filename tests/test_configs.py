from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from datasets import PointCloudPersistenceDataset, TokenPersistenceDataset
from train import validate_training_config

CONF_DIR = str(Path("conf").resolve())


def test_main_config_references_existing_default_files():
    cfg = OmegaConf.load("conf/config.yaml")
    for default in cfg.defaults:
        if default == "_self_":
            continue
        group, name = next(iter(default.items()))
        assert (Path("conf") / group / f"{name}.yaml").exists()


def test_all_yaml_configs_parse():
    for config_path in Path("conf").rglob("*.yaml"):
        assert OmegaConf.load(config_path) is not None


@pytest.mark.parametrize(
    "dataset_name,expected_train_idx",
    [
        ("donut", "train_out2048_in1024_pbert.json"),
        ("donut_reduced", "train_out2048_in1024_pbert_reduced.json"),
        ("donut_rips", "train_out2048_in1024_pbert_rips.json"),
        ("donut_rips_reduced", "train_out2048_in1024_pbert_rips_reduced.json"),
        ("donut_end2end", "train_end2end.json"),
        ("donut_end2end_reduced", "train_end2end_reduced.json"),
        ("donut_end2end_rips_reduced", "train_end2end_rips_reduced.json"),
    ],
)
def test_hydra_dataset_variants_compose_with_expected_manifests(dataset_name, expected_train_idx):
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=["exp_name=smoke", f"dataset={dataset_name}"])
    assert cfg.dataset.train.index_filename == expected_train_idx


def test_filtr_network_and_criterion_instantiate_from_hydra():
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=["exp_name=smoke"])
    model = instantiate(cfg.model.network)
    criterion = instantiate(cfg.model.criterion)
    assert model.num_queries == 250
    assert model.decoder.d_model == 256
    assert set(criterion.losses) == {"existence", "recon", "diag"}


def test_validate_training_config_rejects_model_dataset_mismatch(toy_dataset_root):
    token_ds = TokenPersistenceDataset(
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
    )
    pcd_ds = PointCloudPersistenceDataset(
        root=str(toy_dataset_root),
        split="train",
        index_filename="train.json",
        diagram_key="pd1",
        quantile_alpha=1.0,
    )

    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        e2e_cfg = compose(config_name="config", overrides=["exp_name=smoke", "model=filtr_end2end"])
        feat_cfg = compose(config_name="config", overrides=["exp_name=smoke", "model=filtr"])

    with pytest.raises(TypeError, match="PointCloudPersistenceDataset"):
        validate_training_config(e2e_cfg, token_ds, token_ds)
    with pytest.raises(TypeError, match="TokenPersistenceDataset"):
        validate_training_config(feat_cfg, pcd_ds, pcd_ds)
