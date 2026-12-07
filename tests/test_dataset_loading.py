import pytest
from torch.utils.data import DataLoader

from datasets import PointCloudPersistenceDataset, TokenPersistenceDataset


def test_token_dataset_loads_last_block_and_intermediate_blocks(toy_dataset_root):
    for use_intermediate in (False, True):
        dataset = TokenPersistenceDataset(
            root=str(toy_dataset_root),
            split="train",
            index_filename="train.json",
            token_key="patch_tokens",
            pos_embed_key="patch_pos_embeddings",
            diagram_key="pd1",
            quantile_alpha=1.0,
            block_features_key="layer_features",
            use_intermediate_blocks=use_intermediate,
            backbone="pbert",
            n_blocks=12,
        )
        sample = dataset[0]
        assert sample["tokens"].shape == (4, 16)
        assert sample["pos_embeddings"].shape == (4, 16)
        assert sample["pairs"].shape == (2, 2)

        batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=dataset.collate_fn)))
        assert batch["tokens"].shape == (2, 4, 16)
        assert batch["pos_embeddings"].shape == (2, 4, 16)
        assert len(batch["pairs"]) == 2


def test_point_cloud_dataset_loads_and_subsamples(toy_dataset_root):
    dataset = PointCloudPersistenceDataset(
        root=str(toy_dataset_root),
        split="train",
        index_filename="train.json",
        diagram_key="pd1",
        quantile_alpha=None,
        num_points=4,
    )
    sample = dataset[0]
    assert sample["pcd"].shape == (4, 3)
    assert sample["pairs"].shape == (2, 2)

    batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=dataset.collate_fn)))
    assert batch["pcd"].shape == (2, 4, 3)
    assert len(batch["pairs"]) == 2


def test_datasets_validate_arguments_at_boundary(toy_dataset_root):
    with pytest.raises(ValueError, match="Unknown backbone"):
        TokenPersistenceDataset(
            root=str(toy_dataset_root),
            split="train",
            index_filename="train.json",
            token_key="patch_tokens",
            pos_embed_key="patch_pos_embeddings",
            diagram_key="pd1",
            quantile_alpha=0.1,
            block_features_key="layer_features",
            use_intermediate_blocks=False,
            backbone="invalid_backbone",
        )

    with pytest.raises(ValueError, match="quantile_alpha"):
        PointCloudPersistenceDataset(
            root=str(toy_dataset_root),
            split="train",
            index_filename="train.json",
            diagram_key="pd1",
            quantile_alpha=0.0,
        )

    with pytest.raises(ValueError, match="num_points"):
        PointCloudPersistenceDataset(
            root=str(toy_dataset_root),
            split="train",
            index_filename="train.json",
            diagram_key="pd1",
            quantile_alpha=0.1,
            num_points=0,
        )
