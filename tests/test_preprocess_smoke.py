import json
import subprocess
import sys
from pathlib import Path


def test_create_splits_cli_generates_json_manifests(toy_dataset_root):
    output_dir = toy_dataset_root / "generated_manifests"
    script_path = Path("preprocess/datasets/create_splits.py")

    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--diagram_dir",
            str(toy_dataset_root / "diagrams"),
            "--pcd_dir",
            str(toy_dataset_root / "pcd"),
            "--tokens_dir",
            str(toy_dataset_root / "tokens"),
            "--split_dir",
            str(toy_dataset_root / "splits"),
            "--output_dir",
            str(output_dir),
            "--output_suffix",
            "_out2048_in1024_pbert",
        ],
        check=True,
        cwd=Path.cwd(),
    )

    train_manifest = output_dir / "train_out2048_in1024_pbert.json"
    val_manifest = output_dir / "val_out2048_in1024_pbert.json"

    assert train_manifest.exists()
    assert val_manifest.exists()

    train_records = json.loads(train_manifest.read_text(encoding="utf-8"))
    val_records = json.loads(val_manifest.read_text(encoding="utf-8"))

    assert len(train_records) == 2
    assert len(val_records) == 1
    assert Path(train_records[0]["pcd_path"]).exists()
    assert Path(train_records[0]["diagram_path"]).exists()
    assert Path(train_records[0]["tokens_path"]).exists()


def test_create_splits_cli_supports_portable_relative_paths(toy_dataset_root):
    script_path = Path("preprocess/datasets/create_splits.py")
    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--diagram_dir",
            str(toy_dataset_root / "diagrams"),
            "--pcd_dir",
            str(toy_dataset_root / "pcd"),
            "--split_dir",
            str(toy_dataset_root / "splits"),
            "--output_dir",
            str(toy_dataset_root),
            "--relative_to",
            str(toy_dataset_root),
            "--output_suffix",
            "_portable",
            "--overwrite",
        ],
        check=True,
        cwd=Path.cwd(),
    )

    records = json.loads((toy_dataset_root / "train_portable.json").read_text(encoding="utf-8"))
    assert not Path(records[0]["pcd_path"]).is_absolute()
    assert (toy_dataset_root / records[0]["pcd_path"]).exists()
    assert (toy_dataset_root / records[0]["diagram_path"]).exists()


def test_pc_norm_supports_numpy_and_torch():
    import numpy as np
    import torch

    from datasets.utils import pc_norm

    pts_np = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 3.0], [2.0, 4.0, 3.0]], dtype=np.float32)
    norm_np = pc_norm(pts_np)
    assert isinstance(norm_np, np.ndarray)
    assert np.max(np.linalg.norm(norm_np, axis=1)) <= 1.0 + 1e-6

    pts_t = torch.from_numpy(pts_np)
    norm_t = pc_norm(pts_t)
    assert isinstance(norm_t, torch.Tensor)
    assert torch.max(torch.norm(norm_t, dim=1)).item() <= 1.0 + 1e-6

    zeros_np = np.zeros((4, 3), dtype=np.float32)
    assert np.all(np.isfinite(pc_norm(zeros_np)))


def test_topology_and_backbone_preprocess_cli_smoke(toy_dataset_root):
    import numpy as np

    alpha_out = toy_dataset_root / "alpha_out"
    rips_out = toy_dataset_root / "rips_out"
    single_split = toy_dataset_root / "single_split.txt"
    single_split.write_text("sample_0\n", encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            "preprocess/topology/compute_alpha_diagrams.py",
            "--pcd_dir",
            str(toy_dataset_root / "pcd"),
            "--output_dir",
            str(alpha_out),
            "--n_points",
            "6",
            "--rescale",
            "--rescale_mode",
            "dataset",
            "--n_workers",
            "1",
        ],
        check=True,
        cwd=Path.cwd(),
    )
    assert len(list(alpha_out.glob("*.npz"))) == 3
    sample_alpha = np.load(alpha_out / "sample_0.npz")
    assert {"pd0", "pd1", "pd2"} <= set(sample_alpha.files)

    subprocess.run(
        [
            sys.executable,
            "preprocess/topology/compute_rips_diagrams.py",
            "--pcd_dir",
            str(toy_dataset_root / "pcd"),
            "--output_dir",
            str(rips_out),
            "--split_file",
            str(single_split),
            "--n_points",
            "6",
            "--max_edge_length",
            "1.0",
            "--sparse",
            "0.1",
            "--rescale",
            "--n_workers",
            "1",
        ],
        check=True,
        cwd=Path.cwd(),
    )
    assert (rips_out / "sample_0.npz").exists()

    for backbone in ("pbert", "pmae", "pcpmae", "pgpt", "p2vec"):
        subprocess.run(
            [
                sys.executable,
                "preprocess/features_extraction/extract_backbone_features.py",
                "--backbone",
                backbone,
                "--pcd_dir",
                str(toy_dataset_root / "pcd"),
                "--output_dir",
                str(toy_dataset_root / "feats"),
                "--in_points",
                "4",
                "--out_points",
                "2048",
                "--dry_run",
            ],
            check=True,
            cwd=Path.cwd(),
        )

    subprocess.run(
        [sys.executable, "preprocess/download_checkpoints.py", "--list"],
        check=True,
        cwd=Path.cwd(),
    )
