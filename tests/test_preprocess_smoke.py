import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np

from preprocess.datasets.donut_webdataset import extract_samples_from_tar


def test_create_splits_cli_generates_absolute_and_portable_manifests(toy_dataset_root):
    output_dir = toy_dataset_root / "generated_manifests"
    subprocess.run(
        [
            sys.executable,
            "preprocess/datasets/create_splits.py",
            "--diagram_dir", str(toy_dataset_root / "diagrams"),
            "--pcd_dir", str(toy_dataset_root / "pcd"),
            "--tokens_dir", str(toy_dataset_root / "tokens"),
            "--split_dir", str(toy_dataset_root / "splits"),
            "--output_dir", str(output_dir),
            "--output_suffix", "_out2048_in1024_pbert",
        ],
        check=True,
    )
    train_records = json.loads((output_dir / "train_out2048_in1024_pbert.json").read_text(encoding="utf-8"))
    val_records = json.loads((output_dir / "val_out2048_in1024_pbert.json").read_text(encoding="utf-8"))
    assert len(train_records) == 2 and len(val_records) == 1
    assert Path(train_records[0]["pcd_path"]).exists()
    assert Path(train_records[0]["tokens_path"]).exists()

    subprocess.run(
        [
            sys.executable,
            "preprocess/datasets/create_splits.py",
            "--diagram_dir", str(toy_dataset_root / "diagrams"),
            "--pcd_dir", str(toy_dataset_root / "pcd"),
            "--split_dir", str(toy_dataset_root / "splits"),
            "--output_dir", str(toy_dataset_root),
            "--relative_to", str(toy_dataset_root),
            "--output_suffix", "_portable",
            "--overwrite",
        ],
        check=True,
    )
    portable = json.loads((toy_dataset_root / "train_portable.json").read_text(encoding="utf-8"))
    assert not Path(portable[0]["pcd_path"]).is_absolute()
    assert (toy_dataset_root / portable[0]["pcd_path"]).exists()


def test_topology_stats_backbone_and_checkpoint_clis_smoke(toy_dataset_root):
    alpha_out = toy_dataset_root / "alpha_out"
    rips_out = toy_dataset_root / "rips_out"
    stats_out = toy_dataset_root / "stats.npz"
    single_split = toy_dataset_root / "single_split.txt"
    single_split.write_text("sample_0\n", encoding="utf-8")

    subprocess.run(
        [
            sys.executable, "preprocess/topology/compute_alpha_diagrams.py",
            "--pcd_dir", str(toy_dataset_root / "pcd"),
            "--output_dir", str(alpha_out),
            "--n_points", "6", "--rescale", "--rescale_mode", "dataset", "--n_workers", "1",
        ],
        check=True,
    )
    assert len(list(alpha_out.glob("*.npz"))) == 3
    assert {"pd0", "pd1", "pd2"} <= set(np.load(alpha_out / "sample_0.npz").files)

    subprocess.run(
        [
            sys.executable, "preprocess/topology/compute_rips_diagrams.py",
            "--pcd_dir", str(toy_dataset_root / "pcd"),
            "--output_dir", str(rips_out),
            "--split_file", str(single_split),
            "--n_points", "6", "--max_edge_length", "1.0", "--sparse", "0.1", "--rescale", "--n_workers", "1",
        ],
        check=True,
    )
    assert (rips_out / "sample_0.npz").exists()

    subprocess.run(
        [sys.executable, "stats.py", "--input_dir", str(alpha_out), "--output_file", str(stats_out), "--quantile", "0.5", "--n_workers", "1"],
        check=True,
    )
    assert "length" in np.load(stats_out).files

    for backbone in ("pbert", "pmae", "pcpmae", "pgpt", "p2vec"):
        subprocess.run(
            [
                sys.executable, "preprocess/features_extraction/extract_backbone_features.py",
                "--backbone", backbone,
                "--pcd_dir", str(toy_dataset_root / "pcd"),
                "--output_dir", str(toy_dataset_root / "feats"),
                "--in_points", "4", "--out_points", "2048", "--dtype", "float16", "--dry_run",
            ],
            check=True,
        )

    subprocess.run([sys.executable, "preprocess/download_checkpoints.py", "--list"], check=True)


def test_webdataset_tar_extractor_materializes_pcd_and_mesh(tmp_path):
    tar_path = tmp_path / "shard.tar"
    dest = tmp_path / "out"
    (dest / "pcd").mkdir(parents=True)
    (dest / "obj").mkdir(parents=True)

    def _npy_bytes(arr: np.ndarray) -> bytes:
        buf = io.BytesIO()
        np.save(buf, arr)
        return buf.getvalue()

    entries = {
        "abc123.pcd.npy": _npy_bytes(np.ones((8, 3), dtype=np.float32)),
        "abc123.vertices.npy": _npy_bytes(np.zeros((4, 3), dtype=np.float32)),
        "abc123.faces.npy": _npy_bytes(np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)),
    }
    with tarfile.open(tar_path, "w") as tar:
        for name, data in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    with tarfile.open(tar_path, "r") as tar:
        ids = extract_samples_from_tar(tar, dest, only="all", overwrite=True)

    assert ids == ["abc123"]
    assert np.load(dest / "pcd" / "abc123.npy").shape == (8, 3)
    mesh = np.load(dest / "obj" / "abc123.npz")
    assert mesh["vertices"].shape == (4, 3) and mesh["faces"].shape == (2, 3)
