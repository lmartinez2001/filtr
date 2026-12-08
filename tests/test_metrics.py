import subprocess
import sys

import numpy as np
import pytest

from topology import (
    bottleneck_distance,
    compute_alpha_diagrams,
    compute_persistence_image_bounds,
    compute_rips_diagrams,
    evaluate_diagram_pair,
    filter_persistence_quantile,
    normalize_point_cloud,
    persistence_image,
    persistence_image_error,
    rescale_diagrams_dataset_wise,
    save_persistence_diagrams,
    subsample_point_cloud,
    validate_point_cloud,
    wasserstein1_l2_distance,
    wasserstein2_distance,
)


def test_topology_and_backbones_do_not_import_torch_or_matplotlib():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, topology, backbones; "
                "assert 'torch' not in sys.modules; "
                "assert 'matplotlib' not in sys.modules"
            ),
        ],
        check=True,
    )
    assert result.returncode == 0


def test_point_cloud_validation_normalization_and_subsampling():
    pts = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 3.0], [2.0, 4.0, 3.0], [2.0, 2.0, 5.0]], dtype=np.float32)
    normed = normalize_point_cloud(pts)
    assert normed.shape == (4, 3)
    assert np.max(np.linalg.norm(normed, axis=1)) <= 1.0 + 1e-6

    assert np.all(np.isfinite(normalize_point_cloud(np.zeros((4, 3), dtype=np.float32))))

    sub1 = subsample_point_cloud(normed, num_points=2, sample_id="s0", seed=7)
    sub2 = subsample_point_cloud(normed, num_points=2, sample_id="s0", seed=7)
    assert sub1.shape == (2, 3)
    assert np.array_equal(sub1, sub2)

    with pytest.raises(ValueError, match="shape"):
        validate_point_cloud(np.zeros((4, 2)))
    with pytest.raises(ValueError, match="empty"):
        validate_point_cloud(np.zeros((0, 3)))
    with pytest.raises(ValueError, match="non-finite"):
        validate_point_cloud(np.array([[0.0, np.nan, 1.0]]))
    with pytest.raises(ValueError, match="num_points"):
        subsample_point_cloud(normed, num_points=0)


def test_filter_persistence_quantile_behavior_and_validation():
    pd = np.array([[0.0, 0.1], [0.0, 0.5], [0.0, 1.0]], dtype=np.float32)
    all_none, thr = filter_persistence_quantile(pd, None)
    all_one, _ = filter_persistence_quantile(pd, 1.0)
    assert len(all_none) == 3 and thr == 0.0
    assert len(all_one) == 3

    top_half, _ = filter_persistence_quantile(pd, 0.5)
    assert len(top_half) == 2

    for bad_alpha in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="quantile alpha"):
            filter_persistence_quantile(pd, bad_alpha)


def test_alpha_and_rips_diagrams_and_dataset_rescaling(tmp_path):
    rng = np.random.default_rng(0)
    pts = normalize_point_cloud(rng.normal(size=(24, 3)).astype(np.float32))

    alpha_raw = compute_alpha_diagrams(pts, rescale=False)
    alpha_scaled = compute_alpha_diagrams(pts, rescale=True)
    assert set(alpha_raw) == {0, 1, 2}
    assert set(alpha_scaled) == {0, 1, 2}

    save_persistence_diagrams(tmp_path / "a.npz", alpha_raw, (0, 1, 2))
    rescale_diagrams_dataset_wise(tmp_path, (0, 1, 2))
    loaded = np.load(tmp_path / "a.npz")["pd1"]
    if len(loaded):
        assert loaded[:, 0].min() >= -1e-6 and loaded[:, 1].max() <= 1.0 + 1e-6

    rips = compute_rips_diagrams(pts, max_edge_length=1.0, max_dimension=2, sparse=0.2, rescale=True)
    assert set(rips) == {0, 1}
    if len(rips[1]):
        assert rips[1][:, 1].max() <= 1.0 + 1e-6

    with pytest.raises(ValueError, match="max_edge_length"):
        compute_rips_diagrams(pts, max_edge_length=0.0)


def test_metrics_values_and_boundary_validation():
    gt = np.array([[0.1, 0.5], [0.2, 0.8]], dtype=np.float64)
    pred = np.array([[0.15, 0.55], [0.25, 0.75]], dtype=np.float64)
    empty = np.empty((0, 2), dtype=np.float64)

    assert np.isclose(wasserstein1_l2_distance(gt, gt), 0.0)
    assert np.isclose(wasserstein2_distance(gt, gt), 0.0)
    assert np.isclose(bottleneck_distance(gt, gt), 0.0)
    assert np.isclose(persistence_image_error(gt, gt), 0.0)
    assert wasserstein1_l2_distance(gt, pred) > wasserstein2_distance(gt, pred) > 0.0
    assert np.isclose(bottleneck_distance(gt, pred), 0.05)
    assert persistence_image_error(gt, pred) > 0.0

    assert np.isclose(wasserstein1_l2_distance(gt[:1], empty), 0.4 / np.sqrt(2.0))
    assert np.isclose(wasserstein2_distance(gt[:1], empty), np.sqrt(0.5 * 0.4**2))
    assert np.isclose(bottleneck_distance(gt[:1], empty), 0.2)
    assert persistence_image(empty).shape == (25, 25)

    bounds, bw = compute_persistence_image_bounds([gt, pred])
    assert bounds[0] < bounds[1] and bounds[2] < bounds[3] and bw > 0.0

    res = evaluate_diagram_pair(
        gt_pairs=gt[:1],
        pred_pairs=np.array([[0.1, 0.5], [0.2, 0.9]]),
        pred_exist_probs=np.array([0.9, 0.1]),
        exist_threshold=0.5,
    )
    assert np.isclose(res["w1_l2"], 0.0) and res["w1_l2_raw"] > 0.0
    assert np.isclose(res["w2"], 0.0) and res["w2_raw"] > 0.0

    with pytest.raises(ValueError, match="exist_threshold"):
        evaluate_diagram_pair(gt, pred, exist_threshold=1.5)
    with pytest.raises(ValueError, match="bandwidth"):
        persistence_image(gt, bandwidth=0.0)
    with pytest.raises(ValueError, match="resolution"):
        persistence_image(gt, resolution=(0, 10))
