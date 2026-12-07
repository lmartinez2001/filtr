import numpy as np

from util.metrics import (
    bottleneck_distance,
    evaluate_diagram_pair,
    persistence_image,
    persistence_image_error,
    wasserstein2_distance,
)


def test_metrics_zero_for_identical_diagrams():
    d = np.array([[0.1, 0.5], [0.2, 0.8]], dtype=np.float64)
    assert np.isclose(wasserstein2_distance(d, d), 0.0)
    assert np.isclose(bottleneck_distance(d, d), 0.0)
    assert np.isclose(persistence_image_error(d, d), 0.0)


def test_metrics_positive_for_shifted_diagrams():
    gt = np.array([[0.1, 0.5], [0.2, 0.8]], dtype=np.float64)
    pred = np.array([[0.15, 0.55], [0.25, 0.75]], dtype=np.float64)

    w2 = wasserstein2_distance(gt, pred)
    db = bottleneck_distance(gt, pred)
    pie = persistence_image_error(gt, pred)

    assert w2 > 0.0
    assert np.isclose(db, 0.05)
    assert pie > 0.0


def test_metrics_handle_empty_diagrams():
    d = np.array([[0.1, 0.5]], dtype=np.float64)
    empty = np.empty((0, 2), dtype=np.float64)

    assert np.isclose(wasserstein2_distance(empty, empty), 0.0)
    assert np.isclose(bottleneck_distance(empty, empty), 0.0)
    assert np.isclose(wasserstein2_distance(d, empty), np.sqrt(0.5 * 0.4**2))
    assert np.isclose(bottleneck_distance(d, empty), 0.2)
    assert persistence_image(empty).shape == (20, 20)
    assert np.all(persistence_image(empty) == 0.0)


def test_evaluate_diagram_pair_filters_by_existence_probability():
    gt = np.array([[0.1, 0.6]], dtype=np.float64)
    pred = np.array([[0.1, 0.6], [0.2, 0.9]], dtype=np.float64)
    probs = np.array([0.9, 0.1], dtype=np.float64)

    res = evaluate_diagram_pair(gt, pred, pred_exist_probs=probs, exist_threshold=0.5)

    assert np.isclose(res["w2"], 0.0)
    assert np.isclose(res["bottleneck"], 0.0)
    assert np.isclose(res["pie"], 0.0)
    assert res["w2_raw"] > 0.0
    assert res["bottleneck_raw"] > 0.0
