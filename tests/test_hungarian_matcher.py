import pytest
import torch

from models import HungarianMatcherPersistence


def test_hungarian_matcher_cpu_returns_expected_min_cost_assignment():
    matcher = HungarianMatcherPersistence(
        cost_coord=1.0, cost_no_exist=0.0, use_exist_in_assignment=False, use_cpu=True
    )
    outputs = {
        "pred_pairs": torch.tensor([[[0.90, 1.10], [0.10, 0.40], [0.45, 0.80]]], dtype=torch.float32),
        "pred_exist": torch.zeros(1, 3),
    }
    targets = [{"pairs": torch.tensor([[0.10, 0.40], [0.45, 0.80]], dtype=torch.float32)}]

    pred_idx, gt_idx = matcher(outputs, targets)[0]
    assert pred_idx.tolist() == [1, 2]
    assert gt_idx.tolist() == [0, 1]


def test_hungarian_matcher_handles_empty_ground_truth():
    matcher = HungarianMatcherPersistence(1.0, 0.0, False, True)
    outputs = {"pred_pairs": torch.rand(1, 3, 2), "pred_exist": torch.zeros(1, 3)}
    pred_idx, gt_idx = matcher(outputs, [{"pairs": torch.empty(0, 2)}])[0]
    assert pred_idx.numel() == 0 and gt_idx.numel() == 0


def test_hungarian_matcher_can_use_existence_logits():
    matcher = HungarianMatcherPersistence(0.0, 1.0, True, True)
    outputs = {
        "pred_pairs": torch.tensor([[[0.0, 1.0], [0.0, 1.0]]]),
        "pred_exist": torch.tensor([[-5.0, 5.0]]),
    }
    pred_idx, gt_idx = matcher(outputs, [{"pairs": torch.tensor([[0.0, 1.0]])}])[0]
    assert pred_idx.tolist() == [1] and gt_idx.tolist() == [0]


def test_hungarian_matcher_validates_costs_at_boundary():
    with pytest.raises(ValueError, match="strictly positive"):
        HungarianMatcherPersistence(0.0, 0.0, True, True)
    with pytest.raises(ValueError, match="strictly positive"):
        HungarianMatcherPersistence(0.0, 1.0, False, True)
    with pytest.raises(ValueError, match="non-negative"):
        HungarianMatcherPersistence(-1.0, 0.1, True, True)
    with pytest.raises(ValueError, match="num_workers"):
        HungarianMatcherPersistence(1.0, 0.1, True, True, num_workers=0)


def test_hungarian_matcher_threaded_matches_single_thread_exactly():
    torch.manual_seed(0)
    outputs = {"pred_pairs": torch.rand(6, 20, 2), "pred_exist": torch.randn(6, 20)}
    targets = [
        {"pairs": torch.rand(12, 2)},
        {"pairs": torch.empty(0, 2)},
        {"pairs": torch.rand(8, 2)},
        {"pairs": torch.rand(15, 2)},
        {"pairs": torch.rand(1, 2)},
        {"pairs": torch.rand(10, 2)},
    ]
    seq = HungarianMatcherPersistence(1.0, 0.1, True, True, num_workers=1)(outputs, targets)
    par = HungarianMatcherPersistence(1.0, 0.1, True, True, num_workers=4)(outputs, targets)
    for (p1, g1), (p2, g2) in zip(seq, par, strict=True):
        assert torch.equal(p1, p2)
        assert torch.equal(g1, g2)
