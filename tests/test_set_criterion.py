import pytest
import torch

from models.filtr import SetCriterion


class FixedMatcher:
    def __init__(self, indices):
        self.indices = indices

    def __call__(self, outputs, targets):
        return self.indices


def test_set_criterion_returns_finite_weighted_losses_for_known_matches():
    outputs = {
        "pred_pairs": torch.tensor(
            [[[0.10, 0.50], [0.40, 0.90], [0.20, 0.80]]],
            dtype=torch.float32,
        ),
        "pred_exist": torch.tensor([[4.0, -2.0, 0.5]], dtype=torch.float32),
    }
    targets = [{"pairs": torch.tensor([[0.10, 0.50], [0.20, 0.80]])}]
    matcher = FixedMatcher(
        [
            (
                torch.tensor([0, 2], dtype=torch.long),
                torch.tensor([0, 1], dtype=torch.long),
            )
        ]
    )
    criterion = SetCriterion(
        matcher=matcher,
        weight_dict={"existence": 0.5, "recon": 2.0, "diag": 0.25},
        losses=["existence", "recon", "diag"],
    )

    losses = criterion(outputs, targets)

    assert set(losses) == {"existence", "recon", "diag"}
    assert all(torch.isfinite(loss) for loss in losses.values())
    assert torch.isclose(losses["recon"], torch.tensor(0.0))
    assert losses["diag"] > 0


def test_set_criterion_handles_empty_targets_without_nan_losses():
    outputs = {
        "pred_pairs": torch.tensor(
            [[[0.10, 0.30], [0.40, 0.45]]],
            dtype=torch.float32,
        ),
        "pred_exist": torch.tensor([[-3.0, -2.0]], dtype=torch.float32),
    }
    targets = [{"pairs": torch.empty(0, 2)}]
    matcher = FixedMatcher(
        [(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))]
    )
    criterion = SetCriterion(
        matcher=matcher,
        weight_dict={"existence": 1.0, "recon": 1.0, "diag": 1.0},
        losses=["existence", "recon", "diag"],
    )

    losses = criterion(outputs, targets)

    assert all(torch.isfinite(loss) for loss in losses.values())
    assert torch.isclose(losses["recon"], torch.tensor(0.0))
    assert losses["existence"] > 0
    assert losses["diag"] > 0


def test_set_criterion_diagonal_loss_is_zero_when_all_predictions_are_matched():
    outputs = {
        "pred_pairs": torch.tensor([[[0.10, 0.30], [0.40, 0.70]]]),
        "pred_exist": torch.tensor([[2.0, 2.0]]),
    }
    targets = [{"pairs": torch.tensor([[0.10, 0.30], [0.40, 0.70]])}]
    matcher = FixedMatcher(
        [
            (
                torch.tensor([0, 1], dtype=torch.long),
                torch.tensor([0, 1], dtype=torch.long),
            )
        ]
    )
    criterion = SetCriterion(
        matcher=matcher,
        weight_dict={"diag": 1.0},
        losses=["diag"],
    )

    losses = criterion(outputs, targets)

    assert torch.isclose(losses["diag"], torch.tensor(0.0))


def test_set_criterion_rejects_unknown_loss_name():
    with pytest.raises(ValueError, match="not recognized"):
        SetCriterion(matcher=FixedMatcher([]), weight_dict={}, losses=["missing"])


def test_set_criterion_wasserstein2_loss_is_positive_and_differentiable():
    pred_pairs = torch.tensor(
        [[[0.10, 0.40], [0.20, 0.80], [0.30, 0.90]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    outputs = {
        "pred_pairs": pred_pairs,
        "pred_exist": torch.zeros(1, 3),
    }
    targets = [{"pairs": torch.tensor([[0.15, 0.50], [0.25, 0.70]], dtype=torch.float32)}]
    criterion = SetCriterion(
        matcher=FixedMatcher([(torch.tensor([0, 1]), torch.tensor([0, 1]))]),
        weight_dict={"w2": 1.0},
        losses=["w2"],
    )

    losses = criterion(outputs, targets)
    assert losses["w2"].item() > 0.0
    losses["w2"].backward()
    assert pred_pairs.grad is not None
    assert torch.isfinite(pred_pairs.grad).all()


def test_filtr_aux_loss_and_criterion_compute_intermediate_losses():
    from models.filtr import FILTR
    from models.pd_transformer import Transformer

    model = FILTR(
        decoder=Transformer(
            d_model=8,
            nhead=2,
            num_decoder_layers=2,
            dim_feedforward=16,
            dropout=0.0,
            activation="relu",
            normalize_before=True,
            return_intermediate_dec=True,
        ),
        num_queries=4,
        in_feature_dim=8,
        aux_loss=True,
        use_layer_norm_adapter=True,
    )
    feats = torch.randn(1, 3, 8)
    pos = torch.randn(1, 3, 8)
    outputs = model(feats, pos)

    assert "aux_outputs" in outputs
    assert len(outputs["aux_outputs"]) == 1
    aux_pairs = outputs["aux_outputs"][0]["pred_pairs"]
    assert torch.all(aux_pairs[..., 1] > aux_pairs[..., 0])

    criterion = SetCriterion(
        matcher=FixedMatcher([(torch.tensor([0]), torch.tensor([0]))]),
        weight_dict={"existence": 0.1, "recon": 1.0, "diag": 0.1},
        losses=["existence", "recon", "diag"],
    )
    losses = criterion(outputs, [{"pairs": torch.tensor([[0.1, 0.5]])}])
    assert {"existence", "recon", "diag", "existence_0", "recon_0", "diag_0"} <= set(losses)
