"""Matplotlib visualization helpers for persistence diagrams logged during validation."""

from __future__ import annotations

import matplotlib.pyplot as plt
import torch


def plot_persistence_diagrams(
    outputs: dict, targets: list, idx: int = 0, exist_threshold: float = 0.5
) -> plt.Figure:
    """Plot all and thresholded predicted persistence pairs against ground truth."""
    pred_pairs = outputs["pred_pairs"][idx].detach().cpu().numpy()
    pred_exist = torch.sigmoid(outputs["pred_exist"][idx]).detach().cpu().numpy()
    pred_pairs_filt = pred_pairs[pred_exist > exist_threshold]
    gt_pairs = targets[idx]["pairs"].detach().cpu().numpy()

    fig, (ax_all, ax_filt) = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle(f"{len(gt_pairs)} GT pairs, {len(pred_pairs_filt)} Predicted pairs")

    for ax, preds, title in (
        (ax_all, pred_pairs, "All predicted pairs"),
        (ax_filt, pred_pairs_filt, f"Thresholded pairs (p > {exist_threshold})"),
    ):
        if len(gt_pairs) > 0:
            ax.scatter(*gt_pairs.T, label="Ground Truth", s=20, alpha=0.6)
        if len(preds) > 0:
            ax.scatter(*preds.T, label="Predictions", s=20, alpha=0.6)
        ax.set_xlabel("birth")
        ax.set_ylabel("death")
        ax.set_title(title)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()

    plt.close(fig)
    return fig
