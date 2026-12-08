"""Evaluate a trained FILTR checkpoint using paper metrics (W2, dB, PIE)."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from topology.metrics import compute_persistence_image_bounds, evaluate_diagram_pair
from training.engine import forward_batch
from training.tracking import configure_logging

LOGGER = logging.getLogger("eval")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a FILTR checkpoint using W2, Bottleneck (dB), and PIE."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint .pth file.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Experiment config.yaml (defaults to <checkpoint_dir>/config.yaml).",
    )
    parser.add_argument("--split", choices=("val", "train"), default="val", help="Split to evaluate.")
    parser.add_argument("--index_filename", type=str, default=None, help="Override manifest filename.")
    parser.add_argument("--data_root", type=str, default=None, help="Override dataset root directory.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override evaluation batch size.")
    parser.add_argument("--device", type=str, default=None, help="Device override ('cpu' or 'cuda').")
    parser.add_argument("--exist_threshold", type=float, default=0.5, help="Existence threshold in [0, 1].")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit number of evaluated samples.")
    parser.add_argument("--output_json", type=Path, default=None, help="Optional JSON output path.")
    return parser.parse_args()


@torch.no_grad()
def evaluate_checkpoint(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    exist_threshold: float = 0.5,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Run inference over ``data_loader`` and aggregate mean W2, dB, PIE, and batch latency."""
    if not (0.0 <= exist_threshold <= 1.0):
        raise ValueError(f"exist_threshold must be in [0, 1], got {exist_threshold}.")
    if max_samples is not None and max_samples < 1:
        raise ValueError(f"max_samples must be >= 1 or None, got {max_samples}.")

    model.eval()
    collected = []
    batch_times_ms = []

    for batch in tqdm(data_loader, desc="Evaluating", unit="batch"):
        t0 = time.perf_counter()
        outputs = forward_batch(model, batch, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        batch_times_ms.append((time.perf_counter() - t0) * 1000.0)

        pred_pairs_batch = outputs["pred_pairs"].cpu().numpy()
        pred_probs_batch = torch.sigmoid(outputs["pred_exist"]).cpu().numpy()

        for idx, gt_tensor in enumerate(batch["pairs"]):
            if max_samples is not None and len(collected) >= max_samples:
                break
            collected.append((gt_tensor.cpu().numpy(), pred_pairs_batch[idx], pred_probs_batch[idx]))

        if max_samples is not None and len(collected) >= max_samples:
            break

    # Dataset-wide persistence image bounds & bandwidth match the paper's PIE evaluation.
    pi_diagrams = [d for gt, pred, _ in collected for d in (gt, pred)]
    pi_im_range, pi_bandwidth = compute_persistence_image_bounds(pi_diagrams)

    totals: Dict[str, float] = defaultdict(float)
    for gt_pairs, pred_pairs, pred_probs in collected:
        metrics = evaluate_diagram_pair(
            gt_pairs=gt_pairs,
            pred_pairs=pred_pairs,
            pred_exist_probs=pred_probs,
            exist_threshold=exist_threshold,
            pi_bandwidth=pi_bandwidth,
            pi_im_range=pi_im_range,
        )
        for k, v in metrics.items():
            totals[k] += v

    n_samples = len(collected)
    summary: Dict[str, Any] = {
        "n_samples": n_samples,
        "exist_threshold": exist_threshold,
        "mean_batch_ms": float(np.mean(batch_times_ms)) if batch_times_ms else 0.0,
    }
    for k, v in totals.items():
        summary[k] = v / max(1, n_samples)
    return summary


def main() -> int:
    configure_logging()
    args = parse_args()

    ckpt_path = args.checkpoint.expanduser().resolve()
    config_path = (
        args.config.expanduser().resolve()
        if args.config is not None
        else ckpt_path.parent / "config.yaml"
    )
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        cfg = OmegaConf.create(yaml.safe_load(handle))

    device = torch.device(args.device or cfg.get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        LOGGER.warning("CUDA requested but unavailable; falling back to CPU.")
        device = torch.device("cpu")

    model = instantiate(cfg.model.network)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = (
        checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(device)

    dataset_cfg = OmegaConf.to_container(cfg.dataset[args.split], resolve=True)
    if args.index_filename is not None:
        dataset_cfg["index_filename"] = args.index_filename
    if args.data_root is not None:
        dataset_cfg["root"] = args.data_root
    dataset = instantiate(OmegaConf.create(dataset_cfg))

    batch_size = args.batch_size or int(cfg.training.batch_size)
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=dataset.collate_fn,
        num_workers=0,
    )

    results = evaluate_checkpoint(
        model=model,
        data_loader=loader,
        device=device,
        exist_threshold=args.exist_threshold,
        max_samples=args.max_samples,
    )

    LOGGER.info(
        "Evaluated %s samples | W1_L2=%.4f (raw=%.4f) | W2=%.4f (raw=%.4f) | dB=%.4f (raw=%.4f) | PIE=%.4f | %.2f ms/batch",
        results["n_samples"],
        results.get("w1_l2", 0.0),
        results.get("w1_l2_raw", 0.0),
        results.get("w2", 0.0),
        results.get("w2_raw", 0.0),
        results.get("bottleneck", 0.0),
        results.get("bottleneck_raw", 0.0),
        results.get("pie", 0.0),
        results["mean_batch_ms"],
    )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        LOGGER.info("Saved evaluation metrics to %s", args.output_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
