"""Evaluate a trained FILTR checkpoint with paper metrics (W2, dB, PIE)."""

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

from util.logging_utils import configure_logging
from util.metrics import evaluate_diagram_pair

LOGGER = logging.getLogger("eval")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a FILTR checkpoint using W2, Bottleneck (dB), and PIE."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to checkpoint file (e.g. experiments/donut_pbert/best.pth).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to saved experiment config.yaml (defaults to <checkpoint_dir>/config.yaml).",
    )
    parser.add_argument(
        "--split",
        choices=("val", "train"),
        default="val",
        help="Dataset split block in config.yaml to evaluate (default: val).",
    )
    parser.add_argument(
        "--index_filename",
        type=str,
        default=None,
        help="Optional override for dataset manifest filename (e.g. test manifest).",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Optional override for dataset root directory.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Optional batch size override.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override (e.g. 'cpu' or 'cuda').",
    )
    parser.add_argument(
        "--exist_threshold",
        type=float,
        default=0.5,
        help="Existence probability threshold for filtering predicted pairs (default: 0.5).",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional limit on number of evaluated samples (useful for smoke tests).",
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=None,
        help="Optional path to save aggregated evaluation metrics as JSON.",
    )
    return parser.parse_args()


@torch.no_grad()
def evaluate_checkpoint(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    is_end2end: bool = False,
    exist_threshold: float = 0.5,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    model.eval()
    totals = defaultdict(float)
    n_samples = 0
    batch_times_ms = []

    for batch in tqdm(data_loader, desc="Evaluating", unit="batch"):
        t0 = time.perf_counter()
        if is_end2end:
            inputs = batch["pcd"].to(device)
            outputs = model(inputs)
        else:
            tokens = batch["tokens"].to(device)
            pos = batch["pos_embeddings"].to(device)
            outputs = model(features=tokens, pos=pos)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        batch_times_ms.append((time.perf_counter() - t0) * 1000.0)

        pred_pairs_batch = outputs["pred_pairs"].cpu().numpy()
        pred_probs_batch = torch.sigmoid(outputs["pred_exist"]).cpu().numpy()

        for idx, gt_tensor in enumerate(batch["pairs"]):
            if max_samples is not None and n_samples >= max_samples:
                break
            gt_pairs = gt_tensor.cpu().numpy()
            sample_metrics = evaluate_diagram_pair(
                gt_pairs=gt_pairs,
                pred_pairs=pred_pairs_batch[idx],
                pred_exist_probs=pred_probs_batch[idx],
                exist_threshold=exist_threshold,
            )
            for k, v in sample_metrics.items():
                totals[k] += v
            n_samples += 1

        if max_samples is not None and n_samples >= max_samples:
            break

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
    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.to(device)

    dataset_cfg = OmegaConf.to_container(cfg.dataset[args.split], resolve=True)
    if args.index_filename is not None:
        dataset_cfg["index_filename"] = args.index_filename
    if args.data_root is not None:
        dataset_cfg["root"] = args.data_root
    dataset = instantiate(OmegaConf.create(dataset_cfg))

    batch_size = args.batch_size or int(cfg.training.batch_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=dataset.collate_fn,
        num_workers=0,
    )

    is_end2end = bool(cfg.model.get("is_end2end", False))
    results = evaluate_checkpoint(
        model=model,
        data_loader=loader,
        device=device,
        is_end2end=is_end2end,
        exist_threshold=args.exist_threshold,
        max_samples=args.max_samples,
    )

    LOGGER.info(
        "Evaluated %s samples | W2=%.4f (raw=%.4f) | dB=%.4f (raw=%.4f) | PIE=%.4f | %.2f ms/batch",
        results["n_samples"],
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
