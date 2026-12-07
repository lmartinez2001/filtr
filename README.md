<h1 align="center">FILTR: Extracting Topological Features from Pretrained 3D Models</h1>

<p align="center"><strong>CVPR 2026 (Oral)</strong></p>

<p align="center">
  <a href="https://filtr-topology.github.io/">
    <img src="https://img.shields.io/badge/Project_Website-FILTR-0A7E8C?style=for-the-badge" alt="Project Website">
  </a>
  <a href="https://huggingface.co/datasets/LouisM2001/donut">
    <img src="https://img.shields.io/badge/Dataset-Donut-F59E0B?style=for-the-badge" alt="Dataset">
  </a>
  <a href="https://arxiv.org/abs/2604.22334">
    <img src="https://img.shields.io/badge/arXiv-B31B1B?style=for-the-badge&logo=arxiv" alt="arXiv Paper">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge" alt="MIT License">
  </a>
</p>

## Overview

FILTR predicts persistence diagrams from pretrained 3D point-cloud encoder features in a single feed-forward pass. All pretrained backbone feature extractors (Point-BERT, Point-MAE, PCP-MAE, PointGPT, point2vec), topology preprocessing, training, and evaluation run in **pure PyTorch + Gudhi**—no devcontainer, submodules, or legacy CUDA extensions required.

<p align="center">
  <img src="static/model.png" alt="FILTR model overview">
</p>

### Repository Layout

```text
topology/     # Pure NumPy/SciPy/Gudhi point-cloud, diagram, and metric primitives
backbones/    # Backbone registry + pure-PyTorch FPS/kNN patching & 5 pretrained encoders
datasets/     # TokenPersistenceDataset and PointCloudPersistenceDataset loaders
models/       # FILTR, FILTREnd2End, SetCriterion, Hungarian matcher, and baselines
training/     # Unified train/eval engine, checkpointing, tracking, scheduler, profiler
preprocess/   # CLI scripts for DONUT download, diagrams, splits, and feature extraction
train.py      # Hydra training entrypoint
eval.py       # Checkpoint evaluation CLI (W2, dB, PIE)
```

## Installation

Works on Python 3.9+ with any modern PyTorch (CPU, CUDA 12.x, or MPS):

```bash
git clone https://github.com/lmartinez2001/filtr.git
cd filtr

# Install dependencies and editable package
pip install -r requirements.txt
pip install --no-deps -e .
```

For reproducible pinned versions, pass `constraints.txt`:

```bash
pip install -r requirements.txt -c constraints.txt
pip install --no-deps -e .
```

Run the test suite (including numerical parity tests for all 5 pretrained backbones):

```bash
pytest
```

## 1. Download Pretrained Backbone Checkpoints

Inspect the exact checkpoint filenames expected under `ckpts/`:

```bash
python3 preprocess/download_checkpoints.py --list
```

| Backbone key | Expected filename under `ckpts/` | Upstream source | License |
|---|---|---|---|
| `pbert` | `Point-BERT.pth` (optional `dvae.pth`) | [Point-BERT](https://github.com/lulutang0608/Point-BERT) | MIT |
| `pmae` | `pointmae_pretrain.pth` | [Point-MAE](https://github.com/Pang-Yatian/Point-MAE) | MIT |
| `pcpmae` | `PCP-MAE-300.pth` | [PCP-MAE](https://github.com/aHapBean/PCP-MAE) | MIT |
| `pgpt` | `pointgpt_pretrained.pth` | [PointGPT](https://github.com/CGuangyan-BIT/PointGPT) | MIT |
| `p2vec` | `point2vec_pretrained.pth` | [point2vec](https://github.com/karimknaebel/point2vec) (manual) | MIT |

Download and verify checkpoints:

```bash
python3 preprocess/download_checkpoints.py ckpts
python3 preprocess/download_checkpoints.py ckpts --verify
```

## 2. Download DONUT

Authenticate with Hugging Face first to avoid anonymous API rate limits:

```bash
hf auth login
```

Download DONUT (supports the current WebDataset `.tar` shards on `main`, and `--revision v1-legacy`):

```bash
# Full dataset (point clouds + meshes + splits)
python3 preprocess/datasets/get_donut.py data/donut

# Point clouds and splits only
python3 preprocess/datasets/get_donut.py data/donut --only pcd

# Fast smoke subset (streams only 16 samples per split without downloading full shards)
python3 preprocess/datasets/get_donut.py data/donut --only pcd --max_samples 16
```

## 3. Extract Pretrained Backbone Features

All 5 backbones (`pbert`, `pmae`, `pcpmae`, `pgpt`, `p2vec`) run in pure PyTorch with standardized output paths (`data/donut/features/<backbone>/out_2048/in_1024/`) and `.npz` keys:

```bash
python3 preprocess/features_extraction/extract_backbone_features.py \
  --backbone pmae \
  --model_ckpt ckpts/pointmae_pretrain.pth \
  --pcd_dir data/donut/pcd \
  --output_dir data/donut/features \
  --in_points 1024 \
  --out_points 2048 \
  --seed 0
```

Swap `--backbone` and `--model_ckpt` for `pbert`, `pcpmae`, `pgpt`, or `p2vec` (pass `--dvae_ckpt ckpts/dvae.pth` for `pbert` if your checkpoint omits `encoder.*` weights, or `--dry_run` to validate inputs without weights).

## 4. Compute Persistence Diagrams

All preprocessing scripts deterministically subsample each point cloud to `--n_points 1024` (matching the paper) with the same per-sample `--seed 0`.

$\alpha$-filtration diagrams (default in the paper):

```bash
python3 preprocess/topology/compute_alpha_diagrams.py \
  --pcd_dir data/donut/pcd \
  --output_dir data/donut/diagrams_alpha \
  --n_points 1024 \
  --seed 0 \
  --rescale \
  --rescale_mode dataset \
  --n_workers 8
```

Vietoris-Rips diagrams:

> [!CAUTION]
> Computing a dense 2-skeleton Rips complex on full 8,192-point clouds with `--max_edge_length 2.0` creates up to $\binom{8192}{3} \approx 9\times 10^{10}$ triangles and can exhaust 500+ GB of RAM. Always subsample (`--n_points 1024`), keep `--n_workers <= 2`, and use a bounded `--max_edge_length` (e.g. `0.5`) or Gudhi's `--sparse 0.1` approximation.

```bash
python3 preprocess/topology/compute_rips_diagrams.py \
  --pcd_dir data/donut/pcd \
  --output_dir data/donut/diagrams_rips \
  --n_points 1024 \
  --seed 0 \
  --max_edge_length 0.5 \
  --max_dimension 2 \
  --sparse 0.1 \
  --rescale \
  --n_workers 2
```

## 5. Build Portable Dataset Manifests

```bash
# Frozen pretrained features (e.g. Point-MAE)
python3 preprocess/datasets/create_splits.py \
  --diagram_dir data/donut/diagrams_alpha \
  --pcd_dir data/donut/pcd \
  --tokens_dir data/donut/features/pmae/out_2048/in_1024 \
  --split_dir data/donut \
  --output_dir data/donut \
  --relative_to data/donut \
  --output_suffix _out2048_in1024_pmae \
  --overwrite

# End-to-end baselines (no precomputed tokens required)
python3 preprocess/datasets/create_splits.py \
  --diagram_dir data/donut/diagrams_alpha \
  --pcd_dir data/donut/pcd \
  --split_dir data/donut \
  --output_dir data/donut \
  --relative_to data/donut \
  --output_suffix _end2end \
  --overwrite
```

## 6. Train

### Frozen Pretrained Encoder

```bash
python3 train.py exp_name=donut_pmae dataset.backbone=pmae
python3 train.py exp_name=donut_pbert_rips dataset=donut_rips
```

### End-to-End Baselines

Choose `baseline=pointnet|pointnet2|dgcnn|repsurf`:

```bash
python3 train.py \
  exp_name=donut_e2e_dgcnn \
  model=filtr_end2end \
  dataset=donut_end2end \
  baseline=dgcnn
```

### Checkpoint Retention & W&B Logging

```bash
# Keep last.pth, best.pth, and the 3 most recent periodic checkpoints
python3 train.py exp_name=donut_pmae training.save_every=10 training.keep_last_n=3

# Log to Weights & Biases (supports WANDB_API_KEY, WANDB_ENTITY, WANDB_PROJECT, WANDB_MODE=offline)
python3 train.py exp_name=donut_pmae logger=wandb logger.project=FILTR logger.group=alpha
```

## 7. Evaluate ($W_2$, $d_B$, PIE)

```bash
python3 eval.py \
  --checkpoint experiments/donut_pmae/best.pth \
  --split val \
  --exist_threshold 0.5 \
  --output_json experiments/donut_pmae/eval_val.json
```

## Storage & Troubleshooting

- **Disk usage**: Check with `du -sh experiments/* data/donut/* wandb/ 2>/dev/null`; limit checkpoint sprawl via `training.keep_last_n=2` or `training.save_best_only=true`.
- **Hugging Face `429` rate limits**: Run `hf auth login`, keep `--max_workers 1`, rerun `get_donut.py` to resume from cache, or clone via Git LFS (`git lfs install && git clone https://huggingface.co/datasets/LouisM2001/donut`).
- **Google Drive `gdown` failures**: Run with `--skip-google-drive`, place `PCP-MAE-300.pth` / `pointgpt_pretrained.pth` manually under `ckpts/`, and check with `python3 preprocess/download_checkpoints.py ckpts --verify`.
- **Rips OOM**: Use `--n_points 1024`, `--n_workers 2`, and `--max_edge_length 0.5` (and/or `--sparse 0.1`).
- **Optional RepSurf CUDA ops**: RepSurf works on CPU/GPU out of the box with `cuda_ops: false`. To build its optional CUDA `pointops` extension locally: `cd models/baselines/repsurf/modules/pointops && python3 setup.py install --user`.

## Citation

```bibtex
@inproceedings{Martinez2026FILTR,
  title={FILTR: Extracting Topological Features from Pretrained 3D Models},
  author={Louis Martinez and Maks Ovsjanikov},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```
