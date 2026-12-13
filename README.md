<h1 align="center">FILTR: Extracting Topological Features from Pretrained 3D Models</h1>

<p align="center">
  <strong>CVPR 2026 (Oral)</strong>
</p>

<p align="center">
  <a href="https://lmartinez2001.github.io/">Louis Martinez</a><sup>1</sup> &emsp;
  <a href="https://www.lix.polytechnique.fr/~maks/">Maks Ovsjanikov</a><sup>2</sup><br>
  <sup>1</sup>Lamarck Labs &emsp; <sup>2</sup>LIX, Ecole Polytechnique, IP Paris
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2604.22334"><img src="https://img.shields.io/badge/arXiv-2604.22334-b31b1b?style=flat&logo=arxiv&logoColor=white&labelColor=1f2937" alt="arXiv 2604.22334"></a>
  <a href="https://filtr-topology.github.io/"><img src="https://img.shields.io/badge/Project-Website-2563eb?style=flat&logo=githubpages&logoColor=white&labelColor=1f2937" alt="Project Website"></a>
  <a href="https://huggingface.co/datasets/LouisM2001/donut"><img src="https://img.shields.io/badge/Dataset-DONUT-d97706?style=flat&logo=huggingface&logoColor=white&labelColor=1f2937" alt="DONUT Dataset"></a>
  <a href="https://huggingface.co/LouisM2001/filtr"><img src="https://img.shields.io/badge/Checkpoints-Hugging_Face-0f766e?style=flat&logo=huggingface&logoColor=white&labelColor=1f2937" alt="FILTR Checkpoints"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10+-3776ab?style=flat&logo=python&logoColor=white&labelColor=1f2937" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat&labelColor=1f2937" alt="MIT License"></a>
</p>

<p align="center">
  <img src="static/model.png" alt="FILTR model overview">
</p>

<div align="justify">
<em>
<b>FILTR predicts persistence diagrams from pretrained 3D point-cloud encoder features in a single feed-forward pass.</b> All pretrained backbone feature extractors (Point-BERT, Point-MAE, PCP-MAE, PointGPT, point2vec), topology preprocessing, training, and evaluation are implemented in PyTorch and Gudhi.
</em>
</div><br>

## Repository Layout

<details>
<summary>Click to expand</summary>
<br>

```text
topology/     # Pure NumPy/SciPy/Gudhi point-cloud, diagram, and metric primitives
backbones/    # Backbone registry + pure-PyTorch FPS/kNN patching & 5 pretrained encoders
datasets/     # TokenPersistenceDataset and PointCloudPersistenceDataset loaders
models/       # FILTR, FILTREnd2End, SetCriterion, Hungarian matcher, and baselines
training/     # Unified train/eval engine, checkpointing, tracking, scheduler, profiler
preprocess/   # CLI scripts for DONUT download, diagrams, splits, and feature extraction
train.py      # Hydra training entrypoint
eval.py       # Checkpoint evaluation CLI (W1-L2, W2, dB, PIE)
```

</details>

## Installation

<details>
<summary>Click to expand</summary>
<br>

FILTR uses [`uv`](https://docs.astral.sh/uv/) on Python 3.10+ (CPU, CUDA, or MPS):

```bash
git clone https://github.com/lmartinez2001/filtr.git
cd filtr

# Create .venv and install locked dependencies + editable package
uv sync --frozen
```

Run the test suite:

```bash
uv run pytest
```

</details>

## Quick Start: Preprocessed DONUT Data

<details>
<summary>Click to expand</summary>
<br>

Ready-to-train preprocessed DONUT data (`23,579` train / `5,938` val shapes, `n_points=1024`, `seed=0`) is hosted under `dataset/` in [`LouisM2001/filtr`](https://huggingface.co/LouisM2001/filtr):

| Path in `LouisM2001/filtr` | Contents | Size |
|---|---|---:|
| `dataset/manifests/*` | `train.txt`, `val.txt`, `metadata.csv`, and all 12 JSON manifests | ~40 MB |
| `dataset/diagrams_alpha/*` | `29,517` dataset-rescaled $\alpha$-filtration diagrams (`pd0`, `pd1`, `pd2`) | 1.1 GB |
| `dataset/pcd/*` | `29,517` point clouds in 4 `.tar.gz` shards (for end-to-end baselines) | 2.7 GB |
| `dataset/features/<backbone>/*` | 12-layer `float16` features in 10 `.tar.gz` shards (`pbert`, `pmae`, `pcpmae`, `pgpt`, `p2vec`) | ~19 GB / backbone |

Download and unpack into `data/donut/` (replace `pbert` with any backbone key, or include `dataset/pcd/*` for end-to-end baselines):

```bash
uv run hf auth login

# Manifests, alpha diagrams, and one pretrained backbone's fp16 features
uv run hf download LouisM2001/filtr \
  --include "dataset/manifests/*" \
  --include "dataset/diagrams_alpha/*" \
  --include "dataset/features/pbert/*" \
  --local-dir /tmp/filtr_data

mkdir -p data/donut
cp /tmp/filtr_data/dataset/manifests/* data/donut/
tar -xzf /tmp/filtr_data/dataset/diagrams_alpha/diagrams_alpha.tar.gz -C data/donut
for f in /tmp/filtr_data/dataset/features/pbert/*.tar.gz; do tar -xzf "$f" -C data/donut; done

# End-to-end baselines: download point clouds (pcd)
uv run hf download LouisM2001/filtr \
  --include "dataset/pcd/*" \
  --local-dir /tmp/filtr_data
for f in /tmp/filtr_data/dataset/pcd/*.tar.gz; do tar -xzf "$f" -C data/donut; done
```

Once unpacked into `data/donut/`, jump directly to [Training](#training) or [Evaluation](#evaluation). To reproduce preprocessing from scratch, expand [Data & Preprocessing](#data--preprocessing) below.

</details>

## Data & Preprocessing

<details>
<summary>Click to expand</summary>
<br>

### 1. Download Pretrained Backbone Checkpoints

Inspect the exact checkpoint filenames expected under `ckpts/`:

```bash
uv run python preprocess/download_checkpoints.py --list
```

| Backbone key | Expected filename under `ckpts/` | Upstream source | License |
|---|---|---|---|
| `pbert` | `Point-BERT.pth`, `dvae.pth` | [Point-BERT](https://github.com/lulutang0608/Point-BERT) | MIT |
| `pmae` | `pointmae_pretrain.pth` | [Point-MAE](https://github.com/Pang-Yatian/Point-MAE) | MIT |
| `pcpmae` | `PCP-MAE-300.pth` | [PCP-MAE](https://github.com/aHapBean/PCP-MAE) | MIT |
| `pgpt` | `pointgpt_pretrained.pth` | [PointGPT](https://github.com/CGuangyan-BIT/PointGPT) | MIT |
| `p2vec` | `point2vec_pretrained.pth` | [point2vec](https://github.com/karimknaebel/point2vec) | MIT |

Download from the Hugging Face mirror (`LouisM2001/filtr`) and verify SHA-256 checksums:

```bash
uv run python preprocess/download_checkpoints.py ckpts
uv run python preprocess/download_checkpoints.py ckpts --verify
```

Pass `--backbones pmae pbert` to download a subset, or `--source upstream` to fetch from the original upstream links.

### 2. Download DONUT

Authenticate with Hugging Face first to avoid anonymous API rate limits:

```bash
uv run hf auth login
```

Download DONUT (supports the current WebDataset `.tar` shards on `main`, and `--revision v1-legacy`):

```bash
# Full dataset (point clouds + meshes + splits)
uv run python preprocess/datasets/get_donut.py data/donut

# Point clouds and splits only
uv run python preprocess/datasets/get_donut.py data/donut --only pcd

# Fast smoke subset (streams 16 samples per split)
uv run python preprocess/datasets/get_donut.py data/donut --only pcd --max_samples 16
```

### 3. Extract Pretrained Backbone Features

All 5 backbones (`pbert`, `pmae`, `pcpmae`, `pgpt`, `p2vec`) run in pure PyTorch with standardized output paths (`data/donut/features/<backbone>/out_2048/in_1024/`) and `.npz` keys:

```bash
uv run python preprocess/features_extraction/extract_backbone_features.py \
  --backbone pmae \
  --model_ckpt ckpts/pointmae_pretrain.pth \
  --pcd_dir data/donut/pcd \
  --output_dir data/donut/features \
  --in_points 1024 \
  --out_points 2048 \
  --dtype float16 \
  --seed 0
```

Swap `--backbone` and `--model_ckpt` for `pbert`, `pcpmae`, `pgpt`, or `p2vec` (pass `--dvae_ckpt ckpts/dvae.pth` for `pbert` to supply the dVAE patch encoder, or `--dry_run` to validate inputs).

### 4. Compute Persistence Diagrams

All preprocessing scripts deterministically subsample each point cloud to `--n_points 1024` (matching the paper) with the same per-sample `--seed 0`.

$\alpha$-filtration diagrams (default in the paper):

```bash
uv run python preprocess/topology/compute_alpha_diagrams.py \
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
uv run python preprocess/topology/compute_rips_diagrams.py \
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

### 5. Build Portable Dataset Manifests

```bash
# Frozen pretrained features (e.g. Point-MAE)
uv run python preprocess/datasets/create_splits.py \
  --diagram_dir data/donut/diagrams_alpha \
  --pcd_dir data/donut/pcd \
  --tokens_dir data/donut/features/pmae/out_2048/in_1024 \
  --split_dir data/donut \
  --output_dir data/donut \
  --relative_to data/donut \
  --output_suffix _out2048_in1024_pmae \
  --overwrite

# End-to-end baselines (raw point clouds and diagrams)
uv run python preprocess/datasets/create_splits.py \
  --diagram_dir data/donut/diagrams_alpha \
  --pcd_dir data/donut/pcd \
  --split_dir data/donut \
  --output_dir data/donut \
  --relative_to data/donut \
  --output_suffix _end2end \
  --overwrite
```

</details>

## Training

<details>
<summary>Click to expand</summary>
<br>

### Frozen Pretrained Encoder

```bash
uv run python train.py exp_name=donut_pmae dataset.backbone=pmae
uv run python train.py exp_name=donut_pbert_rips dataset=donut_rips
```

### End-to-End Baselines

Choose `baseline=pointnet|pointnet2|dgcnn|repsurf`:

```bash
uv run python train.py \
  exp_name=donut_e2e_dgcnn \
  model=filtr_end2end \
  dataset=donut_end2end \
  baseline=dgcnn
```

### Checkpoint Retention & W&B Logging

```bash
# Keep last.pth, best.pth, and the 3 most recent periodic checkpoints
uv run python train.py exp_name=donut_pmae training.save_every=10 training.keep_last_n=3

# Log to Weights & Biases (supports WANDB_API_KEY, WANDB_ENTITY, WANDB_PROJECT, WANDB_MODE=offline)
uv run python train.py exp_name=donut_pmae logger=wandb logger.project=FILTR logger.group=alpha
```

</details>

## Evaluation

<details>
<summary>Click to expand</summary>
<br>

Evaluates checkpoints with $W_{1,L_2}$, $W_2$, Bottleneck ($d_B$), and PIE. Official trained FILTR checkpoints (`Point-BERT`, `Point-MAE`, `PCP-MAE`, `PointGPT`, `point2vec` — both `_L` and `_C` variants) are hosted publicly on Hugging Face at [`LouisM2001/filtr`](https://huggingface.co/LouisM2001/filtr):

```bash
# Download an official trained checkpoint (e.g. Point-BERT last-block)
uv run hf download LouisM2001/filtr \
  --include "checkpoints/filtr_pbert_L/*" \
  --local-dir .

uv run python eval.py \
  --checkpoint checkpoints/filtr_pbert_L/model.pth \
  --split val \
  --exist_threshold 0.5 \
  --output_json checkpoints/filtr_pbert_L/eval_val.json
```

Or evaluate your own trained checkpoint (`experiments/<exp_name>/best.pth` or `last.pth`):

```bash
uv run python eval.py \
  --checkpoint experiments/donut_pmae/best.pth \
  --split val \
  --exist_threshold 0.5 \
  --output_json experiments/donut_pmae/eval_val.json
```

</details>

## Storage & Troubleshooting

<details>
<summary>Click to expand</summary>
<br>

- **Disk usage**: Check with `du -sh experiments/* data/donut/* wandb/ 2>/dev/null`; limit checkpoint sprawl via `training.keep_last_n=2` or `training.save_best_only=true`.
- **Hugging Face `429` rate limits**: Run `uv run hf auth login`, keep `--max_workers 1`, rerun `get_donut.py` to resume from cache, or clone via Git LFS (`git lfs install && git clone https://huggingface.co/datasets/LouisM2001/donut`).
- **Rips OOM**: Use `--n_points 1024`, `--n_workers 2`, and `--max_edge_length 0.5` (and/or `--sparse 0.1`).
- **Optional RepSurf CUDA ops**: RepSurf works on CPU/GPU out of the box with `cuda_ops: false`. To build its optional CUDA `pointops` extension locally: `uv run --no-build-isolation python models/baselines/repsurf/modules/pointops/setup.py build_ext --inplace`.

</details>

## DONUT Dataset Downloads

Daily cumulative downloads for [`LouisM2001/donut`](https://huggingface.co/datasets/LouisM2001/donut) on Hugging Face (history in [`stats/donut_downloads.csv`](stats/donut_downloads.csv)):

<p align="center">
  <img src="stats/donut_downloads_chart.png" alt="DONUT Hugging Face cumulative downloads" width="760">
</p>

## Citation

```bibtex
@inproceedings{Martinez2026FILTR,
  title={FILTR: Extracting Topological Features from Pretrained 3D Models},
  author={Louis Martinez and Maks Ovsjanikov},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```
