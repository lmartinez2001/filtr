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

FILTR predicts persistence diagrams from pretrained point-cloud encoder features in a feed-forward pass.

<p align="center">
  <img src="static/model.png" alt="FILTR model overview">
</p>

### Repository Layout

```text
topology/     # Pure NumPy/SciPy/Gudhi point-cloud, diagram, and metric primitives
backbones/    # Single registry of pretrained backbones and checkpoint metadata
datasets/     # TokenPersistenceDataset and PointCloudPersistenceDataset loaders
models/       # FILTR, FILTREnd2End, SetCriterion, Hungarian matcher, and baselines
training/     # Unified train/eval engine, checkpointing, tracking, scheduler, profiler
preprocess/   # CLI scripts for DONUT download, diagrams, splits, and feature extraction
train.py      # Hydra training entrypoint
eval.py       # Checkpoint evaluation CLI (W2, dB, PIE)
```

## Recommended Setup: Dev Container

Clone with submodules:

```bash
git clone --recursive https://github.com/lmartinez2001/filtr.git
cd filtr
```

Create host directories for data, checkpoints, and experiment outputs:

```bash
mkdir -p /path/to/filtr-data
mkdir -p /path/to/filtr-ckpts
mkdir -p /path/to/filtr-experiments
```

Edit `.devcontainer/devcontainer.json` and set bind mounts for your machine:

```json
"mounts": [
  "source=/path/to/filtr-data,target=/workspaces/filtr/data,type=bind,consistency=cached",
  "source=/path/to/filtr-ckpts,target=/workspaces/filtr/ckpts,type=bind,consistency=cached",
  "source=/path/to/filtr-experiments,target=/workspaces/filtr/experiments,type=bind,consistency=cached"
]
```

Then run VS Code command:

```text
Dev Containers: Rebuild and Reopen in Container
```

The devcontainer runs `bash extensions/install_extensions.sh` after creation so CUDA extensions are built after GPU access is available.

### Local / Editable Install & Reproducible Requirements

For development, install dependencies from `requirements.txt` and install the repo in editable mode (using `pyproject.toml`):

```bash
pip install -r requirements.txt
pip install --no-deps -e .
```

For reproducible pinned environments, pass `constraints.txt`:

```bash
pip install -r requirements.txt -c constraints.txt
pip install --no-deps -e .
```

## Using a Prebuilt Docker Image

### Image Strategy

FILTR publishes a single self-contained image (`ghcr.io/lmartinez2001/filtr:latest`) that bundles CUDA 11.3, Python 3.8, PyTorch 1.12, all Python requirements (including `fvcore` and `gudhi`), and the repository source installed under `/workspaces/filtr`. It works both as a VS Code devcontainer base and as a standalone runtime container. Large runtime directories (`data/`, `ckpts/`, `experiments/`) are intentionally excluded from the image and should be bind-mounted from the host. CUDA extensions (`chamfer_dist`, `emd`, `KNN_CUDA`) are compiled on first container startup (`postCreateCommand`) so they match the host GPU architecture.

In `.devcontainer/devcontainer.json`, replace the `build` block with:

```json
"image": "ghcr.io/lmartinez2001/filtr:latest"
```

For plain Docker:

```bash
docker run --gpus all -it \
  --shm-size=8g \
  -v /path/to/filtr-data:/workspaces/filtr/data \
  -v /path/to/filtr-ckpts:/workspaces/filtr/ckpts \
  -v /path/to/filtr-experiments:/workspaces/filtr/experiments \
  ghcr.io/lmartinez2001/filtr:latest
```

Inside the container, build CUDA extensions once before GPU feature extraction:

```bash
bash extensions/install_extensions.sh
```

If you need the optional RepSurf CUDA `pointops` extension (compiled artifacts are not tracked in Git):

```bash
cd models/baselines/repsurf/modules/pointops && python3 setup.py install --user
```

### Docker Image Smoke Test

Verify a released image on any host (no GPU required):

```bash
docker run --rm ghcr.io/lmartinez2001/filtr:latest bash -lc '
  python3 --version &&
  nvcc --version &&
  python3 -c "import torch, hydra, gudhi, fvcore, backbones, topology, datasets, models, training; print(\"PyTorch\", torch.__version__, \"OK\")" &&
  python3 -m pytest -q tests
'
```

To verify CUDA runtime access on a GPU host:

```bash
docker run --rm --gpus all ghcr.io/lmartinez2001/filtr:latest \
  python3 -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

## Download Pretrained Encoders Checkpoints

Inspect the exact checkpoint mapping expected under `ckpts/`:

```bash
python3 preprocess/download_checkpoints.py --list
```

| Backbone key | Expected filename under `ckpts/` | Upstream source | License |
|---|---|---|---|
| `pbert` | `dvae.pth`, `Point-BERT.pth` | [Point-BERT](https://github.com/lulutang0608/Point-BERT) | MIT |
| `pmae` | `pointmae_pretrain.pth` | [Point-MAE](https://github.com/Pang-Yatian/Point-MAE) | MIT |
| `pcpmae` | `PCP-MAE-300.pth` | [PCP-MAE](https://github.com/aHapBean/PCP-MAE) | MIT |
| `pgpt` | `pointgpt_pretrained.pth` | [PointGPT](https://github.com/CGuangyan-BIT/PointGPT) | MIT |
| `p2vec` | `point2vec_pretrained.pth` | [point2vec](https://github.com/karimknaebel/point2vec) (manual download) | MIT |

Download checkpoints into `ckpts/`:

```bash
python3 preprocess/download_checkpoints.py ckpts
```

To skip Google Drive downloads or verify existing files and print SHA256 digests:

```bash
python3 preprocess/download_checkpoints.py ckpts --skip-google-drive
python3 preprocess/download_checkpoints.py ckpts --verify
```

## Download DONUT

Log in to Hugging Face before downloading DONUT to avoid anonymous API rate limits:

```bash
hf auth login
# (or on older huggingface_hub versions: huggingface-cli login)
```

Download the full dataset (keeps `--max_workers 1` by default to respect Hugging Face rate limits; rerunning resumes from cache):

```bash
python3 preprocess/datasets/get_donut.py data/donut
```

Useful options for faster prototyping or partial downloads:

```bash
# Point clouds and splits only (skip .npz meshes)
python3 preprocess/datasets/get_donut.py data/donut --only pcd --max_workers 1

# Quick smoke subset (first 16 point clouds + root metadata)
python3 preprocess/datasets/get_donut.py data/donut --only pcd --max_samples 16
```

If Hugging Face API rate limits persist, clone directly via Git LFS:

```bash
git lfs install
git clone https://huggingface.co/datasets/LouisM2001/donut data/donut_raw
```

## Extract Pretrained Backbone Features

Initialize the desired backbone submodule(s):

```bash
git submodule update --init --recursive third_party/pointbert
# Also available: third_party/pointmae, third_party/pcpmae, third_party/pointgpt, third_party/point2vec
```

Use the unified feature extractor (`extract_backbone_features.py`) for any supported backbone (`pbert`, `pmae`, `pcpmae`, `pgpt`, `p2vec`). Output directories and `.npz` keys (`patch_tokens`, `patch_pos_embeddings`, `layer_features_0..11`, `group_centers`) are standardized across backbones:

```bash
# Point-BERT
python3 preprocess/features_extraction/extract_backbone_features.py \
  --backbone pbert \
  --model_ckpt ckpts/Point-BERT.pth \
  --dvae_ckpt ckpts/dvae.pth \
  --pcd_dir data/donut/pcd \
  --output_dir data/donut/features \
  --in_points 1024 \
  --out_points 2048 \
  --seed 0

# Point-MAE (swap --backbone and --model_ckpt for pcpmae, pgpt, or p2vec)
python3 preprocess/features_extraction/extract_backbone_features.py \
  --backbone pmae \
  --model_ckpt ckpts/pointmae_pretrain.pth \
  --pcd_dir data/donut/pcd \
  --output_dir data/donut/features \
  --in_points 1024 \
  --out_points 2048 \
  --seed 0
```

Features are written to `data/donut/features/<backbone>/out_2048/in_1024/`. Pass `--dry_run` to validate inputs without GPU weights.

## Compute Persistence Diagrams

All preprocessing scripts deterministically subsample each point cloud to `--n_points 1024` (matching the paper) using the same per-sample seed (`--seed 0`).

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

Vietoris-Rips diagrams (evaluated on a 2K subset of DONUT in the paper):

> [!CAUTION]
> Computing a dense 2-skeleton Rips complex on full 8,192-point clouds with `--max_edge_length 2.0` creates up to $\binom{8192}{3} \approx 9\times 10^{10}$ triangles and will exhaust RAM even on 500+ GB machines. Always subsample (`--n_points 1024`), keep `--n_workers <= 2`, and use a bounded `--max_edge_length` (e.g. `0.5`) or Gudhi's `--sparse 0.1` approximation.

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

## Build Dataset Indices

Generate portable split manifests (relative to `data/donut`):

```bash
# Feature-based training (Point-BERT)
python3 preprocess/datasets/create_splits.py \
  --diagram_dir data/donut/diagrams_alpha \
  --pcd_dir data/donut/pcd \
  --tokens_dir data/donut/features/pbert/out_2048/in_1024 \
  --split_dir data/donut \
  --output_dir data/donut \
  --relative_to data/donut \
  --output_suffix _out2048_in1024_pbert \
  --overwrite

# End-to-end training (no precomputed tokens required)
python3 preprocess/datasets/create_splits.py \
  --diagram_dir data/donut/diagrams_alpha \
  --pcd_dir data/donut/pcd \
  --split_dir data/donut \
  --output_dir data/donut \
  --relative_to data/donut \
  --output_suffix _end2end \
  --overwrite
```

## Train

### Frozen Pretrained Encoder (Default)

```bash
python3 train.py exp_name=donut_pbert
```

Switch backbone or filtration via Hydra overrides:

```bash
python3 train.py exp_name=donut_pmae dataset.backbone=pmae
python3 train.py exp_name=donut_pbert_rips dataset=donut_rips
```

### End-to-End Baselines

Train FILTR end-to-end with PointNet, PointNet++, DGCNN, or RepSurf (`baseline=pointnet|pointnet2|dgcnn|repsurf`):

```bash
python3 train.py \
  exp_name=donut_e2e_dgcnn \
  model=filtr_end2end \
  dataset=donut_end2end \
  baseline=dgcnn
```

### Checkpoint Retention

Control disk usage during long runs with `training.save_every`, `training.keep_last_n`, and `training.save_best_only`:

```bash
# Keep last.pth, best.pth, and only the 3 most recent periodic checkpoints
python3 train.py exp_name=donut_pbert training.save_every=10 training.keep_last_n=3

# Keep only best.pth
python3 train.py exp_name=donut_pbert training.save_best_only=true
```

## Evaluate ($W_2$, $d_B$, PIE)

Evaluate a saved checkpoint using the paper's persistence diagram metrics (2-Wasserstein $W_2$, Bottleneck distance $d_B$, and Persistence Image Error PIE, both thresholded and raw):

```bash
python3 eval.py \
  --checkpoint experiments/donut_pbert/best.pth \
  --split val \
  --exist_threshold 0.5 \
  --output_json experiments/donut_pbert/eval_val.json
```

## Experiment Logging with W&B

The default logger (`logger=default`) performs no external logging. To log to Weights & Biases:

```bash
wandb login
# or set environment variables:
export WANDB_API_KEY=<your-api-key>
export WANDB_ENTITY=<your-wandb-entity>
export WANDB_PROJECT=FILTR

python3 train.py exp_name=donut_pbert logger=wandb \
  logger.project=FILTR \
  logger.entity=<your-entity> \
  logger.group=alpha_ablation \
  logger.tags='[pbert,alpha]'
```

For offline logging (e.g., clusters without outbound network access):

```bash
WANDB_MODE=offline python3 train.py exp_name=donut_pbert logger=wandb
# Sync later with: wandb sync wandb/offline-run-*
```

## Storage & Artifact Management

Recommended directory layout (mount `data/`, `ckpts/`, and `experiments/` from host storage outside the container):

```text
filtr/
├── data/donut/           # pcd/, obj/, diagrams_alpha/, diagrams_rips/, features/, *.json
├── ckpts/                # Pretrained backbone weights (~100–300 MB each)
├── experiments/<run>/    # config.yaml, last.pth, best.pth, checkpointXXXX.pth
└── wandb/                # Local W&B run caches (gitignored)
```

- Check disk usage per run: `du -sh experiments/* data/donut/* wandb/ 2>/dev/null`
- Prune old periodic checkpoints automatically with `training.keep_last_n=2` or `training.save_best_only=true`.
- Clean local W&B cache safely after syncing: `wandb sync --clean` or `rm -rf wandb/`.

## Troubleshooting

- **Hugging Face `429 Too Many Requests` / rate limits**: Run `hf auth login`, pass `--max_workers 1`, and rerun `get_donut.py` to resume from the local HF cache. For large downloads, use `--only pcd` or the Git LFS fallback above.
- **Google Drive `gdown` failures**: Google Drive occasionally throttles public links. Rerun with `--skip-google-drive` for direct checkpoints and manually place `PCP-MAE-300.pth` / `pointgpt_pretrained.pth` under `ckpts/`, then run `python3 preprocess/download_checkpoints.py ckpts --verify`.
- **Rips diagram computation runs out of RAM**: Do not pass 8,192-point clouds with `--max_edge_length 2.0`. Use `--n_points 1024`, `--n_workers 2`, and `--max_edge_length 0.5` (and/or `--sparse 0.1`).
- **CUDA extension build failures (`chamfer_dist`, `emd`, `KNN_CUDA`)**: Ensure you are running inside a GPU-enabled container (`--gpus all`) with `nvcc` available and `TORCH_CUDA_ARCH_LIST` matching your GPU compute capability, then run `bash extensions/install_extensions.sh`.
- **Missing `data/` or `ckpts/` inside Docker**: Verify bind mounts in `.devcontainer/devcontainer.json` or `docker run -v ...` point to existing host paths.
- **W&B authentication or offline clusters**: Export `WANDB_API_KEY` or run with `WANDB_MODE=offline` (or `logger=default`).
- **GHCR image pull denied**: Confirm `ghcr.io/lmartinez2001/filtr` package visibility is public on GitHub or authenticate via `docker login ghcr.io`.

## Citation

```bibtex
@inproceedings{Martinez2026FILTR,
  title={FILTR: Extracting Topological Features from Pretrained 3D Models},
  author={Louis Martinez and Maks Ovsjanikov},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```
