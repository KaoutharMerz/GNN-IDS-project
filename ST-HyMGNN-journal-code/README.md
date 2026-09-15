# ST-HyMGNN Journal Code

This repository contains the implementation used for the ST-HyMGNN journal experiments on NF-v2 and NF-v3 network-flow intrusion detection datasets. It includes the proposed model, reproduced baselines, metric computation, post-processing utilities, and compact SLURM templates for GPU execution.

## Contents

```text
our_model/                 ST-HyMGNN architecture and SupCon-HNM objective
adapt/                     Dataset adapters and graph transformations
utils/                     Metrics and plotting helpers
graphids/                  Lightweight GraphIDS components used by the wrapper
run_our_supcon_v2.py       ST-HyMGNN binary NF-v2 runner
run_our_supcon_v3.py       ST-HyMGNN binary NF-v3 runner
run_our_supcon_mc_all.py   ST-HyMGNN multiclass runner
run_*_all.py               Binary baseline runners
run_*_mc_all.py            Multiclass baseline runners
configs/                   Reproducibility notes and command recipes
slurm/                     SLURM templates
```

Large artifacts are intentionally excluded: raw datasets, generated graph snapshots, checkpoints, logs, predictions, plots, and result archives.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install PyTorch and PyTorch Geometric versions compatible with the local CUDA driver before running GPU experiments.

## Reproducibility

The experiments use chronological train/validation/test partitions with training-only preprocessing statistics and a fixed held-out test split for all reproduced methods. Method-specific graph transformations are applied only when required by the original baseline.

Main seeds:

```text
42, 43, 47, 45, 46
```

See `configs/reproducibility.md` for dataset layout and metric definitions. See `configs/journal_commands.md` for commands used to reproduce the main tables.

## Quick Start

```bash
DATA_ROOT=/path/to/data
python run_our_supcon_mc_all.py \
  --datasets bot_v2 cic_v3 ton_v3 \
  --seeds 42 43 47 45 46 \
  --device cuda \
  --data-root "$DATA_ROOT"
```

## Baselines

The release includes wrappers for DIDS, DLGNN, GraphIDS, EULER, E-GraphSAGE, E-ResGAT, DMGI, and SSDCM. Each wrapper evaluates the method on the same chronological partitions and writes metrics in the common `results/` format.

## Output Format

Each run writes:

```text
results/<version>/<dataset>/<method>/seed<seed>/
  metrics.json
  predictions.npz
  plots/
```

`metrics.json` contains the values used by the journal tables. `predictions.npz` stores labels, predictions, scores, and embeddings when available for downstream figures.
