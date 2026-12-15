# ST-HyMGNN

Implementation and evaluation code for **ST-HyMGNN**, a spatio-temporal graph learning framework for network intrusion detection.

## Overview

ST-HyMGNN integrates complementary structural and temporal information to learn discriminative flow representations:

- **Dual-channel spatial encoding** captures physical-flow interactions and triangle-motif structure.
- **Temporal Hierarchical Attention Memory (THAM)** combines node, link and motif-role histories through recency-aware attention.
- **Geometry-aware contrastive learning** couples normalized flow embeddings with supervised contrastive learning and hard-negative mining.

The framework supports binary and multiclass classification across eight NF-v2/NF-v3 dataset settings. The evaluation suite includes DIDS, DLGNN, GraphIDS, EULER, E-GraphSAGE, E-ResGAT, DMGI and SSDCM.

## Setup

Python 3.11+, PyTorch and PyTorch Geometric are required. Install a PyTorch build compatible with your CUDA environment, then run:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Dataset preparation, model versions and experiment profiles are described in [the reproducibility guide](docs/reproducibility.md). External baseline dependencies are listed in [the baseline guide](docs/baselines.md).

## Experiments

```bash
python run.py list
python run.py train --method sthymgnn --task multiclass --dataset cic_v3 \
  --data-root /path/to/data --seeds 42 43 47 45 46
```

Each method has one runner for binary and multiclass tasks; dataset settings are stored in `configs/`. Add `--dry-run` to inspect a configured command. Further training, persistent-memory and SLURM commands are provided in [the experiment guide](docs/commands.md).

```bash
python -m runners.analyze aggregate --root results/v3/cic/our_supcon_mc_flowhead --task multiclass
python -m unittest discover -s tests -v
```

## Repository Structure

```text
src/        Model, dataset adapters and evaluation utilities
runners/    One binary/multiclass runner per method
configs/    Dataset-specific experiment configurations
slurm/      Cluster execution template
tests/      Regression and protocol tests
docs/       Reproducibility and baseline documentation
```

[Source code](https://github.com/KaoutharMerz/GNN-IDS-project/tree/journal/sthymgnn-release/ST-HyMGNN-journal-code)
