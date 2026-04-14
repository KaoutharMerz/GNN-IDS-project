# ST-RelGNN for Intrusion Detection (IDS)

This repository contains an IDS  pipeline with:

- reproducible preprocessing for multiple benchmark datasets
- unified baseline benchmarking (classical ML + GNNs)
- the proposed model reported as `ST-RelGNN`
-  ablation outputs

## Project Highlights

- Binary and multiclass evaluation across:
  - CICIDS2017
  - KDD Cup 99
  - NSL-KDD
  - UNSW-NB15
- Ablation protocol  

## Current Repository Layout

- `scripts/`: execution scripts (preprocess, train, ablation)
- `src/`: model and pipeline source code
- `notebook.ipynb`: analysis notebook (per-dataset views )
- `artifacts_eval/results/binary et multiclass/`: final curated results

Final curated folder content:

- `artifacts_eval/results/binary et multiclass/final_manifest.json`
- `artifacts_eval/results/binary et multiclass/02_models/binary_all_datasets/`
- `artifacts_eval/results/binary et multiclass/02_models/multiclass_all_datasets/`
- `artifacts_eval/results/binary et multiclass/02_models/unsw_multiclass_grouped_/`
- `artifacts_eval/results/binary et multiclass/03_reports/ablation/`

## Final Result Files (Reference)

### Binary (all datasets)

- `02_models/binary_all_datasets/ranking_by_dataset_macro_f1.csv`
- `02_models/binary_all_datasets/results_summary_mean_std.csv`
- `02_models/binary_all_datasets/results_raw.csv`
- `02_models/binary_all_datasets/classification_reports.json`

### Multiclass (all datasets)

- `02_models/multiclass_all_datasets/ranking_by_dataset_macro_f1.csv`
- `02_models/multiclass_all_datasets/results_summary_mean_std.csv`
- `02_models/multiclass_all_datasets/results_raw.csv`
- `02_models/multiclass_all_datasets/classification_reports.json`

### UNSW grouped multiclass (separate run)

- `02_models/unsw_multiclass_grouped_/results_summary_mean_std.csv`
- `02_models/unsw_multiclass_grouped_/results_raw.csv`
- `02_models/unsw_multiclass_grouped_/classification_reports.json`

### Ablation

- `03_reports/ablation/ablation_merged.csv`
- `03_reports/ablation/protocol1.csv`
- `03_reports/ablation/unsw_multiclass.csv`
- `03_reports/ablation/unsw_ablation_macrof1.png`

## Installation

```bash
python -m pip install -r requirements.txt
```

## Quick Start (Notebook)

Open:

- `notebook.ipynb`

The notebook reads:

- `artifacts_eval/results/binary et multiclass/02_models/binary_all_datasets/ranking_by_dataset_macro_f1.csv`
- `artifacts_eval/results/binary et multiclass/02_models/multiclass_all_datasets/ranking_by_dataset_macro_f1.csv`
- `artifacts_eval/results/binary et multiclass/02_models/unsw_multiclass_grouped_/results_summary_mean_std.csv`
- `artifacts_eval/results/binary et multiclass/03_reports/ablation/ablation_merged.csv`

## Reproduction Scripts

- `scripts/run_preprocess.py`
- `scripts/train_ids_models.py`
- `scripts/run_ablation.py`

Typical usage:

```bash
python scripts/run_preprocess.py --help
python scripts/train_ids_models.py --help
python scripts/run_ablation.py --help
```

## Naming Note

The proposed method may appear as `dstgnn_proposed` in training script arguments, while final reported tables use:

- `ST-RelGNN`


