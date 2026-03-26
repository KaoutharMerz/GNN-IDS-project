# IDS Reproducible Preprocessing

This project starts from preprocessing first, with a setup aligned to the baseline notebook:

- same dataset-specific loading logic
- same feature transforms
- same imbalance-preserving subset logic (`5000` budget by default)
- snapshot slicing by row order (proxy temporal order)

## 1) Install

```bash
python -m pip install -r requirements.txt
```

## 2) Run one dataset

```bash
python scripts/run_preprocess.py ^
  --dataset unsw_nb15 ^
  --root "C:\path\to\unsw-nb15" ^
  --output "C:\path\to\artifacts\unsw" ^
  --subset-size 5000 ^
  --window-size 5000 ^
  --step-size 1
```

## 3) Output artifacts

- `metadata.json`: full run configuration and dimensions
- `class_distribution_preprocessed.csv`: distribution after preprocessing
- `class_distribution_subset.csv`: distribution after subset selection
- `train_graph.npz`, `test_graph.npz`: features, labels, edge_index
- `snapshot_manifest.csv`: per-snapshot ranges and label distribution

## Notes

- `--preserve-original-order` can be enabled if you want sampled rows sorted by original row index before snapshot slicing.
- By default, behavior matches the baseline style: sampled classes are concatenated in class blocks.

## 4) Train Models (Binary + Multiclass)

```bash
python scripts/train_ids_models.py ^
  --artifacts-root "C:\path\to\artifacts" ^
  --datasets "nsl_kdd,unsw_nb15,unsw_nb15_multiclass,cicids2017,kdd_cup_99" ^
  --models "gb,gcn,gat,graphsage,gin,clustergcn,arma,cagn_gat_fusion,multiscale_gat,cagn,dstgnn_proposed" ^
  --seeds "42,43,44" ^
  --epochs 200 ^
  --hidden-dim 64 ^
  --dst-use-focal ^
  --dst-lambda-contrastive 0.1
```

Outputs are written to `artifacts/experiments` by default:
- `results_raw.csv`
- `results_summary_mean_std.csv`
- `classification_reports.json`

## 5) Run Ablation on the Proposed Model

```bash
python scripts/run_ablation.py ^
  --artifacts-root "C:\path\to\artifacts" ^
  --datasets "unsw_nb15_multiclass,cicids2017,nsl_kdd,kdd_cup_99" ^
  --seeds "42,43,44" ^
  --epochs 200 ^
  --use-focal ^
  --lambda-contrastive 0.1
```

Outputs are written to `artifacts/ablation` by default:
- `ablation_raw.csv`
- `ablation_summary_mean_std.csv`
- `ablation_reports.json`
