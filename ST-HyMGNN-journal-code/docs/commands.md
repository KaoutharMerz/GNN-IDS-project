# Experiment Commands

Run from the release root after installation:

Binary, multiclass and dataset-specific variants share one runner per method. Settings are read from `configs/experiments.json` and `configs/defaults.json`.

```bash
python run.py list
python run.py train --method sthymgnn --task multiclass --dataset cic_v3 --data-root /path/to/data --dry-run
python run.py train --method dlgnn --task multiclass --dataset ton_v3 --data-root /path/to/data --dry-run
python run.py train --method euler --task multiclass --dataset cse_v2 --data-root /path/to/data --dry-run
python -m runners.dlgnn --task multiclass --dataset ton_v3 --data-root /path/to/data --dry-run
```

Inspect the command, then remove `--dry-run` to execute a verified recipe. Source-only recipes awaiting provenance checks are blocked unless explicitly acknowledged with `--allow-unverified`. Do not use that option as evidence of exact reproduction.

The corrected persistent-memory implementation uses a separate runner and output namespace:

```bash
python -m runners.sthymgnn --pipeline temporal --data /path/to/dataset.pt --output results/temporal_validation --device cuda --seed 42 --time-axis recorded --benign-class 0 --preflight
```

For supplied NF-v2 row-order data, choose `--time-axis row-order` explicitly. Use the recorded benign class ID, not a universal default. Remove `--preflight` only when ready to train.

For Slurm, create the logs directory before submission and set the account at submission time:

```bash
mkdir -p logs
export DATA_ROOT=/path/to/data
export DATASET=cic_v3
sbatch --account=YOUR_ACCOUNT slurm/run.slurm
```

Select a compatible GPU environment before submission. The template does not activate a machine-specific virtual environment, alter the training configuration, or replace existing jobs.

Evaluation:

```bash
python -m runners.analyze aggregate --root results/v3/cic/our_supcon_mc_flowhead --task multiclass
python -m runners.analyze metrics --predictions results/run/seed42/predictions.npz --benign-class 0
python -m unittest discover -s tests -v
```
