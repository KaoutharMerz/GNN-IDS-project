#!/bin/bash
#SBATCH --job-name=sthymgnn_bin
#SBATCH --account=def-aboz02
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --array=0-39%2
#SBATCH --output=logs/sthymgnn_bin_%A_%a.out
#SBATCH --error=logs/sthymgnn_bin_%A_%a.err

set -euo pipefail
source /path/to/venv/bin/activate
cd /path/to/st-hymgnn
mkdir -p logs

DATA_ROOT=/path/to/data
SEEDS=(42 43 47 45 46)
DATASETS=(bot_v2 cic_v2 ton_v2 unsw_v2 bot_v3 cic_v3 ton_v3 unsw_v3)
IDX=$SLURM_ARRAY_TASK_ID
DATASET=${DATASETS[$((IDX / 5))]}
SEED=${SEEDS[$((IDX % 5))]}

case "$DATASET" in
  bot_v2)  python run_our_supcon_v2.py --datasets bot  --seed "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  cic_v2)  python run_our_supcon_v2.py --datasets cic  --seed "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  ton_v2)  python run_our_supcon_v2.py --datasets ton  --seed "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  unsw_v2) python run_our_supcon_v2.py --datasets unsw --seed "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  bot_v3)  python run_our_supcon_v3.py --datasets bot  --seed "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  cic_v3)  python run_our_supcon_v3.py --datasets cic  --seed "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  ton_v3)  python run_our_supcon_v3.py --datasets ton  --seed "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  unsw_v3) python run_our_supcon_v3.py --datasets unsw --seed "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
esac
