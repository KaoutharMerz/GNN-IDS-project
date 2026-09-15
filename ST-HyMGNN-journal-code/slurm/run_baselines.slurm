#!/bin/bash
#SBATCH --job-name=baseline_gnn
#SBATCH --account=def-aboz02
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --array=0-279%2
#SBATCH --output=logs/baseline_gnn_%A_%a.out
#SBATCH --error=logs/baseline_gnn_%A_%a.err

set -euo pipefail
source /path/to/venv/bin/activate
cd /path/to/st-hymgnn
mkdir -p logs

DATA_ROOT=/path/to/data
SEEDS=(42 43 47 45 46)
DATASETS=(bot_v2 ton_v2 bot_v3 cic_v3 ton_v3 unsw_v3 unsw_v2)
METHODS=(dids dlgnn graphids euler egraphsage eresgat dmgi ssdcm)
TASK=${TASK:-mc}

IDX=$SLURM_ARRAY_TASK_ID
METHOD=${METHODS[$((IDX / 35))]}
REST=$((IDX % 35))
DATASET=${DATASETS[$((REST / 5))]}
SEED=${SEEDS[$((REST % 5))]}
GRAPHIDS_DATASET=${DATASET%%_*}

case "$TASK:$METHOD" in
  bin:dids)       python run_dids_all.py --datasets "$DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  bin:dlgnn)      python run_dlgnn_all.py --datasets "$DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" --supervised ;;
  bin:graphids)   python run_graphids_our_split.py --datasets "$GRAPHIDS_DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  bin:euler)      python run_euler_all.py --datasets "$DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  bin:egraphsage) python run_egraphsage_all.py --datasets "$DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  bin:eresgat)    python run_eresgat_all.py --datasets "$DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  bin:dmgi)       python run_dmgi_all.py --datasets "$DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  bin:ssdcm)      python run_ssdcm_all.py --datasets "$DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  mc:dids)        python run_dids_multiclass.py --datasets "$DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  mc:dlgnn)       python run_dlgnn_mc_all.py --datasets "$DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" --supervised ;;
  mc:graphids)    python run_graphids_mc_all.py --datasets "$DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  mc:euler)       python run_euler_mc_all.py --datasets "$DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  mc:egraphsage)  python run_egraphsage_mc_all.py --datasets "$DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  mc:eresgat)     python run_eresgat_mc_all.py --datasets "$DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  mc:dmgi)        python run_dmgi_mc_all.py --datasets "$DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
  mc:ssdcm)       python run_ssdcm_mc_all.py --datasets "$DATASET" --seeds "$SEED" --device cuda --data-root "$DATA_ROOT" ;;
esac
