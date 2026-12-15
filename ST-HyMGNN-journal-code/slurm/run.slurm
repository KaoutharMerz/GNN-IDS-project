#!/bin/bash
#SBATCH --job-name=sthymgnn
#SBATCH --time=18:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --array=0-4%2
#SBATCH --output=logs/sthymgnn_%A_%a.out
#SBATCH --error=logs/sthymgnn_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${DATA_ROOT:?Set DATA_ROOT before submitting}"
SEEDS=(42 43 47 45 46)
python run.py train --method "${METHOD:-sthymgnn}" \
  --task "${TASK:-multiclass}" --dataset "${DATASET:-cic_v3}" \
  --data-root "$DATA_ROOT" --device cuda \
  --seeds "${SEEDS[$SLURM_ARRAY_TASK_ID]}"
