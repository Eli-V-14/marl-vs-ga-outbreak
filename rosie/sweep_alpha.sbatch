#!/bin/bash
# Reward study: alpha (selfish -> shared credit) x 3 seeds as one job array.
#   sbatch rosie/sweep_alpha.sbatch
# Array index i -> alpha = ALPHAS[i % 5], seed = i / 5.
# NOTE: check the partition / GPU flags against the current ROSIE docs before submitting.
#SBATCH --job-name=outbreak-alpha
#SBATCH --partition=teaching
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=4
#SBATCH --time=1-00:00:00
#SBATCH --array=0-14
#SBATCH --output=runs/slurm/%x_%A_%a.out

set -euo pipefail
ALPHAS=(0.0 0.25 0.5 0.75 1.0)
A=${ALPHAS[$((SLURM_ARRAY_TASK_ID % 5))]}
SEED=$((SLURM_ARRAY_TASK_ID / 5))
mkdir -p runs/slurm
# activate your environment here, e.g.:  source .venv/bin/activate
python -m scripts.train --config configs/coevo.yaml --set seed="$SEED" --set env.alpha="$A" \
    --set name="alpha${A}" --out "runs/alpha${A}_s${SEED}"
