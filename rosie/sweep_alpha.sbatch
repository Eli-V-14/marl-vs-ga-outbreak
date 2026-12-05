#!/bin/bash
# Reward study: alpha (selfish -> shared credit) x 3 seeds as one job array.
#   sbatch rosie/sweep_alpha.sbatch
# Array index i -> alpha = ALPHAS[i % 5], seed = i / 5.
# NOTE: run  mkdir -p runs/slurm  first (SLURM opens the log file before the script runs).
# Python environment: set OUTBREAK_VENV to your virtualenv, or keep one at <repo>/.venv.
#SBATCH --job-name=outbreak-alpha
#SBATCH --partition=dgx
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-14
#SBATCH --output=runs/slurm/%x_%A_%a.out

set -eo pipefail
ALPHAS=(0.0 0.25 0.5 0.75 1.0)
A=${ALPHAS[$((SLURM_ARRAY_TASK_ID % 5))]}
SEED=$((SLURM_ARRAY_TASK_ID / 5))
VENV=${OUTBREAK_VENV:-.venv}
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1
python -m scripts.train --config configs/coevo.yaml --set seed="$SEED" --set env.alpha="$A" \
    --set name="alpha${A}" --out "runs/alpha${A}_s${SEED}"
