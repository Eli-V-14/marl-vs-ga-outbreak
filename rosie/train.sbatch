#!/bin/bash
# Train one run on ROSIE. Submit from the repo root:
#   sbatch rosie/train.sbatch configs/coevo.yaml 0
#   sbatch rosie/train.sbatch configs/baseline.yaml 0
#   sbatch rosie/train.sbatch configs/coevo.yaml 0 --set env.human_comm=false   (ablation)
# Args: <config> <seed> [extra args for scripts.train]
# NOTE: check the partition / GPU flags against the current ROSIE docs before submitting.
#SBATCH --job-name=outbreak
#SBATCH --partition=teaching
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=4
#SBATCH --time=1-00:00:00
#SBATCH --output=runs/slurm/%x_%j.out

set -euo pipefail
CONFIG=${1:?usage: sbatch rosie/train.sbatch <config> <seed> [args]}
SEED=${2:-0}
shift 2 || true
NAME=$(basename "$CONFIG" .yaml)
mkdir -p runs/slurm
# activate your environment here, e.g.:  source .venv/bin/activate
python -m scripts.train --config "$CONFIG" --set seed="$SEED" --out "runs/${NAME}_s${SEED}" "$@"
