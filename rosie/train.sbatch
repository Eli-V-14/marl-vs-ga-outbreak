#!/bin/bash
# Train one run on a ROSIE DGX node (1 x V100, 8 CPU cores). Submit from the repo root,
# or use rosie/submit_long.sh, which also creates the log folder:
#   sbatch rosie/train.sbatch configs/rosie_coevo.yaml 0
#   sbatch rosie/train.sbatch configs/rosie_baseline.yaml 0
#   sbatch rosie/train.sbatch configs/rosie_coevo.yaml 1 --set env.human_comm=false   (ablation)
# Args: <config> <seed> [extra args for scripts.train]
#
# Python environment: set OUTBREAK_VENV to your virtualenv, or keep one at <repo>/.venv.
# Check partition names / limits first:  sinfo -s   and   scontrol show partition dgx
# NOTE: the log folder runs/slurm must exist BEFORE sbatch (SLURM opens the log file first).
#SBATCH --job-name=outbreak
#SBATCH --partition=dgx
#SBATCH --exclude=dh-dgx1-2       # its GPU fails on first use (driver 525, CUDA "devices busy or unavailable")
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=runs/slurm/%x_%j.out

set -eo pipefail
CONFIG=${1:?usage: sbatch rosie/train.sbatch <config> <seed> [args]}
SEED=${2:-0}
shift 2 || shift $#
NAME=$(basename "$CONFIG" .yaml)

# --- environment ---
VENV=${OUTBREAK_VENV:-.venv}
if [ -f "$VENV/bin/activate" ]; then
    source "$VENV/bin/activate"
else
    echo "WARNING: no virtualenv at '$VENV' (set OUTBREAK_VENV); using $(command -v python)"
fi
export OMP_NUM_THREADS=${SLURM_CPUS_PER_GPU:-8}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export PYTHONUNBUFFERED=1

# --- fail fast if anything is missing, and record the setup in the log ---
echo "host $(hostname)  job ${SLURM_JOB_ID:-local}  config $CONFIG  seed $SEED  started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import numpy, torch, yaml, pandas, scipy, matplotlib; \
print('python ok, torch', torch.__version__, 'cuda', torch.cuda.is_available()); \
assert torch.cuda.is_available(), 'no GPU visible: wrong partition or CPU-only torch'; \
x = torch.ones(256, 256, device='cuda'); print('GPU allocation ok', float((x @ x).sum()))"
# (is_available() alone is not enough: dh-dgx1-2 passed it, then failed on the first allocation)

python -m scripts.train --config "$CONFIG" --set seed="$SEED" --out "runs/${NAME}_s${SEED}" "$@"
echo "finished $(date)"
