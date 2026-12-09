#!/bin/bash
# Evaluate the final (phase 30) model of ONE trained run on evaluation seeds 3, 4 and 5.
# One job per (training seed, model): 3 training seeds x 2 models = 6 jobs in total.
# Submit from the repo root, or use rosie/submit_eval.sh (creates the log folder, checks the run):
#   sbatch rosie/eval_final.sbatch 0 coevo
#   sbatch rosie/eval_final.sbatch 0 baseline
#   sbatch rosie/eval_final.sbatch 1 coevo --episodes 50          (extra args go to scripts.eval_final)
# Args: <training seed> <coevo|baseline> [extra args]
# Reads   runs/rosie_coevo_s<t>/  or  runs/rosie_baseline_s<t>/   (zombies_final.pt + config.yaml)
# Writes  results/final_eval/training_<t>/<co-evolution|base>/evaluation_{3,4,5}/
# A finished evaluation seed is skipped, so resubmitting a cut-off job only redoes what's missing.
# The network runs on CPU (scripts.eval_final --device cpu default): some DGX nodes' GPUs fail on
# first use (dh-dgx1-1, dh-dgx1-2), and the simulation, not the network, is the slow part anyway.
#SBATCH --job-name=outbreak-eval
#SBATCH --partition=dgx
#SBATCH --exclude=dh-dgx1-2       # its GPU fails on first use (see train.sbatch)
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=16G
#SBATCH --time=0-08:00:00
#SBATCH --output=runs/slurm/%x_%j.out

set -eo pipefail
TRAIN_SEED=${1:?usage: sbatch rosie/eval_final.sbatch <training seed> <coevo|baseline> [args]}
MODEL=${2:?usage: sbatch rosie/eval_final.sbatch <training seed> <coevo|baseline> [args]}
shift 2

# --- environment (same as train.sbatch) ---
VENV=${OUTBREAK_VENV:-.venv}
if [ -f "$VENV/bin/activate" ]; then
    source "$VENV/bin/activate"
else
    echo "WARNING: no virtualenv at '$VENV' (set OUTBREAK_VENV); using $(command -v python)"
fi
export OMP_NUM_THREADS=${SLURM_CPUS_PER_GPU:-8}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export PYTHONUNBUFFERED=1

echo "host $(hostname)  job ${SLURM_JOB_ID:-local}  training seed $TRAIN_SEED  model $MODEL  started $(date)"
python -c "import torch, pandas; print('torch', torch.__version__, '(network runs on CPU)')"

python -m scripts.eval_final --train-seed "$TRAIN_SEED" --model "$MODEL" --eval-seeds 3 4 5 "$@"
echo "finished $(date)"
