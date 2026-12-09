#!/bin/bash
# Follow-up evaluations of ONE training seed (both models in one job). See outbreak/extra_eval.py.
# Submit from the repo root, or use rosie/submit_extra.sh:
#   sbatch rosie/extra_eval.sbatch evolved   0      # final zombies vs evolved humans (humans_final.npy)
#   sbatch rosie/extra_eval.sbatch phases    0      # phases 1-30 vs the 7 scripted opponents
#   sbatch rosie/extra_eval.sbatch crossplay 0      # zombie phase x human phase, both models
#   sbatch rosie/extra_eval.sbatch diagonal  0      # zombie phase p vs human phase p, p = 1..30
#   sbatch rosie/extra_eval.sbatch phases 1 --episodes 30          (extra args go to scripts.extra_eval)
# Args: <evolved|phases|crossplay|diagonal> <training seed> [extra args]
# Episodes run in parallel, one worker per CPU (8 here; raise --cpus-per-gpu for more).
# Everything is resumable: resubmitting a cut-off job only redoes what's missing.
# Rough times with 8 workers (~1.3 s per episode measured on a laptop, both models):
#   evolved ~5 min per population, phases ~3 h (8400 episodes), crossplay ~1 h (every 3rd phase),
#   diagonal ~15 min (1200 episodes).
#SBATCH --job-name=outbreak-extra
#SBATCH --partition=dgx
#SBATCH --exclude=dh-dgx1-2
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=24G
#SBATCH --time=0-12:00:00
#SBATCH --output=runs/slurm/%x_%j.out

set -eo pipefail
KIND=${1:?usage: sbatch rosie/extra_eval.sbatch <evolved|phases|crossplay|diagonal> <training seed> [args]}
TRAIN_SEED=${2:?usage: sbatch rosie/extra_eval.sbatch <evolved|phases|crossplay|diagonal> <training seed> [args]}
shift 2

VENV=${OUTBREAK_VENV:-.venv}
if [ -f "$VENV/bin/activate" ]; then
    source "$VENV/bin/activate"
else
    echo "WARNING: no virtualenv at '$VENV' (set OUTBREAK_VENV); using $(command -v python)"
fi
export PYTHONUNBUFFERED=1

echo "host $(hostname)  job ${SLURM_JOB_ID:-local}  $KIND  training seed $TRAIN_SEED  started $(date)"
python -m scripts.extra_eval "$KIND" --train-seed "$TRAIN_SEED" --workers "${SLURM_CPUS_PER_GPU:-8}" "$@"
echo "finished $(date)"
