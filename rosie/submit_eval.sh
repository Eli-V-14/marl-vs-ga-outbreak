#!/bin/bash
# Submit the final-model evaluation jobs: 2 per training seed (co-evolution + base).
# Run from anywhere inside the repo:
#   bash rosie/submit_eval.sh 0          # training seed 0 -> 2 jobs
#   bash rosie/submit_eval.sh 1 2        # training seeds 1 and 2 -> 4 jobs (once they're trained)
#   bash rosie/submit_eval.sh 0 -- --episodes 50     # args after -- go to scripts.eval_final
# A training seed whose run folders aren't finished yet is skipped with a message, not submitted.
# A job that is already queued or running (same seed and model) is not submitted again.
# Watch:   squeue -u $USER      tail -f runs/slurm/outbreak-eval-t<seed>-<model>_<jobid>.out
# Then:    python -m scripts.summarize_final
set -euo pipefail
cd "$(dirname "$0")/.."
source rosie/_submit_once.sh
mkdir -p runs/slurm                      # must exist before sbatch, or the job has nowhere to log

SEEDS=(); EXTRA=()
while [ $# -gt 0 ]; do
    if [ "$1" = "--" ]; then shift; EXTRA=("$@"); break; fi
    SEEDS+=("$1"); shift
done
[ ${#SEEDS[@]} -eq 0 ] && { echo "usage: bash rosie/submit_eval.sh <training seed>... [-- extra args]"; exit 1; }

for t in "${SEEDS[@]}"; do
    for pair in "coevo:rosie_coevo" "baseline:rosie_baseline"; do
        model=${pair%%:*}; run="runs/${pair#*:}_s${t}"
        if [ ! -f "$run/zombies_final.pt" ] || [ ! -f "$run/config.yaml" ]; then
            echo "skip training seed $t $model: $run/zombies_final.pt not found (not trained yet?)"
            continue
        fi
        submit_once "outbreak-eval-t$t-$model" rosie/eval_final.sbatch "$t" "$model" ${EXTRA[@]+"${EXTRA[@]}"}
    done
done
