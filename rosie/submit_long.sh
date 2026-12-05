#!/bin/bash
# Submit the long coevo + baseline runs (one GPU job each, per seed). Run from the repo root:
#   bash rosie/submit_long.sh            # seed 0
#   bash rosie/submit_long.sh 0 1 2      # seeds 0, 1 and 2 (6 jobs; needed for Mann-Whitney over seeds)
# Watch:   squeue -u $USER      tail -f runs/slurm/outbreak_<jobid>.out
# Results: runs/rosie_coevo_s<seed>/{stats,figures,hof}/ and runs/rosie_baseline_s<seed>/...
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/slurm                      # must exist before sbatch, or the job has nowhere to log
SEEDS=("$@")
[ ${#SEEDS[@]} -eq 0 ] && SEEDS=(0)
for s in "${SEEDS[@]}"; do
    sbatch rosie/train.sbatch configs/rosie_coevo.yaml "$s"
    sbatch rosie/train.sbatch configs/rosie_baseline.yaml "$s"
done
