#!/bin/bash
# Submit follow-up evaluation jobs: one job per training seed (both models inside it).
#   bash rosie/submit_extra.sh evolved 0            # 1 job
#   bash rosie/submit_extra.sh phases 0 1 2         # 3 jobs
#   bash rosie/submit_extra.sh crossplay 1 2 -- --every 2     # args after -- go to scripts.extra_eval
#   bash rosie/submit_extra.sh diagonal 0           # zombie phase p vs GA phase p, p = 1..30
# A training seed whose co-evolution run isn't finished yet is skipped with a message.
# A job that is already queued or running (same kind and seed) is not submitted again.
# Watch:  squeue -u $USER      tail -f runs/slurm/outbreak-<kind>-t<seed>_<jobid>.out
# Then:   python -m scripts.summarize_extra
set -euo pipefail
cd "$(dirname "$0")/.."
source rosie/_submit_once.sh
mkdir -p runs/slurm

KIND=${1:?usage: bash rosie/submit_extra.sh <evolved|phases|crossplay|diagonal> <training seed>... [-- extra args]}
shift
case "$KIND" in evolved|phases|crossplay|diagonal) ;; *) echo "unknown kind '$KIND'"; exit 1 ;; esac
SEEDS=(); EXTRA=()
while [ $# -gt 0 ]; do
    if [ "$1" = "--" ]; then shift; EXTRA=("$@"); break; fi
    SEEDS+=("$1"); shift
done
[ ${#SEEDS[@]} -eq 0 ] && { echo "usage: bash rosie/submit_extra.sh $KIND <training seed>... [-- extra args]"; exit 1; }

for t in "${SEEDS[@]}"; do
    run="runs/rosie_coevo_s${t}"
    if [ ! -f "$run/zombies_final.pt" ]; then
        echo "skip training seed $t: $run/zombies_final.pt not found (not trained yet?)"
        continue
    fi
    submit_once "outbreak-$KIND-t$t" rosie/extra_eval.sbatch "$KIND" "$t" ${EXTRA[@]+"${EXTRA[@]}"}
done
