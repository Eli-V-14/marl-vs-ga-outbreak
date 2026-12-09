#!/bin/bash
# Submit the phase-video jobs: 2 per training seed (co-evolution + base), 30 videos each.
#   bash rosie/submit_videos.sh 0          # training seed 0 -> 2 jobs, 60 videos
#   bash rosie/submit_videos.sh 1 2        # training seeds 1 and 2 -> 4 jobs, 120 videos
#   bash rosie/submit_videos.sh 0 -- --opponent town_criers    # args after -- go to scripts.make_videos
#   bash rosie/submit_videos.sh 0 -- --opponent ga    # zombie phase p vs GA phase p -> results/videos_ga/
#        (both models play the co-evolution run's GA populations; base is the control)
# Use the same --opponent / --video-seed for every training seed so all 180 videos are comparable.
# A job that is already queued or running (same seed, model and opponent) is not submitted again.
# Watch:   squeue -u $USER      tail -f runs/slurm/outbreak-videos-<opponent>-t<seed>-<model>_<jobid>.out
set -euo pipefail
cd "$(dirname "$0")/.."
source rosie/_submit_once.sh
mkdir -p runs/slurm

SEEDS=(); EXTRA=()
while [ $# -gt 0 ]; do
    if [ "$1" = "--" ]; then shift; EXTRA=("$@"); break; fi
    SEEDS+=("$1"); shift
done
[ ${#SEEDS[@]} -eq 0 ] && { echo "usage: bash rosie/submit_videos.sh <training seed>... [-- extra args]"; exit 1; }
OPP=silent_watch                          # default of scripts.make_videos; part of the job name
for ((i = 0; i < ${#EXTRA[@]}; i++)); do
    if [ "${EXTRA[$i]}" = "--opponent" ] && [ $((i + 1)) -lt ${#EXTRA[@]} ]; then OPP=${EXTRA[$((i + 1))]}; fi
done

for t in "${SEEDS[@]}"; do
    for pair in "coevo:rosie_coevo" "baseline:rosie_baseline"; do
        model=${pair%%:*}; run="runs/${pair#*:}_s${t}"
        if ! ls "$run"/hof/zombies_p*.pt >/dev/null 2>&1; then
            echo "skip training seed $t $model: no $run/hof/zombies_p*.pt (not trained yet?)"
            continue
        fi
        submit_once "outbreak-videos-$OPP-t$t-$model" rosie/videos.sbatch "$t" "$model" ${EXTRA[@]+"${EXTRA[@]}"}
    done
done
