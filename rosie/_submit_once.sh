#!/bin/bash
# Sourced by the submit_*.sh scripts. submit_once <job name> <sbatch script> [args...] submits the
# job under that name unless a job with the same name is already queued or running for this user.
# Every name carries the training seed (and model / kind), e.g. outbreak-phases-t1, so seeds 0, 1
# and 2 never block each other, but submitting the same seed's job twice (which would make two
# jobs write the same results folder) is refused.
# Logs: runs/slurm/<job name>_<job id>.out

submit_once() {
    local name=$1; shift
    local me=${USER:-$(id -un)}
    if squeue -u "$me" -h -o "%j" 2>/dev/null | grep -qx "$name"; then
        echo "skip $name: already queued or running (squeue -u $me); scancel it first to resubmit"
        return 0
    fi
    sbatch --job-name="$name" "$@"
}
