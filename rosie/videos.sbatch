#!/bin/bash
# Render the 30 phase videos of ONE trained run (one per hof/zombies_pXXX.pt checkpoint).
# One job per (training seed, model): 3 training seeds x 2 models = 6 jobs, 180 videos in total.
# Submit from the repo root, or use rosie/submit_videos.sh:
#   sbatch rosie/videos.sbatch 0 coevo
#   sbatch rosie/videos.sbatch 0 baseline --opponent town_criers   (extra args go to scripts.make_videos)
# Args: <training seed> <coevo|baseline> [extra args]
# Writes results/videos/training_<t>/<co-evolution|base>/phase_01.mp4 ... phase_30.mp4 (+ .npz, index.csv)
# Finished videos are skipped, so resubmitting a cut-off job only renders what's missing.
# The network runs on CPU (scripts.make_videos --device cpu default): some DGX nodes' GPUs fail on
# first use (dh-dgx1-1, dh-dgx1-2), and the simulation, not the network, is the slow part anyway.
#SBATCH --job-name=outbreak-videos
#SBATCH --partition=dgx
#SBATCH --exclude=dh-dgx1-2
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=16G
#SBATCH --time=0-06:00:00
#SBATCH --output=runs/slurm/%x_%j.out

set -eo pipefail
TRAIN_SEED=${1:?usage: sbatch rosie/videos.sbatch <training seed> <coevo|baseline> [args]}
MODEL=${2:?usage: sbatch rosie/videos.sbatch <training seed> <coevo|baseline> [args]}
shift 2

VENV=${OUTBREAK_VENV:-.venv}
if [ -f "$VENV/bin/activate" ]; then
    source "$VENV/bin/activate"
else
    echo "WARNING: no virtualenv at '$VENV' (set OUTBREAK_VENV); using $(command -v python)"
fi
export OMP_NUM_THREADS=${SLURM_CPUS_PER_GPU:-8}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export PYTHONUNBUFFERED=1
export SDL_VIDEODRIVER=dummy          # no display on the compute node: pygame draws off-screen
export SDL_AUDIODRIVER=dummy          # no sound card either (otherwise ALSA/pulse warnings flood the log)
export PYGAME_HIDE_SUPPORT_PROMPT=1

echo "host $(hostname)  job ${SLURM_JOB_ID:-local}  training seed $TRAIN_SEED  model $MODEL  started $(date)"
python -c "import pygame, imageio_ffmpeg; print('pygame', pygame.version.ver, 'ffmpeg', imageio_ffmpeg.get_ffmpeg_exe())"

python -m scripts.make_videos --train-seed "$TRAIN_SEED" --model "$MODEL" "$@"
echo "finished $(date)"
