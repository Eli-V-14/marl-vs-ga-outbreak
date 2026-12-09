"""Render one video per training phase (30 per run) for the evolution reel.

    python -m scripts.make_videos --train-seed 0 --model coevo
    python -m scripts.make_videos --train-seed 0 --model baseline --phases 1 15 30
    python -m scripts.make_videos --train-seed 0 --model coevo --opponent ga    # z phase p vs GA phase p

--opponent ga shows co-evolution as it happened: in video p the zombies of phase p play the GA
population saved at phase p (evolved against those zombies). Written to results/videos_ga/.

Every video of every run uses the same map (--video-seed) and the same opponent (--opponent), so
phase 5 of training seed 0 co-evolution can be put next to phase 5 of training seed 2 base, etc.

Writes results/videos/training_<t>/<co-evolution|base>/
    phase_01.mp4 ... phase_30.mp4   (phase 30 = hof/zombies_p029.pt = zombies_final.pt)
    phase_NN.npz                    the recorded match (python -m scripts.replay <file> to watch it)
    index.csv                       phase -> checkpoint, infection rate, steps
Existing videos are skipped (rerun with --force).
"""
import argparse

from outbreak.final_eval import run_paths, make_phase_videos


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-seed", type=int, required=True)
    p.add_argument("--model", required=True, help="coevo (co-evolution) or baseline (base)")
    p.add_argument("--phases", type=int, nargs="+", default=None,
                   help="1-based phases to render (default: all)")
    p.add_argument("--opponent", default="silent_watch",
                   help="held-out human strategy used in every video (neither model trained on it), "
                        "or 'ga': zombie phase p vs the co-evolution GA population of phase p")
    p.add_argument("--video-seed", type=int, default=0, help="picks the map used for every video")
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--out-root", default=None, help="default results/videos (results/videos_ga for --opponent ga)")
    p.add_argument("--device", default="cpu", help="CPU avoids nodes with broken GPUs")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    paths = run_paths(args.train_seed, args.model, args.runs_root, args.run_dir).check(need_phases=True)
    phases = None if args.phases is None else [x - 1 for x in args.phases]
    ga = args.opponent == "ga"
    out_root = args.out_root or ("results/videos_ga" if ga else "results/videos")
    # GA humans always come from the co-evolution run of the same training seed (base zombies get
    # the same populations, as a control: they never met GA humans in training)
    human_run = run_paths(args.train_seed, "coevo", args.runs_root).run_dir if ga else None
    print(f"videos for {paths.run_dir}  ->  {out_root}/training_{paths.train_seed}/{paths.label}/", flush=True)
    make_phase_videos(paths, out_root, args.opponent, args.video_seed, phases, args.eps,
                      args.fps, args.device, args.force, human_run_dir=human_run)
    print("done", flush=True)


if __name__ == "__main__":
    main()
