"""Evaluate the final (phase 30) model of one trained run on one or more evaluation seeds.

    python -m scripts.eval_final --train-seed 0 --model coevo
    python -m scripts.eval_final --train-seed 0 --model baseline --eval-seeds 3 4 5 --episodes 30

Writes results/final_eval/training_<t>/<co-evolution|base>/evaluation_<e>/
    episodes.csv   one row per episode (opponent, map seed, infection rate, steps, flanks, ...)
    summary.csv    per opponent + ALL: mean / std / median
    meta.json      checkpoint path + hash, settings, git commit, host, run time

An evaluation seed that already has a summary.csv is skipped (rerun with --force), so a job that
was cut off can simply be submitted again.
"""
import argparse

from outbreak.final_eval import run_paths, evaluate_final, EVAL_OPPONENTS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-seed", type=int, required=True)
    p.add_argument("--model", required=True, help="coevo (co-evolution) or baseline (base)")
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[3, 4, 5])
    p.add_argument("--episodes", type=int, default=30, help="episodes per opponent per evaluation seed")
    p.add_argument("--opponents", nargs="+", default=EVAL_OPPONENTS)
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--run-dir", default=None, help="override the run folder (default runs/rosie_<model>_s<t>)")
    p.add_argument("--out-root", default="results/final_eval")
    p.add_argument("--device", default="cpu",
                   help="the network is tiny and the simulation dominates, so CPU is as fast and "
                        "avoids nodes with broken GPUs (e.g. dh-dgx1-1, dh-dgx1-2)")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    paths = run_paths(args.train_seed, args.model, args.runs_root, args.run_dir).check()
    print(f"evaluating {paths.final}  ->  {args.out_root}/training_{paths.train_seed}/{paths.label}/", flush=True)
    for e in args.eval_seeds:
        evaluate_final(paths, e, args.episodes, args.out_root, args.opponents, args.eps,
                       args.device, args.force)
    print("done", flush=True)


if __name__ == "__main__":
    main()
