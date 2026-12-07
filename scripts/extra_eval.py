"""Follow-up evaluations of one training seed (both models). See outbreak/extra_eval.py.

    python -m scripts.extra_eval evolved   --train-seed 0     # final zombies vs evolved humans
    python -m scripts.extra_eval phases    --train-seed 0     # phases 1-30 vs the 7 scripted opponents
    python -m scripts.extra_eval crossplay --train-seed 0     # zombie phase x human phase, both models
    python -m scripts.extra_eval diagonal  --train-seed 0     # zombie phase p vs human phase p, p = 1..30

Outputs go to results/evolved_eval, results/phase_eval and results/crossplay. A rerun skips
what is already done: 'evolved' adds the populations of new training seeds (ga_t1, ga_t2) once
runs/rosie_coevo_s1, _s2 have humans_final.npy. Then: python -m scripts.summarize_extra
"""
import argparse

from outbreak.final_eval import run_paths, EVAL_OPPONENTS
from outbreak.extra_eval import default_workers, evaluate_evolved, evaluate_phases, crossplay_full


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["evolved", "phases", "crossplay", "diagonal"])
    p.add_argument("--train-seed", type=int, required=True)
    p.add_argument("--models", nargs="+", default=["coevo", "baseline"], help="evolved / phases only")
    p.add_argument("--episodes", type=int, default=None,
                   help="per opponent (default: evolved 30 per eval seed, phases 20, crossplay 10 per "
                        "cell, diagonal 20 per phase)")
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[3, 4, 5], help="evolved only")
    p.add_argument("--eval-seed", type=int, default=3, help="phases / crossplay")
    p.add_argument("--opponents", nargs="+", default=EVAL_OPPONENTS, help="phases only")
    p.add_argument("--phases", type=int, nargs="+", default=None, help="phases only, 1-based")
    p.add_argument("--every", type=int, default=3, help="crossplay: every k-th phase (+ the last)")
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--out-root", default=None)
    p.add_argument("--workers", type=int, default=default_workers())
    p.add_argument("--device", default="cpu")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    print(f"{a.kind}: training seed {a.train_seed}, {a.workers} workers", flush=True)

    if a.kind == "crossplay":
        crossplay_full(a.train_seed, a.runs_root, a.out_root or "results/crossplay", a.every,
                       a.episodes or 10, a.eval_seed, a.eps, a.device, a.force, a.workers)
        print("done", flush=True)
        return
    if a.kind == "diagonal":
        crossplay_full(a.train_seed, a.runs_root, a.out_root or "results/crossplay_diagonal", 1,
                       a.episodes or 20, a.eval_seed, a.eps, a.device, a.force, a.workers, diagonal=True)
        print("done", flush=True)
        return

    for model in a.models:
        paths = run_paths(a.train_seed, model, a.runs_root)
        try:
            paths.check(need_phases=a.kind == "phases")
        except FileNotFoundError as err:
            print(f"skip: {err}", flush=True)
            continue
        if a.kind == "evolved":
            evaluate_evolved(paths, a.eval_seeds, a.episodes or 30, a.out_root or "results/evolved_eval",
                             a.runs_root, None, a.eps, a.device, a.force, a.workers)
        else:
            phases = None if a.phases is None else [x - 1 for x in a.phases]
            evaluate_phases(paths, a.out_root or "results/phase_eval", a.eval_seed, a.episodes or 20,
                            a.opponents, phases, a.eps, a.device, a.force, a.workers)
    print("done", flush=True)


if __name__ == "__main__":
    main()
