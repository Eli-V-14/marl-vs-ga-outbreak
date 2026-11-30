"""Evaluate zombie models against held-out human strategies and test the difference.

    python -m scripts.evaluate --model coevo=runs/coevo_s0/zombies_final.pt \
        --model baseline=runs/baseline_s0/zombies_final.pt --episodes 30 --out runs/eval

    # also against a GA population that neither model trained against (e.g. another seed's run):
    python -m scripts.evaluate ... --population runs/coevo_s1/humans_final.npy

The env settings come from --config (default: the first model's run config.yaml) so every model
is judged under identical rules. 'greedy' is accepted as a model (scripted fog-of-war hive).
Writes episodes.csv (one row per episode) and stats.csv (Mann-Whitney U, first two models).
"""
import argparse
from pathlib import Path

from outbreak.config import load_config, build
from outbreak.evaluate import zombie_policy, opponent_suite, evaluate_models, compare


def run_config_for(model_path):
    p = Path(model_path)
    for d in (p.parent, p.parent.parent):
        if (d / "config.yaml").exists():
            return d / "config.yaml"
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", required=True, help="label=path.pt or label=greedy")
    p.add_argument("--population", action="append", default=[], help="saved GA population .npy")
    p.add_argument("--config", default=None)
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--out", default="runs/eval")
    args = p.parse_args()

    models = dict(m.split("=", 1) for m in args.model)
    cfg_path = args.config or run_config_for(next(iter(models.values())))
    env_cfg, _, _ = build(load_config(cfg_path))

    policies = {label: zombie_policy(spec, args.eps) for label, spec in models.items()}
    suite = opponent_suite(env_cfg.sim.n_humans, args.population)
    df = evaluate_models(policies, suite, env_cfg, args.episodes)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "episodes.csv", index=False)
    print(df.groupby(["model", "opponent"])[["infection_rate", "time_to_full", "flank_rate"]].mean().round(3))
    labels = list(models)
    if len(labels) >= 2:
        stats = compare(df, labels[0], labels[1])
        stats.to_csv(out / "stats.csv", index=False)
        print(stats.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
