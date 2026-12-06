"""Combine every finished final-model evaluation and compare co-evolution vs base.

    python -m scripts.summarize_final                     # uses results/final_eval
    python -m scripts.summarize_final --root results/final_eval

Works with whatever exists so far (e.g. only training seed 0), and can be rerun as seeds finish.
Writes into the root folder:
    all_episodes.csv     every episode of every training seed / model / evaluation seed
    table.csv            mean infection rate per training seed x model x opponent
    stats.csv            two-sided Mann-Whitney U, co-evolution vs base, per opponent and pooled
                         ("ALL held-out" leaves out flee_straight, which the base model trained on)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from outbreak.final_eval import collect

A, B = "co-evolution", "base"


def mwu(x, y):
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan
    if np.all(x == x[0]) and np.all(y == y[0]) and x[0] == y[0]:
        return float(len(x) * len(y) / 2), 1.0
    u, p = mannwhitneyu(x, y, alternative="two-sided")
    return float(u), float(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/final_eval")
    args = ap.parse_args()
    root = Path(args.root)

    df = collect(root)
    if df.empty:
        raise SystemExit(f"no episodes.csv found under {root}")
    df.to_csv(root / "all_episodes.csv", index=False)

    done = df.groupby(["training_seed", "model"])["evaluation_seed"].unique()
    print("finished evaluations:")
    for (t, m), es in done.items():
        print(f"  training {t}  {m:<12}  evaluation seeds {sorted(es)}")

    table = df.pivot_table(index=["training_seed", "opponent"], columns="model",
                           values="infection_rate", aggfunc="mean")
    table.to_csv(root / "table.csv")
    print("\nmean infection rate (training seed x opponent):")
    print(table.round(3).to_string())

    groups = [(opp, g) for opp, g in df.groupby("opponent")]
    groups += [("ALL held-out", df[df["opponent"] != "flee_straight"]), ("ALL", df)]
    rows = []
    for opp, g in groups:
        for metric in ("infection_rate", "steps", "flank_rate"):
            x = g.loc[g.model == A, metric].dropna().to_numpy(float)
            y = g.loc[g.model == B, metric].dropna().to_numpy(float)
            u, p = mwu(x, y)
            rows.append({"opponent": opp, "metric": metric, f"mean_{A}": x.mean() if len(x) else np.nan,
                         f"mean_{B}": y.mean() if len(y) else np.nan, "U": u, "p": p,
                         f"n_{A}": len(x), f"n_{B}": len(y),
                         "training_seeds": ",".join(map(str, sorted(g.training_seed.unique())))})
    stats = pd.DataFrame(rows)
    stats.to_csv(root / "stats.csv", index=False)
    print("\nMann-Whitney U, co-evolution vs base (episodes pooled over training and evaluation seeds):")
    print(stats[stats.metric == "infection_rate"].drop(columns="metric").round(4).to_string(index=False))
    print(f"\nwrote {root / 'all_episodes.csv'}, {root / 'table.csv'}, {root / 'stats.csv'}")


if __name__ == "__main__":
    main()
