"""Figures for a run (plus optional comparison runs). Saves PNGs into <run>/figures/.

    python -m scripts.plots runs/coevo_s0 --compare runs/baseline_s0

    ga_fitness.png        GA fitness (mean, min-max band) per generation
    genes.png             population-mean value of each gene across generations
    zombie_training.png   per-episode infection rate during zombie training (smoothed)
    hof_matrix.png        hall-of-fame matrix (zombie phase x human phase); crossplay.png if present
    heatmap_*.png         where zombies / humans spent time across the recorded reels
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from outbreak.replay import load_episode


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ga_plots(run, fig_dir):
    f = run / "ga.csv"
    if not f.exists():
        return
    ga = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ga.generation, ga.fit_mean, label="mean")
    ax.fill_between(ga.generation, ga.fit_min, ga.fit_max, alpha=0.2, label="min-max")
    ax.set(xlabel="generation", ylabel="fitness (fraction of episode survived)", title="Human GA fitness")
    ax.legend()
    _save(fig, fig_dir / "ga_fitness.png")

    genes = [c for c in ga.columns if c.startswith("gene_")]
    cols = 4
    rows = int(np.ceil(len(genes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2.4 * rows), squeeze=False)
    for ax, g in zip(axes.flat, genes):
        ax.plot(ga.generation, ga[g])
        ax.set_title(g[5:], fontsize=9)
    for ax in list(axes.flat)[len(genes):]:
        ax.axis("off")
    _save(fig, fig_dir / "genes.png")


def training_plot(runs, fig_dir, window=20):
    fig, ax = plt.subplots(figsize=(7, 4))
    for run in runs:
        f = run / "episodes.csv"
        if f.exists():
            ep = pd.read_csv(f)
            ax.plot(ep.decision, ep.infection_rate.rolling(window, min_periods=1).mean(), label=run.name)
    ax.set(xlabel="hive decisions", ylabel="infection rate (training opponents)", title="Zombie training")
    ax.legend()
    _save(fig, fig_dir / "zombie_training.png")


def matrix_plots(run, fig_dir):
    for name in ("hof_matrix", "crossplay"):
        f = run / f"{name}.csv"
        if not f.exists():
            continue
        if name == "hof_matrix":
            m = pd.read_csv(f).pivot(index="zombie_phase", columns="human_phase", values="infection_rate")
        else:
            m = pd.read_csv(f, index_col=0)
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(m.to_numpy(float), vmin=0, vmax=1, cmap="magma")
        ax.set_xticks(range(m.shape[1]), m.columns, fontsize=7)
        ax.set_yticks(range(m.shape[0]), m.index, fontsize=7)
        ax.set(xlabel="human phase", ylabel="zombie phase", title=f"{name}: infection rate")
        fig.colorbar(im, ax=ax)
        _save(fig, fig_dir / f"{name}.png")


def heatmaps(run, fig_dir):
    reels = sorted((run / "reels").glob("*.npz"))
    if not reels:
        return
    for who in ("zombies", "humans"):
        acc = None
        for r in reels:
            ep = load_episode(r)
            H, W = ep.grid.shape
            xy = ep.pos[ep.is_zombie if who == "zombies" else ~ep.is_zombie]
            h, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=(H, W), range=((0, H), (0, W)))
            acc = h if acc is None else acc + h
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.imshow(np.log1p(acc), cmap="inferno")
        ax.set_title(f"{who} occupancy (log), all reels (maps differ per reel)")
        ax.axis("off")
        _save(fig, fig_dir / f"heatmap_{who}.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--compare", action="append", default=[])
    args = p.parse_args()
    run = Path(args.run)
    fig_dir = run / "figures"
    fig_dir.mkdir(exist_ok=True)
    ga_plots(run, fig_dir)
    training_plot([run] + [Path(c) for c in args.compare], fig_dir)
    matrix_plots(run, fig_dir)
    heatmaps(run, fig_dir)
    print(f"figures -> {fig_dir}")


if __name__ == "__main__":
    main()
