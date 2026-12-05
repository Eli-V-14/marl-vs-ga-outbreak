"""Figures for a run (plus optional comparison runs). Saves PNGs into <run>/figures/.

    python -m scripts.plots runs/coevo_s0 --compare runs/baseline_s0

    ga_fitness.png        GA fitness (mean, min-max band) per generation
    genes.png             population-mean value of each gene across generations
    zombie_training.png   per-episode infection rate during zombie training (smoothed)
    hof_matrix.png        hall-of-fame matrix (zombie phase x human phase); crossplay.png if present
    heatmap_*.png         where zombies / humans spent time across the recorded reels
    phase_summary.png     per-phase training / hall-of-fame / progress / GA numbers
    progress.png          infection rate per fixed opponent, per phase (is the hive improving?)

Training (outbreak/coevo.py) calls make_figures() after every phase, so figures/ fills in live.
Stats are read from <run>/stats/ (or the run folder itself, for runs made before stats/ existed).
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from outbreak.replay import load_episode


def _stat(run, name):
    """Path of a stats CSV: <run>/stats/<name> if present, else <run>/<name> (older runs)."""
    p = Path(run) / "stats" / name
    return p if p.exists() else Path(run) / name


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ga_plots(run, fig_dir):
    f = _stat(run, "ga.csv")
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
        f = _stat(run, "episodes.csv")
        if f.exists():
            ep = pd.read_csv(f)
            ax.plot(ep.decision, ep.infection_rate.rolling(window, min_periods=1).mean(), label=run.name)
    ax.set(xlabel="hive decisions", ylabel="infection rate (training opponents)", title="Zombie training")
    ax.legend()
    _save(fig, fig_dir / "zombie_training.png")


def matrix_plots(run, fig_dir):
    for name in ("hof_matrix", "crossplay"):
        f = _stat(run, f"{name}.csv")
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


def progress_plots(run, fig_dir):
    f = _stat(run, "phase_summary.csv")
    if f.exists():
        ps = pd.read_csv(f)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for col, label in [("train_infection_rate", "training episodes (with exploration)"),
                           ("hof_vs_latest", "vs newest humans (hall of fame)"),
                           ("hof_vs_first", "vs phase-0 humans (hall of fame)"),
                           ("progress_mean_infection", "fixed opponents (progress check)"),
                           ("ga_fit_mean", "GA fitness mean (humans' survival)")]:
            if col in ps and ps[col].notna().any():
                ax.plot(ps.phase, ps[col], marker="o", ms=3, label=label)
        ax.set(xlabel="phase", ylabel="rate", ylim=(-0.02, 1.02), title="Per-phase summary")
        ax.legend(fontsize=8)
        _save(fig, fig_dir / "phase_summary.png")
    f = _stat(run, "progress.csv")
    if f.exists():
        pr = pd.read_csv(f)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for opp, g in pr.groupby("opponent"):
            ax.plot(g.phase, g.infection_rate, marker="o", ms=3, label=opp)
        ax.set(xlabel="phase", ylabel="infection rate", ylim=(-0.02, 1.02),
               title="Hive vs fixed opponents (same maps every phase)")
        ax.legend(fontsize=8)
        _save(fig, fig_dir / "progress.png")


def make_figures(run, compare=()):
    run = Path(run)
    fig_dir = run / "figures"
    fig_dir.mkdir(exist_ok=True)
    ga_plots(run, fig_dir)
    training_plot([run] + [Path(c) for c in compare], fig_dir)
    matrix_plots(run, fig_dir)
    progress_plots(run, fig_dir)
    heatmaps(run, fig_dir)
    return fig_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--compare", action="append", default=[])
    args = p.parse_args()
    print(f"figures -> {make_figures(args.run, args.compare)}")


if __name__ == "__main__":
    main()
