"""Combine the follow-up evaluations and compare co-evolution vs base, across training seeds.

    python -m scripts.summarize_extra                 # after summarize_final (uses its results too)

Works with whatever exists so far; rerun as more training seeds finish. Writes results/summary/:
    evolved_table.csv     mean infection, training seed x model x evolved population
    evolved_stats.csv     Mann-Whitney U co-evolution vs base: own population, held-out populations
    matrix.csv/.png       every final model (rows) x every opponent, scripted + evolved (columns)
    seeds.csv             one row per (training seed, model): held-out mean infection, scripted / evolved
    seed_pairs.csv        every co-evolution seed vs every base seed (held-out scripted), U, p, effect
    phase_curves.csv/.png infection rate per phase, per opponent, mean over training seeds
    crossplay_t<t>.png    zombie phase x human phase heatmaps per training seed
    diagonal.csv/.png     zombie phase p vs GA phase p, p = 1..30, per training seed and model

Effect size r = rank-biserial correlation, 2U/(n1*n2) - 1: +1 = co-evolution always infects more.
Note: episodes from one trained model are not independent samples of "training method". With
3 training seeds per method the smallest possible two-sided p of a seed-level test is 0.1, so
report per-seed results (seeds.csv, seed_pairs.csv) alongside the pooled episode-level tests.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from outbreak.final_eval import collect
from outbreak.extra_eval import collect_evolved, collect_phases, collect_crossplay

A, B = "co-evolution", "base"
COLORS = {A: "#257de0", B: "#f47230"}           # fixed: co-evolution blue, base orange


def held_out(df):
    """Scripted opponents neither model trained on: every one but flee_straight (base's training
    opponent). Same 6 opponents for both models, so their means are comparable."""
    return df[df.opponent != "flee_straight"]


def mwu(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    if len(x) == 0 or len(y) == 0:
        return dict(U=np.nan, p=np.nan, r=np.nan, n_a=len(x), n_b=len(y))
    if np.all(x == x[0]) and np.all(y == y[0]) and x[0] == y[0]:
        u, p = len(x) * len(y) / 2, 1.0
    else:
        u, p = mannwhitneyu(x, y, alternative="two-sided")
    return dict(U=float(u), p=float(p), r=2 * float(u) / (len(x) * len(y)) - 1, n_a=len(x), n_b=len(y))


def ab_row(name, g, metric="infection_rate"):
    x, y = g.loc[g.model == A, metric], g.loc[g.model == B, metric]
    return {"group": name, f"mean_{A}": x.mean(), f"mean_{B}": y.mean(), **mwu(x, y),
            "training_seeds": ",".join(map(str, sorted(g.training_seed.unique())))}


def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919"})
    return plt


def heatmap(ax, mat, title, vmin=0, vmax=1):
    im = ax.imshow(mat.to_numpy(float), cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(mat.shape[1]), [str(c) for c in mat.columns], rotation=45, ha="right")
    ax.set_yticks(range(mat.shape[0]), [str(i) for i in mat.index])
    ax.set_title(title)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iat[i, j]
            if not np.isnan(v) and mat.size <= 150:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.6 * vmax else "#191919")
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-root", default="results/final_eval")
    ap.add_argument("--evolved-root", default="results/evolved_eval")
    ap.add_argument("--phase-root", default="results/phase_eval")
    ap.add_argument("--crossplay-root", default="results/crossplay")
    ap.add_argument("--diagonal-root", default="results/crossplay_diagonal")
    ap.add_argument("--out", default="results/summary")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt = plt_()
    pd.set_option("display.width", 200)

    scripted = collect(args.final_root)
    evolved = collect_evolved(args.evolved_root)
    phases = collect_phases(args.phase_root)
    cross = collect_crossplay(args.crossplay_root)
    diag = collect_crossplay(args.diagonal_root)
    print(f"found: final_eval {len(scripted)} episodes, evolved {len(evolved)}, "
          f"phases {len(phases)}, crossplay {len(cross)}, diagonal {len(diag)}")

    # ---- 1 + 2: evolved populations ----
    if len(evolved):
        evolved["held_out"] = evolved.population_seed != evolved.training_seed
        table = evolved.pivot_table(index=["training_seed", "opponent"], columns="model",
                                    values="infection_rate", aggfunc="mean")
        table.to_csv(out / "evolved_table.csv")
        print("\nfinal zombies vs evolved humans, mean infection rate:\n" + table.round(3).to_string())
        rows = [ab_row("own population (co-evolution trained on it)", evolved[~evolved.held_out]),
                ab_row("held-out populations (other training seeds)", evolved[evolved.held_out])]
        rows += [ab_row(f"training {t} {'own' if not h else 'held-out'}", g)
                 for (t, h), g in evolved.groupby(["training_seed", "held_out"])]
        st = pd.DataFrame(rows)
        st.to_csv(out / "evolved_stats.csv", index=False)
        print("\nMann-Whitney U, co-evolution vs base vs evolved humans:\n" + st.round(4).to_string(index=False))

    # ---- 3: model x opponent matrix ----
    both = pd.concat([d for d in (scripted, evolved) if len(d)], ignore_index=True) if len(scripted) or len(evolved) else pd.DataFrame()
    if len(both):
        both["row"] = both.model + " t" + both.training_seed.astype(str)
        mat = both.pivot_table(index="row", columns="opponent", values="infection_rate", aggfunc="mean")
        order = [c for c in ["flee_straight", "huddlers", "loners", "town_criers", "silent_watch",
                             "wanderers", "random_walk"] if c in mat.columns]
        mat = mat[order + sorted(c for c in mat.columns if c not in order)]
        mat = mat.sort_index(key=lambda s: s.str.startswith(B))      # co-evolution rows first
        mat.to_csv(out / "matrix.csv")
        print("\nfinal model x opponent, mean infection rate:\n" + mat.round(3).to_string())
        fig, ax = plt.subplots(figsize=(1.0 + 0.75 * mat.shape[1], 1.2 + 0.4 * mat.shape[0]))
        im = heatmap(ax, mat, "Final models vs every opponent (mean infection rate)")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(out / "matrix.png", dpi=150)
        plt.close(fig)

    # ---- comparing training seeds ----
    if len(scripted):
        held = held_out(scripted)
        seeds = held.groupby(["training_seed", "model"]).infection_rate.agg(["mean", "std", "count"])
        seeds.columns = ["scripted_held_out_mean", "scripted_held_out_std", "scripted_episodes"]
        if len(evolved):
            ev = evolved[evolved.held_out].groupby(["training_seed", "model"]).infection_rate.mean()
            seeds["evolved_held_out_mean"] = ev
        seeds.to_csv(out / "seeds.csv")
        print("\nper training seed (held-out opponents):\n" + seeds.round(3).to_string())

        pairs = []
        for ta in sorted(held[held.model == A].training_seed.unique()):
            for tb in sorted(held[held.model == B].training_seed.unique()):
                x = held[(held.model == A) & (held.training_seed == ta)].infection_rate
                y = held[(held.model == B) & (held.training_seed == tb)].infection_rate
                pairs.append({"coevo_seed": ta, "base_seed": tb, f"mean_{A}": x.mean(),
                              f"mean_{B}": y.mean(), **mwu(x, y)})
        pairs = pd.DataFrame(pairs)
        pairs.to_csv(out / "seed_pairs.csv", index=False)
        print("\nevery co-evolution seed vs every base seed (held-out scripted opponents):\n"
              + pairs.round(4).to_string(index=False))
        sm = seeds["scripted_held_out_mean"].unstack("model")
        if A in sm and B in sm and sm[A].notna().sum() >= 2 and sm[B].notna().sum() >= 2:
            r = mwu(sm[A].dropna(), sm[B].dropna())
            print(f"\nseed-level test (one value per trained model): U={r['U']:.1f} p={r['p']:.3f} "
                  f"r={r['r']:+.2f}  (n={r['n_a']} vs {r['n_b']}; with 3 vs 3 the smallest p is 0.1)")

    # ---- 4: per-phase transfer ----
    if len(phases):
        curves = phases.groupby(["model", "phase", "opponent"]).infection_rate.mean().unstack("opponent")
        curves.to_csv(out / "phase_curves.csv")
        opps = list(dict.fromkeys(phases.opponent))
        n = len(opps) + 1
        cols = 4
        fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(3.2 * cols, 2.4 * np.ceil(n / cols)),
                                 sharex=True, sharey=True, squeeze=False)
        panels = [(o, phases[phases.opponent == o]) for o in opps]
        panels.append(("held-out mean", held_out(phases)))
        for ax, (name, g) in zip(axes.flat, panels):
            for model in (A, B):
                gm = g[g.model == model]
                if gm.empty:
                    continue
                per_seed = gm.groupby(["training_seed", "phase"]).infection_rate.mean().unstack("training_seed")
                for s in per_seed:                       # thin line per training seed
                    ax.plot(per_seed.index, per_seed[s], color=COLORS[model], lw=0.8, alpha=0.35)
                ax.plot(per_seed.index, per_seed.mean(axis=1), color=COLORS[model], lw=2, label=model)
            ax.set_title(name)
            ax.grid(axis="y", color="#e5e5e5", lw=0.6)
            ax.set_ylim(0, 1)
        for ax in axes.flat[len(panels):]:
            ax.axis("off")
        for ax in axes[-1]:
            ax.set_xlabel("training phase")
        for ax in axes[:, 0]:
            ax.set_ylabel("infection rate")
        axes.flat[0].legend(frameon=False, loc="lower right")
        fig.suptitle("Phase checkpoints vs scripted opponents (thick = mean over training seeds)")
        fig.tight_layout()
        fig.savefig(out / "phase_curves.png", dpi=150)
        plt.close(fig)
        print(f"\nper-phase held-out infection (mean over seeds):\n"
              + held_out(phases).pivot_table(
                  index="phase", columns="model", values="infection_rate").round(3).T.to_string())

    # ---- diagonal: zombie phase p vs GA phase p ----
    if len(diag):
        d = diag.rename(columns={"zombie_phase": "phase"})
        d.pivot_table(index="phase", columns=["model", "training_seed"], values="infection_rate",
                      aggfunc="mean").to_csv(out / "diagonal.csv")
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for model in (A, B):
            gm = d[d.model == model]
            if gm.empty:
                continue
            per_seed = gm.groupby(["training_seed", "phase"]).infection_rate.mean().unstack("training_seed")
            for s in per_seed:
                ax.plot(per_seed.index, per_seed[s], color=COLORS[model], lw=0.8, alpha=0.35)
            ax.plot(per_seed.index, per_seed.mean(axis=1), color=COLORS[model], lw=2,
                    label=f"{model} zombies")
        ax.set(xlabel="phase p", ylabel="infection rate", ylim=(0, 1),
               title="Zombies of phase p vs GA humans of phase p")
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / "diagonal.png", dpi=150)
        plt.close(fig)
        print("\nzombie phase p vs GA phase p (mean over seeds):\n"
              + d.pivot_table(index="phase", columns="model", values="infection_rate").round(3).T.to_string())

    # ---- crossplay heatmaps ----
    for t, g in cross.groupby("training_seed") if len(cross) else []:
        labels = [m for m in (A, B) if m in set(g.model)]
        fig, axes = plt.subplots(1, len(labels), figsize=(5.5 * len(labels), 4.6), squeeze=False)
        for ax, m in zip(axes[0], labels):
            mat = g[g.model == m].pivot_table(index="zombie_phase", columns="human_phase",
                                              values="infection_rate", aggfunc="mean")
            im = heatmap(ax, mat, f"{m} zombies vs co-evolution humans (t{t})")
            ax.set_xlabel("human population phase")
            ax.set_ylabel("zombie checkpoint phase")
        fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="infection rate")
        fig.savefig(out / f"crossplay_t{t}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"\nwrote {out}/")


if __name__ == "__main__":
    main()
