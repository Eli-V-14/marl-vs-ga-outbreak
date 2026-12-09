"""Evaluation: play zombie models against opponent suites, compare them statistically,
and build cross-play matrices."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from outbreak.env import OutbreakEnv, run_episode, GreedyHive
from outbreak.dqn import HiveDQN
from outbreak.humans import held_out_opponents, GenomeHumans

EVAL_SEED_BASE = 2_000_000_000 // 2    # disjoint from training and hall-of-fame seeds


def zombie_policy(spec, eps=0.05, device=None):
    """spec: path to a .pt checkpoint, or 'greedy' for the scripted hive. Returns a factory that
    makes a fresh policy(state, env) (fresh so scripted state doesn't leak between episodes)."""
    if spec == "greedy":
        return lambda: GreedyHive()
    agent = HiveDQN.load(spec, device=device)
    return lambda: agent.policy(eps)


def opponent_suite(n_humans, populations=()):
    """Held-out scripted/genome opponents, plus 'pop:<file>' entries for saved GA populations
    (e.g. a population evolved with a different seed, never trained against)."""
    suite = held_out_opponents(n_humans)
    rng = np.random.default_rng(0)
    for path in populations:
        pop = np.load(path)
        suite[f"pop:{Path(path).stem}"] = (
            lambda pop=pop: GenomeHumans(pop[rng.choice(len(pop), size=n_humans, replace=n_humans > len(pop))]))
    return suite


def evaluate_models(models, opponents, env_cfg, n_episodes, seed_base=EVAL_SEED_BASE, verbose=True):
    """models: label -> policy factory. opponents: name -> human controller factory.
    Every model plays every opponent on the same n_episodes seeds. Returns a tidy DataFrame."""
    env = OutbreakEnv(env_cfg)
    rows = []
    for label, make_policy in models.items():
        for opp, make_humans in opponents.items():
            for k in range(n_episodes):
                env.set_humans(make_humans())
                summ = run_episode(env, make_policy(), seed_base + k)
                rows.append({"model": label, "opponent": opp, **summ})
            if verbose:
                sub = [r["infection_rate"] for r in rows if r["model"] == label and r["opponent"] == opp]
                print(f"  {label:>12} vs {opp:<16} infection {np.mean(sub):.3f}", flush=True)
    return pd.DataFrame(rows)


def compare(df, a, b, metrics=("infection_rate", "steps", "flank_rate")):
    """Two-sided Mann-Whitney U, model a vs model b, per opponent and pooled over all opponents."""
    rows = []
    groups = [(opp, g) for opp, g in df.groupby("opponent")] + [("ALL", df)]
    for opp, g in groups:
        for m in metrics:
            x = g.loc[g.model == a, m].dropna().to_numpy()
            y = g.loc[g.model == b, m].dropna().to_numpy()
            if len(x) == 0 or len(y) == 0:
                continue
            if np.all(x == x[0]) and np.all(y == y[0]) and x[0] == y[0]:
                u, p = float(len(x) * len(y) / 2), 1.0
            else:
                u, p = mannwhitneyu(x, y, alternative="two-sided")
            rows.append({"opponent": opp, "metric": m, f"mean_{a}": x.mean(), f"mean_{b}": y.mean(),
                         "U": float(u), "p": float(p), "n_a": len(x), "n_b": len(y)})
    return pd.DataFrame(rows)


def crossplay(run_dir, env_cfg, n_episodes=4, eps=0.05, every=1):
    """Every saved zombie checkpoint vs every saved human population in a run's hall of fame.
    Returns a (zombie phase x human phase) DataFrame of mean infection rates."""
    hof = Path(run_dir) / "hof"
    zs = sorted(hof.glob("zombies_p*.pt"))[::every]
    hs = sorted(hof.glob("humans_p*.npy"))[::every]
    n = env_cfg.sim.n_humans
    env = OutbreakEnv(env_cfg)
    rng = np.random.default_rng(0)
    mat = pd.DataFrame(index=[int(p.stem[-3:]) for p in zs], columns=[int(p.stem[-3:]) for p in hs], dtype=float)
    mat.index.name, mat.columns.name = "zombie_phase", "human_phase"
    for zp in zs:
        policy = HiveDQN.load(zp).policy(eps)
        for hp in hs:
            pop = np.load(hp)
            rates = []
            for k in range(n_episodes):
                env.set_humans(GenomeHumans(pop[rng.choice(len(pop), size=n, replace=n > len(pop))]))
                rates.append(run_episode(env, policy, EVAL_SEED_BASE + k)["infection_rate"])
            mat.loc[int(zp.stem[-3:]), int(hp.stem[-3:])] = np.mean(rates)
    return mat
