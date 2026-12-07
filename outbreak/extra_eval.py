"""Follow-up evaluations on top of final_eval (the team's list):

  evolved    final zombies vs GA-evolved human populations: humans_final.npy of every finished
             co-evolution run. For training seed t, population ga_t<t> is the one the
             co-evolution hive trained against (the base model is the control); populations of
             the other training seeds are held-out for both models.
  phases     every hall-of-fame checkpoint (phase 1..30) vs all 7 scripted opponents: does what
             the hive learns during training transfer to opponents it never trained against?
  crossplay  zombie checkpoints of BOTH models vs the co-evolution run's hall-of-fame human
             populations, zombie phase x human phase, for one training seed.
  diagonal   the matched phases only: zombie phase p vs human phase p for p = 1..30, both models.

The model x opponent matrix over every final model (scripted and evolved opponents) is built from
these results by scripts/summarize_extra.py and needs no extra simulation.

Layout:
  results/evolved_eval/training_<t>/<co-evolution|base>/evaluation_<e>/{episodes.csv, summary.csv, meta.json}
  results/phase_eval/training_<t>/<co-evolution|base>/{phase_NN.csv, phases.csv, summary.csv}
  results/crossplay/training_<t>/{episodes.csv, matrix_co-evolution.csv, matrix_base.csv}
  results/crossplay_diagonal/training_<t>/{episodes.csv, diagonal.csv}

Everything can be resumed: a rerun skips what already exists, so 'evolved' picks up the
populations of training seeds 1 and 2 by itself once those runs finish.
Episodes run in parallel worker processes (workers = the CPUs the job was given).
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import multiprocessing as mp
import os
import platform
import time
import zlib
import numpy as np
import pandas as pd

from outbreak.config import load_config, build
from outbreak.dqn import HiveDQN
from outbreak.env import OutbreakEnv, run_episode
from outbreak.humans import held_out_opponents, GenomeHumans
from outbreak.final_eval import (MODELS, METRICS, EVAL_OPPONENTS, TRAINED_AGAINST, SEEDS_PER_EVAL,
                                 run_paths, eval_dir, summarize, _sha256, _git_commit)

# map seeds, disjoint from training, final_eval (3.0e9) and videos (3.5e9)
EVOLVED_SEED_BASE = 3_200_000_000
PHASE_SEED_BASE = 3_300_000_000
CROSSPLAY_SEED_BASE = 3_400_000_000
CHUNK = 5                               # episodes per work item handed to a worker


def default_workers():
    """CPUs this process may use (on SLURM: the CPUs given to the job)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:              # Windows / macOS
        return os.cpu_count() or 1


# ---------- opponents ----------

def scripted(name):
    return {"kind": "scripted", "name": name}


def population(name, path):
    return {"kind": "population", "name": name, "path": str(path)}


def discover_populations(runs_root="runs"):
    """'ga_t<j>' -> (j, path) for every finished co-evolution run's humans_final.npy."""
    found = []
    for f in Path(runs_root).glob("rosie_coevo_s*/humans_final.npy"):
        try:
            found.append((int(f.parent.name.rsplit("_s", 1)[1]), f))
        except ValueError:
            continue
    return {f"ga_t{j}": (j, f) for j, f in sorted(found)}


# ---------- worker side ----------

_CACHE = {}


def _cached(key, make):
    if key not in _CACHE:
        _CACHE[key] = make()
    return _CACHE[key]


def _init_worker():
    import torch
    torch.set_num_threads(1)            # one core per worker; the parallelism is across workers


def _humans(spec, n_humans, rng_seed):
    if spec["kind"] == "scripted":
        return held_out_opponents(n_humans)[spec["name"]]()
    pop = _cached(("pop", spec["path"]), lambda: np.load(spec["path"]))
    # which individuals play depends only on (eval seed, opponent, episode): same for both models
    idx = np.random.default_rng(rng_seed).choice(len(pop), size=n_humans, replace=n_humans > len(pop))
    return GenomeHumans(pop[idx], name=spec["name"])


def play_block(task):
    """One checkpoint vs one opponent for a list of episodes. Returns one row dict per episode."""
    env_cfg = _cached(("cfg", task["config"]), lambda: build(load_config(task["config"]))[0])
    env = _cached(("env", task["config"]), lambda: OutbreakEnv(env_cfg))
    agent = _cached(("agent", task["checkpoint"], task["device"]),
                    lambda: HiveDQN.load(task["checkpoint"], device=task["device"]))
    opp = task["opponent"]
    key = zlib.crc32(opp["name"].encode())
    rows = []
    for k in task["episodes"]:
        seed = task["seed_base"] + k
        env.set_humans(_humans(opp, env_cfg.sim.n_humans, [task["eval_seed"], key, k]))
        policy = agent.policy(task["eps"], seed=[task["eval_seed"], key, k])
        summ = run_episode(env, policy, seed)
        rows.append({**task["tags"], "opponent": opp["name"], "episode": k, "map_seed": seed,
                     **{m: summ[m] for m in METRICS}})
    return rows


def run_blocks(tasks, workers=1):
    """Yield (task, rows) as work items finish, in parallel worker processes if workers > 1."""
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            yield t, play_block(t)
        return
    # workers inherit the environment: keep BLAS/OpenMP to one thread each
    saved = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    os.environ.update({v: "1" for v in saved})
    try:
        with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker) as ex:
            futures = {ex.submit(play_block, t): t for t in tasks}
            for f in as_completed(futures):
                yield futures[f], f.result()
    finally:
        for v, old in saved.items():
            if old is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = old


def _chunks(n_episodes, size=CHUNK):
    return [list(range(i, min(i + size, n_episodes))) for i in range(0, n_episodes, size)]


def _task(checkpoint, config, opponent, eval_seed, seed_base, episodes, tags, eps, device):
    return {"checkpoint": str(checkpoint), "config": str(config), "opponent": opponent,
            "eval_seed": eval_seed, "seed_base": seed_base, "episodes": episodes, "tags": tags,
            "eps": eps, "device": device}


# ---------- 1 + 2: final zombies vs evolved human populations ----------

def evaluate_evolved(paths, eval_seeds, n_episodes, out_root="results/evolved_eval", runs_root="runs",
                     populations=None, eps=0.05, device="cpu", force=False, workers=1, verbose=True):
    """Final model of one run vs every evolved population (default: all humans_final.npy found).
    Writes evaluation_<e>/{episodes,summary}.csv + meta.json per eval seed. Populations already in
    an episodes.csv are skipped, so a rerun only adds new ones (e.g. ga_t1, ga_t2 later)."""
    paths.check()
    pops = discover_populations(runs_root) if populations is None else populations
    if not pops:
        raise FileNotFoundError(f"no {runs_root}/rosie_coevo_s*/humans_final.npy found")

    old, tasks = {}, []
    for e in eval_seeds:
        out = eval_dir(out_root, paths.train_seed, paths.model, e)
        prev = pd.read_csv(out / "episodes.csv") if (out / "episodes.csv").exists() and not force else pd.DataFrame()
        old[e] = prev
        have = set(prev["opponent"]) if len(prev) else set()
        for name, (j, path) in pops.items():
            if name in have:
                continue
            tags = {"training_seed": paths.train_seed, "model": paths.label, "evaluation_seed": e,
                    "population_seed": j, "trained_against": paths.model == "coevo" and j == paths.train_seed}
            for block in _chunks(n_episodes):
                tasks.append(_task(paths.final, paths.config, population(name, path), e,
                                   EVOLVED_SEED_BASE + e * SEEDS_PER_EVAL, block, tags, eps, device))
    if not tasks:
        if verbose:
            print(f"  t{paths.train_seed} {paths.label}: every population already done (--force to redo)", flush=True)
        return None

    t0 = time.time()
    new = defaultdict(list)
    for i, (task, rows) in enumerate(run_blocks(tasks, workers), 1):
        new[task["eval_seed"]].extend(rows)
        if verbose and (i % 10 == 0 or i == len(tasks)):
            print(f"  t{paths.train_seed} {paths.label}: {i}/{len(tasks)} blocks ({time.time() - t0:.0f}s)", flush=True)

    for e, rows in new.items():
        out = eval_dir(out_root, paths.train_seed, paths.model, e)
        out.mkdir(parents=True, exist_ok=True)
        df = pd.concat([old[e], pd.DataFrame(rows)], ignore_index=True).sort_values(["opponent", "episode"])
        df.to_csv(out / "episodes.csv", index=False)
        summarize(df).to_csv(out / "summary.csv", index=False)
        meta = {"training_seed": paths.train_seed, "model": paths.label, "evaluation_seed": e,
                "checkpoint": str(paths.final).replace("\\", "/"), "checkpoint_sha256": _sha256(paths.final),
                "populations": {n: str(p).replace("\\", "/") for n, (_, p) in pops.items()},
                "population_sha256": {n: _sha256(p) for n, (_, p) in pops.items()},
                "episodes_per_population": n_episodes, "eps": eps,
                "map_seed_base": EVOLVED_SEED_BASE + e * SEEDS_PER_EVAL,
                "git_commit": _git_commit(), "host": platform.node(), "workers": workers,
                "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        if verbose:
            for opp, g in df.groupby("opponent"):
                print(f"  t{paths.train_seed} {paths.label:>12} e{e} vs {opp:<8} infection "
                      f"{g.infection_rate.mean():.3f}", flush=True)
    return new


# ---------- 4: every phase checkpoint vs the 7 scripted opponents ----------

def phase_dir(out_root, train_seed, model):
    return Path(out_root) / f"training_{train_seed}" / MODELS[model][0]


def evaluate_phases(paths, out_root="results/phase_eval", eval_seed=3, n_episodes=20,
                    opponents=EVAL_OPPONENTS, phases=None, eps=0.05, device="cpu", force=False,
                    workers=1, verbose=True):
    """Every hof/zombies_pXXX.pt of one run vs every scripted opponent, all on the same maps.
    Writes phase_NN.csv per finished phase (a cut-off job keeps its finished phases), then
    phases.csv (all episodes) and summary.csv (mean infection rate, phase x opponent)."""
    paths.check(need_phases=True)
    ckpts = paths.phase_checkpoints()
    out = phase_dir(out_root, paths.train_seed, paths.model)
    out.mkdir(parents=True, exist_ok=True)
    chosen = range(len(ckpts)) if phases is None else [p for p in phases if 0 <= p < len(ckpts)]
    unknown = set(opponents) - set(held_out_opponents(1))
    if unknown:
        raise ValueError(f"unknown opponents {sorted(unknown)}")

    tasks = []
    for p in chosen:
        if (out / f"phase_{p + 1:02d}.csv").exists() and not force:
            continue
        for opp in opponents:
            tags = {"training_seed": paths.train_seed, "model": paths.label, "phase": p + 1,
                    "checkpoint": ckpts[p].name, "evaluation_seed": eval_seed,
                    "trained_against": opp in TRAINED_AGAINST[paths.model]}
            for block in _chunks(n_episodes):
                tasks.append(_task(ckpts[p], paths.config, scripted(opp), eval_seed,
                                   PHASE_SEED_BASE + eval_seed * SEEDS_PER_EVAL, block, tags, eps, device))

    t0 = time.time()
    left = Counter(t["tags"]["phase"] for t in tasks)
    buf = defaultdict(list)
    for task, rows in run_blocks(tasks, workers):
        ph = task["tags"]["phase"]
        buf[ph].extend(rows)
        left[ph] -= 1
        if left[ph] == 0:
            df = pd.DataFrame(buf.pop(ph)).sort_values(["opponent", "episode"])
            df.to_csv(out / f"phase_{ph:02d}.csv", index=False)
            if verbose:
                held = df[~df.trained_against.astype(bool)]
                print(f"  t{paths.train_seed} {paths.label:>12} phase {ph:2d}: infection "
                      f"{held.infection_rate.mean():.3f} held-out ({time.time() - t0:.0f}s)", flush=True)
    if not tasks and verbose:
        print(f"  t{paths.train_seed} {paths.label}: every phase already done (--force to redo)", flush=True)

    files = sorted(out.glob("phase_[0-9][0-9].csv"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(out / "phases.csv", index=False)
    phase_summary(df).to_csv(out / "summary.csv")
    return df


def phase_summary(df):
    """phase x opponent mean infection rate, plus held_out (opponents not trained against) and all."""
    s = df.pivot_table(index="phase", columns="opponent", values="infection_rate", aggfunc="mean")
    s["held_out"] = df[~df.trained_against.astype(bool)].groupby("phase").infection_rate.mean()
    s["all"] = df.groupby("phase").infection_rate.mean()
    return s


# ---------- 3: crossplay, zombie phase x human phase, both models ----------

def _pick(n, every):
    return sorted(set(range(0, n, every)) | {n - 1})        # always include the last phase


def crossplay_full(train_seed, runs_root="runs", out_root="results/crossplay", every=3, n_episodes=10,
                   eval_seed=3, eps=0.05, device="cpu", force=False, workers=1, verbose=True,
                   diagonal=False):
    """Zombie checkpoints of both models (every k-th phase + the last) vs the co-evolution run's
    hall-of-fame human populations (same phases), all under the co-evolution run's env settings.
    diagonal=True plays only matched phases instead: zombie phase p vs human phase p, p = 1..30
    (every is ignored). humans_p was evolved against zombies_p, so each cell is a population
    against the exact zombies it adapted to.
    Writes episodes.csv (saved as it goes, so a rerun only plays missing cells) and one
    zombie_phase x human_phase matrix of mean infection rate per model."""
    coevo = run_paths(train_seed, "coevo", runs_root).check(need_phases=True)
    humans = sorted((coevo.run_dir / "hof").glob("humans_p*.npy"))
    if not humans:
        raise FileNotFoundError(f"no {coevo.run_dir}/hof/humans_p*.npy")
    models = [coevo]
    base = run_paths(train_seed, "baseline", runs_root)
    if base.final.exists() and base.phase_checkpoints():
        models.append(base)
    elif verbose:
        print(f"  note: {base.run_dir} not finished; co-evolution zombies only", flush=True)

    out = Path(out_root) / f"training_{train_seed}"
    out.mkdir(parents=True, exist_ok=True)
    ep_path = out / "episodes.csv"
    prev = pd.read_csv(ep_path) if ep_path.exists() and not force else pd.DataFrame()
    done = set(zip(prev.model, prev.zombie_phase, prev.human_phase)) if len(prev) else set()

    tasks = []
    for m in models:
        zck = m.phase_checkpoints()
        if diagonal:
            cells = [(i, i) for i in range(min(len(zck), len(humans)))]
        else:
            cells = [(zi, hi) for zi in _pick(len(zck), every) for hi in _pick(len(humans), every)]
        for zi, hi in cells:
            if (m.label, zi + 1, hi + 1) in done:
                continue
            tags = {"training_seed": train_seed, "model": m.label, "zombie_phase": zi + 1,
                    "human_phase": hi + 1, "evaluation_seed": eval_seed}
            for block in _chunks(n_episodes):
                tasks.append(_task(zck[zi], coevo.config, population(f"humans_p{hi:03d}", humans[hi]),
                                   eval_seed, CROSSPLAY_SEED_BASE + eval_seed * SEEDS_PER_EVAL,
                                   block, tags, eps, device))

    t0 = time.time()
    rows, frames = [], [prev]
    for i, (task, r) in enumerate(run_blocks(tasks, workers), 1):
        rows.extend(r)
        if i % 50 == 0 or i == len(tasks):                  # checkpoint progress to disk
            frames.append(pd.DataFrame(rows))
            rows = []
            pd.concat(frames, ignore_index=True).to_csv(ep_path, index=False)
            if verbose:
                print(f"  t{train_seed} crossplay: {i}/{len(tasks)} blocks ({time.time() - t0:.0f}s)", flush=True)
    if not tasks and verbose:
        print(f"  t{train_seed} crossplay: every cell already done (--force to redo)", flush=True)

    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        return None
    if diagonal:
        table = df.pivot_table(index="zombie_phase", columns="model", values="infection_rate", aggfunc="mean")
        table.index.name = "phase"
        table.to_csv(out / "diagonal.csv")
        if verbose:
            print("\nzombies phase p vs co-evolution humans phase p, mean infection rate:")
            print(table.round(3).to_string(), flush=True)
        return df
    for label, g in df.groupby("model"):
        mat = g.pivot_table(index="zombie_phase", columns="human_phase", values="infection_rate", aggfunc="mean")
        mat.to_csv(out / f"matrix_{label}.csv")
        if verbose:
            print(f"\n{label} zombies (rows) vs co-evolution humans (columns), mean infection rate:")
            print(mat.round(2).to_string(), flush=True)
    return df


# ---------- combining ----------

def collect_evolved(out_root="results/evolved_eval"):
    files = sorted(Path(out_root).glob("training_*/*/evaluation_*/episodes.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def collect_phases(out_root="results/phase_eval"):
    files = sorted(Path(out_root).glob("training_*/*/phase_[0-9][0-9].csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def collect_crossplay(out_root="results/crossplay"):
    """Also used for the diagonal runs (out_root results/crossplay_diagonal)."""
    files = sorted(Path(out_root).glob("training_*/episodes.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
