"""Final-model evaluation and per-phase videos for the trained ROSIE runs.

Layout of the results (one folder per training seed, model and evaluation seed):

    results/final_eval/
        training_<t>/
            co-evolution/evaluation_<e>/{episodes.csv, summary.csv, meta.json}
            base/evaluation_<e>/{episodes.csv, summary.csv, meta.json}

    results/videos/
        training_<t>/
            co-evolution/{phase_01.mp4 ... phase_30.mp4, phase_XX.npz, index.csv}
            base/{...}

A training seed t maps to the run folders written by rosie/train.sbatch:
    co-evolution -> runs/rosie_coevo_s<t>/        base -> runs/rosie_baseline_s<t>/

An evaluation seed e fixes everything random in an evaluation: the maps and spawns
(episode seeds), and the hive's eps-greedy draws. The co-evolution and base models get the same
maps and the same opponents for a given e, so their results can be compared episode by episode.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import platform
import subprocess
import time
import zlib
import numpy as np
import pandas as pd

from outbreak.config import load_config, build
from outbreak.dqn import HiveDQN
from outbreak.env import OutbreakEnv, run_episode
from outbreak.humans import held_out_opponents
from outbreak.replay import EpisodeRecorder

# model key -> (folder name in results, run folder prefix under runs/)
MODELS = {
    "coevo": ("co-evolution", "rosie_coevo"),
    "baseline": ("base", "rosie_baseline"),
}
MODEL_ALIASES = {"coevo": "coevo", "co-evolution": "coevo", "baseline": "baseline", "base": "baseline"}

# Held-out human strategies. flee_straight is what the base model trained against, so it is
# kept (proposal baseline opponent) but flagged in the outputs; the others neither model trained on.
EVAL_OPPONENTS = ["flee_straight", "huddlers", "loners", "town_criers", "silent_watch",
                  "wanderers", "random_walk"]
TRAINED_AGAINST = {"baseline": {"flee_straight"}, "coevo": set()}

FINAL_EVAL_SEED_BASE = 3_000_000_000   # disjoint from training, hall-of-fame and progress seeds
VIDEO_SEED_BASE = 3_500_000_000
SEEDS_PER_EVAL = 100_000               # episode seeds of eval seed e: base + e*100k + k

METRICS = ["infection_rate", "steps", "time_to_full", "infections", "assists", "flanks",
           "flank_rate", "zombie_spread", "shouts"]


def model_key(name):
    try:
        return MODEL_ALIASES[name]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; use one of {sorted(MODEL_ALIASES)}") from None


@dataclass
class RunPaths:
    train_seed: int
    model: str              # "coevo" | "baseline"
    run_dir: Path

    @property
    def label(self):
        return MODELS[self.model][0]

    @property
    def config(self):
        return self.run_dir / "config.yaml"

    @property
    def final(self):
        return self.run_dir / "zombies_final.pt"

    def phase_checkpoints(self):
        """hof/zombies_pXXX.pt sorted by phase (index 0 = first phase)."""
        return sorted((self.run_dir / "hof").glob("zombies_p*.pt"))

    def check(self, need_phases=False):
        missing = [p for p in (self.config, self.final) if not p.exists()]
        if need_phases and not self.phase_checkpoints():
            missing.append(self.run_dir / "hof" / "zombies_p*.pt")
        if missing:
            raise FileNotFoundError(
                f"training seed {self.train_seed} {self.label}: missing "
                + ", ".join(str(m) for m in missing) + " (has this run finished training?)")
        return self


def run_paths(train_seed, model, runs_root="runs", run_dir=None):
    model = model_key(model)
    run_dir = Path(run_dir) if run_dir else Path(runs_root) / f"{MODELS[model][1]}_s{train_seed}"
    return RunPaths(int(train_seed), model, run_dir)


def eval_dir(out_root, train_seed, model, eval_seed):
    return Path(out_root) / f"training_{train_seed}" / MODELS[model_key(model)][0] / f"evaluation_{eval_seed}"


def video_dir(out_root, train_seed, model):
    return Path(out_root) / f"training_{train_seed}" / MODELS[model_key(model)][0]


def _sha256(path, n=16):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:                      # noqa: BLE001 - provenance only, never fatal
        return None


def _env_for(paths):
    env_cfg, _, _ = build(load_config(paths.config))
    return env_cfg


# ---------- evaluation ----------

def evaluate_final(paths, eval_seed, n_episodes, out_root, opponents=EVAL_OPPONENTS, eps=0.05,
                   device=None, force=False, verbose=True):
    """Play the run's final model against every opponent for n_episodes on eval seed e.
    Writes episodes.csv, summary.csv and meta.json into its evaluation_<e> folder.
    Skips (and returns None) if that folder already has a summary.csv, unless force."""
    paths.check()
    out = eval_dir(out_root, paths.train_seed, paths.model, eval_seed)
    if (out / "summary.csv").exists() and not force:
        if verbose:
            print(f"  skip {out} (already done; --force to redo)", flush=True)
        return None

    env_cfg = _env_for(paths)
    agent = HiveDQN.load(paths.final, device=device)
    suite = held_out_opponents(env_cfg.sim.n_humans)
    unknown = [o for o in opponents if o not in suite]
    if unknown:
        raise ValueError(f"unknown opponents {unknown}; choose from {sorted(suite)}")
    env = OutbreakEnv(env_cfg)

    t0 = time.time()
    rows = []
    for opp in opponents:
        for k in range(n_episodes):
            seed = FINAL_EVAL_SEED_BASE + eval_seed * SEEDS_PER_EVAL + k   # same maps for every opponent
            env.set_humans(suite[opp]())
            # eps-greedy draws depend only on (eval seed, opponent, episode): identical for both models
            policy = agent.policy(eps, seed=[eval_seed, zlib.crc32(opp.encode()), k])
            summ = run_episode(env, policy, seed)
            rows.append({"training_seed": paths.train_seed, "model": paths.label,
                         "evaluation_seed": eval_seed, "opponent": opp,
                         "trained_against": opp in TRAINED_AGAINST[paths.model],
                         "episode": k, "map_seed": seed,
                         **{m: summ[m] for m in METRICS}})
        if verbose:
            r = [x["infection_rate"] for x in rows if x["opponent"] == opp]
            print(f"  t{paths.train_seed} {paths.label:>12} e{eval_seed} vs {opp:<14} "
                  f"infection {np.mean(r):.3f}  ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    summary = summarize(df)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "episodes.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    meta = {
        "training_seed": paths.train_seed, "model": paths.label, "evaluation_seed": eval_seed,
        "checkpoint": str(paths.final).replace("\\", "/"), "checkpoint_sha256": _sha256(paths.final),
        "checkpoint_decisions": int(agent.decisions), "run_config": str(paths.config).replace("\\", "/"),
        "episodes_per_opponent": n_episodes, "opponents": list(opponents),
        "trained_against": sorted(TRAINED_AGAINST[paths.model]),
        "eps": eps, "map_seeds": [FINAL_EVAL_SEED_BASE + eval_seed * SEEDS_PER_EVAL,
                                  FINAL_EVAL_SEED_BASE + eval_seed * SEEDS_PER_EVAL + n_episodes - 1],
        "env": env_cfg.to_dict(), "git_commit": _git_commit(), "host": platform.node(),
        "device": str(agent.device), "seconds": round(time.time() - t0, 1),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return df


def summarize(df):
    """Per opponent (plus an ALL row) mean / std / median of the main metrics."""
    def block(g, name):
        row = {"opponent": name, "episodes": len(g),
               "trained_against": bool(g["trained_against"].any())}
        for m in ("infection_rate", "steps", "time_to_full", "flank_rate", "zombie_spread"):
            v = g[m].astype(float)
            row[f"{m}_mean"] = v.mean()          # NaN-skipping: time_to_full is NaN if not everyone fell
            row[f"{m}_std"] = v.std()
            row[f"{m}_median"] = v.median()
        row["full_infection_frac"] = float(g["time_to_full"].notna().mean())
        return row
    rows = [block(g, opp) for opp, g in df.groupby("opponent", sort=False)]
    rows.append(block(df, "ALL"))
    return pd.DataFrame(rows)


# ---------- videos ----------

def _frames(ep, label):
    """Yield (H, W, 3) uint8 frames of a recorded episode, drawn with the normal Renderer."""
    import os
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")      # no sound card on compute nodes
    from outbreak.render import Renderer      # first: it silences pygame's start-up banner
    import pygame
    renderer = Renderer(ep.frame(0))
    try:
        for t in range(len(ep)):
            renderer.draw(ep.frame(t), label)
            yield pygame.surfarray.array3d(renderer.screen).swapaxes(0, 1)
    finally:
        renderer.close()


def write_video(ep, path, label, fps=30, hold_last=1.0):
    """Encode a recorded episode to mp4 (H.264). The last frame is held for hold_last seconds."""
    import imageio.v2 as imageio
    path = Path(path)
    tmp = path.with_suffix(".part.mp4")
    writer = imageio.get_writer(tmp, fps=fps, codec="libx264", quality=7,
                                macro_block_size=8, pixelformat="yuv420p")
    frame = None
    try:
        for frame in _frames(ep, label):
            writer.append_data(frame)
        for _ in range(int(fps * hold_last)):
            writer.append_data(frame)
    finally:
        writer.close()
    tmp.replace(path)                       # only a finished video gets the real name
    return path


def make_phase_videos(paths, out_root, opponent="silent_watch", video_seed=0, phases=None,
                      eps=0.05, fps=30, device=None, force=False, verbose=True, human_run_dir=None):
    """One video per saved phase checkpoint, all on the same map, so the 30 videos of a run (and
    the runs of every training seed) can be compared side by side.
    opponent: a scripted strategy (the same one in every video), or "ga": zombie phase p plays the
    GA population saved at phase p (hof/humans_pXXX.npy of human_run_dir, default the run itself),
    i.e. both sides as they were at that point of co-evolution.
    Writes phase_NN.mp4 (NN = 1-based phase), the replay phase_NN.npz, and index.csv."""
    from outbreak.coevo import record_episode
    from outbreak.replay import load_episode
    from outbreak.humans import GenomeHumans

    paths.check(need_phases=True)
    ckpts = paths.phase_checkpoints()
    n_phases = len(ckpts)
    chosen = range(n_phases) if phases is None else [p for p in phases if 0 <= p < n_phases]
    env_cfg = _env_for(paths)
    n_h = env_cfg.sim.n_humans
    ga = opponent == "ga"
    if ga:
        hpops = sorted((Path(human_run_dir or paths.run_dir) / "hof").glob("humans_p*.npy"))
        if not hpops:
            raise FileNotFoundError(f"no {Path(human_run_dir or paths.run_dir) / 'hof'}/humans_p*.npy "
                                    "(GA videos need a co-evolution run)")
        chosen = [p for p in chosen if p < len(hpops)]
    else:
        suite = held_out_opponents(n_h)
        if opponent not in suite:
            raise ValueError(f"unknown opponent {opponent!r}; choose from {sorted(suite) + ['ga']}")
    env = OutbreakEnv(env_cfg)
    out = video_dir(out_root, paths.train_seed, paths.model)
    out.mkdir(parents=True, exist_ok=True)
    map_seed = VIDEO_SEED_BASE + video_seed
    index_path = out / "index.csv"
    index = pd.read_csv(index_path) if index_path.exists() else pd.DataFrame()

    rows = []
    for p in chosen:
        ck = ckpts[p]
        name = f"phase_{p + 1:02d}"
        mp4, npz = out / f"{name}.mp4", out / f"{name}.npz"
        if mp4.exists() and not force:
            if verbose:
                print(f"  skip {mp4} (exists)", flush=True)
            continue
        t0 = time.time()
        agent = HiveDQN.load(ck, device=device)
        if ga:
            pop = np.load(hpops[p])
            # 20 of the population's 40 individuals; the draw depends only on (video seed, phase)
            idx = np.random.default_rng([video_seed, p]).choice(len(pop), size=n_h, replace=n_h > len(pop))
            opp_name = f"ga_p{p + 1:02d}"
            env.set_humans(GenomeHumans(pop[idx], name=opp_name))
            vs = f"GA humans phase {p + 1}"
        else:
            opp_name = opponent
            env.set_humans(suite[opponent]())
            vs = opponent
        summ = record_episode(env, agent.policy(eps, seed=[video_seed, p]), map_seed, npz,
                              {"training_seed": paths.train_seed, "model": paths.label,
                               "phase": p + 1, "checkpoint": ck.name, "opponent": opp_name})
        label = (f"training {paths.train_seed} | {paths.label} | {'zombies ' if ga else ''}"
                 f"phase {p + 1}/{n_phases} | vs {vs}")      # scripted label unchanged from seed 0's videos
        write_video(load_episode(npz), mp4, label, fps=fps)
        rows.append({"phase": p + 1, "video": mp4.name, "replay": npz.name, "checkpoint": ck.name,
                     "opponent": opp_name, "humans": hpops[p].name if ga else opponent, "map_seed": map_seed,
                     **{m: summ[m] for m in ("infection_rate", "steps", "time_to_full", "flank_rate")}})
        if verbose:
            print(f"  {mp4}  infection {summ['infection_rate']:.2f}  steps {summ['steps']}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    if rows:
        new = pd.DataFrame(rows)
        if len(index):
            index = index[~index["phase"].isin(new["phase"])]
        index = pd.concat([index, new]).sort_values("phase")
        index.to_csv(index_path, index=False)
    return index


# ---------- combining everything that exists ----------

def collect(out_root):
    """All episodes.csv under out_root as one DataFrame (empty if none yet)."""
    files = sorted(Path(out_root).glob("training_*/*/evaluation_*/episodes.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
