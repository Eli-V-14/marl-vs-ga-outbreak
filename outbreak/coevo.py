"""Training loop: alternating zombie (DQN) and human (GA) phases, with a hall of fame.

    phase p:
      1. zombie phase: humans frozen (genomes sampled from the current GA population, or scripted
         flee humans in baseline mode); the hive trains for N decisions. From phase 1 on, the
         replay buffer is shrunk and exploration partially reset (the opponent changed).
         -> the frozen hive is saved.
      2. human phase (coevo only): zombies frozen (greedy, eps = eval_eps); the GA runs M generations.
         -> the frozen population is saved.
      3. hall of fame: the current hive vs saved human populations (all, or the last `hof_window`
         plus phase 0). A matrix that doesn't keep improving down the diagonal means cycling.
      4. progress check: the current hive vs a fixed set of opponents on fixed seeds, so the
         numbers are comparable phase to phase ("watch it grow"). Nothing learns here.
      5. stats and figures are rewritten, so a run can be inspected (or killed) at any phase.

Outputs under out_dir:
    config.yaml, scalars.csv, tb/              config and logs (TensorBoard if installed)
    hof/zombies_pXXX.pt, hof/humans_pXXX.npy    every frozen model / population
    zombies_latest.pt, humans_latest.npy        newest of each (usable if the job is cut off)
    zombies_final.pt, humans_final.npy          written when all phases finish
    stats/phase_summary.csv                     one row per phase: training, GA and progress numbers
    stats/progress.csv                          per phase x fixed opponent: infection, time, flanks
    stats/episodes.csv, stats/ga.csv            per-episode zombie training stats, per-gen GA stats
    stats/hof_matrix.csv                        zombie phase x human phase infection rates
    figures/*.png                               redrawn after every phase
    reels/phaseXXX.npz                          one recorded match per phase (evolution reel)
"""
from pathlib import Path
import itertools
import shutil
import time
import numpy as np
import pandas as pd

from outbreak.config import build, save_config
from outbreak.env import OutbreakEnv, run_episode
from outbreak.dqn import HiveDQN
from outbreak.ga import GeneticAlgorithm, evaluate
from outbreak.humans import GenomeHumans, ScriptedHumans, decode, held_out_opponents
from outbreak.logger import Logger
from outbreak.replay import EpisodeRecorder

TRAIN_SEED_BASE = 0
HOF_SEED_BASE = 900_000_000           # never overlaps training seeds
PROGRESS_SEED_BASE = 1_500_000_000    # fixed maps for the per-phase progress check


def population_controller(pop, n, rng, comm=True):
    idx = rng.choice(len(pop), size=n, replace=n > len(pop))
    return GenomeHumans(pop[idx], comm=comm)


def record_episode(env, zombie_policy, seed, path, meta):
    state = env.reset(seed)
    rec = EpisodeRecorder(env.world, meta=meta)
    env.recorder = rec
    try:
        while True:
            state, _, term, trunc, _ = env.step(zombie_policy(state, env))
            if term or trunc:
                break
    finally:
        env.recorder = None
    rec.save(path)
    return env.episode_summary()


def _redraw_figures(out, verbose):
    """Plotting must never kill a long training run."""
    try:
        from scripts.plots import make_figures
        make_figures(out)
    except Exception as e:                       # noqa: BLE001
        if verbose:
            print(f"  (figures skipped: {e})", flush=True)


def run(cfg, out_dir, verbose=True):
    out = Path(out_dir)
    stats = out / "stats"
    stats.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")
    env_cfg, dqn_cfg, ga_cfg = build(cfg)
    sched = cfg["schedule"]
    coevo = cfg["mode"] == "coevo"
    seed = int(cfg["seed"])
    rng = np.random.default_rng(seed)              # training draws only
    n_h = env_cfg.sim.n_humans

    env = OutbreakEnv(env_cfg)
    agent = HiveDQN(env.board_shape, n_h + env_cfg.sim.n_zombies, dqn_cfg, cfg.get("device"), seed)
    ga = GeneticAlgorithm(ga_cfg, seed=seed) if coevo else None
    log = Logger(out)
    train_seeds = itertools.count(TRAIN_SEED_BASE + seed * 10_000_000)
    hof_humans = []      # list of (phase, population or None for scripted)
    hof_rows, ep_rows, ga_rows, prog_rows, phase_rows = [], [], [], [], []
    held_out = held_out_opponents(n_h)
    progress_opps = [o for o in sched.get("progress_opponents", []) if o in held_out]
    t_start = time.time()

    def humans_now(r=rng):
        if coevo:
            return population_controller(ga.population, n_h, r, env_cfg.human_comm)
        return ScriptedHumans()

    for phase in range(sched["phases"]):
        t0 = time.time()
        # evaluation-only draws get their own RNG, so eval settings never change training
        eval_rng = np.random.default_rng([seed, phase, 7])

        # ---- 1. zombie phase (humans frozen) ----
        if phase > 0:
            agent.start_phase()
        eps = agent.train(env, sched["zombie_decisions"], train_seeds, humans_now, log)
        for e in eps:
            e["phase"] = phase
        ep_rows += eps
        agent.save(out / "hof" / f"zombies_p{phase:03d}.pt", extra={"phase": phase})
        shutil.copyfile(out / "hof" / f"zombies_p{phase:03d}.pt", out / "zombies_latest.pt")
        z_rate = np.mean([e["infection_rate"] for e in eps]) if eps else np.nan
        log.scalar("phase/zombie_train_infection_rate", z_rate, phase)

        # ---- 2. human phase (zombies frozen) ----
        policy = agent.policy(sched["eval_eps"], seed=[seed, phase, 11])   # own RNG: see HiveDQN.policy
        if coevo:
            for _ in range(sched["ga_generations"]):
                fit, _ = evaluate(ga, env, policy, train_seeds, comm=env_cfg.human_comm)
                genes = decode(ga.population).items()
                row = {"phase": phase, "generation": ga.generation, "fit_mean": fit.mean(),
                       "fit_max": fit.max(), "fit_min": fit.min(),
                       **{f"gene_{k}": float(v.mean()) for k, v in genes}}
                ga_rows.append(row)
                log.scalar("ga/fitness_mean", fit.mean(), ga.generation)
                log.scalar("ga/fitness_max", fit.max(), ga.generation)
                ga.next_generation(fit)
            np.save(out / "hof" / f"humans_p{phase:03d}.npy", ga.population)
            np.save(out / "humans_latest.npy", ga.population)
            hof_humans.append((phase, ga.population.copy()))
        else:
            hof_humans = [(0, None)]   # baseline: single fixed opponent

        # ---- 3. hall of fame: current hive vs saved human populations ----
        W = int(sched.get("hof_window", 0))
        matchups = hof_humans if W <= 0 else (hof_humans[:1] + hof_humans[1:][-W:])
        for hp, pop in matchups:
            rates = []
            for k in range(sched["hof_episodes"]):
                env.set_humans(ScriptedHumans() if pop is None
                               else population_controller(pop, n_h, np.random.default_rng([hp, k]),
                                                          env_cfg.human_comm))
                rates.append(run_episode(env, policy, HOF_SEED_BASE + k)["infection_rate"])
            hof_rows.append({"zombie_phase": phase, "human_phase": hp, "infection_rate": np.mean(rates)})
            log.scalar(f"hof/vs_phase{hp:03d}", np.mean(rates), phase)

        # ---- 4. progress check: fixed opponents, fixed maps ----
        opp_makers = {o: held_out[o] for o in progress_opps}
        if coevo:
            opp_makers["current_ga"] = lambda: humans_now(eval_rng)
        for opp, make in opp_makers.items():
            summ = []
            for k in range(int(sched.get("progress_episodes", 0))):
                env.set_humans(make())
                summ.append(run_episode(env, policy, PROGRESS_SEED_BASE + k))
            if summ:
                row = {"phase": phase, "opponent": opp}
                for m in ("infection_rate", "steps", "time_to_full", "flank_rate", "zombie_spread"):
                    v = np.array([s[m] for s in summ], dtype=float)
                    row[m] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan   # time_to_full can be all NaN
                prog_rows.append(row)
                log.scalar(f"progress/{opp}_infection_rate", row["infection_rate"], phase)

        if sched.get("reel", True):
            env.set_humans(humans_now(eval_rng))
            record_episode(env, policy, HOF_SEED_BASE + phase, out / "reels" / f"phase{phase:03d}.npz",
                           {"phase": phase, "mode": cfg["mode"], "name": cfg["name"]})

        # ---- 5. stats: rewritten every phase so the run can be watched while it trains ----
        phase_ep = eps
        prog_now = [r for r in prog_rows if r["phase"] == phase]
        summary = {
            "phase": phase, "decisions": agent.decisions, "updates": agent.updates,
            "minutes_phase": (time.time() - t0) / 60, "minutes_total": (time.time() - t_start) / 60,
            "epsilon_end": agent.epsilon(),
            "train_loss": agent.last_train.get("loss", np.nan),
            "train_q_mean": agent.last_train.get("q_mean", np.nan),
            "train_episodes": len(phase_ep),
            "train_infection_rate": z_rate,
            "train_return": np.mean([e["return"] for e in phase_ep]) if phase_ep else np.nan,
            "hof_vs_latest": hof_rows[-1]["infection_rate"],
            "hof_vs_first": [r for r in hof_rows if r["zombie_phase"] == phase][0]["infection_rate"],
            "progress_mean_infection": np.mean([r["infection_rate"] for r in prog_now]) if prog_now else np.nan,
        }
        if coevo:
            g = [r for r in ga_rows if r["phase"] == phase]
            summary.update(ga_fit_mean=g[-1]["fit_mean"], ga_fit_max=g[-1]["fit_max"],
                           ga_generation=ga.generation)
        phase_rows.append(summary)

        pd.DataFrame(phase_rows).to_csv(stats / "phase_summary.csv", index=False)
        pd.DataFrame(ep_rows).to_csv(stats / "episodes.csv", index=False)
        pd.DataFrame(hof_rows).to_csv(stats / "hof_matrix.csv", index=False)
        if prog_rows:
            pd.DataFrame(prog_rows).to_csv(stats / "progress.csv", index=False)
        if ga_rows:
            pd.DataFrame(ga_rows).to_csv(stats / "ga.csv", index=False)
        log.flush()
        if sched.get("figures", True):
            _redraw_figures(out, verbose)
        if verbose:
            msg = (f"[{cfg['name']}] phase {phase + 1}/{sched['phases']}  "
                   f"train infect {z_rate:.2f}  vs latest humans {summary['hof_vs_latest']:.2f}  "
                   f"progress {summary['progress_mean_infection']:.2f}  "
                   f"eps {agent.epsilon():.2f}  loss {summary['train_loss']:.4f}  "
                   f"{summary['minutes_phase']:.1f} min (total {summary['minutes_total']:.0f})")
            if coevo:
                msg += f"  GA fit {summary['ga_fit_mean']:.2f}/{summary['ga_fit_max']:.2f}"
            print(msg, flush=True)

    agent.save(out / "zombies_final.pt", extra={"phase": sched["phases"] - 1})
    if coevo:
        np.save(out / "humans_final.npy", ga.population)
    log.close()
    return agent, ga
