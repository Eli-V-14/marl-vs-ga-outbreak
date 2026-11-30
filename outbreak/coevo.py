"""Training loop: alternating zombie (DQN) and human (GA) phases, with a hall of fame.

    phase p:
      1. zombie phase: humans frozen (genomes sampled from the current GA population, or scripted
         flee humans in baseline mode); the hive trains for N decisions. From phase 1 on, the
         replay buffer is shrunk and exploration partially reset (the opponent changed).
      2. human phase (coevo only): zombies frozen (greedy, eps = eval_eps); the GA runs M generations.
      3. hall of fame: save both sides; play the current hive against every saved human population
         so far. A matrix that doesn't keep improving down the diagonal means cycling.

Outputs under out_dir:
    config.yaml, scalars.csv, tb/             config and logs
    hof/zombies_pXXX.pt, hof/humans_pXXX.npy   hall of fame
    hof_matrix.csv                             zombie phase x human phase infection rates
    episodes.csv, ga.csv                       per-episode zombie training stats, per-gen GA stats
    reels/phaseXXX.npz                         one recorded match per phase (evolution reel)
"""
from pathlib import Path
import itertools
import time
import numpy as np
import pandas as pd

from outbreak.config import build, save_config
from outbreak.env import OutbreakEnv, run_episode
from outbreak.dqn import HiveDQN
from outbreak.ga import GeneticAlgorithm, evaluate
from outbreak.humans import GenomeHumans, ScriptedHumans, decode
from outbreak.logger import Logger
from outbreak.replay import EpisodeRecorder

TRAIN_SEED_BASE = 0
HOF_SEED_BASE = 900_000_000       # never overlaps training seeds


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


def run(cfg, out_dir, verbose=True):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")
    env_cfg, dqn_cfg, ga_cfg = build(cfg)
    sched = cfg["schedule"]
    coevo = cfg["mode"] == "coevo"
    seed = int(cfg["seed"])
    rng = np.random.default_rng(seed)
    n_h = env_cfg.sim.n_humans

    env = OutbreakEnv(env_cfg)
    agent = HiveDQN(env.board_shape, n_h + env_cfg.sim.n_zombies, dqn_cfg, cfg.get("device"), seed)
    ga = GeneticAlgorithm(ga_cfg, seed=seed) if coevo else None
    log = Logger(out)
    train_seeds = itertools.count(TRAIN_SEED_BASE + seed * 10_000_000)
    hof_humans = []      # list of (phase, population or None for scripted)
    hof_rows, ep_rows, ga_rows = [], [], []

    def humans_now():
        if coevo:
            return population_controller(ga.population, n_h, rng, env_cfg.human_comm)
        return ScriptedHumans()

    for phase in range(sched["phases"]):
        t0 = time.time()
        # ---- 1. zombie phase ----
        if phase > 0:
            agent.start_phase()
        eps = agent.train(env, sched["zombie_decisions"], train_seeds, humans_now, log)
        for e in eps:
            e["phase"] = phase
        ep_rows += eps
        agent.save(out / "hof" / f"zombies_p{phase:03d}.pt", extra={"phase": phase})
        z_rate = np.mean([e["infection_rate"] for e in eps]) if eps else np.nan
        log.scalar("phase/zombie_train_infection_rate", z_rate, phase)

        # ---- 2. human phase ----
        policy = agent.policy(sched["eval_eps"])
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
            hof_humans.append((phase, ga.population.copy()))
        else:
            hof_humans = [(0, None)]   # baseline: single fixed opponent

        # ---- 3. hall of fame: current hive vs every saved human population ----
        for hp, pop in hof_humans:
            rates = []
            for k in range(sched["hof_episodes"]):
                env.set_humans(ScriptedHumans() if pop is None
                               else population_controller(pop, n_h, rng, env_cfg.human_comm))
                rates.append(run_episode(env, policy, HOF_SEED_BASE + k)["infection_rate"])
            hof_rows.append({"zombie_phase": phase, "human_phase": hp, "infection_rate": np.mean(rates)})

        if sched.get("reel", True):
            env.set_humans(humans_now())
            record_episode(env, policy, HOF_SEED_BASE + phase, out / "reels" / f"phase{phase:03d}.npz",
                           {"phase": phase, "mode": cfg["mode"], "name": cfg["name"]})

        pd.DataFrame(ep_rows).to_csv(out / "episodes.csv", index=False)
        pd.DataFrame(hof_rows).to_csv(out / "hof_matrix.csv", index=False)
        if ga_rows:
            pd.DataFrame(ga_rows).to_csv(out / "ga.csv", index=False)
        log.flush()
        if verbose:
            last = hof_rows[-1]["infection_rate"]
            msg = (f"[{cfg['name']}] phase {phase + 1}/{sched['phases']}  "
                   f"train infect {z_rate:.2f}  vs latest humans {last:.2f}  "
                   f"eps {agent.epsilon():.2f}  {time.time() - t0:.0f}s")
            if ga_rows:
                msg += f"  GA fit {ga_rows[-1]['fit_mean']:.2f}/{ga_rows[-1]['fit_max']:.2f}"
            print(msg, flush=True)

    agent.save(out / "zombies_final.pt", extra={"phase": sched["phases"] - 1})
    if coevo:
        np.save(out / "humans_final.npy", ga.population)
    log.close()
    return agent, ga
