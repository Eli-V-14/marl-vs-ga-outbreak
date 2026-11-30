"""DQN, GA, config and the end-to-end training loop (tiny sizes so this runs in seconds)."""
import itertools
import numpy as np
import torch

from outbreak.env import OutbreakEnv, EnvConfig, N_ACTIONS
from outbreak.dqn import HiveDQN, HiveQNet, HiveReplay, DQNConfig
from outbreak.ga import GeneticAlgorithm, GAConfig, evaluate
from outbreak.humans import ScriptedHumans, N_GENES
from outbreak.config import load_config, build
from outbreak.sim import Config
from outbreak import coevo

TINY_DQN = DQNConfig(buffer_size=300, learning_starts=20, batch_size=4, width=8, train_freq=1,
                     eps_decay=50, target_update=10)


def tiny_env(**kw):
    return OutbreakEnv(EnvConfig(sim=Config(max_steps=60), **kw), ScriptedHumans())


def test_qnet_outputs_one_q_vector_per_cell():
    net = HiveQNet(8, N_ACTIONS, width=8)
    out = net(torch.zeros(2, 8, 40, 60))
    assert out.shape == (2, N_ACTIONS, 40, 60)


def test_replay_links_board_to_next_board():
    buf = HiveReplay(10, (1, 2, 2), max_agents=3)
    s0 = buf.add_board(np.full((1, 2, 2), 0.2))
    buf.set_transitions(s0, [[0, 0]], [4], [1.0], [[1, 1]], False)
    buf.add_board(np.full((1, 2, 2), 0.6))
    b = buf.sample(5, np.random.default_rng(0))
    assert (b["board"] == 51).all() and (b["next_board"] == 153).all()
    assert b["mask"][:, 0].all() and not b["mask"][:, 1:].any()


def test_replay_shrink_keeps_newest():
    buf = HiveReplay(100, (1, 1, 1), max_agents=1)
    for i in range(41):
        s = buf.add_board(np.zeros((1, 1, 1)))
        buf.set_transitions(s, [[0, 0]], [0], [0.0], [[0, 0]], False)
    buf.shrink(0.25)
    assert len(buf) == 9            # 10 newest kept, minus the newest (no next board yet)


def test_dqn_trains_and_roundtrips(tmp_path):
    env = tiny_env(shaping_coef=0.5)
    agent = HiveDQN(env.board_shape, 23, TINY_DQN, device="cpu")
    eps = agent.train(env, 60, itertools.count())
    assert agent.updates > 0 and len(eps) >= 1
    s = env.reset(1)
    q = agent.q_values(s)
    assert q.shape == (len(s.ids), N_ACTIONS)
    path = agent.save(tmp_path / "z.pt")
    loaded = HiveDQN.load(path)
    assert np.allclose(loaded.q_values(s), q, atol=1e-5)


def test_start_phase_resets_exploration():
    env = tiny_env()
    agent = HiveDQN(env.board_shape, 23, TINY_DQN, device="cpu")
    agent.train(env, 60, itertools.count())
    assert agent.epsilon() <= TINY_DQN.eps_end + 1e-9
    agent.start_phase(eps=0.3)
    assert np.isclose(agent.epsilon(), 0.3)


def test_ga_generation_keeps_elites_and_bounds():
    ga = GeneticAlgorithm(GAConfig(pop_size=10, elite=2), seed=0)
    fit = np.arange(10.0)
    best = ga.population[[9, 8]].copy()
    ga.next_generation(fit)
    assert ga.population.shape == (10, N_GENES)
    assert np.allclose(ga.population[:2], best)
    assert ga.population.min() >= 0 and ga.population.max() <= 1


def test_ga_evaluate_assigns_fitness_to_everyone():
    env = tiny_env()
    ga = GeneticAlgorithm(GAConfig(pop_size=30, episodes_per_eval=1), seed=0)   # 2 groups, padded
    fit, eps = evaluate(ga, env, lambda s, e: np.zeros(len(s.ids), int), itertools.count())
    assert fit.shape == (30,) and len(eps) == 2
    assert (fit > 0).all() and (fit <= 1).all()


def test_config_base_and_overrides():
    cfg = load_config("configs/baseline.yaml", ["env.alpha=0.25", "schedule.phases=3"])
    assert cfg["mode"] == "baseline" and cfg["env"]["alpha"] == 0.25
    assert cfg["dqn"]["buffer_size"] == 20000          # inherited from coevo.yaml
    env_cfg, dqn_cfg, ga_cfg = build(cfg)
    assert env_cfg.sim.n_humans == 20 and dqn_cfg.train_freq == 4


def tiny_run_cfg(mode):
    return load_config("configs/smoke.yaml", [
        f"mode={mode}", "env.sim.max_steps=40", "dqn.width=8", "dqn.learning_starts=10",
        "schedule.phases=2", "schedule.zombie_decisions=30", "ga.pop_size=20",
    ])


def test_coevo_end_to_end(tmp_path):
    coevo.run(tiny_run_cfg("coevo"), tmp_path, verbose=False)
    for f in ("config.yaml", "scalars.csv", "episodes.csv", "ga.csv", "hof_matrix.csv",
              "zombies_final.pt", "humans_final.npy", "hof/zombies_p001.pt", "hof/humans_p001.npy",
              "reels/phase001.npz"):
        assert (tmp_path / f).exists(), f
    import pandas as pd
    hof = pd.read_csv(tmp_path / "hof_matrix.csv")
    assert len(hof) == 1 + 2          # phase 0 vs {0}, phase 1 vs {0, 1}


def test_baseline_end_to_end(tmp_path):
    coevo.run(tiny_run_cfg("baseline"), tmp_path, verbose=False)
    assert (tmp_path / "zombies_final.pt").exists()
    assert not (tmp_path / "ga.csv").exists()
