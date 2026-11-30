import numpy as np
import pytest

from outbreak.env import OutbreakEnv, EnvConfig, GreedyHive, run_episode, make_parallel_env, N_ACTIONS
from outbreak.hive import CHANNELS, N_CHANNELS
from outbreak.humans import GenomeHumans, ScriptedHumans, random_genomes, encode
from outbreak.sim import Config


def make_env(**kw):
    sim = kw.pop("sim", {})
    cfg = EnvConfig(sim=Config(max_steps=200, **sim), **kw)
    return OutbreakEnv(cfg, GenomeHumans(random_genomes(cfg.sim.n_humans, np.random.default_rng(0))))


def test_state_shapes():
    env = make_env()
    s = env.reset(0)
    assert s.board.shape == (N_CHANNELS, 40, 60) and s.board.dtype == np.float32
    assert len(s.ids) == 3 and s.cells.shape == (3, 2)
    assert 0.0 <= s.board.min() and s.board.max() <= 1.0
    # cells index the zombie's own tile
    assert (s.board[CHANNELS.index("zombies")][s.cells[:, 0], s.cells[:, 1]] > 0).all()


def test_fog_of_war_hides_far_humans():
    env = make_env()
    s = env.reset(0)
    vis = s.board[CHANNELS.index("visible")].astype(bool)
    assert 0 < vis.mean() < 0.5
    humans = s.board[CHANNELS.index("humans")]
    assert (humans[~vis] == 0).all()
    full = make_env(full_observability=True).reset(0)
    assert full.board[CHANNELS.index("visible")].all()
    assert full.board[CHANNELS.index("humans")].sum() > 0


def test_infection_rewards_and_new_pieces():
    # put a human right next to a zombie: it must be infected on the first decision
    env = make_env(alpha=1.0, beta=0.0)
    s = env.reset(0)
    w = env.world
    w.pos[0] = w.pos[s.ids[0]] + [0.3, 0.0]
    s2, r, *_ = env.step(np.zeros(len(s.ids), dtype=int))
    assert r[0] >= 1.0 and len(s2.ids) == len(s.ids) + 1 and 0 in s2.ids


def test_team_reward_is_normalized():
    env = make_env(alpha=0.0, beta=0.0)
    s = env.reset(0)
    env.world.pos[0] = env.world.pos[s.ids[0]] + [0.3, 0.0]
    s2, r, *_ = env.step(np.zeros(len(s.ids), dtype=int))
    assert np.allclose(r, 1.0 / len(s2.ids))     # 1 team infection shared over the new horde size


def test_zombies_hear_shouts():
    cfg = EnvConfig(sim=Config(max_steps=50), full_observability=False)
    loud = GenomeHumans(np.tile(encode(shout_prob=1.0, relay_prob=1.0, shout_radius=15, vision=15), (20, 1)))
    env = OutbreakEnv(cfg, loud)
    s = env.reset(0)
    heard = False
    for _ in range(10):
        s, *_ = env.step(np.zeros(len(s.ids), dtype=int))
        heard |= s.board[CHANNELS.index("noise")].sum() > 0
    assert env.stats["shouts"] > 0 and heard
    env.cfg.zombies_hear_shouts = False
    s = env.reset(0)
    for _ in range(10):
        s, *_ = env.step(np.zeros(len(s.ids), dtype=int))
        assert s.board[CHANNELS.index("noise")].sum() == 0


def test_greedy_hive_episode_and_summary():
    env = make_env()
    env.set_humans(ScriptedHumans())
    summ = run_episode(env, GreedyHive(), 0)
    for k in ("infection_rate", "steps", "flank_rate", "zombie_spread", "shouts"):
        assert k in summ
    assert 0 <= summ["infection_rate"] <= 1


def test_episode_deterministic_given_seed():
    a = run_episode(make_env(), GreedyHive(seed=1), 5)
    b = run_episode(make_env(), GreedyHive(seed=1), 5)
    assert a == pytest.approx(b, nan_ok=True)


def test_pettingzoo_parallel_api():
    from pettingzoo.test import parallel_api_test
    env = make_parallel_env(EnvConfig(sim=Config(max_steps=40)), ScriptedHumans())
    parallel_api_test(env, num_cycles=100)


def test_pettingzoo_agents_grow():
    pz = make_parallel_env(EnvConfig(sim=Config(max_steps=40)), ScriptedHumans())
    obs, _ = pz.reset(seed=0)
    first = set(pz.agents)
    w = pz.core.world
    w.pos[0] = w.pos[pz.core.world.is_zombie][0] + [0.3, 0.0]
    obs, rew, term, trunc, _ = pz.step({a: 0 for a in pz.agents})
    assert "agent_0" in obs and first < set(obs)
    assert obs["agent_0"]["board"].shape == (N_CHANNELS, 40, 60)
    assert pz.action_space("agent_0").n == N_ACTIONS
