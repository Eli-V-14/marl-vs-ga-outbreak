"""Multi-agent environment: a zombie hive (RL) against a human controller (GA genomes or scripted).

Two interfaces over the same core:

* OutbreakEnv  - the fast interface the trainer uses. One hive decision per `action_repeat` sim
  steps. reset(seed) / step(actions) work on a HiveState: the shared board plus the list of
  zombies (pieces) and the cell each one stands on.
* OutbreakParallelEnv (bottom of file) - a PettingZoo ParallelEnv wrapper for compatibility with
  standard MARL tooling. Each zombie is an agent; humans are part of the environment. Agents are
  added when humans turn, so the agent set grows during an episode.

Reward for zombie i over one decision (proposal formula, plus optional potential-based shaping):
    r_i = alpha * own_i + beta * assists_i + (1 - alpha) * team / n_zombies
          + shaping_coef * (gamma * phi(s') - phi(s)),   phi = -min(dist to nearest human, cap) / cap
"""
from dataclasses import dataclass, field, asdict
from typing import NamedTuple
import numpy as np

from outbreak.sim import World, Config
from outbreak.hive import Hive, N_CHANNELS
from outbreak.humans import NO_SHOUTS

# action 0 = stay, 1..8 = compass directions (E, SE, S, SW, W, NW, N, NE), y grows downward
_D = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]], float)
ACTION_VECS = np.where(np.linalg.norm(_D, axis=1, keepdims=True) > 0,
                       _D / np.maximum(np.linalg.norm(_D, axis=1, keepdims=True), 1e-9), 0.0)
N_ACTIONS = len(ACTION_VECS)


@dataclass
class EnvConfig:
    sim: Config = field(default_factory=Config)
    action_repeat: int = 4            # sim steps per hive decision
    # hive perception
    zombie_vision: float = 8.0
    zombie_hearing: float = 1.0       # multiplier on a shout's radius for zombies hearing it
    hive_memory_decay: float = 0.95   # per decision
    noise_decay: float = 0.8          # per decision
    # ablations
    full_observability: bool = False  # hive sees the whole board
    hive_memory: bool = True
    zombies_hear_shouts: bool = True
    human_comm: bool = True           # False forces GenomeHumans to stay silent
    # reward
    alpha: float = 0.5
    beta: float = 0.25
    assist_radius: float = 3.0
    shaping_coef: float = 0.0
    shaping_cap: float = 20.0
    gamma: float = 0.99
    # metrics
    flank_radius: float = 3.0

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        sim = Config(**d.pop("sim", {}))
        return cls(sim=sim, **d)

    def to_dict(self):
        return asdict(self)


class HiveState(NamedTuple):
    board: np.ndarray    # (C, H, W) float32
    ids: np.ndarray      # (k,) entity ids of the zombies to command
    cells: np.ndarray    # (k, 2) int (row, col) each zombie stands on


class OutbreakEnv:
    def __init__(self, cfg=None, humans=None, blueprints=None):
        self.cfg = cfg or EnvConfig()
        self.world = World(self.cfg.sim, blueprints)
        self.hive = Hive(self.cfg)
        self.humans = humans
        self.recorder = None          # optional EpisodeRecorder, records every sim step

    @property
    def board_shape(self):
        return (N_CHANNELS, self.cfg.sim.map_h, self.cfg.sim.map_w)

    def set_humans(self, controller):
        self.humans = controller

    # ---------- core API ----------

    def reset(self, seed):
        if self.humans is None:
            raise RuntimeError("set a human controller first (env.set_humans)")
        w = self.world.reset(seed)
        if hasattr(self.humans, "comm") and not self.cfg.human_comm:
            self.humans.comm = False
        self.humans.reset(w)
        self.hive.reset(w)
        self.stats = dict(infections=0, assists=0, flanks=0, shouts=0, decisions=0,
                          spread_sum=0.0, spread_n=0)
        return self._state()

    def _state(self):
        w = self.world
        ids = np.flatnonzero(w.is_zombie)
        return HiveState(self.hive.observe(w, self.cfg.sim.max_steps), ids, self.cells_of(ids))

    def cells_of(self, ids):
        p = np.floor(self.world.pos[ids]).astype(int)
        return np.stack([p[:, 1], p[:, 0]], axis=1)

    def _phi(self, ids):
        w = self.world
        hum = w.pos[~w.is_zombie]
        if len(hum) == 0 or len(ids) == 0:
            return np.zeros(len(ids))
        d = np.linalg.norm(w.pos[ids][:, None] - hum[None], axis=2).min(axis=1)
        return -np.minimum(d, self.cfg.shaping_cap) / self.cfg.shaping_cap

    def step(self, actions):
        """actions: (k,) ints aligned with the ids of the last HiveState.
        Returns (next_state, rewards aligned with those same ids, terminated, truncated, info)."""
        cfg, w = self.cfg, self.world
        ids = np.flatnonzero(w.is_zombie)
        actions = np.asarray(actions, dtype=int).reshape(-1)
        assert len(actions) == len(ids), "one action per zombie in the last state"
        zdirs = np.zeros_like(w.pos)
        zdirs[ids] = ACTION_VECS[actions]
        phi0 = self._phi(ids) if cfg.shaping_coef else None

        own = np.zeros(len(w.pos))
        assists = np.zeros(len(w.pos))
        team = 0
        all_inf = []
        terminated = truncated = False
        for _ in range(cfg.action_repeat):
            hdirs, shouts = self.humans.act(w)
            info = w.step(np.where(w.is_zombie[:, None], zdirs, hdirs))
            info["shouts"] = shouts
            self.hive.hear(w, shouts)
            self.stats["shouts"] += len(shouts["ids"])
            for z, h in info["infections"]:
                own[z] += 1
                team += 1
                near = np.linalg.norm(w.pos[ids] - w.pos[h], axis=1) <= cfg.assist_radius
                helpers = ids[near & (ids != z)]
                assists[helpers] += 1
                self.stats["assists"] += len(helpers)
                self.stats["flanks"] += int(self._is_flank(h, ids))
            all_inf += info["infections"]
            if self.recorder is not None:
                info["hive_visible"] = self.hive.visible
                self.recorder.record(info)
            terminated, truncated = info["terminated"], info["truncated"]
            if terminated or truncated:
                break

        n_z = max(int(w.is_zombie.sum()), 1)
        r = cfg.alpha * own[ids] + cfg.beta * assists[ids] + (1 - cfg.alpha) * team / n_z
        if cfg.shaping_coef:
            phi1 = np.zeros(len(ids)) if terminated else self._phi(ids)
            r = r + cfg.shaping_coef * (cfg.gamma * phi1 - phi0)

        self.stats["infections"] += team
        self.stats["decisions"] += 1
        zp = w.pos[w.is_zombie]
        if len(zp) > 1:
            d = np.linalg.norm(zp[:, None] - zp[None], axis=2)
            self.stats["spread_sum"] += d.sum() / (len(zp) * (len(zp) - 1))
            self.stats["spread_n"] += 1

        state = self._state()
        info = {"infections": all_inf, "t": w.t, "humans_left": w.n_humans_left}
        return state, r.astype(np.float32), terminated, truncated, info

    def _is_flank(self, h, ids):
        """An infection is a flank if >= 2 zombies were within flank_radius of the human,
        approaching from directions at least 90 degrees apart."""
        w = self.world
        v = w.pos[ids] - w.pos[h]
        d = np.linalg.norm(v, axis=1)
        v = v[(d <= self.cfg.flank_radius) & (d > 1e-6)]
        if len(v) < 2:
            return False
        u = v / np.linalg.norm(v, axis=1, keepdims=True)
        return bool((u @ u.T).min() <= 0.0)

    def episode_summary(self):
        """Metrics for the finished episode."""
        w, s = self.world, self.stats
        n_h0 = self.cfg.sim.n_humans
        infected = n_h0 - w.n_humans_left
        return {
            "seed": w.seed,
            "steps": w.t,
            "infection_rate": infected / n_h0,
            "time_to_full": w.t if w.n_humans_left == 0 else np.nan,
            "infections": infected,
            "assists": s["assists"],
            "flanks": s["flanks"],
            "flank_rate": s["flanks"] / max(infected, 1),
            "zombie_spread": s["spread_sum"] / max(s["spread_n"], 1),
            "shouts": s["shouts"],
        }


def run_episode(env, zombie_policy, seed):
    """Play one episode. zombie_policy(state, env) -> actions. Returns env.episode_summary()."""
    state = env.reset(seed)
    while True:
        state, _, term, trunc, _ = env.step(zombie_policy(state, env))
        if term or trunc:
            return env.episode_summary()


# ---------- scripted hive (for tests, GA warm-up, and sanity baselines) ----------

class GreedyHive:
    """Scripted hive with the same fog of war as the learner. Each zombie moves toward the nearest
    human the hive knows about (visible, remembered, or heard shouting). With nothing known, each
    zombie keeps a wandering heading that changes occasionally or when it bumps into a wall.
    Usage: policy = GreedyHive(); actions = policy(state, env)."""

    def __init__(self, turn_prob=0.1, seed=0):
        self.turn_prob = turn_prob
        self.rng = np.random.default_rng(seed)
        self.heading = {}
        self.last_pos = {}

    def __call__(self, state, env):
        board, ids = state.board, state.ids
        if len(ids) == 0:
            return np.zeros(0, dtype=int)
        pos = env.world.pos[ids]
        acts = np.empty(len(ids), dtype=int)
        for k, i in enumerate(ids):
            stuck = i in self.last_pos and np.linalg.norm(pos[k] - self.last_pos[i]) < 1e-3
            if i not in self.heading or stuck or self.rng.random() < self.turn_prob:
                self.heading[i] = int(self.rng.integers(1, N_ACTIONS))
            acts[k] = self.heading[i]
            self.last_pos[i] = pos[k].copy()
        known = np.argwhere(np.maximum(np.maximum(board[2], board[3]), board[5]) > 0.05)
        if len(known):
            targets = known[:, ::-1] + 0.5                              # (x, y)
            d = np.linalg.norm(pos[:, None] - targets[None], axis=2)
            vec = targets[d.argmin(axis=1)] - pos
            chase = d.min(axis=1) < 25
            acts[chase] = (vec[chase] @ ACTION_VECS[1:].T).argmax(axis=1) + 1
        return acts


# ---------- PettingZoo wrapper ----------

def _pz():
    from pettingzoo import ParallelEnv
    from gymnasium import spaces
    return ParallelEnv, spaces


def make_parallel_env(cfg=None, humans=None, blueprints=None):
    ParallelEnv, spaces = _pz()

    class OutbreakParallelEnv(ParallelEnv):
        """Every entity is a possible agent ("agent_<id>"); only zombies are active agents.
        Observation per agent: {"board": shared hive board, "cell": (row, col) of that zombie}."""
        metadata = {"name": "outbreak_v0", "render_modes": []}

        def __init__(self):
            self.core = OutbreakEnv(cfg, humans, blueprints)
            n = self.core.cfg.sim.n_humans + self.core.cfg.sim.n_zombies
            self.possible_agents = [f"agent_{i}" for i in range(n)]
            C, H, W = self.core.board_shape
            self._obs_space = spaces.Dict({
                "board": spaces.Box(0.0, 1.0, (C, H, W), np.float32),
                "cell": spaces.Box(0, max(H, W), (2,), np.int64),
            })
            self._act_space = spaces.Discrete(N_ACTIONS)
            self.agents = []

        def observation_space(self, agent):
            return self._obs_space

        def action_space(self, agent):
            return self._act_space

        def _obs(self, state):
            return {f"agent_{i}": {"board": state.board, "cell": c.astype(np.int64)}
                    for i, c in zip(state.ids, state.cells)}

        def reset(self, seed=None, options=None):
            self._state = self.core.reset(0 if seed is None else seed)
            self.agents = [f"agent_{i}" for i in self._state.ids]
            return self._obs(self._state), {a: {} for a in self.agents}

        def step(self, actions):
            ids = self._state.ids
            acts = np.array([actions.get(f"agent_{i}", 0) for i in ids])
            state, r, term, trunc, info = self.core.step(acts)
            self._state = state
            agents = [f"agent_{i}" for i in state.ids]
            rew = {a: 0.0 for a in agents}
            rew.update({f"agent_{i}": float(x) for i, x in zip(ids, r)})
            obs = self._obs(state)
            terms = {a: bool(term) for a in agents}
            truncs = {a: bool(trunc) for a in agents}
            infos = {a: {} for a in agents}
            self.agents = [] if (term or trunc) else agents
            return obs, rew, terms, truncs, infos

    return OutbreakParallelEnv()
