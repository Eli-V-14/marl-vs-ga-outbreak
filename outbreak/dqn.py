"""Hive-mind DQN: one fully-convolutional Q-network reads the shared board and outputs Q-values for
all 9 moves at every cell. Each zombie (piece) takes the Q-values at the cell it stands on, so one
forward pass commands the whole horde no matter how big it gets, and a freshly infected zombie is
commanded by the current network on its very next decision.

This is DQN with parameter sharing (one network, every zombie's transitions in one buffer) in the
"commander" form: the input is the hive's shared view, not each zombie's private view.

Replay stores one board per decision plus, per zombie, (cell, action, reward, next cell), padded to
the max number of entities. Target: Double DQN, Huber loss, averaged over the valid zombies.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from outbreak.env import N_ACTIONS, GreedyHive


@dataclass
class DQNConfig:
    lr: float = 2.5e-4
    gamma: float = 0.99
    batch_size: int = 32            # boards per batch (each holds several zombies' transitions)
    buffer_size: int = 20_000       # decisions (boards) kept
    learning_starts: int = 1_000
    train_freq: int = 4             # gradient step every N decisions
    target_update: int = 1_000      # hard target-network sync every N gradient steps
    max_grad_norm: float = 10.0
    width: int = 32
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay: int = 30_000         # decisions to anneal eps_start -> eps_end
    # training-time exploration (evaluation always uses plain eps-greedy, see act())
    explore_repeat: int = 4         # an exploratory move is held for this many decisions
    guide_prob: float = 0.5         # chance an exploration run follows the scripted GreedyHive
    # co-evolution: at each new zombie phase
    phase_eps: float = 0.3          # partially reset exploration to this
    buffer_keep: float = 0.25       # keep only this fraction of the newest replay data

    @classmethod
    def from_dict(cls, d):
        return cls(**(d or {}))


def _conv(i, o, s=1, d=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, stride=s, padding=d, dilation=d), nn.ReLU())


class HiveQNet(nn.Module):
    """Small U-Net. Full-resolution layers are kept thin (they dominate compute); the heavy lifting
    happens at 1/2 and 1/4 resolution. The dilated middle plus a global-context vector give every
    cell a view of the whole 60x40 board. Output: one Q-vector per cell."""

    FULL = 16   # channels at full resolution

    def __init__(self, in_ch, n_actions=N_ACTIONS, width=32):
        super().__init__()
        w, f = width, self.FULL
        self.enc = _conv(in_ch, f)
        self.down1 = _conv(f, w, s=2)
        self.down2 = _conv(w, w, s=2)
        self.mid = nn.Sequential(_conv(w, w, d=2), _conv(w, w, d=4))
        self.glob = nn.Sequential(nn.Linear(w, w), nn.ReLU())
        self.up1 = _conv(2 * w + w, w)          # mid (+global) upsampled, cat down1
        self.up2 = _conv(w + f, f)              # cat enc
        self.head = nn.Conv2d(f, n_actions, 1)

    def forward(self, x):
        e = self.enc(x)
        d1 = self.down1(e)
        m = self.mid(self.down2(d1))
        g = self.glob(m.mean(dim=(2, 3)))[:, :, None, None].expand_as(m)
        m = torch.cat([m, g], 1)
        u = self.up1(torch.cat([F.interpolate(m, size=d1.shape[2:]), d1], 1))
        u = self.up2(torch.cat([F.interpolate(u, size=e.shape[2:]), e], 1))
        return self.head(u)                      # (B, A, H, W)


class HiveReplay:
    """Ring buffer of decisions. Slot i holds board_i and the transitions taken from it; the next
    board is in slot i+1 (a terminal board is stored as a slot with no transitions)."""

    def __init__(self, capacity, board_shape, max_agents):
        self.cap, self.A = capacity, max_agents
        self.boards = np.zeros((capacity, *board_shape), np.uint8)     # quantized [0, 1] -> 0..255
        self.cells = np.zeros((capacity, max_agents, 2), np.int16)
        self.next_cells = np.zeros((capacity, max_agents, 2), np.int16)
        self.actions = np.zeros((capacity, max_agents), np.int64)
        self.rewards = np.zeros((capacity, max_agents), np.float32)
        self.mask = np.zeros((capacity, max_agents), bool)
        self.done = np.zeros(capacity, bool)
        self.stamp = np.full(capacity, -1, np.int64)                  # insertion counter
        self.ptr, self.count = 0, 0

    def add_board(self, board):
        i = self.ptr
        self.boards[i] = np.round(board * 255).astype(np.uint8)
        self.mask[i] = False
        self.done[i] = False
        self.stamp[i] = self.count
        self.count += 1
        self.ptr = (i + 1) % self.cap
        return i

    def set_transitions(self, slot, cells, actions, rewards, next_cells, done):
        k = len(actions)
        self.cells[slot, :k] = cells
        self.next_cells[slot, :k] = next_cells
        self.actions[slot, :k] = actions
        self.rewards[slot, :k] = rewards
        self.mask[slot, :k] = True
        self.done[slot] = done

    def valid_slots(self):
        newest = (self.ptr - 1) % self.cap
        ok = self.mask.any(axis=1) & (self.stamp >= 0)
        ok[newest] = False                       # its next board isn't written yet
        return np.flatnonzero(ok)

    def __len__(self):
        return len(self.valid_slots())

    def sample(self, n, rng):
        idx = rng.choice(self.valid_slots(), size=n)
        nxt = (idx + 1) % self.cap
        return dict(board=self.boards[idx], next_board=self.boards[nxt], cells=self.cells[idx],
                    next_cells=self.next_cells[idx], actions=self.actions[idx],
                    rewards=self.rewards[idx], mask=self.mask[idx], done=self.done[idx])

    def shrink(self, keep_frac):
        """Forget all but the newest keep_frac of the data (opponent changed, old data is stale)."""
        if self.count == 0:
            return
        size = min(self.count, self.cap)
        cutoff = self.count - int(size * keep_frac)
        old = self.stamp < cutoff
        self.mask[old] = False


class HiveDQN:
    def __init__(self, board_shape, max_agents, cfg=None, device=None, seed=0):
        self.cfg = cfg or DQNConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.board_shape = tuple(board_shape)
        self.q = HiveQNet(board_shape[0], N_ACTIONS, self.cfg.width).to(self.device)
        self.target = HiveQNet(board_shape[0], N_ACTIONS, self.cfg.width).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=self.cfg.lr)
        self.buffer = HiveReplay(self.cfg.buffer_size, board_shape, max_agents)
        self.decisions = 0          # decisions taken while training
        self.updates = 0
        self.eps_offset = 0         # decision count at which the current eps schedule started
        self.eps_from = self.cfg.eps_start
        self.last_train = {}        # {"loss", "q_mean"} averaged over the last train() call

    # ---------- acting ----------

    def epsilon(self):
        c = self.cfg
        frac = min((self.decisions - self.eps_offset) / max(c.eps_decay, 1), 1.0)
        return self.eps_from + frac * (c.eps_end - self.eps_from)

    @torch.no_grad()
    def q_values(self, state):
        """(k, A) Q-values for the zombies in a HiveState."""
        x = torch.as_tensor(state.board, device=self.device)[None]
        qmap = self.q(x)[0]                                           # (A, H, W)
        cells = torch.as_tensor(state.cells, device=self.device, dtype=torch.long)
        return qmap[:, cells[:, 0], cells[:, 1]].T.cpu().numpy()

    def act(self, state, eps=None, rng=None):
        """Plain eps-greedy. rng: generator for the random part (default: the training generator)."""
        k = len(state.ids)
        if k == 0:
            return np.zeros(0, dtype=int)
        rng = self.rng if rng is None else rng
        eps = self.epsilon() if eps is None else eps
        greedy = self.q_values(state).argmax(axis=1)
        explore = rng.random(k) < eps
        greedy[explore] = rng.integers(0, N_ACTIONS, size=explore.sum())
        return greedy

    def policy(self, eps=0.0, seed=0):
        """A zombie_policy(state, env) callable for evaluation / GA phases. It has its own random
        generator, so playing evaluation episodes never shifts the training exploration stream."""
        rng = np.random.default_rng(seed)
        return lambda state, env: self.act(state, eps, rng)

    def _new_episode_exploration(self):
        self._runs = {}             # zombie id -> [mode ("random"|"guide"), action, decisions left]
        self._guide = GreedyHive(seed=int(self.rng.integers(2**31)))

    def explore_act(self, state, env):
        """Training-time actions. Each zombie acts greedily unless it is on an exploration run.
        A run lasts explore_repeat decisions and either holds one random direction (sticky
        exploration: zombies travel instead of jittering in place) or follows the scripted
        GreedyHive (guided exploration: puts real infections into the replay buffer early).
        Runs start with probability p chosen so the long-run fraction of exploring decisions
        still equals epsilon: f = pL / (1 + p(L-1))  =>  p = eps / (L - (L-1) eps)."""
        c = self.cfg
        k = len(state.ids)
        if k == 0:
            return np.zeros(0, dtype=int)
        acts = self.q_values(state).argmax(axis=1)
        eps, L = self.epsilon(), max(int(c.explore_repeat), 1)
        p = eps / (L - (L - 1) * eps)
        guide = None
        for j, i in enumerate(state.ids):
            run = self._runs.get(i)
            if run is None or run[2] <= 0:
                if self.rng.random() >= p:                    # no run: greedy action
                    self._runs.pop(i, None)
                    continue
                mode = "guide" if self.rng.random() < c.guide_prob else "random"
                run = self._runs[i] = [mode, int(self.rng.integers(1, N_ACTIONS)), L]   # 1..8: never "stay"
            if run[0] == "guide":
                if guide is None:
                    guide = self._guide(state, env)           # one call covers every zombie
                acts[j] = guide[j]
            else:
                acts[j] = run[1]
            run[2] -= 1
        return acts

    # ---------- learning ----------

    def start_phase(self, eps=None, keep=None):
        """New co-evolution phase: partially reset exploration and shrink the replay buffer."""
        self.eps_offset = self.decisions
        self.eps_from = self.cfg.phase_eps if eps is None else eps
        self.buffer.shrink(self.cfg.buffer_keep if keep is None else keep)

    def update(self):
        c = self.cfg
        b = self.buffer.sample(c.batch_size, self.rng)
        dev = self.device
        board = torch.as_tensor(b["board"], device=dev).float() / 255.0
        nboard = torch.as_tensor(b["next_board"], device=dev).float() / 255.0
        mask = torch.as_tensor(b["mask"], device=dev)
        bi, ai = torch.nonzero(mask, as_tuple=True)                   # flat valid (board, agent)
        cells = torch.as_tensor(b["cells"], device=dev, dtype=torch.long)[bi, ai]
        ncells = torch.as_tensor(b["next_cells"], device=dev, dtype=torch.long)[bi, ai]
        acts = torch.as_tensor(b["actions"], device=dev)[bi, ai]
        rew = torch.as_tensor(b["rewards"], device=dev)[bi, ai]
        done = torch.as_tensor(b["done"], device=dev).float()[bi]

        q = self.q(board)[bi, :, cells[:, 0], cells[:, 1]]             # (M, A)
        q = q.gather(1, acts[:, None])[:, 0]
        with torch.no_grad():                                          # targets: no gradient needed
            nq_online = self.q(nboard)[bi, :, ncells[:, 0], ncells[:, 1]]
            a_star = nq_online.argmax(dim=1, keepdim=True)
            nq_target = self.target(nboard)[bi, :, ncells[:, 0], ncells[:, 1]].gather(1, a_star)[:, 0]
            target = rew + c.gamma * (1.0 - done) * nq_target
        loss = F.smooth_l1_loss(q, target)

        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), c.max_grad_norm)
        self.opt.step()
        self.updates += 1
        if self.updates % c.target_update == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.detach()), float(q.detach().mean())

    def train(self, env, n_decisions, seeds, sample_humans=None, logger=None, log_every=1000):
        """Run the hive for n_decisions, learning as it goes.
        seeds: iterator of episode seeds. sample_humans(): new human controller per episode
        (None = keep env's current controller). Returns a list of episode summaries."""
        c = self.cfg
        episodes, losses = [], []
        state = None
        done_count = 0
        while done_count < n_decisions:
            if state is None:
                if sample_humans is not None:
                    env.set_humans(sample_humans())
                state = env.reset(next(seeds))
                slot = self.buffer.add_board(state.board)
                ep_ret = 0.0
                self._new_episode_exploration()
            actions = self.explore_act(state, env)
            nstate, r, term, trunc, _ = env.step(actions)
            self.buffer.set_transitions(slot, state.cells, actions, r, env.cells_of(state.ids), term)
            slot = self.buffer.add_board(nstate.board)
            ep_ret += float(r.sum())
            self.decisions += 1
            done_count += 1
            if (self.decisions >= c.learning_starts and self.decisions % c.train_freq == 0
                    and len(self.buffer) >= c.batch_size):
                losses.append(self.update())
            if logger is not None and self.decisions % log_every == 0 and losses:
                l, qm = np.mean(losses[-100:], axis=0)
                logger.scalar("zombie/loss", l, self.decisions)
                logger.scalar("zombie/q_mean", qm, self.decisions)
                logger.scalar("zombie/epsilon", self.epsilon(), self.decisions)
            state = nstate
            if term or trunc:
                summ = env.episode_summary()
                summ["return"] = ep_ret
                summ["decision"] = self.decisions
                episodes.append(summ)
                if logger is not None:
                    for k in ("infection_rate", "flank_rate", "zombie_spread", "return", "steps"):
                        logger.scalar(f"zombie/{k}", summ[k], self.decisions)
                state = None
        if losses:      # summary of this call, for the per-phase stats table
            l, qm = np.mean(losses, axis=0)
            self.last_train = {"loss": float(l), "q_mean": float(qm)}
        return episodes

    # ---------- checkpoints ----------

    def save(self, path, extra=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"q": self.q.state_dict(), "cfg": asdict(self.cfg),
                    "board_shape": self.board_shape, "max_agents": self.buffer.A,
                    "decisions": self.decisions, "extra": extra or {}}, path)
        return path

    @classmethod
    def load(cls, path, device=None, buffer_size=1):
        """Load for evaluation (tiny replay buffer unless buffer_size is given)."""
        ck = torch.load(path, map_location=device or "cpu", weights_only=False)
        cfg = DQNConfig(**{**ck["cfg"], "buffer_size": buffer_size})
        agent = cls(ck["board_shape"], ck["max_agents"], cfg, device)
        agent.q.load_state_dict(ck["q"])
        agent.target.load_state_dict(ck["q"])
        agent.decisions = ck["decisions"]
        return agent
