"""Human controllers: the GA-evolved boids brain (with memory and shouting) and scripted baselines.

Every controller has the same interface, used by OutbreakEnv:
    controller.reset(world)                  # once per episode, after world.reset()
    dirs, shouts = controller.act(world)     # every sim step
dirs is (N, 2) for all entities (rows of zombies are ignored). shouts is a dict
{"ids": (S,) entity ids that shouted this step, "radius": (S,) how far each shout carries}.

Genome
------
A genome is a vector in [0, 1]^G; `decode` maps it to real gene values with the bounds in GENES.
To add a gene: append it to GENES and use it in GenomeHumans.act. Old saved populations will no
longer match the gene count, which is intended (compare versions as separate experiments).

Memory & communication
----------------------
Humans only see through line of sight (walls block sight of zombies AND of other humans); shouts
are sound and do carry through walls.

Each human keeps, for every zombie it knows about, the last place it saw it (`mem_pos`) and a
confidence (`mem_conf`) that decays with the human's own half-life. Humans steer away from
remembered zombies they can't currently see. A human may shout when it sees a zombie (shout_prob),
or relay news it just heard (relay_prob). Every human within the shouter's shout_radius merges the
shouter's memory into its own, scaled by its own `trust`. News travels one hop per step. Zombies can
hear shouts too (see hive.py), so shouting is a trade-off the GA has to learn.
"""
import numpy as np

from outbreak.vision import pairwise_visible
from outbreak import policies

#            name             low    high
GENES = [
    ("flee",              0.0,   3.0),   # push away from zombies currently in sight
    ("cohesion",          0.0,   2.0),   # pull toward the centre of nearby humans
    ("separation",        0.0,   3.0),   # push away from humans that are too close
    ("alignment",         0.0,   2.0),   # match the heading of nearby humans
    ("wall_avoid",        0.0,   3.0),   # push away from adjacent walls
    ("wander",            0.0,   1.0),   # random-walk strength when nothing else is going on
    ("vision",            3.0,  15.0),   # sight radius in tiles (line of sight required)
    ("memory_weight",     0.0,   3.0),   # push away from remembered (not visible) zombies
    ("memory_halflife",   5.0, 300.0),   # steps until a memory's confidence halves
    ("shout_prob",        0.0,   1.0),   # chance per step of shouting while a zombie is in sight
    ("shout_radius",      2.0,  15.0),   # how far a shout carries (through walls)
    ("trust",             0.0,   1.0),   # how much to believe what others shout
    ("relay_prob",        0.0,   1.0),   # chance of passing on news heard last step
]
GENE_NAMES = [g[0] for g in GENES]
N_GENES = len(GENES)
_LOW = np.array([g[1] for g in GENES])
_HIGH = np.array([g[2] for g in GENES])

NEIGHBOR_RADIUS_CAP = 8.0   # boids neighbourhood = min(vision, this)
SEPARATION_DIST = 1.5
MEMORY_FORGET = 0.05        # memories below this confidence are ignored


def decode(genomes):
    """(..., G) genomes in [0, 1] -> dict gene name -> (...) real values."""
    g = np.clip(np.asarray(genomes, dtype=np.float64), 0.0, 1.0)
    vals = _LOW + g * (_HIGH - _LOW)
    return {name: vals[..., i] for i, name in enumerate(GENE_NAMES)}


def encode(**genes):
    """Build one normalized genome from real values; unspecified genes default to the midpoint."""
    g = np.full(N_GENES, 0.5)
    for name, val in genes.items():
        i = GENE_NAMES.index(name)
        g[i] = (val - _LOW[i]) / (_HIGH[i] - _LOW[i])
    return np.clip(g, 0.0, 1.0)


def random_genomes(n, rng):
    return rng.uniform(0.0, 1.0, size=(n, N_GENES))


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-9, v / np.maximum(n, 1e-9), 0.0)


_PROBES = _unit(np.array([[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]], float))
NO_SHOUTS = {"ids": np.zeros(0, dtype=int), "radius": np.zeros(0)}


class GenomeHumans:
    """Boids-style humans driven by per-individual genomes, with memory and shouting.

    genomes: (n_humans, G) array. Human k in the world (entity id k) uses genomes[k].
    comm: set False to disable shouting entirely (ablation).
    """

    def __init__(self, genomes, comm=True, name="ga"):
        self.genomes = np.asarray(genomes, dtype=np.float64)
        self.comm = comm
        self.name = name

    def reset(self, world):
        n = len(world.pos)
        n_h = int((~world.is_zombie).sum())
        if len(self.genomes) != n_h:
            raise ValueError(f"{len(self.genomes)} genomes for {n_h} humans")
        # gene arrays sized to every entity (zombie rows unused)
        g = decode(np.vstack([self.genomes, np.full((n - n_h, N_GENES), 0.5)]))
        self.g = g
        self.decay = 0.5 ** (1.0 / g["memory_halflife"])
        self.mem_conf = np.zeros((n, n))          # [human, zombie] confidence
        self.mem_pos = np.zeros((n, n, 2))        # [human, zombie] last known position
        self.prev_dir = np.zeros((n, 2))
        self.heard_news = np.zeros(n, dtype=bool)
        self.rng = np.random.default_rng(int(world.seed) * 7919 + 17)
        self.wander_dir = _unit(self.rng.normal(size=(n, 2)))

    def act(self, world):
        g = self.g
        pos = world.pos
        h = np.flatnonzero(~world.is_zombie)
        z = np.flatnonzero(world.is_zombie)
        dirs = np.zeros_like(pos)
        if len(h) == 0:
            return dirs, NO_SHOUTS

        # --- memory decay + sight ---
        self.mem_conf[h] *= self.decay[h, None]
        sees = pairwise_visible(world.walkable, pos[h], pos[z], g["vision"][h])   # (H, Z)
        hi, zj = np.nonzero(sees)
        self.mem_conf[h[hi], z[zj]] = 1.0
        self.mem_pos[h[hi], z[zj]] = pos[z[zj]]

        # --- shouting (one hop per step) ---
        shouts = NO_SHOUTS
        if self.comm:
            r = self.rng.random(len(h))
            shout = (sees.any(axis=1) & (r < g["shout_prob"][h])) | \
                    (self.heard_news[h] & (r < g["relay_prob"][h]))
            senders = h[shout]
            self.heard_news[:] = False
            if len(senders):
                shouts = {"ids": senders, "radius": g["shout_radius"][senders]}
                d = np.linalg.norm(pos[h, None, :] - pos[None, senders, :], axis=2)       # (H, S)
                hears = (d <= g["shout_radius"][senders][None, :]) & (h[:, None] != senders[None, :])
                # what each listener would believe from each sender: trust * sender confidence
                cand = g["trust"][h][:, None, None] * self.mem_conf[senders][None, :, :]  # (H, S, N)
                cand = np.where(hears[:, :, None], cand, 0.0)
                best_s = cand.argmax(axis=1)                                              # (H, N)
                best = np.take_along_axis(cand, best_s[:, None, :], axis=1)[:, 0, :]      # (H, N)
                better = best > self.mem_conf[h] + 1e-6
                li, zk = np.nonzero(better)
                self.mem_conf[h[li], zk] = best[li, zk]
                self.mem_pos[h[li], zk] = self.mem_pos[senders[best_s[li, zk]], zk]
                self.heard_news[h[np.unique(li)]] = True

        # --- steering ---
        ph = pos[h]
        vis = g["vision"][h]

        # flee zombies in sight, closer = stronger
        flee = np.zeros((len(h), 2))
        if len(z):
            diff = ph[:, None, :] - pos[None, z, :]                     # (H, Z, 2)
            dist = np.linalg.norm(diff, axis=2)
            w = sees * np.clip(1.0 - dist / vis[:, None], 0.05, 1.0)
            flee = (w[:, :, None] * _unit(diff)).sum(axis=1)

        # avoid remembered zombies that are out of sight
        conf = self.mem_conf[h][:, z] if len(z) else np.zeros((len(h), 0))
        mem = np.zeros((len(h), 2))
        if len(z):
            mdiff = ph[:, None, :] - self.mem_pos[h][:, z, :]
            mdist = np.linalg.norm(mdiff, axis=2)
            w = np.where(sees | (conf < MEMORY_FORGET), 0.0, conf / (1.0 + mdist / 4.0))
            mem = (w[:, :, None] * _unit(mdiff)).sum(axis=1)

        # boids among humans: only neighbours a human can SEE (radius + line of sight; walls block)
        hd = ph[None, :, :] - ph[:, None, :]                             # (H, H, 2) i -> j
        hdist = np.linalg.norm(hd, axis=2)
        np.fill_diagonal(hdist, np.inf)
        seen_h = pairwise_visible(world.walkable, ph, ph, np.minimum(vis, NEIGHBOR_RADIUS_CAP))
        nb = seen_h & np.isfinite(hdist)                                 # visible, not self
        cnt = nb.sum(axis=1, keepdims=True)
        centroid = np.where(cnt > 0, (nb[:, :, None] * ph[None]).sum(1) / np.maximum(cnt, 1), ph)
        coh = _unit(centroid - ph)
        close = nb & (hdist < SEPARATION_DIST)                           # vision >= 3 > 1.5, so subset of nb
        sep = -(close[:, :, None] * _unit(hd) / np.maximum(hdist, 0.1)[:, :, None]).sum(axis=1)
        ali = np.where(cnt > 0, (nb[:, :, None] * self.prev_dir[h][None]).sum(1) / np.maximum(cnt, 1), 0.0)

        # walls: probe one tile out in 8 directions, push away from blocked ones
        probes = ph[:, None, :] + _PROBES[None]                          # (H, 8, 2)
        blocked = ~world.walkable_at(probes.reshape(-1, 2)).reshape(len(h), 8)
        wall = -(blocked[:, :, None] * _PROBES[None]).sum(axis=1)

        self.wander_dir[h] = _unit(self.wander_dir[h] + 0.3 * self.rng.normal(size=(len(h), 2)))

        total = (g["flee"][h, None] * flee + g["memory_weight"][h, None] * mem
                 + g["cohesion"][h, None] * coh + g["separation"][h, None] * sep
                 + g["alignment"][h, None] * ali + g["wall_avoid"][h, None] * wall
                 + g["wander"][h, None] * self.wander_dir[h])
        dirs[h] = total
        n = np.linalg.norm(total, axis=1, keepdims=True)
        self.prev_dir[h] = np.where(n > 1, total / np.maximum(n, 1e-9), total)
        return dirs, shouts


class ScriptedHumans:
    """Wraps a function from policies.py (world -> (N, 2) dirs). No memory, no shouting."""

    def __init__(self, policy=policies.flee_humans, name=None):
        self.policy = policy
        self.name = name or policy.__name__

    def reset(self, world):
        pass

    def act(self, world):
        return self.policy(world), NO_SHOUTS


# ---------- held-out opponents (never seen during training) ----------

HELD_OUT_GENOMES = {
    "huddlers":     encode(flee=1.0, cohesion=2.0, separation=0.5, alignment=1.5, vision=8,
                           memory_weight=0.5, shout_prob=0.9, shout_radius=10, trust=0.9, relay_prob=0.9),
    "loners":       encode(flee=3.0, cohesion=0.0, separation=3.0, alignment=0.0, vision=12,
                           memory_weight=2.0, shout_prob=0.0, relay_prob=0.0, trust=0.0),
    "town_criers":  encode(flee=2.0, cohesion=0.5, shout_prob=1.0, shout_radius=15, trust=1.0,
                           relay_prob=1.0, memory_weight=3.0, memory_halflife=200),
    "silent_watch": encode(flee=2.5, vision=15, memory_weight=3.0, memory_halflife=300,
                           shout_prob=0.0, relay_prob=0.0, wander=0.1),
    "wanderers":    encode(flee=1.0, wander=1.0, cohesion=0.2, vision=5, shout_prob=0.2),
}


def held_out_opponents(n_humans):
    """Name -> controller factory for the evaluation suite. Factories take no args."""
    out = {name: (lambda g=g, name=name: GenomeHumans(np.tile(g, (n_humans, 1)), name=name))
           for name, g in HELD_OUT_GENOMES.items()}
    out["flee_straight"] = lambda: ScriptedHumans(policies.flee_humans, name="flee_straight")
    out["random_walk"] = lambda: ScriptedHumans(_random_humans, name="random_walk")
    return out


def _random_humans(world):
    return policies.random_walk(world) * 0.7
