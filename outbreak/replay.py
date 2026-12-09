"""Record episodes to .npz files and load them back for viewing or analysis (heatmaps, reels).

Usage while running any episode (scripted, training, evaluation):
    rec = EpisodeRecorder(world)      # call right after world.reset(seed)
    info = world.step(actions)
    rec.record(info)                  # after every step
    rec.save("runs/replays/ep.npz")
"""
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np


class EpisodeRecorder:
    def __init__(self, world, meta=None):
        self.world = world
        self.meta = dict(meta or {})          # anything extra: checkpoint name, generation, ...
        self.grid = world.grid.copy()
        self.pos = [world.pos.astype(np.float32)]
        self.is_zombie = [world.is_zombie.copy()]
        self.infections = []                  # rows of (t, zombie_id, human_id)
        self.shouts = []                      # rows of (t, human_id, radius)
        self.hive_visible = []                # (H, W) bool per frame, only if the env provides it

    def record(self, info):
        w = self.world
        self.pos.append(w.pos.astype(np.float32))
        self.is_zombie.append(w.is_zombie.copy())
        self.infections += [(w.t, z, h) for z, h in info["infections"]]
        shouts = info.get("shouts")
        if shouts is not None:
            self.shouts += [(w.t, i, r) for i, r in zip(shouts["ids"], shouts["radius"])]
        if info.get("hive_visible") is not None:
            if not self.hive_visible:                 # frame 0 has no hive view yet
                self.hive_visible.append(np.zeros_like(info["hive_visible"], dtype=bool))
            self.hive_visible.append(info["hive_visible"].copy())

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        w = self.world
        np.savez_compressed(
            path,
            seed=w.seed,
            config=json.dumps(asdict(w.cfg)),
            meta=json.dumps(self.meta),
            grid=self.grid.astype(np.int8),
            pos=np.stack(self.pos),                       # (T+1, N, 2)
            is_zombie=np.stack(self.is_zombie),           # (T+1, N)
            turned_at=w.turned_at,                        # (N,)
            infections=np.array(self.infections, dtype=np.int32).reshape(-1, 3),
            shouts=np.array(self.shouts, dtype=np.float32).reshape(-1, 3),
            hive_visible=(np.packbits(np.stack(self.hive_visible), axis=-1) if self.hive_visible
                          else np.zeros((0, 0, 0), np.uint8)),
        )
        return path


class Frame:
    """One moment of a replay. Has the same fields the Renderer reads from a World."""
    def __init__(self, ep, t):
        self.grid = ep.grid
        self.seed = ep.seed
        self.t = t
        self.pos = ep.pos[t]
        self.is_zombie = ep.is_zombie[t]
        self.shouts = ep.shouts[ep.shouts[:, 0] == t] if len(ep.shouts) else ep.shouts
        self.hive_visible = ep.hive_visible[t] if ep.hive_visible is not None else None

    @property
    def n_humans_left(self):
        return int((~self.is_zombie).sum())


class Episode:
    def __init__(self, path):
        with np.load(path) as d:
            self.seed = int(d["seed"])
            self.config = json.loads(str(d["config"]))
            self.meta = json.loads(str(d["meta"]))
            self.grid = d["grid"].astype(int)
            self.pos = d["pos"]
            self.is_zombie = d["is_zombie"]
            self.turned_at = d["turned_at"]
            self.infections = d["infections"]
            self.shouts = d["shouts"] if "shouts" in d else np.zeros((0, 3), np.float32)
            hv = d["hive_visible"] if "hive_visible" in d else None
            self.hive_visible = (np.unpackbits(hv, axis=-1, count=self.grid.shape[1]).astype(bool)
                                 if hv is not None and hv.size else None)

    def __len__(self):
        return len(self.pos)                  # number of frames = steps + 1

    def frame(self, t):
        return Frame(self, t)


def load_episode(path):
    return Episode(path)