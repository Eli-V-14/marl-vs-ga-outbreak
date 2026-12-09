"""The zombie hive mind's view of the board.

The hive is one commander moving many pieces. It does NOT see the whole map: it sees the union of
what every zombie can see (vision radius + line of sight), remembers where humans were last seen,
and hears human shouts. Coordination between zombies is free and instant (they share one brain);
humans have to pay for coordination by shouting (see humans.py).

The board is a (C, H, W) float32 array in [0, 1], one channel per entry in CHANNELS.
"""
import numpy as np

from outbreak.vision import visible_tiles, disk_offsets

CHANNELS = [
    "walls",          # 1 = wall / impassable (the town layout is known to the hive)
    "visible",        # 1 = some zombie can see this tile right now (fog of war)
    "humans",         # humans visible right now (count per tile, capped at 1)
    "human_memory",   # where humans were last seen, decays when not refreshed
    "zombies",        # zombie count per tile / 3
    "noise",          # human shouts the hive heard, decays
    "horde",          # constant plane: fraction of all entities that are zombies
    "time",           # constant plane: t / max_steps
]
N_CHANNELS = len(CHANNELS)


class Hive:
    def __init__(self, cfg):
        """cfg: EnvConfig (uses zombie_vision, zombie_hearing, hive_memory_decay, noise_decay,
        full_observability, hive_memory, zombies_hear_shouts)."""
        self.cfg = cfg
        self.offsets = disk_offsets(cfg.zombie_vision)

    def reset(self, world):
        H, W = world.grid.shape
        self.walls = (~world.walkable).astype(np.float32)
        self.memory = np.zeros((H, W), np.float32)
        self.noise = np.zeros((H, W), np.float32)
        self.visible = np.zeros((H, W), bool)

    def hear(self, world, shouts):
        """Called every sim step. A zombie hears a shout if it is within the shout's radius
        (times cfg.zombie_hearing). The shouter's tile lights up on the noise channel."""
        if not self.cfg.zombies_hear_shouts or len(shouts["ids"]) == 0:
            return
        zpos = world.pos[world.is_zombie]
        if len(zpos) == 0:
            return
        spos = world.pos[shouts["ids"]]
        d = np.linalg.norm(spos[:, None, :] - zpos[None, :, :], axis=2)
        heard = (d <= shouts["radius"][:, None] * self.cfg.zombie_hearing).any(axis=1)
        for x, y in np.floor(spos[heard]).astype(int):
            self.noise[y, x] = 1.0

    def observe(self, world, max_steps):
        """Called at every hive decision. Updates fog/memory and returns the (C, H, W) board."""
        cfg = self.cfg
        H, W = world.grid.shape
        z = world.is_zombie
        if cfg.full_observability:
            self.visible = np.ones((H, W), bool)
        else:
            self.visible = visible_tiles(world.walkable, world.pos[z], cfg.zombie_vision, self.offsets)

        humans = np.zeros((H, W), np.float32)
        hp = np.floor(world.pos[~z]).astype(int)
        if len(hp):
            seen = self.visible[hp[:, 1], hp[:, 0]]
            np.add.at(humans, (hp[seen, 1], hp[seen, 0]), 1.0)
        humans = np.minimum(humans, 1.0)

        if cfg.hive_memory:
            self.memory *= cfg.hive_memory_decay
            self.memory[self.visible] = 0.0          # looked there: stale memories are cleared
            self.memory = np.maximum(self.memory, humans)
        else:
            self.memory[:] = 0.0

        zombies = np.zeros((H, W), np.float32)
        zp = np.floor(world.pos[z]).astype(int)
        np.add.at(zombies, (zp[:, 1], zp[:, 0]), 1.0)

        board = np.empty((N_CHANNELS, H, W), np.float32)
        board[0] = self.walls
        board[1] = self.visible
        board[2] = humans
        board[3] = self.memory
        board[4] = np.minimum(zombies / 3.0, 1.0)
        board[5] = self.noise
        board[6] = z.mean()
        board[7] = min(world.t / max_steps, 1.0)
        self.noise *= cfg.noise_decay
        return board
