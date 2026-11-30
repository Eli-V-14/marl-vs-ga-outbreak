"""Watch a hive play live, with the hive's fog of war shaded and human shouts drawn as rings.

    python -m scripts.watch --model runs/coevo_s0/zombies_final.pt --humans huddlers
    python -m scripts.watch --model greedy --humans pop:runs/coevo_s0/humans_final.npy

--humans: a held-out name (huddlers, loners, town_criers, silent_watch, wanderers, flee_straight,
random_walk) or pop:<file.npy>.
Controls: SPACE pause, R next seed, F toggle fog, UP/DOWN speed, ESC quit.
"""
import argparse
from pathlib import Path
import pygame

from outbreak.config import load_config, build
from outbreak.env import OutbreakEnv
from outbreak.evaluate import zombie_policy, opponent_suite
from outbreak.render import Renderer


class _ShoutTap:
    """Stands in for a recorder: collects the shouts of each sim step so they can be drawn."""
    def __init__(self):
        self.shouts = []

    def record(self, info):
        s = info["shouts"]
        self.shouts += [(0, i, r) for i, r in zip(s["ids"], s["radius"])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="greedy")
    p.add_argument("--humans", default="flee_straight")
    p.add_argument("--config", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=int, default=30)
    args = p.parse_args()

    env_cfg, _, _ = build(load_config(args.config))
    pops = [args.humans[4:]] if args.humans.startswith("pop:") else []
    suite = opponent_suite(env_cfg.sim.n_humans, pops)
    key = f"pop:{Path(pops[0]).stem}" if pops else args.humans
    env = OutbreakEnv(env_cfg, suite[key]())
    make_policy = zombie_policy(args.model)

    seed = args.seed
    policy, state = make_policy(), env.reset(seed)
    renderer = Renderer(env.world)
    clock = pygame.time.Clock()
    paused, done, fog, speed = False, False, True, 1
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_f:
                    fog = not fog
                elif e.key == pygame.K_r:
                    seed += 1
                    env.set_humans(suite[key]())
                    policy, state, done = make_policy(), env.reset(seed), False
                elif e.key == pygame.K_UP:
                    speed = min(speed * 2, 32)
                elif e.key == pygame.K_DOWN:
                    speed = max(speed // 2, 1)

        tap = _ShoutTap()
        if not paused and not done:
            env.recorder = tap
            for _ in range(speed):
                state, _, term, trunc, _ = env.step(policy(state, env))
                if term or trunc:
                    done = True
                    break
            env.recorder = None
        w = env.world
        w.hive_visible = env.hive.visible
        w.shouts = tap.shouts
        status = "done - R for next" if done else ("paused" if paused else f"x{speed}")
        renderer.draw(w, status, fog=fog)
        clock.tick(args.fps)
    renderer.close()


if __name__ == "__main__":
    main()
