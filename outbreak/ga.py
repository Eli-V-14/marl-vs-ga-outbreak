"""Genetic algorithm over human genomes (see humans.GENES).

Each individual is one human. To evaluate a population, it is shuffled into groups of n_humans,
each group plays an episode together against a frozen zombie policy, and an individual's fitness
is the fraction of the episode it survived. This repeats over `episodes_per_eval` shuffles/seeds
and is averaged, which reduces spawn-location and teammate noise.
"""
from dataclasses import dataclass
import numpy as np

from outbreak.humans import GenomeHumans, random_genomes, N_GENES


@dataclass
class GAConfig:
    pop_size: int = 40
    elite: int = 2
    tournament: int = 3
    crossover_rate: float = 0.9
    blx_alpha: float = 0.3          # BLX-alpha blend crossover
    mutation_rate: float = 0.2      # per gene
    mutation_sigma: float = 0.1     # in normalized [0, 1] gene space
    episodes_per_eval: int = 3

    @classmethod
    def from_dict(cls, d):
        return cls(**(d or {}))


class GeneticAlgorithm:
    def __init__(self, cfg=None, seed=0, population=None):
        self.cfg = cfg or GAConfig()
        self.rng = np.random.default_rng(seed)
        self.population = (np.asarray(population, float) if population is not None
                           else random_genomes(self.cfg.pop_size, self.rng))
        self.generation = 0

    def sample_group(self, n):
        """n genomes drawn without replacement (with replacement if the population is smaller)."""
        P = len(self.population)
        idx = self.rng.choice(P, size=n, replace=n > P)
        return self.population[idx]

    def _tournament(self, fitness):
        k = self.rng.choice(len(fitness), size=self.cfg.tournament, replace=False)
        return k[np.argmax(fitness[k])]

    def next_generation(self, fitness):
        c, pop = self.cfg, self.population
        fitness = np.asarray(fitness, float)
        order = np.argsort(-fitness)
        children = [pop[i].copy() for i in order[:c.elite]]
        while len(children) < len(pop):
            a, b = pop[self._tournament(fitness)], pop[self._tournament(fitness)]
            if self.rng.random() < c.crossover_rate:
                lo, hi = np.minimum(a, b), np.maximum(a, b)
                span = hi - lo
                child = self.rng.uniform(lo - c.blx_alpha * span, hi + c.blx_alpha * span)
            else:
                child = a.copy()
            mut = self.rng.random(N_GENES) < c.mutation_rate
            child[mut] += self.rng.normal(0.0, c.mutation_sigma, size=mut.sum())
            children.append(np.clip(child, 0.0, 1.0))
        self.population = np.array(children)
        self.generation += 1
        return self.population


def evaluate_population(population, env, zombie_policy, seeds, rng, reps=1, comm=True):
    """Fitness (mean fraction of episode survived) per individual.

    Each of `reps` rounds reshuffles the population into groups. seeds: iterator of episode seeds. Uses env.cfg.sim.n_humans per episode; if the population
    doesn't divide evenly, the last group is padded with random extra individuals whose results
    are not counted for them. Returns (fitness (P,), list of episode summaries)."""
    P = len(population)
    n = env.cfg.sim.n_humans
    max_steps = env.cfg.sim.max_steps
    total = np.zeros(P)
    count = np.zeros(P)
    episodes = []
    for _ in range(reps):
        order = rng.permutation(P)
        n_groups = int(np.ceil(P / n))
        for gi in range(n_groups):
            members = order[gi * n:(gi + 1) * n]
            real = len(members)
            if real < n:
                members = np.concatenate([members, rng.choice(P, size=n - real)])
            env.set_humans(GenomeHumans(population[members], comm=comm))
            state = env.reset(next(seeds))
            while True:
                state, _, term, trunc, _ = env.step(zombie_policy(state, env))
                if term or trunc:
                    break
            turned = env.world.turned_at[:n]
            survived = np.where(turned < 0, env.world.t, turned) / max_steps
            np.add.at(total, members[:real], survived[:real])
            np.add.at(count, members[:real], 1)
            episodes.append(env.episode_summary())
    return total / np.maximum(count, 1), episodes


def evaluate(ga, env, zombie_policy, seeds, comm=True):
    """Evaluate ga.population over cfg.episodes_per_eval shuffles. Returns (fitness, episodes)."""
    return evaluate_population(ga.population, env, zombie_policy, seeds, ga.rng,
                               reps=ga.cfg.episodes_per_eval, comm=comm)
