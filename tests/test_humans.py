import numpy as np
from outbreak.sim import World, Config
from outbreak.humans import (GenomeHumans, decode, encode, random_genomes, N_GENES, GENE_NAMES,
                             held_out_opponents)


def open_world(n_humans, n_zombies):
    """World on an empty map so geometry is controlled by the test."""
    w = World(Config(n_humans=n_humans, n_zombies=n_zombies, n_buildings=0, zombie_spawn_min_dist=0))
    return w.reset(0)


def test_decode_encode_roundtrip():
    g = encode(flee=2.0, vision=10.0, shout_radius=5.0)
    vals = decode(g)
    assert np.isclose(vals["flee"], 2.0) and np.isclose(vals["vision"], 10.0)
    assert np.isclose(vals["shout_radius"], 5.0)
    assert set(vals) == set(GENE_NAMES)


def test_sighting_creates_memory_that_decays():
    w = open_world(1, 1)
    w.pos[0] = [10.5, 10.5]          # human
    w.pos[1] = [14.5, 10.5]          # zombie 4 tiles away
    brain = GenomeHumans([encode(vision=8, memory_halflife=10, shout_prob=0)])
    brain.reset(w)
    brain.act(w)
    assert brain.mem_conf[0, 1] == 1.0
    assert np.allclose(brain.mem_pos[0, 1], [14.5, 10.5])
    w.pos[1] = [40.5, 30.5]          # zombie leaves sight
    for _ in range(10):
        brain.act(w)
    assert np.isclose(brain.mem_conf[0, 1], 0.5, atol=0.02)   # one half-life
    assert np.allclose(brain.mem_pos[0, 1], [14.5, 10.5])     # still remembers where


def test_human_flees_remembered_zombie():
    w = open_world(1, 1)
    w.pos[0] = [20.5, 20.5]
    w.pos[1] = [24.5, 20.5]
    brain = GenomeHumans([encode(flee=0, memory_weight=3, wander=0, cohesion=0, separation=0,
                                 alignment=0, wall_avoid=0, vision=8, shout_prob=0)])
    brain.reset(w)
    brain.act(w)
    w.pos[1] = [50.5, 35.5]           # out of sight, memory says east
    dirs, _ = brain.act(w)
    assert dirs[0, 0] < 0             # moves west, away from the remembered spot


def test_shout_spreads_one_hop_per_step():
    # A sees the zombie; B is within A's shout range; C is within B's range but not A's
    w = open_world(3, 1)
    w.pos[:3] = [[10.5, 10.5], [16.5, 10.5], [22.5, 10.5]]
    w.pos[3] = [5.5, 10.5]             # zombie, only A can see it (vision 6)
    g = encode(vision=6, shout_prob=1.0, relay_prob=1.0, shout_radius=7, trust=1.0, memory_halflife=300)
    brain = GenomeHumans(np.tile(g, (3, 1)))
    brain.reset(w)
    dirs, shouts = brain.act(w)
    assert 0 in shouts["ids"]
    assert brain.mem_conf[1, 3] > 0.9 and brain.mem_conf[2, 3] == 0      # B heard, C not yet
    _, shouts = brain.act(w)
    assert 1 in shouts["ids"]                                             # B relays
    assert brain.mem_conf[2, 3] > 0.9                                     # now C knows


def test_no_comm_means_no_shouts():
    w = open_world(2, 1)
    w.pos[:3] = [[10.5, 10.5], [12.5, 10.5], [13.5, 10.5]]
    brain = GenomeHumans(np.tile(encode(shout_prob=1.0), (2, 1)), comm=False)
    brain.reset(w)
    _, shouts = brain.act(w)
    assert len(shouts["ids"]) == 0 and brain.mem_conf[1, 2] == 1.0       # still sees, but silent


def test_random_genomes_run_full_episode():
    w = World(Config(max_steps=200)).reset(3)
    brain = GenomeHumans(random_genomes(20, np.random.default_rng(0)))
    brain.reset(w)
    for _ in range(200):
        dirs, _ = brain.act(w)
        assert np.isfinite(dirs).all()
        w.step(np.where(w.is_zombie[:, None], 0.0, dirs))
    assert w.walkable_at(w.pos).all()


def test_held_out_suite_builds():
    for name, make in held_out_opponents(20).items():
        c = make()
        w = World(Config()).reset(1)
        c.reset(w)
        dirs, shouts = c.act(w)
        assert dirs.shape == w.pos.shape, name
