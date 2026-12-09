import numpy as np
from outbreak.vision import line_of_sight, visible_tiles, pairwise_visible


def wall_grid():
    # 10x10 open grid with a vertical wall at column 5, rows 0..8 (gap at row 9)
    walk = np.ones((10, 10), dtype=bool)
    walk[0:9, 5] = False
    return walk


def test_wall_blocks_sight():
    walk = wall_grid()
    assert not line_of_sight(walk, [[2.5, 4.5]], [[8.5, 4.5]])[0]
    assert line_of_sight(walk, [[2.5, 4.5]], [[4.5, 4.5]])[0]
    assert line_of_sight(walk, [[2.5, 9.5]], [[8.5, 9.5]])[0]     # through the gap


def test_wall_tile_itself_is_visible():
    walk = wall_grid()
    mask = visible_tiles(walk, [[2.5, 4.5]], radius=5)
    assert mask[4, 5]           # the wall you're looking at
    assert not mask[4, 7]       # behind it
    assert mask[4, 2]           # your own tile


def test_pairwise_respects_radius_and_walls():
    walk = wall_grid()
    src = [[2.5, 4.5]]
    dst = [[3.5, 4.5], [8.5, 4.5], [2.5, 0.5]]
    vis = pairwise_visible(walk, src, dst, radius=3.5)
    assert vis.tolist() == [[True, False, False]]   # near; behind wall; out of range (4 tiles)
