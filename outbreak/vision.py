"""Line of sight on the tile grid. Shared by zombie fog-of-war and human vision.

Everything is vectorized over pairs of points: walls block sight, the endpoints themselves don't
(so a zombie standing in a doorway can see out, and a wall tile can be "seen" as a wall).
"""
import numpy as np


def line_of_sight(walkable, a, b, step=0.25):
    """Bool per pair: True if the straight segment a[i] -> b[i] crosses no wall tile.

    walkable: (H, W) bool grid. a, b: (P, 2) positions in tile coords (x, y).
    Samples the segment every `step` tiles; the tiles containing a[i] and b[i] are not checked.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 2)
    if len(a) == 0:
        return np.zeros(0, dtype=bool)
    H, W = walkable.shape
    dist = np.linalg.norm(b - a, axis=1)
    n = max(2, int(np.ceil(dist.max() / step)) + 1)
    t = np.linspace(0.0, 1.0, n)[None, :, None]                    # (1, S, 1)
    pts = a[:, None, :] + t * (b - a)[:, None, :]                   # (P, S, 2)
    ix = np.floor(pts[..., 0]).astype(int)
    iy = np.floor(pts[..., 1]).astype(int)
    inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    ok = np.zeros(ix.shape, dtype=bool)
    ok[inside] = walkable[iy[inside], ix[inside]]
    # don't test the endpoint tiles
    ax, ay = np.floor(a[:, 0]).astype(int), np.floor(a[:, 1]).astype(int)
    bx, by = np.floor(b[:, 0]).astype(int), np.floor(b[:, 1]).astype(int)
    endpoint = ((ix == ax[:, None]) & (iy == ay[:, None])) | ((ix == bx[:, None]) & (iy == by[:, None]))
    return (ok | endpoint).all(axis=1)


def disk_offsets(radius):
    """Integer tile offsets (dx, dy) with |offset| <= radius. Precompute once per radius."""
    r = int(np.ceil(radius))
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    keep = dx ** 2 + dy ** 2 <= radius ** 2
    return np.stack([dx[keep], dy[keep]], axis=1)


def visible_tiles(walkable, viewers, radius, offsets=None):
    """(H, W) bool mask of tiles any viewer can see within `radius` with line of sight."""
    H, W = walkable.shape
    mask = np.zeros((H, W), dtype=bool)
    viewers = np.asarray(viewers, dtype=np.float64).reshape(-1, 2)
    if len(viewers) == 0:
        return mask
    if offsets is None:
        offsets = disk_offsets(radius)
    base = np.floor(viewers).astype(int)                            # (V, 2)
    tiles = base[:, None, :] + offsets[None, :, :]                  # (V, O, 2)
    tiles = tiles.reshape(-1, 2)
    src = np.repeat(viewers, len(offsets), axis=0)
    inside = (tiles[:, 0] >= 0) & (tiles[:, 0] < W) & (tiles[:, 1] >= 0) & (tiles[:, 1] < H)
    tiles, src = tiles[inside], src[inside]
    # a tile is visible if ANY viewer sees it: test every (viewer, tile) pair
    seen = line_of_sight(walkable, src, tiles + 0.5)
    hit = tiles[seen]
    mask[hit[:, 1], hit[:, 0]] = True
    return mask


def pairwise_visible(walkable, src, dst, radius):
    """(S, D) bool: src[i] sees dst[j] (within radius per src, or a scalar, and with line of sight)."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    out = np.zeros((len(src), len(dst)), dtype=bool)
    if len(src) == 0 or len(dst) == 0:
        return out
    radius = np.broadcast_to(np.asarray(radius, dtype=np.float64), (len(src),))
    d = np.linalg.norm(src[:, None, :] - dst[None, :, :], axis=2)
    cand = d <= radius[:, None]
    i, j = np.nonzero(cand)
    if len(i):
        out[i, j] = line_of_sight(walkable, src[i], dst[j])
    return out
