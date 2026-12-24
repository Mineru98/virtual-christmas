"""Layout, height field and mesh helpers of the village ground and forest (Blender 5.3, headless).

Coordinates are Blender metres of the village: +Y north, +Z up. Positions follow section 4 of asset-contract.md.
"""
import math
import os
import sys

import bmesh
import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import materials
from common import normalize, smoothstep

SEED = 20261224
TAU = 2 * math.pi

# ---------------------------------------------------------------- layout
PLAZA_R = 16.0
WALK_R = 32.0
TERRAIN_R = 60.0
BUILDINGS = {   # centre, width, depth; every front faces the plaza centre
    "church": ((-8, 27), 7, 11),
    "cottage-a": ((6, 26), 7, 6),
    "cottage-b": ((17, 21), 6.5, 6),
    "cottage-c": ((-26, 9), 6.5, 6),
    "cottage-d": ((-27, -5), 6, 5.5),
    "shop-bakery": ((25, 10), 7, 6),
    "shop-toy": ((-19, 20), 7, 6),
    "stall-a": ((-9.5, 14), 3, 2),
    "stall-b": ((10, 14), 3, 2),
}
RINK_C, RINK_R = np.array([21.0, -11.0]), np.array([8.5, 6.5])
RINK_GATE = np.array([12.74, -9.45])      # middle of the entrance, on the ice edge
FIRE = np.array([-16.0, -9.0])
WALLS = [np.array([-5.0, -20.0]), np.array([5.0, -20.0])]
LAMPS = [np.array([14.5 * math.cos(math.radians(22.5 + 45 * k)), 14.5 * math.sin(math.radians(22.5 + 45 * k))]) for k in range(8)]
SWITCHES = {"left": np.array([-5.2, -4.2]), "right": np.array([5.2, -4.2])}
SNOWMAN, LANTERN = np.array([-9.5, -14.5]), np.array([9.5, -18.5])
CLEAR_R = 2.2
BENCH_DIST = 2.2
BENCH_ANGLES = [math.atan2(FIRE[1], FIRE[0]) + math.radians(a) for a in (-42, 42)]  # the plaza stays open to view
BENCHES = [FIRE + BENCH_DIST * np.array([math.cos(a), math.sin(a)]) for a in BENCH_ANGLES]


def door(name):
    """Middle of the front wall and the unit vector towards the plaza centre."""
    c, _, depth = BUILDINGS[name]
    c = np.array(c, float)
    d = -c / np.linalg.norm(c)
    return c + d * depth / 2, d


def _paths():
    """Trodden paths as (polyline, half width)."""
    out = {}
    for name in BUILDINGS:
        p, d = door(name)
        if name.startswith("stall"):
            continue
        side = np.array([-d[1], d[0]])
        far = p + d * -0.3
        near = p + d * (np.linalg.norm(p) - 12.3)
        bend = {"church": 0.35, "cottage-a": -0.45, "cottage-b": 0.55, "cottage-c": -0.75, "cottage-d": 0.5,
                "shop-bakery": 2.3, "shop-toy": -0.5}[name]
        # the bend keeps the mouth of the path clear of the lamp posts
        near = near + side * bend
        t = np.linspace(0, 1, 9)[:, None]
        w = np.sin(t * math.pi) * 0.22 * (1 if bend > 0 else -1)
        line = far + (near - far) * (t * t * (3 - 2 * t) * 0.35 + t * 0.65) + side * w
        if name == "church":            # the open porch stands on trodden snow, otherwise the snow would lie level with its floor
            line = np.concatenate([[p + d * -3.4], line])
        out[name] = (line, 1.25 if name == "church" else 0.95)
    return out


PATHS = _paths()
FIRE_PATH = (np.array([[-10.8, -6.4], [-14.0, -8.0], [-16.0, -9.0]]), 0.9)
LANES = {   # where people cross the plaza: polyline, half width, strength
    "spawn": (np.array([[0.2, -15.4], [-0.3, -10.0], [0.0, -4.0]]), 1.8, 1.25),
    "rink": (np.array([[12.6, -9.4], [8.2, -6.6], [4.0, -3.0]]), 1.1, 0.8),
    "fire": (np.array([[-13.4, -7.5], [-8.6, -5.4], [-3.6, -2.4]]), 1.0, 0.75),
    "switches": (np.array([[-5.2, -5.2], [0.0, -6.0], [5.2, -5.2]]), 0.9, 0.7),
}
for _n, (_p, _w) in PATHS.items():
    _q = _p[-1] / np.linalg.norm(_p[-1])
    LANES[_n] = (np.array([_p[-1] + _q * 0.4, _q * 8.5 + np.array([-_q[1], _q[0]]) * 0.5, _q * 3.6]), 1.1, 1.05)
for _n in ("stall-a", "stall-b"):
    _p, _d = door(_n)
    LANES[_n] = (np.array([_p + _d * 0.2, _p + _d * 4.5, _p + _d * 11.0]), 1.2, 0.85)


# ---------------------------------------------------------------- fields
class Noise:
    """Gradient noise in two dimensions, roughly -1..1, one unit per cell."""

    def __init__(self, seed):
        rng = np.random.default_rng([SEED, seed])
        self.perm = np.concatenate([rng.permutation(512)] * 2)
        a = rng.uniform(0, TAU, 512)
        self.grad = np.stack([np.cos(a), np.sin(a)], -1)
        self.shift = rng.uniform(0, 200, 2)

    def __call__(self, x, y, size=1.0, octaves=1, gain=0.5):
        x, y = np.asarray(x, float), np.asarray(y, float)
        total, amp, norm = 0.0, 1.0, 0.0
        for o in range(octaves):
            k = 2.0 ** o / size
            total = total + amp * self._one(x * k + self.shift[0] + 17.3 * o, y * k + self.shift[1] - 9.1 * o)
            norm += amp
            amp *= gain
        return total / norm * 1.5

    def _one(self, x, y):
        xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - xi, y - yi
        u, v = fx ** 3 * (fx * (fx * 6 - 15) + 10), fy ** 3 * (fy * (fy * 6 - 15) + 10)

        def corner(i, j):
            g = self.grad[self.perm[self.perm[(xi + i) & 511] + ((yi + j) & 511)]]
            return g[..., 0] * (fx - i) + g[..., 1] * (fy - j)
        a = corner(0, 0) * (1 - u) + corner(1, 0) * u
        b = corner(0, 1) * (1 - u) + corner(1, 1) * u
        return a * (1 - v) + b * v


N_COVER, N_FINE, N_FIELD, N_TONE, N_BERM, N_RISE, N_WARP_U, N_WARP_V, N_STONE = (Noise(i) for i in range(1, 10))


def polyline_distance(x, y, line):
    d = np.full(np.shape(x), 1e9)
    for a, b in zip(line[:-1], line[1:]):
        e = b - a
        t = np.clip(((x - a[0]) * e[0] + (y - a[1]) * e[1]) / (e @ e), 0, 1)
        d = np.minimum(d, np.hypot(x - a[0] - t * e[0], y - a[1] - t * e[1]))
    return d


def point_distance(x, y, p):
    return np.hypot(np.asarray(x) - p[0], np.asarray(y) - p[1])


def rink_distance(x, y):
    """Signed distance to the ice edge, exact near the edge, negative on the ice."""
    u, v = (np.asarray(x) - RINK_C[0]) / RINK_R[0], (np.asarray(y) - RINK_C[1]) / RINK_R[1]
    q = np.maximum(np.hypot(u, v), 1e-6)
    return (q - 1) * q / np.maximum(np.hypot(u / RINK_R[0], v / RINK_R[1]), 1e-6)


def gate(x, y):
    """1 in the entrance of the rink, 0 beside it."""
    return 1 - smoothstep(1.65, 2.35, point_distance(x, y, RINK_GATE))


def path_rails(step=0.78):
    """Vertex rows on both sides of every path: the trodden floor and the lip of the snow beside it."""
    out = []
    for line, half in PATHS.values():
        seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
        at = np.concatenate([[0], np.cumsum(seg)])
        n = round(at[-1] / step)
        for i in range(n + 1):
            q = at[-1] * i / n
            p = np.array([np.interp(q, at, line[:, k]) for k in (0, 1)])
            f = np.array([np.interp(q + 0.3, at, line[:, k]) - np.interp(q - 0.3, at, line[:, k]) for k in (0, 1)])
            s = np.array([-f[1], f[0]]) / np.hypot(*f)
            for side in (-1, 1):
                for off in (half - 0.30, half + 0.32):
                    e = p + s * side * off
                    e = e - s * side * 0.16 * N_FINE(e[0], e[1], 2.4)
                    if np.hypot(*e) > 14.6:
                        out.append(e)
    return np.array(out)


def trodden_from(r):
    """Paths keep their packed snow up to the bare stones."""
    return smoothstep(12.3, 13.3, r)


def path_mask(x, y):
    """1 on the trodden snow of a path, 0 off it."""
    m = np.zeros(np.shape(x))
    wob = 0.16 * N_FINE(x, y, 2.4)
    for line, half in [*PATHS.values(), FIRE_PATH]:
        m = np.maximum(m, 1 - smoothstep(half - 0.28, half + 0.30, polyline_distance(x, y, line) + wob))
    m = np.maximum(m, 1 - smoothstep(2.5, 3.3, point_distance(x, y, FIRE) + 2 * wob))
    m = np.maximum(m, gate(x, y) * (rink_distance(x, y) < 1.8))
    return m


def cover(x, y):
    """Snow cover of the plaza: positive where snow lies on the stones. Roughly metres to the edge."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = np.hypot(x, y)
    s = 0.10 + 0.95 * N_COVER(x, y, 4.2) + 0.72 * N_FINE(x, y, 1.6) + 0.42 * N_FINE(x + 40, y, 0.85)
    s += 0.55 * smoothstep(7, 14, r) - 0.95 * (1 - smoothstep(2.4, 6.0, r))
    for line, half, k in LANES.values():
        s -= 0.80 * k * np.exp(-(polyline_distance(x, y, line) / half) ** 2)
    for p in LAMPS:
        s += 0.75 * np.exp(-(point_distance(x, y, p) / 0.7) ** 2)
    for p in SWITCHES.values():            # nobody walks through the boxes
        s += 1.5 * np.exp(-(point_distance(x, y, p + [0, 0.05]) / 0.72) ** 2)
    s += 3.2 * smoothstep(14.9, 16.0, r + 0.35 * N_FINE(x, y, 3.0))
    s += 3.0 * (1 - smoothstep(1.3, 2.6, rink_distance(x, y)))
    return s


def edge_distance(x, y):
    """Metres to the nearest edge of the snow cover, to first order."""
    e = 0.05
    gx = (cover(x + e, y) - cover(x - e, y)) / (2 * e)
    gy = (cover(x, y + e) - cover(x, y - e)) / (2 * e)
    s = cover(x, y)
    return s / np.maximum(np.hypot(gx, gy), 0.45)


def openings(x, y):
    """0 where banks of cleared snow would stand in the way, 1 elsewhere."""
    m = 1.0
    for line, half in [*PATHS.values(), FIRE_PATH]:
        m = m * smoothstep(half + 0.25, half + 1.2, polyline_distance(x, y, line))
    for line, half, _ in (LANES["spawn"], LANES["stall-a"], LANES["stall-b"]):
        m = m * smoothstep(half + 0.3, half + 1.5, polyline_distance(x, y, line))
    for p, rad in [(SNOWMAN, 3.0), (LANTERN, 3.0), (FIRE, 3.6), (WALLS[0], 2.4), (WALLS[1], 2.4)]:
        m = m * smoothstep(rad, rad + 1.0, point_distance(x, y, p))
    for p in LAMPS:
        m = m * smoothstep(0.35, 1.0, point_distance(x, y, p))
    for name in BUILDINGS:                      # nothing piles up against a front
        c, w, d = BUILDINGS[name]
        m = m * smoothstep(max(w, d) * 0.5 + 0.2, max(w, d) * 0.5 + 1.0, point_distance(x, y, c))
    return m


def stone_height(x, y):
    """Settled paving: a centimetre of unevenness that dies out at the rim."""
    r = np.hypot(x, y)
    return 0.011 * N_STONE(x, y, 5.5) * (1 - smoothstep(13.0, 15.0, r)) * smoothstep(1.6, 3.0, r)


def plaza_bank(x, y):
    r = np.hypot(x, y)
    a = np.arctan2(y, x)
    ring = 16.75 + 0.45 * N_BERM(np.cos(a) * 6, np.sin(a) * 6, 1.6)
    size = np.clip(0.62 + 0.75 * N_BERM(x, y, 3.4), 0.12, 1.0)
    d = r - ring
    prof = np.exp(-(d / np.where(d < 0, 0.50, 0.75)) ** 2)
    return 0.23 * size * prof * openings(x, y) * smoothstep(1.6, 2.6, rink_distance(x, y))


def rink_bank(x, y):
    d = rink_distance(x, y)
    size = np.clip(0.80 + 0.45 * N_BERM(x, y, 2.6), 0.45, 1.0)
    crest = 0.62 + 0.16 * N_FINE(x, y, 2.2)
    prof = np.where(d < crest, smoothstep(-0.12, crest, d), np.exp(-((d - crest) / 0.62) ** 2))
    return 0.25 * size * prof * (1 - gate(x, y))


# ---------------------------------------------------------------- footprints
TRACKS = [   # single walkers: polyline, stride
    [(-3.6, -16.6), (-2.1, -13.2), (-1.9, -10.2), (-3.4, -6.6)],
    [(3.3, -16.9), (1.5, -13.9), (0.7, -11.2), (1.6, -8.0)],
    [(-6.8, -11.4), (-2.6, -12.0), (0.9, -12.9), (6.0, -11.2), (11.4, -9.8)],
    [(-1.2, -16.0), (-0.2, -14.2), (0.5, -11.6)],
    [(2.6, -20.4), (0.2, -17.6), (0.3, -15.2)],
    [(1.4, -16.4), (0.1, -13.4), (-1.0, -11.4), (-1.6, -8.6)],
    [(-4.4, -13.6), (-1.4, -11.5), (2.4, -10.3), (5.0, -7.4)],
    [(3.4, -12.2), (0.2, -10.7), (-3.4, -10.6), (-6.4, -7.0)],
    [(-2.7, -19.6), (-2.2, -17.2), (-0.9, -15.4)],
    [(-13.2, -6.4), (-9.6, -7.2), (-6.0, -8.6), (-3.2, -9.4)],
    [(11.8, -7.6), (9.4, -3.0), (10.4, 1.6), (13.6, 3.6)],
    [(-13.6, 5.0), (-10.6, 2.0), (-9.4, -2.0), (-6.4, -5.2)],
    [(4.6, 15.0), (5.8, 11.0), (8.6, 9.2), (9.0, 12.2)],
    [(-3.6, 14.4), (-5.8, 10.2), (-9.0, 11.6)],
]
_PRINTS = None


def prints():
    """Footprints on lying snow: x, y, heading, side. Fixed by the seed."""
    global _PRINTS
    if _PRINTS is None:
        rng = np.random.default_rng([SEED, 50])
        out = []
        for line in TRACKS:
            line = np.array(line, float)
            seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
            at = np.concatenate([[0], np.cumsum(seg)])
            q, side = rng.uniform(0, 0.4), 1
            while q < at[-1]:
                p = np.array([np.interp(q, at, line[:, k]) for k in (0, 1)])
                f = np.array([np.interp(q + 0.5, at, line[:, k]) - np.interp(q - 0.5, at, line[:, k]) for k in (0, 1)])
                h = math.atan2(f[1], f[0]) + rng.normal(0, 0.08) + side * 0.12
                p = p + side * 0.095 * np.array([-math.sin(h), math.cos(h)]) + rng.normal(0, 0.022, 2)
                q += 0.56 * rng.uniform(0.88, 1.12)
                side = -side
                r = np.hypot(*p)
                if cover(*p) < 0.16 or path_mask(*p) * (r > 12.3) > 0.05 or r > 24 or rink_distance(*p) < 0.6:
                    continue
                if any(point_distance(*p, c) < rad for c, rad in ((SNOWMAN, 2.4), (LANTERN, 2.4))):
                    continue
                if min(point_distance(*p, c) for c in [*LAMPS, *SWITCHES.values()]) < 0.8 or plaza_bank(*p) > 0.05:
                    continue
                if any(math.hypot(p[0] - o[0], p[1] - o[1]) < 0.34 for o in out):
                    continue
                out.append((p[0], p[1], h, side))
        _PRINTS = np.array(out)
    return _PRINTS


PRINT_LEN, PRINT_WID = 0.150, 0.066      # half sizes of a boot sole


def print_ring(k, n, phase=0.0):
    """Outline of a boot sole scaled by k, broader at the toes."""
    a = (np.arange(n) + phase) / n * TAU
    u = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.8
    v = np.sin(a) * (0.94 + 0.14 * u)
    return np.stack([u * PRINT_LEN * k, v * PRINT_WID * k], -1)


def footprints(x, y):
    """Depth of the prints and a 0..1 mask of their floor."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    depth, floor = np.zeros(np.shape(x)), np.zeros(np.shape(x))
    for px, py, h, _ in prints():
        dx, dy = x - px, y - py
        near = (np.abs(dx) < 0.3) & (np.abs(dy) < 0.3)
        if not np.any(near):
            continue
        u = (dx * math.cos(h) + dy * math.sin(h)) / PRINT_LEN
        v = (-dx * math.sin(h) + dy * math.cos(h)) / PRINT_WID / (0.94 + 0.14 * np.clip(u, -1, 1))
        q = np.hypot(u, v)
        depth = depth + (0.034 * (1 - smoothstep(0.70, 1.12, q)) - 0.003 * np.exp(-((q - 1.32) / 0.22) ** 2)) * near
        floor = np.maximum(floor, (1 - smoothstep(0.7, 1.15, q)) * near)
    return depth, floor


def ground_height(x, y, with_prints=True):
    """Height of the snow surface. Below stone_height() the stones of the plaza show."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = np.hypot(x, y)
    s = cover(x, y)
    t = 0.040 * np.tanh(3.6 * s) + 0.016 * np.exp(-((s - 0.40) / 0.24) ** 2) + 0.011 * N_FINE(x, y, 1.15) * smoothstep(0.1, 0.5, s)
    plaza = stone_height(x, y) + t
    field = 0.0475 + 0.005 * N_FIELD(x, y, 6.0, 2)
    out = smoothstep(15.2, 16.6, r)
    z = plaza * (1 - out) + field * out
    m = path_mask(x, y) * trodden_from(r)
    z = z * (1 - m) + (stone_height(x, y) + 0.007 + 0.002 * N_FINE(x, y, 0.8)) * m
    z = z + 0.007 * np.exp(-((m - 0.35) / 0.2) ** 2) * (r > 14)          # snow pushed aside by the feet
    z = np.clip(z, -0.056, 0.057)
    if with_prints:
        floor = np.minimum(z, stone_height(x, y) + 0.004)          # a thin packed layer stays under the boot
        z = np.where(r < PLAZA_R + 0.5, np.maximum(z - footprints(x, y)[0], floor), z - footprints(x, y)[0])
    z = z + plaza_bank(x, y) + rink_bank(x, y)
    # the snow creeps over the rim of the ice and ends in an uneven line
    d = rink_distance(x, y) + 0.12 + 0.13 * N_FINE(x, y, 1.1)
    z = np.where(d < 0.3, z * smoothstep(0.0, 0.3, d) - 0.035 * (1 - smoothstep(-0.2, 0.0, d)), z)
    q = np.maximum(r - WALK_R - 1.9, 0) / (TERRAIN_R - WALK_R - 1.9)      # one mesh cell beyond the walkable ground
    z = z + 4.6 * q ** 1.55 + (0.55 * N_RISE(x, y, 13.0, 2) + 0.12 * N_FIELD(x, y, 4.0)) * smoothstep(0.02, 0.5, q)
    return z


def cover_edges(step=0.20, cell=0.06, shortest=0.75):
    """Closed lines where the snow surface meets the paving."""
    g = np.arange(-15.9, 15.9 + cell, cell)
    X, Y = np.meshgrid(g, g, indexing="ij")
    L = ground_height(X, Y, False) - stone_height(X, Y)
    return level_lines(g, g, np.where((np.hypot(X, Y) > 15.8) | (rink_distance(X, Y) < 1.0), 0.05, L), step, shortest)


def shore_line(step=0.40, cell=0.06):
    """Closed line where the snow surface meets the ice."""
    gx = np.arange(RINK_C[0] - 9.4, RINK_C[0] + 9.4, cell)
    gy = np.arange(RINK_C[1] - 7.4, RINK_C[1] + 7.4, cell)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    d = rink_distance(X, Y)
    return level_lines(gx, gy, np.where(d > 0.35, 0.05, np.where(d < -0.32, -0.05, ground_height(X, Y, False))), step)


def level_lines(gx, gy, L, step, shortest=1.3):
    """Closed zero lines of a sampled field, resampled to equal steps."""
    L = np.where(L == 0, 1e-9, L)
    S = L > 0
    # crossing of every grid edge, keyed by its lower corner and direction
    link = {}

    def join(a, b):
        link.setdefault(a, []).append(b)
        link.setdefault(b, []).append(a)
    mixed = (S[:-1, :-1] != S[1:, :-1]) | (S[:-1, :-1] != S[:-1, 1:]) | (S[:-1, :-1] != S[1:, 1:])
    for i, j in zip(*np.nonzero(mixed)):
        c = [S[i, j], S[i + 1, j], S[i + 1, j + 1], S[i, j + 1]]
        e = [(i, j, 0), (i + 1, j, 1), (i, j + 1, 0), (i, j, 1)]
        cut = [e[k] for k in range(4) if c[k] != c[(k + 1) % 4]]
        if len(cut) == 2:
            join(*cut)
        else:                                   # saddle: keep both snow corners apart
            pairs = ((3, 0), (1, 2)) if c[0] else ((0, 1), (2, 3))
            for a, b in pairs:
                join(e[a], e[b])

    def position(k):
        i, j, d = k
        i2, j2 = (i + 1, j) if d == 0 else (i, j + 1)
        t = L[i, j] / (L[i, j] - L[i2, j2])
        return (gx[i] + (gx[i2] - gx[i]) * t, gy[j] + (gy[j2] - gy[j]) * t)
    lines, seen = [], set()
    for start in sorted(link):
        if start in seen:
            continue
        chain, prev, cur = [], None, start
        while cur not in seen:
            seen.add(cur)
            chain.append(position(cur))
            nxt = [n for n in link[cur] if n != prev and n not in seen]
            prev = cur
            if not nxt:
                break
            cur = nxt[0]
        p = np.array(chain)
        q = np.concatenate([p, p[:1]])
        at = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        if at[-1] < shortest:
            continue
        n = max(6, round(at[-1] / step))
        w = np.arange(n) / n * at[-1]
        lines.append(np.stack([np.interp(w, at, q[:, 0]), np.interp(w, at, q[:, 1])], -1))
    return lines


# ---------------------------------------------------------------- texture mapping of wide surfaces
def snow_uv(x, y):
    """Metric mapping, turned and gently bent so that repeats never line up."""
    a = 0.41
    u, v = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)
    u = u + 0.85 * N_WARP_U(x, y, 11.0)
    v = v + 0.85 * N_WARP_V(x, y, 11.0)
    return np.stack([u, v], -1) / materials.TILE["snow"]


# ---------------------------------------------------------------- mesh assembly
class Part:
    """Collects geometry of one object. UVs are metres / TILE, colours are linear multipliers per face corner."""

    def __init__(self, material):
        self.material = material
        self.tile = materials.TILE[material] or 1.0
        self.V, self.F, self.UV, self.C, self.D, self.S = [], [], [], [], [], []
        self.n = 0

    def add(self, verts, faces, uv=None, col=(1, 1, 1), density=1.0, smooth=True):
        """uv: per face list of corner UVs, or None for box projection.
        col: one colour, per vertex colours, or a function (vertices, face normals) -> per face colours."""
        verts = np.asarray(verts, float)
        base = self.n
        self.V.append(verts)
        self.n += len(verts)
        col = np.asarray(col, float)
        dens = np.broadcast_to(np.asarray(density, float), (len(faces),))
        smo = np.broadcast_to(np.asarray(smooth, bool), (len(faces),))
        for i, f in enumerate(faces):
            f = list(f)
            self.F.append([base + k for k in f])
            self.UV.append(np.asarray(uv[i], float) if uv is not None else self.box_uv(verts[f]))
            self.C.append(np.broadcast_to(col, (len(f), 3)) if col.ndim == 1 else col[f])
            self.D.append(dens[i])
            self.S.append(smo[i])

    def box_uv(self, p):
        n = np.cross(p[1] - p[0], p[2] - p[0]) if len(p) == 3 else np.cross(p[2] - p[0], p[3] - p[1])
        k = int(np.abs(n).argmax())
        s = 1.0 if n[k] >= 0 else -1.0
        q = {0: np.stack([p[:, 1] * s, p[:, 2]], -1), 1: np.stack([-p[:, 0] * s, p[:, 2]], -1),
             2: np.stack([p[:, 0] * s, p[:, 1]], -1)}[k]
        return q / self.tile

    def build(self, name, collection, part=None, sharp_angle=None, weld=True):
        me = bpy.data.meshes.new(name)
        V = np.concatenate(self.V)
        used = np.unique([k for f in self.F for k in f])          # profiles may leave rings without faces
        index = np.full(len(V), -1)
        index[used] = np.arange(len(used))
        me.from_pydata(V[used].tolist(), [], [[int(index[k]) for k in f] for f in self.F])
        me.uv_layers.new(name="uv0").uv.foreach_set("vector", np.concatenate(self.UV).astype(np.float32).ravel())
        c = np.concatenate(self.C)
        rgba = np.concatenate([np.clip(c, 0, 1), np.ones((len(c), 1))], 1).astype(np.float32)
        att = me.color_attributes.new(materials.COL, "FLOAT_COLOR", "CORNER")
        att.data.foreach_set("color", rgba.ravel())
        me.color_attributes.active_color = att
        me.color_attributes.render_color_index = me.color_attributes.find(materials.COL)
        dens = me.attributes.new("lm-density", "FLOAT", "FACE")
        dens.data.foreach_set("value", np.array(self.D, np.float32))
        me.polygons.foreach_set("use_smooth", np.array(self.S, bool))
        bm = bmesh.new()
        bm.from_mesh(me)
        if weld:
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-5)
        bm.to_mesh(me)
        bm.free()
        me.update()
        if sharp_angle is not None:
            me.set_sharp_from_angle(angle=math.radians(sharp_angle))
        ob = bpy.data.objects.new(name, me)
        collection.objects.link(ob)
        materials.assign(ob, self.material)
        if part:
            ob["part"] = part
        if me.validate(verbose=False):
            raise RuntimeError(f"{name}: invalid geometry was generated")
        return ob


def triangles(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def placed(verts, origin=(0, 0, 0), yaw=0.0):
    v = np.asarray(verts, float)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c, v[:, 2]], -1) + np.asarray(origin, float)


def lathe(profile, sides, phase=0.0, cap_top=False, cap_bottom=False, wobble=None):
    """Rings (radius, z) from bottom to top. Returns vertices, quads and metric corner UVs."""
    profile = np.asarray(profile, float)
    a = phase + np.arange(sides) / sides * TAU
    V = [np.stack([r * np.cos(a), r * np.sin(a), np.full(sides, z)], -1) for r, z in profile]
    V = np.concatenate(V)
    if wobble is not None:
        V = V + wobble(V)
    F, UV = [], []
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(profile, axis=0).T))])
    girth = TAU * profile[:, 0].max()
    for i in range(len(profile) - 1):
        for j in range(sides):
            k = (j + 1) % sides
            F.append([i * sides + j, i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j])
            u0, u1 = j / sides * girth, (j + 1) / sides * girth
            UV.append([[u0, arc[i]], [u1, arc[i]], [u1, arc[i + 1]], [u0, arc[i + 1]]])
    for on, i, turn in ((cap_top, len(profile) - 1, 1), (cap_bottom, 0, -1)):
        if on:
            f = [i * sides + j for j in range(sides)][::turn]
            F.append(f)
            UV.append(V[f][:, :2])
    return V, F, UV


def scaled_uv(uv, tile):
    return [np.asarray(q) / tile for q in uv]


PLANK = materials.TILE["wood"] / materials.WOOD_PLANKS       # metres of one board in the wood texture


def plank_uv(along, across, board):
    """Wood coordinates inside one board. across is in metres and is folded back at the board edges."""
    t = (np.asarray(across, float) / (PLANK * 0.80)) % 2.0
    t = np.where(t > 1, 2 - t, t)
    return np.stack([np.asarray(along, float) / materials.TILE["wood"], (board % 12 + 0.10 + 0.80 * t) / 12.0], -1)


def blackbody(kelvin):
    return materials.blackbody(kelvin)
