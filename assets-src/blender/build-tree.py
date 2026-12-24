"""Build the plaza Christmas tree: foliage, LOD1, trunk, planter, anchors, tree.glb.

blender -b --factory-startup -P build-tree.py -- [--root DIR]
"""
import argparse
import math
import os
import sys

import bpy
import numpy as np
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from atlas import CELLS, SIZE
from common import normalize, smoothstep

SEED = 20261225
TRI_BUDGET = 44700          # tree-foliage limit is 45,000
Z_MIN, Z_MAX, R_MAX = 1.1, 12.0, 4.3
UP = np.array([0.0, 0.0, 1.0])


def limit_shape(p):
    """Soft limits that keep every point inside the contract envelope."""
    p = np.array(p, dtype=float)
    z = p[..., 2]
    z = np.where(z < 1.38, 1.12 + 0.26 * np.exp(np.minimum(z - 1.38, 0) / 0.26), z)
    z = np.where(z > 11.8, 11.995 - 0.195 * np.exp(-np.maximum(z - 11.8, 0) / 0.195), z)
    r = np.linalg.norm(p[..., :2], axis=-1)
    r2 = np.where(r > 3.95, 4.29 - 0.34 * np.exp(-np.maximum(r - 3.95, 0) / 0.34), r)
    k = r2 / np.maximum(r, 1e-6)
    return np.stack([p[..., 0] * k, p[..., 1] * k, z], -1)


def rotate(v, axis, a):
    return v * math.cos(a) + np.cross(axis, v) * math.sin(a) + axis * np.dot(axis, v) * (1 - math.cos(a))


# ---------------------------------------------------------------- skeleton
class Limb:
    """A primary branch: polyline with frames, sampled by arc fraction s."""

    def __init__(self, index, z0, az, length, e0, droop, lift, rng, whorl):
        self.index, self.length, self.whorl = index, length, whorl
        self.phase = float(rng.uniform())
        self.snow = float(rng.uniform(0.62, 1.12))
        n = 13
        s = np.linspace(0, 1, n)
        elev = e0 - droop * np.sin(np.minimum(s * 1.25, 1) * math.pi / 2) + lift * s ** 3
        azs = az + np.cumsum(rng.normal(0, 0.035, n)) + rng.normal(0, 0.10) * s
        d = np.stack([np.cos(elev) * np.cos(azs), np.cos(elev) * np.sin(azs), np.sin(elev)], -1)
        p = np.zeros((n, 3))
        p[0] = [0, 0, z0]
        p[1:] = p[0] + np.cumsum(d[:-1] * (length / (n - 1)), axis=0)
        self.p, self.s = p, s
        self.t = normalize(np.gradient(p, axis=0))

    def at(self, s):
        s = min(max(s, 0.0), 1.0)
        P = np.array([np.interp(s, self.s, self.p[:, k]) for k in range(3)])
        T = normalize(np.array([np.interp(s, self.s, self.t[:, k]) for k in range(3)]))
        S = normalize(np.cross(T, UP))
        return P, T, S, np.cross(S, T)

    def wind(self, s, t=0.0):
        """Sway weight: grows along the limb, then along the spray."""
        return 0.62 * s ** 1.5 * (0.45 + 0.55 * min(self.length / 4.2, 1)) + 0.38 * t * (0.35 + 0.65 * s)


def reach_at(z):
    """Mean horizontal reach of the tips at height z."""
    t = np.clip((z - 1.2) / 10.8, 0, 1)
    return 4.08 * (1 - t) ** 0.95 + 0.06


def skeleton():
    rng = np.random.default_rng(SEED)
    limbs = []
    z, w, az0 = 2.02, 0, rng.uniform(0, 6.28)
    # slow lopsidedness so that the outline differs from every side
    ph = rng.uniform(0, 6.28, 3)

    def lopsided(az, z):
        return 1 + 0.075 * math.sin(az + ph[0] + z * 0.35) + 0.06 * math.sin(2 * az + ph[1] - z * 0.8) \
            + 0.045 * math.sin(3 * az + ph[2] + z * 1.7)

    def add(z0, az, scale, whorl):
        t = min((z0 - 2.0) / 9.6, 1.0)
        e0 = math.radians(np.interp(t, [0, 0.3, 0.65, 0.9, 1], [2, 10, 24, 40, 46]) + rng.normal(0, 4))
        droop = math.radians(np.interp(t, [0, 0.3, 0.65, 1], [27, 32, 30, 12]) * rng.uniform(0.75, 1.25))
        lift = math.radians(np.interp(t, [0, 0.4, 1], [26, 24, 10]) * rng.uniform(0.6, 1.5))
        reach = reach_at(z0 - 0.55 * (1 - t)) * scale * lopsided(az, z0)
        L = max(0.24, reach / math.cos(e0 - droop * 0.6) * 0.93)
        limbs.append(Limb(len(limbs), z0, az, L, e0, droop, lift, rng, whorl))

    while z < 11.3:
        t = (z - 2.0) / 9.6
        n = int(round(np.interp(t, [0, 0.25, 0.6, 1], [12, 11, 8, 5])))
        tier = rng.uniform(0.90, 1.07)
        az0 += 2.399 + rng.uniform(-0.3, 0.3)
        for i in range(n):
            sc = tier * rng.choice([rng.uniform(0.68, 0.85), rng.uniform(0.88, 1.04), rng.uniform(1.02, 1.13)], p=[0.24, 0.56, 0.20])
            add(z + rng.normal(0, 0.06), az0 + (i + rng.uniform(-0.27, 0.27)) / n * 2 * math.pi, sc, True)
        gap = float(np.interp(t, [0, 0.4, 0.8, 1], [0.70, 0.60, 0.44, 0.30])) * rng.uniform(0.86, 1.16)
        low = z < 3.2                    # eye level gets longer shoots between the whorls
        m = int(n * (0.75 if low else 0.55))
        for i in range(m):
            add(z + gap * rng.uniform(0.35, 0.65), az0 + (i + rng.uniform(0.1, 0.9)) / m * 2 * math.pi,
                rng.uniform(0.66, 0.96) if low else rng.uniform(0.48, 0.74), False)
        z += gap
        w += 1
    print("skeleton: whorls", w, "limbs", len(limbs))
    return limbs


# ---------------------------------------------------------------- cards
def cell_hulls(alpha, nseg):
    """Per cell: half extents (texels) above and below the axis at nseg + 1 stations.

    Trims empty texture area so that phones shade fewer discarded fragments.
    """
    out = {}
    for name, (x0, y0, w, h, m) in CELLS.items():
        a = alpha[y0 + 2:y0 + h - 2, x0 + m:x0 + w - m] > 0.12
        hh = a.shape[0] / 2
        rows = np.arange(a.shape[0]) + 0.5 - hh
        n = a.shape[1]
        up = np.array([rows[c].max() if c.any() else 0 for c in a.T]) + 2
        dn = np.array([-rows[c].min() if c.any() else 0 for c in a.T]) + 2
        ts = np.linspace(0, 1, nseg + 1)
        x = (np.arange(n) + 0.5) / n
        res = []
        for e in (up, dn):
            e = np.maximum(e, 4)
            k = np.array([e[(x >= t - 1 / nseg) & (x <= t + 1 / nseg)].max() for t in ts])
            for _ in range(60):          # shrink stations while the outline stays covered
                for i in range(nseg + 1):
                    trial = k.copy()
                    trial[i] *= 0.96
                    if (np.interp(x, ts, trial) >= e).all():
                        k = trial
            res.append(np.minimum(k, hh))
        out[name] = res
    return out


class Foliage:
    def __init__(self, alpha):
        self.alpha = alpha
        self.hulls = {n: cell_hulls(alpha, n) for n in (2, 3, 4)}
        self.V, self.N, self.UV, self.C, self.F = [], [], [], [], []
        self.count = 0
        self.cards = []
        self.tris = {"card": 0, "snow": 0}

    def push(self, V, N, UV, C, F, kind):
        self.V.append(V); self.N.append(N); self.UV.append(UV); self.C.append(C)
        self.F.append(F + self.count)
        self.count += len(V)
        self.tris[kind] += len(F)

    def card(self, limb, s, root, D, N, length, cell, nseg, bend, fold, twist, mirror, kind):
        x0, y0, w, h, m = CELLS[cell]
        texel = length / (w - 2 * m)
        up, dn = self.hulls[nseg][cell]
        if mirror:
            up, dn = dn, up
        D = normalize(D)
        N = normalize(N - D * np.dot(N, D))
        W = np.cross(N, D)
        ts = np.linspace(0, 1, nseg + 1)
        grid = np.empty((nseg + 1, 3, 3))
        nrm = np.empty((nseg + 1, 3, 3))
        p = np.array(root, dtype=float)
        for i, t in enumerate(ts):
            a = bend * t
            Dt = D * math.cos(a) - N * math.sin(a)
            Nt = N * math.cos(a) + D * math.sin(a)
            Wt = W * math.cos(twist * t) + Nt * math.sin(twist * t)
            Nt = np.cross(Dt, Wt)
            if i:
                am = bend * (t - 0.5 / nseg)
                p = p + (D * math.cos(am) - N * math.sin(am)) * length / nseg
            cf, sf = math.cos(fold), math.sin(fold)
            grid[i, 0] = p + (-Wt * cf - Nt * sf) * dn[i] * texel
            grid[i, 1] = p
            grid[i, 2] = p + (Wt * cf - Nt * sf) * up[i] * texel
            nrm[i, 0] = Nt * cf - Wt * sf
            nrm[i, 1] = Nt
            nrm[i, 2] = Nt * cf + Wt * sf
        grid = limit_shape(grid)
        uv = np.empty((nseg + 1, 3, 2))
        uv[..., 0] = ((x0 + m + ts * (w - 2 * m)) / SIZE)[:, None]
        sg = -1.0 if mirror else 1.0
        cy = y0 + h / 2
        uv[:, 0, 1] = (cy - sg * dn) / SIZE
        uv[:, 1, 1] = cy / SIZE
        uv[:, 2, 1] = (cy + sg * up) / SIZE
        self.cards.append(dict(limb=limb, s=s, ts=ts, grid=grid, nrm=nrm, uv=uv, kind=kind, cell=cell,
                               length=length, half=(dn * texel, up * texel), first=self.count,
                               mid=grid[(nseg + 1) // 2, 1].copy(), up=float(nrm[nseg // 2, 1, 2])))
        F = []
        for i in range(nseg):
            for j in range(2):
                a, b, c, d = i * 3 + j, i * 3 + j + 1, (i + 1) * 3 + j + 1, (i + 1) * 3 + j
                # split along the diagonal that keeps the centerline ridge clean
                F += [[a, c, b], [a, d, c]] if j == 0 else [[a, d, b], [b, d, c]]
        F = np.array(F)
        # outward direction gives the crown a rounded, massed shading
        P = grid.reshape(-1, 3)
        O = outward(P)
        n = normalize(nrm.reshape(-1, 3) * 0.55 + O * 0.62)
        col = np.zeros((len(P), 4))
        col[:, 2] = np.repeat([limb.wind(s, t * length) for t in ts], 3)
        col[:, 3] = limb.phase
        self.push(P, n, uv.reshape(-1, 2), col, F, "card")

    def arrays(self):
        return [np.concatenate(x) for x in (self.V, self.N, self.UV, self.C, self.F)]


def outward(P):
    """Direction away from the trunk with an upward share that follows the crown slope."""
    r = np.stack([P[:, 0], P[:, 1], np.zeros(len(P))], -1)
    return normalize(normalize(r) + UP * 0.42)


LONG, WIDE, TIP, SNOWY = ("long-a", "long-b"), ("wide-a", "wide-b"), ("tip-a", "tip-b"), ("snowy-a", "snowy-b")


def dress_limb(fo, limb, lod):
    """Hang sprays on one limb. LOD1 uses the same limbs with fewer and larger sprays."""
    rng = np.random.default_rng([SEED, lod, limb.index])
    L = limb.length
    near = limb.p[-1, 2] < 3.7
    full = min(0.90, 0.34 + 0.34 * L) * (1.0 if lod == 0 else 1.45)
    step = (0.295 if limb.whorl else 0.39) * (1.0 if lod == 0 else 2.0)
    if near and lod == 0:              # eye level: finer and denser sprays
        full = min(0.74, 0.30 + 0.30 * L)
        step = 0.168 if limb.whorl else 0.190
    step *= np.interp(L, [0.4, 1.2, 4], [0.62, 0.86, 1.0])
    s_in = float(np.interp(L, [0.6, 1.5, 4.2], [0.12, 0.26, 0.30 if near else 0.40]))

    def seg(length):
        if lod:
            return 2
        return 3 if length > (0.56 if near else 0.80) else 2

    def pick(kind, s):
        if kind == "tip":
            return rng.choice(WIDE if near else WIDE + LONG)
        if full * 0.8 < 0.5 and rng.uniform() < 0.6:
            return rng.choice(TIP)
        if kind in ("side", "top") and s > 0.55 and rng.uniform() < (0.46 if near else 0.32) * limb.snow:
            return rng.choice(SNOWY)
        return rng.choice(WIDE if rng.uniform() < (0.62 if near else 0.40) else LONG)

    # end of the limb
    P, T, S, U = limb.at(1.0)
    back = 0.22 + (full * 0.27 if lod else 0.0)       # longer LOD1 sprays start further in
    P0 = limb.at(1.0 - min(0.6, back / L))[0]
    fo.card(limb, 1.0, P0, T + U * 0.05, rotate(U, T, rng.normal(0, 0.25)), full * rng.uniform(0.78, 0.98), pick("tip", 1),
            seg(1), rng.uniform(-0.25, 0.30), rng.uniform(0.25, 0.5), rng.normal(0, 0.2), rng.uniform() < 0.5, "tip")
    if lod == 0:
        roll = rng.choice([-1, 1]) * rng.uniform(1.0, 1.5)
        fo.card(limb, 0.97, P0, T - U * 0.12, rotate(U, T, roll), full * rng.uniform(0.6, 0.8), rng.choice(LONG),
                seg(0.6), rng.uniform(-0.2, 0.3), rng.uniform(0.2, 0.45), rng.normal(0, 0.2), rng.uniform() < 0.5, "cross")

    # combed side sprays, longest at two thirds of the limb
    n = max(2, int(round((1 - s_in) * L / step)))
    side = 1 if rng.uniform() < 0.5 else -1
    for i in range(n):
        s = s_in + (0.95 - s_in) * (i + rng.uniform(0.15, 0.85)) / n
        P, T, S, U = limb.at(s)
        shape = np.interp(s, [0.1, 0.45, 0.7, 1.0], [0.62, 0.92, 1.0, 0.66])
        ln = full * shape * rng.uniform(0.78, 1.10)
        a = math.radians(rng.normal(np.interp(s, [0, 0.7, 1], [64, 54, 38]), 8))
        D = T * math.cos(a) + side * S * math.sin(a) + UP * rng.normal(-0.13, 0.12)
        roll = side * rng.normal(0.22, 0.30)
        fo.card(limb, s, P, D, rotate(U, normalize(D), roll), ln, pick("side", s), seg(ln),
                rng.uniform(0.15, 0.75), rng.uniform(0.25, 0.62), rng.normal(0, 0.28), rng.uniform() < 0.5, "side")
        side = -side
    # short upper sprays hide the flatness from above
    for i in range(int(round(n * (0.30 if lod == 0 else 0.25)))):
        s = rng.uniform(max(s_in, 0.3), 0.97)
        P, T, S, U = limb.at(s)
        D = T * rng.uniform(0.7, 1.0) + U * rng.uniform(0.25, 0.60) + S * rng.uniform(-0.6, 0.6)
        ln = full * rng.uniform(0.48, 0.72)
        fo.card(limb, s, P, D, rotate(U, normalize(D), rng.uniform(-1.0, 1.0)), ln, pick("top", s), seg(ln),
                rng.uniform(0.1, 0.6), rng.uniform(0.3, 0.65), rng.normal(0, 0.3), rng.uniform() < 0.5, "top")
    # hanging sprays close the gap below the limb and face the viewer
    for i in range(int(round(n * (0.46 if lod == 0 else 0.45)))):
        s = rng.uniform(max(s_in, 0.35), 1.0)
        P, T, S, U = limb.at(s)
        D = T * rng.uniform(0.35, 0.8) - UP * rng.uniform(0.45, 0.95) + S * rng.uniform(-0.75, 0.75)
        Nn = T + UP * 0.35 + S * rng.uniform(-0.5, 0.5)
        ln = full * rng.uniform(0.55, 0.85)
        fo.card(limb, s, P, D, Nn, ln, pick("hang", s), seg(ln), rng.uniform(-0.5, 0.35), rng.uniform(0.25, 0.6),
                rng.normal(0, 0.35), rng.uniform() < 0.5, "hang")


def dress_trunk(fo, lod):
    """Short inner shoots that keep the bare trunk from showing through the crown."""
    rng = np.random.default_rng([SEED, lod, 8888])
    limb = Limb(8888, 0, 0, 0.8, 0, 0, 0, np.random.default_rng([SEED, 8888]), True)
    n = 150 if lod == 0 else 50
    for i in range(n):
        f = (i + rng.uniform()) / n
        z = 1.75 + 9.1 * f ** 0.92
        az = i * 2.399 + rng.uniform(-0.5, 0.5)
        R = np.array([math.cos(az), math.sin(az), 0])
        out = rng.uniform(0.10, 0.60) * (1 - 0.7 * f)
        D = R + UP * rng.uniform(-0.55, 0.45) + np.cross(UP, R) * rng.uniform(-0.7, 0.7)
        ln = np.interp(f, [0, 1], [0.95, 0.60]) * rng.uniform(0.8, 1.15) * (1 if lod == 0 else 1.5)
        fo.card(limb, 0.12, UP * z + R * out, D, R * 0.8 + UP * rng.uniform(0.2, 1.0), ln, rng.choice(WIDE), 2,
                rng.uniform(0.1, 0.7), rng.uniform(0.3, 0.6), rng.normal(0, 0.3), rng.uniform() < 0.5, "hang")


def dress_leader(fo, lod):
    """The growing tip of the trunk, dense and slim, ending at the topper point."""
    rng = np.random.default_rng([SEED, lod, 9999])
    n = 54 if lod == 0 else 16
    limb = Limb(9999, 0, 0, 0.6, 0, 0, 0, np.random.default_rng([SEED, 9999]), True)
    for i in range(n):
        f = (i + 0.5) / n
        z = 10.7 + 1.13 * f
        az = i * 2.399 + rng.uniform(-0.3, 0.3)
        R = np.array([math.cos(az), math.sin(az), 0])
        tilt = np.interp(f, [0, 1], [1.05, 0.06]) * rng.uniform(0.8, 1.2)
        D = R * math.sin(tilt) + UP * math.cos(tilt)
        ln = np.interp(f, [0, 1], [0.60, 0.25]) * rng.uniform(0.85, 1.1) * (1 if lod == 0 else 1.25)
        fo.card(limb, 0.2, UP * z, D, R * math.cos(tilt) - UP * math.sin(tilt) + 0.4 * UP, ln,
                rng.choice(TIP if rng.uniform() < 0.6 else LONG), 2, rng.uniform(-0.2, 0.5), rng.uniform(0.2, 0.5),
                rng.normal(0, 0.3), rng.uniform() < 0.5, "top")


# ---------------------------------------------------------------- occlusion
class Density:
    """Leaf area density on a voxel grid, used for occlusion and snow exposure."""
    H = 0.16

    def __init__(self, cards):
        self.o = np.array([-4.8, -4.8, 0.6])
        self.n = (60, 60, 76)
        g = np.zeros(self.n)
        P, A = [], []
        for c in cards:
            G = c["grid"]
            half = (c["half"][0] + c["half"][1]).mean()
            area = c["length"] * half * 0.62
            for t in (0.12, 0.37, 0.62, 0.87):
                k = t * (len(G) - 1)
                i = int(k)
                q = G[i] * (1 - k + i) + G[i + 1] * (k - i)
                for a, b in ((0, 1), (1, 2)):
                    P.append((q[a] + q[b]) / 2)
                    A.append(area / 8)
        idx = self.index(np.array(P))
        np.add.at(g, tuple(idx.T), np.array(A))
        g = g / self.H ** 3 * 0.5                      # mean projection of random leaves
        for ax in range(3):
            g = (np.roll(g, 1, ax) + 2 * g + np.roll(g, -1, ax)) / 4
        self.g = g

    def index(self, P):
        return np.clip(((P - self.o) / self.H).astype(int), 0, np.array(self.n) - 1)

    def visibility(self, P, dirs, weights, dist=3.4, k=0.62):
        acc = np.zeros(len(P))
        for d, w in zip(dirs, weights):
            tau = np.zeros(len(P))
            for j in range(1, int(dist / self.H)):
                tau += self.g[tuple(self.index(P + d * (j + 0.4) * self.H).T)] * self.H
            acc += w * np.exp(-k * tau)
        return acc / np.sum(weights)


def sphere_dirs(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    a = i * math.pi * (3 - math.sqrt(5))
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(a), r * np.sin(a), z], -1)


def ambient(density, P):
    d = sphere_dirs(48)
    return density.visibility(P, d, 0.35 + 0.65 * (d[:, 2] * 0.5 + 0.5))


def sky(density, P):
    d = sphere_dirs(60)
    d = d[d[:, 2] > 0.55]
    return density.visibility(P + UP * 0.05, d, d[:, 2])


# ---------------------------------------------------------------- snow pillows
PROFILES = {   # cross sections (sideways, height): round shoulders with a rim tucked underneath
    2: ([-1.0, 0.0, 1.0], [-0.12, 1.0, -0.12]),
    4: ([-1.0, -0.72, 0.0, 0.72, 1.0], [-0.24, 0.66, 1.0, 0.66, -0.24]),
}


def pillow(fo, limb, axis, frames, half_w, height, nl, nw, wind, rng, us, ragged=False):
    """A rounded lump of snow resting on a branch, closed at both ends.

    axis: nl + 1 points, frames: matching (S, U) pairs, us: stations from 0 to 1.
    """
    cell = rng.choice(["snow-a", "snow-b"])
    x0, y0, w, h, m = CELLS[cell]
    px, py = (np.array(k) for k in PROFILES[nw])
    vs = np.linspace(-1, 1, nw + 1)
    ph = rng.uniform(0, 6.28, 4)
    G = np.empty((nl + 1, nw + 1, 3))
    for i, u in enumerate(us):
        S, U = frames[i]
        env = math.sqrt(max(0.0, 1 - (2 * u - 1) ** 2))
        lump = 1 + 0.20 * math.sin(6.0 * u + ph[0]) + 0.10 * math.sin(13 * u + ph[1])
        wid = half_w * (0.22 + 0.78 * env) * (1 + 0.18 * math.sin(5.1 * u + ph[2]))
        for j in range(nw + 1):
            hh = height * (env * lump * py[j] if py[j] > 0 else py[j] * (0.4 + 0.6 * env))
            jig = rng.normal(0, 0.07, 2) if 0 < i < nl and 0 < j < nw else (0, 0)
            G[i, j] = axis[i] + S * (px[j] + jig[0]) * wid + U * (hh + jig[1] * height)
    G = limit_shape(G)
    n = normalize(np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1)))
    if n[nl // 2, nw // 2, 2] < 0:
        n = -n
    n = normalize(n + UP * 0.12)
    uv = np.empty((nl + 1, nw + 1, 2))
    fl = 1 if rng.uniform() < 0.5 else -1
    inset = 2 if ragged else 26            # 26 stays inside the opaque part of the patch
    uv[..., 0] = ((x0 + w / 2 + (np.asarray(us) * 2 - 1) * (w / 2 - m - inset)) / SIZE)[:, None]
    uv[..., 1] = ((y0 + h / 2 + fl * vs * (h / 2 - m - inset)) / SIZE)[None, :]
    F = []
    k = nw + 1
    c = nw // 2
    flip = np.cross(G[1, c] - G[0, c], G[1, c + 1] - G[1, c])[2] < 0
    for i in range(nl):
        for j in range(nw):
            a, b, c, d = i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j
            q = [[a, d, b], [b, d, c]] if (i + j) % 2 else [[a, d, c], [a, c, b]]
            F += [t[::-1] for t in q] if flip else q
    P = G.reshape(-1, 3)
    col = np.zeros((len(P), 4))
    col[:, 1] = 1.0
    col[:, 2] = np.repeat(wind, nw + 1)
    col[:, 3] = limb.phase
    fo.push(P, n.reshape(-1, 3), uv.reshape(-1, 2), col, np.array(F), "snow")


# end-weighted stations give the lumps a round outline
STATIONS = {3: (0.0, 0.20, 0.72, 1.0), 4: (0.0, 0.12, 0.45, 0.84, 1.0), 6: (0.0, 0.065, 0.24, 0.50, 0.76, 0.935, 1.0)}


def add_snow(fo, limbs, density, lod):
    rng = np.random.default_rng([SEED, 77, lod])
    # broad pillows along the limbs
    ends = np.array([lb.at(0.72)[0] for lb in limbs])
    vis = sky(density, ends)
    order = np.argsort(-vis * np.array([lb.snow for lb in limbs]))
    for r, k in enumerate(order):
        lb = limbs[k]
        if lb.length < 0.55:
            continue
        keep = 0.94 if lb.whorl else 0.6
        if r > len(order) * keep:
            continue
        near = lb.p[-1, 2] < 4.4
        high = float(np.interp(lb.p[-1, 2], [6.0, 10.5], [1.0, 0.62]))
        # seen from below at close range a wide lump would show its hollow side
        mid = float(np.interp(lb.p[-1, 2], [4.4, 7.0], [0.55, 1.0]))
        L = lb.length
        # clumps of different size with gaps, only where sprays carry them
        parts, c0 = [], rng.uniform(0.44, 0.58)
        while c0 < 0.94:
            ln = rng.uniform(0.18, 0.40) if near else rng.uniform(0.50, 0.95)
            parts.append((c0, c0 + max(ln / L, 0.12)))
            c0 = parts[-1][1] + rng.uniform(0.02, 0.50 if near else 0.25) / L
        for a, b in parts:
            if rng.uniform() < 0.10:
                continue
            b = min(b, 1.0 + 0.04 / L)
            nl, nw = ((6, 4) if near else (3, 4) if L > 1.2 else (3, 2)) if lod == 0 else (3, 2)
            us = STATIONS[nl]
            ax, fr = [], []
            off = rng.normal(0, 0.05)
            skew = rng.normal(0, 0.16)
            for u in us:
                s = a + (b - a) * u
                P, T, S, U = lb.at(min(s, 1.0))
                P = P + T * max(0.0, s - 1.0) * L + S * (off + skew * (u - 0.5) * (b - a) * L) + U * 0.03
                ax.append(P); fr.append((S, normalize(U + UP * 0.6)))
            hw = min(0.25, 0.09 + 0.055 * L) * rng.uniform(0.6, 1.15) * (0.33 if near else 0.86 * high * mid)
            ht = min(0.17, 0.075 + 0.030 * L) * rng.uniform(0.7, 1.25) * (0.6 + 0.4 * lb.snow) * (0.42 if near else 0.95 * high * mid ** 0.5)
            pillow(fo, lb, ax, fr, hw, ht, nl, nw, [lb.wind(min(a + (b - a) * u, 1.0), 0.1) for u in us], rng, us, not near)
            if near and lod == 0:
                S, U = fr[1]
                T = normalize(ax[-1] - ax[0])
                D = T + S * rng.uniform(-0.45, 0.45) + U * rng.uniform(0.0, 0.15)
                fo.card(lb, min(a, 1.0), ax[0] - T * 0.10 + U * ht * rng.uniform(0.45, 0.8), D, U + S * rng.uniform(-0.3, 0.3),
                        rng.uniform(0.42, 0.60), rng.choice(SNOWY), 2, rng.uniform(0.2, 0.6), rng.uniform(0.35, 0.65),
                        rng.normal(0, 0.2), rng.uniform() < 0.5, "top")
    if lod:
        return
    # smaller caps on the best exposed side sprays
    cand = [c for c in fo.cards if c["kind"] in ("side", "tip") and c["up"] > 0.62 and c["length"] > 0.42]
    vis = sky(density, np.array([c["mid"] for c in cand]))
    score = vis * np.array([c["limb"].snow for c in cand]) * rng.uniform(0.5, 1.0, len(cand))
    low = np.array([c["mid"][2] for c in cand]) < 4.4
    picked = np.argsort(-(score - 0.06 * low))[:220]
    for k in picked:
        c = cand[k]
        nl, nw = (6, 4) if low[k] else (3, 2)
        if sum(fo.tris.values()) + nl * nw * 2 > TRI_BUDGET:
            break
        us = STATIONS[nl]
        t0, t1 = rng.uniform(0.14, 0.40), rng.uniform(0.66, 0.92)
        G, m = c["grid"], len(c["ts"]) - 1
        ax, fr = [], []
        for u in us:
            q = (t0 + (t1 - t0) * u) * m
            i = min(int(q), m - 1)
            row = G[i] * (1 - q + i) + G[i + 1] * (q - i)
            nn = normalize(c["nrm"][i, 1] * (1 - q + i) + c["nrm"][i + 1, 1] * (q - i))
            ax.append(row[1] + nn * 0.012)
            fr.append((normalize(row[2] - row[0]), normalize(nn + UP * 0.5)))
        hw = (c["half"][0] + c["half"][1]).mean() * rng.uniform(0.13, 0.22)
        pillow(fo, c["limb"], ax, fr, hw, rng.uniform(0.040, 0.066) * min(1, c["length"] / 0.65), nl, nw,
               [c["limb"].wind(c["s"], (t0 + (t1 - t0) * u) * c["length"]) for u in us], rng, us, not low[k])


def finish_colors(fo, density):
    V, N, UV, C, F = fo.arrays()
    amb = ambient(density, V)
    lo, hi = np.quantile(amb, [0.03, 0.93])
    C[:, 0] = np.clip((amb - lo) / (hi - lo), 0, 1)
    vis = sky(density, V)
    vis = np.clip(vis / np.quantile(vis, 0.93), 0, 1)
    topness = {"side": 1.0, "tip": 1.0, "top": 0.92, "cross": 0.55, "hang": 0.42}
    for c in fo.cards:
        i, n = c["first"], len(c["ts"]) * 3
        ramp = np.repeat(0.72 + 0.28 * c["ts"], 3)
        lie = 0.30 + 0.70 * np.clip(c["nrm"].reshape(-1, 3)[:, 2] * 1.25, 0, 1)   # steep sprays hold less
        C[i:i + n, 1] = np.clip(vis[i:i + n] ** 0.8 * topness[c["kind"]] * c["limb"].snow * ramp * lie, 0, 1)
    C[:, 2] = np.clip(C[:, 2], 0, 1)
    return V, N, UV, C, F


# ---------------------------------------------------------------- trunk and planter
def build_trunk(limbs, mat):
    V, UV, F = [], [], []
    count = 0

    def tube(pts, radii, sides, tile, tip):
        nonlocal count
        pts = np.asarray(pts, float)
        t = normalize(np.gradient(pts, axis=0))
        ref = np.array([1.0, 0, 0]) if abs(t[0, 2]) > 0.8 else UP
        a = normalize(np.cross(np.broadcast_to(ref, t.shape), t))
        b = np.cross(t, a)
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        rep = max(1, round(2 * math.pi * radii[0] / tile))
        rings = len(pts) - (1 if tip else 0)
        for i in range(rings):
            for k in range(sides + 1):
                g = 2 * math.pi * k / sides
                V.append(pts[i] + radii[i] * (math.cos(g) * a[i] + math.sin(g) * b[i]))
                UV.append([k / sides * rep, arc[i] / tile])
        w = sides + 1
        for i in range(rings - 1):
            for k in range(sides):
                p, q = count + i * w + k, count + (i + 1) * w + k
                F.extend([[p, p + 1, q + 1], [p, q + 1, q]])
        if tip:
            for k in range(sides):
                V.append(pts[-1]); UV.append([(k + 0.5) / sides * rep, arc[-1] / tile])
                p = count + (rings - 1) * w + k
                F.append([p, p + 1, count + rings * w + k])
        count = len(V)

    zs = np.array([0.34, 0.55, 0.85, 1.3, 2.0, 3.0, 4.2, 5.6, 7.0, 8.4, 9.8, 11.0, 11.75])
    rs = np.interp(zs, [0.34, 0.55, 0.85, 1.5, 6, 11.75], [0.40, 0.31, 0.26, 0.235, 0.14, 0.018])
    rng = np.random.default_rng([SEED, 5])
    ax = np.stack([rng.normal(0, 0.012, 13), rng.normal(0, 0.012, 13), zs], -1)
    ax[-3:, :2] = 0
    tube(ax, rs, 10, 0.75, True)
    order = sorted((lb for lb in limbs if lb.length > 0.9), key=lambda lb: (not lb.whorl, lb.p[0, 2]))
    budget = 1490 - len(F)
    for i, lb in enumerate(order):
        sides, ss = (4, [0, 0.34, 0.68, 0.96]) if i < 42 else (3, [0, 0.5, 0.95])
        need = sides * 2 * (len(ss) - 2) + sides
        if need > budget:
            break
        budget -= need
        r0 = 0.018 + 0.0135 * lb.length
        pts = limit_shape(np.array([lb.at(s)[0] for s in ss]))
        tube(pts, np.interp(ss, [0, 1], [r0, 0.008]), sides, 0.5, True)
    return common.mesh_object("tree-trunk", V, F, UV, material=mat)


def build_planter(mat):
    """Two courses of rough stones, a coping ring, and settled snow. Radius 1.6, height 0.5."""
    rng = np.random.default_rng([SEED, 6])
    V, UV, F = [], [], []

    def quad_grid(P, uv):
        """P: rows x cols x 3 patch."""
        r, c = P.shape[:2]
        base = len(V)
        V.extend(P.reshape(-1, 3)); UV.extend(uv.reshape(-1, 2))
        for i in range(r - 1):
            for j in range(c - 1):
                a = base + i * c + j
                F.extend([[a, a + 1, a + c + 1], [a, a + c + 1, a + c]])

    def stone(a0, a1, z0, z1, r_out, r_in, top):
        # outline runs from the back of the lower edge over the face to the top
        off = rng.uniform(-0.018, 0.004)
        bev = 0.022
        prof = [(r_out + off - bev, z0), (r_out + off, z0 + bev), (r_out + off + rng.uniform(-0.01, 0.0), z1 - bev), (r_out + off - bev, z1)]
        if top:
            prof.append((r_in, z1))
        gap = 0.010 / r_out
        ang = np.array([a0 + gap, a0 + gap + bev / r_out, (a0 + a1) / 2, a1 - gap - bev / r_out, a1 - gap])
        inset = np.array([bev * 1.5, 0, 0, 0, bev * 1.5])
        P = np.empty((len(prof), 5, 3))
        for i, (r, z) in enumerate(prof):
            for j, g in enumerate(ang):
                rr = r - inset[j] + (rng.uniform(-0.007, 0.0) if 0 < j < 4 else 0)
                zz = z + (rng.uniform(-0.004, 0.0) if i == len(prof) - 1 else 0)
                P[i, j] = [rr * math.cos(g), rr * math.sin(g), max(0.0, zz)]
        ou, ov = rng.uniform(0.0, 0.5), rng.uniform(0, 0.4)
        arc = (ang - a0) * r_out
        lv = np.concatenate([[0], np.cumsum([math.dist(prof[i], prof[i + 1]) for i in range(len(prof) - 1)])])
        uv = np.empty((len(prof), 5, 2))
        # stone occupies the left half of the map: keep 0.02 .. 0.48
        uv[..., 0] = 0.02 + np.clip(ou * 0.5 + arc[None, :] / 0.95 * 0.22, 0, 0.46)
        uv[..., 1] = ov + lv[:, None] / 0.95 * 0.44
        quad_grid(P, uv)

    def course(n, z0, z1, r_out, r_in, top, phase):
        cut = (np.arange(n) + rng.uniform(-0.18, 0.18, n)) / n * 2 * math.pi + phase
        cut = np.append(cut, cut[0] + 2 * math.pi)
        for i in range(n):
            stone(cut[i], cut[i + 1], z0, z1, r_out, r_in, top)

    course(14, 0.0, 0.185, 1.555, 1.4, False, 0.0)
    course(14, 0.175, 0.35, 1.545, 1.4, False, 0.23)
    course(12, 0.34, 0.435, 1.60, 1.3, True, 0.1)
    # snow: thick rim on the coping, a dip behind it, and a mound around the trunk
    n = 32
    ph = rng.uniform(0, 6.28, 4)
    prof = [(1.565, 0.415), (1.555, 0.468), (1.44, 0.497), (1.24, 0.455), (0.78, 0.405), (0.28, 0.47)]
    P = np.empty((len(prof), n + 1, 3))
    uv = np.empty((len(prof), n + 1, 2))
    for j in range(n + 1):
        g = 2 * math.pi * (j % n) / n
        wob = 0.5 * math.sin(3 * g + ph[0]) + 0.3 * math.sin(7 * g + ph[1]) + 0.2 * math.sin(11 * g + ph[2])
        for i, (r, z) in enumerate(prof):
            rr = r + (0.030 * wob - 0.012 if i < 3 else 0.02 * wob)
            zz = z + (0.0 if i == 0 else -0.014 * (1 + math.sin(5 * g + ph[3] + i)) / 2)
            P[i, j] = [rr * math.cos(g), rr * math.sin(g), min(zz, 0.5)]
            uv[i, j] = [0.75 + 0.235 * rr / 1.62 * math.cos(g), 0.5 + 0.47 * rr / 1.62 * math.sin(g)]
    quad_grid(P[:, ::1], uv)
    return common.mesh_object("tree-planter", V, F, UV, material=mat)


# ---------------------------------------------------------------- anchors
def leaf_points(fo):
    """World positions of opaque texels sampled over every spray."""
    out, tips = [], []
    a = fo.alpha
    for ci, c in enumerate(fo.cards):
        m = len(c["ts"]) - 1
        nu = max(8, int(c["length"] / 0.045))
        u = (np.arange(nu) + 0.5) / nu * m
        i = np.minimum(u.astype(int), m - 1)
        f = (u - i)[:, None, None]
        rows = c["grid"][i] * (1 - f) + c["grid"][i + 1] * f
        ruv = c["uv"][i] * (1 - f) + c["uv"][i + 1] * f
        v = np.linspace(-0.94, 0.94, 11)
        k = np.where(v < 0, 0, 1)
        g = np.where(v < 0, v + 1, v)[None, :, None]
        P = rows[:, k] * (1 - g) + rows[:, k + 1] * g
        T = ruv[:, k] * (1 - g) + ruv[:, k + 1] * g
        px = np.clip((T * SIZE).astype(int), 0, SIZE - 1)
        ok = a[px[..., 1], px[..., 0]] > 0.5
        out.append(P[ok])
        # last opaque texel on the axis is where something can hang
        w = np.nonzero(ok[:, 4:7].any(1))[0]
        if len(w):
            tips.append((ci, P[w[-1], 5]))
    return np.concatenate(out), tips


def make_kd(P):
    kd = KDTree(len(P))
    for i, p in enumerate(P):
        kd.insert(p, i)
    kd.balance()
    return kd


def snow_points(V, F, C):
    """Even samples over the snow lumps."""
    T = V[F[(C[F, 1] >= 0.9999).all(1)]]
    w = np.array([[i, j, 6 - i - j] for i in range(7) for j in range(7 - i)]) / 6.0
    return np.einsum("bk,tkc->tbc", w, T).reshape(-1, 3)


def place_ornaments(fo, leaves, kd):
    rng = np.random.default_rng([SEED, 8])
    _, tips = leaf_points(fo)
    cand = []
    for ci, p in tips:
        c = fo.cards[ci]
        if not 1.45 <= p[2] <= 10.4 or c["s"] < 0.62 or c["kind"] not in ("tip", "side", "hang", "cross"):
            continue
        n = normalize(np.array([p[0], p[1], 0.0]))
        r = math.hypot(p[0], p[1])
        ball = p - UP * 0.115
        buried = len(kd.find_range(ball, 0.095))
        front = sum(len(kd.find_range(ball + n * d, 0.10)) for d in (0.18, 0.34, 0.52))
        if buried > 1 or front > 2:
            continue
        cand.append((buried * 0.5 + front * 0.4 + rng.uniform(0, 3.0), r, p, n))
    cand.sort(key=lambda x: x[0])
    got = []
    for _, r, p, n in cand:
        if all(np.linalg.norm(p - q[0]) >= 0.62 for q in got):
            got.append((p, n))
        if len(got) >= 190:
            break
    got.sort(key=lambda q: (round(float(q[0][2]), 4), float(q[0][0])))
    print("ornaments", len(got), "of", len(cand), "candidates")
    return got


def place_lights(leaves, kd):
    """A string wound around the crown, resting on sprays and sagging between them."""
    rng = np.random.default_rng([SEED, 9])
    r = np.hypot(leaves[:, 0], leaves[:, 1])
    az = np.arctan2(leaves[:, 1], leaves[:, 0])
    # helix path: ring distance shrinks towards the top
    zt, theta, path = 1.52, -math.pi / 2, []
    while zt < 11.55:
        R = reach_at(zt)
        path.append((theta, zt))
        step = rng.uniform(0.24, 0.44)
        dth = step / max(R, 0.25)
        pitch = np.interp(zt, [1.5, 6, 11.5], [0.88, 0.74, 0.42])
        theta += dth
        zt += pitch * dth / (2 * math.pi)
    rest, last = [], None
    for th, zc in path:
        dz = np.abs(leaves[:, 2] - zc - 0.05 * math.sin(3.7 * th))
        near = dz < 0.17
        da = np.abs((az[near] - th + math.pi) % (2 * math.pi) - math.pi) * np.maximum(r[near], 0.2)
        idx = np.nonzero(near)[0][da < 0.17]
        if len(idx) < 4:
            continue
        q = np.quantile(r[idx], 0.90)
        if q < 0.60 * reach_at(zc):       # a gap between limbs: the string bridges it
            continue
        if last is not None:
            q = np.clip(q, last - 0.34, last + 0.34)
        j = idx[np.argmin(np.abs(r[idx] - q) + 0.35 * dz[idx])]
        last = r[j]
        n = normalize(np.array([leaves[j, 0], leaves[j, 1], 0]))
        rest.append(leaves[j] + n * 0.022 + UP * 0.008)
    rest = np.array(rest)
    pts = [rest[0]]
    for a, b in zip(rest[:-1], rest[1:]):
        d = np.linalg.norm(b - a)
        k = max(2, int(d / 0.02))
        t = np.arange(1, k + 1) / k
        sag = 0.16 * d * 4 * t * (1 - t)
        pts.extend(a + (b - a) * t[:, None] - UP * sag[:, None])
    pts = np.array(pts)
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    n = int(arc[-1] / 0.205)
    at = (np.arange(n) + 0.5 + rng.uniform(-0.12, 0.12, n)) / n * arc[-1]
    P = np.stack([np.interp(at, arc, pts[:, k]) for k in range(3)], -1)
    for i, p in enumerate(P):            # pull loose bulbs back onto the nearest spray
        co, _, d = kd.find(p)
        if d > 0.075:
            P[i] = np.array(co) + (p - np.array(co)) * (0.06 / d)
    P = limit_shape(P)
    keep = [0]
    for i in range(1, len(P)):           # no bulb pairs melting into one dot
        if np.linalg.norm(P[keep[-6:]] - P[i], axis=1).min() > 0.10:
            keep.append(i)
    P = P[keep]
    out = [P[0]]
    for p in P[1:]:                      # close holes left by the clean-up
        a0, gap = out[-1], np.linalg.norm(p - out[-1])
        k = int(gap / 0.27) + 1 if gap > 0.42 else 1
        for i in range(1, k):
            m = a0 + (p - a0) * i / k
            co, _, e = kd.find(m)
            m = np.array(co) + (m - np.array(co)) * min(1.0, 0.16 / max(e, 1e-6))
            if min(np.linalg.norm(m - p), np.linalg.norm(m - out[-1])) >= 0.10:
                out.append(m)
        out.append(p)
    P = np.array(out)
    print("lights", len(P), "string length %.1f m" % arc[-1])
    return P


# ---------------------------------------------------------------- main
def build(root):
    out = common.paths(root)
    common.reset_scene()
    tex = out["textures"]
    alpha = common.read_image(os.path.join(tex, "branch-color.png"))[..., 3]
    m_leaf = common.texture_material("tree-foliage", os.path.join(tex, "branch-color.png"), os.path.join(tex, "branch-normal.png"),
                                     roughness=0.78, alpha_cutoff=0.5, double_sided=True)
    m_bark = common.texture_material("tree-bark", os.path.join(tex, "bark-color.png"), os.path.join(tex, "bark-normal.png"), roughness=0.95)
    m_stone = common.texture_material("tree-planter", os.path.join(tex, "planter-color.png"), os.path.join(tex, "planter-normal.png"), roughness=0.88)

    limbs = skeleton()
    lods = []
    for lod in (0, 1):
        fo = Foliage(alpha)
        for lb in limbs:
            dress_limb(fo, lb, lod)
        dress_trunk(fo, lod)
        dress_leader(fo, lod)
        lods.append(fo)
    density = Density(lods[0].cards)      # LOD1 reuses it so both levels match in tone
    obs = []
    for lod, fo in enumerate(lods):
        add_snow(fo, limbs, density, lod)
        V, N, UV, C, F = finish_colors(fo, density)
        name = "tree-foliage" if lod == 0 else "tree-foliage-lod1"
        obs.append(common.mesh_object(name, V, F, UV, N, C, m_leaf))
        r = np.hypot(V[:, 0], V[:, 1])
        print("%s: cards %d, tris %d (spray %d, snow %d), verts %d, z %.3f..%.3f, r max %.3f" % (
            name, len(fo.cards), len(F), fo.tris["card"], fo.tris["snow"], len(V), V[:, 2].min(), V[:, 2].max(), r.max()))
    obs.append(build_trunk(limbs, m_bark))
    obs.append(build_planter(m_stone))
    for ob in obs[2:]:
        print(ob.name, "tris", sum(len(p.vertices) - 2 for p in ob.data.polygons), "dim", [round(x, 3) for x in ob.dimensions])

    leaves, _ = leaf_points(lods[0])
    kd = make_kd(leaves)
    solid = np.concatenate([leaves, snow_points(*[np.concatenate(x) for x in (lods[0].V, lods[0].F, lods[0].C)])])
    orn = place_ornaments(lods[0], leaves, make_kd(solid))
    lights = place_lights(leaves, kd)
    q = lambda p: [round(x, 4) + 0.0 for x in common.to_three(p)]
    common.write_json(os.path.join(out["export"], "tree-anchors.json"), {
        "topper": {"p": [0, 12, 0]},
        "ornaments": [{"p": q(p), "n": q(n)} for p, n in orn],
        "lights": [q(p) for p in lights],
    })
    common.export_glb(os.path.join(out["export"], "tree.glb"), obs, vertex_colors=True)
    obs[1].hide_render = True
    obs[1].hide_set(True)
    common.save_blend(os.path.join(out["blender"], "tree.blend"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    build(ap.parse_args(common.script_args()).root)
