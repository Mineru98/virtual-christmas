"""Cottages and shops of the village. Each function fills a Kit in local coordinates."""
import math

import numpy as np

from buildingkit import Frame, Kit, Roof, UP, arr, box_frames, lerp

SHUT = dict(shutters=0.33)
SIDE = dict(shutters=0.33, bars=(1, 1), lintel=False)
PLAIN = dict(shutters=0, bars=(1, 1), lintel=False)
HIGH = 99.0


def plan(w, d, cx=0.0, cy=0.0):
    """Counter-clockwise outline starting at the front left corner."""
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - d / 2, cy + d / 2
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def hole(a, c, w, h, m=0.03):
    return (a - w / 2 - m, a + w / 2 + m, c - m, c + h + m)


class Wall:
    """Openings of one wall: collect first, build the wall around them, then fill them."""

    def __init__(self, k, fr, face=0.03):
        self.k, self.fr, self.face, self.items, self.holes = k, fr, face, [], []

    def window(self, a, c, region, scale=1.0, **kw):
        w, h = 0.8 * scale, 1.1 * scale
        self.items.append(("window", (a, c, region), dict(w=w, h=h, **kw)))
        self.holes.append(hole(a, c, w, h))
        return self

    def shop(self, a, c, region, scale=1.0, **kw):
        w, h = 2.2 * scale, 1.4 * scale
        self.items.append(("window", (a, c, region), dict(w=w, h=h, shutters=0, **{"bars": (3, 1), **kw})))
        self.holes.append(hole(a, c, w, h))
        return self

    def door(self, a, c, w=1.0, h=2.1, **kw):
        self.items.append(("door", (a, c), dict(w=w, h=h, **kw)))
        self.holes.append(hole(a, c, w, h, 0.02))
        return self

    def fill(self):
        for kind, pos, kw in self.items:
            getattr(self.k, kind)(self.fr, *pos, **{"face": self.face, **kw})


def under(rf, fr, off=0.02):
    """Underside of the roof along a wall, as a function of the wall coordinate a."""
    def f(a):
        p = fr.pt(a, 0)
        return rf.under(p[0], p[1]) + off
    return f


def log_corners(k, frames, W, D, mids, r=0.14, back_sides=4, length=0.26):
    """Interlocked log ends on the four corners. mids maps front/right/back/left to log centres."""
    for name, L in (("front", W), ("back", W), ("left", D), ("right", D)):
        for at, out in ((0, -1), (L, 1)):
            if name == "back":
                continue  # the side walls cover the rear corners
            # the end near the plaza side gets more facets
            near = name == "front" or (name == "left" and out == 1) or (name == "right" and out == -1)
            k.log_ends(frames[name], mids[name], at, out, r=r, sides=(6 if name == "front" else 5) if near else back_sides, length=length)


def steps(k, x, y, w=1.5, n=2, rise=0.10, tread=0.32):
    """Stone steps in front of a door whose floor lies n * rise above the ground."""
    for i in range(n):
        d = tread * (n - i)
        z = rise * (i + 0.5)
        k.beam(arr(x - w / 2 + 0.08 * i, y - d / 2, z), arr(x + w / 2 - 0.08 * i, y - d / 2, z), d, rise, UP, (0.95, 0.92, 0.88),
               omit="b", ends="01", mat="stone", spread=0.05, taper=0.03, bow=0)


def railing(k, p0, p1, h=0.92, gap=0.24, posts=1.6, snow=True, style="plain", out=None, ends=(True, True)):
    """Balcony rail: posts, two rails and sawn balusters."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    ax = (p1 - p0) / L
    side = np.cross(ax, UP) if out is None else np.asarray(out, float)
    n = max(1, round(L / posts))
    for i in range(n + 1):
        if (i == 0 and not ends[0]) or (i == n and not ends[1]):
            continue
        p = lerp(p0, p1, i / n)
        k.beam(p, p + UP * (h - 0.02), 0.12, 0.12, side, "beam", spread=0.08)
    over = 0.09
    k.beam(p0 - ax * over + UP * h, p1 + ax * over + UP * h, 0.075, 0.14, side, "beam", segs=max(1, n), ends="01")
    k.beam(p0 + UP * 0.13, p1 + UP * 0.13, 0.06, 0.08, side, "beam", segs=max(1, n // 2))
    m = max(1, round(L / gap))
    for i in range(m):
        t = (i + 0.5) / m
        if min(abs(t - j / n) for j in range(n + 1)) * L < 0.10:
            continue
        p = lerp(p0, p1, t)
        a, b = p + UP * 0.15, p + UP * (h - 0.03)
        if style == "board":  # thin sawn boards: front and back are enough
            k.beam(a, b, 0.13, 0.005, side, "trim", omit="lr", bow=0, taper=0.10)
        else:
            k.beam(a, b, 0.055, 0.05, side, "trim", bow=0, taper=0.12)
    if snow:
        k.snow_line(p0 - ax * (over - .02) + UP * (h + 0.036), p1 + ax * (over - .02) + UP * (h + 0.036), 0.145, 0.15, max(4, round(L / 0.7)), droop=0.035, front=side)


def cottage_a():
    """Two storeys: log ground floor, timber-framed upper floor with a balcony below a wide gable."""
    k = Kit("cottage-a", 6, 26, dict(
        log=(0.90, 0.64, 0.41), board=(1.0, 0.74, 0.49), beam=(0.60, 0.40, 0.25), trim=(0.76, 0.53, 0.34), barge=(0.70, 0.47, 0.30),
        soffit=(0.84, 0.60, 0.40), door=(0.60, 0.16, 0.10), shutter=(0.34, 0.50, 0.33)))
    k.bulb_backs = False
    W, D, CY = 6.5, 5.3, 0.25                     # ground floor
    UW, UD, UC = 7.0, 5.95, 0.0                   # upper floor
    Z0, Z1, F2 = 0.42, 2.99, 3.02
    slope, zr = 0.60, 7.02
    rf = Roof((0, 0), (0, 1), (1, 0), zr, {-1: (4.35, slope), 1: (4.35, slope)}, -4.10, 3.60)
    k.eaves += [rf.under, lambda x, y: F2 - 0.1 if y < -2.3 else HIGH]

    g, u = box_frames(W, D, 0, CY), box_frames(UW, UD, 0, UC)
    yf = CY - D / 2                               # ground floor front
    # ground floor
    walls = {n: Wall(k, g[n], 0.07) for n in g}
    walls["front"].door(1.72, 0.20).window(3.72, 1.12, "window-b", 1.04, **SHUT).window(5.42, 1.12, "window-a", 1.04, flip=True, **SHUT)
    walls["right"].window(2.75, 1.15, "window-d", 1.0, **SIDE)
    walls["left"].window(2.55, 1.15, "window-c", 1.0, flip=True, **SIDE)
    walls["back"].window(4.3, 1.2, "window-a", 1.0, **PLAIN)
    mids = {}
    for n, L in (("front", W), ("back", W), ("right", D), ("left", D)):
        half = n in ("right", "left")
        mids[n] = k.log_wall(g[n], L, Z0, Z1, 0.322, holes=walls[n].holes, half=half, segs=4 if n == "front" else 3)
        walls[n].fill()
    log_corners(k, g, W, D, mids)
    k.ring("stone", plan(W, D, 0, CY), [(0.17, -0.06), (0.12, 0.41), (-0.02, 0.44)], (0.95, 0.90, 0.84))
    steps(k, 1.72 - W / 2, yf - 0.02, 1.55)

    # balcony floor with joists
    by = -3.92
    k.beam(arr(-3.55, by + 0.07, F2 - 0.09), arr(3.55, by + 0.07, F2 - 0.09), 0.14, 0.20, UP, "beam", ends="01", segs=3)
    k.quad("wood", [(-3.5, yf + .02, F2 + .012), (3.5, yf + .02, F2 + .012), (3.5, by + .06, F2 + .012), (-3.5, by + .06, F2 + .012)], k.tone("soffit") * 0.72, -UP, shade=False)
    k.quad("wood", [(-3.5, -2.95, F2 + .02), (3.5, -2.95, F2 + .02), (3.5, by + .06, F2 + .02), (-3.5, by + .06, F2 + .02)], k.tone("board"), UP)
    for x in np.linspace(-3.3, 3.3, 6):
        k.beam(arr(x, yf + 0.02, F2 - 0.12), arr(x, by + 0.12, F2 - 0.12), 0.13, 0.18, UP, "beam", omit="t")
    for x in (-3.3, -0.66, 3.3):
        k.beam(arr(x, yf - 0.02, F2 - 0.95), arr(x, yf - 0.95, F2 - 0.18), 0.13, 0.13, UP, "beam", segs=2, bow=0.03)
    railing(k, (-3.42, by + 0.07, F2 + 0.01), (3.42, by + 0.07, F2 + 0.01), posts=1.7, gap=0.215, style="board", out=(0, -1, 0))
    for sx in (-1, 1):
        railing(k, (sx * 3.42, by + 0.07, F2 + 0.01), (sx * 3.42, -3.0, F2 + 0.01), posts=1.7, gap=0.22, style="board", out=(sx, 0, 0), ends=(False, False), snow=True)

    # upper floor
    tie = 4.90
    front = u["front"]
    top = under(rf, front)
    up = Wall(k, front)
    up.window(1.45, 3.66, "window-c", 0.98, shutters=0.30).door(3.5, F2 + 0.05, 0.92, 1.76, tone="board", wreath=False, casing=0.10, iron=False, lintel=False).window(5.55, 3.66, "window-d", 0.98, shutters=0.30, flip=True)
    k.board_wall(front, UW, F2, lambda a: min(top(a), tie), up.holes, width=0.30)
    up.fill()
    gf = front.moved(d=0.055)
    attic = Wall(k, gf).window(3.5, 5.28, "window-b", 0.66, shutters=0, bars=(1, 1), light=0.8)
    k.board_wall(gf, UW, tie + 0.02, top, attic.holes, width=0.225, ragged=0.16, x0=0.62, apex=(3.5,))
    attic.fill()
    # frame
    B = lambda a0, c0, a1, c1, w=0.18, **q: k.beam(front.pt(a0, c0, 0.045), front.pt(a1, c1, 0.045), w, 0.13, front.n, "beam", omit="b", segs=q.pop("segs", 2), bow=0.016, chamfer=q.pop("chamfer", 0.02), **q)
    B(0.09, F2, 0.09, top(0.09) - 0.02), B(UW - 0.09, F2, UW - 0.09, top(UW - 0.09) - 0.02)
    B(0.0, tie - 0.06, UW, tie - 0.06, 0.20, segs=4)
    B(0.18, F2 + 0.10, UW - 0.18, F2 + 0.10, 0.17, segs=3, chamfer=0)
    for a in (2.70, 4.30):
        B(a, F2 + 0.18, a + k.r(0.02), tie - 0.16, 0.15)
    for a0, a1 in ((0.20, 0.62), (UW - 0.20, UW - 0.62)):
        B(a0, F2 + 1.0, a1, F2 + 0.18, 0.12, segs=1, chamfer=0)
    for n in ("right", "left", "back"):
        fr, L = u[n], UW if n == "back" else UD
        w = Wall(k, fr)
        tp = under(rf, fr)
        if n == "right":
            w.window(3.0, 3.62, "window-a", 0.95, **PLAIN)
        elif n == "left":
            w.window(3.0, 3.62, "window-d", 0.95, flip=True, **PLAIN)
        else:
            pass
        k.board_wall(fr, L, F2 - 0.18, tp, w.holes, width=0.40 if n == "back" else 0.33, apex=(L / 2,) if n == "back" else ())
        w.fill()
        q = lambda a0, c0, a1, c1, wd=0.17, sg=1: k.beam(fr.pt(a0, c0, .04), fr.pt(a1, c1, .04), wd, .12, fr.n, "beam", omit="b", segs=sg, bow=.015)
        h = tp(0.09) - 0.02
        q(0.09, F2 - 0.16, 0.09, h), q(L - 0.09, F2 - 0.16, L - 0.09, h)
        q(0.18, F2 - 0.06, L - 0.18, F2 - 0.06, 0.20, 2)
        if n == "back":
            q(0.18, tie - 0.06, L - 0.18, tie - 0.06, 0.18, 2)
        else:
            q(0.18, h - 0.10, L - 0.18, h - 0.10, 0.17, 2)
            q(L * 0.5 - 1.25, F2 + 0.05, L * 0.5 - 2.4, h - 0.2, 0.12), q(L * 0.5 + 1.25, F2 + 0.05, L * 0.5 + 2.4, h - 0.2, 0.12)
    # underside of the overhang at the sides
    for n in ("left", "right"):
        fr = u[n]
        k.quad("wood", [fr.pt(0, F2 - .18, 0), fr.pt(UD, F2 - .18, 0), fr.pt(UD, F2 - .18, -.32), fr.pt(0, F2 - .18, -.32)], k.tone("beam") * .7, -UP, shade=False)

    # roof
    slides = [(1, -2.35, 1.5, 0.34), (-1, 1.3, 1.7, 0.42)]
    k.roof_shell(rf, {-1: UW / 2, 1: UW / 2}, (-UD / 2, UD / 2), rafters=1.0, purlins=(0.0, -1.95, 1.95, -3.42, 3.42))
    k.roof_shingles(rf, slides)
    k.roof_snow(rf, 0.29, slides, step=0.90)
    for side in (-1, 1):
        a, b = k.eave_points(rf, side, dt=0.02, dz=-0.05)
        k.icicles(a, b, 1.5, 0.55)
    p = k.rake_points(rf, dz=-0.30)
    q = k.rake_points(rf, ds=0.02, dz=-0.20)
    k.icicles(q[0], lerp(q[0], q[1], 0.5), 2.2, 0.32)
    k.icicles(q[2], lerp(q[2], q[1], 0.5), 2.2, 0.32)
    k.icicles((-3.4, by + 0.03, F2 - 0.20), (3.4, by + 0.03, F2 - 0.20), 2.0, 0.42)
    k.light_string(p, hooks=0.95, gap=0.30)
    k.light_string([(-3.42, by - 0.02, F2 + 0.80), (3.42, by - 0.02, F2 + 0.80)], hooks=1.7, gap=0.35, sag=0.17)
    k.chimney(1.75, 1.35, 5.4, 7.75, 0.78, 0.66)
    k.lantern((-0.62, yf - 0.42, 2.02), 1.0, bracket=(-0.62, yf - 0.05, 2.44))
    k.drift(plan(W + 0.24, D + 0.24, 0, CY), [(1.72 - W / 2, yf - 0.1, 0.85)], step=1.0)
    k.box_collider(0, CY, W / 2 + 0.2, D / 2 + 0.2)
    return k


def timber(k, fr, d=0.045, w=0.17, t=0.13):
    """Short form for a timber lying on a wall: B(a0, c0, a1, c1)."""
    def B(a0, c0, a1, c1, w=w, segs=1, chamfer=0.0, tone="beam", d=d, t=t, ends=""):
        k.beam(fr.pt(a0, c0, d), fr.pt(a1, c1, d), w, t, fr.n, tone, omit="b", segs=segs, bow=0.004 if a0 == a1 else 0.018, chamfer=chamfer, ends=ends)  # posts stay flush at the corners
    return B


def sign(k, fr, a, c, shape="round", tone="trim", reach=0.95):
    """Projecting sign: iron arm, scroll and a blank wooden board."""
    iron = (0.10, 0.095, 0.09)
    arm = lambda p, q, w=0.035: k.beam(p, q, w, w, UP if abs((q - p) @ UP) < 0.9 * np.linalg.norm(q - p) else fr.a, iron, mat="metal", bow=0, spread=0.02, ends="1", dens=0.7)
    arm(fr.pt(a, c + 0.62, 0.0), fr.pt(a, c + 0.62, reach + 0.12))
    arm(fr.pt(a, c + 0.10, 0.02), fr.pt(a, c + 0.60, reach * 0.62), 0.026)
    n, m = fr.a, fr.pt(a, c, 0.18 + (reach - 0.18) / 2)
    r = (reach - 0.18) / 2
    if shape == "round":
        out = [(math.cos(t) * r, math.sin(t) * r * 0.92) for t in np.arange(12) * math.pi / 6]
    else:
        out = [(-r, -0.30), (0, -0.42), (r, -0.30), (r, 0.22), (r * 0.55, 0.30), (0, 0.40), (-r * 0.55, 0.30), (-r, 0.22)]
    for x in (-r * 0.6, r * 0.6):
        k.beam(m + fr.n * x + UP * 0.26, m + fr.n * x + UP * 0.61, 0.014, 0.014, fr.a, iron, mat="metal", bow=0, spread=0.02, dens=0.7)
    base, rim = k.tone(tone, 0.04), k.tone("beam", 0.04)
    N = len(out)
    q = lambda p, e, s=1.0: m + fr.n * p[0] * s + UP * p[1] * s + n * e
    for sg in (-1, 1):
        face = [q(p, sg * 0.045, 0.86) for p in out]
        order = list(range(N))
        if sum(np.cross(face[i] - m, face[(i + 1) % N] - m) for i in range(N)) @ (n * sg) < 0:
            order = order[::-1]
        uv = [((p[1] + 1) / 2.0, (4 + 0.5 + p[0] / 0.42 * 0.95) / 12) for p in out]
        k._add("wood", face, [order], [[uv[i] for i in order]], [[base] * N], 30, 1.0)
        ring = [[q(out[i % N], sg * 0.045, s) for s in (1.0, 0.86)] for i in range(N + 1)]
        k.patch("wood", ring, k.wood_uv([[i * 0.2] * 2 for i in range(N + 1)], [[0, 1]] * (N + 1)), rim, 30, out=n * sg, shade=False)
    edge = [[q(out[i % N], e) for e in (-0.045, 0.045)] for i in range(N + 1)]
    k.patch("wood", edge, k.wood_uv([[i * 0.2] * 2 for i in range(N + 1)], [[0, 0.5]] * (N + 1)), rim * 0.9, 30, center=m, shade=False)
    top = max(p[1] for p in out)
    k.snow_line(m + UP * (top - 0.02) - fr.n * r * 0.62, m + UP * (top - 0.02) + fr.n * r * 0.62, 0.095, 0.12, 4, droop=0.03, front=fr.a)
    k.snow_line(fr.pt(a, c + 0.638, 0.05), fr.pt(a, c + 0.638, reach + 0.10), 0.07, 0.07, 3, front=fr.a)


def awning(k, fr, a0, a1, c, reach=1.15, drop=0.55, stripes=9, colors=((0.92, 0.86, 0.74), (0.58, 0.13, 0.09)), snow=True):
    """Striped cloth canopy with a scalloped edge, snow on its upper half."""
    xs = np.linspace(a0, a1, stripes + 1)
    f = lambda t: (reach * t, c - drop * t - 0.07 * math.sin(math.pi * t))
    for i in range(stripes):
        col = np.asarray(colors[i % 2])
        P = [[fr.pt(x, f(t)[1], f(t)[0]) for t in (0, 0.5, 1)] for x in xs[i:i + 2]]
        U = [[(x / 0.6, t * 1.3 / 0.6) for t in (0, 0.5, 1)] for x in xs[i:i + 2]]
        k.patch("fabric", P, U, col, 60, out=UP, shade=False)
        d, z = f(1)
        m = (xs[i] + xs[i + 1]) / 2
        V = [[fr.pt(xs[i], z, d), fr.pt(xs[i], z - 0.17, d)], [fr.pt(m, z, d), fr.pt(m, z - 0.26, d + 0.01)], [fr.pt(xs[i + 1], z, d), fr.pt(xs[i + 1], z - 0.17, d)]]
        k.patch("fabric", V, [[(p / 0.6, 0), (p / 0.6, .3)] for p in (0, .15, .3)], col * 0.95, 60, out=fr.n, shade=False)
    P = [[fr.pt(x, f(t)[1] - 0.012, f(t)[0]) for t in (0, 0.5, 1)] for x in (a0, a1)]
    k.patch("fabric", P, [[(x / 0.6, t * 2) for t in (0, 0.5, 1)] for x in (a0, a1)], np.asarray(colors[0]) * 0.75, 60, out=-UP, shade=False)
    for x, sg in ((a0, -1), (a1, 1)):
        d, z = f(1)
        for o in (sg, -sg):
            x -= 0.0 if o == sg else sg * 0.012  # the lining lies inside
            k.quad("fabric", [fr.pt(x, c, 0), fr.pt(x, z, d), fr.pt(x, z - 0.17, d), fr.pt(x, z - 0.17, 0)], np.asarray(colors[(0 if sg < 0 else stripes - 1) % 2]) * (0.9 if o == sg else 0.6), fr.a * o, shade=False)
    if snow:
        n = 7
        P = []
        ph = k.r(0, 50)
        for i in range(n + 1):
            x = lerp(a0 + 0.02, a1 - 0.02, i / n)
            e = 0.10 if i in (0, n) else 1.0
            end = 0.62 + 0.30 * math.sin(i * 1.9 + ph)
            row = []
            for t, h in ((0.0, 0.17), (0.35 * end, 0.17), (0.80 * end, 0.13), (end, 0.055), (end - 0.04, -0.01)):
                d, z = f(t)
                row.append(fr.pt(x, z + h * e * (1 if h < 0.1 else 1 + 0.25 * math.sin(i * 2.7 + ph)), d + (0.02 if h < 0.1 else 0)))
            P.append(row)
        P = np.array(P)
        k.patch("snow", P, np.stack([P @ fr.a, P @ fr.n], -1) / 3.0 + k.rng.uniform(0, 1, 2), (1, 1, 1), 85, out=UP, shade=False)


def woodpile(k, fr, a0, a1, h, d=0.42):
    """Stacked firewood seen from its cut ends."""
    rows = max(2, round(h / 0.155))
    tone = arr(0.98, 0.76, 0.52)
    bark = arr(0.40, 0.28, 0.19)
    k.quad("wood", [fr.pt(a0, 0.02, d - 0.10), fr.pt(a1, 0.02, d - 0.10), fr.pt(a1, h - 0.03, d - 0.10), fr.pt(a0, h - 0.03, d - 0.10)], bark * 0.35, fr.n, shade=False)
    for a, o in ((a0, -1), (a1, 1)):
        k.quad("wood", [fr.pt(a, 0.02, 0), fr.pt(a, 0.02, d - .05), fr.pt(a, h, d - .05), fr.pt(a, h, 0)], bark, fr.a * o)
    count = 0
    for r in range(rows):
        z = 0.09 + r * h / rows
        a = a0 + 0.08 + (0.07 if r % 2 else 0)
        while a < a1 - 0.05:
            s = k.r(0.066, 0.092)
            n = int(k.rng.integers(4, 7))
            dd = d - k.r(0.0, 0.07)
            c = fr.pt(a + k.r(0.012), z + k.r(0.012), dd)
            an = np.sort(np.arange(n) * 2 * math.pi / n + k.rng.uniform(-0.28, 0.28, n))
            ring = [c + (fr.a * math.cos(t) + UP * math.sin(t)) * s * k.r(0.88, 1.10) for t in an]
            nr = np.cross(ring[1] - ring[0], ring[2] - ring[0])
            order = list(range(n)) if nr @ fr.n > 0 else list(range(n))[::-1]
            p = int(k.rng.integers(12))
            uv = [((q - c) @ UP / 2 + a, (p + 0.5 + (q - c) @ fr.a / s * 0.36) / 12) for q in ring]
            t = tone * k.r(0.72, 1.0)
            k._add("wood", ring, [order], [[uv[i] for i in order]], [[t] * n], 30, 1.0)
            if count % 3 == 0:  # some logs stick out and show their bark
                back = [q - fr.n * 0.09 for q in ring]
                P = [[ring[i % n], back[i % n]] for i in range(n + 1)]
                k.patch("wood", P, k.wood_uv([[0, .1]] * (n + 1), [[j % 2] * 2 for j in range(n + 1)]), bark * k.r(0.8, 1.2), 60, center=c - fr.n * 0.045, shade=False)
            count += 1
            a += s * 2 + 0.012
    k.snow_line(fr.pt(a0 - 0.02, h - 0.03, d / 2), fr.pt(a1 + 0.02, h - 0.03, d / 2), d + 0.06, 0.16, 5, droop=0.04, front=fr.n)


FOOT = [(0.17, -0.06), (0.12, 0.41), (-0.02, 0.44)]


def cottage_b():
    """Steep roof with the eaves to the front, a dormer and a small gabled porch."""
    k = Kit("cottage-b", 17, 21, dict(
        board=(0.80, 0.56, 0.37), beam=(0.46, 0.31, 0.20), trim=(0.62, 0.43, 0.28), barge=(0.56, 0.38, 0.25),
        soffit=(0.74, 0.52, 0.35), door=(0.27, 0.42, 0.27), shutter=(0.66, 0.22, 0.15)))
    W, D, CY, Z0, Z1 = 6.2, 5.1, 0.15, 0.42, 2.95
    slope, front_y = 1.12, CY - D / 2
    zr = Z1 + 0.16 + D / 2 * slope
    rf = Roof((0, CY), (1, 0), (0, 1), zr, {-1: (D / 2 + 0.62, slope), 1: (D / 2 + 0.55, slope)}, -W / 2 - 0.52, W / 2 + 0.52)
    k.eaves.append(rf.under)
    fr = box_frames(W, D, 0, CY)
    dx = -1.45                                    # door and porch
    # front
    f = Wall(k, fr["front"], 0.03)
    f.door(dx + W / 2, 0.24, 1.0, 2.05).window(W / 2 + 0.55, 1.05, "window-c", 1.08, **SHUT).window(W / 2 + 2.25, 1.05, "window-b", 1.08, flip=True, **SHUT)
    k.board_wall(fr["front"], W, Z0, Z1, f.holes, width=0.23)
    f.fill()
    B = timber(k, fr["front"])
    B(0.10, Z0, 0.10, Z1, 0.20, 2, 0.02), B(W - 0.10, Z0, W - 0.10, Z1, 0.20, 2, 0.02)
    B(0.2, Z0 + 0.07, dx + W / 2 - 0.66, Z0 + 0.07), B(dx + W / 2 + 0.66, Z0 + 0.07, W - 0.2, Z0 + 0.07, segs=2)
    B(0.2, Z1 - 0.10, W - 0.2, Z1 - 0.10, 0.20, 3)
    B(dx + W / 2 + 0.80, Z0 + 0.15, dx + W / 2 + 0.80, Z1 - 0.2, 0.15, 2)
    # gable sides and back
    for n in ("right", "left", "back"):
        F_, L = fr[n], W if n == "back" else D
        w = Wall(k, F_, 0.03)
        if n == "right":
            w.window(2.0, 1.08, "window-a", 1.0, **SIDE).window(D / 2, 3.55, "window-d", 0.86, **PLAIN)
        elif n == "left":
            w.window(3.2, 1.08, "window-d", 1.0, flip=True, **SIDE).window(D / 2, 3.55, "window-b", 0.86, **PLAIN)
        else:
            w.window(4.1, 1.15, "window-c", 0.95, flip=True, **PLAIN)
        tp = under(rf, F_)
        gable = n != "back"
        k.board_wall(F_, L, Z0, tp, w.holes, width=0.37 if n == "back" else 0.30, apex=(L / 2,) if gable else ())
        w.fill()
        B = timber(k, F_, 0.04, t=0.12)
        h = tp(0.1) - 0.02
        B(0.10, Z0, 0.10, h, 0.19), B(L - 0.10, Z0, L - 0.10, h, 0.19)
        B(0.2, Z1 - 0.05, L - 0.2, Z1 - 0.05, 0.19, 2)
        if gable:
            B(0.2, Z0 + 0.07, L - 0.2, Z0 + 0.07)
            B(L / 2 - 0.62, Z1 + 0.05, L / 2 - 0.62, tp(L / 2 - 0.62) - 0.05, 0.14), B(L / 2 + 0.62, Z1 + 0.05, L / 2 + 0.62, tp(L / 2 + 0.62) - 0.05, 0.14)
            B(0.22, Z1 - 0.95, 1.0, Z1 - 0.14, 0.12) if n == "right" else B(L - 0.22, Z1 - 0.95, L - 1.0, Z1 - 0.14, 0.12)
    k.ring("stone", plan(W, D, 0, CY), FOOT, (0.95, 0.90, 0.84))
    steps(k, dx, front_y - 0.02, 1.9, 2, 0.12, 0.62)

    # porch
    py = front_y - 1.22
    pr = Roof((dx, 0), (0, 1), (1, 0), 3.42, {-1: (1.28, 0.78), 1: (1.28, 0.78)}, py - 0.28, front_y + 0.12, th=0.12)
    for sx in (-1, 1):
        x = dx + sx * 0.98
        k.beam((x, py, 0.10), (x, py, 2.38), 0.17, 0.17, (0, -1, 0), "beam", segs=2, bow=0.02, chamfer=0.025)
        k.snow_pad((x, py, 0.0), 0.66, 0.60, 0.17, n=3)
        k.beam((x, py - 0.12, 2.42), (x, front_y, 2.42), 0.15, 0.17, UP, "beam", omit="t", ends="0")
        k.beam((x - sx * 0.05, py, 1.80), (x - sx * 0.50, py, 2.36), 0.10, 0.10, (0, -1, 0), "beam", bow=0.02)
    k.beam((dx - 1.15, py, 2.46), (dx + 1.15, py, 2.46), 0.17, 0.18, UP, "beam", ends="01", segs=2)
    gb = Frame((dx - 0.98, py - 0.02, 2.55), (1, 0, 0), (0, -1, 0))
    k.board_wall(gb, 1.96, 0.0, lambda a: pr.under(dx - 0.98 + a, py) - 2.55 + 0.02, width=0.20, apex=(0.98,))
    k.roof_shell(pr, {-1: 0.0, 1: 0.0}, (py, front_y), rafters=0, purlins=(), barge=0.17, gables=(True, False))
    k.roof_snow(pr, 0.24, (), step=0.55, rows=(0.14, 0.60), ends=(True, False), over=0.07)
    k.light_string(k.rake_points(pr, ds=0.07, dz=-0.17), hooks=0.8, gap=0.29, sag=0.05)
    k.lantern((dx, py + 0.45, 2.02), 1.0)
    k.beam((dx, py + 0.45, 2.34), (dx, py + 0.45, 3.1), 0.012, 0.012, (1, 0, 0), (0.09, 0.09, 0.08), mat="metal", bow=0, dens=0.4)

    # dormer
    wx, wy, dw = 1.35, CY - 2.18, 0.82
    dr = Roof((wx, 0), (0, 1), (1, 0), 5.55, {-1: (1.13, 0.86), 1: (1.13, 0.86)}, wy - 0.32, CY - 0.22, th=0.12)
    F_ = Frame((wx - dw, wy, 3.35), (1, 0, 0), (0, -1, 0))
    w = Wall(k, F_, 0.03).window(dw, 0.52, "window-a", 0.80, shutters=0, bars=(1, 1), lintel=False)
    k.board_wall(F_, 2 * dw, 0.0, lambda a: dr.under(wx - dw + a, wy) - 3.35 + 0.02, w.holes, width=0.21, apex=(dw,))
    w.fill()
    for sx in (-1, 1):
        x = wx + sx * dw
        z = dr.under(x, 0) + 0.02
        y_top = CY - (rf.zr - z) / slope
        k.beam((x - sx * 0.07, wy - 0.03, 3.45), (x - sx * 0.07, wy - 0.03, z), 0.14, 0.10, (0, -1, 0), "beam", omit="b")
        k.quad("wood", [(x, wy, 3.4), (x, wy, z), (x, y_top, z), (x, (wy + y_top) / 2, (3.4 + z) / 2)], k.tone("board"), (sx, 0, 0))
    k.roof_shell(dr, {-1: dw, 1: dw}, (wy, CY - 0.3), rafters=0, barge=0.17, gables=(True, False))
    k.roof_snow(dr, 0.24, (), step=0.7, rows=(0.14, 0.60), ends=(True, False), over=0.07)

    slides = [(-1, 2.35, 1.0, 0.33), (1, 1.2, 1.6, 0.4)]
    k.roof_shell(rf, {-1: D / 2, 1: D / 2}, (-W / 2, W / 2), rafters=0.9, purlins=(0.0, -2.45, 2.45))
    k.roof_shingles(rf, slides)
    k.roof_snow(rf, 0.28, slides, step=0.72)
    a, b = k.eave_points(rf, -1)
    k.icicles(a, b, 2.6, 0.52, skip=((dx - 1.3 - rf.s0, dx + 1.3 - rf.s0),))
    k.icicles(*k.eave_points(rf, 1), 1.4, 0.50)
    ez, ey = a[2] - 0.07, a[1] - 0.03
    k.light_string([(dx + 1.38, ey, ez), (rf.s1 - 0.05, ey, ez)], hooks=0.95, gap=0.29)
    k.light_string([(rf.s0 + 0.05, ey, ez), (dx - 1.38, ey, ez)], hooks=0.8, gap=0.29, sag=0.05)
    k.chimney(-1.75, CY + 0.75, 4.5, 6.95, 0.70, 0.62, tone=(1.0, 0.90, 0.80))
    k.drift(plan(W + 0.24, D + 0.24, 0, CY), [(dx, front_y - 0.1, 1.05)], step=0.52)
    k.box_collider(0, CY, W / 2 + 0.12, D / 2 + 0.12)
    for sx in (-1, 1):
        k.round_collider(dx + sx * 0.98, py, 0.16)
    return k


def cottage_c():
    """Log cabin with an uneven gable: the right slope runs down over a lean-to shed."""
    k = Kit("cottage-c", -26, 9, dict(
        log=(0.78, 0.52, 0.33), board=(0.70, 0.49, 0.33), beam=(0.50, 0.34, 0.22), trim=(0.72, 0.51, 0.33), barge=(0.60, 0.41, 0.26),
        soffit=(0.76, 0.53, 0.35), door=(0.66, 0.40, 0.20), shutter=(0.80, 0.55, 0.22)))
    MX, W, D, CY, Z0 = -0.90, 4.5, 5.3, 0.10, 0.40
    y0 = CY - D / 2
    zr, L_, R_ = 5.05, 0.80, 0.56
    rf = Roof((MX, 0), (0, 1), (1, 0), zr, {-1: (W / 2 + 0.72, L_), 1: (W / 2 + 2.25, R_)}, y0 - 0.72, CY + D / 2 + 0.55)
    k.eaves.append(rf.under)
    fr = box_frames(W, D, MX, CY)
    top_l, top_r = rf.under(MX - W / 2, 0) + 0.02, rf.under(MX + W / 2, 0) + 0.02
    SX0, SX1, sy = MX + W / 2, 3.15, y0 + 0.95      # shed
    f = Wall(k, fr["front"], 0.07)
    f.door(3.10, 0.22, 1.02, 2.08, flip=True).window(1.30, 1.10, "window-b", 1.18, shutters=0.36).window(W / 2 + 0.12, 3.12, "window-c", 0.72, shutters=0, bars=(1, 1), light=0.8)
    mids = {}
    tie = 2.86
    mids["front"] = k.log_wall(fr["front"], W, Z0, 4.86, 0.315, top=under(rf, fr["front"], 0.0), holes=f.holes, segs=4)
    f.fill()
    l = Wall(k, fr["left"], 0.07).window(2.2, 1.12, "window-a", 1.0, **SIDE).window(4.2, 1.12, "window-d", 0.8, **PLAIN)
    mids["left"] = k.log_wall(fr["left"], D, Z0, top_l, 0.315, holes=l.holes, half=True, segs=3)
    l.fill()
    mids["right"] = k.log_wall(fr["right"], 1.0, Z0, top_r, 0.315, half=True, segs=3)
    rear = fr["right"].moved(a=D - 0.55)
    ends = k.log_wall(rear, 0.55, Z0, top_r, 0.315, half=True, segs=3)
    b = Wall(k, fr["back"], 0.07).window(2.4, 1.2, "window-b", 0.9, flip=True, **PLAIN)
    mids["back"] = k.log_wall(fr["back"], W, Z0, 4.86, 0.36, top=under(rf, fr["back"], 0.0), holes=b.holes, segs=3)
    b.fill()
    low = lambda m, z: [q for q in m if q[0] < z]
    k.log_ends(fr["front"], low(mids["front"], top_l - 0.1), 0, -1, 0.142, 8)
    k.log_ends(fr["front"], low(mids["front"], top_r - 0.1), W, 1, 0.142, 8)
    k.log_ends(fr["left"], mids["left"], D, 1, 0.142, 8)
    k.log_ends(fr["left"], mids["left"], 0, -1, 0.142, 5)
    k.log_ends(fr["right"], mids["right"], 0, -1, 0.142, 8)
    k.log_ends(rear, ends, 0.55, 1, 0.142, 5)
    # shed
    sf = box_frames(SX1 - SX0, CY + D / 2 - 0.25 - sy, (SX0 + SX1) / 2, (sy + CY + D / 2 - 0.25) / 2)
    SW, SD = SX1 - SX0, CY + D / 2 - 0.25 - sy
    k.board_wall(sf["front"], SW, 0.12, under(rf, sf["front"]), width=0.25)
    s = Wall(k, sf["right"], 0.03).window(2.7, 1.05, "window-c", 0.72, **PLAIN)
    k.board_wall(sf["right"], SD, 0.12, under(rf, sf["right"]), s.holes, width=0.32)
    s.fill()
    k.board_wall(sf["back"], SW, 0.12, under(rf, sf["back"]), width=0.36)
    B = timber(k, sf["front"])
    h = rf.under(SX1, 0)
    B(SW - 0.08, 0.05, SW - 0.08, h, 0.16, 2, 0.02), B(0.0, 2.02, SW, 2.02 + k.r(0.02), 0.14)
    B(0.12, 1.25, SW - 0.16, 1.97, 0.11)
    B = timber(k, sf["right"], t=0.11)
    B(0.08, 0.05, 0.08, h, 0.16), B(SD - 0.08, 0.05, SD - 0.08, h, 0.16), B(0.16, h - 0.10, SD - 0.16, h - 0.10, 0.15, 2)
    # underside of the roof in front of the shed and behind it
    for ya, yb in ((y0 - 0.02, sy + 0.02), (CY + D / 2 - 0.27, CY + D / 2 + 0.02)):
        P = [[(x, y, rf.under(x, y)) for y in (ya, yb)] for x in (SX0 - 0.02, SX1 + 0.02)]
        k.patch("wood", P, [[(x / 2, y / 2) for y in (0, yb - ya)] for x in (0, 1.8)], k.tone("soffit") * 0.8, 30, out=-UP, shade=False)
    woodpile(k, sf["front"], 0.42, SW + 0.02, 1.12)
    k.round_collider(SX1 - 0.65, sy - 0.05, 0.6)
    k.ring("stone", plan(W, D, MX, CY), FOOT, (0.98, 0.93, 0.86))
    dx = MX - W / 2 + 3.10
    steps(k, dx, y0 - 0.02, 1.5)

    slides = [(-1, 1.0, 1.5, 0.38), (1, -1.7, 1.4, 0.28)]
    k.roof_shell(rf, {-1: W / 2, 1: SX1 - MX}, (y0, CY + D / 2), rafters=1.0, purlins=(0.0, -W / 2 + 0.1, W / 2, -1.15, 1.15), barge=0.26)
    k.roof_shingles(rf, slides)
    k.roof_snow(rf, 0.30, slides, step=0.72)
    for side in (-1, 1):
        k.icicles(*k.eave_points(rf, side), 2.0, 0.60)
    q = k.rake_points(rf, ds=0.02, dz=-0.22)
    k.icicles(q[0], lerp(q[0], q[1], 0.55), 2.4, 0.34), k.icicles(q[2], lerp(q[2], q[1], 0.55), 2.4, 0.34)
    k.light_string(k.rake_points(rf, dz=-0.31), hooks=0.95, gap=0.31)
    lx = dx + 0.92
    k.lantern((lx, y0 - 0.40, 1.98), 1.0, bracket=(lx, y0 - 0.05, 2.40))
    k.chimney(MX + 0.95, 1.55, 3.9, 6.05, 0.92, 0.70, tone=(1.0, 0.95, 0.88))
    out = [(MX - W / 2 - .12, y0 - .12), (SX0 + .12, y0 - .12), (SX0 + .12, sy - .05), (SX1 + .06, sy - .05), (SX1 + .06, CY + D / 2 - .2), (SX0 + .1, CY + D / 2 - .2), (SX0 + .1, CY + D / 2 + .12), (MX - W / 2 - .12, CY + D / 2 + .12)]
    k.drift(out, [(dx, y0 - 0.1, 0.80)], step=0.52)
    k.box_collider(MX, CY, W / 2 + 0.2, D / 2 + 0.2)
    k.box_collider((SX0 + SX1) / 2, (sy + CY + D / 2) / 2, SW / 2 + 0.05, SD / 2 + 0.05)
    return k


def cottage_d():
    """Low cabin below a broad roof that reaches over a full-width porch."""
    k = Kit("cottage-d", -27, -5, dict(
        log=(1.0, 0.74, 0.49), board=(0.86, 0.62, 0.42), beam=(0.66, 0.46, 0.30), trim=(0.58, 0.40, 0.26), barge=(0.64, 0.44, 0.28),
        soffit=(0.86, 0.62, 0.42), door=(0.24, 0.36, 0.40), shutter=(0.27, 0.40, 0.43)))
    W, D, CY, Z0, FL = 5.5, 3.7, 0.80, 0.42, 0.30
    y0, py = CY - D / 2, -2.55                   # house front, porch posts
    zr, RY = 4.02, 0.55
    rf = Roof((0, RY), (1, 0), (0, 1), zr, {-1: (RY - py + 0.55, 0.46), 1: (CY + D / 2 - RY + 0.55, 0.62)}, -W / 2 - 0.62, W / 2 + 0.62, th=0.17)
    k.eaves.append(rf.under)
    fr = box_frames(W, D, 0, CY)
    Z1 = rf.under(0, y0) + 0.02
    f = Wall(k, fr["front"], 0.07)
    f.door(2.35, FL, 1.0, 2.06).window(0.92, 1.12, "window-d", 1.02, shutters=0.28).window(4.35, 1.12, "window-a", 1.14, shutters=0.32)
    mids = {"front": k.log_wall(fr["front"], W, Z0, Z1, 0.315, holes=f.holes, segs=4)}
    f.fill()
    for n in ("left", "right", "back"):
        L = W if n == "back" else D
        w = Wall(k, fr[n], 0.07)
        if n == "left":
            w.window(1.9, 1.15, "window-b", 1.0, **SIDE)
        elif n == "right":
            w.window(1.7, 1.15, "window-c", 1.0, flip=True, **SIDE)
        else:
            w.window(1.7, 1.15, "window-a", 0.85, **PLAIN).window(4.0, 1.15, "window-d", 0.85, flip=True, **PLAIN)
        top = under(rf, fr[n], 0.0)
        mids[n] = k.log_wall(fr[n], L, Z0, rf.under(0, CY + D / 2) + .02 if n == "back" else zr - 0.18, 0.32, top=None if n == "back" else top, holes=w.holes, half=n != "back", segs=3)
        w.fill()
    front_top, back_top = Z1 - 0.1, rf.under(0, CY + D / 2) - 0.05
    k.log_ends(fr["front"], mids["front"], 0, -1, 0.142, 8), k.log_ends(fr["front"], mids["front"], W, 1, 0.142, 8)
    for n, near, far in (("left", D, 0), ("right", 0, D)):
        o = 1 if near else -1
        k.log_ends(fr[n], [q for q in mids[n] if q[0] < front_top], near, o, 0.142, 8)
        k.log_ends(fr[n], [q for q in mids[n] if q[0] < back_top], far, -o, 0.142, 5)
    k.ring("stone", plan(W, D, 0, CY), FOOT, (0.92, 0.88, 0.84))
    # porch
    px = W / 2 + 0.05
    k.quad("wood", [(-px, y0 + .05, FL), (px, y0 + .05, FL), (px, py - .12, FL), (-px, py - .12, FL)], k.tone("board") * 0.9, UP)
    k.beam((-px, py - 0.10, FL - 0.10), (px, py - 0.10, FL - 0.10), 0.12, 0.19, UP, "beam", omit="b", ends="01", segs=3)
    for sx in (-1, 1):
        k.beam((sx * (px - 0.03), py - 0.04, FL - 0.10), (sx * (px - 0.03), y0, FL - 0.10), 0.12, 0.19, UP, "beam", omit="b")
    for p, q, o in (((-px, py - .06), (px, py - .06), (0, -1, 0)), ((-px + .03, y0), (-px + .03, py - .06), (-1, 0, 0)), ((px - .03, py - .06), (px - .03, y0), (1, 0, 0))):
        k.quad("stone", [(*p, -.05), (*q, -.05), (*q, FL - .18), (*p, FL - .18)], (0.8, 0.76, 0.72), o)
    ent = -W / 2 + 2.35
    posts = [-W / 2 + 0.05, ent - 0.68, ent + 0.68, W / 2 - 0.05]
    pt = rf.under(0, py) - 0.20
    for x in posts:
        q = [arr(x + k.r(0.02) * (i == 1), py + k.r(0.02) * (i == 1), z) for i, z in enumerate((FL, lerp(FL, pt, .5), pt))]
        k.tube("wood", q, [0.115, 0.10, 0.095], 7, k.tone("log"), spin=k.r(1))
        for sg in (-1, 1):
            if -W / 2 < x + sg * 0.5 < W / 2:
                k.beam((x + sg * 0.05, py, pt - 0.52), (x + sg * 0.50, py, pt - 0.02), 0.09, 0.09, (0, -1, 0), "beam", bow=0.025, segs=1)
    k.tube("wood", [(-W / 2 - 0.35, py, pt + 0.10), (0, py + .02, pt + 0.09), (W / 2 + 0.35, py, pt + 0.10)], [0.12, 0.11, 0.12], 7, k.tone("log"), caps="01")
    ry = py
    railing(k, (posts[0], ry, FL), (posts[1], ry, FL), h=0.86, gap=0.21, posts=9, ends=(False, False), out=(0, -1, 0))
    railing(k, (posts[2], ry, FL), (posts[3], ry, FL), h=0.86, gap=0.21, posts=9, ends=(False, False), out=(0, -1, 0))
    for x, sx in ((posts[0], -1), (posts[3], 1)):
        railing(k, (x, ry, FL), (x, y0, FL), h=0.86, gap=0.26, posts=9, ends=(False, False), out=(sx, 0, 0))
    steps(k, ent, py - 0.14, 1.3, 2, 0.14, 0.34)
    # bench below the right window
    bx = 1.62
    k.beam((bx - 0.72, y0 - 0.34, FL + 0.44), (bx + 0.72, y0 - 0.34, FL + 0.44), 0.34, 0.06, UP, "beam", omit="b", ends="01")
    for x in (bx - 0.55, bx + 0.55):
        k.beam((x, y0 - 0.34, FL), (x, y0 - 0.34, FL + 0.42), 0.09, 0.28, (0, -1, 0), "beam", omit="")

    slides = [(-1, 1.45, 1.5, 0.30), (1, -1.0, 1.6, 0.35)]
    k.roof_shell(rf, {-1: RY - py, 1: CY + D / 2 - RY}, (-W / 2, W / 2), rafters=0.95, purlins=(0.0, -1.45, 2.05), barge=0.25)
    # ceiling of the porch
    P = [[(x, y, rf.under(x, y)) for y in (y0 + 0.02, py)] for x in (-W / 2, 0, W / 2)]
    c = k.tone("soffit")
    k.patch("wood", P, [[(x / 2, y / 2) for y in (y0, py)] for x in (-W / 2, 0, W / 2)], [[c * .7, c * .95]] * 3, 30, out=-UP, shade=False)
    k.roof_shingles(rf, slides)
    k.roof_snow(rf, 0.31, slides, step=0.70)
    a, b = k.eave_points(rf, -1)
    k.icicles(a, b, 3.4, 0.62), k.icicles(*k.eave_points(rf, 1), 1.4, 0.5)
    k.light_string([(a[0], a[1] - .03, a[2] - .06), (b[0], b[1] - .03, b[2] - .06)], hooks=1.0, gap=0.30)
    k.lantern((ent, (py + y0) / 2 + 0.1, 1.98), 1.1)
    k.beam((ent, (py + y0) / 2 + 0.1, 2.30), (ent, (py + y0) / 2 + 0.1, rf.under(0, (py + y0) / 2 + 0.1)), 0.012, 0.012, (1, 0, 0), (0.09, 0.09, 0.08), mat="metal", bow=0, dens=0.4)
    k.chimney(-1.55, 1.35, 3.1, 5.15, 1.05, 0.78, tone=(0.96, 0.92, 0.88), pots=2)
    out = [(-px - .02, py - .16), (px + .02, py - .16), (px + .02, y0), (W / 2 + .12, y0 + .1), (W / 2 + .12, CY + D / 2 + .12), (-W / 2 - .12, CY + D / 2 + .12), (-W / 2 - .12, y0 + .1), (-px - .02, y0)]
    k.drift(out, [(ent, py - 0.3, 0.75)], height=0.30, step=0.52)
    k.box_collider(0, CY, W / 2 + 0.2, D / 2 + 0.2)
    for x0, x1 in ((posts[0] - 0.1, posts[1] + 0.1), (posts[2] - 0.1, posts[3] + 0.1)):
        k.box_collider((x0 + x1) / 2, py, (x1 - x0) / 2, 0.12)
    for x in (posts[0], posts[3]):
        k.box_collider(x, (py + y0) / 2, 0.10, (y0 - py) / 2)
    return k


def shop_bakery():
    """Timber frame with cream infill in the gable, a striped awning and a broad stone stack."""
    k = Kit("shop-bakery", 25, 10, dict(
        board=(0.94, 0.68, 0.45), beam=(0.48, 0.32, 0.20), trim=(0.56, 0.38, 0.25), barge=(0.52, 0.35, 0.22),
        soffit=(0.80, 0.57, 0.38), door=(0.50, 0.30, 0.17), shutter=(0.40, 0.27, 0.18)))
    W, D, CY, Z0, Z1 = 6.4, 5.4, 0.20, 0.42, 3.05
    y0 = CY - D / 2
    slope = 0.98
    zr = 3.35 + 0.16 + W / 2 * slope
    rf = Roof((0, 0), (0, 1), (1, 0), zr, {-1: (W / 2 + 0.58, slope), 1: (W / 2 + 0.58, slope)}, y0 - 0.70, CY + D / 2 + 0.45)
    k.eaves.append(rf.under)
    fr = box_frames(W, D, 0, CY)
    F0 = fr["front"]
    f = Wall(k, F0, 0.03)
    f.shop(2.25, 0.98, "shopfront-bakery", 1.22, casing=0.12, snow=0.14).door(5.05, 0.22, 1.06, 2.12, casing=0.12)
    k.board_wall(F0, W, Z0, Z1, f.holes, width=0.23)
    f.fill()
    # gable: cream plaster between timbers, set slightly forward on a beam
    gf = F0.moved(d=0.16)
    tp = under(rf, gf)
    g = Wall(k, gf, 0.02).window(2.42, 3.72, "window-a", 0.88, shutters=0, lintel=False).window(3.98, 3.72, "window-d", 0.88, shutters=0, lintel=False)
    k.flat_wall("plaster", gf, W, Z1 + 0.05, zr - 0.17, g.holes, top=tp, tone=(1.0, 0.90, 0.74), rows=1.1, seg=2.4, rough=0.015)
    g.fill()
    B = timber(k, gf, 0.035)
    B(-0.04, Z1 + 0.06, W + 0.04, Z1 + 0.06, 0.26, 4, 0.025, t=0.20, ends="01")
    c2 = 4.86
    x_ = (zr - 0.16 - c2) / slope
    B(W / 2 - x_ + 0.1, c2, W / 2 + x_ - 0.1, c2 + k.r(0.01), 0.17, 2, 0.02)
    for a in (1.72, 3.20, 4.68):
        B(a, Z1 + 0.18, a + k.r(0.02), c2 - 0.08, 0.15, 1, 0.02)
    B(W / 2, c2 + 0.08, W / 2, zr - 0.2, 0.15)
    for sg in (-1, 1):
        m = W / 2 + sg * 1.55
        B(m + sg * 0.08, c2 - 0.35 - 0.35, m + sg * 0.95, Z1 + 0.18, 0.13, 2)
        B(m + sg * 0.05, Z1 + 0.20, W / 2 + sg * 2.25, tp(W / 2 + sg * 2.25) - 0.08, 0.12, 2, d=0.03)
        B(W / 2 + sg * 0.95, c2 + 0.08, W / 2 + sg * 0.14, zr - 0.95, 0.12)
    B = timber(k, F0)
    for a in (0.10, W - 0.10):
        B(a, Z0, a, Z1, 0.20, 2, 0.02)
    B(4.12, Z0, 4.12, Z1, 0.16, 2, 0.02)
    B(0.2, Z0 + 0.07, 4.04, Z0 + 0.07, 0.17, 2)
    # sides and back
    for n in ("right", "left", "back"):
        F_, L = fr[n], W if n == "back" else D
        w = Wall(k, F_, 0.03)
        if n == "right":
            w.window(1.55, 1.15, "window-b", 1.0, **SIDE).window(3.75, 1.15, "window-c", 1.0, flip=True, **SIDE)
        elif n == "left":
            w.window(4.15, 1.15, "window-d", 1.0, **SIDE)
        else:
            w.window(3.2, 3.8, "window-c", 0.85, **PLAIN)
        tp = under(rf, F_)
        k.board_wall(F_, L, Z0, (lambda a: min(tp(a), Z1)) if n == "back" else tp, [h for h in w.holes if n != "back"], width=0.40 if n == "back" else 0.31)
        if n == "back":
            k.board_wall(F_.moved(d=0.05), L, Z1, tp, w.holes, width=0.40, apex=(L / 2,), ragged=0.1)
        w.fill()
        B = timber(k, F_, 0.04, t=0.12)
        h = min(tp(0.1), 9) - 0.02
        B(0.10, Z0, 0.10, h, 0.19), B(L - 0.10, Z0, L - 0.10, h, 0.19)
        B(0.2, Z1 + 0.03, L - 0.2, Z1 + 0.03, 0.18, 2)
        if n != "back":
            B(L / 2, Z0 + 0.1, L / 2, Z1 - 0.05, 0.15)
            B(0.2, Z0 + 0.07, L - 0.2, Z0 + 0.07)
    k.ring("stone", plan(W, D, 0, CY), FOOT, (0.98, 0.92, 0.84))
    dx = 5.05 - W / 2
    steps(k, dx, y0 - 0.02, 1.6)
    # stone stack on the left side with sloping shoulders
    cx, cy = -W / 2 - 0.38, 0.35
    stack(k, cx, cy, [(0.0, 1.62, 0.95), (1.75, 1.55, 0.92), (2.35, 1.08, 0.84), (zr + 0.45, 0.98, 0.80)])
    awning(k, F0.moved(d=0.05), 0.42, 4.02, 3.00, reach=1.10, drop=0.52, stripes=11)
    sign(k, F0, 5.98, 2.42, "round")

    slides = [(1, 0.3, 1.5, 0.33), (-1, -1.7, 1.2, 0.25)]
    k.roof_shell(rf, {-1: W / 2, 1: W / 2}, (y0 - 0.16, CY + D / 2), rafters=0.95, purlins=(0.0, -W / 2 + 0.05, W / 2 - 0.05), barge=0.25)
    k.roof_shingles(rf, slides)
    k.roof_snow(rf, 0.27, slides, step=0.72)
    k.icicles(*k.eave_points(rf, 1), 2.0, 0.55), k.icicles(*k.eave_points(rf, -1), 1.4, 0.5)
    q = k.rake_points(rf, ds=0.02, dz=-0.21)
    k.icicles(q[0], lerp(q[0], q[1], 0.45), 2.4, 0.30), k.icicles(q[2], lerp(q[2], q[1], 0.45), 2.4, 0.30)
    k.light_string(k.rake_points(rf, dz=-0.30), hooks=0.95, gap=0.31)
    k.lantern((4.32 - W / 2, y0 - 0.36, 2.10), 1.0, bracket=(4.32 - W / 2, y0 - 0.05, 2.50))
    k.drift(plan(W + 0.24, D + 0.24, 0, CY), [(dx, y0 - 0.1, 0.85), (cx, cy, 0.3)], height=0.30, step=0.52)
    k.box_collider(0, CY, W / 2 + 0.12, D / 2 + 0.12)
    k.box_collider(cx, cy, 0.52, 0.85)
    return k


def stack(k, x, y, levels, tone=(1.0, 0.93, 0.84)):
    """Outside chimney with a broad foot. levels are (z, depth along the wall, width)."""
    o = k.rng.uniform(0, 1, 2)
    P, U, C = [], [], []
    fine = []
    for (z0, d0, w0), (z1, d1, w1) in zip(levels, levels[1:]):
        n = max(1, round((z1 - z0) / 0.95))
        fine += [(lerp(z0, z1, i / n), lerp(d0, d1, i / n), lerp(w0, w1, i / n)) for i in range(n)]
    fine.append(levels[-1])
    for z, d, w in fine:
        e = [(k.r(0.022), k.r(0.022)) for _ in range(4)]
        e.append(e[0])
        P.append([arr(x + a * w / 2 + p, y + b * d / 2 + q, z) for (a, b), (p, q) in zip(((1, 1), (-1, 1), (-1, -1), (1, -1), (1, 1)), e)])
        U.append([(u / 2.2 + o[0], z / 2.2 + o[1]) for u in (0, w, w + d, 2 * w + d, 2 * (w + d))])
        t = [np.asarray(tone) * (0.94 + k.r(0.10)) for _ in range(4)]
        C.append(t + [t[0]])
    k.patch("stone", P, U, C, 40, center=np.array([(x, y, p[0][2]) for p in P]))
    z, d, w = levels[-1]
    k.beam((x - w / 2 - .10, y, z + .07), (x + w / 2 + .10, y, z + .07), d + .20, .15, UP, tone, mat="stone", ends="01", bow=0, spread=.04, taper=.02)
    k.snow_pad((x, y, z + 0.14), w + 0.22, d + 0.22, 0.19)
    for sg in (-1, 1):  # snow on the shoulders
        zz, dd = levels[1][0] + 0.42, levels[2][1]
        k.snow_line((x - w / 2 - .02, y + sg * (dd / 2 + 0.11), zz - 0.12), (x + w / 2 + .02, y + sg * (dd / 2 + 0.11), zz - 0.12), 0.24, 0.16, 3, droop=0.10, front=(0, sg, 0))
    for sg in (-1, 1):
        c, clay = arr(x + 0.0, y + sg * 0.22, z + .14), arr(0.62, 0.36, 0.25)
        k.tube("plaster", [c, c + UP * 0.42], [.125, .105], 7, clay, crease=60)
        ring = [c + UP * 0.36 + arr(math.cos(t), math.sin(t), 0) * .108 for t in np.arange(7) * 2 * math.pi / 7]
        k._add("plaster", ring, [list(range(7))], [[(p[0] / 2, p[1] / 2) for p in ring]], [[clay * .12] * 7], 30, 0.4)
    k.empties.append(("fx-chimney", arr(x, y, z + 0.62), 0.0))


def shop_toy():
    """Horizontal boarding, pale trim and a half-hipped gable over a snow-covered pent roof."""
    k = Kit("shop-toy", -19, 20, dict(
        board=(0.92, 0.55, 0.34), beam=(0.60, 0.38, 0.24), trim=(1.0, 0.84, 0.64), barge=(0.94, 0.77, 0.57),
        soffit=(0.80, 0.55, 0.36), door=(0.26, 0.40, 0.30), shutter=(0.27, 0.42, 0.32)))
    W, D, CY, Z0, Z1 = 6.3, 5.3, 0.25, 0.42, 3.00
    y0 = CY - D / 2
    slope = 0.88
    zr = 3.55 + 0.16 + W / 2 * slope
    s0 = y0 - 0.62
    cut = 1.45                                   # half width of the clipped top
    zc = zr - cut * slope
    rf = Roof((0, 0), (0, 1), (1, 0), zr, {-1: (W / 2 + 0.62, slope), 1: (W / 2 + 0.62, slope)}, s0, CY + D / 2 + 0.5, hips=((s0, zc, 0.95),))
    k.eaves.append(rf.under)
    fr = box_frames(W, D, 0, CY)
    F0 = fr["front"]
    f = Wall(k, F0, 0.03)
    f.shop(4.05, 0.96, "shopfront-toy", 1.26, casing=0.12, snow=0.15).door(1.20, 0.22, 1.06, 2.10, casing=0.12)
    k.siding_wall(F0, W, Z0, Z1, f.holes, size=0.205)
    f.fill()
    gf = F0.moved(d=0.10)
    tp = under(rf, gf)
    g = Wall(k, gf, 0.03).window(1.95, 3.92, "window-c", 0.88, shutters=0.26, lintel=False).window(4.35, 3.92, "window-b", 0.88, shutters=0.26, lintel=False)
    k.siding_wall(gf, W, Z1 + 0.12, zc - 0.16, g.holes, size=0.205, top=tp)
    g.fill()
    B = timber(k, F0, 0.035)
    for a in (0.09, W - 0.09):
        B(a, Z0, a, Z1 + 0.6, 0.18, 2, 0.02, tone="trim")
    B(1.95, Z0, 1.95, Z1, 0.15, 2, tone="trim")
    B = timber(k, gf, 0.03)
    B(0, Z1 + 0.14, W, Z1 + 0.14, 0.20, 3, tone="trim", ends="01")
    for n in ("right", "left", "back"):
        F_, L = fr[n], W if n == "back" else D
        w = Wall(k, F_, 0.03)
        if n == "right":
            w.window(1.5, 1.2, "window-a", 1.0, **SIDE).window(3.7, 1.2, "window-d", 1.0, **SIDE)
        elif n == "left":
            w.window(3.4, 1.2, "window-b", 1.0, flip=True, **SIDE).window(1.5, 1.2, "window-c", 1.0, **PLAIN)
        else:
            w.window(2.2, 1.2, "window-a", 0.9, flip=True, **PLAIN)
        t2 = under(rf, F_)
        k.siding_wall(F_, L, Z0, zr - 0.17 if n == "back" else t2(0.5), w.holes, size=0.30 if n == "back" else 0.235, top=t2 if n == "back" else None)
        w.fill()
        B = timber(k, F_, 0.035, t=0.10)
        h = t2(0.1) - 0.02
        B(0.09, Z0, 0.09, h, 0.18, tone="trim"), B(L - 0.09, Z0, L - 0.09, h, 0.18, tone="trim")
    k.ring("stone", plan(W, D, 0, CY), FOOT, (0.93, 0.89, 0.85))
    dx = 1.20 - W / 2
    steps(k, dx, y0 - 0.02, 1.6)
    # pent roof across the front
    pz, pd, ps = 3.12, 0.95, 0.42
    pf = Roof((0, y0 - 0.02), (1, 0), (0, 1), pz, {-1: (pd, ps), 1: (0.02, 0.0)}, -W / 2 - 0.12, W / 2 + 0.12, th=0.09)
    P = [[pf.pt(s, t, -0.09) for t in (-1e-6, -pd)] for s in (pf.s0, 0, pf.s1)]
    c = k.tone("soffit")
    k.patch("wood", P, [[(s / 2, t / 2) for t in (0, pd)] for s in (0, 3.2, 6.4)], [[c * .7, c]] * 3, 30, out=-UP, shade=False)
    ez = pz - pd * ps
    k.beam((pf.s0, y0 - pd - .02, ez - 0.07), (pf.s1, y0 - pd - .02, ez - 0.07), 0.06, 0.16, UP, "barge", omit="t", ends="01", segs=3)
    for s in (pf.s0, pf.s1):
        k.quad("wood", [(s, y0, pz), (s, y0 - pd, ez), (s, y0 - pd, ez - .12), (s, y0, pz - .12)], k.tone("barge"), (1 if s > 0 else -1, 0, 0))
    for x in (-W / 2 + 0.12, 1.95 - W / 2, W / 2 - 0.12):  # clear of the shop window
        k.beam((x, y0 - 0.02, pz - 0.85), (x, y0 - 0.74, pz - 0.44), 0.09, 0.10, UP, "beam", bow=0.03, segs=2)
    n = 10
    P = []
    for i in range(n + 1):
        s = lerp(pf.s0 - 0.04, pf.s1 + 0.04, i / n)
        end = i in (0, n)
        e = 0.0 if end else 1 + 0.3 * math.sin(i * 2.3)
        P.append([arr(s, y0 + 0.02, pz + 0.20 * e), arr(s, y0 - pd * 0.45, pz - pd * ps * 0.45 + 0.23 * e), arr(s, y0 - pd * 0.92, ez + 0.19 * e),
                  arr(s, y0 - pd - (0.02 if end else 0.09 + 0.03 * math.sin(i * 1.7)), ez + 0.09 * e), arr(s, y0 - pd - (0.02 if end else 0.075), ez - (0.0 if end else 0.05 + 0.04 * abs(math.sin(i * 1.3)))), arr(s, y0 - pd + 0.04, ez)])
    P = np.array(P)
    k.patch("snow", P, np.stack([P[..., 0], P[..., 1] + P[..., 2]], -1) / 3 + k.rng.uniform(0, 1, 2), (1, 1, 1), 85, out=(0, -0.5, 1), shade=False)
    k.icicles((pf.s0, y0 - pd - .01, ez - .10), (pf.s1, y0 - pd - .01, ez - .10), 2.6, 0.34)
    k.light_string([(pf.s0 + .02, y0 - pd - .07, ez - .13), (pf.s1 - .02, y0 - pd - .07, ez - .13)], hooks=1.05, gap=0.30)
    sign(k, F0, W - 0.30, 1.86, "shield", "board", reach=0.92)

    slides = [(1, 0.6, 1.5, 0.36), (-1, 1.3, 1.4, 0.30)]
    k.roof_shell(rf, {-1: W / 2, 1: W / 2}, (y0 - 0.10, CY + D / 2), rafters=0.95, purlins=(), barge=0.24, split={0: cut})
    # clipped top: fascia, soffit
    k.beam((-cut - .02, s0 - .02, zc - .06), (cut + .02, s0 - .02, zc - .06), 0.05, 0.20, UP, "barge", omit="t", segs=2)
    P = [[(x, y, zc - 0.16 + (0 if y == s0 else 0.0)) for y in (s0, y0 - 0.08)] for x in (-cut, cut)]
    k.patch("wood", P, [[(x / 2, y / 2) for y in (0, .6)] for x in (0, 2.9)], k.tone("soffit") * .85, 30, out=-UP, shade=False)
    k.roof_shingles(rf, slides)
    k.roof_snow(rf, 0.27, slides, step=0.66)
    k.icicles(*k.eave_points(rf, 1), 1.8, 0.55), k.icicles(*k.eave_points(rf, -1), 1.8, 0.5)
    k.icicles((-cut, s0, zc - .15), (cut, s0, zc - .15), 2.6, 0.36)
    e = W / 2 + 0.62
    zz = lambda t: zr - t * slope - 0.29
    y = s0 - 0.07
    k.light_string([(-e, y, zz(e)), (-cut, y, zz(cut)), (cut, y, zz(cut)), (e, y, zz(e))], hooks=0.95, gap=0.31)
    lx = 2.14 - W / 2
    k.lantern((lx, y0 - 0.36, 1.92), 1.0, bracket=(lx, y0 - 0.05, 2.32))
    k.chimney(1.3, 1.5, 4.5, 7.2, 0.72, 0.72, tone=(1.0, 0.82, 0.70))
    k.drift(plan(W + 0.24, D + 0.24, 0, CY), [(dx, y0 - 0.1, 0.85)], step=0.52)
    k.box_collider(0, CY, W / 2 + 0.12, D / 2 + 0.12)
    return k


HOUSES = [cottage_a, cottage_b, cottage_c, cottage_d, shop_bakery, shop_toy]

