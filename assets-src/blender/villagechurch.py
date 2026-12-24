"""Church with its bell, and the two market stalls."""
import math

import numpy as np

import materials
from buildingkit import Frame, Kit, Roof, UP, arr, box_frames, lerp, wob
from villagehouses import Wall, plan, timber, under

GOLD = arr(1.0, 0.74, 0.34)
IRON = (0.10, 0.095, 0.09)


def node(k, name, mat, pivot, keep, make):
    """Collect the parts that make() adds into a separate object instead of the static meshes."""
    saved, k.buf = k.buf, {}
    make()
    k.nodes.append((name, mat, k.buf[mat], np.asarray(pivot, float), keep))
    if len(k.buf) != 1:
        raise RuntimeError(name + " needs exactly one material")
    k.buf = saved


def lathe(k, mat, axis, profile, sides, col, flip=False, crease=50):
    """Surface of revolution about a vertical axis; profile lists (radius, height)."""
    an = np.arange(sides + 1) * 2 * math.pi / sides
    an[-1] = 0
    P = [[arr(axis[0] + r * math.cos(t), axis[1] + r * math.sin(t), axis[2] + z) for t in an] for r, z in profile]
    s = materials.TILE[mat]
    run = np.concatenate([[0], np.cumsum([math.dist(a, b) for a, b in zip(profile, profile[1:])])])
    U = [[(i * 0.25 / s, v / s) for i in range(sides + 1)] for v in run]
    cen = np.array([[axis[0], axis[1], axis[2] + z] for _, z in profile])
    cen[:, 2] = cen[:, 2].mean() if len(profile) == 2 else cen[:, 2]
    k.patch(mat, P, U, col, crease, center=cen, shade=False, flip=flip)


def quoins(k, x, y, sx, sy, z0, z1, tone, a=0.46, b=0.30):
    """Alternating corner stones. sx and sy point away from the building."""
    z, i = z0, 0
    while z < z1 - 0.15:
        h = min(k.r(0.34, 0.46), z1 - z)
        lx, ly = (a, b) if i % 2 else (b, a)
        lx, ly = lx * k.r(0.92, 1.1), ly * k.r(0.92, 1.1)
        e = 0.045 + k.r(0.012)
        t = np.clip(np.asarray(tone) * k.r(0.78, 1.08), 0, 1)
        X0, X1, Y0, Y1 = x - sx * lx, x + sx * e, y - sy * ly, y + sy * e
        za, zb = z + 0.008, z + h - 0.008
        k.quad("stone", [(X0, Y1, za), (X1, Y1, za), (X1, Y1, zb), (X0, Y1, zb)], t, (0, sy, 0))
        k.quad("stone", [(X1, Y0, za), (X1, Y1, za), (X1, Y1, zb), (X1, Y0, zb)], t, (sx, 0, 0))
        k.quad("stone", [(X0, Y1, za), (X0, Y1, zb), (X0, y, zb), (X0, y, za)], t * 0.8, (-sx, 0, 0))
        k.quad("stone", [(X1, Y0, za), (X1, Y0, zb), (x, Y0, zb), (x, Y0, za)], t * 0.8, (0, -sy, 0))
        z += h
        i += 1


def church():
    """Stone below, timber boarding above; an open belfry and a flared spire over an arched porch."""
    k = Kit("church", -8, 27, dict(
        board=(0.88, 0.62, 0.41), beam=(0.56, 0.38, 0.25), trim=(0.70, 0.50, 0.33), barge=(0.62, 0.43, 0.28),
        soffit=(0.80, 0.57, 0.38), door=(0.56, 0.32, 0.18), shutter=(0.5, 0.3, 0.2)))
    ST = (1.0, 0.93, 0.84)
    k.bulb_backs = False
    # nave
    W, Y0, Y1 = 6.5, -2.55, 5.35
    D, CY = Y1 - Y0, (Y0 + Y1) / 2
    ZS, ZE, slope = 1.30, 4.15, 1.12
    zr = ZE + 0.16 + W / 2 * slope
    rf = Roof((0, 0), (0, 1), (1, 0), zr, {-1: (W / 2 + 0.55, slope), 1: (W / 2 + 0.55, slope)}, Y0 - 0.38, Y1 + 0.42)
    # tower
    TY, TH, SH, BH = -3.65, 1.80, 1.58, 1.32      # centre, half widths of base, shaft and belfry
    Z1, Z2, Z3 = 4.25, 7.35, 9.98               # top of the stone, belfry floor, cornice
    k.eaves += [rf.under]
    nf = box_frames(W, D, 0, CY)
    a0 = Z0 = 0.0

    for n in ("left", "right"):
        F_ = nf[n]
        w = Wall(k, F_, 0.03)
        spots = [1.45, 3.95, 6.45]
        for i, a in enumerate(spots):
            w.holes += k.arch_holes(a, 1.62, 0.90, 2.16)
        k.flat_wall("stone", F_, D, -0.05, ZS, tone=ST, rows=1.4, seg=1.4, rough=0.03)
        k.board_wall(F_.moved(d=-0.06), D, ZS, ZE + 0.02, w.holes, width=0.40)
        for a in spots:
            k.arch_window(F_.moved(d=-0.06), a, 1.62, 0.90, 2.16, face=0.03, mat="wood", tone=k.tone("trim"), width=0.13, n=6)
        B = timber(k, F_, -0.02, t=0.14)
        for a in (0.10, 2.70, 5.20, D - 0.10):
            B(a, ZS, a, ZE - 0.02, 0.19, 1)
        B(0.2, ZE - 0.08, D - 0.2, ZE - 0.08, 0.18, 3)
        k.beam(F_.pt(-0.05, ZS + 0.04, 0.03), F_.pt(D + 0.05, ZS + 0.04, 0.03), 0.12, 0.20, F_.n, ST, omit="b", mat="stone", segs=3, ends="01", spread=0.05)
        k.snow_line(F_.pt(0.0, ZS + 0.095, 0.06), F_.pt(D, ZS + 0.095, 0.06), 0.17, 0.11, 6, droop=0.03, front=F_.n)
    # nave front beside the tower
    F_ = nf["front"]
    tp = under(rf, F_)
    for a, b in ((0.0, W / 2 - TH + 0.08), (W / 2 + TH - 0.08, W)):
        sub = F_.moved(a=a)
        L = b - a
        m = L / 2 - (0.10 if a == 0 else -0.10)
        k.flat_wall("stone", sub, L, -0.05, ZS, tone=ST, rows=1.4, seg=1.4, rough=0.03)
        k.board_wall(sub.moved(d=-0.06), L, ZS, lambda x, a=a: tp(a + x), k.arch_holes(m, 1.62, 0.62, 1.49), width=0.25)
        k.arch_window(sub.moved(d=-0.06), m, 1.62, 0.62, 1.49, face=0.03, mat="wood", tone=k.tone("trim"), width=0.11)
        k.beam(sub.pt(-0.03, ZS + 0.04, 0.03), sub.pt(L + 0.03, ZS + 0.04, 0.03), 0.12, 0.20, F_.n, ST, omit="b", mat="stone", ends="01", spread=0.05)
        k.snow_line(sub.pt(0, ZS + 0.095, 0.06), sub.pt(L, ZS + 0.095, 0.06), 0.17, 0.12, 4, droop=0.03, front=F_.n)
        e = 0.10 if a == 0 else L - 0.10
        timber(k, sub, -0.02, t=0.14)(e, ZS, e, tp(a + e) - 0.04, 0.19)
    # back
    F_ = nf["back"]
    tp = under(rf, F_)
    k.flat_wall("stone", F_, W, -0.05, ZS, tone=ST, rows=1.4, seg=1.6, rough=0.03)
    k.board_wall(F_.moved(d=-0.06), W, ZS, tp, k.arch_holes(W / 2, 1.75, 1.15, 2.76), width=0.55, apex=(W / 2,))
    k.arch_window(F_.moved(d=-0.06), W / 2, 1.75, 1.15, 2.76, face=0.03, mat="wood", tone=k.tone("trim"), width=0.14)
    B = timber(k, F_, -0.02, t=0.14)
    B(0.1, ZS, 0.1, ZE - 0.05, 0.19), B(W - 0.1, ZS, W - 0.1, ZE - 0.05, 0.19), B(0.2, 5.05, W - 0.2, 5.05, 0.18, 2)

    # tower base with the porch
    tf = box_frames(2 * TH, 2 * TH, 0, TY)
    yf = TY - TH
    PW, PH = 2.04, 3.22
    k.flat_wall("stone", tf["front"], 2 * TH, -0.05, Z1, k.arch_holes(TH, -0.06, PW, PH + 0.06, 6), tone=ST, rows=0.9, seg=1.3, rough=0.03)
    k.arch_ring("stone", tf["front"], TH, 0.0, PW, PH, 0.30, 0.11, -0.42, -0.02, np.asarray(ST) * 0.96, n=11)
    for n in ("left", "right"):
        k.flat_wall("stone", tf[n], 2 * TH, -0.05, Z1, tone=ST, rows=1.15, seg=1.3, rough=0.03)
    for sx in (-1, 1):
        quoins(k, sx * TH, yf, sx, -1, 0.0, Z1 - 0.1, ST)
    # inside of the porch
    ix, iy0, iy1 = PW / 2 + 0.28, yf + 0.40, Y0
    for sx in (-1, 1):
        k.quad("stone", [(sx * ix, iy0, 0), (sx * ix, iy1, 0), (sx * ix, iy1, 3.5), (sx * ix, iy0, 3.5)], np.asarray(ST) * 0.92, (-sx, 0, 0), shade=False)
        k.quad("stone", [(sx * PW / 2 * 1.01, iy0, 0), (sx * ix, iy0, 0), (sx * ix, iy0, 3.5), (sx * PW / 2 * 1.01, iy0, 3.5)], np.asarray(ST) * 0.8, (0, 1, 0), shade=False)
    k.quad("wood", [(-ix, iy0 - .1, 3.44), (ix, iy0 - .1, 3.44), (ix, iy1, 3.44), (-ix, iy1, 3.44)], k.tone("soffit") * 0.85, -UP, shade=False)
    for y in np.linspace(iy0 + 0.45, iy1 - 0.45, 3):
        k.beam((-ix, y, 3.36), (ix, y, 3.36), 0.14, 0.16, UP, "beam", omit="t")
    k.quad("stone", [(-ix, yf - 0.35, 0.05), (ix, yf - 0.35, 0.05), (ix, iy1, 0.05), (-ix, iy1, 0.05)], np.asarray(ST) * 0.95, UP)
    k.quad("stone", [(-ix, yf - 0.35, -0.04), (ix, yf - 0.35, -0.04), (ix, yf - 0.35, 0.05), (-ix, yf - 0.35, 0.05)], np.asarray(ST) * 0.8, (0, -1, 0))
    # door wall
    dw, dh = 1.56, 2.62
    d = Frame((-ix, iy1 - 0.02, 0.05), (1, 0, 0), (0, -1, 0))
    k.flat_wall("stone", d, 2 * ix, 0.0, 3.42, k.arch_holes(ix, 0.0, dw, dh, 5), tone=np.asarray(ST) * 0.95, rows=1.2, seg=1.4)
    k.arch_ring("stone", d, ix, 0.0, dw, dh, 0.20, 0.07, -0.20, -0.02, np.asarray(ST) * 0.9, n=9)
    leaf = d.moved(a=ix - dw / 2, d=-0.18)
    r = dw / 2
    k.tones["board"], keep = k.tones["door"], k.tones["board"]
    k.board_wall(leaf, dw, 0.0, lambda a: dh - r + math.sqrt(max(r * r - (a - r) ** 2, 0)), width=0.195, apex=(r,))
    k.tones["board"] = keep
    for z in (0.45, 1.62):
        for sg in (-1, 1):
            k.beam(leaf.pt(r + sg * 0.74, z, 0.035), leaf.pt(r + sg * 0.14, z, 0.035), 0.06, 0.02, leaf.n, IRON, omit="b", mat="metal", bow=0, spread=0.02, dens=0.7)
    k.beam(leaf.pt(r, 0, 0.03), leaf.pt(r, dh - 0.03, 0.03), 0.07, 0.035, leaf.n, "beam", omit="b", bow=0)
    for sg in (-1, 1):
        k.wreath(leaf.pt(r + sg * 0.40, 1.52, 0.085), leaf.n, 0.24, spikes=15)
    k.lantern((0, -4.15, 2.62), 1.25, s=1.25)
    k.beam((0, -4.15, 3.04), (0, -4.15, 3.44), 0.014, 0.014, (1, 0, 0), IRON, mat="metal", bow=0, dens=0.4)

    # ledge above the stone
    for n in ("front", "left", "right"):
        F_ = tf[n]
        k.beam(F_.pt(-0.07, Z1 + 0.05, -0.05), F_.pt(2 * TH + 0.07, Z1 + 0.05, -0.05), 0.15, 0.30, F_.n, ST, omit="b", mat="stone", segs=2, ends="01", spread=0.05)
        k.snow_line(F_.pt(-0.02, Z1 + 0.12, -0.06), F_.pt(2 * TH + 0.02, Z1 + 0.12, -0.06), 0.30, 0.18, 5, droop=0.05, front=F_.n)
        k.icicles(F_.pt(0.1, Z1 - 0.02, 0.07), F_.pt(2 * TH - 0.1, Z1 - 0.02, 0.07), 2.2, 0.32) if n == "front" else None

    # boarded shaft
    sf = box_frames(2 * SH, 2 * SH, 0, TY)
    for n in ("front", "left", "right", "back"):
        F_, L = sf[n], 2 * SH
        z0 = 4.8 if n == "back" else Z1
        holes = []
        if n != "back":
            holes = k.arch_holes(SH, 5.00, 0.80, 1.92)
        k.board_wall(F_, L, z0, Z2, holes, width=0.52 if n == "back" else 0.25 if n == "front" else 0.32)
        if n != "back":
            k.arch_window(F_, SH, 5.00, 0.80, 1.92, face=0.03, mat="wood", tone=k.tone("trim"), width=0.13, n=8 if n == "front" else 6)
        B = timber(k, F_, 0.04, t=0.13)
        c = 0.02 if n == "front" else 0
        B(0.09, z0 + 0.1, 0.09, Z2 - 0.02, 0.19, 2, c), B(L - 0.09, z0 + 0.1, L - 0.09, Z2 - 0.02, 0.19, 2, c)
        if n != "back":
            B(0.18, Z1 + 0.28, L - 0.18, Z1 + 0.28, 0.16)
            for sg in (-1, 1):
                B(SH + sg * 1.36, Z1 + 0.40, SH + sg * 0.66, Z1 + 1.15, 0.11)
    # belfry: floor, low rail, posts, arched braces, plate
    k.beam((-SH - .12, TY - SH - .02, Z2 + .06), (SH + .12, TY - SH - .02, Z2 + .06), 0.22, 0.24, UP, "beam", omit="t", ends="01", segs=2)
    k.beam((-SH - .12, TY + SH + .02, Z2 + .06), (SH + .12, TY + SH + .02, Z2 + .06), 0.22, 0.24, UP, "beam", omit="t", ends="01")
    for sx in (-1, 1):
        k.beam((sx * (SH + .02), TY - SH, Z2 + .06), (sx * (SH + .02), TY + SH, Z2 + .06), 0.22, 0.24, UP, "beam", omit="t")
    e = SH + 0.12
    k.quad("wood", [(-e, TY - e, Z2 + .17), (e, TY - e, Z2 + .17), (e, TY + e, Z2 + .17), (-e, TY + e, Z2 + .17)], k.tone("board") * 0.8, UP, shade=False)
    bf = box_frames(2 * BH, 2 * BH, 0, TY)
    zf = Z2 + 0.16
    for sx in (-1, 1):
        for sy in (-1, 1):
            k.beam((sx * (BH - .13), TY + sy * (BH - .13), zf), (sx * (BH - .13), TY + sy * (BH - .13), Z3), 0.26, 0.26, (0, -1, 0), "beam", segs=2, chamfer=0.03 if sy < 0 else 0.0)
    for n in ("front", "left", "right", "back"):
        F_, L = bf[n], 2 * BH
        k.beam(F_.pt(0.0, Z3 - 0.10, -0.12), F_.pt(L, Z3 - 0.10, -0.12), 0.26, 0.24, F_.n, "beam", omit="", segs=1)
        near = n != "back"
        # curved braces make the opening read as an arch
        for sg in (-1, 1):
            q = [F_.pt(L / 2 + sg * (BH - 0.24), Z3 - 0.95, -0.12), F_.pt(L / 2 + sg * (BH - 0.40), Z3 - 0.50, -0.12), F_.pt(L / 2 + sg * (BH - 0.86), Z3 - 0.20, -0.12)]
            k.beam(q[0], q[1], 0.15, 0.15, F_.n, "beam", bow=0, taper=0.02)
            k.beam(q[1], q[2], 0.15, 0.15, F_.n, "beam", bow=0, taper=0.02)
        k.snow_line(F_.pt(-0.1, zf + 0.01, 0.16), F_.pt(L + 0.1, zf + 0.01, 0.16), 0.22, 0.10, 4, droop=0.05, front=F_.n)
    for sx in (-1, 1):  # bearers of the bell
        k.beam((sx * 0.80, TY - BH + .12, 9.45), (sx * 0.80, TY + BH - .12, 9.45), 0.14, 0.16, UP, "beam", omit="")

    # spire
    E_ = BH + 0.42
    k.quad("wood", [(-E_, TY - E_, Z3 + .06), (E_, TY - E_, Z3 + .06), (E_, TY + E_, Z3 + .06), (-E_, TY + E_, Z3 + .06)], k.tone("soffit"), -UP, shade=False)
    sq = [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]
    k.patch("wood", [[(x * E_, TY + y * E_, z) for z in (Z3 + 0.05, Z3 + 0.17)] for x, y in sq], k.wood_uv([[i * 3.6] * 2 for i in range(5)], [[0, .6]] * 5), k.tone("barge"), 30, center=(0, TY, Z3 + .11), shade=False)
    prof = [(E_ + 0.02, Z3 + 0.16), (1.20, Z3 + 0.62), (0.66, Z3 + 1.90), (0.045, 13.45)]
    o = k.rng.uniform(0, 1, 2)
    for f in range(4):
        (x0, y0), (x1, y1) = sq[f], sq[f + 1]
        P, U = [], []
        run = 0.0
        for i, (h, z) in enumerate(prof):
            run += math.dist(prof[i], prof[i - 1]) if i else 0
            P.append([(x0 * h, TY + y0 * h, z), (0.5 * (x0 + x1) * h, TY + 0.5 * (y0 + y1) * h, z), (x1 * h, TY + y1 * h, z)])
            U.append([((f * 0.37 + s * h) / 3 + o[0], run / 3 + o[1]) for s in (-1, 0, 1)])
        k.patch("shingle", P, U, [[(.85,) * 3] * 3, [(1,) * 3] * 3, [(1,) * 3] * 3, [(1,) * 3] * 3], 25, center=np.array([(0, TY, z - 0.4) for _, z in prof]))
    # snow on the spire: lies on the flare, clings to the upper slopes and leaves gaps
    N = 18
    height = lambda t: (np.interp(t, [0, 0.16, 0.55, 1.0], [p[0] for p in prof]), np.interp(t, [0, 0.16, 0.55, 1.0], [p[1] for p in prof]))
    def ring_pt(i, h, z):
        u = (i % N) / N * 4
        f = int(u)
        s = u - f
        (x0, y0), (x1, y1) = sq[f], sq[f + 1]
        x, y = lerp(x0, x1, s), lerp(y0, y1, s)
        m = max(math.hypot(x, y), 1e-6)
        rnd = 1 - 0.10 * max(0, m - 1.22) / 0.2     # soften the hips
        return arr(x * h * rnd, TY + y * h * rnd, z)
    P = []
    for i in range(N + 1):
        j = i % N
        g = 0.5 + 0.5 * wob(math.cos(j / N * 6.283) * 1.4 + k.seed, math.sin(j / N * 6.283) * 1.4)
        top = 0.10 + 0.20 * max(0, min(1, g))
        th = 0.15 + 0.05 * wob(j * 0.6, k.seed)
        row = []
        for t, off in ((-0.012, -0.02), (-0.012, 0.09), (0.03, th), (0.12, th * 0.95), (top + 0.04, 0.10), (top + 0.07, -0.015)):
            h, z = height(max(t, 0))
            row.append(ring_pt(j, h + max(off, -0.02) * 0.75 + (0.05 if 0 <= off <= 0.095 and t < 0 else 0), z + off * 0.75 + (-0.05 if t < 0 else 0)))
        P.append(row)
    P[-1] = P[0]
    P = np.array(P)
    k.patch("snow", P, np.stack([np.repeat(np.arange(N + 1)[:, None] * 0.6, 6, 1), P[..., 2] * 1.3], -1) / 3, (1, 1, 1), 85, center=np.array([[0, TY, Z3 - 0.4]] * (N + 1)), shade=False)
    P = []
    for i in range(N + 1):
        j = i % N
        g = wob(math.cos(j / N * 6.283) * 1.7, math.sin(j / N * 6.283) * 1.7 + k.seed)
        low = 0.56 + 0.17 * g
        row = []
        for t, off in ((low - 0.02, -0.015), (low, 0.10), (lerp(low, 1, 0.45), 0.11), (0.93, 0.09), (1.0, 0.07)):
            h, z = height(t)
            row.append(ring_pt(j, h + off * 0.85, z + off * 0.5))
        row.append(arr(0, TY, 13.45 + 0.12))
        P.append(row)
    P[-1] = P[0]
    P = np.array(P)
    k.patch("snow", P, np.stack([np.repeat(np.arange(N + 1)[:, None] * 0.35, 6, 1), P[..., 2] * 1.2], -1) / 3, (1, 1, 1), 85, center=np.array([[0, TY, 12.0]] * (N + 1)), shade=False)
    k.beam((0, TY, 13.4), (0, TY, 14.0), 0.06, 0.06, (0, -1, 0), GOLD, mat="metal", bow=0, ends="1", spread=.02, taper=0)
    k.beam((-0.17, TY, 13.80), (0.17, TY, 13.80), 0.06, 0.06, (0, -1, 0), GOLD, mat="metal", bow=0, ends="01", spread=.02, taper=0)
    for n in ("front", "left", "right"):
        F_ = Frame(*{"front": ((-E_, TY - E_, 0), (1, 0, 0), (0, -1, 0)), "right": ((E_, TY - E_, 0), (0, 1, 0), (1, 0, 0)), "left": ((-E_, TY + E_, 0), (0, -1, 0), (-1, 0, 0))}[n])
        k.light_string([F_.pt(0.04, Z3 + 0.03, 0.04), F_.pt(2 * E_ - 0.04, Z3 + 0.03, 0.04)], hooks=0.92, gap=0.36, sag=0.08, out=F_.n)
        k.icicles(F_.pt(0.05, Z3 + 0.06, -0.01), F_.pt(2 * E_ - 0.05, Z3 + 0.06, -0.01), 2.2, 0.36)

    # nave roof
    slides = [(1, 3.4, 1.7, 0.36), (-1, 1.0, 1.6, 0.30)]
    k.roof_shell(rf, {-1: W / 2, 1: W / 2}, (Y0 + 0.08, Y1 - 0.08), rafters=1.6, purlins=(), barge=0.24)
    k.roof_shingles(rf, slides)
    k.roof_snow(rf, 0.28, slides, step=0.95, rows=(0.10, 0.55))
    for side, sx in ((1, 1), (-1, -1)):
        a, b = k.eave_points(rf, side)
        k.icicles(a, b, 1.2, 0.55)
        k.light_string([p - UP * 0.05 + arr(sx * 0.03, 0, 0) for p in (a, b)], hooks=1.25, gap=0.50, sag=0.13, out=(sx, 0, 0))

    # string of lights around the porch arch
    arc = [tf["front"].pt(TH + math.cos(t) * (PW / 2 + 0.36), PH - PW / 2 + math.sin(t) * (PW / 2 + 0.36), 0.13) for t in np.linspace(-0.35, math.pi + 0.35, 11)]
    k.light_string(arc, hooks=2, gap=0.23, sag=0.0, hang=0.0)

    # bell, hung so that it swings about the axis parallel to the front
    pv = arr(0, TY - 0.12, 9.60)

    def bell():
        lathe(k, "metal", pv, [(0.0, -0.13), (0.17, -0.14), (0.25, -0.22), (0.285, -0.42), (0.325, -0.70), (0.40, -0.90), (0.50, -1.02), (0.485, -1.05)], 14, GOLD)
        lathe(k, "metal", pv, [(0.485, -1.05), (0.33, -0.85), (0.0, -0.35)], 14, GOLD * 0.45, flip=True)
        k.beam(pv + arr(-0.72, 0, -0.01), pv + arr(0.72, 0, -0.01), 0.13, 0.15, UP, (0.20, 0.15, 0.11), mat="metal", bow=0, ends="01", spread=0.02)
        for sx in (-1, 1):
            k.beam(pv + arr(sx * 0.10, 0, 0), pv + arr(sx * 0.10, 0, -0.16), 0.05, 0.18, (0, -1, 0), IRON, mat="metal", bow=0, spread=0.02)
        k.tube("metal", [pv - UP * 0.32, pv - UP * 0.94], [0.018, 0.022], 4, IRON, shade=False)
        k.gem("metal", pv - UP * 1.0, 0.085, IRON, 6, 1.1)
    node(k, "bell", "metal", pv, True, bell)

    # rope: falls clear of the stone ledge, beside the porch arch
    rx, ry, rz = 1.42, yf - 0.40, Z2 - 0.10
    k.beam((rx, TY - BH - 0.05, rz + 0.20), (rx, ry - 0.10, rz + 0.20), 0.09, 0.10, UP, "beam", ends="1", bow=0)
    k.beam((rx, TY - SH - .04, rz - 0.42), (rx, ry + 0.22, rz + 0.15), 0.07, 0.07, UP, "beam", bow=0)
    k.tube("metal", [(rx - 0.035, ry, rz + 0.10), (rx + 0.035, ry, rz + 0.10)], [0.075, 0.075], 8, IRON, caps="01")

    def rope():
        hemp = arr(0.80, 0.62, 0.40)
        z = np.array([rz + 0.08, 5.6, 3.9, 2.35])
        k.tube("fabric", [(rx + 0.006 * math.sin(i * 2.1), ry, q) for i, q in enumerate(z)], 0.021, 5, hemp, shade=False)
        for i in range(5):  # woollen grip in red and white
            a, b = 2.35 - i * 0.15, 2.35 - (i + 1) * 0.15
            k.tube("fabric", [(rx, ry, a), (rx, ry, (a + b) / 2), (rx, ry, b)], [0.030, 0.043, 0.030], 5, (0.66, 0.06, 0.05) if i % 2 == 0 else (0.95, 0.92, 0.86), shade=False, crease=80)
        k.tube("fabric", [(rx, ry, 1.60), (rx, ry, 1.36)], 0.021, 5, hemp, shade=False)
        k.tube("fabric", [(rx, ry, 1.38), (rx, ry, 1.33), (rx, ry, 1.20)], [0.030, 0.050, 0.045], 6, hemp, caps="1", shade=False, crease=80)
    node(k, "bell-rope", "fabric", (rx, ry, rz + 0.08), False, rope)
    k.empties.append(("spot-bell", arr(rx, ry - 0.42, 0), math.pi))
    k.lights.append(("porch", arr(0.0, TY - 1.05, 7.95), None, (0.08,), 1.2))
    k.lights.append(("porch", arr(0.6, TY + 0.75, 8.1), None, (0.08,), 0.5))
    # wall lantern beside the rope
    k.lantern((rx + 0.02, yf - 0.24, 2.85), 0.8, bracket=(rx + 0.02, yf - 0.02, 3.28))

    out = [(-TH - .1, yf - .1), (TH + .1, yf - .1), (TH + .1, Y0 - .02), (W / 2 + .04, Y0 - .02), (W / 2 + .04, Y1 + .04), (-W / 2 - .04, Y1 + .04), (-W / 2 - .04, Y0 - .02), (-TH - .1, Y0 - .02)]
    k.drift(out, [(0, yf - 0.2, 1.15), (rx, ry - 0.42, 0.55)], height=0.36, step=1.0)
    # colliders: nave, the two sides of the porch; the porch itself stays open
    k.box_collider(0, (Y0 + Y1) / 2, W / 2 + 0.06, D / 2)
    side = (TH + 0.05 - ix) / 2
    for sx in (-1, 1):
        k.box_collider(sx * (ix + side), (yf + Y0) / 2, side, (Y0 - yf) / 2)
        k.box_collider(sx * (PW / 2 + ix) / 2, yf + 0.2, (ix - PW / 2) / 2, 0.22)
    return k


# ---------------------------------------------------------------- stalls
def tent(k, rf, stripes, colors, wall_t, base=0.20, scallop=0.20, cover=None):
    """Striped cloth roof with a scalloped edge on both eaves, plain gable cloths and snow."""
    cl = [np.asarray(c, float) for c in colors]
    xs = np.linspace(rf.s0, rf.s1, stripes + 1)
    for side in (-1, 1):
        run, slope = rf.sides[side]
        out = rf.T * side
        for i in range(stripes):
            P = [[rf.pt(s, side * max(t, 1e-6) * run) - UP * 0.008 * math.sin(math.pi * t) for t in (0, 0.5, 1)] for s in xs[i:i + 2]]
            U = [[(s / 0.6, t * run / 0.6) for t in (0, .5, 1)] for s in xs[i:i + 2]]
            k.patch("fabric", P, U, cl[i % 2], 60, out=UP, shade=False)
            m = (xs[i] + xs[i + 1]) / 2
            V = [[rf.pt(s, side * run) + out * e, rf.pt(s, side * run) - UP * d + out * e] for s, d, e in ((xs[i], scallop * .62, 0), (m, scallop, 0.012), (xs[i + 1], scallop * .62, 0))]
            k.patch("fabric", V, [[(a, 0), (a, .33)] for a in (0, .25, .5)], cl[i % 2] * 0.95, 60, out=out, shade=False)
        a, b = (rf.pt(s, side * run) - out * 0.012 for s in (rf.s0, rf.s1))
        k.quad("fabric", [a, b, b - UP * scallop * 0.62, a - UP * scallop * 0.62], cl[0] * 0.6, -out, shade=False)
        P = [[rf.pt(s, side * max(t, 1e-6) * run) - UP * (0.008 * math.sin(math.pi * t) + 0.012) for t in (0, 0.5, 1)] for s in (rf.s0, rf.s1)]
        k.patch("fabric", P, [[(s / 0.6, t * 2) for t in (0, .5, 1)] for s in (rf.s0, rf.s1)], cl[0] * 0.8, 60, out=-UP, shade=False)
    for s, d in ((rf.s0, -1), (rf.s1, 1)):   # gable cloths
        L, R = rf.pt(s, -rf.sides[-1][0]), rf.pt(s, rf.sides[1][0])
        T = rf.pt(s, 1e-6)
        n = 6 if d < 0 else 3
        for a, b in ((L, T), (T, R)):
            for i in range(n):
                p, q = lerp(a, b, i / n), lerp(a, b, (i + 1) / n)
                V = [[p, p - UP * 0.13], [(p + q) / 2, (p + q) / 2 - UP * 0.21], [q, q - UP * 0.13]]
                k.patch("fabric", V, [[(x, 0), (x, .3)] for x in (0, .3, .6)], cl[(i + (a is L)) % 2], 60, out=rf.S * d, shade=False)
            n_ = -rf.S * d * 0.012
            k.quad("fabric", [a + n_, b + n_, b - UP * 0.128 + n_, a - UP * 0.128 + n_], cl[0] * .6, -rf.S * d, shade=False)
    k.roof_snow(rf, base, (), step=0.6, rows=(0.14, 0.60), over=0.0, cover=cover)


def crate(k, c, w, d, h, tone="trim", fill=None):
    """Open wooden box; fill is called with the height of its contents."""
    x, y, z = c
    f = box_frames(w, d, x, y, z)
    for n, F_ in f.items():
        L = w if n in ("front", "back") else d
        t = k.tone(tone, 0.15)
        k.quad("wood", [F_.pt(0, 0), F_.pt(L, 0), F_.pt(L, h), F_.pt(0, h)], t, F_.n, shade=False)
        k.quad("wood", [F_.pt(0.02, h * .4, -.02), F_.pt(L - .02, h * .4, -.02), F_.pt(L - .02, h, -.02), F_.pt(0.02, h, -.02)], t * 0.6, -F_.n, shade=False)
        k.quad("wood", [F_.pt(0, h), F_.pt(L, h), F_.pt(L - .02, h, -.02), F_.pt(.02, h, -.02)], t, UP, shade=False)
    k.quad("wood", [(x - w / 2, y - d / 2, z + h * .45), (x + w / 2, y - d / 2, z + h * .45), (x + w / 2, y + d / 2, z + h * .45), (x - w / 2, y + d / 2, z + h * .45)], k.tone(tone) * .4, UP, shade=False)
    if fill:
        fill(z + h * 0.72)


def bottle(k, p, h, col, r=0.045, cork=(0.75, 0.55, 0.36)):
    p = np.asarray(p, float)
    k.tube("ice", [p, p + UP * h * 0.58, p + UP * h * 0.74, p + UP * h], [r, r, r * 0.36, r * 0.34], 6, col, crease=70, shade=False, spin=k.r(1))
    k.tube("wood", [p + UP * h * 0.99, p + UP * (h + 0.025)], [r * 0.40, r * 0.36], 4, cork, caps="1", shade=False)


def parcel(k, c, w, d, h, paper, ribbon, turn=0.0):
    c = np.asarray(c, float)
    x, y = arr(math.cos(turn), math.sin(turn), 0), arr(-math.sin(turn), math.cos(turn), 0)
    q = lambda a, b, z, e=0.0: c + x * a * (w / 2 + e) + y * b * (d / 2 + e) + UP * (z * (h + e))
    for a, b, o in (((-1, -1), (1, -1), -y), ((1, -1), (1, 1), x), ((1, 1), (-1, 1), y), ((-1, 1), (-1, -1), -x)):
        k.quad("fabric", [q(*a, 0), q(*b, 0), q(*b, 1), q(*a, 1)], paper, o, shade=False)
        m = lambda t, z: lerp(q(*a, z, 0.004), q(*b, z, 0.004), t)
        k.quad("fabric", [m(.43, 0), m(.57, 0), m(.57, 1), m(.43, 1)], ribbon, o, shade=False)
    k.quad("fabric", [q(-1, -1, 1), q(1, -1, 1), q(1, 1, 1), q(-1, 1, 1)], paper, UP, shade=False)
    k.quad("fabric", [q(-1, -.14, 1, .004), q(1, -.14, 1, .004), q(1, .14, 1, .004), q(-1, .14, 1, .004)], ribbon, UP, shade=False)
    k.quad("fabric", [q(-.14, -1, 1, .006), q(.14, -1, 1, .006), q(.14, 1, 1, .006), q(-.14, 1, 1, .006)], ribbon, UP, shade=False)
    for sg in (-1, 1):
        t = q(0, 0, 1, .005)
        k.spike("fabric", t + x * sg * 0.055 + UP * 0.045, t, 0.032, ribbon, 4, cap=True)


def stall_body(k, W, D, post, H, tone_front="board"):
    """Posts, counter with a boarded front, back wall with a shelf."""
    x, y = W / 2 - 0.08, D / 2 - 0.08
    for sx in (-1, 1):
        for sy in (-1, 1):
            k.beam((sx * x, sy * y, 0), (sx * x, sy * y, H), post, post, (0, -1, 0), "beam", segs=2, bow=0.018, chamfer=0.018 if sy < 0 else 0)
        k.beam((sx * x, -y, H - 0.05), (sx * x, y, H - 0.05), 0.09, 0.10, UP, "beam")
        k.beam((sx * (x - .04), -y, H - 0.50), (sx * (x - 0.42), -y, H - 0.08), 0.07, 0.07, (0, -1, 0), "beam", bow=0.02)
    for sy in (-1, 1):
        k.beam((-x - .1, sy * y, H - 0.02), (x + .1, sy * y, H - 0.02), 0.10, 0.12, UP, "beam", segs=2, ends="01")
    front = Frame((-x + post / 2, -y + 0.02, 0.0), (1, 0, 0), (0, -1, 0))
    L = 2 * x - post
    k.board_wall(front, L, 0.06, 0.88, width=0.19, tone=tone_front)
    k.board_wall(Frame((x - 0.0, -y + 0.05, 0), (0, 1, 0), (1, 0, 0)), 2 * y - 0.1, 0.06, 0.88, width=0.24, tone=tone_front)
    k.board_wall(Frame((-x + 0.0, y - 0.05, 0), (0, -1, 0), (-1, 0, 0)), 2 * y - 0.1, 0.06, 0.88, width=0.24, tone=tone_front)
    k.board_wall(Frame((x, y, 0), (-1, 0, 0), (0, 1, 0)), 2 * x, 0.06, H - 0.08, width=0.30, tone=tone_front)
    k.board_wall(Frame((-x, y - 0.03, 0), (1, 0, 0), (0, -1, 0)), 2 * x, 0.06, H - 0.08, width=0.30, tone=tone_front)
    dark = k.tone(tone_front) * 0.7   # inside of the counter
    yb = -y + 0.045
    for sx in (-1, 1):
        k.quad("wood", [(sx * (x - .02), yb, .06), (sx * (x - .02), y, .06), (sx * (x - .02), y, .88), (sx * (x - .02), yb, .88)], dark, (-sx, 0, 0), shade=False)
    k.quad("wood", [(-x, yb, .06), (x, yb, .06), (x, yb, .88), (-x, yb, .88)], dark, (0, 1, 0), shade=False)
    k.beam((-x - 0.10, -y + 0.16, 0.92), (x + 0.10, -y + 0.16, 0.92), 0.56, 0.06, UP, "trim", segs=2, ends="01", spread=0.05)
    k.beam((-x + .05, y - 0.17, 1.42), (x - .05, y - 0.17, 1.42), 0.26, 0.045, UP, "trim", spread=0.05)
    k.box_collider(0, 0, W / 2, D / 2)
    return front


def stall_a():
    """Red and cream canopy, bottles, parcels and a barrel."""
    k = Kit("stall-a", -9.5, 14, dict(board=(0.84, 0.58, 0.38), beam=(0.56, 0.37, 0.24), trim=(0.94, 0.70, 0.48), barge=(0.6, 0.4, 0.26), soffit=(0.8, 0.56, 0.37), door=(.5, .3, .2), shutter=(.5, .3, .2)))
    W, D, H = 3.0, 1.9, 2.18
    rf = Roof((0, 0.0), (1, 0), (0, 1), 2.92, {-1: (1.22, 0.56), 1: (1.05, 0.62)}, -1.62, 1.62, th=0.0)
    stall_body(k, W, D, 0.11, H)
    tent(k, rf, 11, ((0.94, 0.88, 0.76), (0.62, 0.075, 0.06)), H, cover={-1: 0.50, 1: 0.8})
    y, z = -0.72, 0.95
    glass = [(0.30, 0.62, 0.28), (0.85, 0.42, 0.14), (0.62, 0.16, 0.12), (0.36, 0.60, 0.42)]
    for i in range(5):
        bottle(k, (-1.18 + i * 0.125 + k.r(0.01), y + 0.05 + (0.09 if i % 2 else 0), z), k.r(0.27, 0.33), glass[i % 4])
    crate(k, (-0.32, y + 0.02, z), 0.40, 0.30, 0.17, fill=lambda h: [bottle(k, (-0.44 + i * 0.12, y + 0.02 + 0.06 * (-1) ** i, h - .1), 0.26, glass[(i + 1) % 4], 0.04) for i in range(3)])
    cream, red, green = (0.95, 0.88, 0.72), (0.62, 0.06, 0.05), (0.14, 0.32, 0.17)
    parcel(k, (0.24, y + 0.02, z), 0.26, 0.24, 0.20, red, cream, 0.15)
    parcel(k, (0.56, y + 0.08, z), 0.22, 0.22, 0.28, green, GOLD, -0.2)
    parcel(k, (0.26, y + 0.03, z + 0.20), 0.17, 0.16, 0.12, cream, red, 0.5)
    parcel(k, (0.92, y - 0.02, z), 0.34, 0.24, 0.15, cream, red, 0.08)
    parcel(k, (0.90, y + 0.0, z + 0.15), 0.20, 0.18, 0.15, (0.20, 0.30, 0.48), cream, -0.25)
    for i in range(6):
        bottle(k, (-1.05 + i * 0.17, 0.70, 1.445), k.r(0.24, 0.32), glass[(i * 3) % 4])
    parcel(k, (0.35, 0.68, 1.445), 0.24, 0.2, 0.2, green, red, 0.1)
    parcel(k, (0.80, 0.68, 1.445), 0.28, 0.2, 0.26, red, cream, -0.1)
    # barrel beside the counter
    c = arr(-1.86, -0.55, 0)
    t = k.tone("trim")
    k.tube("wood", [c, c + UP * .22, c + UP * .56, c + UP * .78], [.24, .29, .29, .24], 9, t, caps="1", crease=60)
    for h in (0.14, 0.62):
        k.tube("metal", [c + UP * h, c + UP * (h + .06)], [.285, .295] if h < .3 else [.292, .275], 9, IRON, dens=0.7)
    k.snow_pad(c + UP * .78, .44, .44, .13, n=2)
    k.round_collider(-1.86, -0.55, 0.3)
    e = rf.pt(rf.s0, -1.22), rf.pt(rf.s1, -1.22)
    k.light_string([(p[0], p[1] - 0.04, p[2] - 0.10) for p in e], hooks=0.8, gap=0.22, sag=0.08)
    k.lantern((0, -0.35, 1.98), 0.9)
    k.beam((0, -0.35, 2.31), (0, -0.35, 2.75), .012, .012, (1, 0, 0), IRON, mat="metal", bow=0, dens=0.4)
    k.drift(plan(W - .1, D - .1), [(0, -1.1, 0.7)], height=0.20, reach=0.5, step=0.6)
    return k


def stall_b():
    """Green and cream canopy with the gable to the front: fruit, bread, wreaths and gingerbread."""
    k = Kit("stall-b", 10, 14, dict(board=(0.72, 0.48, 0.31), beam=(0.48, 0.32, 0.21), trim=(0.84, 0.61, 0.41), barge=(0.6, 0.4, 0.26), soffit=(0.8, 0.56, 0.37), door=(.5, .3, .2), shutter=(.5, .3, .2)))
    W, D, H = 3.0, 1.9, 2.10
    rf = Roof((0, 0), (0, 1), (1, 0), 3.12, {-1: (1.68, 0.58), 1: (1.68, 0.58)}, -1.22, 1.08, th=0.0)
    stall_body(k, W, D, 0.12, H)
    tent(k, rf, 8, ((0.93, 0.88, 0.77), (0.13, 0.33, 0.19)), H, cover={-1: 0.62, 1: 0.74})
    y, z = -0.72, 0.95

    def fruit(cx, col, w=0.40, d=0.32):
        def fill(h):
            for i in range(9):
                k.fruit((cx - w * .34 + (i % 3) * w * .34 + k.r(.012), y - d * .26 + (i // 3) * d * .27, h + k.r(0, .035)), 0.062, np.clip(np.asarray(col) * k.r(.8, 1.15), 0, 1))
        crate(k, (cx, y, z), w, d, 0.15, fill=fill)
    fruit(-1.08, (0.72, 0.07, 0.05)), fruit(-0.62, (0.95, 0.42, 0.07)), fruit(-0.16, (0.42, 0.60, 0.14))
    crust = arr(0.74, 0.40, 0.17)
    crate(k, (0.42, y, z), 0.50, 0.34, 0.12)
    for i in range(3):  # loaves
        a = arr(0.27 + i * 0.15, y - 0.13, z + 0.17)
        k.tube("fabric", [a, a + arr(.01, .06, .012), a + arr(0, .20, .012), a + arr(0, .27, 0)], [0.022, .062, .062, .022], 6, crust * k.r(.8, 1.1), caps="01", crease=80, shade=False)
    # mugs
    for i in range(3):
        p = arr(0.86 + i * 0.13, y + 0.03 * (-1) ** i, z)
        col = [(0.66, 0.09, 0.07), (0.93, 0.88, 0.78), (0.16, 0.34, 0.22)][i]
        k.tube("plaster", [p, p + UP * .11], [.042, .046], 7, col, caps="1", crease=60, shade=False, capcol=(0.18, 0.08, 0.05))
    # gingerbread hearts on ribbons below the front beam
    for i in range(5):
        x = -1.05 + i * 0.52 + k.r(0.03)
        yb, zt, s = -0.98, 1.98, k.r(0.085, 0.11)
        c = arr(x, yb, zt - 0.20 - s)
        pts = [(0, -1.05), (0.95, 0.10), (0.80, 0.72), (0.38, 0.86), (0, 0.50), (-0.38, 0.86), (-0.80, 0.72), (-0.95, 0.10)]
        for sg in (-1, 1):
            v = [c + arr(a * s, sg * 0.003, b * s) for a, b in pts]
            order = list(range(8)) if sg < 0 else list(range(8))[::-1]
            k._add("fabric", v, [order], [[(pts[q][0] * .15, pts[q][1] * .15) for q in order]], [[crust * arr(.62, .5, .42)] * 8], 30, 0.7)
        k.beam((x, yb, zt - 0.20 - s * .5), (x, yb, zt), .014, .006, (0, -1, 0), (.66, .06, .05), mat="fabric", omit="lr", bow=0, dens=0.4)
        k.gem("fabric", c + arr(0, -0.014, 0.0), s * 0.34, (.95, .9, .84), 4, 1.0)
    for x, r in ((-0.62, 0.20), (0.66, 0.22)):
        k.wreath((x, 0.80, 1.82), (0, -1, 0), r, spikes=14)
    for i in range(3):
        parcel(k, (-0.95 + i * 0.75, 0.68, 1.445), 0.2, 0.16, 0.10, [(0.62, 0.06, 0.05), (.95, .88, .72), (.14, .32, .17), (.62, .06, .05)][i], [(.95, .88, .72), (.62, .06, .05), GOLD, GOLD][i], k.r(.2))
    # sack and small fir in a pot at the side
    c = arr(1.86, -0.62, 0)
    k.tube("fabric", [c, c + UP * .14, c + UP * .40, c + UP * .50, c + UP * .58], [.19, .23, .18, .09, .13], 7, (0.78, 0.60, 0.40), caps="1", crease=80, shade=False)
    k.round_collider(1.86, -0.62, 0.25)
    # gable and eave lights
    pts = [rf.pt(rf.s0, -1.68), rf.pt(rf.s0, 1e-6), rf.pt(rf.s0, 1.68)]
    k.light_string([(p[0], p[1] - 0.05, p[2] - 0.13) for p in pts], hooks=0.75, gap=0.23, sag=0.06)
    k.lantern((0, -0.30, 2.00), 0.9)
    k.beam((0, -0.30, 2.33), (0, -0.30, 3.05), .012, .012, (1, 0, 0), IRON, mat="metal", bow=0, dens=0.4)
    k.drift(plan(W - .1, D - .1), [(0, -1.1, 0.7)], height=0.20, reach=0.5, step=0.6)
    return k


OTHERS = [church, stall_a, stall_b]
