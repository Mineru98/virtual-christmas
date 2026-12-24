"""Duffle coat, fur trims, long hair and eyelashes of character-b, and the textures only she needs.

    ct = importlib.import_module("character-coat")
    ct.felt(230, 420, 5, "#B4303B", 1)                 # texture panels, same conventions as character-textures
    loops, near, body = ct.coat(b, ...)                # shapes, same conventions as character-mesh
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
cc = importlib.import_module("character-common")
tx = importlib.import_module("character-textures")
ms = importlib.import_module("character-mesh")
smooth, vec, unit = cc.smooth, ms.vec, ms.unit


# ================================================================ textures

def felt(w, h, pad, color, seed, seams=(), macro=None):
    """Milled wool: short matted fibres in all directions, a little nap and uneven dye.

    seams: poly-lines in texels. Each one gets a pressed groove with a row of stitches on both sides.
    """
    base = cc.hex_linear(color)
    rng = np.random.default_rng(seed)
    cv, fz = tx.Canvas(w, h, pad), tx.Canvas(w, h, pad)
    H, W = int(np.ceil(h) + 2 * pad), int(np.ceil(w) + 2 * pad)
    n = int(W * H * 0.55)
    t = np.linspace(0, 1, 30)[None, :]
    x0, y0 = rng.uniform(-pad - 6, w + pad + 6, n), rng.uniform(-pad - 6, h + pad + 6, n)
    a = rng.uniform(0, 2 * np.pi, n)[:, None] + rng.normal(0, 1.6, n)[:, None] * t
    ln = rng.uniform(5, 13, n)[:, None]
    x = x0[:, None] + np.cumsum(np.cos(a), 1) / 30 * ln
    y = y0[:, None] + np.cumsum(np.sin(a), 1) / 30 * ln
    clump = cc.fbm(H, W, H / 7, W / 7, 2, seed + 1)
    ci = clump[np.clip((y0 + pad).astype(int), 0, H - 1), np.clip((x0 + pad).astype(int), 0, W - 1)]
    z = (rng.uniform(-1.0, 0.5, n) + 0.9 * ci)[:, None] + 0.5 * np.sin(np.pi * t)
    tone = (rng.uniform(0.80, 1.20, n) * (1 + 0.10 * ci))[:, None]
    s = base[None, :] * tone
    r = rng.uniform(0.34, 0.60, n)[:, None]
    cv.spheres(x, y, np.broadcast_to(z, x.shape), np.broadcast_to(r, x.shape), np.repeat(s[:, None], 30, 1).reshape(-1, 3))
    tx.fuzz(fz, rng, int(W * H * 0.09), w, h, 9, 2.0, base * 1.7 + 0.012, radius=0.14, pad=pad)
    ridge = np.zeros((H, W))
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    for line in seams:
        p = np.asarray(line, float) + pad
        d = np.full((H, W), 99.0)
        for q0, q1 in zip(p[:-1], p[1:]):
            e = q1 - q0
            k = np.clip(((xx - q0[0]) * e[0] + (yy - q0[1]) * e[1]) / (e @ e), 0, 1)
            d = np.minimum(d, np.hypot(xx - q0[0] - k * e[0], yy - q0[1] - k * e[1]))
        ridge += -3.4 * np.exp(-(d / 1.5) ** 2) + 1.6 * np.exp(-((d - 5.0) / 3.2) ** 2)
    if macro is not None:
        ridge = ridge + macro
    out = tx.finish(cv, relief=0.32, rough=0.94, cavity=0.35, ao_depth=0.45, macro=ridge / 0.32 * 0.8, loose=fz, loose_mix=0.45, under=base * 0.80)
    dye = cc.fbm(H, W, H / 60, W / 60, 3, seed + 3)
    out.color = out.color * (1 + 0.075 * dye + 0.05 * clump)[:, :, None]
    groove = np.clip(-ridge, 0, 3) / 3 if len(seams) else 0
    if len(seams):
        g = np.zeros((H, W))
        for line in seams:
            p = np.asarray(line, float) + pad
            for q0, q1 in zip(p[:-1], p[1:]):
                e = q1 - q0
                k = np.clip(((xx - q0[0]) * e[0] + (yy - q0[1]) * e[1]) / (e @ e), 0, 1)
                g = np.maximum(g, np.exp(-(np.hypot(xx - q0[0] - k * e[0], yy - q0[1] - k * e[1]) / 1.6) ** 2))
        out.color *= (1 - 0.45 * g)[:, :, None]
        out.ao *= 1 - 0.45 * g
    return out


def white(panel, color, depth=1.0, level=75, floor=0.30):
    """White wool and fur: the lit crowns get the target colour, the grooves stay clearly darker."""
    shade = floor + (1 - floor) * np.clip(panel.ao, 0, 1) ** depth
    lum = panel.color.mean(axis=2)
    lum = lum / np.percentile(lum, level) * shade
    lum = lum / np.percentile(lum, level)
    cool = np.array([0.965, 0.985, 1.03])                       # shadows of white wool lean to blue
    k = np.clip(lum, 0, 1.06)[:, :, None]
    panel.color = np.clip(cc.hex_linear(color) * k * (cool ** (1 - np.clip(k, 0, 1))), 0, 1)
    return panel


def fine_rib(w, h, pad, color, seed, pitch=5.0):
    """Wool tights: narrow vertical ribs with a hint of the stitches."""
    H, W = int(np.ceil(h) + 2 * pad), int(np.ceil(w) + 2 * pad)
    s = 3
    y, x = (np.mgrid[0:H * s, 0:W * s] + 0.5) / s
    j = cc.fbm(H * s, W * s, H / 18, W / 9, 2, seed)
    c = np.cos(2 * np.pi * (x - pad + 0.35 * j) / pitch)
    st = np.cos(2 * np.pi * (y / 2.8 + 0.18 * np.abs(((x - pad) / pitch) % 1 - 0.5)))
    fine = cc.fbm(H * s, W * s, H / 1.3, W / 1.3, 1, seed + 1)
    hh = cc.shrink(1.05 * np.sign(c) * np.abs(c) ** 0.8 + 0.22 * st * (c > -0.2) + 0.25 * fine, s)
    lo = cc.shrink(smooth(c, -1.0, 0.4), s)
    tone = cc.fbm(H, W, 6, 5, 3, seed + 2)
    rgb = cc.hex_linear(color)[None, None, :] * (0.55 + 0.55 * lo + 0.07 * tone + 0.06 * cc.shrink(fine, s))[:, :, None]
    return tx._surface(hh, rgb, 0.90 - 0.04 * lo, 0.62 + 0.38 * lo, pad, 0.8)


def wood(w, h, pad, color, seed):
    """Pale turned wood, grain along x."""
    H, W = int(h + 2 * pad), int(w + 2 * pad)
    s = 3
    n = cc.shrink(cc.fbm(H * s, W * s, H / 2.0, W / 26, 3, seed), s)
    m = cc.fbm(H, W, H / 9, W / 40, 2, seed + 1)
    y = np.mgrid[0:H, 0:W][0]
    line = 0.5 + 0.5 * np.cos(2 * np.pi * (y / 5.2 + 0.9 * m))
    rgb = cc.hex_linear(color)[None, None, :] * (1 + 0.24 * n - 0.42 * line ** 3)[:, :, None]
    rgb = rgb * (1 - np.array([0.0, 0.05, 0.12]) * (line ** 3)[:, :, None])
    return tx._surface(0.35 * n - 0.4 * line ** 3, rgb, 0.52 + 0.08 * n, np.ones((H, W)), pad, 0.8)


def silk_hair(w, h, pad, color, seed, count=520, r=0.40, tips=0.25, wave=0.05, solid=False):
    """Long smooth hair: many fine strands in soft bundles, root at the top. Not solid: the ends run out hair by hair."""
    rng = np.random.default_rng(seed)
    base = cc.hex_linear(color)
    cv = tx.Canvas(w, h, pad)
    n = int(h / (r * 0.5))
    t = np.linspace(0, 1, n)[None, :]
    groups = max(4, int(w / 12))
    g = rng.integers(0, groups, count)
    gx = (np.arange(groups) + 0.5) / groups * w
    gend, gph = rng.uniform(0, 1, groups), rng.uniform(0, 2 * np.pi, groups)
    off = rng.uniform(-0.62, 0.62, count)
    x0 = gx[g] + off * w / groups
    end = np.full(count, -pad - 2.0) if solid else h * tips * np.clip(gend[g] * 0.70 + 0.35 * np.abs(off) + rng.normal(0, 0.12, count), 0, 1.1)
    y = (h + pad + 2) + (end[:, None] - (h + pad + 2)) * t
    x = (x0[:, None] + (gx[g] - x0)[:, None] * (0 if solid else 0.80) * t ** 3 + w * wave * np.sin(gph[g][:, None] + t * 3.4) * t
         + rng.normal(0, 0.8, (count, 1)) * np.sin(t * 5 + rng.uniform(0, 6, (count, 1))))
    z = (1.7 * np.sqrt(np.clip(1 - (off * 1.4) ** 2, 0, 1)) + 0.5 * np.sin(g * 2.4) + rng.normal(0, 0.22, count))[:, None] + 0.25 * np.sin(t * 7 + g[:, None])
    s = base[None, :] * (rng.uniform(0.90, 1.12, groups)[g] * np.exp(rng.normal(0, 0.17, count)))[:, None]
    s = s * (1 + rng.normal(0, 0.035, (count, 1)) * np.array([1.0, 0.2, -0.8]))
    cv.spheres(x, y, np.broadcast_to(z, x.shape), np.broadcast_to(r * (1 - 0.45 * t ** 3), x.shape), np.repeat(s[:, None, :], n, 1).reshape(-1, 3))
    return tx.finish(cv, relief=0.46, rough=0.55, cavity=0.30, ao_depth=0.7, alpha=not solid, rough_var=0.10, under=base * 0.6)


def fur_band(w, h, pad, color, seed, length=24.0, clump=9.0, r=0.46):
    """Fluffy white trim: tufts combed downwards that overlap like feathers. Repeats along x."""
    rng = np.random.default_rng(seed)
    base = cc.hex_linear(color)
    cv = tx.Canvas(w, h, pad)
    m = int(w * (h + 2 * length) / clump ** 2 * 1.5)
    kx, ky = rng.uniform(0, w, m), rng.uniform(-pad - 4, h + length, m)
    ka = -np.pi / 2 + rng.normal(0, 0.42, m)
    kt, kl = rng.uniform(0.84, 1.10, m), length * rng.uniform(0.7, 1.15, m)
    per = 26
    i = np.repeat(np.arange(m), per)
    n = len(i)
    q = np.linspace(0, 1, int(length / (r * 0.45)))[None, :]
    ox = rng.normal(0, clump * 0.36, n)
    a = (ka[i] + rng.normal(0, 0.16, n))[:, None] + (rng.normal(0, 0.55, m)[i] + rng.normal(0, 0.25, n))[:, None] * q
    ln = (kl[i] * rng.uniform(0.7, 1.1, n))[:, None]
    x = kx[i][:, None] + ox[:, None] * (1 - 0.72 * q ** 1.5) + np.cumsum(np.cos(a), 1) / q.shape[1] * ln
    y = (ky[i] + rng.normal(0, clump * 0.3, n))[:, None] + np.cumsum(np.sin(a), 1) / q.shape[1] * ln
    z = rng.uniform(-1.2, 0.2, n)[:, None] + (1.0 - (ox / clump) ** 2 * 2)[:, None] + 3.4 * np.sin(np.pi * (0.10 + 0.62 * q)) - 1.0 * q
    s = base[None, None, :] * (0.55 + 0.55 * q[:, :, None]) * (kt[i] * rng.uniform(0.9, 1.1, n))[:, None, None]
    rr = np.broadcast_to(r * (1 - 0.45 * q ** 2), x.shape)
    for ox_ in (-w, 0, w):
        keep = (x.max(1) + ox_ > -pad - 2) & (x.min(1) + ox_ < w + pad + 2)
        if keep.any():
            cv.spheres(x[keep] + ox_, y[keep], z[keep], rr[keep], s[keep].reshape(-1, 3))
    return tx.finish(cv, relief=0.50, rough=0.94, cavity=0.35, ao_depth=0.7, under=base * 0.62)


# ================================================================ coat

def coat(b, table, z_rows, drop, arm, island, J, hem_bones, cols=40, power=2.25, scale=1.0, hole=(4, 9), wave=0.011,
         y0=0.0046, blend=0.30):
    """A-line body of the coat down to the middle of the fur trim. Same return values as character-mesh.sweater.

    table: height, half width, front depth, back depth. hole: rows between which the armholes lie.
    """
    tb = np.array(table, float)
    a = np.arange(cols) / cols * 2 * np.pi
    P = []
    for z in z_rows:
        rx, rf, rk = [float(ms.curve(z, tb[:, 0], tb[:, k])) for k in (1, 2, 3)]
        q = ms.ring(rx, rf, rk, cols, power)
        low = smooth(z, z_rows[0] + blend * scale, z_rows[0])
        P.append(np.stack([q[:, 0], q[:, 1] + y0, z - drop * low * np.cos(a) ** 2], 1))
    P = np.array(P)
    n = unit(np.cross(np.roll(P, -1, 1) - np.roll(P, 1, 1), np.gradient(P, axis=0)))
    low = smooth(np.asarray(z_rows), z_rows[0] + blend * scale, z_rows[0])[:, None] ** 1.3
    front = 0.45 + 0.55 * smooth(np.abs(np.sin(a / 2)), 0.12, 0.42)                 # the placket keeps the front calm
    d = wave * low * (np.sin(7 * a + 0.7) + 0.55 * np.sin(4 * a + 2.1) + 0.30 * np.sin(11 * a + 0.4)) * front
    # soft creases below the arms and across the back
    d = d + 0.0040 * np.exp(-((P[..., 2] - 0.60 * scale / 0.9128) / 0.030) ** 2) * np.sin(3 * a + 1.0)
    P = P + n * d[..., None]
    W = ms.body_weights(b, P, arm, J, hem_bones, scale)
    iw, ih = island
    v = ms.row_lengths(P)
    zz, quarter = ms.zigzag(cols, 4), cols // 4
    r0, r1 = hole

    def rep(r, c):
        return 1 if c // quarter == 3 else (2 if c // quarter == 1 else 0)

    def keep(r, c):
        return not any(r0 <= r < r1 and m - 2 <= c < m + 2 for m in (quarter, cols - quarter))
    idx = b.points(P, W).reshape(P.shape[:2])
    b.quads(idx, zz[None, :] * iw, (v / v[-1] * ih)[:, None], "coat", "sweater", wrap=True, rep=rep, keep=keep)
    loops = {}
    for side, m in ((1, quarter), (-1, cols - quarter)):
        g = lambda r, c: idx[r, m - side * c]
        loops[side] = np.array([g(r1, 0), g(r1, 1), g(r1, 2)] + [g(r, 2) for r in range(r1 - 1, r0, -1)]
                               + [g(r0, 2), g(r0, 1), g(r0, 0), g(r0, -1), g(r0, -2)]
                               + [g(r, -2) for r in range(r0 + 1, r1)] + [g(r1, -2), g(r1, -1)])
    near = idx[max(r0 - 1, 0):r1 + 1]
    pick = np.concatenate([near[:, (m + k) % cols] for m in (quarter, cols - quarter) for k in range(-3, 4)])
    return loops, pick, idx


def fur_hem(b, loop, r, arm, J, hem_bones, island, cards, lining, scale=1.0, seed=3, squash=0.92):
    """Fur tube around the hem. loop: lowest ring of the coat. Tufts break the outline above and below."""
    C = b.arrays()[0][loop]
    n = len(loop)
    t = np.roll(C, -1, 0) - np.roll(C, 1, 0)
    out = unit(np.cross(t, vec(0, 0, 1)) * vec(1, 1, 0))
    c = C - out * 0.004 * scale
    a = np.arange(n) / n * 2 * np.pi
    rng = np.random.default_rng(seed)
    P = []
    for q in np.radians([-155, -100, -52, -6, 38, 82]):
        rr = r * (1 + 0.055 * np.sin(9 * a + 1.3 + q) + rng.uniform(-0.045, 0.045, n))
        P.append(c + out * (np.cos(q) * rr * squash)[:, None] + vec(0, 0, 1) * (np.sin(q) * rr)[:, None])
    P = np.array(P)
    W = ms.body_weights(b, P, arm, J, hem_bones, scale)
    # the whole section follows its upper edge, so that the tube keeps its thickness
    W = np.repeat(ms.body_weights(b, c[None], arm, J, hem_bones, scale), len(P), 0)
    iw, ih = island
    v = ms.row_lengths(P)
    reps = 8
    per = n // reps
    idx = b.grid(P, W, ms.zigzag(n, reps)[None, :] * iw, (v / v[-1] * ih)[:, None], "rib", "sweater-hem", wrap=True,
                 rep=lambda r_, k: 1 if k // per == 7 else (2 if k // per == 3 else 0))
    down = np.repeat(vec(0, 0, -1)[None], n, 0)
    ms.fur_fringe(b, P[1] * 0.45 + P[2] * 0.55, unit(out - vec(0, 0, 0.5)), unit(down + out * 0.30), W[0], 0.030 * scale, cards, "sweater-hem",
                  seed=seed, every=2, sink=0.42)
    ms.fur_fringe(b, P[4] * 0.45 + P[5] * 0.55, unit(out + vec(0, 0, 0.5)), unit(out * 0.35 - down), W[0], 0.022 * scale, cards, "sweater-hem",
                  seed=seed + 1, every=2, sink=0.42)
    b.close(idx[0], lining, b.weights((1,), {"hips": 1}), (0, 0, -1), "sweater-hem")
    return idx


def cuff_fringe(b, loop_points, out, along, W, height, cards, part, seed, every=2):
    """Tufts on the edge of a sleeve or boot trim."""
    ms.fur_fringe(b, loop_points, unit(out), unit(along + out * 0.35), W, height, cards, part, seed=seed, every=every, sink=0.42)


def placket(b, front, x0, x1, z_rows, arm, J, hem_bones, island, scale=1.0, thick=0.0065):
    """Overlapping front edge as a separate strip of cloth with visible thickness."""
    xs = np.array([x0 - 0.0005, x0 + 0.0008, x0 + 0.006, x1 - 0.006, x1 - 0.0008, x1 + 0.0005])
    up = np.array([-0.35, 0.72, 1.0, 1.0, 0.72, -0.35]) * thick
    P = np.array([[(x, front(x, z) - u, z) for x, u in zip(xs, up)] for z in z_rows])
    W = ms.body_weights(b, P, arm, J, hem_bones, scale)
    iw, ih = island
    v = ms.row_lengths(P)
    u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[3], axis=0), axis=1))])
    return b.grid(P, W, (u / u[-1] * iw)[None, :], (v / v[-1] * ih)[:, None], "placket", "sweater", rep=3)


def toggle(b, front, z, arm, J, hem_bones, islands, scale=1.0, half=0.040, r=0.0120, base=0.0065, x=0.003, reach=0.070):
    """Turned wooden toggle, two leather tabs with cord loops. islands: wood, leather, cord sizes."""
    ww, wh = islands["wood"]
    lw, lh = islands["leather"]
    weigh = lambda P: ms.body_weights(b, P, arm, J, hem_bones, scale)
    one = lambda n: np.repeat(weigh(np.array([[[x, front(x, z), z]]]))[0], n, 0)
    n = 6
    a = np.arange(n) / n * 2 * np.pi
    yc = front(x, z) - base - r * 0.95
    st, rr = np.array([-1.0, -0.88, 0.0, 0.88, 1.0]), np.array([0.22, 0.76, 1.0, 0.76, 0.22]) * r
    P = np.array([[(x + half * s, yc - q * np.cos(t), z + q * np.sin(t)) for t in a] for s, q in zip(st, rr)])
    V = np.arange(n + 1) / n * wh
    b.grid(P, one(5 * n), ((st + 1) / 2 * ww)[:, None], V[None, :], "wood", "sweater", wrap=True, flip=True, rep=0)
    # cord wound around the middle
    P = np.array([[(x + s, yc - q * np.cos(t), z + q * np.sin(t)) for t in a] for s, q in ((-0.0052, r), (0.0, r * 1.22), (0.0052, r))])
    fw, fh = islands["cord"]
    b.grid(P, one(3 * n), np.array([0, 0.5, 1])[:, None] * fw, (np.arange(n + 1) / n * fh)[None, :], "cord", "sweater", wrap=True, flip=True, rep=0)
    for s in (1, -1):
        cx = x + s * reach
        shape = [(-0.016, -0.0150), (0.004, -0.0160), (0.017, -0.0065), (0.017, 0.0065), (0.004, 0.0160), (-0.016, 0.0150)]
        pts = np.array([(cx + s * px, z + pz) for px, pz in shape])
        top = np.array([(px, front(px, pz) - 0.0042, pz) for px, pz in pts])
        low = np.array([(cx + (px - cx) * 1.05, front(px, pz) + 0.002, z + (pz - z) * 1.05) for px, pz in pts])
        uv = [((0.5 + (px - cx) * s / 0.040) * lw, (0.5 + (pz - z) / 0.036) * lh) for px, pz in pts]
        rim = [(lw / 2 + (p - lw / 2) * 1.12, lh / 2 + (q - lh / 2) * 1.12) for p, q in uv]
        ti, li = b.points(top, weigh(top[None])[0]), b.points(low, weigh(low[None])[0])
        order = range(6) if s > 0 else range(5, -1, -1)
        o = list(order)
        b.face([ti[o[k]] for k in (0, 1, 2, 3)], [uv[o[k]] for k in (0, 1, 2, 3)], "leather", "sweater", 0)
        b.face([ti[o[k]] for k in (0, 3, 4, 5)], [uv[o[k]] for k in (0, 3, 4, 5)], "leather", "sweater", 0)
        for k in range(6):
            i, j = o[k], o[(k + 1) % 6]
            b.face([li[i], li[j], ti[j], ti[i]], [rim[i], rim[j], uv[j], uv[i]], "leather", "sweater", 0)
        for dz in (0.0052, -0.0052):                            # the loop runs from the tab to the toggle
            p0, p1 = vec(cx - s * 0.010, front(cx, z) - 0.0060, z + dz * 1.1), vec(x + s * 0.004, yc + r * 0.55, z + dz * 0.6)
            q = np.radians([-90, 30, 150])
            R = np.array([[p + vec(0, 0.0030 * np.sin(g), 0.0030 * np.cos(g)) for g in q] for p in (p0, p1)])
            b.grid(R, one(6), (np.arange(4) / 3 * fw)[None, :], np.array([[0], [fh]]), "cord", "sweater", wrap=True, flip=s < 0, rep=0)


def mitten_neck(b, loop, side, J, length, island, scale=1.0, shrink=0.96):
    """Lengthens the hidden wrist of a mitten into the sleeve."""
    sfx = "-l" if side > 0 else "-r"
    P = b.arrays()[0][loop]
    d = unit((np.array(J["lower-arm-l"]) - np.array(J["hand-l"])) * vec(side, 1, 1))
    c = P.mean(0)
    Q = c + (P - c) * shrink + d * length
    n = len(loop)
    i = b.points(Q, b.weights((n,), {"lower-arm" + sfx: 1}))
    U = np.concatenate([np.arange(n // 2 + 1), np.arange(n // 2 - 1, -1, -1)]) / (n // 2) * island[0]
    b.quads(np.stack([i, np.asarray(loop)]), U[None, :], np.array([[island[1] * 0.24], [0.0]]), "mitten", "mitten", wrap=True, flip=side < 0, rep=0)
    b.close(i, c + d * length, b.weights((1,), {"lower-arm" + sfx: 1}), d, "mitten")


# ================================================================ face

def lashes(b, surface, x, z, rx, rz, island, bone="head", length=0.019, r=0.0021):
    """Two short lashes at the outer side of each eye. They turn down with the lid."""
    iw, ih = island
    for s in (1, -1):
        for ang, lift, k in ((38, 32, 1.0), (8, 6, 0.86)):
            t = np.radians(ang)

            def blade(px, pz, up, ln):
                p = surface(np.array([px * s]), np.array([pz]))[0] - vec(0, 0.0012, 0)
                q0 = np.radians(up)
                rows = []
                for m, w in ((0.0, 1.0), (0.55, 0.72), (1.0, 0.10)):
                    c = vec((px + ln * m * np.cos(q0 + 0.30 * m)) * s, 0, pz + ln * m * np.sin(q0 + 0.30 * m))
                    c[1] = surface(np.array([c[0]]), np.array([c[2]]))[0][1] - 0.0016 - 0.0045 * m
                    side = vec(-np.sin(q0) * s, 0, np.cos(q0))
                    rows.append([c + side * r * w, c - vec(0, r * w * 0.9, 0), c - side * r * w])
                return np.array(rows)
            A = blade(x + rx * 0.93 * np.cos(t), z + rz * 0.93 * np.sin(t), lift, length * k)
            kx = 0.96 if ang > 20 else 0.80
            B = blade(x + rx * 1.12 * kx, z - 0.010 + 0.0095 * kx ** 2, -6 if ang > 20 else -34, length * k * 0.92)
            uv = np.array([[iw * 0.46, ih * 0.10], [iw * 0.5, ih * 0.10], [iw * 0.54, ih * 0.10]])
            i = b.points(A, b.weights((3, 3), {bone: 1})).reshape(3, 3)
            b.quads(i, uv[None, :, 0], np.array([[0.08], [0.11], [0.14]]) * ih, "eye", "eye", flip=s < 0, rep=0)
            b.key("blink", i, B - A)


def trim_head(b, angle):
    """Removes the back of the head, which long hair always covers."""
    P = b.arrays()[0]
    part = ms.PARTS["head"]
    keep = []
    for f, p in zip(b.faces, b.part):
        a = np.degrees(np.arctan2(np.abs(P[list(f), 0]), -P[list(f), 1]))
        keep.append(p != part or a.min() < angle)
    for name in ("faces", "uv", "island", "part", "rep"):
        setattr(b, name, [v for v, k in zip(getattr(b, name), keep) if k])


def slim_legs(b, first, x, profile, creases=0.0012):
    """Close fitting tights: gives the leg rings below the coat a plain profile. profile: z -> radius."""
    t = np.array(profile, float)
    P = b.arrays()[0]
    i = np.array([k for k in range(first, len(P)) if P[k, 2] <= t[-1, 0]])
    for side in (1, -1):
        for z in sorted(set(np.round(P[i, 2], 6))):
            m = i[(np.abs(P[i, 2] - z) < 1e-5) & (P[i, 0] * side > 0)]
            c = np.array([x * side, P[m, 1].mean()])
            d = P[m, :2] - c
            a = np.arctan2(d[:, 0], d[:, 1])
            r = float(ms.curve(z, t[:, 0], t[:, 1])) + creases * np.sin(2 * a + z * 170)
            P[m, :2] = c + unit(d) * r[:, None]
    b.set_points(np.arange(len(P)), P)


# ================================================================ long hair

class LongHair:
    """Long straight hair below a hat. Angles in degrees from the front over the left side (90) to the back (180).

    at(angle, z, lift) gives a point of the outer surface: on the head it follows the skull, below it hangs clear of
    scarf, shoulders and coat. Strands with |angle - 180| > `part` fall in front of the shoulders.
    """
    PART = 80.0

    def __init__(self, bare, cz, J, width, back, edge, front):
        """width, back, edge: tables z -> half width, depth in the middle and at the sides of the back curtain.
        front: tables z -> (x, y) at the shoulder side and at the face side of the front strands."""
        self.bare, self.cz, self.J = bare, cz, J
        self.tables = [np.array(t, float) for t in (width, back, edge)]
        self.front = np.array(front, float)

    def _head(self, a, z):
        q = max(z, self.cz - 0.045)
        return self.bare(np.array(np.radians(a)), np.array(q)) * vec(1, 1, 0)

    def _hang(self, a, z):
        s, sg = abs(a - 180.0), (1.0 if a < 180 else -1.0)
        look = lambda t, k: float(ms.curve(z, t[:, 0], t[:, k]))
        if s <= self.PART:
            u = s / self.PART
            w, y0, y1 = [look(t, 1) for t in self.tables]
            return vec(sg * w * np.sin(u * np.pi / 2) ** 0.92, y1 + (y0 - y1) * (1 - u ** 2.3), 0)
        v = min((s - self.PART) / 40.0, 1.0)
        f = self.front
        return vec(sg * (look(f, 1) * (1 - v) + look(f, 3) * v), look(f, 2) * (1 - v) + look(f, 4) * v, 0)

    def at(self, a, z, lift=0.0):
        k = float(smooth(z, self.cz - 0.030, self.cz - 0.185))
        h, g = self._head(a, z), self._hang(a, z)
        nh, ng = unit(h * vec(1 / 0.0488, 1 / 0.040, 0)), unit(g * vec(1 / 0.0488, 1 / 0.040, 0))
        p = (h + nh * 0.017) * (1 - k) + g * k + unit(nh * (1 - k) + ng * k) * lift
        p[2] = z
        return p

    def weight(self, b, a, z):
        s = abs(a - 180.0)
        J = self.J
        side = float(smooth(s, 48, 100))
        sfx = "l" if a < 180 else "r"
        h0, h1, h2 = [float(v) for v in ms.chain(-z, [-J["hair-back-1"][2], -J["hair-back-2"][2]], [0.060, 0.080])]
        s0, s1, s2 = [float(v) for v in ms.chain(-z, [-J["hair-l-1"][2], -J["hair-l-2"][2]], [0.060, 0.055])]
        w = b.weights((1,), {"head": h0 * (1 - side) + s0 * side, "hair-back-1": h1 * (1 - side), "hair-back-2": h2 * (1 - side),
                             "hair-%s-1" % sfx: s1 * side, "hair-%s-2" % sfx: s2 * side})
        return w[0]

    def shell(self, b, z_top, z_split, z_back, z_front, island, tiles, lift=-0.006):
        """Closed under layer. Above z_split it runs around the whole head, below it splits at the shoulders."""
        fr = [61, 74, 87, 99]
        bk = [101, 115, 131, 147, 163.5]
        ang = np.array(fr + bk + [180] + [360 - v for v in bk[::-1]] + [360 - v for v in fr[::-1]], float)
        nf, C = len(fr), len(ang)
        up = np.linspace(z_top, z_split, 5)
        lb, lf = np.linspace(z_split, z_back, 5)[1:], np.linspace(z_split, z_front, 5)[1:]
        P, W = [], []
        for r in range(9):
            row, wr = [], []
            for c, a in enumerate(ang):
                isf = c < nf or c >= C - nf
                z = up[r] if r < 5 else (lf if isf else lb)[r - 5]
                if r == 8:
                    z += 0.010 * np.sin(c * 2.4)
                row.append(self.at(a, z, lift - {0: 0.0055, 1: 0.003}.get(min(c, C - 1 - c), 0.0)))
                wr.append(self.weight(b, a, z))
            P.append(row)
            W.append(wr)
        P, W = np.array(P), np.array(W)
        iw, ih = island
        U = ms.zigzag(C - 1, 3) * iw
        v = (z_top - P[..., 2]) / (z_top - z_back)
        V = ih * (1 - v)

        gap = (nf - 1, C - nf - 1)
        idx = b.points(P, W).reshape(P.shape[:2])
        # rows run downwards, so the outer face is flipped
        b.quads(idx[:5], U[None, :], V[:5], "hair", "hair", flip=True, keep=lambda r, c: r < 3 or c not in gap, rep=lambda r, c: 1 if c < (C - 1) // 3 else (2 if c >= 2 * (C - 1) // 3 else 0))
        # inner side, seen between arm and body and past the face
        In = P.copy()
        In[..., :2] *= 0.985
        ii = b.points(In, W).reshape(9, C)
        rows = [0, 2, 4, 6, 8]
        edge = lambda c: c < nf - 1 or c >= C - nf
        b.quads(ii[rows[:3]], U[None, :], V[rows[:3]], "hair", "hair", rep=0, keep=lambda r, c: r == 1 or edge(c))
        # the lower parts end strand by strand
        for r in range(4, 8):
            for c in range(C - 1):
                if c in gap:
                    continue
                if edge(c):
                    k, n, t = (c if c < nf else c - (C - nf)), nf - 1, tiles[1 if c < nf else 2]
                else:
                    k, n, t = (c - nf) % 2, 2, tiles[((c - nf) // 2) % len(tiles)]
                u = [t[0] + (t[1] - t[0]) * (0.04 + 0.92 * (k + q) / n) for q in (0, 1)]
                v0, v1 = [t[3] * 0.50 * (1 - (r - 4 + q) / 4) for q in (0, 1)]
                b.face([idx[r, c], idx[r + 1, c], idx[r + 1, c + 1], idx[r, c + 1]], [(u[0], v0), (u[0], v1), (u[1], v1), (u[1], v0)], "locks", "hair", 0)
                if r % 2 == 0:
                    v1 = t[3] * 0.50 * (1 - (r - 2) / 4)
                    b.face([ii[r, c], ii[r, c + 1], ii[r + 2, c + 1], ii[r + 2, c]], [(u[0], v0), (u[1], v0), (u[1], v1), (u[0], v1)], "locks", "hair", 0)
        return idx

    def strand(self, b, angles, zs, lift, width, thick, rect, n, taper=0.45, cols=2, bend=0.22):
        """One lock. angles, zs, lift: tables over the length (root first)."""
        t = np.linspace(0, 1, n)
        tt = np.linspace(0, 1, len(angles))
        a = ms.curve(t, tt, angles) if len(angles) > 2 else np.interp(t, tt, angles)
        z = ms.curve(t, tt, zs) if len(zs) > 2 else np.interp(t, np.linspace(0, 1, len(zs)), zs)
        l = np.interp(t, np.linspace(0, 1, len(lift)), lift)
        P = np.array([self.at(i, j, k) for i, j, k in zip(a, z, l)])
        n0 = np.array([unit(self.at(i, j, k + 0.01) - self.at(i, j, k)) for i, j, k in zip(a, z, l)])
        across = unit(np.cross(n0, np.gradient(P, axis=0)))
        W = np.array([self.weight(b, i, j) for i, j in zip(a, z)])
        w = width * (1 - taper * smooth(t, 0.45, 1.0))
        return ms.lock(b, P, across, w, thick * (0.7 + 0.5 * np.sin(np.pi * t)), "locks", rect, W, cols=cols, bend=bend)
