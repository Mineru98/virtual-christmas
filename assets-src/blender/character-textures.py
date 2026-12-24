"""Texture panels for the characters and the knitted props: knits, fur, hair, leather, cloth, skin.

Every panel is modelled: yarns and hairs are curves in 3D, drawn into a height field by an orthographic
sphere sweep at SS times the final resolution. Colour, normal and cavity come from that height field.

    tex = importlib.import_module("character-textures")
    p = tex.stockinette(30, 69, 11.0, 8.2, pad=6, colors={0: "#27466B"}, seed=1)
    p.color, p.alpha, p.normal, p.rough, p.ao      # float arrays, bottom row first, with `pad` texels around

Panel sizes are in texels. `texel` arguments give the size of one texel in metres when a real height matters.
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
cc = importlib.import_module("character-common")

SS = 4
ID_BITS = 26


class Panel:
    """One finished texture island. All arrays include the padding."""

    def __init__(self, color, normal, rough, ao, alpha=None, pad=0):
        self.color, self.normal, self.rough, self.ao, self.pad = color, normal, rough, ao, pad
        self.alpha = np.ones(color.shape[:2]) if alpha is None else alpha

    def tone(self, target, mask=None):
        """Scales the colour so that its mean (linear) is the target colour."""
        t = cc.hex_linear(target) if isinstance(target, str) else np.asarray(target)
        m = self.color[mask] if mask is not None else self.color.reshape(-1, 3)
        self.color = np.clip(self.color * (t / np.maximum(m.mean(axis=0), 1e-5)), 0, 1)
        return self


class Canvas:
    """Height field that keeps the topmost sphere of every sample."""

    def __init__(self, w, h, pad, ss=SS):
        self.ss, self.pad = ss, pad
        self.w, self.h = int(np.ceil(w) + 2 * pad) * ss, int(np.ceil(h) + 2 * pad) * ss
        self.key = np.zeros(self.w * self.h, np.int64)
        self.tables = []
        self.count = 1

    def spheres(self, x, y, z, r, shade, tint=None):
        """x, y in texels from the panel corner, z and r in texels. shade is a linear rgb per point."""
        s = self.ss
        x, y, z, r = [np.asarray(np.broadcast_to(v, np.shape(x)), dtype=np.float64).ravel() for v in (x, y, z, r)]
        shade = np.asarray(shade, dtype=np.float32).reshape(-1, 3)
        x, y, z, r = (x + self.pad) * s, (y + self.pad) * s, z * s, r * s
        ids = np.arange(self.count, self.count + len(x), dtype=np.int64)
        self.count += len(x)
        self.tables.append(shade)
        big = r.max()
        ok = (x > -big) & (x < self.w + big) & (y > -big) & (y < self.h + big)
        x, y, z, r, ids = x[ok], y[ok], z[ok], r[ok], ids[ok]
        ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy, rr = x - ix - 0.5, y - iy - 0.5, r * r
        n = int(np.ceil(big)) + 1
        for dy in range(-n, n + 1):
            for dx in range(-n, n + 1):
                if dx * dx + dy * dy > (big + 1.5) ** 2:
                    continue
                d = (dx - fx) ** 2 + (dy - fy) ** 2
                px, py = ix + dx, iy + dy
                m = (d < rr) & (px >= 0) & (px < self.w) & (py >= 0) & (py < self.h)
                if not m.any():
                    continue
                top = z[m] + np.sqrt(rr[m] - d[m])
                key = ((np.clip(top + 512, 1, 1023) * 8192).astype(np.int64) << ID_BITS) | ids[m]
                np.maximum.at(self.key, py[m] * self.w + px[m], key)

    def result(self):
        """Height in texels, colour, coverage at full sampling."""
        key = self.key.reshape(self.h, self.w)
        hit = key > 0
        height = ((key >> ID_BITS) / 8192.0 - 512) / self.ss
        table = np.concatenate([np.zeros((1, 3), np.float32)] + self.tables)
        rgb = table[key & ((1 << ID_BITS) - 1)].astype(np.float64)
        floor = height[hit].min() if hit.any() else 0.0
        return np.where(hit, height, floor), rgb, hit


def yarn(cv, x, y, z, r, shade, plies=3, turns=1.6, phase=0.0, ply_shade=0.10):
    """Twisted yarns along poly-lines. x, y, z, r: strands x samples. shade: strands x 3 or strands x samples x 3."""
    x, y, z = [np.asarray(v, dtype=np.float64) for v in (x, y, z)]
    r = np.broadcast_to(np.asarray(r, dtype=np.float64), x.shape)
    shade = np.asarray(shade, dtype=np.float64)
    if shade.ndim == 2:
        shade = np.repeat(shade[:, None, :], x.shape[1], axis=1)
    if plies == 1:
        cv.spheres(x, y, z, r, shade)
        return
    tx, ty = np.gradient(x, axis=1), np.gradient(y, axis=1)
    ln = np.maximum(np.hypot(tx, ty), 1e-6)
    nx, ny = -ty / ln, tx / ln
    t = np.linspace(0, 1, x.shape[1])[None, :]
    phase = np.asarray(phase, dtype=np.float64).reshape(-1, 1) if np.ndim(phase) else phase
    for k in range(plies):
        a = 2 * np.pi * (turns * t + k / plies) + phase
        off = r * 0.46
        tone = 1.0 + ply_shade * (k - (plies - 1) / 2)
        cv.spheres(x + nx * off * np.cos(a), y + ny * off * np.cos(a), z + off * np.sin(a), r * 0.62, shade * tone)


def fuzz(cv, rng, count, w, h, length, top, shade, radius=0.17, pad=6):
    """Loose fibres lying on top of a panel."""
    n = 14
    t = np.linspace(0, 1, n)[None, :]
    x0, y0 = rng.uniform(-pad, w + pad, (count, 1)), rng.uniform(-pad, h + pad, (count, 1))
    a0, bend = rng.uniform(0, 2 * np.pi, (count, 1)), rng.normal(0, 2.4, (count, 1))
    ln = length * rng.uniform(0.5, 1.5, (count, 1))
    a = a0 + bend * t
    x = x0 + np.cumsum(np.cos(a), axis=1) / n * ln
    y = y0 + np.cumsum(np.sin(a), axis=1) / n * ln
    z = top + rng.uniform(-0.2, 0.6, (count, 1)) + np.sin(np.pi * t) * 0.8
    s = np.asarray(shade)[None, :] * rng.uniform(0.85, 1.35, (count, 1))
    yarn(cv, x, y, z, radius, s, plies=1)


def finish(cv, relief=1.0, rough=0.9, cavity=0.45, ao_depth=1.0, macro=None, under=None, loose=None,
           loose_mix=0.35, alpha=False, rough_var=0.05):
    """Turns a canvas into a panel.

    relief: normal strength (1 = true slope). macro: extra height in texels at final resolution.
    loose: second canvas with stray fibres, blended with `loose_mix`.
    """
    ss = cv.ss
    height, rgb, hit = cv.result()
    fine = height
    if not hit.all():
        fill = np.asarray(under if under is not None else rgb[hit].mean(axis=0) * 0.35)
        if alpha:
            fill = rgb[hit].mean(axis=0)
        rgb = np.where(hit[:, :, None], rgb, fill)
    gy, gx = np.gradient(cc.blur(fine, 0.6) * ss)
    if macro is not None:
        my, mx = np.gradient(macro)
        up = np.ones((ss, ss))
        gy, gx = gy + np.kron(my, up)[:gy.shape[0], :gy.shape[1]], gx + np.kron(mx, up)[:gx.shape[0], :gx.shape[1]]
    lim = 2.2
    gx, gy = np.clip(gx * relief, -lim, lim), np.clip(gy * relief, -lim, lim)
    nz = 1 / np.sqrt(1 + gx * gx + gy * gy)
    nrm = np.stack([-gx * nz, -gy * nz, nz], axis=2)
    if alpha:
        w = hit[:, :, None].astype(np.float64)
        cover = cc.shrink(w, ss)
        nrm = cc.shrink(nrm * w, ss) / np.maximum(cover, 1e-4)
        nrm[cover[:, :, 0] < 1e-3] = (0, 0, 1)
        rgb = np.where(cover > 1e-3, cc.shrink(rgb * w, ss) / np.maximum(cover, 1e-4), 0)
        rgb = cc.grow(rgb, cover[:, :, 0] > 0.02, 14)
        acov = cover[:, :, 0]
    else:
        nrm, rgb, acov = cc.shrink(nrm, ss), cc.shrink(rgb, ss), None
    spread = np.linalg.norm(nrm, axis=2)
    nrm = nrm / np.maximum(spread, 1e-4)[:, :, None]

    low = cc.shrink(height, 2)
    ao = np.ones_like(low)
    for sig, gain in ((1.2, 0.30), (2.6, 0.22), (5.5, 0.12)):
        ao *= 1 - np.clip((cc.blur(low, sig * ss / 2) - low) * gain * ao_depth, 0, 0.62)
    ao = cc.shrink(ao, ss // 2)
    rgb = rgb * (1 - cavity * (1 - ao))[:, :, None]
    ro = rough + rough_var * (1 - ao) + 0.04 * (1 - np.clip(spread, 0, 1))
    if loose is not None:
        _, lrgb, lhit = loose.result()
        c = cc.shrink(lhit[:, :, None].astype(np.float64), ss)
        lc = cc.shrink(lrgb * lhit[:, :, None], ss) / np.maximum(c, 1e-4)
        k = np.clip(c * loose_mix, 0, 0.8)
        rgb = rgb * (1 - k) + lc * k
        ao = ao * (1 - k[:, :, 0]) + k[:, :, 0]
    return Panel(rgb, nrm, np.clip(ro, 0, 1), np.clip(ao, 0, 1), acov, cv.pad)


# ---------------------------------------------------------------- knits

def _grid(cols, rows, extra=2):
    c, r = np.meshgrid(np.arange(-extra, cols + extra), np.arange(-extra, rows + extra), indexing="xy")
    return c.ravel(), r.ravel()


def _hash(c, r, seed, n=4, period=None):
    """Per stitch random numbers -1..1 that do not depend on the panel size."""
    if period:
        r = np.mod(r, period)
    out = []
    for k in range(n):
        v = (c.astype(np.int64) * 374761393 + r.astype(np.int64) * 668265263 + (seed * 31 + k) * 974634777) & 0xffffffff
        v = ((v ^ (v >> 13)) * 1274126177) & 0xffffffff
        v = ((v ^ (v >> 16)) * 2246822519) & 0xffffffff
        out.append(((v ^ (v >> 13)) & 0xffff) / 32767.5 - 1)
    return out


def _knit_legs(cv, cx, cy, W, H, R, shade, z0, jig, samples=22, plies=3, turns=1.5, lean=0.0):
    """The two legs of plain knit stitches with their lower centre at cx, cy."""
    t = np.linspace(0, 1, samples)[None, :]
    j0, j1, j2, j3 = [v[:, None] for v in jig]
    for s in (-1, 1):
        w = 0.050 + 0.225 * np.sin(np.clip(t * 1.08, 0, 1) * np.pi / 2) ** 0.85
        x = cx[:, None] + W * (s * w * (1 + 0.10 * j0) + 0.035 * j1 + lean * (t - 0.5))
        y = cy[:, None] + H * (-0.22 + 1.50 * t + 0.07 * j2)
        z = z0[:, None] + R * (1.25 * np.sin(np.pi * np.clip(0.06 + 0.86 * t, 0, 1)) - 1.0 + 0.16 * j3)
        r = R * (0.80 + 0.24 * np.sin(np.pi * np.clip(t * 0.95 + 0.05, 0, 1))) * (1 + 0.07 * j3)
        yarn(cv, x, y, z, np.broadcast_to(r, x.shape), shade, plies, turns * s, phase=j1 * 3 + s)


def _stitch_shade(c, r, seed, colors, pick, jitter, period=None):
    j = _hash(c, r, seed + 7, 3, period)
    table = {k: cc.hex_linear(v) if isinstance(v, str) else np.asarray(v) for k, v in colors.items()}
    idx = pick(c, r) if pick else np.zeros(len(c), int)
    base = np.zeros((len(c), 3))
    for k, v in table.items():
        base[idx == k] = v
    tone = 1 + jitter * j[0] + 0.5 * jitter * j[1]
    return base * tone[:, None] * (1 + np.stack([0.02 * j[2], 0 * j[2], -0.02 * j[2]], 1))


def stockinette(cols, rows, sw, sh, pad, colors, seed, pick=None, jitter=0.075, relief=0.85, macro=None,
                first=0.0, plies=3, hairs=1.6, period=None, mirror=True):
    """Plain knit. The first column is centred on x = first * sw. pick(col, row) returns the colour key."""
    w, h = cols * sw, rows * sh
    c, r = _grid(cols + 1, rows)
    cv, fz = Canvas(w, h, pad), Canvas(w, h, pad)
    src = np.where(c < 0, -c, np.where(c > cols, 2 * cols - c, c)) if mirror else c
    sample = src
    jig = _hash(sample, r, seed, 4, period)
    shade = _stitch_shade(sample, r, seed, colors, pick, jitter, period)
    _knit_legs(cv, (c + first) * sw, r * sh, sw, sh, sw * 0.245, shade, np.zeros(len(c)), jig, plies=plies)
    rng = np.random.default_rng(seed + 5)
    mean = shade.mean(axis=0)
    fuzz(fz, rng, int(cols * rows * hairs), w, h, sw * 1.3, sw * 0.6, mean * 1.6 + 0.01, pad=pad)
    return finish(cv, relief=relief, macro=macro, loose=fz, rough=0.90)


def rib(cols, rows, sw, sh, pad, colors, seed, knit=2, purl=2, depth=1.5, first=0.0, jitter=0.07, relief=0.85,
        macro=None, plies=3, hairs=1.6, period=None, squeeze=0.32, heather=0.0, mirror=True):
    """Ribbed knit: `knit` raised columns, `purl` sunk columns. x = 0 is the middle of a raised rib."""
    w, h = cols * sw, rows * sh
    pitch = knit + purl
    c, r = _grid(cols + pitch, rows, extra=pitch + 1)
    shift = (knit - 1) / 2.0                                # column index of the rib centre
    pos = (c - shift) + first                               # stitches from the rib centre
    k = np.mod(c, pitch)
    is_knit = k < knit
    phase = np.mod(pos + pitch / 2, pitch) - pitch / 2
    warp = squeeze * np.sin(2 * np.pi * pos / pitch) * pitch / (2 * np.pi)
    cx = (pos + warp) * sw
    key = np.abs(np.round(pos * 2)).astype(int) if mirror else np.mod(np.round(pos * 2).astype(int), cols * 2)
    if mirror:
        key = np.where(key > 2 * cols, 4 * cols - key, key)
    jig = _hash(key, r, seed, 4, period)
    shade = _stitch_shade(key, r, seed, colors, None, jitter, period)
    if heather:
        shade = shade * (1 + heather * _hash(key, r, seed + 40, 1, period)[0])[:, None]
    cv, fz = Canvas(w, h, pad), Canvas(w, h, pad)
    z = depth * sw * 0.5 * np.cos(2 * np.pi * phase / pitch)
    R = sw * 0.245
    kn = is_knit
    _knit_legs(cv, cx[kn], (r[kn] + 0.0) * sh, sw * (1 + squeeze * 0.75), sh, R * 1.28, shade[kn], z[kn],
               [j[kn] for j in jig], plies=plies)
    pu = ~kn
    t = np.linspace(-0.62, 0.62, 18)[None, :]
    for side, lift in ((1, 0.10), (-1, 0.58)):
        x = cx[pu][:, None] + sw * t * 0.95
        y = (r[pu][:, None] + lift + side * 0.22 * np.cos(np.pi * t) + 0.05 * jig[0][pu][:, None]) * sh
        zz = z[pu][:, None] + R * (0.55 * np.cos(np.pi * t) - 0.6)
        yarn(cv, x, y, zz, R * 1.10, shade[pu], plies, 1.3, phase=jig[1][pu] * 3)
    rng = np.random.default_rng(seed + 5)
    fuzz(fz, rng, int(cols * rows * hairs), w, h, sw * 1.3, sw * 0.7 + z.max(), shade.mean(axis=0) * 1.6 + 0.01, pad=pad)
    return finish(cv, relief=relief, macro=macro, loose=fz, rough=0.90, ao_depth=0.85, cavity=0.5)


def yarn_end(w, h, pad, color, seed, r=None):
    """A plied yarn lying along y, used for fringes."""
    cv = Canvas(w, h, pad)
    r = r or w * 0.36
    n = int(h * 3)
    base = cc.hex_linear(color)
    t = np.linspace(-pad, h + pad, n)[None, :]
    rng = np.random.default_rng(seed)
    for i in range(-1, 2):
        x = np.full_like(t, w / 2 + i * w * 0.55)
        yarn(cv, x, t, np.zeros_like(t) - abs(i) * 2, r, base[None, :] * rng.uniform(0.9, 1.1), 3, h / (w * 1.5), phase=i * 1.0)
    fz = Canvas(w, h, pad)
    fuzz(fz, rng, int(h * 1.2), w, h, w * 0.8, r * 1.2, base * 1.6, pad=pad)
    return finish(cv, loose=fz, relief=0.8)


# ---------------------------------------------------------------- hair and fur

def _strands(x0, y0, ang, length, curl, n, rng, z0, lift, r0, r1):
    n = max(n, int(np.max(length) / (min(r0, r1) * 0.7)))
    t = np.linspace(0, 1, n)[None, :]
    a = ang[:, None] + curl[:, None] * t
    x = x0[:, None] + np.cumsum(np.cos(a), axis=1) / n * length[:, None]
    y = y0[:, None] + np.cumsum(np.sin(a), axis=1) / n * length[:, None]
    z = z0[:, None] + lift[:, None] * t
    return x, y, z, r0 + (r1 - r0) * t ** 1.5, t


def fur_tile(w, h, pad, color, seed, density=0.9, length=9.0, r=0.42, tip=1.25, root=0.45, clump=5, curl=1.1,
             relief=0.55, tone=0.12):
    """Dense short pile seen from above, periodic in both directions. Used for pompom cores and fleece."""
    rng = np.random.default_rng(seed)
    base = cc.hex_linear(color)
    cv = Canvas(w, h, pad)
    m = int(w * h / clump ** 2 * 2.2)
    kx, ky = rng.uniform(0, w, m), rng.uniform(0, h, m)
    ka, kt = rng.uniform(0, 2 * np.pi, m), rng.uniform(1 - tone, 1 + tone, m)
    per = max(4, int(density * w * h / m))
    i = np.repeat(np.arange(m), per)
    n = len(i)
    x0 = kx[i] + rng.normal(0, clump * 0.42, n)
    y0 = ky[i] + rng.normal(0, clump * 0.42, n)
    ang = ka[i] + rng.normal(0, 0.55, n)
    ln = length * rng.uniform(0.6, 1.2, n)
    x, y, z, rr, t = _strands(x0, y0, ang, ln, rng.normal(0, curl, n), 16, rng, rng.uniform(-1.5, 0, n),
                              length * rng.uniform(0.25, 0.55, n), r, r * 0.6)
    s = base[None, None, :] * (root + (tip - root) * t[:, :, None]) * (kt[i] * rng.uniform(0.9, 1.1, n))[:, None, None]
    rr = np.broadcast_to(rr, x.shape)
    for oy in (-h, 0, h):
        for ox in (-w, 0, w):
            keep = ((x.max(1) + ox > -pad - 2) & (x.min(1) + ox < w + pad + 2)
                    & (y.max(1) + oy > -pad - 2) & (y.min(1) + oy < h + pad + 2))
            if keep.any():
                cv.spheres(x[keep] + ox, y[keep] + oy, z[keep], rr[keep], s[keep].reshape(-1, 3))
    return finish(cv, relief=relief, rough=0.93, cavity=0.40, ao_depth=0.7)


def fur_card(w, h, pad, color, seed, count=150, spread=0.75, r=0.60, root=0.74, tip=1.12):
    """A tuft with its root on the lower edge. Alpha is the coverage of the hairs."""
    rng = np.random.default_rng(seed)
    base = cc.hex_linear(color)
    cv = Canvas(w, h, pad)
    x0 = w / 2 + rng.normal(0, w * 0.21, count)
    side = (x0 - w / 2) / (w / 2)
    y0 = np.full(count, -pad - 1.0)
    ang = np.pi / 2 - side * spread * 0.9 + rng.normal(0, 0.10, count)
    ln = (h + pad) * rng.uniform(0.62, 1.0, count) * (1 - 0.42 * np.abs(side) ** 1.6)
    x, y, z, rr, t = _strands(x0, y0, ang, ln, rng.normal(0, 0.45, count), 40, rng, rng.uniform(-3, 3, count),
                              rng.uniform(-1, 1, count), r * 1.15, r * 0.62)
    s = base[None, None, :] * (root + (tip - root) * t[:, :, None]) * rng.uniform(0.86, 1.12, count)[:, None, None]
    cv.spheres(x, y, z, np.broadcast_to(rr, x.shape), s.reshape(-1, 3))
    p = finish(cv, relief=0.5, rough=0.93, cavity=0.2, ao_depth=0.4, alpha=True)
    return p


def hair_lock(w, h, pad, color, seed, count=170, r=0.55, tips=0.34, wave=0.05, solid=False):
    """A strip of hair, root at the top, combed downwards. The lower `tips` part ends hair by hair."""
    rng = np.random.default_rng(seed)
    base = cc.hex_linear(color)
    cv = Canvas(w, h, pad)
    n = int(h / (r * 0.4))
    t = np.linspace(0, 1, n)[None, :]
    groups = max(5, int(w / 9))
    g = rng.integers(0, groups, count)
    gx = (np.arange(groups) + 0.5) / groups * w
    gend = rng.uniform(0, 1, groups)
    gwave = rng.uniform(0, 2 * np.pi, groups)
    gtone = rng.uniform(0.75, 1.3, groups)
    x0 = gx[g] + rng.normal(0, w / groups * 0.42, count)
    end = np.full(count, -pad - 2.0) if solid else h * tips * np.clip(gend[g] * 0.75 + rng.normal(0, 0.13, count), 0, 1.1)
    y = (h + pad + 2) + (end[:, None] - (h + pad + 2)) * t
    pinch = 0.0 if solid else 0.72
    x = (x0[:, None] + (gx[g][:, None] - x0[:, None]) * pinch * t ** 2.2
         + w * wave * np.sin(gwave[g][:, None] + t * 4.2) * t + rng.normal(0, 0.35, (count, 1)) * np.sin(t * 7))
    off = (x0 - gx[g]) / (w / groups)
    z = (2.6 * np.sqrt(np.clip(1 - (off * 1.15) ** 2, 0, 1)) + 1.6 * np.sin(g * 2.4))[:, None] + rng.normal(0, 0.35, (count, 1))
    z = np.broadcast_to(z, x.shape) + 0.4 * np.sin(t * 9 + g[:, None])
    s = base[None, :] * (gtone[g] * rng.uniform(0.72, 1.38, count))[:, None]
    rr = r * (1 - 0.45 * t ** 3)
    cv.spheres(x, y, z, np.broadcast_to(rr, x.shape), np.repeat(s[:, None, :], n, axis=1).reshape(-1, 3))
    p = finish(cv, relief=0.75, rough=0.60, cavity=0.35, ao_depth=0.8, alpha=not solid, rough_var=0.2)
    return p


# ---------------------------------------------------------------- cloth, leather, skin

def _surface(height, rgb, rough, ao, pad, relief=1.0):
    gy, gx = np.gradient(height)
    gx, gy = gx * relief, gy * relief
    nz = 1 / np.sqrt(1 + gx * gx + gy * gy)
    return Panel(rgb, np.stack([-gx * nz, -gy * nz, nz], 2), np.clip(rough, 0, 1), np.clip(ao, 0, 1), None, pad)


def twill(w, h, pad, color, seed, pitch=5.0, step=2.6, macro=None):
    """Heavy wool twill: short floats climbing diagonally. pitch: texels between the diagonals."""
    base = cc.hex_linear(color)
    cv, fz = Canvas(w, h, pad), Canvas(w, h, pad)
    rng = np.random.default_rng(seed)
    n_y, n_x = int((h + 2 * pad) / step) + 6, int((w + 2 * pad) / pitch) + 8
    r, c = np.meshgrid(np.arange(-3, n_y), np.arange(-4, n_x), indexing="ij")
    r, c = r.ravel(), c.ravel()
    x = -pad + c * pitch + np.mod(r * step * 0.95, pitch)
    y = -pad + r * step
    t = np.linspace(-0.5, 0.5, 9)[None, :]
    j = _hash(c, r, seed, 3)
    xx = x[:, None] + t * pitch * 0.92
    yy = y[:, None] + t * step * 1.15 + 0.25 * j[0][:, None]
    zz = 0.9 * np.cos(np.pi * t) * pitch * 0.22 + 0.12 * j[1][:, None]
    s = base[None, :] * (1 + 0.20 * j[2] + 0.06 * rng.normal(size=len(c)))[:, None]
    yarn(cv, xx, yy, np.broadcast_to(zz, xx.shape), step * 0.60, s, plies=1)
    fuzz(fz, rng, int(w * h * 0.10), w, h, 8, 1.6, base * 2.4 + 0.01, radius=0.15, pad=pad)
    p = finish(cv, relief=0.8, rough=0.90, cavity=0.5, macro=macro, loose=fz, loose_mix=0.30)
    big = cc.fbm(p.color.shape[0], p.color.shape[1], 6, 4, 3, seed + 3)
    p.color *= (1 + 0.10 * big)[:, :, None]
    return p


def leather(w, h, pad, color, seed, grain=5.0, macro=None, wear=None, relief=1.0, rough=0.62):
    """Oiled leather: pebble grain, fine creases, uneven dye. wear: 0..1 map of rubbed places."""
    H, W = int(h + 2 * pad), int(w + 2 * pad)
    s = 3
    hh, ww = H * s, W * s
    wob = cc.fbm(hh, ww, H / 14, W / 14, 3, seed + 1)
    f1, f2, cell = cc.worley(hh, ww, int(H / grain), int(W / grain), seed)
    g1, g2, _ = cc.worley(hh, ww, int(H / (grain * 2.6)), int(W / (grain * 2.6)), seed + 9)
    edge = cc.smooth(f2 - f1, 0.0, 0.42)
    crease = cc.smooth(g2 - g1, 0.0, 0.16)
    height = 0.62 * edge + 0.60 * crease + 0.35 * wob + 0.10 * cc.fbm(hh, ww, H / 2, W / 2, 1, seed + 2)
    height = cc.shrink(height, s)
    if macro is not None:
        height = height + macro
    lo = cc.shrink(edge * 0.6 + crease * 0.4, s)
    tone = cc.fbm(H, W, 5, 6, 4, seed + 4)
    rnd = np.random.default_rng(seed + 6).uniform(-1, 1, cell.max() + 1)
    pore = cc.shrink(rnd[cell], s)
    base = cc.hex_linear(color)
    rgb = base[None, None, :] * (0.70 + 0.34 * lo + 0.11 * tone + 0.05 * pore)[:, :, None]
    ro = rough + 0.10 * (1 - lo) - 0.05 * tone
    if wear is not None:
        rgb = rgb * (1 - wear[:, :, None]) + (base * 2.1 + 0.02)[None, None, :] * wear[:, :, None]
        ro = ro + 0.10 * wear
    return _surface(height, rgb, ro, 0.72 + 0.28 * lo, pad, relief)


def stitches(panel, points, color, length=4.0, gap=2.6, r=0.85, sink=0.9):
    """Sews a dashed thread along a poly-line (texels from the panel corner) into a finished panel."""
    pts = np.asarray(points, dtype=np.float64)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    H, W = panel.color.shape[:2]
    cv = Canvas(W - 2 * panel.pad, H - 2 * panel.pad, panel.pad)
    d = np.arange(0, s[-1] - length, length + gap)
    if len(d) == 0:
        return panel
    t = np.linspace(0, 1, 14)[None, :]
    at = d[:, None] + t * length
    x, y = np.interp(at, s, pts[:, 0]), np.interp(at, s, pts[:, 1])
    z = r * (0.9 * np.sin(np.pi * t) - 0.2)
    yarn(cv, x, y, np.broadcast_to(z, x.shape), r, np.repeat(cc.hex_linear(color)[None, :], len(d), 0), 2, 1.0)
    height, rgb, hit = cv.result()
    k = cc.shrink(hit[:, :, None].astype(float), SS)
    gy, gx = np.gradient(cc.shrink(np.where(hit, height + 0.4, 0), SS))
    col = cc.shrink(rgb * hit[:, :, None], SS) / np.maximum(k, 1e-4)
    line = cc.blur(k[:, :, 0], 1.6)
    ly, lx = np.gradient(-line * sink * 2.0)
    n = panel.normal + np.stack([-(gx + lx), -(gy + ly), np.zeros_like(gx)], 2)
    panel.normal = n / np.linalg.norm(n, axis=2, keepdims=True)
    panel.color = panel.color * (1 - 0.35 * np.clip(line * 1.4, 0, 1))[:, :, None] * (1 - k) + col * k
    panel.rough = panel.rough * (1 - k[:, :, 0]) + 0.85 * k[:, :, 0]
    panel.ao = panel.ao * (1 - 0.35 * np.clip(line, 0, 1) * (1 - k[:, :, 0]))
    return panel


def skin(w, h, pad, color, seed):
    """Fine felted jersey: soft pile, very low relief, no shine."""
    H, W = int(h + 2 * pad), int(w + 2 * pad)
    s = 3
    base = cc.hex_linear(color)
    a = cc.fbm(H * s, W * s, H / 2.2, W / 2.2, 2, seed)
    b = cc.shrink(cc.fbm(H * s, W * s, H / 1.1, W / 1.1, 1, seed + 1), s)
    mid = cc.fbm(H, W, H / 16, W / 16, 3, seed + 2)
    fine = cc.shrink(a, s)
    height = 0.34 * fine + 0.30 * b + 0.05 * mid
    rgb = base[None, None, :] * (1 + 0.045 * fine + 0.03 * mid)[:, :, None]
    rgb = rgb * (1 + np.stack([0.010 * mid, -0.006 * mid, -0.02 * mid], 2))
    return _surface(height, rgb, 0.80 + 0.04 * fine, np.ones((H, W)) * 0.98 + 0.02 * fine, pad, 0.24)


def flat(w, h, pad, color, rough=0.8):
    H, W = int(h + 2 * pad), int(w + 2 * pad)
    rgb = np.broadcast_to(cc.hex_linear(color), (H, W, 3)).copy()
    return Panel(rgb, np.broadcast_to([0.0, 0, 1], (H, W, 3)).copy(), np.full((H, W), rough), np.ones((H, W)), None, pad)


def rubber(w, h, pad, color, seed, lugs=9.0):
    """Side of a rubber sole: a welt line and moulded lugs along the lower edge."""
    H, W = int(h + 2 * pad), int(w + 2 * pad)
    y, x = np.meshgrid(np.arange(H) - pad + 0.5, np.arange(W) - pad + 0.5, indexing="ij")
    n = cc.fbm(H, W, H / 3, W / 3, 2, seed)
    v = y / h
    lug = cc.smooth(np.abs(np.mod(x / lugs, 1) - 0.5), 0.12, 0.22) * cc.smooth(v, 0.52, 0.42)
    groove = np.exp(-((v - 0.60) / 0.055) ** 2)
    height = -2.0 * lug - 1.6 * groove + 0.30 * n
    base = cc.hex_linear(color)
    snow = cc.smooth(cc.fbm(H, W, H / 7, W / 7, 3, seed + 5), 0.1, 0.8) * cc.smooth(v, 0.8, 0.1)
    rgb = base[None, None, :] * (1.05 + 0.25 * n - 0.3 * lug - 0.3 * groove)[:, :, None] + 0.030 * snow[:, :, None]
    return _surface(cc.blur(height, 0.5), rgb, 0.78 + 0.06 * n, 1 - 0.4 * lug - 0.35 * groove, pad)


# ---------------------------------------------------------------- atlas

def pack(sizes, size=1024, tries=4000, seed=1):
    """Skyline packing of name -> (w, h), padding included. Tries shuffled orders with a fixed seed."""
    dims = {n: (int(np.ceil(w)), int(np.ceil(h))) for n, (w, h) in sizes.items()}
    names = sorted(dims, key=lambda n: (-dims[n][1], -dims[n][0], n))
    rng = np.random.default_rng(seed)

    def place(order):
        sky = [(0, 0, size)]                                    # x, y, width
        out, high = {}, 0
        for n in order:
            w, h = dims[n]
            best = None
            for i, (x, _, _) in enumerate(sky):
                if x + w > size:
                    break
                y, left, j, area = 0, w, i, 0
                while left > 0:
                    y = max(y, sky[j][1])
                    left -= sky[j][2]
                    j += 1
                if y + h > size:
                    continue
                if best is None or (y + h, x) < best[0]:
                    best = ((y + h, x), x, y)
            if best is None:
                return None, None
            _, x, y = best
            out[n] = (x, y, w, h)
            high = max(high, y + h)
            new = []
            for sx, sy, sw in sky:
                if sx + sw <= x or sx >= x + w:
                    new.append((sx, sy, sw))
                    continue
                if sx < x:
                    new.append((sx, sy, x - sx))
                if sx + sw > x + w:
                    new.append((x + w, sy, sx + sw - x - w))
            new.append((x, y + h, w))
            sky = sorted(new)
        return out, high

    best, low = place(names)
    key = np.array([dims[n][1] for n in names], float)
    for _ in range(tries):
        order = [names[i] for i in np.argsort(-key * rng.uniform(0.55, 1.45, len(names)), kind="stable")]
        out, high = place(order)
        if out and (low is None or high < low):
            best, low = out, high
    if best is None:
        raise RuntimeError("the islands do not fit: %.2f of the area" % (sum(w * h for w, h in dims.values()) / size ** 2))
    return best, low


class Atlas:
    def __init__(self, size=1024):
        self.size = size
        self.color = np.full((size, size, 3), 0.05)
        self.alpha = np.ones((size, size))
        self.normal = np.zeros((size, size, 3))
        self.normal[:, :, 2] = 1
        self.rough = np.full((size, size), 0.9)
        self.ao = np.ones((size, size))

    def paste(self, panel, x, y):
        h, w = panel.color.shape[:2]
        s = (slice(y, y + h), slice(x, x + w))
        self.color[s], self.alpha[s], self.normal[s] = panel.color, panel.alpha, panel.normal
        self.rough[s], self.ao[s] = panel.rough, panel.ao

    def save(self, path_color, path_normal, path_orm, baked_ao=None):
        """Writes the three maps. Opaque texels keep alpha 1. baked_ao multiplies the cavity map."""
        cc.write_png(path_color, np.dstack([cc.to_srgb(self.color), self.alpha]))
        n = self.normal / np.maximum(np.linalg.norm(self.normal, axis=2, keepdims=True), 1e-5)
        cc.write_png(path_normal, n * 0.5 + 0.5)
        ao = self.ao * (1 if baked_ao is None else baked_ao)
        cc.write_png(path_orm, np.dstack([ao, self.rough, np.zeros_like(ao)]))
