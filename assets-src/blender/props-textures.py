"""Texture panels for the activity props: snow, felt, ribbon, knit, carrot, coal, bark, stick, hanji, marshmallow.

Every material is built from its own structure (fibres, stitches, bark plates, folds) as a height field in texels.
Colour, normal and cavity come from that height field. Needs mathutils, so it runs inside Blender.

    tex = importlib.import_module("props-textures")
    panels = tex.atlas_panels()          # name -> Panel with PAD texels around it
    tex.snow(), tex.lantern(), tex.marshmallow()      # Atlas of a whole 512 x 512 material
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
pc = importlib.import_module("props-common")

PAD = 5
S = 3                                               # supersampling of the painted height fields
RED = "#B4303B"                                     # the knit of the character scarf
KNIT = (12, 22, 11.5, 9.0)                          # stitches across, rows, stitch width, row height

# panel sizes in texels. u runs around the object, v along it
ISLANDS = {
    "brim-top": (176, 66), "brim-under": (176, 54), "crown-wall": (176, 90), "crown-top": (132, 132), "ribbon": (176, 32),
    "lining": (40, 40), "knit": (KNIT[0] * KNIT[2], KNIT[1] * KNIT[3]), "fringe": (14, 62), "carrot": (104, 150),
    "carrot-end": (40, 40), "coal": (104, 104), "bark": (64, 250), "cut-wood": (26, 26), "stick": (44, 492)}

# regions of the lantern texture: x0, y0, x1, y1 in texels
LANTERN = {"bamboo": (0, 6, 512, 32), "wick": (6, 42, 50, 86), "wire": (62, 44, 190, 56),
           "paper": (0, 98, 512, 504)}
MARSH = {"side": (0, 0, 512, 182), "top": (8, 230, 248, 470), "bottom": (264, 230, 504, 470)}


# ---------------------------------------------------------------- helpers

class Atlas:
    def __init__(self, color=(0.05, 0.05, 0.05)):
        n = pc.SIZE
        self.color = np.ones((n, n, 3)) * np.asarray(color)
        self.normal = np.zeros((n, n, 3))
        self.normal[:, :, 2] = 1
        self.rough, self.ao, self.metal = np.full((n, n), 0.9), np.ones((n, n)), np.zeros((n, n))
        self.emissive = None

    def paste(self, p, x, y):
        h, w = p.color.shape[:2]
        s = (slice(y, y + h), slice(x, x + w))
        self.color[s], self.normal[s], self.rough[s], self.ao[s] = p.color, p.normal, p.rough, p.ao
        self.metal[s] = getattr(p, "metal", 0.0)

    def save(self, root, name, baked=None):
        n = self.normal / np.maximum(np.linalg.norm(self.normal, axis=2, keepdims=True), 1e-5)
        ao = self.ao * (1 if baked is None else baked)
        pc.write_png(pc.texture(root, name, "color"), pc.to_srgb(self.color))
        pc.write_png(pc.texture(root, name, "normal"), n * 0.5 + 0.5)
        pc.write_png(pc.texture(root, name, "orm"), np.dstack([ao, self.rough, self.metal]))
        if self.emissive is not None:
            pc.write_png(pc.texture(root, name, "emissive"), pc.to_srgb(self.emissive))


def normals(height, relief=1.0, wrap=(False, False), limit=2.0):
    """OpenGL normals of a height field, height and spacing in the same unit."""
    def slope(axis):
        if wrap[axis]:
            return (np.roll(height, -1, axis) - np.roll(height, 1, axis)) / 2
        return np.gradient(height, axis=axis)
    gy, gx = np.clip(slope(0) * relief, -limit, limit), np.clip(slope(1) * relief, -limit, limit)
    nz = 1 / np.sqrt(1 + gx * gx + gy * gy)
    return np.stack([-gx * nz, -gy * nz, nz], 2)


def blur(a, sigma, wrap=(False, False)):
    if sigma <= 0:
        return a
    r = max(1, int(np.ceil(sigma * 2.6)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r, r)
        p = np.pad(a, pad, mode="wrap" if wrap[axis] else "edge")
        n = a.shape[axis]
        a = sum(kk * (p[i:i + n] if axis == 0 else p[:, i:i + n]) for i, kk in enumerate(k))
    return a


def cavity(height, wrap, sigmas=((1.2, 0.35), (3.0, 0.22), (7.0, 0.10))):
    """Darkening of the places below their surroundings, height in texels at final resolution."""
    ao = np.ones_like(height)
    for sig, gain in sigmas:
        ao = ao * (1 - np.clip((blur(height, sig, wrap) - height) * gain, 0, 0.6))
    return ao


def surface(height, rgb, rough, wrap=(False, True), relief=1.0, cavity_color=0.35, cavity_gain=1.0, metal=None):
    """Panel from arrays at S times the resolution. height in final texels. Wrapped axes get their padding here."""
    nrm = pc.shrink(normals(height * S, relief, wrap), S)
    spread = np.linalg.norm(nrm, axis=2)
    low = pc.shrink(height, S)
    ao = 1 - cavity_gain * (1 - cavity(low, wrap))
    col = pc.shrink(rgb, S) * (1 - cavity_color * (1 - ao))[:, :, None]
    ro = pc.shrink(rough, S) + 0.10 * (1 - np.clip(spread, 0, 1))
    p = pc.Panel(np.clip(col, 0, 1), nrm / np.maximum(spread, 1e-4)[:, :, None], np.clip(ro, 0.05, 1), np.clip(ao, 0, 1), None, PAD)
    p.metal = np.zeros_like(ao) if metal is None else pc.shrink(metal, S)
    return pad_wrap(p, wrap)


def pad_wrap(p, wrap):
    w = [(PAD, PAD) if k else (0, 0) for k in wrap]
    for a in ("color", "normal", "rough", "ao", "metal"):
        v = getattr(p, a)
        setattr(p, a, np.pad(v, w + [(0, 0)] * (v.ndim - 2), mode="wrap"))
    return p


def grid(w, h, wrap):
    """Coordinates in texels at S times the resolution. Axes without wrap include the padding."""
    py, px = (0 if wrap[0] else PAD), (0 if wrap[1] else PAD)
    y = (np.arange(int(round((h + 2 * py) * S))) + 0.5) / S - py
    x = (np.arange(int(round((w + 2 * px) * S))) + 0.5) / S - px
    return np.meshgrid(y, x, indexing="ij")


def noise(shape, cy, cx, octaves, seed, gain=0.5):
    """Periodic noise with cells of cy x cx texels."""
    h, w = shape
    return pc.fbm(h, w, max(1, h / S / cy), max(1, w / S / cx), octaves, seed, gain)


def sample(a, y, x):
    """Bilinear lookup in a periodic array at pixel coordinates."""
    h, w = a.shape
    yi, xi = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = y - yi, x - xi
    return ((a[yi % h, xi % w] * (1 - fx) + a[yi % h, (xi + 1) % w] * fx) * (1 - fy)
            + (a[(yi + 1) % h, xi % w] * (1 - fx) + a[(yi + 1) % h, (xi + 1) % w] * fx) * fy)


def warp(a, dy, dx):
    """Moves a periodic array by dy, dx pixels."""
    y, x = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    return sample(a, y + dy, x + dx)


def tone(rgb, value):
    return np.asarray(rgb)[None, None, :] * value[:, :, None]


def mix(a, b, k):
    return a * (1 - k[:, :, None]) + b * k[:, :, None]


def lin(c):
    return pc.hex_linear(c)


# ---------------------------------------------------------------- snow

def snow(density=512):
    """Packed snow, 512 x 512, repeating.

    The pattern has fourfold rotation symmetry (wallpaper group p4), so the same tile continues without a seam
    when a neighbouring cube face is turned by 90 degrees.
    """
    n = density
    rng = np.random.default_rng(11)

    def turned(x, y):
        """All copies of points of the first quarter inside the tile and a border around it."""
        c = n / 2
        dx, dy = x - c, y - c
        px = np.stack([c + dx, c - dy, c - dx, c + dy], 1)
        py = np.stack([c + dy, c + dx, c - dy, c - dx], 1)
        return px, py

    def sym(a):
        return (a + np.rot90(a, 1) + np.rot90(a, 2) + np.rot90(a, 3)) / 2

    # lumps pressed together: flattened caps, larger ones first
    base = np.full((n, n), -30.0)
    count = 230
    lx, ly = rng.uniform(0, n / 2, count), rng.uniform(0, n / 2, count)
    lr = 9 + 62 * rng.uniform(0, 1, count) ** 2.6
    top = np.minimum(lr * 0.50, 13)
    lz = rng.uniform(-6, 3.0, count) - top * 0.55
    sq = rng.uniform(0.7, 1.0, count)
    la = rng.uniform(0, np.pi, count)
    px, py = turned(lx, ly)
    for i in range(count):
        for k in range(4):
            r = int(lr[i] * 1.5) + 2
            yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
            ix, iy = int(np.floor(px[i, k])), int(np.floor(py[i, k]))
            ddx, ddy = xx + ix + 0.5 - px[i, k], yy + iy + 0.5 - py[i, k]
            a = la[i] + k * np.pi / 2
            u, v = (ddx * np.cos(a) + ddy * np.sin(a)) * sq[i], -ddx * np.sin(a) + ddy * np.cos(a)
            d = (np.abs(u) ** 2.6 + np.abs(v) ** 2.6) ** (1 / 2.6) / lr[i]
            cap = np.where(d < 1, lz[i] + top[i] * (np.clip(1 - d ** 3.2, 0, 1)) ** 0.5, -40)
            np.maximum.at(base, ((yy + iy) % n, (xx + ix) % n), cap)
    w2 = (True, True)
    floor = sym(pc.fbm(n, n, 7, 7, 3, 21)) * 3.0 - 6.0
    base = np.maximum(base, floor)
    base = 0.72 * blur(base, 1.2, w2) + 0.28 * blur(base, 5.0, w2) + 4.0 * sym(pc.fbm(n, n, 5, 5, 3, 22))
    base = (base + np.rot90(base) + np.rot90(base, 2) + np.rot90(base, 3)) / 4
    soft = pc.smooth(sym(pc.fbm(n, n, 6, 6, 2, 23)), -0.45, 0.45)     # 0 pressed smooth, 1 loose
    # cracks between the pressed layers
    bend = sym(pc.fbm(n, n, 4, 4, 4, 24, 0.6))
    crack = np.exp(-(bend / 0.035) ** 2) * pc.smooth(sym(pc.fbm(n, n, 5, 5, 2, 25)), -0.1, 0.5)
    yy, xx = np.mgrid[0:n, 0:n] + 0.5                         # no closed rings around the centres of rotation
    corner = np.hypot(np.minimum(xx, n - xx), np.minimum(yy, n - yy))
    centre = np.hypot(xx - n / 2, yy - n / 2)
    crack = crack * pc.smooth(np.minimum(corner, centre), 45, 80)
    base = base - 6.0 * blur(crack, 0.8, w2)
    # crumbs that stick to the loose places
    crumbs = np.zeros((n, n))
    count = 1100
    lx, ly, lr = rng.uniform(0, n / 2, count), rng.uniform(0, n / 2, count), 2.6 + 13 * rng.uniform(0, 1, count) ** 3.2
    ok = rng.uniform(0, 1, count) < sample(soft, ly - 0.5, lx - 0.5) ** 2
    px, py = turned(lx[ok], ly[ok])
    shape = rng.uniform(0, 1, (len(px), 6))                   # angular, longer than wide, tilted
    for i, rad in enumerate(lr[ok]):
        for k in range(4):
            q = int(rad * 1.5) + 2
            yy, xx = np.mgrid[-q:q + 1, -q:q + 1]
            ix, iy = int(np.floor(px[i, k])), int(np.floor(py[i, k]))
            u, v = xx + ix + 0.5 - px[i, k], yy + iy + 0.5 - py[i, k]
            t = np.arctan2(v, u) - k * np.pi / 2
            edge = 1 + 0.26 * np.cos(2 * t + 6.28 * shape[i, 0]) + 0.17 * np.cos(3 * t + 6.28 * shape[i, 1]) + 0.10 * np.cos(5 * t + 6.28 * shape[i, 2])
            d = np.hypot(u, v) / (rad * edge)
            high = (0.35 + 0.35 * shape[i, 3]) * rad * (1 + (0.8 * shape[i, 4] - 0.1) * d * np.cos(t + 6.28 * shape[i, 5]))
            np.maximum.at(crumbs, ((yy + iy) % n, (xx + ix) % n), high * 1.25 * np.clip(1 - d ** 2, 0, 1) ** 0.9)
    base = base + 0.85 * blur(crumbs, 1.7, w2)
    base = (base + np.rot90(base) + np.rot90(base, 2) + np.rot90(base, 3)) / 4
    base -= base.mean()

    # grains
    pad = 8
    cv = pc.Canvas(n, n, pad)
    white = np.array([0.835, 0.875, 0.920])
    gy, gx = np.meshgrid(np.arange(-pad / 2, n / 2 + pad / 2), np.arange(-pad / 2, n / 2 + pad / 2), indexing="ij")
    gx, gy = gx.ravel() * 2 + 1.0, gy.ravel() * 2 + 1.0       # lattice that turns into itself
    cv.spheres(gx, gy, sample(base, gy - 0.5, gx - 0.5) - 2.1, 1.75, np.repeat(white[None, :] * 0.97, len(gx), 0))
    for cnt, r0, r1, z0, z1 in ((46000, 0.8, 1.5, -0.7, 0.35), (9000, 1.3, 2.3, -0.6, 0.7), (420, 2.6, 4.6, -0.8, 1.2)):
        x, y = rng.uniform(0, n / 2, cnt), rng.uniform(0, n / 2, cnt)
        r, z, t = rng.uniform(r0, r1, cnt), rng.uniform(z0, z1, cnt), rng.uniform(0.90, 1.05, cnt)
        s = sample(soft, y - 0.5, x - 0.5)
        if r0 > 1:
            keep = rng.uniform(0, 1, cnt) < 0.25 + 0.75 * s
            x, y, r, z, t, s = [v[keep] for v in (x, y, r, z, t, s)]
        z = z * (0.35 + 0.65 * s) - r * 0.55
        blue = rng.uniform(-0.012, 0.012, len(x))
        shade = white[None, :] * t[:, None] + np.stack([-blue, 0 * blue, blue], 1)
        qx, qy = turned(x, y)
        for k in range(4):
            b = sample(base, qy[:, k] - 0.5, qx[:, k] - 0.5)
            for ox in (-n, 0, n):
                for oy in (-n, 0, n):
                    X, Y = qx[:, k] + ox, qy[:, k] + oy
                    m = (X > -pad - 5) & (X < n + pad + 5) & (Y > -pad - 5) & (Y < n + pad + 5)
                    if m.any():
                        cv.spheres(X[m], Y[m], (b + z)[m], r[m], shade[m])
    p = pc.finish(cv, relief=0.66, rough=0.86, cavity=0.05, ao_depth=0.55, rough_var=0.06)
    # ice crystals that catch the light
    x, y, g = rng.uniform(0, n / 2, 900), rng.uniform(0, n / 2, 900), rng.uniform(0.25, 0.6, 900)
    qx, qy = turned(x, y)
    for k in range(4):
        np.minimum.at(p.rough, (np.floor(qy[:, k]).astype(int) % n + pad, np.floor(qx[:, k]).astype(int) % n + pad), g)
    for a in ("color", "normal", "rough", "ao"):
        setattr(p, a, getattr(p, a)[pad:-pad, pad:-pad])
    at = Atlas()
    at.paste(p, 0, 0)
    at.height = pc.shrink(cv.result()[0], pc.SS)[pad:-pad, pad:-pad]
    return at


# ---------------------------------------------------------------- felt hat

def felt(w, h, seed, wrap_u=True, macro=2.2, light=1.0):
    """Matted wool: short curled fibres pressed flat, a few loose light hairs, soft lumps."""
    rng = np.random.default_rng(seed)
    base = lin("#303036") * light
    cv, fz = pc.Canvas(w, h, PAD), pc.Canvas(w, h, PAD)

    def fibres(target, count, length, radius, z0, z1, lo, hi, bend):
        k = 14
        t = np.linspace(0, 1, k)[None, :]
        m = 0 if wrap_u else PAD + 6
        x0, y0 = rng.uniform(-m, w + m, (count, 1)), rng.uniform(-PAD - 6, h + PAD + 6, (count, 1))
        a = rng.uniform(0, 2 * np.pi, (count, 1)) + rng.normal(0, bend, (count, 1)) * t + rng.normal(0, 0.8, (count, 1)) * np.sin(4 * t)
        ln = length * rng.uniform(0.5, 1.4, (count, 1))
        x, y = x0 + np.cumsum(np.cos(a), 1) / k * ln, y0 + np.cumsum(np.sin(a), 1) / k * ln
        z = rng.uniform(z0, z1, (count, 1)) + 0.5 * np.sin(np.pi * t)
        tint = rng.normal(0, 0.05, (count, 1))
        s = base[None, :] * rng.uniform(lo, hi, (count, 1)) ** 1.5 * np.concatenate([1 + tint, 1 + 0 * tint, 1 - tint], 1)
        for ox in ((-w, 0, w) if wrap_u else (0,)):
            keep = (x.max(1) + ox > -PAD - 2) & (x.min(1) + ox < w + PAD + 2)
            pc.yarn(target, x[keep] + ox, y[keep], z[keep], radius, s[keep], plies=1)
    area = (w + 2 * PAD) * (h + 2 * PAD)
    fibres(cv, int(area * 1.10), 7.5, 0.42, -1.6, 0.0, 0.62, 1.25, 1.8)
    fibres(fz, int(area * 0.016), 9, 0.20, 0.0, 1.0, 1.3, 2.4, 2.8)
    H, W = int(np.ceil(h) + 2 * PAD), int(np.ceil(w) + 2 * PAD)
    m = pc.fbm(H, int(w), H / 15, w / 15, 3, seed + 3)
    m = np.pad(m, ((0, 0), (PAD, PAD)), mode="wrap") if wrap_u else pc.fbm(H, W, H / 15, W / 15, 3, seed + 3)
    p = pc.finish(cv, relief=0.55, rough=0.95, cavity=0.45, macro=m * macro, loose=fz, loose_mix=0.55, rough_var=0.05)
    dust = pc.smooth(m, 0.0, 0.9)
    p.color = p.color * (1 + 0.10 * m)[:, :, None] + 0.004 * dust[:, :, None]
    return p


def ribbon(w, h):
    """Grosgrain band: fine cross ribs between two woven edges, faded in places."""
    wrap = (False, True)
    y, x = grid(w, h, wrap)
    pitch = w / round(w / 2.9)
    v = y / h
    wave = 0.35 * np.sin(2 * np.pi * x / w * 3) + 0.2 * np.sin(2 * np.pi * x / w * 7 + 1)
    ribs = np.abs(np.cos(np.pi * x / pitch)) ** 0.7
    weft = 0.5 + 0.5 * np.cos(2 * np.pi * (y / 1.7 + 0.5 * np.floor(x / pitch)))
    edge = pc.smooth(np.abs(v - 0.5), 0.41, 0.44)
    height = 0.85 * ribs + 0.12 * weft + edge * (0.7 + 0.5 * weft - 0.6 * ribs) + 1.1 * wave
    fade = noise(y.shape, 14, 22, 3, 41)
    rgb = tone(lin("#17171C"), 0.72 + 0.50 * ribs + 0.20 * fade + 0.25 * edge)
    return surface(height, rgb, 0.70 + 0.08 * fade - 0.06 * ribs, wrap, relief=0.60, cavity_color=0.5)


def lining(w, h):
    wrap = (False, False)
    y, x = grid(w, h, wrap)
    height = 0.35 * np.cos(2 * np.pi * (x + y) / 3.2) + 1.2 * noise(y.shape, 12, 9, 2, 43)
    return surface(height, tone(lin("#1E1B20"), 0.9 + 0.25 * noise(y.shape, 9, 9, 2, 44)), 0.66 + 0 * x, wrap, relief=0.6)


# ---------------------------------------------------------------- knit scarf

def knit():
    c, r, w, h = KNIT
    p = pc.rib(c, r, w, h, PAD, {0: RED}, 6, period=r).tone(RED)
    p.metal = np.zeros(p.rough.shape)
    return p


# ---------------------------------------------------------------- carrot

def carrot(w, h):
    """v = 0 is the thick end. Cross creases of different length, fine skin lines, a few root scars."""
    wrap = (False, True)
    y, x = grid(w, h, wrap)
    rng = np.random.default_rng(51)
    height = 0.9 * noise(y.shape, 9, 60, 3, 52) + 0.35 * noise(y.shape, 2.2, 26, 2, 53)
    dark, pale = np.zeros_like(x), np.zeros_like(x)
    for i in range(74):
        v0 = h * rng.uniform(0, 1) ** 1.15 if i > 10 else rng.uniform(0, h * 0.16)
        u0, ln, dep = rng.uniform(0, w), rng.uniform(8, 44), rng.uniform(0.4, 1.0)
        wd = rng.uniform(0.55, 1.15)
        du = np.mod(x - u0 + w / 2, w) - w / 2
        path = v0 + rng.uniform(-1.4, 1.4) * np.sin(du / w * 2 * np.pi * 1.5) + 0.35 * np.sin(du * 0.35 + i)
        along = pc.smooth(np.abs(du), ln / 2, ln / 2 * 0.55)
        g = np.exp(-((y - path) / wd) ** 2) * along * dep
        height = height - 1.7 * g + 0.55 * np.exp(-((y - path - 2.0 * wd) / (1.4 * wd)) ** 2) * along * dep
        dark = np.maximum(dark, g)
        if i % 5 == 0:
            q = np.exp(-(du / 2.0) ** 2 - ((y - path) / 1.3) ** 2)
            height, pale = height + 1.4 * q, np.maximum(pale, q)
    v = np.clip(y / h, 0, 1)
    skin = 1 + 0.13 * noise(y.shape, 10, 30, 3, 54) + 0.06 * noise(y.shape, 1.6, 18, 2, 55)
    rgb = mix(tone(lin("#D2601B"), skin), tone(lin("#E07B2B"), skin), pc.smooth(v + 0.2 * noise(y.shape, 20, 30, 2, 56), 0.35, 1.0))
    rgb = mix(rgb, tone(lin("#8A3A12"), skin), np.clip(dark * 0.80, 0, 1))
    rgb = mix(rgb, tone(lin("#E9A765"), skin), np.clip(pale * 0.7, 0, 1))
    soil = pc.smooth(noise(y.shape, 14, 16, 3, 57) - 1.9 * v, 0.02, 0.55)
    rgb = mix(rgb, tone(lin("#5C3A1E"), skin), 0.55 * soil)
    return surface(height, rgb, 0.55 + 0.20 * dark + 0.25 * soil + 0.06 * noise(y.shape, 3, 14, 2, 58), wrap, relief=0.85, cavity_color=0.3)


def carrot_end(w, h):
    """The cut leaf stalks: rings of dark fibrous stubs in the middle of the thick end."""
    wrap = (False, False)
    y, x = grid(w, h, wrap)
    dx, dy = x - w / 2, y - h / 2
    a = np.arctan2(dy, dx)
    r = np.hypot(dx, dy) / (w / 2) * (1 + 0.06 * np.sin(5 * a + 1) + 0.04 * np.sin(9 * a))
    n = noise(y.shape, 4, 4, 3, 61)
    stubs = np.abs(np.sin(6.5 * a + 5 * r)) * np.exp(-((r - 0.40) / 0.13) ** 2)
    core = pc.smooth(r, 0.34, 0.14)
    height = 2.6 * stubs + 1.6 * core * (0.6 + 0.6 * n) - 2.4 * np.exp(-((r - 0.62) / 0.09) ** 2) + 0.8 * n
    inside = pc.smooth(r + 0.10 * n, 0.74, 0.52)
    rgb = tone(lin("#B9571C"), 1 + 0.2 * n)
    rgb = mix(rgb, tone(lin("#2E2415"), 1 + 0.5 * n), inside)
    rgb = mix(rgb, tone(lin("#59532A"), 1 + 0.4 * n), np.clip(stubs * 0.75, 0, 1))
    return surface(height, rgb, 0.80 + 0.1 * n, wrap, relief=0.9, cavity_color=0.5)


# ---------------------------------------------------------------- coal

COAL_CELLS = 4


def coal(w, h):
    """4 x 4 cells, one per facet: glassy breaks with shell ripples, dull layered faces, crumbling ones."""
    wrap = (False, False)
    y, x = grid(w, h, wrap)
    rng = np.random.default_rng(71)
    cell = w / COAL_CELLS
    ci = np.clip(np.floor(x / cell), 0, 3).astype(int) + 4 * np.clip(np.floor(y / cell), 0, 3).astype(int)
    kind = np.array([0, 1, 2, 0, 2, 0, 1, 0, 1, 2, 0, 1, 0, 1, 0, 2])[ci]
    cx, cy = (rng.uniform(-0.4, 1.4, 16) * cell)[ci], (rng.uniform(-0.6, -0.1, 16) * cell)[ci]
    gx, gy = np.mod(x, cell) - cx, np.mod(y, cell) - cy
    n, fine = noise(y.shape, 7, 7, 4, 72), noise(y.shape, 1.6, 1.6, 2, 73)
    ra = np.hypot(gx, gy) + 1.6 * n
    fade = pc.smooth(noise(y.shape, 9, 9, 2, 77), -0.3, 0.6)
    shell = 0.75 * fade * np.sin(ra * 0.80) + 0.25 * np.sin(ra * 2.1 + 1) * (1 - fade)
    ang = rng.uniform(0, np.pi, 16)[ci]
    d = gx * np.cos(ang) + gy * np.sin(ang) + 2.4 * n
    layer = pc.smooth(np.mod(d / 3.7, 1), 0.0, 0.45) * (0.3 + 0.7 * fade) + 0.6 * pc.smooth(np.mod(d / 7.3, 1), 0, 0.2)
    f1, f2, _ = pc.worley(*y.shape, 34, 34, 74)
    crumb = 1.4 * (f2 - f1) + 0.8 * fine
    height = np.choose(kind, [shell + 0.25 * n, layer + 0.35 * fine, crumb + n])
    f1, f2, _ = pc.worley(*y.shape, 9, 9, 75)
    crack = pc.smooth(f2 - f1, 0.07, 0.0) * pc.smooth(noise(y.shape, 8, 8, 2, 78), 0.0, 0.5)
    height = height + 0.55 * noise(y.shape, 2.4, 2.4, 2, 79) - 1.6 * crack
    rough = np.choose(kind, [0.24 + 0.06 * n, 0.50 + 0.10 * layer, 0.80 + 0.08 * fine]) + 0.3 * crack
    dust = pc.smooth(noise(y.shape, 5, 5, 3, 76), 0.15, 0.8) * np.choose(kind, [0.25, 0.7, 1.0])
    rgb = tone(lin("#1B1C20"), np.choose(kind, [0.75 + 0.1 * n, 0.95 + 0.35 * layer, 1.35 + 0.6 * fine])) + 0.020 * dust[:, :, None]
    return surface(height, rgb, rough + 0.12 * dust, wrap, relief=0.55, cavity_color=0.4)


# ---------------------------------------------------------------- wood

def bark(w, h):
    """Dry twig bark, repeating both ways: long lifted plates, fissures between them, lenticels, lichen specks."""
    wrap = (True, True)
    y, x = grid(w, h, wrap)
    H, W = y.shape
    n = noise(y.shape, 26, 12, 3, 81)
    f1, f2, cell = pc.worley(H, W, 8, 10, 82)
    g1, g2, _ = pc.worley(H, W, 17, 19, 83)
    dy, dx = 16 * noise(y.shape, 18, 10, 2, 84), 9 * noise(y.shape, 14, 9, 2, 85)
    edge, small = warp(f2 - f1, dy, dx), warp(g2 - g1, dy * 0.6, dx * 0.8)
    rnd = np.random.default_rng(86).uniform(-1, 1, cell.max() + 1)
    plate = blur(warp(rnd[cell], dy, dx), 1.0, wrap)
    grain = noise(y.shape, 16, 1.5, 2, 87)
    open_, hair = pc.smooth(noise(y.shape, 22, 9, 2, 93), -0.35, 0.35), pc.smooth(noise(y.shape, 15, 7, 2, 94), -0.2, 0.5)
    crack, fine = pc.smooth(edge, 0.24, 0.0) * open_, pc.smooth(small, 0.18, 0.0) * hair
    height = 1.6 * pc.smooth(edge, 0.0, 0.42) * open_ + 0.5 * plate + 0.80 * grain + 0.8 * n - 0.7 * fine
    rng = np.random.default_rng(88)
    lent = np.zeros_like(x)
    for _ in range(46):
        u0, v0, a, b = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(1.6, 4.0), rng.uniform(0.6, 1.0)
        du, dv = np.mod(x - u0 + w / 2, w) - w / 2, np.mod(y - v0 + h / 2, h) - h / 2
        lent = np.maximum(lent, np.exp(-(du / a) ** 2 - (dv / b) ** 2))
    height = height + 1.0 * lent
    value = 1 + 0.15 * plate + 0.20 * n + 0.24 * grain
    rgb = mix(tone(lin("#6A5545"), value), tone(lin("#7F7468"), value), pc.smooth(noise(y.shape, 34, 16, 3, 89), -0.1, 0.6))
    rgb = mix(rgb, tone(lin("#2C1F17"), value), np.clip(0.85 * crack + 0.35 * fine, 0, 1))
    rgb = mix(rgb, tone(lin("#A08F78"), value), 0.65 * lent)
    lichen = pc.smooth(noise(y.shape, 9, 8, 4, 90), 0.48, 0.66)
    rgb = mix(rgb, tone(lin("#8E937C"), 1 + 0.3 * grain), 0.55 * lichen)
    return surface(height + 0.5 * lichen, rgb, 0.86 + 0.06 * n + 0.05 * crack, wrap, relief=0.85, cavity_color=0.35)


def cut_wood(w, h):
    wrap = (False, False)
    y, x = grid(w, h, wrap)
    r = np.hypot(x - w / 2, y - h / 2) + 0.7 * noise(y.shape, 9, 9, 2, 91)
    ring = 0.5 + 0.5 * np.sin(r * 2.6)
    rgb = mix(tone(lin("#B08A5C"), 0.85 + 0.25 * ring), tone(lin("#4A3626"), 1 + 0 * x), pc.smooth(r / (w / 2), 0.80, 0.95))
    return surface(0.6 * ring + 0.6 * noise(y.shape, 2, 2, 2, 92), rgb, 0.85 + 0 * x, wrap)


def stick(w, h):
    """The whole roasting stick. v = 0 handle, v = h tip. Bark, a ragged peeled border, bare wood, carved point."""
    wrap = (False, True)
    y, x = grid(w, h, wrap)
    v = np.clip(y / h, 0, 1)
    wob = noise(y.shape, 26, 14, 3, 101)
    # bark
    f1, f2, cell = pc.worley(*y.shape, 15, 6, 102)
    dy, dx = 14 * noise(y.shape, 20, 10, 2, 103), 6 * noise(y.shape, 14, 9, 2, 104)
    edge = warp(f2 - f1, dy, dx)
    grain = noise(y.shape, 22, 1.4, 2, 105)
    open_ = pc.smooth(noise(y.shape, 20, 7, 2, 113), -0.15, 0.55)
    crack = pc.smooth(edge, 0.18, 0.0) * open_
    bh = 1.0 * pc.smooth(edge, 0, 0.35) * open_ + 1.10 * grain + 0.9 * wob
    rng = np.random.default_rng(114)
    lent = np.zeros_like(x)
    for _ in range(60):
        u0, v0, a, b = rng.uniform(0, w), rng.uniform(0, h * 0.6), rng.uniform(1.3, 3.0), rng.uniform(0.5, 0.8)
        du = np.mod(x - u0 + w / 2, w) - w / 2
        lent = np.maximum(lent, np.exp(-(du / a) ** 2 - ((y - v0) / b) ** 2))
    bh = bh + 0.9 * lent
    bc = mix(tone(lin("#5E4433"), 1 + 0.30 * wob + 0.34 * grain), tone(lin("#2B1C13"), 1 + 0 * x), 0.75 * crack)
    bc = mix(bc, tone(lin("#A98C6C"), 1 + 0 * x), 0.7 * lent)
    # wood under it
    fibre = noise(y.shape, 60, 1.1, 3, 106)
    wh = 0.35 * fibre + 0.4 * noise(y.shape, 40, 9, 2, 107)
    wc = tone(lin("#CDAA7C"), 1 + 0.12 * fibre + 0.10 * noise(y.shape, 30, 7, 3, 108))
    rng = np.random.default_rng(109)
    rest = np.zeros_like(x)                                  # strips of bast left on the wood
    for _ in range(26):
        u0, v0, a, b = rng.uniform(0, w), rng.uniform(0.42, 0.90) * h, rng.uniform(0.7, 1.9), rng.uniform(9, 30)
        du = np.mod(x - u0 + 1.5 * np.sin(y / 17) + w / 2, w) - w / 2
        rest = np.maximum(rest, np.exp(-(du / a) ** 2 - ((y - v0) / b) ** 4))
    wc = mix(wc, tone(lin("#93683F"), 1 + 0.2 * grain), 0.75 * rest)
    for v0, u0 in ((0.60, 0.3), (0.79, 0.75)):               # small knots
        du, dv = np.mod(x - u0 * w + w / 2, w) - w / 2, y - v0 * h
        k = np.exp(-(du / 3.2) ** 2 - (dv / 4.5) ** 2)
        wh, wc = wh + 1.2 * k * np.cos(np.hypot(du, dv) * 1.3), mix(wc, tone(lin("#6E4A2B"), 1 + 0 * x), 0.8 * k)
    # border of the bark: long tongues around the stick, one peeled window below it
    side = np.cos(2 * np.pi * x / w + 0.6)
    border = 0.47 + 0.055 * side + 0.05 * noise(y.shape, 30, 6, 3, 110) + 0.012 * noise(y.shape, 5, 3, 2, 111)
    has = pc.smooth(v, border + 0.004, border - 0.004)
    win = (np.mod(x / w - 0.62 + 0.5, 1) - 0.5) / 0.26
    hole = pc.smooth(np.hypot(win, (v - 0.33) / 0.055) + 0.35 * noise(y.shape, 12, 5, 3, 112), 1.0, 0.9)
    has = has * (1 - hole)
    height = wh * (1 - has) + (bh + 2.2) * has
    rgb = mix(wc, bc, has)
    rim = np.clip(4 * has * (1 - has), 0, 1)
    rgb = mix(rgb, tone(lin("#8C5B33"), 1 + 0 * x), 0.6 * rim)
    rough = (0.66 + 0.08 * fibre) * (1 - has) + 0.86 * has
    # carved point: flat knife strokes, fresh and pale
    cut = pc.smooth(v, 0.905, 0.915)
    fa = np.mod(x / w * 5 + 0.7 * np.floor(v * 40) * 0.35, 1)
    knife = 1.3 * np.abs(fa - 0.5) + 0.7 * pc.smooth(np.mod(v * 40, 1), 0.0, 0.25)
    height = height * (1 - cut) + (knife + 0.25 * fibre) * cut
    rgb = mix(rgb, tone(lin("#E6CB9C"), 0.94 + 0.10 * fibre + 0.10 * knife), cut)
    rgb = mix(rgb, tone(lin("#A9814F"), 1 + 0 * x), 0.6 * np.exp(-((v - 0.910) / 0.003) ** 2))
    p = surface(height, rgb, rough * (1 - cut) + 0.60 * cut, wrap, relief=0.85, cavity_color=0.35)
    return p


def atlas_panels():
    d = ISLANDS
    out = {"brim-top": felt(*d["brim-top"], 31, light=1.10), "brim-under": felt(*d["brim-under"], 32), "crown-wall": felt(*d["crown-wall"], 33),
           "crown-top": felt(*d["crown-top"], 34, wrap_u=False, light=1.06), "ribbon": ribbon(*d["ribbon"]), "lining": lining(*d["lining"]),
           "knit": knit(), "fringe": pc.yarn_end(*d["fringe"], PAD, RED, 14).tone(RED), "carrot": carrot(*d["carrot"]),
           "carrot-end": carrot_end(*d["carrot-end"]), "coal": coal(*d["coal"]), "bark": bark(*d["bark"]),
           "cut-wood": cut_wood(*d["cut-wood"]), "stick": stick(*d["stick"])}
    for n, p in out.items():
        want = tuple(int(np.ceil(v)) + 2 * PAD for v in d[n][::-1])
        assert p.color.shape[:2] == want, (n, p.color.shape, want)
    return out


# ---------------------------------------------------------------- paper lantern

def folds(h, w, cells_y, cells_x, seed):
    """Crumpled sheet: flat triangles between random heights, periodic both ways, about -1..1."""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    rng = np.random.default_rng(seed)
    gy, gx = np.meshgrid(np.arange(cells_y), np.arange(cells_x), indexing="ij")
    py = ((gy + rng.uniform(0.02, 0.98, gy.shape)) / cells_y).ravel()
    px = ((gx + rng.uniform(0.02, 0.98, gx.shape)) / cells_x).ravel()
    pz = rng.uniform(-1, 1, px.shape)
    X, Y, Z = [], [], []
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            k = (px + ox > -0.45) & (px + ox < 1.45) & (py + oy > -0.45) & (py + oy < 1.45)
            X.append(px[k] + ox), Y.append(py[k] + oy), Z.append(pz[k])
    X, Y, Z = np.concatenate(X) * w, np.concatenate(Y) * h, np.concatenate(Z)
    _, _, tris, vid, _, _ = delaunay_2d_cdt([Vector((a, b)) for a, b in zip(X, Y)], [], [], 0, 1e-6)
    out = np.zeros((h, w))
    for t in tris:
        i = [vid[k][0] for k in t]
        x, y, z = X[i], Y[i], Z[i]
        x0, x1 = max(0, int(np.floor(x.min()))), min(w, int(np.ceil(x.max())) + 1)
        y0, y1 = max(0, int(np.floor(y.min()))), min(h, int(np.ceil(y.max())) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1] + 0.5
        det = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        a = ((y[1] - y[2]) * (xx - x[2]) + (x[2] - x[1]) * (yy - y[2])) / det
        b = ((y[2] - y[0]) * (xx - x[2]) + (x[0] - x[2]) * (yy - y[2])) / det
        c = 1 - a - b
        m = (a >= -1e-9) & (b >= -1e-9) & (c >= -1e-9)
        out[y0:y1, x0:x1][m] = (a * z[0] + b * z[1] + c * z[2])[m]
    return out


FIRE = np.array([1.0, 0.262, 0.012])                # 2000 K, linear, brightest channel 1


def top_glow(hot):
    """The burning part of the wick is yellower than its side."""
    return np.clip(hot - 0.5, 0, 1)[:, :, None] * np.array([0.0, 0.45, 0.16])


def lantern(profile):
    """The whole lantern material. profile: (arc length 0..1, radius, height) samples of the paper from rim to apex."""
    at = Atlas(lin("#E9DFC8"))
    n = pc.SIZE
    at.emissive = np.zeros((n, n, 3))
    # ---- hanji
    x0, y0, x1, y1 = LANTERN["paper"]
    lo, hi = 90, n
    h, w = hi - lo, n
    H, W = h * S, w * S
    wrap = (False, True)
    y, x = np.meshgrid((np.arange(H) + 0.5) / S + lo, (np.arange(W) + 0.5) / S, indexing="ij")
    v = np.clip((y - y0) / (y1 - y0), 0, 1)
    big, mid, small = folds(H, W, 6, 7, 111), folds(H, W, 13, 15, 112), folds(H, W, 30, 36, 113)
    height = 7.5 * blur(big, 2.5, wrap) + 3.6 * blur(mid, 1.3, wrap) + 1.0 * blur(small, 0.8, wrap)
    crease = np.abs(blur(mid, 1.0, wrap) - blur(mid, 5.0, wrap))
    # mulberry fibres: long, curved, lying in all directions, bundles are thicker
    rng = np.random.default_rng(114)
    cv = pc.Canvas(w, h, 0, ss=S)
    for count, length, radius, lo_t, hi_t in ((5200, 46, 0.30, 0.3, 0.6), (900, 80, 0.55, 0.5, 0.9), (110, 60, 1.0, 0.8, 1.0)):
        k = 60 if length > 50 else 44
        t = np.linspace(0, 1, k)[None, :]
        fx, fy = rng.uniform(0, w, (count, 1)), rng.uniform(-20, h + 20, (count, 1))
        a = rng.uniform(0, 2 * np.pi, (count, 1)) + rng.normal(0, 0.9, (count, 1)) * t + 0.35 * np.sin(5 * t + rng.uniform(0, 6, (count, 1)))
        ln = length * rng.uniform(0.4, 1.4, (count, 1))
        fx, fy = fx + np.cumsum(np.cos(a), 1) / k * ln, fy + np.cumsum(np.sin(a), 1) / k * ln
        rr = radius * (0.4 + 0.6 * np.sin(np.pi * t)) * rng.uniform(0.7, 1.3, (count, 1))
        s = np.repeat(rng.uniform(lo_t, hi_t, (count, 1)), 3, 1)
        for ox in (-w, 0, w):
            keep = (fx.max(1) + ox > -2) & (fx.min(1) + ox < w + 2)
            pc.yarn(cv, fx[keep] + ox, fy[keep], np.zeros_like(fx[keep]), rr[keep], s[keep], plies=1)
    fh, frgb, hit = cv.result()
    fibre = np.where(hit, frgb[:, :, 0], 0.0)
    fh = np.where(hit, fh - fh[hit].min(), 0) * np.clip(fibre, 0, 1)
    cloud = pc.fbm(H, W, 9, 11, 4, 115)                       # uneven pulp
    # four gores per turn, two per texture width: overlap 9 texels wide with a glued edge
    d = np.minimum(np.abs(x - 128), np.abs(x - 384))
    side = np.where(np.abs(x - 128) < np.abs(x - 384), x - 128, x - 384)
    lap = pc.smooth(d + 0.7 * pc.fbm(H, W, 30, 4, 2, 116), 5.4, 4.4)
    hem = pc.smooth(y + 0.8 * pc.fbm(H, W, 3, 14, 2, 117), y0 + 13.4, y0 + 12.4)
    pucker = np.sin(y * 0.55 + 2 * np.sin(y * 0.13)) * np.exp(-(d / 13) ** 2)
    height = height * (1 - 0.45 * np.exp(-(d / 9) ** 2)) + 0.45 * fh + 1.5 * lap + 1.6 * hem + 0.6 * pucker + 0.35 * cloud
    double = np.clip(lap + hem, 0, 1.3)
    warm, pale = lin("#E2D3B4"), lin("#F0E7D3")
    rgb = mix(np.ones((H, W, 3)) * warm, np.ones((H, W, 3)) * pale, np.clip(0.55 + 0.45 * cloud, 0, 1))
    rgb = rgb * (1 - 0.13 * fibre - 0.07 * np.clip(crease * 2.2, 0, 1) - 0.05 * double)[:, :, None]
    glue = np.exp(-((np.abs(side) - 4.8) / 0.8) ** 2)
    rgb = rgb * (1 - 0.14 * glue)[:, :, None]
    p = surface(height, rgb, 0.80 + 0.05 * cloud - 0.05 * fibre, wrap, relief=0.75, cavity_color=0.12, cavity_gain=0.5)
    s_ = slice(PAD, -PAD)
    for name in ("color", "normal", "rough", "ao"):
        getattr(at, name)[lo:hi] = getattr(p, name)[:, s_]
    # light of the flame through the paper: inverse square, angle, a share of light bounced inside
    arc, rad, z = profile
    vv = (np.arange(h) + 0.5 + lo - y0) / (y1 - y0)
    r, zz = np.interp(vv, arc, rad), np.interp(vv, arc, z)
    e = 1e-3
    tr = np.interp(vv + e, arc, rad) - np.interp(vv - e, arc, rad)
    tz = np.interp(vv + e, arc, z) - np.interp(vv - e, arc, z)
    ln = np.maximum(np.hypot(tr, tz), 1e-9)
    nr, nz = tz / ln, -tr / ln
    fz = 0.115
    dist = np.sqrt(r * r + (zz - fz) ** 2)
    direct = np.clip((r * nr + (zz - fz) * nz) / dist, 0.05, 1) / dist ** 2
    direct = blur(direct[:, None].repeat(3, 1), 6)[:, 1]
    glow = direct / direct.max() * 0.86 + 0.14 * (1 - 0.45 * np.clip(vv, 0, 1))
    thick = 1 - 0.30 * fibre - 0.42 * double + 0.20 * cloud - 0.30 * np.clip(crease * 1.6, 0, 1)
    thick = pc.shrink(np.clip(thick, 0.2, 1.4), S)
    nrm = p.normal[:, s_]
    thick = thick * (1 + 0.45 * nrm[:, :, 1])                   # folds turned towards the flame pass more light
    lum = np.clip(glow[:, None] * thick, 0, 1.2)
    hue = np.stack([np.ones_like(lum), 0.250 + 0.085 * lum, 0.010 + 0.030 * lum], 2)
    at.emissive[lo:hi] = np.clip(lum[:, :, None] * hue * 0.92, 0, 1)

    # ---- bamboo hoop: u around, v around the section (outside, below, inside)
    x0, y0, x1, y1 = LANTERN["bamboo"]
    H, W = 38 * S, n * S
    y, x = np.meshgrid((np.arange(H) + 0.5) / S, (np.arange(W) + 0.5) / S, indexing="ij")
    fib = pc.fbm(H, W, 26, 9, 3, 121)
    node = sum(np.exp(-((np.mod(x - c + 256, 512) - 256) / 1.6) ** 2) for c in (70, 236, 401))
    ring = sum(np.exp(-((np.mod(x - c + 256, 512) - 256) / 7.0) ** 2) for c in (70, 236, 401))
    tie = sum(pc.smooth(np.abs(np.mod(x - c + 256, 512) - 256), 6.5, 5.5) for c in (0, 128, 256, 384))
    thread = np.abs(np.sin(np.pi * x / 2.0))
    height = 0.6 * fib + 1.6 * node + tie * (1.6 + 0.9 * thread)
    rgb = mix(tone(lin("#B58E52"), 1 + 0.25 * fib), tone(lin("#7C5A2E"), 1 + 0.2 * fib), np.clip(node + 0.3 * ring, 0, 1))
    rgb = mix(rgb, tone(lin("#D9CDB4"), 0.7 + 0.35 * thread), np.clip(tie, 0, 1))
    q = surface(height, rgb, 0.52 + 0.12 * fib + 0.3 * tie, wrap, relief=0.8)
    for name in ("color", "normal", "rough", "ao"):
        getattr(at, name)[0:38] = getattr(q, name)[:, s_]
    sect = np.interp(np.arange(38) + 0.5, [0, 8, 14, 22, 38], [0.05, 0.06, 0.12, 0.42, 0.42])      # the inside faces the flame
    at.emissive[0:38] = q.color[:, s_] * sect[:, None, None] * FIRE * np.array([1, 1.25, 2.0])

    # ---- wick pad: soaked, charred cloth roll
    x0, y0, x1, y1 = LANTERN["wick"]
    w, h = x1 - x0, y1 - y0
    y, x = grid(w, h, (False, False))
    weave = np.cos(2 * np.pi * x / 3.0) * np.cos(2 * np.pi * y / 3.0)
    ch = noise(y.shape, 9, 9, 3, 131)
    top = pc.smooth(y / h, 0.45, 0.75)                          # v: lower half of the island = side, upper half = burning top
    rgb = mix(tone(lin("#C9B48E"), 0.9 + 0.2 * weave), tone(lin("#241A14"), 1 + 0.4 * ch), np.clip(top + 0.3 * ch, 0, 1))
    q = surface(0.7 * weave + ch, rgb, 0.9 + 0 * x, (False, False))
    at.paste(q, x0 - PAD, y0 - PAD)
    hot = pc.shrink(np.clip(0.34 + 0.75 * top + 0.12 * ch, 0, 1), S)
    at.emissive[y0 - PAD:y1 + PAD, x0 - PAD:x1 + PAD] = hot[:, :, None] * (FIRE + top_glow(hot))

    # ---- iron wire
    x0, y0, x1, y1 = LANTERN["wire"]
    w, h = x1 - x0, y1 - y0
    y, x = grid(w, h, (False, False))
    k = noise(y.shape, 4, 9, 3, 141)
    q = surface(0.5 * k, mix(tone(lin("#57524E"), 1 + 0.3 * k), tone(lin("#6B4024"), 1 + 0.3 * k), pc.smooth(k, 0.1, 0.6)), 0.55 + 0.2 * k,
                (False, False), metal=0.75 - 0.6 * pc.smooth(k, 0.1, 0.6))
    at.paste(q, x0 - PAD, y0 - PAD)
    at.emissive[y0 - PAD:y1 + PAD, x0 - PAD:x1 + PAD] = q.color * FIRE * 0.5
    return at


# ---------------------------------------------------------------- marshmallow

def marshmallow():
    """Foam under starch powder: soft dents, tiny pores, clumped fine powder. Nearly white, no shine."""
    at = Atlas(lin("#F6F1E8"))
    base = lin("#F7F2E9")

    def panel(w, h, wrap, seed, end):
        y, x = grid(w, h, wrap)
        H, W = y.shape
        soft = noise(y.shape, 60, 75, 3, seed)
        skin = noise(y.shape, 15, 22, 3, seed + 1)
        f1, _, _ = pc.worley(H, W, int(h / 13), int(w / 13), seed + 2)
        pore = pc.smooth(warp(f1, 9 * noise(y.shape, 12, 12, 2, seed + 3), 9 * noise(y.shape, 12, 12, 2, seed + 4)), 0.16, 0.05)
        powder = noise(y.shape, 2.4, 2.4, 2, seed + 5, 0.8)
        lump = np.clip(noise(y.shape, 6, 6, 3, seed + 6), 0, 1)
        thickp = pc.smooth(noise(y.shape, 26, 34, 3, seed + 7), -0.35, 0.45)
        pore = pore * pc.smooth(noise(y.shape, 22, 22, 2, seed + 8), 0.15, 0.7)
        height = 6.0 * soft + 1.6 * skin - 0.8 * pore + (0.30 + 0.40 * thickp) * powder + 1.3 * thickp * lump
        if end:                                               # cut ends: wrinkles running to the middle
            a, r = np.arctan2(y - h / 2, x - w / 2), np.hypot(x - w / 2, y - h / 2) / (w / 2)
            wr = np.sin(9 * a + 2.5 * np.sin(2 * a + seed) + 3 * r) * np.exp(-((r - 0.62) / 0.24) ** 2)
            height = height + 1.5 * wr
        val = 0.985 + 0.018 * powder * (0.5 + 0.5 * thickp) + 0.014 * thickp + 0.012 * skin - 0.030 * pore
        rgb = np.clip(tone(base, val), 0, 0.94)
        return surface(height, rgb, 0.95 + 0.03 * powder - 0.05 * (1 - thickp), wrap, relief=0.65, cavity_color=0.10, cavity_gain=0.6)
    x0, y0, x1, y1 = MARSH["side"]
    p = panel(x1 - x0, y1 - y0, (False, True), 151, False)
    for name in ("color", "normal", "rough", "ao"):
        getattr(at, name)[0:y1 + PAD] = getattr(p, name)[PAD:, PAD:-PAD]
    for name, seed in (("top", 171), ("bottom", 191)):
        x0, y0, x1, y1 = MARSH[name]
        at.paste(panel(x1 - x0, y1 - y0, (False, False), seed, True), x0 - PAD, y0 - PAD)
    return at
