"""Shared helpers for the activity props: arguments, PNG files, noise, yarn canvas, packing, occlusion bake.

The functions below the line "copied" come from character-common.py and character-textures.py and are kept here
as a copy, so that changes to the character scripts do not change the props. Images are float arrays, bottom row first.
"""
import os
import struct
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.dirname(HERE)
SIZE = 512                                          # every texture
SS = 4
ID_BITS = 26
NODES = ("snowball-large", "snowman-hat", "snowman-scarf", "snowman-nose", "snowman-coal", "snowman-arm",
         "wish-lantern", "marshmallow-stick", "marshmallow")
MATERIALS = {"snowball-snow": ("color", "normal", "orm"), "props-atlas": ("color", "normal", "orm"),
             "lantern-paper": ("color", "normal", "orm", "emissive"), "marshmallow": ("color", "normal", "orm")}


def args(defaults):
    """Reads --key value pairs after "--". Keys come from `defaults`."""
    out = dict(defaults)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    i = 0
    while i < len(argv):
        key = argv[i].lstrip("-")
        if key not in out:
            raise SystemExit("unknown argument --" + key + ", known: " + ", ".join(sorted(out)))
        out[key] = type(out[key])(argv[i + 1])
        i += 2
    return out


def paths(root):
    """Output files below `root`, which has the layout of the assets-src folder."""
    root = os.path.abspath(root or ASSETS)
    return {"textures": os.path.join(root, "blender", "textures", "props-activity"),
            "blend": os.path.join(root, "blender", "props-activity.blend"),
            "glb": os.path.join(root, "export", "activity-props.glb"),
            "stats": os.path.join(root, "export", "stats-characters.json"),
            "preview": os.path.join(root, "previews", "activity-props.png")}


def texture(root, material, kind):
    return os.path.join(paths(root)["textures"], "%s-%s.png" % (material, kind))


# ---------------------------------------------------------------- copied


def to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def hex_linear(h):
    h = h.lstrip("#")
    return to_linear([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def write_png(path, img):
    """Writes an 8 bit PNG without any time stamp. img: h x w x (1, 3, 4), 0..1, bottom row first."""
    a = np.asarray(img)
    if a.ndim == 2:
        a = a[:, :, None]
    a = (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)[::-1]
    h, w, c = a.shape
    kind = {1: 0, 3: 2, 4: 6}[c]
    left = np.zeros_like(a)
    left[:, 1:] = a[:, :-1]
    up = np.zeros_like(a)
    up[1:] = a[:-1]
    options = [a, a - left, a - up]
    cost = np.stack([np.abs(o.astype(np.int8).astype(np.int32)).sum(axis=(1, 2)) for o in options])
    best = cost.argmin(axis=0)
    rows = bytearray()
    for y in range(h):
        rows.append(int(best[y]))
        rows += options[best[y]][y].tobytes()

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, kind, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b""))
    os.replace(tmp, path)


def read_png(path):
    """Reads an 8 bit PNG, returns h x w x c floats 0..1, bottom row first."""
    data = open(path, "rb").read()
    pos, idat = 8, b""
    while pos < len(data):
        n, tag = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if tag == b"IHDR":
            w, h, bits, kind = struct.unpack(">IIBB", body[:10])
            assert bits == 8, path
        elif tag == b"IDAT":
            idat += body
        pos += 12 + n
    c = {0: 1, 2: 3, 4: 2, 6: 4}[kind]
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + w * c)
    out = np.zeros((h, w * c), np.uint8)
    prev = np.zeros(w * c, np.int32)
    for y in range(h):
        f, line = raw[y, 0], raw[y, 1:].astype(np.int32)
        if f == 0:
            cur = line
        elif f == 2:
            cur = (line + prev) & 255
        elif f == 1:
            cur = np.cumsum(line.reshape(w, c), axis=0).reshape(-1) & 255
        else:
            cur = np.zeros(w * c, np.int32)
            for x in range(w * c):
                a = cur[x - c] if x >= c else 0
                b = prev[x]
                if f == 3:
                    p = (a + b) >> 1
                else:
                    d = prev[x - c] if x >= c else 0
                    pa, pb, pc = abs(b - d), abs(a - d), abs(a + b - 2 * d)
                    p = a if pa <= pb and pa <= pc else (b if pb <= pc else d)
                cur[x] = (line[x] + p) & 255
        out[y] = cur
        prev = cur
    return out.reshape(h, w, c)[::-1].astype(np.float64) / 255


def value_noise(h, w, cells_y, cells_x, seed):
    """Smooth periodic noise, about -1..1."""
    g = np.random.default_rng(seed).uniform(-1, 1, (cells_y, cells_x))
    y, x = (np.arange(h) + 0.5) / h * cells_y, (np.arange(w) + 0.5) / w * cells_x
    yi, xi = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = y - yi, x - xi

    def wts(t):
        return np.stack([(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3]) / 6

    wy, wx = wts(fy), wts(fx)
    rows = sum(g[:, (xi + k - 1) % cells_x] * wx[k] for k in range(4))
    return sum(rows[(yi + k - 1) % cells_y] * wy[k][:, None] for k in range(4)) * 1.9


def fbm(h, w, cells_y, cells_x, octaves, seed, gain=0.5):
    out, amp, tot = np.zeros((h, w)), 1.0, 0.0
    for o in range(octaves):
        cy, cx = max(1, int(round(cells_y * 2 ** o))), max(1, int(round(cells_x * 2 ** o)))
        out += amp * value_noise(h, w, cy, cx, seed + 101 * o)
        tot += amp
        amp *= gain
    return out / tot


def worley(h, w, cells_y, cells_x, seed):
    """Periodic cell noise: distance to the nearest and second nearest point (in cells) and the cell id."""
    r = np.random.default_rng(seed)
    py, px = r.uniform(0.1, 0.9, (cells_y, cells_x)), r.uniform(0.1, 0.9, (cells_y, cells_x))
    y, x = np.meshgrid((np.arange(h) + 0.5) / h * cells_y, (np.arange(w) + 0.5) / w * cells_x, indexing="ij")
    yi, xi = np.floor(y).astype(int), np.floor(x).astype(int)
    f1, f2, cell = np.full((h, w), 9.0), np.full((h, w), 9.0), np.zeros((h, w), int)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cy, cx = yi + dy, xi + dx
            iy, ix = cy % cells_y, cx % cells_x
            d = np.hypot(cy + py[iy, ix] - y, cx + px[iy, ix] - x)
            near = d < f1
            f2 = np.where(near, f1, np.minimum(f2, d))
            cell = np.where(near, iy * cells_x + ix, cell)
            f1 = np.where(near, d, f1)
    return f1, f2, cell


def blur(a, sigma):
    """Gaussian blur, edges repeated."""
    if sigma <= 0:
        return a
    r = max(1, int(np.ceil(sigma * 2.6)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r, r)
        p = np.pad(a, pad, mode="edge")
        out = np.zeros_like(a, dtype=np.float64)
        n = a.shape[axis]
        for i, kk in enumerate(k):
            out += kk * (p[i:i + n] if axis == 0 else p[:, i:i + n])
        a = out
    return a


def shrink(a, n):
    """Box average by an integer factor."""
    h, w = a.shape[0] // n, a.shape[1] // n
    return a[:h * n, :w * n].reshape((h, n, w, n) + a.shape[2:]).mean(axis=(1, 3))


def grow(rgb, known, steps):
    """Extends colours outwards from `known` texels by `steps` texels."""
    rgb, known = rgb.copy(), known.copy()
    for _ in range(steps):
        if known.all():
            break
        acc, cnt = np.zeros_like(rgb), np.zeros(known.shape)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                k = np.roll(known, (dy, dx), (0, 1))
                acc += np.roll(rgb, (dy, dx), (0, 1)) * k[:, :, None]
                cnt += k
        new = (~known) & (cnt > 0)
        rgb[new] = acc[new] / cnt[new][:, None]
        known |= new
    return rgb


def smooth(x, a, b):
    """Smoothstep from 0 at a to 1 at b (a may be larger than b)."""
    t = np.clip((np.asarray(x, dtype=np.float64) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def use_metal(scene):
    """Cycles on the Metal GPU for this process only. Returns True when a GPU is active."""
    import bpy
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        on = False
        for d in prefs.devices:
            d.use = d.type == "METAL"
            on = on or d.use
    except TypeError:
        on = False
    scene.cycles.device = "GPU" if on else "CPU"
    return on


class Panel:
    """One finished texture island. All arrays include the padding."""

    def __init__(self, color, normal, rough, ao, alpha=None, pad=0):
        self.color, self.normal, self.rough, self.ao, self.pad = color, normal, rough, ao, pad
        self.alpha = np.ones(color.shape[:2]) if alpha is None else alpha

    def tone(self, target, mask=None):
        """Scales the colour so that its mean (linear) is the target colour."""
        t = hex_linear(target) if isinstance(target, str) else np.asarray(target)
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
    gy, gx = np.gradient(blur(fine, 0.6) * ss)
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
        cover = shrink(w, ss)
        nrm = shrink(nrm * w, ss) / np.maximum(cover, 1e-4)
        nrm[cover[:, :, 0] < 1e-3] = (0, 0, 1)
        rgb = np.where(cover > 1e-3, shrink(rgb * w, ss) / np.maximum(cover, 1e-4), 0)
        rgb = grow(rgb, cover[:, :, 0] > 0.02, 14)
        acov = cover[:, :, 0]
    else:
        nrm, rgb, acov = shrink(nrm, ss), shrink(rgb, ss), None
    spread = np.linalg.norm(nrm, axis=2)
    nrm = nrm / np.maximum(spread, 1e-4)[:, :, None]

    low = shrink(height, 2)
    ao = np.ones_like(low)
    for sig, gain in ((1.2, 0.30), (2.6, 0.22), (5.5, 0.12)):
        ao *= 1 - np.clip((blur(low, sig * ss / 2) - low) * gain * ao_depth, 0, 0.62)
    ao = shrink(ao, ss // 2)
    rgb = rgb * (1 - cavity * (1 - ao))[:, :, None]
    ro = rough + rough_var * (1 - ao) + 0.04 * (1 - np.clip(spread, 0, 1))
    if loose is not None:
        _, lrgb, lhit = loose.result()
        c = shrink(lhit[:, :, None].astype(np.float64), ss)
        lc = shrink(lrgb * lhit[:, :, None], ss) / np.maximum(c, 1e-4)
        k = np.clip(c * loose_mix, 0, 0.8)
        rgb = rgb * (1 - k) + lc * k
        ao = ao * (1 - k[:, :, 0]) + k[:, :, 0]
    return Panel(rgb, nrm, np.clip(ro, 0, 1), np.clip(ao, 0, 1), acov, cv.pad)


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
    table = {k: hex_linear(v) if isinstance(v, str) else np.asarray(v) for k, v in colors.items()}
    idx = pick(c, r) if pick else np.zeros(len(c), int)
    base = np.zeros((len(c), 3))
    for k, v in table.items():
        base[idx == k] = v
    tone = 1 + jitter * j[0] + 0.5 * jitter * j[1]
    return base * tone[:, None] * (1 + np.stack([0.02 * j[2], 0 * j[2], -0.02 * j[2]], 1))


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
    base = hex_linear(color)
    t = np.linspace(-pad, h + pad, n)[None, :]
    rng = np.random.default_rng(seed)
    for i in range(-1, 2):
        x = np.full_like(t, w / 2 + i * w * 0.55)
        yarn(cv, x, t, np.zeros_like(t) - abs(i) * 2, r, base[None, :] * rng.uniform(0.9, 1.1), 3, h / (w * 1.5), phase=i * 1.0)
    fz = Canvas(w, h, pad)
    fuzz(fz, rng, int(h * 1.2), w, h, w * 0.8, r * 1.2, base * 1.6, pad=pad)
    return finish(cv, loose=fz, relief=0.8)


def _surface(height, rgb, rough, ao, pad, relief=1.0):
    gy, gx = np.gradient(height)
    gx, gy = gx * relief, gy * relief
    nz = 1 / np.sqrt(1 + gx * gx + gy * gy)
    return Panel(rgb, np.stack([-gx * nz, -gy * nz, nz], 2), np.clip(rough, 0, 1), np.clip(ao, 0, 1), None, pad)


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
