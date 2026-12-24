"""Shapes of the nine activity props. Blender axes, metres, every prop around its own origin.

    mesh = importlib.import_module("props-mesh")
    shapes = mesh.all_shapes()           # name -> Shape
    obj = mesh.to_object(shape, material, rects)

A face keeps its texture island and its corners in texels of that island. `rep` numbers the copies that share an
island: occlusion is baked once per copy and averaged. rep = -1 means that the face only casts occlusion.
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
pc = importlib.import_module("props-common")
tex = importlib.import_module("props-textures")

TAU = 2 * np.pi
SCARF_INNER = 0.21                                  # radius of the free opening
LANTERN_RIM = 0.21                                  # outer radius of the bamboo hoop
# snowman: height of the ball centres above the ground, diameters as in the brief
BALLS = ((0.47, 1.0), (1.21, 0.72), (1.76, 0.50))
SCARF_Z = 1.480


class Shape:
    def __init__(self, name, material, islands=None, sharp=None, double=False):
        self.name, self.material, self.sharp, self.double = name, material, sharp, double
        self.islands = islands or {}                # name -> (x, y) of texel 0, 0; atlas islands are added later
        self.v, self.f = [], []

    def points(self, p):
        p = np.asarray(p, dtype=np.float64)
        first = len(self.v)
        self.v += [tuple(q) for q in p.reshape(-1, 3)]
        return np.arange(first, len(self.v)).reshape(p.shape[:-1])

    def face(self, idx, uv, island, rep=0):
        self.f.append(([int(i) for i in idx], [(float(a), float(b)) for a, b in uv], island, rep))

    def strip(self, idx, u, v, island, rep=0, closed=True, flip=False):
        """Quads between rows of points. idx: rows x columns, rows go up and columns go right seen from outside.

        u: columns + 1 values (or rows x columns + 1), v: rows values (or rows x columns + 1).
        rep: number or list per column.
        """
        rows, cols = idx.shape
        n = cols if closed else cols - 1
        u, v = np.asarray(u, float), np.asarray(v, float)
        u = np.broadcast_to(u if u.ndim == 2 else u[None, :], (rows, n + 1))
        v = np.broadcast_to(v if v.ndim == 2 else v[:, None], (rows, n + 1))
        for r in range(rows - 1):
            for c in range(n):
                d = (c + 1) % cols
                q = [idx[r, c], idx[r, d], idx[r + 1, d], idx[r + 1, c]]
                t = [(u[r, c], v[r, c]), (u[r, c + 1], v[r, c + 1]), (u[r + 1, c + 1], v[r + 1, c + 1]), (u[r + 1, c], v[r + 1, c])]
                if flip:
                    q, t = q[::-1], t[::-1]
                self.face(q, t, island, rep if np.isscalar(rep) else rep[c])

    def fan(self, ring, tip, uv_ring, uv_tip, island, rep=0, flip=False):
        """Triangles from a closed ring to one point. uv_ring: columns + 1 pairs, uv_tip: one pair or one per column."""
        t = self.points([tip])[0] if np.ndim(tip) else tip
        n = len(ring)
        for c in range(n):
            q = [ring[c], ring[(c + 1) % n], t]
            w = [uv_ring[c], uv_ring[c + 1], uv_tip[c] if np.ndim(uv_tip) == 2 else uv_tip]
            if flip:
                q, w = q[::-1], w[::-1]
            self.face(q, w, island, rep if np.isscalar(rep) else rep[c])

    def tris(self):
        return sum(len(f[0]) - 2 for f in self.f)


def wrap_strip(s, idx, per, width, v, island, rep=None, flip=False):
    """strip() for islands that repeat every `per` columns inside an atlas, where u may not leave 0..width."""
    rows, cols = idx.shape
    v = np.asarray(v, float)
    v = np.broadcast_to(v if v.ndim == 2 else v[:, None], (rows, cols + 1))
    for r in range(rows - 1):
        for c in range(cols):
            d = (c + 1) % cols
            u0, u1 = (c % per) / per * width, (c % per + 1) / per * width
            q = [idx[r, c], idx[r, d], idx[r + 1, d], idx[r + 1, c]]
            t = [(u0, v[r, c]), (u1, v[r, c + 1]), (u1, v[r + 1, c + 1]), (u0, v[r + 1, c])]
            if flip:
                q, t = q[::-1], t[::-1]
            s.face(q, t, island, c // per if rep is None else rep)


def fit(s, x=None, y=None, z=None):
    """Scales axis by axis so that the bounding box is exactly the given (min, max)."""
    p = np.array(s.v)
    for k, want in enumerate((x, y, z)):
        if want:
            lo, hi = p[:, k].min(), p[:, k].max()
            p[:, k] = want[0] + (p[:, k] - lo) / (hi - lo) * (want[1] - want[0])
    s.v = [tuple(q) for q in p]


def frames(path):
    """Tangent, side and up vectors along a poly-line without twist."""
    path = np.asarray(path, float)
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    up = np.array([0, 0, 1.0]) if abs(t[0, 2]) < 0.8 else np.array([0, -1.0, 0])
    A, B = [], []
    for k in t:
        up = up - k * (up @ k)
        up /= np.linalg.norm(up)
        A.append(np.cross(k, up))
        B.append(up)
    return t, np.array(A), np.array(B)


def tube(path, radius, sides, phase=0.0, lumps=None):
    """Rings along a path: rows x sides points, counter-clockwise seen against the path direction."""
    t, a, b = frames(path)
    ang = np.arange(sides) / sides * TAU + phase
    r = np.asarray(radius, float)[:, None] * (1 if lumps is None else lumps)
    p = np.asarray(path, float)[:, None, :]
    return p + (r * np.cos(ang))[:, :, None] * a[:, None, :] + (r * np.sin(ang))[:, :, None] * b[:, None, :]


# ---------------------------------------------------------------- snowball

def snowball():
    """Cube sphere, 8 x 8 per face. Each face shows the square (0,0) (2,1) (1,3) (-1,2) of the snow lattice."""
    n = 8
    s = Shape("snowball-large", "snowball-snow", {"snow": (0, 0)})
    rng = np.random.default_rng(201)
    dirs = rng.normal(size=(40, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    size, amp = rng.uniform(0.24, 0.60, 40), rng.uniform(-0.015, 0.018, 40)
    flat = rng.normal(size=(9, 3))
    flat /= np.linalg.norm(flat, axis=1, keepdims=True)

    def radius(d):
        r = 0.5
        for k in range(40):                                   # patches that were pressed on or broken off
            r += amp[k] * pc.smooth(np.arccos(np.clip(d @ dirs[k], -1, 1)), size[k], size[k] * 0.55)
        r += 0.006 * np.sin(5 * d[0] + 1.0) * np.sin(6 * d[1] + 2.0) * np.sin(5 * d[2])
        for f in flat:                                        # sides that lay on the ground
            r = min(r, 0.488 / max(d @ f, 0.2) + 0.002) if d @ f > 0.95 else r
        return float(np.clip(r, 0.480, 0.511))
    a = np.tan((np.arange(n + 1) / n - 0.5) * np.pi / 2)
    known = {}
    axes = [((1, 0, 0), (0, 1, 0)), ((-1, 0, 0), (0, -1, 0)), ((0, 1, 0), (-1, 0, 0)), ((0, -1, 0), (1, 0, 0)),
            ((0, 0, 1), (1, 0, 0)), ((0, 0, -1), (0, 1, 0))]
    w = pc.SIZE
    for out, right in axes:
        out, right = np.array(out, float), np.array(right, float)
        up = np.cross(out, right)
        idx = np.zeros((n + 1, n + 1), int)
        for j in range(n + 1):
            for i in range(n + 1):
                d = out + right * a[i] + up * a[j]
                d /= np.linalg.norm(d)
                key = tuple(np.round(d, 6) + 0.0)
                if key not in known:
                    known[key] = int(s.points([d * radius(d)])[0])
                idx[j, i] = known[key]
        t = np.arange(n + 1) / n
        u = 2 * t[None, :] - 1 * t[:, None]
        v = 1 * t[None, :] + 2 * t[:, None]
        s.strip(idx, u * w, v * w, "snow", closed=False)
    fit(s, (-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5))
    return s


# ---------------------------------------------------------------- hat

def hat():
    s = Shape("snowman-hat", "props-atlas", sharp=62)
    n, per = 24, 6
    a = np.arange(n) / n * TAU                                # 0 = front (-Y), counter-clockwise from above
    dx, dy = np.sin(a), -np.cos(a)
    d = tex.ISLANDS
    W = d["brim-top"][0]
    wob = 0.004 * np.sin(3 * a + 0.8) + 0.003 * np.sin(5 * a + 2.0)

    def ring(rx, ry, z, ox=0.0, oy=0.0):
        return np.stack([rx * dx + ox, ry * dy + oy, np.broadcast_to(z, a.shape)], 1)

    def brim(q):                                              # q: 0 at the crown, 1 at the edge
        return 0.012 + q ** 2 * (0.036 * dx ** 2 - 0.012 * np.clip(-dy, 0, 1) ** 2 + 0.004 * np.clip(dy, 0, 1)) + q * wob
    cx, cy = 0.147, 0.158                                     # crown at the brim
    R = 0.25
    under_in = s.points(ring(cx, cy, brim(0) - 0.004))
    under_out = s.points(ring(R - 0.003, R - 0.003, brim(1.0) - 0.0055))
    edge = s.points(ring(R, R, brim(1.0) + 0.001))
    top_mid = s.points(ring((cx + R) / 2 + 0.004, (cy + R) / 2 + 0.004, brim(0.52) + 0.004))
    top_in = s.points(ring(cx + 0.001, cy + 0.001, brim(0) + 0.004))
    # under side, edge, upper side
    wrap_strip(s, np.stack([under_in, under_out]), per, W, [0, d["brim-under"][1] - 6], "brim-under", flip=False)
    wrap_strip(s, np.stack([under_out, edge]), per, W, [d["brim-under"][1] - 6, d["brim-under"][1]], "brim-under")
    wrap_strip(s, np.stack([edge, top_mid, top_in]), per, W, [0, 40, d["brim-top"][1]], "brim-top")
    # crown: leaning a little, pinched at the front, dented along the middle
    pinch = np.exp(-((np.abs(np.mod(a + np.pi, TAU) - np.pi) - 0.62) / 0.36) ** 2)
    lean = 0.010

    def crown(q, rx, ry, z, p=0.0):
        k = 1 - p * pinch
        return np.stack([rx * k * dx + lean * q, ry * k * dy, np.broadcast_to(z, a.shape)], 1)
    b0 = s.points(crown(0.0, cx + 0.005, cy + 0.005, brim(0) + 0.0035))
    b1 = s.points(crown(0.25, cx + 0.002, cy + 0.002, 0.056 + 0.002 * np.sin(a + 1)))
    w0 = s.points(crown(0.25, cx - 0.004, cy - 0.004, 0.0565 + 0.002 * np.sin(a + 1)))
    high = 0.200 + 0.010 * np.clip(-dy, 0, 1) + 0.004 * np.sin(2 * a + 0.5)
    w1 = s.points(crown(0.8, 0.129, 0.143, high - 0.030, 0.13))
    w2 = s.points(crown(1.0, 0.110, 0.124, high, 0.10))
    dent_z = high - 0.018 - 0.016 * np.abs(dy)
    w3 = s.points(crown(1.0, 0.058, 0.082, dent_z, 0.05))
    wrap_strip(s, np.stack([b0, b1]), per, W, [0, d["ribbon"][1]], "ribbon")
    wrap_strip(s, np.stack([b1, w0]), per, W, [d["ribbon"][1] - 2, d["ribbon"][1]], "ribbon")
    wrap_strip(s, np.stack([w0, w1]), per, W, [0, d["crown-wall"][1]], "crown-wall")
    # crown top from above, 1 texel = 2.3 mm
    P = np.array(s.v)
    c = np.array([lean, 0.0])
    ow, oh = d["crown-top"]
    scale = ow / 0.300

    def flat(i):                                              # direction from the middle, seen from above
        q = P[i, :2] - c
        return q / np.linalg.norm(q, axis=1, keepdims=True)
    lay = {0: 0.146, 1: 0.112, 2: 0.060}                      # arc lengths, so that the steep shoulder is not stretched
    uv = {k: flat(i) * lay[k] * np.array([0.95, 1.0]) * scale + ow / 2 for k, i in enumerate((w1, w2, w3))}
    for k, (lo, hi) in enumerate(((w1, w2), (w2, w3))):
        for j in range(n):
            m = (j + 1) % n
            s.face([lo[j], lo[m], hi[m], hi[j]], [uv[k][j], uv[k][m], uv[k + 1][m], uv[k + 1][j]], "crown-top")
    s.fan(w3, (lean, 0.004, 0.158), [uv[2][j % n] for j in range(n + 1)], (ow / 2, oh / 2), "crown-top")
    # dark inside
    iw, ih = d["lining"]
    ringuv = [(iw / 2 + iw * 0.48 * np.sin(t), ih / 2 + ih * 0.48 * np.cos(t)) for t in np.arange(n + 1) / n * TAU]
    s.fan(under_in, (0, 0, 0.145), ringuv, (iw / 2, ih / 2), "lining", flip=True)
    # flat bow of the band on the left side (+X)
    bw, bh, z0 = 0.034, 0.0155, 0.036
    rad = np.array([1.0, 0, 0])
    base = np.array([cx + 0.0025, 0.0, z0])
    front = s.points([base + rad * 0.009 + np.array([0, y, z]) for y, z in ((-bw, -bh * 1.1), (bw, -bh * 0.9), (bw * 0.94, bh), (-bw * 0.97, bh * 0.92))])
    back = s.points([base - rad * 0.004 + np.array([0, y, z]) for y, z in ((-bw * 1.03, -bh * 1.15), (bw * 1.03, -bh), (bw, bh * 1.08), (-bw, bh))])
    s.face(front, [(20, 3), (76, 3), (76, 29), (20, 29)], "ribbon", -1)
    for j in range(4):
        m = (j + 1) % 4
        s.face([back[j], back[m], front[m], front[j]], [(20, 2), (76, 2), (76, 6), (20, 6)], "ribbon", -1)
    fit(s, (-R, R), (-R, R))
    z = np.array(s.v)[:, 2].min()
    s.v = [(x, y, q - z) for x, y, q in s.v]
    return s


# ---------------------------------------------------------------- scarf

def scarf():
    """Two overlapping turns modelled as one closed section with a wandering groove, a knot, a tail with fringe."""
    s = Shape("snowman-scarf", "props-atlas", sharp="island")
    kw, kh = tex.ISLANDS["knit"]
    n, per = 30, 5
    a = np.arange(n) / n * TAU
    knot = 0.30                                               # angle of the knot, towards +X
    near = np.exp(-((np.mod(a - knot + np.pi, TAU) - np.pi) / 0.42) ** 2)
    H = 0.128 * (1 - 0.22 * near)
    lift = 0.006 * np.sin(2 * a + 0.4) + 0.004 * np.sin(5 * a)
    g = 0.50 + 0.17 * np.sin(a + 2.2) + 0.05 * np.sin(3 * a)  # height of the groove, 0..1
    thick = 0.056 * (1 + 0.08 * np.sin(3 * a + 1) + 0.05 * np.sin(7 * a)) * (1 - 0.10 * near)
    low, upp = 1 + 0.18 * np.sin(a + 0.5), 1 - 0.18 * np.sin(a + 0.5)
    inner = SCARF_INNER / np.cos(np.pi / n) - SCARF_INNER + 0 * a      # the flat sides touch the opening
    sect = [(inner, 0.04 + 0 * a), (thick * 0.90 * low, g * 0.22), (thick * 1.00 * low, g * 0.66), (thick * 0.60, g),
            (thick * 0.96 * upp, g + (1 - g) * 0.36), (thick * 0.84 * upp, g + (1 - g) * 0.80), (inner, 0.985 + 0 * a)]
    P = []
    for o, q in sect:
        r = SCARF_INNER + o
        P.append(np.stack([r * np.sin(a), -r * np.cos(a), q * H + lift + 0.006 * near], 1))
    P = np.array(P)
    idx = s.points(P)
    step = np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1)
    u = np.concatenate([[0], np.cumsum(step)])
    u = u / u[-1] * kw                                        # across the band
    for r in range(len(sect) - 1):
        for c in range(n):
            d = (c + 1) % n
            v0, v1 = (c % per) / per * kh, (c % per + 1) / per * kh
            s.face([idx[r, c], idx[r, d], idx[r + 1, d], idx[r + 1, c]], [(u[r], v0), (u[r], v1), (u[r + 1], v1), (u[r + 1], v0)], "knit", c // per)
    for c in range(n):                                        # inside, mostly hidden
        d = (c + 1) % n
        v0, v1 = (c % per) / per * kh, (c % per + 1) / per * kh
        s.face([idx[-1, c], idx[-1, d], idx[0, d], idx[0, c]], [(kw, v0), (kw, v1), (0, v1), (0, v0)], "knit", -1)

    # knot
    kc = np.array([np.sin(knot), -np.cos(knot), 0]) * (SCARF_INNER + 0.049) + np.array([0, 0, 0.052])
    out, side = np.array([np.sin(knot), -np.cos(knot), 0]), np.array([np.cos(knot), np.sin(knot), 0])
    up = np.array([0, 0, 1.0])
    m, rows = 10, 5
    b = np.arange(m) / m * TAU
    K = []
    for q in np.linspace(-0.93, 0.93, rows):
        r = (1 - abs(q) ** 2.4) ** 0.5
        rx, ry = 0.050 * r * (1 + 0.12 * q), 0.038 * r * (1 - 0.14 * np.exp(-((q - 0.45 * np.sin(b)) / 0.30) ** 2))
        K.append(kc + (rx * np.sin(b))[:, None] * side + (ry * np.cos(b))[:, None] * out
                 + (q * 0.050 + 0.010 * np.sin(b))[:, None] * up)
    K = np.array(K)
    k = s.points(K)
    vv = np.abs(np.mod(np.arange(m + 1) + m / 2, m) - m / 2) / m * kh * 0.9
    uu = np.linspace(0.12, 0.70, rows) * kw
    for r in range(rows - 1):
        for c in range(m):
            if abs(c - (m - 1) / 2) < 1.6:                    # rear side lies in the scarf
                continue
            d = (c + 1) % m
            s.face([k[r, c], k[r, d], k[r + 1, d], k[r + 1, c]], [(uu[r], vv[c]), (uu[r], vv[c + 1]), (uu[r + 1], vv[c + 1]), (uu[r + 1], vv[c])], "knit", -1)
    s.face(list(k[-1]), [(kw * (0.5 + 0.2 * np.sin(t)), kh * (0.5 + 0.12 * np.cos(t))) for t in b], "knit", -1)

    # tail: follows the ball below, which has its centre at (0, 0, zb) and the radius rb
    zb, rb = BALLS[1][0] - SCARF_Z, BALLS[1][1] / 2
    rows = 8
    z = np.array([0.050, 0.000, -0.045, -0.095, -0.150, -0.205, -0.260, -0.315])
    t = np.linspace(0, 1, rows)
    x = np.interp(t, [0, 0.3, 1], [kc[0] + 0.002, kc[0] + 0.012, kc[0] + 0.030])
    reach = np.sqrt(np.maximum(rb ** 2 - (np.maximum(z, zb) - zb) ** 2 - x ** 2, 0.01))
    y = -np.maximum(reach + 0.017, [0.262, 0.275, 0.285, 0.30, 0.32, 0.34, 0.35, 0.35])
    C = np.stack([x, y, z], 1)
    wid = np.interp(t, [0, 0.15, 0.4, 1], [0.030, 0.038, 0.052, 0.061])
    tan = np.gradient(C, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    slope = x / np.maximum(reach, 0.1)                        # turns with the ball
    sd = np.stack([np.ones(rows), slope, 0 * t], 1)
    sd -= tan * (sd * tan).sum(1, keepdims=True)
    sd /= np.linalg.norm(sd, axis=1, keepdims=True)
    of = np.cross(sd, tan)
    of = np.where(of[:, 1:2] > 0, -of, of)
    kf, kb = np.array([-1.0, -0.50, 0.05, 0.55, 1.0]), np.array([0.6, -0.6])
    T = []
    for i in range(rows):
        ga = 1 - pc.smooth(t[i], 0.05, 0.7)
        th = 0.0125 * (1 + 0.7 * ga)
        ff = th * np.array([0.0, 1.0, 1.05, 1.0, 0.0]) + (0.007 * ga + 0.0035) * np.cos(np.pi * 2.0 * kf + 0.5 + 1.2 * t[i]) * np.array([0.3, 1, 1, 1, 0.3])
        T.append(np.concatenate([C[i] + sd[i] * (kf * wid[i])[:, None] + of[i] * ff[:, None],
                                 C[i] + sd[i] * (kb * wid[i])[:, None] - of[i] * th * 0.8]))
    T = np.array(T)
    ti = s.points(T)
    m = T.shape[1]
    U = np.concatenate([(kf + 1) / 2, [0.80, 0.20, 0.0]]) * kw
    dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    V = kh * (1 - dist / dist[-1])
    for r in range(rows - 1):
        for c in range(m):
            d = (c + 1) % m
            s.face([ti[r + 1, c], ti[r + 1, d], ti[r, d], ti[r, c]], [(U[c], V[r + 1]), (U[c + 1], V[r + 1]), (U[c + 1], V[r]), (U[c], V[r])], "knit", -1)
    e = ti[-1]
    s.face(list(e)[::-1], [(U[c], 6.0 if c < 5 else 1.0) for c in range(m)][::-1], "knit", -1)
    # fringe
    fw, fh = tex.ISLANDS["fringe"]
    rng = np.random.default_rng(211)
    count = 7
    for j in range(count):
        k = -0.86 + 1.72 * j / (count - 1)
        root = C[-1] + sd[-1] * k * wid[-1] - tan[-1] * 0.008
        r = wid[-1] / count * 0.92
        ln = 0.066 * rng.uniform(0.9, 1.1)
        sway = sd[-1] * (0.010 * k + rng.uniform(-0.006, 0.006)) + of[-1] * rng.uniform(-0.002, 0.004)
        ph = np.pi / 4 + rng.uniform(-0.25, 0.25)
        rings = []
        for q, rr in ((0.0, 1.00), (1.0, 1.30)):
            c0 = root + tan[-1] * ln * q + sway * q ** 1.5
            ang = np.arange(4) / 4 * TAU + ph
            rings.append(c0 + (np.cos(ang) * r * rr)[:, None] * sd[-1] + (np.sin(ang) * r * rr * 0.62)[:, None] * of[-1])
        ri = s.points(np.array(rings))
        for c in range(4):
            d = (c + 1) % 4
            u0, u1 = (0, fw) if c % 2 == 0 else (fw, 0)
            q = [ri[0, c], ri[1, c], ri[1, d], ri[0, d]]
            w = [(u0, fh), (u0, 0), (u1, 0), (u1, fh)]
            s.face(q, w, "fringe", j if c == 0 else -1)
        s.face(list(ri[1])[::-1], [(2, 1), (fw - 2, 1), (fw - 2, 4), (2, 4)], "fringe", -1)
    return orient(s)


def orient(s):
    """Turns faces of closed parts outwards: Blender does it on the merged mesh."""
    s.recalc = True
    return s


# ---------------------------------------------------------------- carrot

def nose():
    s = Shape("snowman-nose", "props-atlas", sharp="island")
    n = 8
    iw, ih = tex.ISLANDS["carrot"]
    q = np.array([0.0, 0.035, 0.20, 0.42, 0.65, 0.86])        # along the length
    r = np.array([0.0200, 0.0272, 0.0262, 0.0205, 0.0138, 0.0070])
    a = np.arange(n) / n * TAU
    # seen from the tip the ring runs clockwise: +X, +Z
    bend = lambda t: np.array([0.012 * t ** 2, -0.22 * t, -0.016 * np.sin(np.pi * t) * 0.7 + 0.010 * t ** 2])
    P = []
    for i, t in enumerate(q):
        rr = r[i] * (1 + 0.05 * np.sin(2 * a + 1.3 * i) + 0.03 * np.sin(3 * a + 2.1 * i))
        c = bend(t)
        P.append(np.stack([c[0] + rr * np.sin(a), np.full(n, c[1]), c[2] + rr * np.cos(a)], 1))
    idx = s.points(np.array(P))
    u = np.arange(n + 1) / n * iw
    s.strip(idx, u, q * ih, "carrot")
    s.fan(idx[-1], bend(1.0), [(k, q[-1] * ih) for k in u], [(k + iw / n / 2, ih) for k in u[:-1]], "carrot")
    ew, eh = tex.ISLANDS["carrot-end"]
    ring = [(ew / 2 - ew * 0.46 * np.sin(k), eh / 2 + eh * 0.46 * np.cos(k)) for k in np.arange(n + 1) / n * TAU]
    s.face(list(idx[0])[::-1], ring[:-1][::-1], "carrot-end")
    fit(s, y=(-0.22, 0.0))
    return orient(s)


# ---------------------------------------------------------------- coal

def coal():
    """A lump cut by planes. Every facet lies on its own cell of the coal island."""
    import bmesh
    from mathutils import Vector
    s = Shape("snowman-coal", "props-atlas", sharp=1)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=0.09)
    rng = np.random.default_rng(222)
    planes = [((0, 0, -1), 0.0)]
    for z, count, off, d in ((0.05, 5, 0.2, 0.0275), (0.50, 6, 0.8, 0.0300), (1.5, 4, 1.0, 0.0290), (5.0, 1, 0.4, 0.0262)):
        for k in range(count):
            t = (k + off) / count * TAU + rng.uniform(-0.42, 0.42)
            v = np.array([np.cos(t), np.sin(t), z * rng.uniform(0.7, 1.3)])
            planes.append((v / np.linalg.norm(v), d * rng.uniform(0.84, 1.10)))
    for nrm, d in planes:
        nrm = Vector(nrm)
        r = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=nrm * d, plane_no=nrm, clear_outer=True, dist=1e-6)
        cut = [e for e in r["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
        if cut:
            bmesh.ops.edgeloop_fill(bm, edges=cut)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=0.0022)
    bmesh.ops.dissolve_limit(bm, angle_limit=0.02, verts=bm.verts[:], edges=bm.edges[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.verts.ensure_lookup_table()
    p = np.array([v.co[:] for v in bm.verts])
    lo, hi = p.min(0), p.max(0)
    p = (p - (lo + hi) / 2) * np.array([0.06 / (hi - lo)[0], 0.057 / (hi - lo)[1], 0.036 / (hi - lo)[2]])
    p[:, 2] -= p[:, 2].min()
    s.points(p)
    cell = tex.ISLANDS["coal"][0] / tex.COAL_CELLS
    faces = sorted(bm.faces, key=lambda f: (round(f.calc_center_median().z, 5), round(np.arctan2(*f.calc_center_median().yx), 5)))
    used = 0
    for f in faces:
        i = [v.index for v in f.verts]
        q = p[i]
        nrm = np.zeros(3)
        for k in range(len(q)):                               # Newell
            nrm += np.cross(q[k], q[(k + 1) % len(q)])
        nrm /= np.linalg.norm(nrm)
        side = np.cross([0, 0, 1.0] if abs(nrm[2]) < 0.9 else [0, 1.0, 0], nrm)
        side /= np.linalg.norm(side)
        up = np.cross(nrm, side)
        uv = np.stack([q @ side, q @ up], 1)
        uv = (uv - (uv.min(0) + uv.max(0)) / 2)
        uv = uv * min(cell * 0.86 / np.ptp(uv, axis=0).max(), 1200) + cell / 2
        c = used % 16
        used += 1
        s.face(i, uv + np.array([c % 4, c // 4]) * cell, "coal", 0 if used <= 16 else 1)
    bm.free()
    return s


# ---------------------------------------------------------------- wood

def _branch(s, path, radius, sides, v0, scale, phase, rep, tip=True, lumps=None, shift=0.0):
    """Bark tube. The bark island repeats along the path, so rings are doubled where it starts again."""
    bw, bh = tex.ISLANDS["bark"]
    path = np.asarray(path, float)
    P = tube(path, radius, sides, phase, lumps)
    if tip:
        P = P[:-1]
    idx = s.points(P)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]) * scale + v0
    u = (np.arange(sides + 1) / sides + shift) * bw
    u = u - np.floor(u[0] / bw) * bw
    n = len(path) - 1
    for r in range(n):
        base = np.floor(d[r] / bh + 1e-6) * bh
        lo, hi = d[r] - base, d[r + 1] - base
        if hi > bh + 3:                                       # the piece would leave the island: slide it back
            lo, hi = lo - (hi - bh - 3), bh + 3
        for c in range(sides):
            k = (c + 1) % sides
            u0, u1 = c / sides * bw, (c + 1) / sides * bw
            if r == n - 1 and tip:
                if c == 0:
                    end = s.points([path[-1]])[0]
                s.face([idx[r, c], idx[r, k], end], [(u0, lo), (u1, lo), ((u0 + u1) / 2, hi)], "bark", rep)
            else:
                s.face([idx[r, c], idx[r, k], idx[r + 1, k], idx[r + 1, c]], [(u0, lo), (u1, lo), (u1, hi), (u0, hi)], "bark", rep)
    return idx


def arm():
    s = Shape("snowman-arm", "props-atlas", sharp="island")
    m = 0.70
    main = np.array([[0, 0, 0], [0.085, 0.004, 0.010], [0.175, 0.012, 0.012], [0.200, 0.013, 0.018], [0.300, 0.004, 0.052], [0.385, -0.010, 0.066],
                     [0.412, -0.012, 0.075], [0.500, 0.002, 0.125], [0.600, 0.016, 0.150], [m, 0.012, 0.196]])
    rad = np.array([0.0165, 0.0150, 0.0152, 0.0172, 0.0128, 0.0126, 0.0146, 0.0100, 0.0078, 0.0040])
    rng = np.random.default_rng(233)
    lumps = 1 + rng.uniform(-0.09, 0.09, (len(main), 6))
    idx = _branch(s, main, rad, 6, 0, 540, 0.3, 0, tip=True, lumps=lumps)
    cw, ch = tex.ISLANDS["cut-wood"]
    s.face(list(idx[0])[::-1], [(cw * (0.5 + 0.44 * np.cos(t)), ch * (0.5 + 0.44 * np.sin(t))) for t in np.arange(6) / 6 * TAU][::-1], "cut-wood")

    def twig(path, r, sides, v0, rep):
        _branch(s, path, r, sides, v0, 540, 0.2, rep)
    twig([[0.196, 0.010, 0.018], [0.232, -0.030, 0.082], [0.290, -0.050, 0.140], [0.318, -0.078, 0.215]], [0.0118, 0.0092, 0.0074, 0.003], 5, 40, 1)
    twig([[0.408, -0.012, 0.072], [0.432, 0.034, 0.118], [0.486, 0.056, 0.176], [0.500, 0.078, 0.262]], [0.0108, 0.0086, 0.0068, 0.003], 5, 90, 2)
    twig([[0.505, 0.002, 0.126], [0.570, -0.030, 0.128], [0.655, -0.052, 0.150]], [0.0084, 0.0064, 0.003], 4, 130, 3)
    twig([[0.288, -0.049, 0.138], [0.345, -0.046, 0.176], [0.392, -0.066, 0.196]], [0.0068, 0.0056, 0.0028], 4, 10, 4)
    p = np.array(s.v)                                         # end exactly at x = 0.7; the start stays at the origin
    p[:6, 0] = 0.0
    p[:, 0] *= m / p[:, 0].max()
    s.v = [tuple(q) for q in p]
    return orient(s)


def stick():
    s = Shape("marshmallow-stick", "props-atlas", sharp="island")
    iw, ih = tex.ISLANDS["stick"]
    L = 0.90
    q = np.array([0.0, 0.012, 0.16, 0.345, 0.375, 0.56, 0.72, 0.822, 0.862])
    z = q * L / 0.9
    x = np.array([0, 0, 0.0035, 0.0050, 0.0036, -0.0030, -0.0020, 0, 0])
    y = np.array([0, 0, -0.0020, 0.0025, 0.0042, 0.0030, 0.0005, 0, 0])
    r = np.array([0.0070, 0.0084, 0.0082, 0.0080, 0.0088, 0.0072, 0.0066, 0.0061, 0.0036])
    n = 6
    a = np.arange(n) / n * TAU
    rng = np.random.default_rng(244)
    P = np.stack([np.stack([x[i] + r[i] * (1 + rng.uniform(-0.05, 0.05, n)) * np.cos(a), y[i] + r[i] * np.sin(a), np.full(n, z[i])], 1) for i in range(len(q))])
    idx = s.points(P)
    u = np.arange(n + 1) / n * iw
    s.strip(idx, u, z / L * ih, "stick")
    s.fan(idx[-1], (0, 0, L), [(k, z[-1] / L * ih) for k in u], [(k + iw / n / 2, ih) for k in u[:-1]], "stick")
    cw, ch = tex.ISLANDS["cut-wood"]
    s.face(list(idx[0])[::-1], [(cw * (0.5 + 0.46 * np.cos(t)), ch * (0.5 + 0.46 * np.sin(t))) for t in a][::-1], "cut-wood")
    return orient(s)


# ---------------------------------------------------------------- lantern

LANTERN_Z = np.array([0.012, 0.200, 0.440, 0.575, 0.670, 0.727, 0.75])
LANTERN_R = np.array([0.2065, 0.2185, 0.2280, 0.2215, 0.1820, 0.1070, 0.0])


def lantern_profile():
    """Arc length 0..1, radius, height of the paper: smooth samples for the glow."""
    d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(LANTERN_R), np.diff(LANTERN_Z)))])
    return d / d[-1], LANTERN_R, LANTERN_Z


def lantern():
    s = Shape("wish-lantern", "lantern-paper", {"all": (0, 0)}, sharp=70, double=True)
    n, w = 24, pc.SIZE
    a = (np.arange(n) + 0.0) / n * TAU
    dx, dy = np.sin(a), -np.cos(a)
    arc, R, Z = lantern_profile()
    x0, y0, x1, y1 = tex.LANTERN["paper"]
    v = y0 + arc * (y1 - y0)
    rng = np.random.default_rng(255)
    P = []
    # u = 128 and 384 are the glued seams: columns 3, 9, 15, 21
    gore = np.cos(4 * (a - a[3]))
    for i in range(len(Z) - 1):
        k = np.sin(np.pi * min(1, i / 4))
        r = np.minimum(R[i] - 0.0032 * k * gore + rng.uniform(-0.0022, 0.0022, n) * (i not in (0, 2)), 0.230)
        z = Z[i] + rng.uniform(-0.004, 0.004, n) * (i > 0)
        P.append(np.stack([r * dx, r * dy, z], 1))
    idx = s.points(np.array(P))
    u = np.arange(n + 1) / n * 2 * w                           # the sheet goes round twice
    reps = [c // (n // 2) for c in range(n)]
    s.strip(idx, u, v[:-1], "all", rep=reps)
    s.fan(idx[-1], (0, 0, 0.75), [(k, v[-2]) for k in u], [(k + w / n, y1) for k in u[:-1]], "all", rep=reps)
    # bamboo hoop: outside, below, inside
    b0, b1 = tex.LANTERN["bamboo"][1], tex.LANTERN["bamboo"][3]
    prof = ((LANTERN_RIM - 0.0015, 0.020), (LANTERN_RIM, 0.003), (LANTERN_RIM - 0.007, 0.0), (LANTERN_RIM - 0.010, 0.017))
    ring = s.points(np.array([np.stack([r * dx, r * dy, np.full(n, z)], 1) for r, z in prof]))
    s.strip(ring[::-1], u, np.array([b1, b1 - 10, b0 + 8, b0]), "all", rep=reps)
    # cross of wire, sagging under the wick
    wx0, wy0, wx1, wy1 = tex.LANTERN["wire"]
    r = 0.0022
    for k in range(4):
        t = k / 4 * TAU
        d = np.array([np.sin(t), -np.cos(t), 0.0])
        path = [d * (LANTERN_RIM - 0.006) + [0, 0, 0.012], d * 0.0 + [0, 0, 0.017]]
        f, sd, up = frames(path)
        ang = np.arange(3) / 3 * TAU + np.pi / 6
        q = np.array([path[i] + r * np.cos(ang)[:, None] * sd[i] + r * np.sin(ang)[:, None] * up[i] for i in range(2)])
        q[..., 2] = np.maximum(q[..., 2], 0.004)
        i = s.points(q)
        s.strip(i.T[::1], [wx0, wx1], np.array([wy0, wy0 + 4, wy0 + 8]), "all", rep=-1, closed=False)
        s.face([i[0, 2], i[1, 2], i[1, 0], i[0, 0]], [(wx0, wy0 + 8), (wx1, wy0 + 8), (wx1, wy1), (wx0, wy1)], "all", -1)
    # wick: rolled cloth on the crossing
    kx0, ky0, kx1, ky1 = tex.LANTERN["wick"]
    m = 8
    t = np.arange(m) / m * TAU
    q = np.array([np.stack([rr * np.cos(t), rr * np.sin(t), np.full(m, z) + 0.002 * np.sin(3 * t)], 1) for rr, z in ((0.026, 0.017), (0.030, 0.034), (0.024, 0.052))])
    i = s.points(q)
    uu = kx0 + np.arange(m + 1) / m * (kx1 - kx0)
    s.strip(i, uu, np.array([ky0, ky0 + 12, ky0 + 26]), "all", rep=-1)
    cx, cy = (kx0 + kx1) / 2, ky0 + 34
    s.fan(i[-1], (0, 0, 0.056), [(cx + 9 * np.cos(k), cy + 8 * np.sin(k)) for k in np.arange(m + 1) / m * TAU], (cx, cy), "all", rep=-1)
    s.face(list(i[0])[::-1], [(cx + 10 * np.cos(k), ky0 + 10 + 9 * np.sin(k)) for k in t][::-1], "all", -1)
    return s


# ---------------------------------------------------------------- marshmallow

def marsh():
    s = Shape("marshmallow", "marshmallow", {"all": (0, 0)})
    n = 14
    a = np.arange(n) / n * TAU
    h = 0.066
    rows = [(0.0245, 0.0), (0.0318, 0.0042), (0.0350, 0.0145), (0.0334, 0.034), (0.0350, 0.0525), (0.0316, 0.0622), (0.0240, h)]
    # pressed a little on two sides, leaning
    P = []
    for i, (r, z) in enumerate(rows):
        press = 1 - 0.035 * np.sin(np.pi * z / h) * np.clip(np.cos(a - 0.9), 0, 1) ** 2 - 0.022 * np.sin(np.pi * z / h) * np.clip(np.cos(a - 3.6), 0, 1) ** 2
        P.append(np.stack([r * press * np.cos(a), r * press * np.sin(a), z + (0.0008 * np.sin(2 * a + i) if 0 < i < 6 else 0 * a)], 1))
    idx = s.points(np.array(P))
    x0, y0, x1, y1 = tex.MARSH["side"]
    P = np.array(P)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[1:6].mean(1) * [0, 0, 1] + np.stack([[r, 0, 0] for r, _ in rows[1:6]]), axis=0), axis=1))])
    s.strip(idx[1:6], x0 + np.arange(n + 1) / n * (x1 - x0), y0 + 1 + d / d[-1] * (y1 - y0 - 2), "all")
    for name, inner, outer, tip, flip in (("bottom", idx[0], idx[1], (0, 0, 0.0008), True), ("top", idx[6], idx[5], (0, 0, h - 0.0008), False)):
        bx0, by0, bx1, by1 = tex.MARSH[name]
        cx, cy, k = (bx0 + bx1) / 2, (by0 + by1) / 2, (bx1 - bx0) / 2 / 0.0345
        sx = -1 if flip else 1
        t = np.arange(n + 1) / n * TAU
        ro = [(cx + sx * 0.0340 * k * np.cos(q), cy + 0.0340 * k * np.sin(q)) for q in t]
        ri = [(cx + sx * 0.0245 * k * np.cos(q), cy + 0.0245 * k * np.sin(q)) for q in t]
        for c in range(n):
            m = (c + 1) % n
            f, w = [outer[c], outer[m], inner[m], inner[c]], [ro[c], ro[c + 1], ri[c + 1], ri[c]]
            s.face(f[::-1] if flip else f, w[::-1] if flip else w, "all")
        s.fan(inner, tip, ri, (cx, cy), "all", flip=flip)
    fit(s, (-0.035, 0.035), (-0.035, 0.035), (0, h))
    return s


def all_shapes():
    out = {}
    for f in (snowball, hat, scarf, nose, coal, arm, lantern, stick, marsh):
        s = f()
        out[s.name] = s
    assert tuple(out) == pc.NODES, tuple(out)
    return out


def to_object(s, material, rects):
    """rects: island -> (x, y) of its first texel in the 512 texture."""
    import bmesh
    import bpy
    me = bpy.data.meshes.new(s.name)
    me.from_pydata([tuple(float(c) for c in v) for v in s.v], [], [f[0] for f in s.f])
    layer = me.uv_layers.new(name="uv")
    where = {**rects, **s.islands}
    if s.sharp == "island":
        kind = {n: i for i, n in enumerate(sorted({f[2] for f in s.f}))}
        me.attributes.new("island", "INT", "FACE").data.foreach_set("value", [kind[f[2]] for f in s.f])
    rep = me.attributes.new("rep", "INT", "FACE")
    n = 0
    for k, (_, uv, island, r) in enumerate(s.f):
        x, y = where[island]
        rep.data[k].value = r
        assert me.polygons[k].loop_start == n
        for u, v in uv:
            layer.data[n].uv = ((x + u) / pc.SIZE, (y + v) / pc.SIZE)
            n += 1
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    if getattr(s, "recalc", False):
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="SHORT_EDGE", ngon_method="BEAUTY")
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    if s.sharp == "island":                                   # hard edges only where the material changes
        isl = me.attributes["island"]
        side = {}
        for q in me.polygons:
            for e in q.edge_keys:
                side.setdefault(e, set()).add(isl.data[q.index].value)
        for e in me.edges:
            e.use_edge_sharp = len(side[tuple(sorted(e.vertices))]) > 1
        me.attributes.remove(me.attributes["island"])
    elif s.sharp is not None:
        me.set_sharp_from_angle(angle=np.radians(s.sharp))
    me.materials.append(material)
    me.update()
    assert not me.validate(verbose=True), s.name
    o = bpy.data.objects.new(s.name, me)
    bpy.context.scene.collection.objects.link(o)
    return o
