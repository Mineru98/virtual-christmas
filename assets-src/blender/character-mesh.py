"""Body parts of the characters. Every function takes its dimensions as arguments and adds to a Builder.

    mesh = importlib.import_module("character-mesh")
    b = mesh.Builder(rig.BONES)
    mesh.beanie(b, rim_z=1.143, ...)
    obj = b.to_object("character-a-body", armature, material, atlas_rects, 1024)

Axes: Blender metres, the character looks along -Y. Columns of a ring start at the front and run towards
the left side (+X), then the back. UV values given to the builder are texels inside the named island.
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
cc = importlib.import_module("character-common")
smooth = cc.smooth

PARTS = {"head": 1, "ear": 2, "eye": 3, "hair": 4, "beanie": 5, "beanie-cuff": 6, "pompom": 7, "scarf-ring": 8,
         "scarf-tail": 9, "sweater": 10, "sweater-hem": 11, "sleeve": 12, "sleeve-cuff": 13, "mitten": 14,
         "trousers": 15, "boot": 16, "boot-cuff": 17, "boot-sole": 18}


def vec(*v):
    return np.array(v, dtype=np.float64)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def curve(x, xs, ys):
    """Monotone cubic interpolation of a table."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if xs[0] > xs[-1]:
        xs, ys = xs[::-1], ys[::-1]
    h, d = np.diff(xs), np.diff(ys) / np.diff(xs)
    m = np.zeros_like(ys)
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(xs) - 1):
        if d[i - 1] * d[i] > 0:
            a, c = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (a + c) / (a / d[i - 1] + c / d[i])
    x = np.clip(np.asarray(x, float), xs[0], xs[-1])
    k = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(h) - 1)
    t = (x - xs[k]) / h[k]
    return ((1 + 2 * t) * (1 - t) ** 2 * ys[k] + t * (1 - t) ** 2 * h[k] * m[k]
            + t * t * (3 - 2 * t) * ys[k + 1] + t * t * (t - 1) * h[k] * m[k + 1])


def zigzag(n, parts):
    """0..1..0 positions of n + 1 columns for `parts` mirrored repeats."""
    x = np.arange(n + 1) / n * parts
    m = np.mod(x, 2)
    return np.where(m > 1, 2 - m, m)


def ring(rx, front, back, n, power=2.0, start=0.0):
    """Closed section with even spacing inside every quarter: n x 2 points, first point at the front."""
    q = n // 4
    out = []
    for k, ry in enumerate((front, back, back, front)):
        a = np.linspace(0, np.pi / 2, 400)
        x, y = rx * np.sin(a) ** (2 / power), -ry * np.cos(a) ** (2 / power)
        if k == 1:
            x, y = x[::-1], -y[::-1]
        if k == 2:
            x, y = -x, -y
        if k == 3:
            x, y = -x[::-1], y[::-1]
        s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        t = np.linspace(0, s[-1], q + 1)[:-1]
        out.append(np.stack([np.interp(t, s, x), np.interp(t, s, y)], 1))
    return np.concatenate(out)


def chain(s, joints, widths):
    """Weights of len(joints) + 1 bones along a chain. joints ascending in s, widths are half blend lengths."""
    s = np.asarray(s, dtype=np.float64)
    steps = [np.ones_like(s)] + [smooth(s, j - w, j + w) for j, w in zip(joints, widths)] + [np.zeros_like(s)]
    return [steps[i] - steps[i + 1] if i + 1 < len(steps) - 1 else steps[i] for i in range(len(steps) - 1)]


def row_lengths(P):
    """Mean running length over the rows of a grid."""
    d = np.linalg.norm(np.diff(P, axis=0), axis=2).mean(axis=1)
    return np.concatenate([[0], np.cumsum(d)])


class Builder:
    def __init__(self, bones):
        self.bones = list(bones)
        self.index = {n: i for i, n in enumerate(self.bones)}
        self.P, self.W, self.N = [], [], []
        self.faces, self.uv, self.island, self.part, self.rep = [], [], [], [], []
        self.morph = {"blink": {}, "smile": {}}
        self.count = 0

    # ---- weights
    def weights(self, shape, table):
        """table: bone -> number or array. Returns shape x bones."""
        w = np.zeros(tuple(shape) + (len(self.bones),))
        for n, v in table.items():
            w[..., self.index[n]] += v
        return w

    # ---- vertices and faces
    def points(self, P, W, normal=None):
        P, W = np.asarray(P, float).reshape(-1, 3), np.asarray(W, float).reshape(-1, len(self.bones))
        i = np.arange(self.count, self.count + len(P))
        self.P.append(P)
        self.W.append(W)
        self.N.append(np.zeros_like(P) if normal is None else np.asarray(normal, float).reshape(-1, 3))
        self.count += len(P)
        return i

    def face(self, idx, uv, island, part, rep=0):
        if len(set(int(i) for i in idx)) < 3:
            return
        keep = [k for k in range(len(idx)) if idx[k] != idx[k - 1]]
        self.faces.append(tuple(int(idx[k]) for k in keep))
        self.uv.append([(float(uv[k][0]), float(uv[k][1])) for k in keep])
        self.island.append(island)
        self.part.append(PARTS[part])
        self.rep.append(rep)

    def quads(self, idx, U, V, island, part, wrap=False, flip=False, rep=None, keep=None, U1=None):
        """Faces of an index grid. U, V: rows x (columns + 1 when wrapped). rep(r, c) -> bit mask for baking.

        U1: optional second U table for the right hand corners (repeats without mirroring).
        """
        R, C = idx.shape
        U, V = np.broadcast_to(U, (R, C + (1 if wrap else 0))), np.broadcast_to(V, (R, C + (1 if wrap else 0)))
        for r in range(R - 1):
            for c in range(C if wrap else C - 1):
                if keep is not None and not keep(r, c):
                    continue
                d = (c + 1) % C
                q = [idx[r, c], idx[r, d], idx[r + 1, d], idx[r + 1, c]]
                t = [(U[r, c], V[r, c]), (U[r, c + 1], V[r, c + 1]), (U[r + 1, c + 1], V[r + 1, c + 1]), (U[r + 1, c], V[r + 1, c])]
                if flip:
                    q, t = q[::-1], t[::-1]
                self.face(q, t, island, part, rep(r, c) if callable(rep) else (3 if rep is None else rep))

    def grid(self, P, W, U, V, island, part, **k):
        P = np.asarray(P, float)
        idx = self.points(P, W).reshape(P.shape[:2])
        self.quads(idx, U, V, island, part, **k)
        return idx

    def fan(self, loop, centre, W, uv_loop, uv_centre, island, part, flip=False, rep=3):
        """Closes a loop (counter-clockwise seen from outside) with a centre point."""
        c = self.points([centre], W)[0]
        n = len(loop)
        for i in range(n):
            j = (i + 1) % n
            q, t = [loop[i], loop[j], c], [uv_loop[i], uv_loop[(i + 1) % len(uv_loop)], uv_centre]
            if flip:
                q, t = q[::-1], t[::-1]
            self.face(q, t, island, part, rep)
        return c

    def close(self, loop, centre, W, toward, part, island="trousers", at=(80.0, 150.0), size=6.0):
        """Dark inner side of an open tube, seen past the edge of the cloth. The faces look `toward`.

        The loop gets its own vertices. All faces use a small flat patch of the island around `at`.
        """
        P, w = self.arrays()[:2]
        ring_, n = P[loop], len(loop)
        a = np.arange(n) / n * 2 * np.pi
        c = np.asarray(centre, float)
        normal = np.cross(ring_ - c, np.roll(ring_, -1, 0) - c).sum(0)
        idx = self.points(ring_, w[loop])
        self.fan(idx, c, W, [(at[0] + size * np.cos(t), at[1] + size * np.sin(t)) for t in a], at, island, part,
                 flip=normal @ np.asarray(toward, float) < 0, rep=0)

    def key(self, name, idx, delta):
        for i, d in zip(np.asarray(idx).ravel(), np.asarray(delta).reshape(-1, 3)):
            if np.abs(d).max() > 1e-6:
                self.morph[name][int(i)] = self.morph[name].get(int(i), 0) + d

    # ---- results
    def arrays(self):
        return np.concatenate(self.P), np.concatenate(self.W), np.concatenate(self.N)

    def set_points(self, idx, P):
        """Moves existing points."""
        start = 0
        idx = np.asarray(idx).ravel()
        P = np.asarray(P, float).reshape(-1, 3)
        for block in self.P:
            m = (idx >= start) & (idx < start + len(block))
            block[idx[m] - start] = P[m]
            start += len(block)

    def relax(self, idx, steps, amount=0.5):
        """Laplacian smoothing of some points over the face edges."""
        P = self.arrays()[0]
        idx = sorted(set(int(i) for i in np.asarray(idx).ravel()))
        near = {i: set() for i in idx}
        for f in self.faces:
            for k, i in enumerate(f):
                if i in near:
                    near[i].add(f[k - 1])
                    near[i].add(f[(k + 1) % len(f)])
        for _ in range(steps):
            new = {i: P[sorted(near[i])].mean(axis=0) for i in idx if near[i]}
            for i, p in new.items():
                P[i] += (p - P[i]) * amount
        self.set_points(np.arange(len(P)), P)

    def triangles(self, part=None):
        return sum(len(f) - 2 for f, p in zip(self.faces, self.part) if part is None or p == PARTS[part])

    def raster(self, island, w, h, pad, bit=1):
        """Position map of an island: texel -> 3D point, and the mask of covered texels."""
        P = self.arrays()[0]
        H, W = int(np.ceil(h) + 2 * pad), int(np.ceil(w) + 2 * pad)
        out, known = np.zeros((H, W, 3)), np.zeros((H, W), bool)
        for f, uv, isl, rep in zip(self.faces, self.uv, self.island, self.rep):
            if isl != island or not rep & bit:
                continue
            for k in range(1, len(f) - 1):
                t = np.array([uv[0], uv[k], uv[k + 1]]) + pad
                p = P[[f[0], f[k], f[k + 1]]]
                x0, x1 = int(np.floor(t[:, 0].min())), int(np.ceil(t[:, 0].max())) + 1
                y0, y1 = int(np.floor(t[:, 1].min())), int(np.ceil(t[:, 1].max())) + 1
                x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
                if x1 <= x0 or y1 <= y0:
                    continue
                gy, gx = np.mgrid[y0:y1, x0:x1] + 0.5
                e0, e1 = t[1] - t[0], t[2] - t[0]
                det = e0[0] * e1[1] - e0[1] * e1[0]
                if abs(det) < 1e-9:
                    continue
                dx, dy = gx - t[0, 0], gy - t[0, 1]
                a, b = (dx * e1[1] - dy * e1[0]) / det, (dy * e0[0] - dx * e0[1]) / det
                m = (a >= -1e-3) & (b >= -1e-3) & (a + b <= 1.001)
                if m.any():
                    out[y0:y1, x0:x1][m] = (p[0] + a[m][:, None] * (p[1] - p[0]) + b[m][:, None] * (p[2] - p[0]))
                    known[y0:y1, x0:x1] |= m
        return cc.grow(out, known, pad + 24), known

    def to_object(self, name, armature, material, rects, size, pad, limit=4):
        """Creates the mesh object with UVs, weights, morph targets and the `part` attribute."""
        import bpy
        P, W, N = self.arrays()
        used = np.zeros(len(P), bool)
        for f in self.faces:
            used[list(f)] = True
        remap = np.cumsum(used) - 1
        P, W, N = P[used], W[used], N[used]
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(p) for p in P], [], [tuple(int(remap[i]) for i in f) for f in self.faces])
        layer = me.uv_layers.new(name="uv")
        uv = []
        for t, isl in zip(self.uv, self.island):
            x, y = rects[isl][:2]
            uv += [((x + pad + a) / size, (y + pad + b) / size) for a, b in t]
        layer.data.foreach_set("uv", np.array(uv, np.float32).ravel())
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        part = np.zeros(len(P), np.int32)
        for f, p in zip(self.faces, self.part):
            part[remap[list(f)]] = p
        me.attributes.new("part", "INT", "POINT").data.foreach_set("value", part)
        me.materials.append(material)
        obj = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(obj)
        # weights: the strongest four, sum 1
        order = np.argsort(-W, axis=1, kind="stable")[:, :limit]
        top = np.take_along_axis(W, order, 1)
        top[top < 0.004] = 0
        assert (top.sum(1) > 0).all(), "vertex without weight"
        top /= top.sum(1, keepdims=True)
        groups = [obj.vertex_groups.new(name=n) for n in self.bones]
        for i in range(len(P)):
            for g, w in zip(order[i], top[i]):
                if w > 0:
                    groups[g].add([i], float(w), "REPLACE")
        if N.any():
            me.normals_split_custom_set_from_vertices([tuple(v) for v in N])
        obj.shape_key_add(name="basis", from_mix=False)
        for m, d in self.morph.items():
            k = obj.shape_key_add(name=m, from_mix=False)
            co = P.copy()
            for i, v in d.items():
                if used[i]:
                    co[remap[i]] += v
            k.data.foreach_set("co", co.astype(np.float32).ravel())
            k.value = 0.0
        if armature:
            obj.parent = armature
            mod = obj.modifiers.new("armature", "ARMATURE")
            mod.object = armature
        return obj


# ================================================================ head

def head_surface(x_dir, z, rx, ry, cz, chin, top):
    """Point of the head surface for the sideways angle x_dir (radians from the front) and the height z."""
    a = np.asarray(x_dir, float)
    z = np.asarray(z, float)
    h = np.where(z < cz, cz - chin, top - cz)
    f = np.clip(1 - np.abs((z - cz) / h) ** np.where(z < cz, 2.75, 2.0), 0, 1) ** np.where(z < cz, 1 / 2.15, 0.5)
    s, c = np.sin(a), np.cos(a)
    p = 2.25
    k = (np.abs(s) ** p + np.abs(c) ** p) ** (-1 / p)
    return np.stack([rx * f * k * s, -ry * f * k * c, z], axis=-1)


def head(b, rx, ry, cz, chin, top, eye, nose_z, mouth, blush, island_w, island_h, hide_z, bone="head", side=True):
    """Face, cheeks, nose and chin. Returns a function that gives the face surface for x, z."""
    ex, ez = eye[0], eye[1]
    mw, me, mm = mouth
    deg = np.array([0, 2.2, 4.4, 7, 10.2, 14, 18.5, 23.5, 29, 35.5, 43, 52, 62, 73, 85, 98, 118])
    al = np.radians(np.concatenate([-deg[:0:-1], deg]))
    dz = np.array([hide_z - cz, -0.016, -0.043, -0.062, -0.077, -0.087, -0.095, -0.103, -0.114,
                   -0.127, -0.140, -0.155, -0.172, -0.191, -0.205])
    zs = (cz + dz)[::-1]

    def shape(a, z):
        p = head_surface(a, z, rx, ry, cz, chin, top)
        n = unit(np.stack([p[..., 0] / rx ** 2, p[..., 1] / ry ** 2, (z - cz) / (cz - chin) ** 2], -1))
        x = p[..., 0]
        front = p[..., 1] < 0
        ax = np.abs(x)

        def bump(cx, czz, sx, sz):
            return np.exp(-((ax - cx) / sx) ** 2 - ((z - czz) / sz) ** 2) * front
        d = 0.013 * bump(blush[0] - 0.006, blush[1] - 0.004, 0.056, 0.044)           # cheeks
        d = d - 0.0060 * bump(ex, ez + 0.004, 0.034, 0.034)                          # eye sockets
        d = d + 0.0040 * bump(0, ez + 0.045, 0.10, 0.03)                             # brow
        d = d + 0.0130 * bump(0, chin + 0.036, 0.085, 0.036)                         # chin
        d = d + 0.0030 * bump(0, me + 0.013, 0.034, 0.012)                           # upper lip
        d = d - 0.0030 * bump(0, mm - 0.004, 0.036, 0.008)                           # mouth line
        d = d - 0.0030 * bump(mw + 0.004, me, 0.010, 0.010)                          # corners of the mouth
        p = p + n * d[..., None]
        nose = np.exp(-(ax / 0.0155) ** 2 - ((z - nose_z) / 0.0135) ** 2) * front
        p = p + vec(0, -1, 0.05) * (0.0160 * nose)[..., None]
        return p

    A, Z = np.meshgrid(al, zs)
    P = shape(A, Z)
    # texture: even steps on the face, denser packing towards the hidden sides
    mid = len(deg) - 1
    row = np.argmin(np.abs(zs - (cz - 0.05)))
    step = np.linalg.norm(np.diff(P[row, mid:], axis=0), axis=1)
    step = step * np.where(deg[1:] > 65, 0.45, 1.0)
    u = np.concatenate([[0], np.cumsum(step)])
    u = u / u[-1] * island_w
    U = np.concatenate([u[:0:-1], u])
    V = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, mid + 6], axis=0), axis=1))])
    V = V / V[-1] * island_h
    W = b.weights(P.shape[:2], {bone: 1.0})
    idx = b.grid(P, W, U[None, :], V[:, None], "face", "head", rep=lambda r, c: 1 if c >= mid else 2)

    # smile: corners go up and out, cheeks rise
    x, z = P[..., 0], P[..., 2]
    ax, sx = np.abs(x), np.sign(x)
    fr = P[..., 1] < 0
    near = np.exp(-((z - (me - 0.004)) / 0.019) ** 2) * fr
    far = smooth(ax, mw + 0.045, mw + 0.004)
    pull = near * np.clip(ax / mw, 0, 1.15) ** 2 * far
    lift = 0.0090 * pull
    out = 0.0110 * near * np.clip(ax / mw, 0, 1.15) * far
    cheek = np.exp(-((ax - blush[0] + 0.018) / 0.042) ** 2 - ((z - blush[1] - 0.004) / 0.030) ** 2) * fr
    low = np.exp(-((z - mm) / 0.012) ** 2 - (ax / 0.022) ** 2) * fr
    D = np.stack([sx * (out + 0.002 * cheek), -0.0055 * cheek + 0.0008 * pull, lift + 0.0065 * cheek * (1 - near) - 0.0025 * low], -1)
    # stay on the surface: follow the slope of the face for the moved distance
    a2 = np.arctan2(P[..., 0] + D[..., 0], -P[..., 1])
    moved = shape(a2, np.clip(z + D[..., 2], zs[0], zs[-1]))
    follow = (moved - P) * vec(0, 1, 0)
    amount = np.clip((lift + out) / 0.012, 0, 1)
    D[..., 1] += np.clip(follow[..., 1], -0.006, 0.006) * amount
    b.key("smile", idx, D)

    def surface(x0, z0):
        lo, hi = np.zeros_like(np.asarray(x0, float)), np.full_like(np.asarray(x0, float), 1.4)
        for _ in range(40):
            m = (lo + hi) / 2
            big = shape(m, np.asarray(z0, float))[..., 0] > np.abs(x0)
            lo, hi = np.where(big, lo, m), np.where(big, m, hi)
        p = shape((lo + hi) / 2, np.asarray(z0, float))
        return np.stack([np.asarray(x0, float), p[..., 1], p[..., 2]], -1)
    return surface


def eyes(b, surface, x, z, rx, rz, island, bone="head", bulge=0.0085, cols=16):
    """Two sunk glossy domes. blink folds them into a thin arc, the highlight disappears in the fold."""
    rings = np.array([1.0, 0.80, 0.42])
    a = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    iw, ih = island
    for s in (1, -1):
        rows, target, UV = [], [], []
        for r in rings:
            ex, ezz = x * s + rx * r * np.cos(a), z + rz * r * np.sin(a)
            p = surface(ex, ezz)
            lift = bulge * (1 - r ** 2.2) - 0.0030 * (r == 1.0) + 0.0012 * (r < 1.0)
            p[:, 1] -= lift
            rows.append(p)
            UV.append(np.stack([iw / 2 + iw / 2 * r * np.cos(a), ih / 2 + ih / 2 * r * np.sin(a)], 1))
            k = np.cos(a) * r
            tx = x * s + rx * 1.12 * k
            thick = 0.0042 * np.sin(a) * (r == 1.0) * np.sqrt(np.clip(1 - 0.75 * k ** 2, 0, 1))
            tz = z - 0.010 + 0.0095 * k ** 2 + thick
            q = surface(tx, tz)
            q[:, 1] -= 0.0012 + 0.0030 * (r < 1.0) * np.sqrt(np.clip(1.02 - k ** 2, 0, 1))
            target.append(q)
        P, T = np.array(rows), np.array(target)
        centre = surface(np.array([x * s]), np.array([z]))[0] - vec(0, bulge + 0.0012, 0)
        ct = surface(np.array([x * s]), np.array([z - 0.010]))[0] - vec(0, 0.0042, 0)
        w = b.weights(P.shape[:2], {bone: 1})
        idx = b.points(P, w).reshape(P.shape[:2])
        rep = 1 if s > 0 else 2
        for r in range(len(rings) - 1):
            for c in range(cols):
                d = (c + 1) % cols
                b.face([idx[r, c], idx[r, d], idx[r + 1, d], idx[r + 1, c]],
                       [UV[r][c], UV[r][d], UV[r + 1][d], UV[r + 1][c]], "eye", "eye", rep)
        cidx = b.fan(idx[-1], centre, b.weights((1,), {bone: 1}), UV[-1], (iw / 2, ih / 2), "eye", "eye", rep=rep)
        b.key("blink", idx, T - P)
        b.key("blink", [cidx], ct - centre)


def ears(b, x, y, z, r, island, bone="head", cols=12):
    """Small round ears with a rolled rim and a hollow."""
    iw, ih = island
    a = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    for s in (1, -1):
        axis = unit(vec(0.74 * s, -0.67, 0.0))                       # direction the ear faces
        fwd = unit(np.cross(vec(0, 0, 1), axis)) * s                 # towards the face
        prof = [(0.80, -0.030, 0.98), (1.00, -0.004, 0.80), (0.86, 0.0075, 0.58), (0.52, 0.0005, 0.32)]
        rows, UV = [], []
        for rr, h, t in prof:
            c, q = np.cos(a), np.sin(a)
            p = vec(x * s, y, z) + r * rr * (c[:, None] * -fwd * 0.88 + q[:, None] * vec(0, 0, 1)) + axis * h
            rows.append(p)
            UV.append(np.stack([iw / 2 * (1 + t * c), ih / 2 * (1 + t * q)], 1))
        P = np.array(rows)
        idx = b.points(P, b.weights(P.shape[:2], {bone: 1})).reshape(P.shape[:2])
        rep = 1 if s > 0 else 2
        for k in range(len(prof) - 1):
            for c in range(cols):
                d = (c + 1) % cols
                q = [idx[k, c], idx[k, d], idx[k + 1, d], idx[k + 1, c]]
                t = [UV[k][c], UV[k][d], UV[k + 1][d], UV[k + 1][c]]
                if s < 0:
                    q, t = q[::-1], t[::-1]
                b.face(q[::-1], t[::-1], "ear", "ear", rep)
        cen = vec(x * s, y, z) + axis * -0.004
        b.fan(idx[-1], cen, b.weights((1,), {bone: 1}), UV[-1], (iw / 2, ih / 2), "ear", "ear", flip=s > 0, rep=rep)


# ================================================================ hats, fur

def beanie(b, rx, ry, z0, z1, dome_r, top, islands, cols=56, repeats=8, bone="head", seed=3, dome_rows=7, inner=(0.224, 0.206)):
    """Turned up cuff and a soft dome gathered at the top. islands: (dome w, h), (cuff w, h)."""
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 2 * np.pi, 8)
    a = np.arange(cols) / cols * 2 * np.pi
    s, c = np.sin(a), -np.cos(a)
    zz = zigzag(cols, repeats)
    H = z1 - z0
    # cuff: from the hidden inside over the lower fold to the upper edge
    prof = [(None, 0.018), (-0.013, 0.001), (-0.0025, 0.011), (0.0, 0.034), (0.0, 0.070), (-0.006, 0.090), (-0.024, 0.101)]
    P = []
    for dr, h in prof:
        if dr is None:                                         # closes the gap to the forehead
            P.append(np.stack([inner[0] * s, inner[1] * c, np.full(cols, z0 + h)], 1))
            continue
        wob = 1 + 0.010 * np.sin(3 * a + ph[0]) + 0.007 * np.sin(5 * a + ph[1])
        dz = 0.0035 * np.sin(2 * a + ph[2]) + 0.0025 * np.sin(5 * a + ph[3])
        k = h / 0.103
        full = 0.0030 * np.sin(4 * a + ph[4]) * np.sin(np.pi * k)
        P.append(np.stack([(rx + dr + full) * wob * s, (ry + dr + full) * wob * c, z0 + h / 0.103 * H + dz], 1))
    P = np.array(P)
    v = row_lengths(P)
    iw, ih = islands[1]
    b.grid(P, b.weights(P.shape[:2], {bone: 1}), zz[None, :] * iw, (v / v[-1] * ih)[:, None], "beanie-cuff",
           "beanie-cuff", wrap=True, rep=lambda r, k: 1 if k < cols // repeats else (2 if k // (cols // repeats) == repeats // 2 else 0))
    # dome
    t = np.linspace(0, 1, dome_rows + 1)
    t = 1 - (1 - t) ** 1.12
    zb = z1 - 0.014
    P = []
    for q in t:
        ang = q * np.pi / 2
        r = np.cos(ang) ** 0.86
        z = zb + (top - zb) * np.sin(ang) ** 1.05
        r = max(r, 0.045)
        puff = 1 + 0.022 * np.sin(np.pi * min(q * 2.2, 1))
        fold = 0.010 * np.sin(5 * a + ph[5]) * np.sin(np.pi * q) + 0.014 * np.sin(8 * a + ph[6]) * smooth(q, 0.45, 0.85) * r
        lean = 0.010 * np.sin(np.pi * q)
        rr = r * puff + fold
        P.append(np.stack([(rx - (rx - dome_r[0])) * rr * s, dome_r[1] * rr * c + lean,
                           z - 0.006 * np.abs(np.sin(2.5 * a + ph[7])) * smooth(q, 0.3, 0.7) * r], 1))
    P = np.array(P)
    v = row_lengths(P)
    iw, ih = islands[0]
    idx = b.grid(P, b.weights(P.shape[:2], {bone: 1}), zz[None, :] * iw, (v / v[-1] * ih)[:, None], "beanie", "beanie",
                 wrap=True, rep=lambda r, k: 1 if k < cols // repeats else (2 if k // (cols // repeats) == repeats // 2 else 0))
    return idx


def pompom(b, centre, r, core_island, card_islands, bone="pompom", cards=78, seed=5, core=(12, 5)):
    """Woollen ball: an uneven core plus tufts standing on it. Tuft normals point away from the centre."""
    rng = np.random.default_rng(seed)
    cx = np.asarray(centre, float)
    cols, rows = core
    a = np.arange(cols) / cols * 2 * np.pi
    e = np.linspace(-np.pi / 2, np.pi / 2, rows + 1)
    e[0], e[-1] = -1.42, 1.42
    rr = r * 0.76 * (1 + 0.05 * rng.uniform(-1, 1, (rows + 1, cols)))
    P = cx + np.stack([np.sin(a)[None] * np.cos(e)[:, None], -np.cos(a)[None] * np.cos(e)[:, None],
                       np.repeat(np.sin(e)[:, None], cols, 1)], -1) * rr[..., None]
    iw, ih = core_island
    U = zigzag(cols, 4)[None, :] * iw
    V = np.linspace(0, 1, rows + 1)[:, None] * ih
    idx = b.grid(P, b.weights(P.shape[:2], {bone: 1}), U, V, "fur", "pompom", wrap=True, rep=1)
    # even directions, slightly shuffled
    i = np.arange(cards) + 0.5
    zz = 1 - 2 * i / cards
    th = np.pi * (1 + 5 ** 0.5) * i + rng.uniform(-0.15, 0.15, cards)
    D = np.stack([np.sqrt(1 - zz ** 2) * np.cos(th), np.sqrt(1 - zz ** 2) * np.sin(th), zz], 1)
    names = list(card_islands.items())
    for k in range(cards):
        d = D[k]
        if d[2] < -0.86:
            continue
        side = unit(np.cross(d, unit(rng.normal(size=3))))
        flap = k % 5 < 3
        if flap:                                               # lies on the ball like a feather, seen from outside
            w, h = r * rng.uniform(0.50, 0.60), r * rng.uniform(0.74, 0.88)
            run = unit(np.cross(side, d))
            grow_ = unit(run * 0.80 + d * rng.uniform(0.50, 0.72))
            mid = cx + d * r * 0.78
            root, tip = mid - grow_ * h * 0.52, mid + grow_ * h * 0.48
        else:
            w, h = r * rng.uniform(0.40, 0.50), r * rng.uniform(0.46, 0.54)
            root = cx + d * r * 0.55
            tip = root + d * h
        quad = np.array([root - side * w * 0.80, root + side * w * 0.80, tip + side * w, tip - side * w])
        n = unit(quad - cx + d * r * 0.5)
        name, (tw, thh) = names[k % len(names)]
        uv = [(0, 0), (tw, 0), (tw, thh), (0, thh)]
        W = b.weights((4,), {bone: 1})
        g = np.cross(quad[1] - quad[0], quad[3] - quad[0])
        turns = (1,) if flap else (1, -1)
        for t in turns:
            f = b.points(quad, W, n)
            front = (np.dot(g, d) > 0) if flap else t > 0
            b.face(f if front else f[::-1], uv if front else uv[::-1], name, "pompom", 0)
    return idx


def fur_fringe(b, loop, normals, down, W, height, card_islands, part, seed=9, every=1, sink=0.3):
    """Tufts along a closed loop, for fur edges. `down` is the direction the hairs lean to."""
    rng = np.random.default_rng(seed)
    n = len(loop)
    names = list(card_islands.items())
    for i in range(0, n, every):
        j = (i + every) % n
        p, q = loop[i], loop[j]
        ext = (q - p) * 0.22
        nn = np.array([normals[i], normals[j]])
        dirs = unit(np.array([down[i], down[j]]) + rng.normal(0, 0.12, (2, 3)))
        h = height * rng.uniform(0.85, 1.15)
        quad = np.array([p - ext - dirs[0] * h * sink, q + ext - dirs[1] * h * sink,
                         q + ext + dirs[1] * h * (1 - sink), p - ext + dirs[0] * h * (1 - sink)])
        name, (tw, th) = names[(i // every) % len(names)]
        uv = [(0, 0), (tw, 0), (tw, th), (0, th)]
        nrm = np.array([nn[0], nn[1], unit(nn[1] + dirs[1] * 0.5), unit(nn[0] + dirs[0] * 0.5)])
        w = np.array([W[i], W[j], W[j], W[i]])
        f = b.points(quad, w, nrm)
        g = np.cross(quad[1] - quad[0], quad[3] - quad[0])
        order = [0, 1, 2, 3] if np.dot(g, nn[0]) > 0 else [3, 2, 1, 0]
        b.face([f[k] for k in order], [uv[k] for k in order], name, part, 0)


# ================================================================ hair

def lock(b, path, across, width, thick, island, rect, W, part="hair", cols=2, bend=0.20):
    """One hair lock: a strip along `path` (root first) that arches sideways. rect: u0, u1, v0, v1 in texels."""
    path, across = np.asarray(path, float), np.asarray(across, float)
    n = len(path)
    width = np.broadcast_to(width, (n,))
    out = unit(np.cross(np.gradient(path, axis=0), across))
    k = np.linspace(-1, 1, cols + 1)
    P = path[:, None] + across[:, None] * (k[None, :, None] * width[:, None, None] / 2) \
        + out[:, None] * ((1 - k ** 2)[None, :] * np.broadcast_to(thick, (n,))[:, None]
                          - k[None, :] ** 2 * (width[:, None] / 2) ** 2 / (2 * bend))[..., None]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    u = rect[0] + (rect[1] - rect[0]) * (k + 1) / 2
    v = rect[3] + (rect[2] - rect[3]) * s / s[-1]
    ww = np.repeat(np.asarray(W)[:, None], cols + 1, 1)
    return b.grid(P, ww, u[None, :], v[:, None], island, part, flip=True, rep=0)


def short_hair(b, surf, cz, hide_z, nape_z, islands, seed=11, bone="head"):
    """Short hair below a hat: a shell on the back of the head, layered locks, side locks and a small fringe.

    surf(angle, z) -> point on the bare head. islands: "hair" shell (w, h) and "locks": list of (u0, u1, v0, v1).
    """
    rng = np.random.default_rng(seed)
    C = 16

    def edge(z):                                                               # front limit of the hair, degrees
        return 98 + 17 * smooth(z, cz - 0.060, cz - 0.150)

    def offset(a, z):                                                          # thickness of the hair on the head
        t = np.clip((z - nape_z) / (hide_z - nape_z), 0, 1)
        side = np.degrees(np.abs(np.asarray(a) - np.pi))
        body = 0.010 + 0.014 * np.sin(np.pi * np.clip(t * 0.8 + 0.12, 0, 1))
        return body * (0.12 + 0.88 * smooth(180 - edge(z) - side, 0, 26))

    def normal(p):
        return unit(p * vec(1, 1, 0) + np.stack([0 * p[..., 2], 0 * p[..., 2], (p[..., 2] - cz) * 0.9], -1))
    z = np.linspace(nape_z, hide_z, 5)
    A = np.radians(np.linspace(edge(z), 360 - edge(z), C + 1, axis=1))
    Z = np.repeat(z[:, None], C + 1, 1)
    t = (Z - nape_z) / (hide_z - nape_z)
    base = surf(A, Z)
    P = base + normal(base) * offset(A, Z)[..., None]
    iw, ih = islands["hair"]
    U = zigzag(C, 2) * iw
    b.grid(P, b.weights(P.shape[:2], {bone: 1}), U[None, :], (t[:, 0] * ih)[:, None], "hair", "hair",
           rep=lambda r, c: 1 if c < C // 2 else 2)
    rects = islands["locks"]
    wt = lambda m: b.weights((m,), {bone: 1})

    def back_lock(ang, z_top, z_bot, w, lift, k, sway):
        m = 5
        s = np.linspace(0, 1, m)
        zz = z_top + (z_bot - z_top) * s
        aa = np.radians(ang) + sway * s ** 1.5
        p0 = surf(aa, zz)
        o = offset(aa, zz) + 0.0015 + lift * np.sin(np.pi * np.clip(0.15 + s * 0.8, 0, 1))
        p = p0 + normal(p0) * o[:, None]
        side = unit(np.stack([np.cos(aa), np.sin(aa), 0 * aa], -1))
        lock(b, p, side, w * (1 - 0.18 * s), 0.0045, "locks", rects[k % len(rects)], wt(m), bend=0.17)

    n1 = 8
    for i in range(n1):                                                        # lower layer, ends at the nape
        f = 2 * (i + 0.5) / n1 - 1
        back_lock(180 + 64 * f + rng.uniform(-3, 3), cz - 0.040, nape_z - 0.012 + rng.uniform(-0.006, 0.010), 0.080, 0.002, i,
                  -0.10 * f ** 3)
    n2 = 9
    for i in range(n2):                                                        # upper layer from under the hat
        f = 2 * (i + 0.5) / n2 - 1
        back_lock(180 + 76 * f + rng.uniform(-3, 3), hide_z, cz - 0.105 + rng.uniform(-0.016, 0.012), 0.088, 0.0035, i + 2,
                  -0.12 * f ** 3 + rng.uniform(-0.06, 0.06))
    for s in (1, -1):                                                          # ragged edge behind the ears
        back_lock(180 - s * 72, hide_z - 0.02, cz - 0.122, 0.050, 0.0, 1 + (s > 0), 0.0)
    for s in (1, -1):                                                          # in front of the ears
        for j, (d0, d1, zb, w) in enumerate(((66, 63, -0.062, 0.036), (76, 74, -0.088, 0.036))):
            m = 4
            q = np.linspace(0, 1, m)
            zz = hide_z + (cz + zb - hide_z) * q
            aa = np.radians(d0 + (d1 - d0) * q) * s
            p0 = surf(aa, zz)
            nn = unit(p0 * vec(1, 1, 0))
            p = p0 + nn * (0.007 + 0.002 * j - 0.003 * q[:, None])
            side = unit(np.stack([np.cos(aa), np.sin(aa), 0 * aa], -1))
            lock(b, p, side, w * (1 - 0.35 * q), 0.004, "locks", rects[(j + (s > 0)) % len(rects)], wt(m))
    fringe = [(-34, 0.062, -0.030), (-21, 0.066, -0.036), (-7, 0.064, -0.030), (8, 0.062, -0.034), (22, 0.066, -0.028),
              (36, 0.060, -0.034), (50, 0.058, -0.040), (-48, 0.058, -0.042)]
    for j, (d, w, zb) in enumerate(fringe):
        m = 3
        q = np.linspace(0, 1, m)
        zz = hide_z + (cz + zb + 0.012 - hide_z) * q
        aa = np.radians(d + 9 * q)
        p0 = surf(aa, zz)
        nn = unit(p0 * vec(1, 1, 0))
        p = p0 + nn * (0.012 - 0.006 * q[:, None] + 0.0015 * (j % 2))
        side = unit(np.stack([np.cos(aa), np.sin(aa), 0 * aa], -1))
        lock(b, p, side, w * (1 - 0.15 * q), 0.004, "locks", rects[j % len(rects)], wt(m))


# ================================================================ scarf

def scarf_ring(b, wraps, island, bones=("chest", "neck"), cols=32, pts=8, repeats=4, seed=7):
    """Overlapping wraps of a thick knitted band.

    wraps: dicts with rx, front, back (outer half sizes), z (front, side, back), height, thick, phase, u (texel range).
    """
    rng = np.random.default_rng(seed)
    iw, ih = island
    a = np.arange(cols) / cols * 2 * np.pi
    for w in wraps:
        ph = rng.uniform(0, 2 * np.pi, 6)
        base = ring(1, w["front"] / w["rx"], w["back"] / w["rx"], cols, 2.15)
        out = unit(np.stack([base[:, 0] / 1.0, base[:, 1] * (w["rx"] / w["back"]) ** 2 * 1.0], 1))
        cz = np.where(np.cos(a) > 0, w["z"][1] + (w["z"][0] - w["z"][1]) * np.cos(a) ** 2,
                      w["z"][1] + (w["z"][2] - w["z"][1]) * np.cos(a) ** 2)
        cz = cz + w.get("tilt", 0) * np.sin(a) + 0.0035 * np.sin(3 * a + ph[0]) + 0.002 * np.sin(7 * a + ph[1])
        hh = w["height"] / 2 * (1 + 0.07 * np.sin(2 * a + ph[2]) + 0.05 * np.sin(5 * a + ph[3]))
        near = np.exp(-((np.mod(a - w["knot"] + np.pi, 2 * np.pi) - np.pi) / 0.55) ** 2)     # pulled together at the knot
        hh = hh * (1 - 0.30 * near)
        psi = np.radians(np.linspace(w.get("from", -125), 130, pts))
        g1 = w.get("groove", 0.25) + 0.50 * np.sin(a + w["phase"]) + 0.12 * np.sin(4 * a + ph[4])
        g2 = g1 - 1.15 + 0.25 * np.sin(2 * a + ph[5])
        deep = 0.20 + 0.10 * np.sin(2 * a + ph[3]) + 0.12 * near
        P = []
        for q in psi:
            r = 1.04 - deep * np.exp(-((q - g1) / 0.26) ** 2) - 0.55 * deep * np.exp(-((q - g2) / 0.28) ** 2)
            hx = np.sign(np.cos(q)) * np.abs(np.cos(q)) ** 0.88
            lap = 0.010 * np.sin(q) * w.get("lean", 0)
            o = -w["thick"] / 2 + w["thick"] / 2 * hx * r + 0.0045 * np.sin(4 * a + ph[5]) + lap
            zz = cz + hh * np.sin(q) * (0.94 + 0.06 * r)
            P.append(np.stack([base[:, 0] * w["rx"] + out[:, 0] * o, base[:, 1] * w["rx"] + out[:, 1] * o, zz], 1))
        P = np.array(P)
        up = smooth(P[..., 2], cz.mean() - 0.05, cz.mean() + 0.06)
        k = w["neck"][0] + (w["neck"][1] - w["neck"][0]) * up
        W = b.weights(P.shape[:2], {bones[0]: 1 - k, bones[1]: k})
        u = np.linspace(w["u"][0], w["u"][1], pts) * iw
        idx = b.points(P, W).reshape(P.shape[:2])
        per = cols // repeats
        for r in range(pts - 1):
            for c in range(cols):
                d = (c + 1) % cols
                v0, v1 = (c % per) / per * ih, (c % per + 1) / per * ih
                b.face([idx[r, c], idx[r, d], idx[r + 1, d], idx[r + 1, c]],
                       [(u[r], v0), (u[r], v1), (u[r + 1], v1), (u[r + 1], v0)], "scarf", "scarf-ring",
                       (1 if c // per == 0 else (2 if c // per == repeats // 2 else 0)) if w.get("bake", True) else 0)


def front_depth(b, idx):
    """Depth of the front of a body grid: returns f(x, z) -> y."""
    P = b.arrays()[0][idx]
    cols = idx.shape[1]
    rows = np.concatenate([P[:, -(cols // 4):], P[:, :cols // 4 + 1]], 1)

    def f(x, z):
        y = [float(np.interp(x, r[:, 0], r[:, 1])) for r in rows]
        zz = [float(np.interp(x, r[:, 0], r[:, 2])) for r in rows]
        return float(np.interp(z, zz, y))
    return f


def neck_plug(b, centre, rx, ry, island, weights, cols=12, rise=0.022):
    """Closes the view into the collar from above. It lies inside the scarf."""
    a = np.arange(cols) / cols * 2 * np.pi
    c = np.asarray(centre, float)
    P = c + np.stack([rx * np.sin(a), -ry * np.cos(a), -rise * np.cos(a)], 1)
    idx = b.points(P, b.weights((cols,), weights))
    iw, ih = island
    uv = [(iw * (0.5 + 0.4 * np.sin(t)), ih * (0.5 - 0.28 * np.cos(t))) for t in a]
    b.fan(idx, c + vec(0, 0, 0.030), b.weights((1,), weights), uv, (iw / 2, ih / 2), "scarf", "scarf-ring", rep=0)


def scarf_floor(b, centre, rx, front, back, z, weights, cols=16, down=0.022):
    """Underside of the collar: closes the gap between scarf and shoulders for a view from below or behind.

    z: heights of the edge at the front, the sides and the back. The middle lies inside the neck of the top.
    """
    a = np.arange(cols) / cols * 2 * np.pi
    q = ring(rx, front, back, cols, 2.15)
    co = np.cos(a)
    zz = z[1] + (np.where(co > 0, z[0], z[2]) - z[1]) * co ** 2
    c = np.asarray(centre, float)
    W = b.weights((cols,), weights)
    idx = b.points(np.stack([q[:, 0], q[:, 1], zz], 1), W)
    # dark red: the grooves of the knit
    b.close(idx, (c[0], c[1], zz.mean() - down), W[:1], (0, 0, -1), "scarf-ring", "scarf", (30.0, 60.0), 14.0)


def scarf_knot(b, centre, size, tilt, island, weights, cols=12, rows=6, part="scarf-tail"):
    """Band pulled tight over the hanging end. size: half width, half depth, half height."""
    iw, ih = island
    a = np.arange(cols) / cols * 2 * np.pi
    e = np.sin(np.linspace(-np.pi / 2, np.pi / 2, rows + 1) * 0.96)
    P = []
    for q in e:
        r = np.clip(1 - abs(q) ** 2.6, 0, 1) ** 0.5
        crease = 1 - 0.13 * np.exp(-((q - 0.30 * np.sin(a) - 0.05) / 0.20) ** 2)
        x, y = np.sin(a) * size[0] * r * (1 + 0.10 * q), -np.cos(a) * size[1] * r * crease
        z = q * size[2] + 0.004 * np.sin(2 * a)
        P.append(np.stack([x * np.cos(tilt) - z * np.sin(tilt), y, x * np.sin(tilt) + z * np.cos(tilt)], 1))
    P = np.array(P) + np.asarray(centre)
    v = np.linspace(0.05, 0.62, rows + 1) * iw
    idx = b.points(P, b.weights(P.shape[:2], weights)).reshape(P.shape[:2])
    al = np.abs(np.mod(np.arange(cols + 1) + cols // 2, cols) - cols // 2) / cols * ih
    for r in range(rows):
        for c in range(cols):
            if abs(c + 0.5 - cols / 2) < 2 and r < rows - 2:                    # rear faces lie inside the scarf
                continue
            d = (c + 1) % cols
            b.face([idx[r, c], idx[r, d], idx[r + 1, d], idx[r + 1, c]],
                   [(v[r], al[c]), (v[r], al[c + 1]), (v[r + 1], al[c + 1]), (v[r + 1], al[c])], "scarf", part, 0)


def scarf_tail(b, path, width, thick, island, u_range, v_len, bones, joints, fringe=8, fringe_len=0.05, seed=13,
               rows=10, part="scarf-tail", slope=None):
    """Hanging end with folds that open towards the bottom, and a fringe. path: centre line, top first."""
    rng = np.random.default_rng(seed)
    iw, ih = island
    path = np.asarray(path, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    t = np.linspace(0, 1, rows)
    C = np.stack([curve(t * s[-1], s, path[:, k]) for k in range(3)], 1)
    tan = unit(np.gradient(C, axis=0))
    w = curve(t, width[0], width[1]) / 2
    # closed section: front face from -1 to 1, then back face
    kf = np.array([-1.0, -0.62, -0.2, 0.2, 0.62, 1.0])
    kb = np.array([0.55, -0.55])
    side = unit(np.cross(tan, vec(0, 1, 0)) * vec(1, 1, 1))
    side = np.where(side[:, :1] < 0, -side, side)
    if slope is not None:                                      # turn with the surface behind it
        side = side + np.stack([0 * t, curve(t * s[-1], s, slope), 0 * t], 1)
        side = unit(side - tan * (side * tan).sum(1, keepdims=True))
    out = unit(np.cross(side, tan))
    out = np.where(out[:, 1:2] > 0, -out, out)
    P = []
    for i in range(rows):
        gather = 1 - smooth(t[i], 0.1, 0.75)
        ff = thick / 2 * (1 + 0.5 * gather) * np.array([0.10, 0.95, 1.05, 1.0, 0.95, 0.10])
        ff = ff + (0.0075 * gather * smooth(t[i], 0.10, 0.40) + 0.0035) * np.cos(np.pi * 2.6 * kf + 0.6 + 0.7 * t[i])
        fb = -thick / 2 * np.array([1.0, 1.0])
        wob = 0.004 * np.sin(5 * t[i] + 1.0)
        pf = C[i] + side[i] * (kf * w[i])[:, None] + out[i] * (ff + wob)[:, None]
        pb = C[i] + side[i] * (kb * w[i])[:, None] + out[i] * (fb + wob)[:, None]
        P.append(np.concatenate([pf, pb]))
    P = np.array(P)
    n = P.shape[1]
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    ws = chain(d, joints, [0.030] * len(joints))
    W = b.weights((rows, n), {bone: np.repeat(v[:, None], n, 1) for bone, v in zip(bones, ws)})
    uu = np.concatenate([(kf + 1) / 2, [0.78, 0.22, 0.0]])
    U = (u_range[0] + (u_range[1] - u_range[0]) * uu) * iw
    V = ih * (1 - d / d[-1] * v_len)
    idx = b.grid(P, W, U[None, :], V[:, None], "scarf", part, wrap=True, flip=True, rep=0)
    last = idx[-1]
    uvl = [(U[k], V[-1]) for k in range(n)]
    b.fan(last, P[-1].mean(axis=0), W[-1][:1], uvl, (iw * 0.3, V[-1] + 4), "scarf", part, flip=True, rep=0)
    # fringe: four sided tassels
    fw, fh = b.fringe_island
    for j in range(fringe):
        k = -0.90 + 1.80 * j / (fringe - 1)
        root = C[-1] + side[-1] * k * w[-1] - tan[-1] * 0.006
        r = w[-1] / fringe * 0.86
        sway = side[-1] * rng.uniform(-0.005, 0.005) + out[-1] * rng.uniform(-0.003, 0.003)
        ln = fringe_len * rng.uniform(0.92, 1.06)
        rr = []
        for q, m in ((0.0, 0.85), (0.22, 0.95), (0.62, 1.02), (1.0, 0.80)):
            cen = root + tan[-1] * (ln * q + 0.003) + sway * q ** 1.5
            ang = np.radians([225, 315, 45, 135])
            rr.append([cen + side[-1] * np.cos(g) * r * m * 1.25 + out[-1] * np.sin(g) * r * m * 0.95 for g in ang])
        R = np.array(rr)
        Wf = b.weights((4, 4), {bones[-1]: 1})
        U4 = np.array([0, 1, 0, 1, 0]) * fw
        V4 = np.array([1, 0.78, 0.38, 0.0]) * fh
        fi = b.grid(R, Wf, U4[None, :], V4[:, None], "fringe", part, wrap=True, rep=0)
        b.face(fi[-1], [(0, 0), (fw, 0), (fw, 3), (0, 3)], "fringe", part, 0)
    return P


# ================================================================ sweater

def folds(x, z, lines):
    """Soft ridges in a flat layout. lines: x0, z0, x1, z1, width, height."""
    d = np.zeros(np.broadcast(x, z).shape)
    for x0, z0, x1, z1, w, h in lines:
        ex, ez = x1 - x0, z1 - z0
        t = np.clip(((x - x0) * ex + (z - z0) * ez) / (ex * ex + ez * ez), 0, 1)
        dist = np.hypot(x - x0 - t * ex, z - z0 - t * ez)
        d += h * np.exp(-(dist / w) ** 2) * (1 - 0.6 * np.abs(2 * t - 1) ** 3)
    return d


def sweater(b, table, z_rows, hem_drop, rib_rows, arm, islands, joints, hem_bones, cols=40, power=2.35, scale=1.0,
            fold_lines=(), hole=(0.690, 0.862), jitter=0.0):
    """Body of the sweater with armholes. Returns the armhole loops for sleeve().

    table: z, half width, front depth, back depth. z_rows: heights from the hem upwards, the first `rib_rows`
    belong to the ribbed hem. hem_drop: how far front and back hang lower than the sides at the hem.
    arm: (shoulder point, direction, normal). islands: (body w, h), (rib w, rib height used).
    """
    tb = np.array(table, float)
    a = np.arange(cols) / cols * 2 * np.pi
    zr = np.asarray(z_rows, float)
    P = []
    y0 = 0.005 * scale
    for i, z in enumerate(zr):
        rx, rf, rk = [float(curve(z, tb[:, 0], tb[:, k])) for k in (1, 2, 3)]
        q = ring(rx, rf, rk, cols, power)
        low = smooth(z, zr[0] + 0.16 * scale, zr[0])
        drop = hem_drop * low * (np.cos(a) ** 2)
        P.append(np.stack([q[:, 0], q[:, 1] + y0, np.full(cols, z) - drop], 1))
    P = np.array(P)
    # outward direction from the grid itself
    du = np.roll(P, -1, 1) - np.roll(P, 1, 1)
    dv = np.gradient(P, axis=0)
    n = unit(np.cross(du, dv))
    arc = np.repeat((np.minimum(a, 2 * np.pi - a) / np.pi)[None, :], len(zr), 0) * 0.54 * scale
    sidex = np.sign(np.sin(a))[None, :]
    d = np.zeros(P.shape[:2])
    for f in fold_lines:
        which = f[6] if len(f) > 6 else 0
        e = folds(arc, P[..., 2], [(f[0] * 0.54 * scale, f[1] * scale, f[2] * 0.54 * scale, f[3] * scale, f[4] * scale, f[5] * scale)])
        d += e if which == 0 else e * (sidex == which)
    roll = np.zeros(len(zr))
    roll[:2] = (-0.0100 * scale, -0.0015 * scale)
    P = P + n * (d + roll[:, None])[..., None]
    z = P[..., 2]
    x = P[..., 0]
    # ---- weights
    W = body_weights(b, P, arm, joints, hem_bones, scale)
    # ---- texture
    v = row_lengths(P)
    (iw, ih), (rw, rh) = islands
    zz = zigzag(cols, 4)
    quarter = cols // 4

    def rep(r, c):
        return 1 if c // quarter == 3 else (2 if c // quarter == 1 else 0)
    idx = b.points(P, W).reshape(P.shape[:2])
    vr = v[:rib_rows + 1] / v[rib_rows] * rh
    b.quads(idx[:rib_rows + 1], zz[None, :] * rw, vr[:, None], "rib", "sweater-hem", wrap=True, rep=rep)
    vb = (v[rib_rows:] - v[rib_rows]) / (v[-1] - v[rib_rows]) * ih
    rows = np.arange(rib_rows, len(zr))
    zz_rows = zr[rows]
    r0, r1 = int(np.argmin(np.abs(zz_rows - hole[0]))), int(np.argmin(np.abs(zz_rows - hole[1])))
    cl = quarter
    half = 2

    def keep(r, c):
        for m in (cl, cols - cl):
            if r0 <= r < r1 and m - half <= c < m + half:
                return False
        return True
    b.quads(idx[rib_rows:], zz[None, :] * iw, vb[:, None], "sweater", "sweater", wrap=True, rep=rep, keep=keep)
    # inside of the hem
    inner = P[0] - n[0] * 0.010 * scale + vec(0, 0, 0.030 * scale)
    ii = b.points(inner, W[1])
    b.quads(np.stack([ii, idx[0]]), zz[None, :] * rw, np.array([rh * 0.6, 0])[:, None], "rib",
            "sweater-hem", wrap=True, rep=0)
    # lining: without it the view under the hem goes through the body
    b.close(ii, (0, y0, J_mid(joints)), b.weights((1,), {"hips": 1}), (0, 0, -1), "sweater-hem")
    # armhole loops: start at the top, over the front, to the bottom, back up
    loops = {}
    g = idx[rib_rows:]
    m = cl
    left = ([g[r1, m], g[r1, m - 1], g[r1, m - 2]] + [g[r, m - 2] for r in range(r1 - 1, r0, -1)]
            + [g[r0, m - 2], g[r0, m - 1], g[r0, m], g[r0, m + 1], g[r0, m + 2]]
            + [g[r, m + 2] for r in range(r0 + 1, r1)] + [g[r1, m + 2], g[r1, m + 1]])
    m = cols - cl
    right = ([g[r1, m], g[r1, m + 1], g[r1, m + 2]] + [g[r, m + 2] for r in range(r1 - 1, r0, -1)]
             + [g[r0, m + 2], g[r0, m + 1], g[r0, m], g[r0, m - 1], g[r0, m - 2]]
             + [g[r, m - 2] for r in range(r0 + 1, r1)] + [g[r1, m - 2], g[r1, m - 1]])
    loops[1], loops[-1] = np.array(left), np.array(right)
    near = g[max(r0 - 1, 0):min(r1 + 2, len(g)), :]
    pick = [near[:, (cl + k) % cols] for k in range(-3, 4)] + [near[:, (cols - cl + k) % cols] for k in range(-3, 4)]
    return loops, np.concatenate(pick), idx


def J_mid(J):
    """Height of the lining in the middle: hidden between the legs."""
    return J["upper-leg-l"][2] - 0.020


def arm_share(P, arm, scale=1.0):
    """How much a point of the body follows the arm, and its position along the arm."""
    S, d, n = arm
    p = np.array(P, float)
    p[..., 0] = np.abs(p[..., 0])
    q, m = (p - S) @ d, (p - S) @ n
    share = smooth(q, -0.070 * scale, 0.070 * scale) * smooth(m, -0.086 * scale, 0.010 * scale)
    return share, q


def body_weights(b, P, arm, J, hem_bones, scale=1.0):
    z, x, y = P[..., 2], P[..., 0], P[..., 1]
    hips, spine, chest, neck = chain(z, [J["spine"][2], J["chest"][2], J["neck"][2] + 0.03 * scale],
                                     [0.055 * scale, 0.055 * scale, 0.03 * scale])
    share, q = arm_share(P, arm, scale)
    upper = smooth(q, -0.03 * scale, 0.055 * scale)
    lft = (x > 0)
    W = b.weights(P.shape[:-1], {"spine": spine * (1 - share), "chest": chest * (1 - share), "neck": neck * (1 - share)})
    for s, m in (("l", lft), ("r", ~lft)):
        W[..., b.index["shoulder-" + s]] += share * (1 - upper) * m
        W[..., b.index["upper-arm-" + s]] += share * upper * m
    # hem: from the hips to the two nearest hem bones
    hz = J["hem-front-l"][2]
    k = smooth(z, hz + 0.005 * scale, hz - 0.085 * scale) * 0.96
    ang = np.arctan2(x, -(y - 0.005 * scale))
    names = hem_bones
    at = np.array([np.arctan2(J[n][0], -(J[n][1] - 0.005 * scale)) for n in names])
    order = np.argsort(at)
    names, at = [names[i] for i in order], at[order]
    W[..., b.index["hips"]] += hips * (1 - k) * (1 - share)
    ext = np.concatenate([[at[-1] - 2 * np.pi], at, [at[0] + 2 * np.pi]])
    enam = [names[-1]] + names + [names[0]]
    for i in range(len(ext) - 1):
        m = (ang >= ext[i]) & (ang < ext[i + 1])
        t = (ang - ext[i]) / (ext[i + 1] - ext[i])
        t = t * 0.5 + smooth(t, 0, 1) * 0.5
        W[..., b.index[enam[i]]] += hips * k * (1 - t) * m
        W[..., b.index[enam[i + 1]]] += hips * k * t * m
    return W


def sleeve(b, side, loop, J, r, cuff_r, islands, scale=1.0, join=0.135, seed=17):
    """Sleeve from the armhole to a folded cuff over the wrist. The loop has an even number of points.

    islands: (sleeve w, h), (rib w used, rib height used).
    """
    sfx = "-l" if side > 0 else "-r"
    S, E, H = [np.array(J[n + "-l"]) for n in ("upper-arm", "lower-arm", "hand")]
    l1, l2 = np.linalg.norm(E - S), np.linalg.norm(H - E)
    d1, d2 = unit(E - S), unit(H - E)
    n = len(loop)
    half = n // 2
    th = np.arange(n) / n * 2 * np.pi                          # 0 outer line, then the front
    front = vec(0, -1, 0)
    allP = b.arrays()[0]
    B = allP[loop] * vec(side, 1, 1)
    L = l1 + l2
    k = scale

    def centre(s):
        s = np.asarray(s, float)
        bend = 0.02 * k
        t = smooth(s, l1 - bend, l1 + bend)
        p = np.where(s[..., None] < l1, S + d1 * s[..., None], E + d2 * (s[..., None] - l1))
        return p, unit(d1 * (1 - t)[..., None] + d2 * t[..., None])

    def tube(s, rad):
        c, d = centre(np.array(s))
        up = unit(np.cross(front, d)) * -1
        up = up if up[2] > 0 else -up
        f = unit(np.cross(d, up))
        f = f if f[1] < 0 else -f
        return c + (np.cos(th)[:, None] * up + np.sin(th)[:, None] * f) * np.asarray(rad)[..., None] * np.ones((n, 1)), d

    def radius(s):
        base = r * float(curve(s, [0, 0.10 * k, l1, 0.27 * k, L - 0.045 * k, L - 0.021 * k], [1.10, 1.06, 0.97, 1.00, 1.10, 0.95]))
        inner = np.clip(np.cos(th - np.radians(80)), 0, 1)      # bend side: front
        w = np.zeros(n)
        for at, h, wd in ((l1 - 0.030 * k, 0.0060, 0.014), (l1 + 0.004 * k, -0.0075, 0.012), (l1 + 0.034 * k, 0.0055, 0.014),
                          (l1 + 0.078 * k, -0.0040, 0.016)):
            w += h * k * np.exp(-((s - at - 0.010 * k * np.sin(th + at * 40)) / (wd * k)) ** 2) * (0.30 + 0.90 * inner)
        w += 0.0040 * k * np.sin(3 * th + s * 60) * smooth(s, L - 0.12 * k, L - 0.05 * k)
        return base + w

    rows, sp = [], []
    R0, d0 = tube(join * k, radius(join * k))
    dist = np.linalg.norm(R0 - B, axis=1)[:, None]
    t0 = unit(d0 * 0.8 + unit(B - (S + d0 * 0.0)) * vec(0.5, 0.5, 0.25))
    for t in (0.27, 0.52, 0.76):
        h00, h10, h01, h11 = 2 * t ** 3 - 3 * t * t + 1, t ** 3 - 2 * t * t + t, -2 * t ** 3 + 3 * t * t, t ** 3 - t * t
        rows.append(h00 * B + h10 * dist * t0 * 0.9 + h01 * R0 + h11 * dist * d0 * 0.9)
        sp.append(None)
    ss = [join * k, l1 - 0.018 * k, l1, l1 + 0.018 * k, l1 + 0.040 * k, l1 + 0.068 * k, l1 + 0.100 * k, L - 0.042 * k, L - 0.021 * k]
    for s in ss:
        rows.append(tube(s, radius(s))[0])
    P = np.array(rows)
    full = np.concatenate([B[None], P])
    v = row_lengths(full)
    (iw, ih), (rw, rh) = islands
    U = np.concatenate([np.arange(half + 1), np.arange(half - 1, -1, -1)]) / half * iw
    V = ih * (1 - v / v[-1])
    # weights
    arm = (S, d1, unit(np.cross(front, d1)) * (1 if np.cross(front, d1)[2] > 0 else -1))
    q = (P - S) @ d1
    s_all = np.where(q < l1, q, l1 + (P - E) @ d2)
    share, _ = arm_share(P, arm, scale)
    blend = np.array([smooth(v[i + 1] / v[4], 0.05, 0.95) for i in range(len(P))])[:, None]
    share = np.maximum(share, blend)
    up = smooth(q, -0.03 * scale, 0.055 * scale)
    low = smooth(s_all, l1 - 0.042 * k, l1 + 0.042 * k)
    W = b.weights(P.shape[:2], {"chest": 1 - share, "shoulder" + sfx: share * (1 - up),
                                "upper-arm" + sfx: share * up * (1 - low), "lower-arm" + sfx: share * up * low})
    M = vec(side, 1, 1)
    idx = np.concatenate([np.asarray(loop)[None], b.points(P * M, W).reshape(P.shape[:2])])

    def rep1(r_, c):
        return 1 if (side > 0 and c < half) else (2 if (side < 0 and c >= half) else 0)
    b.sleeve_end = set(int(v) for v in idx[-1]) | getattr(b, "sleeve_end", set())
    flip = side > 0
    b.quads(idx[::-1], U[None, :], V[::-1][:, None], "sleeve", "sleeve", wrap=True, flip=flip, rep=rep1)
    # cuff: comes out of the sleeve, folds over, ends inside
    prof = [(L - 0.0240 * k, 0.78 * r), (L - 0.030 * k, cuff_r * 0.965), (L - 0.018 * k, cuff_r * 1.01), (L + 0.008 * k, cuff_r * 1.0),
            (L + 0.024 * k, cuff_r * 0.95), (L + 0.026 * k, cuff_r * 0.80), (L + 0.004 * k, cuff_r * 0.72)]
    Q = []
    for i, (s, rad) in enumerate(prof):
        wob = 1 + (0.020 * np.sin(2 * th + 1) + 0.012 * np.sin(3 * th + 2)) * (0 < i < 5)
        Q.append(tube(s, rad * wob)[0])
    Q = np.array(Q)
    lw = smooth(np.array([p[0] for p in prof]), L - 0.010 * k, L + 0.050 * k)[:, None] * 0.55
    WQ = b.weights(Q.shape[:2], {"lower-arm" + sfx: 1 - lw, "hand" + sfx: lw})
    vq = row_lengths(Q)
    Uq = np.concatenate([np.arange(half + 1), np.arange(half - 1, -1, -1)]) / half * rw
    qi = b.points(Q * M, WQ).reshape(Q.shape[:2])
    b.quads(qi[::-1], Uq[None, :], (rh * (1 - vq / vq[-1]))[::-1][:, None], "rib", "sleeve-cuff", wrap=True, flip=flip, rep=0)
    c_end, d_end = centre(np.array(L - 0.004 * k))
    b.close(qi[-1], c_end * M, WQ[-1, :1], d_end * M, "sleeve-cuff")
    return idx


def mitten(b, side, J, tip, half_w, half_t, island, thumb, scale=1.0, cols=16):
    """Knitted mitten with a thumb pointing forward."""
    sfx = "-l" if side > 0 else "-r"
    H, E = np.array(J["hand-l"]), np.array(J["lower-arm-l"])
    T = np.array(tip)
    d = unit(T - H)
    L = np.linalg.norm(T - H)
    front = vec(0, -1, 0)
    up = unit(np.cross(d, front))
    up = up if up[2] > 0 else -up
    f = unit(front - d * (front @ d))
    M = vec(side, 1, 1)
    th = np.arange(cols) / cols * 2 * np.pi
    half = cols // 2
    st = np.array([-0.10, 0.08, 0.24, 0.42, 0.60, 0.755, 0.875, 0.955])
    ww = half_w * np.array([0.62, 0.69, 0.86, 1.0, 1.00, 0.895, 0.70, 0.44])
    tt = half_t * np.array([0.66, 0.73, 0.89, 1.0, 1.00, 0.900, 0.70, 0.44])
    P = []
    for s, w, t in zip(st, ww, tt):
        c = H + d * L * s + up * (-0.006 * scale * np.sin(np.pi * np.clip(s, 0, 1)))
        co, si = np.cos(th), np.sin(th)
        e = 0.90
        P.append(c + (np.sign(co) * np.abs(co) ** e)[:, None] * up * t + (np.sign(si) * np.abs(si) ** e)[:, None] * f * w)
    P = np.array(P)
    iw, ih = island
    v = row_lengths(P)
    total = v[-1] + L * 0.10
    U = np.concatenate([np.arange(half + 1), np.arange(half - 1, -1, -1)]) / half * iw
    V = v / total * ih
    s_along = (P - H) @ d
    hw = smooth(s_along, -0.030 * scale, 0.026 * scale)
    W = b.weights(P.shape[:2], {"hand" + sfx: hw, "lower-arm" + sfx: 1 - hw})
    flip = side < 0
    rep = (lambda r, c: 1 if c < half else 0) if side > 0 else (lambda r, c: 2 if c >= half else 0)
    idx = b.grid(P * M, W, U[None, :], V[:, None], "mitten", "mitten", wrap=True, flip=flip, rep=rep)
    we = b.weights((1,), {"hand" + sfx: 1})
    b.fan(idx[-1], (H + d * L) * M, we, [(U[i], V[-1]) for i in range(cols)], (iw / 2, ih), "mitten", "mitten", flip=flip, rep=0)
    # thumb
    tl, tr = thumb
    base = H + d * L * 0.34 + f * half_w * 0.62 - up * half_t * 0.18
    td = unit(d * 0.72 + f * 0.86 - up * 0.10)
    sd = unit(np.cross(td, up))
    sd = sd if sd @ f > 0 else -sd
    uu = unit(np.cross(sd, td))
    uu = uu if uu @ up > 0 else -uu
    n = 8
    a = np.arange(n) / n * 2 * np.pi
    Q = []
    for s, r in ((0.0, 1.02), (0.36, 1.05), (0.70, 0.98), (0.92, 0.62)):
        c = base + td * tl * s + d * tl * 0.10 * s * s
        Q.append(c + (np.cos(a)[:, None] * uu + np.sin(a)[:, None] * sd) * tr * r)
    Q = np.array(Q)
    Uq = np.array([0, 1, 2, 3, 4, 3, 2, 1, 0]) / 4 * iw * 0.38 + iw * 0.31
    Vq = np.array([0.10, 0.27, 0.43, 0.53]) * ih
    WQ = b.weights(Q.shape[:2], {"hand" + sfx: 1})
    qi = b.grid(Q * M, WQ, Uq[None, :], Vq[:, None], "mitten", "mitten", wrap=True, flip=flip, rep=0)
    b.fan(qi[-1], (base + td * tl * 1.02 + d * tl * 0.10) * M, we, [(Uq[i], Vq[-1]) for i in range(n)],
          (iw / 2, Vq[-1] + 5), "mitten", "mitten", flip=flip, rep=0)


# ================================================================ legs

def trousers(b, J, r, pelvis, top, crotch, bottom, island, scale=1.0, cols=16, rows_leg=None):
    """Both legs and the hidden hips. The parts of the two legs above the crotch share the centre line."""
    k = scale
    X = J["upper-leg-l"][0]
    knee = J["lower-leg-l"]
    iw, ih = island
    th = np.arange(cols) / cols * 2 * np.pi                    # 0 front, 90 outside, 270 inside
    q = cols // 4
    rows = []
    zs = rows_leg
    prx, pry = pelvis
    for z in zs:
        yc = float(curve(z, [knee[2] * 0.6, knee[2], J["upper-leg-l"][2]], [knee[1] + 0.026, knee[1], J["upper-leg-l"][1]]))
        base = r * float(curve(z, [bottom, 0.200 * k, 0.222 * k, 0.245 * k, 0.262 * k, 0.32 * k, crotch],
                               [1.14, 1.18, 1.15, 1.07, 1.03, 1.10, 1.32]))
        w = np.zeros(cols)
        for at, h, wd, ph in ((0.232, 0.0065, 0.011, 0.4), (0.258, -0.0060, 0.012, 2.2), (0.284, 0.0045, 0.013, 3.6), (0.330, -0.003, 0.016, 1.0)):
            w += h * k * np.exp(-((z - at * k - 0.007 * k * np.sin(th + ph)) / (wd * k)) ** 2) * (0.35 + 0.75 * np.sin(th + ph * 2))
        rad = base + w
        leg = np.stack([X + rad * np.sin(th), yc - rad * np.cos(th)], 1)
        if z >= crotch - 1e-6:
            u = smooth(z, crotch, crotch + 0.05 * k)
            rx = (X + r * 1.32) + (prx - (X + r * 1.32)) * u
            ry = r * 1.36 + (pry - r * 1.36) * u
            e = np.zeros((cols, 2))
            ang = {}
            half_n = 3 * q                                      # segments from the front centre to the back centre
            for i in range(half_n + 1):
                c = (i - q // 2) % cols
                g = np.pi * i / half_n
                e[c] = (rx * np.sin(g) ** 0.9, 0.005 * k - ry * np.cos(g))
            inner = [(half_n - q // 2 + j) % cols for j in range(1, cols - half_n)]
            for j, c in enumerate(inner):
                f = (j + 1) / (len(inner) + 1)
                e[c] = (0.0, 0.005 * k + ry * np.cos(np.pi * f))
            leg = e
        rows.append(np.concatenate([leg, np.full((cols, 1), z)], 1))
    P = np.array(rows)
    zero = P[..., 0] < 1e-9
    P[zero, 0] = 0
    v = row_lengths(P)
    U = np.abs(np.mod(np.arange(cols + 1) - q + cols // 2, cols) - cols // 2) / (cols // 2) * iw
    V = v / v[-1] * ih
    first = {}
    for side in (1, -1):
        sfx = "-l" if side > 0 else "-r"
        z, x = P[..., 2], P[..., 0]
        kn = smooth(z, knee[2] + 0.045 * k, knee[2] - 0.045 * k)
        hj = J["upper-leg-l"][2]
        leg = smooth(z, hj + 0.035 * k, hj - 0.060 * k)
        mid = 0.5 + 0.5 * smooth(x, 0.0, 0.045 * k)
        W = b.weights(P.shape[:2], {"hips": 1 - leg, "upper-leg" + sfx: leg * (1 - kn) * mid, "lower-leg" + sfx: leg * kn * mid,
                                    "upper-leg" + ("-r" if side > 0 else "-l"): leg * (1 - kn) * (1 - mid)})
        idx = b.points(P * vec(side, 1, 1), W).reshape(P.shape[:2])
        if side > 0:
            first = idx
        else:
            idx = np.where(zero, first, idx)

        def keep(r_, c):
            d = (c + 1) % cols
            return not (zero[r_, c] and zero[r_, d] and zero[r_ + 1, c] and zero[r_ + 1, d])
        rep = (lambda r_, c: 1 if q <= c < 3 * q else 0) if side > 0 else (lambda r_, c: 0 if q <= c < 3 * q else 2)
        b.quads(idx, U[None, :], V[:, None], "trousers", "trousers", wrap=True, flip=side < 0, rep=rep, keep=keep)


def shoe_outline(n, y0, y1, half, heel=0.80, power=2.5):
    """Plan of a round toed boot: n points, first at the toe, then the outer side, heel, inner side."""
    m = 1200
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    cy, ly = (y0 + y1) / 2, (y1 - y0) / 2
    c, s = np.cos(a), np.sin(a)
    y = cy - ly * np.sign(c) * np.abs(c) ** (2 / power)
    w = half * curve(y, [y0, y0 + ly * 0.7, cy, y1 - ly * 0.35, y1], [1.0, 1.0, 0.93, heel + 0.03, heel])
    x = w * np.sign(s) * np.abs(s) ** (2 / power)
    x, y = np.append(x, x[0]), np.append(y, y[0])
    d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    t = np.linspace(0, d[-1], n, endpoint=False)
    return np.stack([np.interp(t, d, x), np.interp(t, d, y)], 1)


def boot(b, side, J, half, y0, y1, sole, cuff, shaft_r, islands, scale=1.0, cols=20, cuff_part="boot-cuff"):
    """Winter boot: rubber sole, leather upper with a full toe, rolled cuff.

    cuff: z0, z1, radius. islands: dict with "boot", "sole", "tread", "cuff" sizes in texels.
    Returns the lower and upper loops of the cuff for a fur fringe.
    """
    sfx = "-l" if side > 0 else "-r"
    k = scale
    X = J["foot-l"][0]
    ank = J["foot-l"]
    M = vec(side, 1, 1)
    hc = cols // 2
    fold = np.concatenate([np.arange(hc + 1), np.arange(hc - 1, -1, -1)]) / hc
    base = shoe_outline(cols, y0, y1, half)
    flip = side < 0
    rep = (lambda r, c: 1 if c < hc else 0) if side > 0 else (lambda r, c: 2 if c >= hc else 0)

    def weigh(P):
        z, y = P[..., 2], P[..., 1]
        toe_y = J["toe-l"][1]
        up = smooth(z, ank[2] - 0.020 * k, ank[2] + 0.062 * k)
        toe = smooth(y, toe_y + 0.030 * k, toe_y - 0.026 * k) * (1 - up)
        return b.weights(P.shape[:-1], {"lower-leg" + sfx: up, "toe" + sfx: toe, "foot" + sfx: (1 - up) * (1 - toe)})

    def at(xy, z):
        return np.stack([X + xy[:, 0], xy[:, 1], np.broadcast_to(z, (len(xy),))], 1)
    # sole
    cen = vec(0, (y0 + y1) / 2)
    inset = lambda m: cen + (base - cen) * m
    rows = [at(inset(0.955), 0.0), at(inset(1.0), 0.006 * k), at(inset(1.0), sole * 0.80), at(inset(0.920), sole)]
    P = np.array(rows)
    v = row_lengths(P)
    iw, ih = islands["sole"]
    idx = b.grid(P * M, weigh(P), fold[None, :] * iw, (v / v[-1] * ih)[:, None], "sole", "boot-sole", wrap=True, flip=flip, rep=rep)
    tw, tht = islands["tread"]
    tuv = [(abs(p[0]) / half * tw, (p[1] - y0) / (y1 - y0) * tht) for p in inset(0.955)]
    Pc = np.array([[X, (y0 + y1) / 2, 0.0]])
    # two centre points keep the bend at the toes clean
    ty = J["toe-l"][1]
    b.fan(idx[0], (Pc * M)[0], weigh(Pc), tuv, (0, tht * ((y0 + y1) / 2 - y0) / (y1 - y0)), "tread", "boot-sole", flip=not flip, rep=0)
    # upper
    shaft = ring(shaft_r, shaft_r * 1.02, shaft_r * 1.02, cols, 2.0)
    shaft = np.stack([shaft[:, 0], shaft[:, 1] + ank[1] - 0.004 * k], 1)
    lev = [(sole * 0.93, 0.0, 0.945, 0), (sole + 0.012 * k, 0.0, 0.985, 0), (sole + 0.030 * k, 0.06, 0.985, 0), (sole + 0.047 * k, 0.24, 0.95, 0.0),
           (sole + 0.062 * k, 0.56, 0.93, 0), (sole + 0.080 * k, 0.86, 0.95, 0), (sole + 0.100 * k, 1.0, 1.0, 0), (cuff[0] + 0.012 * k, 1.0, 1.0, 0)]
    P = []
    for i, (z, t, m, _) in enumerate(lev):
        xy = inset(m) * (1 - t) + shaft * t
        toe = np.clip((ank[1] - 0.03 * k - xy[:, 1]) / (0.10 * k), 0, 1)
        zz = z + 0.010 * k * np.sin(np.pi * np.clip(t * 1.2, 0, 1)) * toe
        # ankle creases
        cr = 0.0045 * k * np.exp(-((z - (sole + 0.074 * k)) / (0.012 * k)) ** 2) - 0.0030 * k * np.exp(-((z - (sole + 0.092 * k)) / (0.008 * k)) ** 2)
        nn = unit(xy - vec(0, ank[1]))
        P.append(at(xy + nn * cr, 0) + np.stack([0 * zz, 0 * zz, zz], 1))
    P = np.array(P)
    d = np.concatenate([np.zeros((1, cols)), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), axis=0)])
    iw, ih = islands["boot"]
    dens = ih / d[-1].max()
    V = np.concatenate([d, d[:, :1]], 1) * dens
    idx = b.grid(P * M, weigh(P), fold[None, :] * iw, V, "boot", "boot", wrap=True, flip=flip, rep=rep)
    b.boot_uv = (P, fold * iw, V)
    # cuff
    z0, z1, cr = cuff
    h = z1 - z0
    prof = [(0.76, 0.12), (0.96, 0.0), (1.0, 0.30), (1.0, 0.68), (0.93, 0.98), (0.66, 0.86)]
    th = np.arange(cols) / cols * 2 * np.pi
    P = []
    cy = ank[1] - 0.004 * k
    for m, t in prof:
        rr = cr * m * (1 + 0.012 * np.sin(3 * th + 1) + 0.010 * np.sin(5 * th))
        P.append(np.stack([X + rr * np.sin(th), cy - rr * 1.02 * np.cos(th), z0 + h * t + 0.002 * k * np.sin(2 * th + 1) + 0 * th], 1))
    P = np.array(P)
    W = b.weights(P.shape[:2], {"lower-leg" + sfx: 1})
    iw, ih = islands["cuff"]
    v = row_lengths(P)
    b.grid(P * M, W, zigzag(cols, 4)[None, :] * iw, (v / v[-1] * ih)[:, None], "boot-cuff", cuff_part, wrap=True, flip=flip,
           rep=(lambda r, c: 1 if c < cols // 4 else 0) if side > 0 else (lambda r, c: 2 if cols // 2 <= c < cols * 3 // 4 else 0))
    return P * M, W
