"""Parts kit for the village buildings: timber, log, board and stone walls, windows, doors,
roofs, snow, icicles, light strings. Everything is written straight into vertex arrays.

A Kit collects one building in local coordinates (front = -Y, ground = z 0) and places it in the
village. Every part carries uv0, col, lm-density and a crease angle.
"""
import math
import zlib

import bpy
import numpy as np
from mathutils import Vector, noise

import materials

UP = np.array([0.0, 0.0, 1.0])
REGIONS = materials.glow_regions()
SHADED = ("wood", "stone", "plaster", "metal")  # materials that take ground stain and eave shade


def arr(*v):
    return np.array(v, dtype=float)


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / max(np.linalg.norm(v), 1e-9)


def lerp(a, b, t):
    return a + (b - a) * t


def wob(x, y=0.0, z=0.0):
    """Smooth noise in about -1..1."""
    return noise.noise(Vector((float(x), float(y), float(z)))) * 1.6


def tri_wave(t):
    t = np.asarray(t, dtype=float) % 2.0
    return np.where(t > 1, 2 - t, t)


def smooth(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


class Frame:
    """Wall coordinates: a along the wall, c up, d outwards."""

    def __init__(self, o, a, n, c=(0, 0, 1)):
        self.o, self.a, self.n, self.c = (np.asarray(v, dtype=float) for v in (o, a, n, c))

    def pt(self, a, c, d=0.0):
        return self.o + self.a * a + self.c * c + self.n * d

    def moved(self, a=0.0, c=0.0, d=0.0):
        return Frame(self.pt(a, c, d), self.a, self.n, self.c)


def box_frames(w, d, cx=0.0, cy=0.0, z=0.0):
    """Frames of the four walls of a box; a runs to the right when looking at the wall from outside."""
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - d / 2, cy + d / 2
    return {
        "front": Frame((x0, y0, z), (1, 0, 0), (0, -1, 0)),
        "right": Frame((x1, y0, z), (0, 1, 0), (1, 0, 0)),
        "back": Frame((x1, y1, z), (-1, 0, 0), (0, 1, 0)),
        "left": Frame((x0, y1, z), (0, -1, 0), (-1, 0, 0)),
    }


class Buffer:
    def __init__(self):
        self.v, self.f, self.uv, self.col, self.den, self.crease = [], [], [], [], [], []
        self.n = 0


class Roof:
    """Roof surface over (s, t): s along the ridge, t across it. Sides are +1 and -1 of t."""

    def __init__(self, origin, sdir, tdir, zr, sides, s0, s1, hips=(), th=0.16):
        self.o = arr(origin[0], origin[1], 0.0)
        self.S, self.T = arr(*sdir, 0.0), arr(*tdir, 0.0)
        self.zr, self.sides, self.s0, self.s1, self.hips, self.th = zr, sides, s0, s1, hips, th

    def z(self, s, t):
        run, slope = self.sides[1 if t >= 0 else -1]
        z = self.zr - abs(t) * slope
        for at, z0, k in self.hips:  # the hip plane rises from z0 at s = at, away from the gable
            z = min(z, z0 + abs(s - at) * k)
        return z

    def pt(self, s, t, dz=0.0):
        p = self.o + self.S * s + self.T * t
        p[2] = self.z(s, t) + dz
        return p

    def normal(self, s, t):
        e = 0.02
        t = t if abs(t) > 2 * e else 2 * e * (1 if t >= 0 else -1)
        ds = (self.z(s + e, t) - self.z(s - e, t)) / (2 * e)
        dt = (self.z(s, t + e) - self.z(s, t - e)) / (2 * e)
        return unit(UP - self.S * ds - self.T * dt)

    def under(self, x, y):
        """Height of the underside over a local point."""
        p = arr(x, y, 0) - self.o
        return self.z(float(p @ self.S), float(p @ self.T)) - self.th


class Kit:
    def __init__(self, name, x, y, tones):
        self.name = name
        self.rng = np.random.default_rng(zlib.crc32(name.encode()))
        self.pos = arr(x, y, 0.0)
        self.angle = math.atan2(-x, y)  # turns local -Y towards the plaza centre
        c, s = math.cos(self.angle), math.sin(self.angle)
        self.R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        self.tones = tones
        self.buf = {}
        self.lights, self.empties, self.colliders, self.nodes = [], [], [], []
        self.eaves = []  # callables (x, y) -> underside height, used to shade walls below roofs
        self.seed = float(self.rng.uniform(0, 100))
        self.bulb_backs = True  # close the back of the string bulbs

    # ------------------------------------------------------------ basics
    def world(self, p):
        return np.asarray(p, dtype=float) @ self.R.T + self.pos

    def r(self, a=1.0, b=None):
        return float(self.rng.uniform(-a, a) if b is None else self.rng.uniform(a, b))

    def tone(self, name, spread=0.12):
        """A named base tone with a random change of lightness and warmth."""
        base = np.asarray(self.tones[name] if isinstance(name, str) else name, dtype=float)
        k = 1 + self.r(spread)
        warm = self.r(spread * 0.35)
        return np.clip(base * k * arr(1 + warm, 1, 1 - warm), 0, 1)

    def shade(self, mat, p):
        """Ground stain, damp blotches and the darkness below the eaves."""
        k = 1.0
        if mat in SHADED:
            k -= 0.36 * math.exp(-max(p[2], 0) / 0.42)
            k *= 1 + 0.10 * wob(p[0] * 0.7 + self.seed, p[1] * 0.7, p[2] * 0.9)
            for under in self.eaves:
                gap = under(p[0], p[1]) - p[2]
                if -0.4 < gap < 1.1:
                    k *= 1 - 0.34 * (1 - smooth(0.05, 1.1, gap))
                    break
        return k

    def patch(self, mat, P, uv, col, crease=40, out=None, center=None, shade=True, dens=None, flip=False):
        """Grid of quads P[n][m]. out is a direction, center a point (or one per row) to face away from."""
        P, uv = np.asarray(P, dtype=float), np.asarray(uv, dtype=float)
        n, m = P.shape[:2]
        col = np.asarray(col, dtype=float)
        if col.ndim == 1:
            col = np.broadcast_to(col, (n, m, 3))
        flat = P.reshape(-1, 3)
        _, first, index = np.unique(np.round(flat, 4), axis=0, return_index=True, return_inverse=True)
        index = index.reshape(-1)
        faces, corners = [], []
        for i in range(n - 1):
            for j in range(m - 1):
                loop = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                ids, keep = [], []
                for a, b in loop:
                    k = int(index[a * m + b])
                    if k not in ids:
                        ids.append(k)
                        keep.append((a, b))
                if len(ids) >= 3:
                    pts = flat[first[ids]]
                    area = sum(np.linalg.norm(np.cross(pts[q] - pts[0], pts[q + 1] - pts[0])) for q in range(1, len(ids) - 1))
                    if area > 2e-6:
                        faces.append(ids)
                        corners.append(keep)
        if not faces:
            return
        score = 0.0
        for ids, keep in zip(faces, corners):
            q = flat[first[ids]]
            nr = sum((np.cross(q[k] - q[0], q[k + 1] - q[0]) for k in range(1, len(q) - 1)), np.zeros(3))
            if out is not None:
                score += nr @ np.asarray(out, dtype=float)
            else:
                c = np.asarray(center, dtype=float)
                if c.ndim == 2:
                    c = (c[min(k[0] for k in keep)] + c[max(k[0] for k in keep)]) / 2
                score += nr @ (q.mean(0) - c)
        if (score < 0) != flip:
            faces = [f[::-1] for f in faces]
            corners = [c[::-1] for c in corners]
        ks = np.array([self.shade(mat, p) for p in flat]) if shade else np.ones(len(flat))
        self._add(mat, flat[first], faces,
                  [[uv[a, b] for a, b in c] for c in corners],
                  [[np.clip(col[a, b] * ks[a * m + b], 0, 1) for a, b in c] for c in corners], crease, dens)

    def _add(self, mat, verts, faces, uvs, cols, crease, dens=None):
        b = self.buf.setdefault(mat, Buffer())
        b.v.append(np.asarray(verts, dtype=float))
        for f, u, c in zip(faces, uvs, cols):
            b.f.append([k + b.n for k in f])
            b.uv.extend(u)
            b.col.extend(c)
            b.den.append(dens)
            b.crease.append(crease)
        b.n += len(verts)

    def flat_uv(self, mat, P, u_dir, v_dir):
        """Planar mapping in metres with a random start."""
        P = np.asarray(P, dtype=float)
        s = materials.TILE[mat]
        o = self.rng.uniform(0, 1, 2)
        return np.stack([P @ np.asarray(u_dir, float) / s + o[0], P @ np.asarray(v_dir, float) / s + o[1]], -1)

    def wood_uv(self, length, frac, gaps=False):
        """u from metres along the grain, v from 0..1 across a single board of the texture."""
        k, o = int(self.rng.integers(materials.WOOD_PLANKS)), self.r(0, 1)
        e = 0.0 if gaps else 0.10
        length, frac = np.broadcast_arrays(np.asarray(length, float), np.asarray(frac, float))
        return np.stack([length / materials.TILE["wood"] + o, (k + e + frac * (1 - 2 * e)) / materials.WOOD_PLANKS], -1)

    def quad(self, mat, pts, col, out, u_dir=None, v_dir=None, dens=None, shade=True):
        """Single quad given in loop order."""
        a, b, c, d = (np.asarray(p, dtype=float) for p in pts)
        P = np.array([[a, d], [b, c]])
        if mat == "wood":
            L = np.linalg.norm(b - a)
            uv = self.wood_uv([[0, 0], [L, L]], [[0, 1], [0, 1]])
        else:
            u = unit(b - a) if u_dir is None else u_dir
            v = unit(d - a) if v_dir is None else v_dir
            uv = self.flat_uv(mat, P, u, v)
        self.patch(mat, P, uv, col, 30, out=out, dens=dens, shade=shade)

    # ------------------------------------------------------------ timber
    def beam(self, p0, p1, w, h, up, tone="beam", omit="", ends="", segs=1, bow=0.012, chamfer=0.0,
             taper=0.05, mat="wood", spread=0.12, dens=None):
        """Hand-hewn timber. Faces: t (+up), b (-up), l and r. ends: '0', '1' or '01' for visible ends."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        axis = p1 - p0
        L = np.linalg.norm(axis)
        axis = axis / L
        side = unit(np.cross(axis, np.asarray(up, float)))
        upv = np.cross(side, axis)
        # outline: list of (x, y) with the face label that starts there
        ring = [("r", (1, -1), (1, 1)), ("t", (1, 1), (-1, 1)), ("l", (-1, 1), (-1, -1)), ("b", (-1, -1), (1, -1))]
        base = self.tone(tone, spread)
        ts = np.linspace(0, 1, segs + 1)
        off = np.array([side * (self.r(bow) if 0 < i < segs else 0) + upv * (self.r(bow * 0.6) if 0 < i < segs else 0) for i in range(segs + 1)])
        sw = np.array([w / 2 * (1 + self.r(taper)) for _ in ts])
        sh = np.array([h / 2 * (1 + (self.r(taper) if not omit else 0)) for _ in ts])
        skew = np.array([self.r(taper * 0.5) for _ in ts])

        def at(i, x, y):
            return p0 + axis * (L * ts[i]) + off[i] + side * (x * sw[i] + skew[i] * y * w * 0.5) + upv * (y * sh[i])

        k = chamfer / (w / 2), chamfer / (h / 2)
        crease = 55 if chamfer else 30
        cols = []
        for label, a, b in ring:
            if label in omit:
                continue
            ia, ib = 0.0, 0.0
            if chamfer:
                prev = {"r": "b", "t": "r", "l": "t", "b": "l"}[label]
                nxt = {"r": "t", "t": "l", "l": "b", "b": "r"}[label]
                kk = k[1] if label in "rl" else k[0]
                ia = 0 if prev in omit else kk
                ib = 0 if nxt in omit else kk
            a, b = np.asarray(a, float), np.asarray(b, float)
            q0, q1 = lerp(a, b, ia / 2), lerp(b, a, ib / 2)
            P = [[at(i, *q0), at(i, *q1)] for i in range(segs + 1)]
            size = w if label in "tb" else h
            face = base * (1 + self.r(0.06))
            self.patch(mat, P, self._beam_uv(mat, P, L * ts, size, axis), face, crease, center=np.array([at(i, 0, 0) for i in range(segs + 1)]), dens=dens)
            if ib:
                nk = k[0] if nxt in "tb" else k[1]
                c = b
                nb = {"r": (-1, 1), "t": (-1, -1), "l": (1, -1), "b": (1, 1)}[label]
                q2 = lerp(c, np.asarray(nb, float), nk / 2)
                P = [[at(i, *q1), at(i, *q2)] for i in range(segs + 1)]
                self.patch(mat, P, self._beam_uv(mat, P, L * ts, chamfer, axis), np.clip(base * 1.12, 0, 1), crease, center=np.array([at(i, 0, 0) for i in range(segs + 1)]), dens=dens)
        for e in ends:
            i = 0 if e == "0" else segs
            q = [at(i, -1, -1), at(i, 1, -1), at(i, 1, 1), at(i, -1, 1)]
            self.quad(mat, q, np.clip(base * 1.18, 0, 1), axis * (1 if e == "1" else -1), dens=dens)

    def _beam_uv(self, mat, P, along, size, axis):
        if mat == "wood":
            return self.wood_uv(np.stack([along, along], 1), [[0, min(size / 0.13, 1)]] * len(P))
        o = self.rng.uniform(0, 1, 2)
        s = materials.TILE[mat]
        return np.stack([np.stack([along, along], 1) / s + o[0], np.array([[0, size / s]] * len(P)) + o[1]], -1)

    def tube(self, mat, pts, radii, sides, col, caps="", crease=60, spin=0.0, shade=True, dens=None, capcol=None):
        """Round bar through pts. The board texture is folded back and forth around the bar."""
        pts = np.asarray(pts, float)
        n = len(pts)
        radii = np.broadcast_to(np.asarray(radii, float), n)
        axis = unit(pts[-1] - pts[0])
        ref = UP if abs(axis[2]) < 0.9 else arr(1, 0, 0)
        x = unit(np.cross(axis, ref))
        y = np.cross(x, axis)
        an = np.arange(sides + 1) * 2 * math.pi / sides + spin
        ring = np.cos(an)[:, None] * x + np.sin(an)[:, None] * y
        ring[-1] = ring[0]
        P = pts[:, None] + radii[:, None, None] * ring[None]
        run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        if mat == "wood":
            uv = self.wood_uv(np.repeat(run[:, None], sides + 1, 1), np.repeat(tri_wave(np.arange(sides + 1))[None], n, 0))
        else:
            s = materials.TILE[mat] or 1.0
            uv = np.stack([np.repeat((np.arange(sides + 1) * 2 * math.pi * radii.max() / sides)[None], n, 0) / s,
                           np.repeat(run[:, None], sides + 1, 1) / s], -1) + self.rng.uniform(0, 1, 2)
        self.patch(mat, P, uv, col, crease, center=pts, shade=shade, dens=dens)
        for e in caps:
            i, sg = (0, -1) if e == "0" else (n - 1, 1)
            q = P[i, :-1]
            c = np.clip(np.asarray(capcol if capcol is not None else col) * 1.0, 0, 1)
            if mat == "wood":
                k, o = int(self.rng.integers(12)), self.r(0, 1)
                uvs = [(o + (p - pts[i]) @ x / 2.0, (k + 0.5 + (p - pts[i]) @ y / max(radii[i], 1e-3) * 0.36) / 12) for p in q]
            else:
                s = materials.TILE[mat] or 1.0
                uvs = [((p - pts[i]) @ x / s, (p - pts[i]) @ y / s) for p in q]
            order = list(range(sides))
            nr = np.cross(q[1] - q[0], q[2] - q[0])
            if nr @ (axis * sg) < 0:
                order = order[::-1]
            kk = [self.shade(mat, p) if shade else 1.0 for p in q]
            self._add(mat, q, [order], [[uvs[o] for o in order]], [[np.clip(c * kk[o], 0, 1) for o in order]], 30, dens)

    # ------------------------------------------------------------ walls
    def strips(self, fr, courses, lo, hi, holes, vertical=False, seg=2.6, sway=0.0, mat="wood", crease=50, folds=1, gaps=False):
        """Wall made of courses. A course is (profile, tone) and a profile lists (x, d, dark) across it.

        lo and hi give the ends along the course as functions of x. holes are (a0, a1, c0, c1).
        """
        cuts = [(h[2], h[3], h[0], h[1]) if vertical else h for h in holes]  # (l0, l1, x0, x1)
        for prof, tone, extra in courses:
            x0, x1 = prof[0][0], prof[-1][0]
            marks = {x0, x1} | {v for h in cuts for v in h[2:] if x0 + 1e-3 < v < x1 - 1e-3} | {v for v in extra if x0 + 1e-3 < v < x1 - 1e-3}
            marks = sorted(marks)
            arc = np.concatenate([[0], np.cumsum([math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(prof, prof[1:])])])
            plank, start, phase = int(self.rng.integers(12)), self.r(0, 1), self.r(0, 50)
            planar = self.rng.uniform(0, 1, 2)
            for xa, xb in zip(marks, marks[1:]):
                pts = self._clip(prof, arc, xa, xb)
                xm = (xa + xb) / 2
                spans = self._spans(lo(xm), hi(xm), [h for h in cuts if h[2] <= xm <= h[3]])
                for l0, l1 in spans:
                    a = [lo(p[0]) if l0 is None else l0 for p in pts]
                    b = [hi(p[0]) if l1 is None else l1 for p in pts]
                    b = [max(p, q) for p, q in zip(a, b)]
                    if max(q - p for p, q in zip(a, b)) < 0.02:
                        continue
                    n = max(1, round(max(q - p for p, q in zip(a, b)) / seg))
                    P, U, C = [], [], []
                    for i in range(n + 1):
                        rowp, rowu, rowc = [], [], []
                        for (x, d, dark, w), pa, pb in zip(pts, a, b):
                            l = lerp(pa, pb, i / n)
                            dd = d + (sway * wob(l * 0.6 + phase, phase) * min(1.0, abs(d) / 0.05) if sway else 0)  # grooves stay closed
                            rowp.append(fr.pt(x, l, dd) if vertical else fr.pt(l, x, dd))
                            if mat == "wood":
                                e = 0.02 if gaps else 0.10
                                v = float(tri_wave(w / arc[-1] * folds)) if folds > 1 else w / arc[-1]
                                rowu.append((l / 2.0 + start, (plank + e + v * (1 - 2 * e)) / 12))
                            else:
                                s = materials.TILE[mat]
                                rowu.append((l / s, x / s))
                            rowc.append(tone * dark)
                        P.append(rowp), U.append(rowu), C.append(rowc)
                    self.patch(mat, P, U, C, crease, out=fr.n)

    @staticmethod
    def _clip(prof, arc, xa, xb):
        out = []
        for i, (x, d, dark) in enumerate(prof):
            if i and prof[i - 1][0] < x - 1e-9:
                for c in (xa, xb):
                    if prof[i - 1][0] + 1e-6 < c < x - 1e-6:
                        t = (c - prof[i - 1][0]) / (x - prof[i - 1][0])
                        out.append((c, lerp(prof[i - 1][1], d, t), lerp(prof[i - 1][2], dark, t), lerp(arc[i - 1], arc[i], t)))
            if xa - 1e-6 <= x <= xb + 1e-6:
                out.append((x, d, dark, arc[i]))
        return out

    @staticmethod
    def _spans(lo, hi, cuts):
        spans, cur = [], None
        for l0, l1 in sorted((h[0], h[1]) for h in cuts):
            if l0 > (lo if cur is None else cur) + 0.02 and l0 < hi:
                spans.append((cur, l0))
            cur = max(l1, cur if cur is not None else l1)
        if cur is None or cur < hi - 0.02:
            spans.append((cur, None))
        return spans

    def log_courses(self, z0, z1, size, tone="log", segs=4, bulge=0.095, half=False):
        """Course list and the log centres. half starts with a half log so that walls interlock."""
        n = max(1, round((z1 - z0) / size))
        edges = np.linspace(z0, z1, n + 1)
        edges[1:-1] += self.rng.uniform(-0.018, 0.018, n - 1)
        if half:
            edges = np.concatenate([[z0], (edges[:-1] + edges[1:]) / 2, [z1]])
        out, mids = [], []
        for a, b in zip(edges, edges[1:]):
            h, t = b - a, self.tone(tone, 0.16)
            b_ = bulge * min(1.0, h / size) * (1 + self.r(0.10))
            prof = []
            for i in range(segs + 1):
                ph = math.radians(lerp(-68, 68, i / segs))
                k = (math.cos(ph) - math.cos(math.radians(68))) / (1 - math.cos(math.radians(68)))
                prof.append((a + h * (0.5 + 0.5 * math.sin(ph) / math.sin(math.radians(68))), b_ * k, 0.42 if i in (0, segs) else 1.0))
            out.append((prof, t, ()))
            mids.append(((a + b) / 2, h, t))
        return out, mids

    def log_wall(self, fr, L, z0, z1, size=0.27, top=None, holes=(), half=False, segs=4, tone="log"):
        """Log wall between z0 and z1 (or up to top(a)). Returns the log centres for the corner stubs."""
        courses, mids = self.log_courses(z0, z1, size, tone, segs, half=half)
        lo, hi = self._gable(top, L)
        self.strips(fr, courses, lo, hi, holes, seg=3.6, sway=0.018, folds=3 if segs == 3 else 2)
        return mids

    @staticmethod
    def _gable(top, L):
        """Ends of a horizontal course below the roof line top(a), given as sampled function."""
        if top is None:
            return (lambda c: 0.0), (lambda c: L)
        xs = np.linspace(0, L, 281)
        ys = np.array([top(x) for x in xs])
        peak = int(ys.argmax())

        def lo(c):
            i = np.nonzero(ys[:peak + 1] >= c)[0]
            if not len(i):
                return xs[peak]
            i = i[0]
            return xs[i] if i == 0 else xs[i - 1] + (xs[i] - xs[i - 1]) * (c - ys[i - 1]) / (ys[i] - ys[i - 1])

        def hi(c):
            i = np.nonzero(ys[peak:] >= c)[0]
            if not len(i):
                return xs[peak]
            i = i[-1] + peak
            return xs[i] if i == len(xs) - 1 else xs[i] + (xs[i + 1] - xs[i]) * (c - ys[i]) / (ys[i + 1] - ys[i])
        return lo, hi

    def log_ends(self, fr, mids, at, out, r=0.125, sides=6, length=0.26):
        """Stubs of a log wall that run past the corner. at is the corner a, out the direction +-1."""
        for z, h, t in mids:
            rr = r * min(1.0, h / 0.25) * (1 + self.r(0.10))
            if rr < 0.05:
                continue
            c = z + self.r(0.006)
            p0 = fr.pt(at - out * 0.02, c, -0.035)
            p1 = fr.pt(at + out * (length + self.r(0.06)), c + self.r(0.012), -0.035 + self.r(0.01))
            self.tube("wood", [p0, p1], [rr, rr * 0.96], sides, t * 0.96, caps="1", spin=self.r(0.3), capcol=np.clip(t * 1.35, 0, 1))

    def board_wall(self, fr, L, z0, top, holes=(), width=0.23, tone="board", x0=0.0, ragged=0.0, apex=(), depth=0.03):
        """Vertical boards of uneven width. top is a height or a function of a."""
        n = max(1, round((L - x0 * 2) / width))
        edges = np.linspace(x0, L - x0, n + 1)
        edges[1:-1] += self.rng.uniform(-0.22, 0.22, n - 1) * width
        lows = np.append(self.rng.uniform(-0.012, 0.002, n), -0.014)
        courses, drop = [], []
        for i, (a, b) in enumerate(zip(edges, edges[1:])):
            d = self.r(0.4, 1.0) * depth
            courses.append(([(a, lows[i], 0.94), (b, d, 1.0), (b, lows[i + 1], 0.40)], self.tone(tone, 0.17), apex))
            drop.append(self.r(0, ragged) if ragged else 0)
        tp = top if callable(top) else (lambda x: top)

        def lo(x):
            i = min(max(int(np.searchsorted(edges, x, "right")) - 1, 0), n - 1)
            return z0 - drop[i]
        if ragged:
            for c, dr in zip(courses, drop):
                self.strips(fr, [c], lambda x, dr=dr: z0 - dr, tp, holes, vertical=True, seg=9, crease=30, gaps=True)
        else:
            self.strips(fr, courses, lo, tp, holes, vertical=True, seg=9, crease=30, gaps=True)

    def siding_wall(self, fr, L, z0, z1, holes=(), size=0.21, top=None, tone="board", depth=0.035):
        """Overlapping horizontal boards."""
        n = max(1, round((z1 - z0) / size))
        edges = np.linspace(z0, z1, n + 1)
        edges[1:-1] += self.rng.uniform(-0.012, 0.012, n - 1)
        courses = []
        for a, b in zip(edges, edges[1:]):
            d = depth * (1 + self.r(0.25))
            courses.append(([(a, 0.0, 0.4), (a, d, 0.95), (b, 0.0, 0.82)], self.tone(tone, 0.15), ()))
        lo, hi = self._gable(top, L)
        self.strips(fr, courses, lo, hi, holes, seg=3.4, crease=30, sway=0.006)

    def flat_wall(self, mat, fr, L, z0, z1, holes=(), top=None, tone=(1, 1, 1), rows=1.1, seg=1.2, rough=0.02, spread=0.07):
        """Stone or plaster wall with a slightly uneven surface."""
        n = max(1, round((z1 - z0) / rows))
        edges = np.linspace(z0, z1, n + 1)
        lo, hi = self._gable(top, L)
        ph = self.r(0, 50)
        prof = [(z, rough * wob(z * 0.9 + ph, ph), 1.0) for z in edges]
        base = np.asarray(tone, float)
        cuts = list(holes)
        # uv continues over the whole wall, so all courses share one start
        off = self.rng.uniform(0, 1, 2)
        for i in range(n):
            before = len(self.buf.setdefault(mat, Buffer()).uv)
            self.strips(fr, [([prof[i], prof[i + 1]], base * (1 + self.r(spread * 0.4)), ())], lo, hi, cuts, seg=seg, mat=mat, crease=60)
            b = self.buf[mat]
            for k in range(before, len(b.uv)):
                b.uv[k] = np.asarray(b.uv[k]) + off

    # ------------------------------------------------------------ foundation, drifts
    def ring(self, mat, outline, rows, tone, step=0.9, rough=0.02, crease=45, closed=True):
        """Band around an outline of local points (counter-clockwise). rows are (offset, z)."""
        pts = [np.asarray(p, float) for p in outline]
        n = len(pts)
        spots = []
        for i in range(n if closed else n - 1):
            a, b = pts[i], pts[(i + 1) % n]
            L = np.linalg.norm(b - a)
            k = max(1, round(L / step))
            for j in range(k):
                spots.append((lerp(a, b, j / k), i if j else None, i))
        if closed:
            spots.append(spots[0])
        else:
            spots.append((pts[-1], None, n - 2))
        nrm = []
        for i in range(n):
            d = unit(pts[(i + 1) % n] - pts[i])
            nrm.append(arr(d[1], -d[0]))
        P, U, C, run = [], [], [], 0.0
        o = self.rng.uniform(0, 1, 2)
        prev = None
        for p, mid, i in spots:
            if mid is None:
                n0 = nrm[i - 1] if closed or i else nrm[i]
                m = n0 + nrm[i]
                m = m / max(m @ nrm[i], 0.3)
            else:
                m = nrm[i]
            if prev is not None:
                run += np.linalg.norm(p - prev)
            prev = p
            row, uu, up = [], [], 0.0
            for q, (off, z) in enumerate(rows):
                w = rough * wob(p[0] * 1.3 + self.seed, p[1] * 1.3, z * 2 + q)
                row.append(arr(*(p + m * (off + w)), z + w * 0.6))
                if q:
                    up += math.hypot(rows[q][0] - rows[q - 1][0], rows[q][1] - rows[q - 1][1])
                s = materials.TILE[mat]
                uu.append((run / s + o[0], up / s + o[1]))
            P.append(row), U.append(uu)
            t = np.asarray(tone, float) * (1 + 0.12 * wob(p[0], p[1], 7.7))
            C.append([t] * len(rows))
        P[-1] = P[0] if closed else P[-1]
        c = np.mean([np.mean(r, 0) for r in P], 0)
        cen = np.array([[c[0], c[1], np.mean([q[2] for q in r])] for r in P])
        cen[:, 2] -= 0.4
        self.patch(mat, P, U, C, crease, center=cen)

    def drift(self, outline, gaps=(), height=0.34, reach=0.85, step=0.70):
        """Snow banked against the building. gaps are (x, y, radius) kept clear, such as doorways."""
        pts = [np.asarray(p, float) for p in outline]
        n = len(pts)
        spots = []
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            d = unit(b - a)
            nr = arr(d[1], -d[0])
            e = unit(a - pts[i - 1])
            corner = unit(nr + arr(e[1], -e[0]))
            L = np.linalg.norm(b - a)
            k = max(2, round(L / step))
            convex = e[0] * d[1] - e[1] * d[0] > 0
            if convex:
                pr = arr(e[1], -e[0])
                tip = a - corner * 0.05  # both rows of a corner start in one point, or the first quad would cross itself
                spots += [(a, unit(pr * 0.86 + nr * 0.5), 1.0, tip), (a, unit(pr * 0.5 + nr * 0.86), 1.0, tip)]
            else:
                spots.append((a, corner, 0.8, None))
            for j in range(1, k):
                spots.append((lerp(a, b, j / k), nr, 1.0, None))
        inner = [pts[i] for i in range(n) if np.cross(np.append(pts[i] - pts[i - 1], 0), np.append(pts[(i + 1) % n] - pts[i], 0))[2] < 0]
        spots.append(spots[0])
        runs, cur = [], []
        for p, nr, k, tip in spots:
            f = min([1.0] + [smooth(r, r + 1.25, math.hypot(p[0] - x, p[1] - y)) for x, y, r in gaps])
            if f <= 0.0:
                if cur:
                    cur.append((p, nr, 0.0, tip))
                    runs.append(cur)
                cur = [(p, nr, 0.0, tip)]
                continue
            cur.append((p, nr, f * k, tip))
        runs.append(cur)
        whole = len(runs) == 1
        o = self.rng.uniform(0, 1, 2)
        for run in runs:
            if len(run) < 2 or (not whole and max(r[2] for r in run) <= 0):
                continue
            P = []
            for p, nr, f, tip in run:
                a = 1 + 0.40 * wob(p[0] * 0.55 + self.seed, p[1] * 0.55) + 0.22 * wob(p[0] * 1.7, p[1] * 1.7 + self.seed)
                b = 1 + 0.35 * wob(p[0] * 0.7, p[1] * 0.7 + self.seed, 4.0)
                h, w = height * a * f, reach * b * (0.25 + 0.75 * f)
                for q in inner:  # keep the banks of an inner corner from crossing
                    w = min(w, 0.30 + 0.85 * math.dist(p, q))
                q = lambda t, z: arr(*(p + nr * t), z)
                P.append([q(-0.04, h) if tip is None else arr(*tip, h), q(0.30 * w, h * 0.74), q(0.66 * w, h * 0.26), q(w * 1.12, -0.025)])
            P = np.array(P)
            if whole:
                P[-1] = P[0]
            self.patch("snow", P, P[..., :2] / 3.0 + o, (1, 1, 1), 80, out=UP, shade=False)

    # ------------------------------------------------------------ snow
    def snow_line(self, p0, p1, w, h, segs=4, droop=0.0, front=None, side=None, over=0.0):
        """Snow lying along a rail, sill or beam. droop lowers the edge on the front side."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        ax = p1 - p0
        L = np.linalg.norm(ax)
        ax /= L
        front = unit(np.cross(ax, UP)) if front is None else np.asarray(front, float)
        ph = self.r(0, 90)
        lip = min(0.07, 0.25 * L)
        run = np.concatenate([[-over], np.linspace(lip, L - lip, segs - 1), [L + over]])
        P = []
        for i, x in enumerate(run):
            edge, near = i in (0, segs), i in (1, segs - 1)
            k = 0.10 if edge else (0.80 if near else 1.0) * (1 + 0.60 * wob(x * 1.25 + ph, ph))
            ww = w / 2 * (0.70 if edge else 1 + 0.16 * wob(x * 1.9, ph))
            hh = h * k
            c = p0 + ax * x
            dr = droop * (0.2 if edge else 1 + 0.9 * wob(x * 2.6, ph, 3))
            P.append([c + front * ww - UP * dr, c + front * ww * 1.08 + UP * (hh * 0.50 - dr * 0.4),
                      c + front * ww * 0.25 + UP * hh, c - front * ww + UP * hh * 0.45])
        P = np.array(P)
        o = self.rng.uniform(0, 1, 2)
        U = np.stack([np.repeat(run[:, None], 4, 1), np.repeat(np.array([[0, .3, .7, 1.0]]) * (w + h), segs + 1, 0)], -1) / 3.0 + o
        self.patch("snow", P, U, (1, 1, 1), 85, center=p0 + ax * run[:, None] - UP * 0.04, shade=False)

    def snow_pad(self, c, sx, sy, h, xdir=(1, 0, 0), n=3, sink=0.02):
        """Rounded cushion of snow on a flat top."""
        x = np.asarray(xdir, float)
        y = np.cross(UP, x)
        g = np.linspace(-1, 1, n + 1)
        P = np.zeros((n + 3, n + 3, 3))
        gg = np.concatenate([[-1], g, [1]])
        ph = self.r(0, 90)
        for i, a in enumerate(gg):
            for j, b in enumerate(gg):
                rim = i in (0, n + 2) or j in (0, n + 2)
                edge = abs(a) > 0.99 or abs(b) > 0.99
                r = max(abs(a), abs(b))
                rnd = 1 - 0.10 * min(abs(a), abs(b)) ** 2 * r
                z = -sink if rim else h * (0.55 if edge else 1.0) * (1 + 0.25 * wob(a + ph, b))
                k = rnd * (0.97 if rim else 1.05 if edge else 1.0)
                P[i, j] = np.asarray(c, float) + x * a * sx / 2 * k + y * b * sy / 2 * k + UP * z
        U = np.stack([(P @ x), (P @ y) + P[..., 2]], -1) / 3.0 + self.rng.uniform(0, 1, 2)
        self.patch("snow", P, U, (1, 1, 1), 80, center=np.asarray(c, float) - UP * 0.1, shade=False)

    # ------------------------------------------------------------ openings
    def pane(self, fr, a, c, w, h, d, region, flip=False):
        """Glass facing the frame normal, centred at a, bottom at c."""
        u0, v0, u1, v1 = REGIONS[region]["uv"]
        if flip:
            u0, u1 = u1, u0
        P = [[fr.pt(a - w / 2, c, d), fr.pt(a - w / 2, c + h, d)], [fr.pt(a + w / 2, c, d), fr.pt(a + w / 2, c + h, d)]]
        self.patch("windows", P, [[(u0, v0), (u0, v1)], [(u1, v0), (u1, v1)]], (1, 1, 1), 30, out=fr.n, shade=False)

    def frame_ring(self, fr, a0, a1, c0, c1, width, d_front, d_back, d_side, tone, outer=True, jitter=0.008, reveal=True):
        """Flat frame around a hole: front face, reveal to the inside, edge to the outside."""
        t = self.tone(tone, 0.08)
        j = lambda: self.r(jitter)
        inner = [(a0, c0), (a1, c0), (a1, c1), (a0, c1)]
        outerp = [(a0 - width + j(), c0 - width + j()), (a1 + width + j(), c0 - width + j()),
                  (a1 + width + j(), c1 + width + j()), (a0 - width + j(), c1 + width + j())]
        for i in range(4):
            p, q = i, (i + 1) % 4
            tt = t * (1 + self.r(0.08))
            L = math.dist(inner[p], inner[q])
            P = [[fr.pt(*outerp[p], d_front), fr.pt(*inner[p], d_front), fr.pt(*inner[p], d_back)],
                 [fr.pt(*outerp[q], d_front), fr.pt(*inner[q], d_front), fr.pt(*inner[q], d_back)]]
            uv = self.wood_uv([[-width, 0, 0], [L + width, L, L]], [[0, .5, 1], [0, .5, 1]])
            # reveal and front are separate directions, so check each strip on its own
            self.patch("wood", [[P[0][0], P[0][1]], [P[1][0], P[1][1]]], uv[:, :2], tt, 30, out=fr.n)
            to_mid = fr.pt((a0 + a1) / 2, (c0 + c1) / 2, d_back) - (P[0][1] + P[1][1]) / 2
            if reveal:
                self.patch("wood", [[P[0][1], P[0][2]], [P[1][1], P[1][2]]], uv[:, 1:], tt * 0.92, 30, out=to_mid)
            if outer:
                e = [[P[0][0], fr.pt(*outerp[p], d_side)], [P[1][0], fr.pt(*outerp[q], d_side)]]
                self.patch("wood", e, self.wood_uv([[0, 0], [L, L]], [[0, .4], [0, .4]]), tt * 0.85, 30, out=-to_mid)

    def window(self, fr, a, c, region, w=0.8, h=1.1, face=0.03, shutters=0.36, flip=False, snow=0.15, bars=(1, 2),
               trim="trim", shutter_tone="shutter", light=1.0, casing=0.10, lintel=True, open_=(14, 9), deep=0.15):
        """Complete window. a is the centre, c the bottom of the glass, face the wall surface."""
        front = face + 0.055
        glass = face - deep
        a0, a1, c0, c1 = a - w / 2, a + w / 2, c, c + h
        self.pane(fr, a, c, w, h, glass, region, flip)
        self.frame_ring(fr, a0, a1, c0, c1, casing, front, glass, face - 0.03, trim)
        # sash and glazing bars
        s, sd = 0.05, glass + 0.045
        self.frame_ring(fr, a0 + s, a1 - s, c0 + s, c1 - s, s - 0.001, sd, glass, glass, trim, outer=False, jitter=0.0, reveal=False)
        nv, nh = bars
        for i in range(1, nv + 1):
            x = lerp(a0, a1, i / (nv + 1))
            self.beam(fr.pt(x, c0 + s, glass + 0.017), fr.pt(x, c1 - s, glass + 0.017), 0.032, 0.036, fr.n, trim, omit="b", bow=0)
        for i in range(1, nh + 1):
            z = lerp(c0, c1, i / (nh + 1)) + 0.02
            self.beam(fr.pt(a0 + s, z, glass + 0.014), fr.pt(a1 - s, z, glass + 0.014), 0.030, 0.030, fr.n, trim, omit="b", bow=0)
        # sill, lintel
        sw = w / 2 + casing + 0.07
        self.beam(fr.pt(a - sw, c0 - 0.045, face + 0.05), fr.pt(a + sw, c0 - 0.045 + self.r(0.01), face + 0.05), 0.075, 0.24, fr.n, trim, omit="b", ends="01")
        if snow:
            self.snow_line(fr.pt(a - sw + 0.03, c0 - 0.008, face + 0.095), fr.pt(a + sw - 0.03, c0 - 0.008, face + 0.095), 0.20, snow, 5, droop=0.035, front=fr.n)
        if lintel:
            lw = w / 2 + casing + 0.05
            self.beam(fr.pt(a - lw, c1 + casing + 0.03, face + 0.03), fr.pt(a + lw, c1 + casing + 0.03 + self.r(0.012), face + 0.03), 0.10, 0.15, fr.n, trim, omit="b", ends="01")
        if shutters:
            for sg, ang in ((-1, open_[0]), (1, open_[1])):
                self.shutter(fr, a + sg * (w / 2 + casing + 0.015), c0 - 0.03, h + 0.06, shutters, sg, front - 0.02, ang + self.r(4), shutter_tone)
        self.lights.append(("window", fr.pt(a, (c0 + c1) / 2, glass + 0.05), fr.n, (w * 0.92, h * 0.92), light))

    def shutter(self, fr, a, c, h, w, sg, d, angle, tone):
        t = math.radians(angle)
        x = fr.a * sg * math.cos(t) + fr.n * math.sin(t)
        n = fr.n * math.cos(t) - fr.a * sg * math.sin(t)
        o = fr.pt(a, c, d)
        col = self.tone(tone, 0.07)
        k = int(self.rng.integers(9))
        q = lambda u, v, e: o + x * u + UP * v + n * e
        u = self.r(0, 1)
        P = [[q(0, 0, .03), q(w, 0, .03)], [q(0, h, .03), q(w, h, .03)]]
        nb = 2.0
        self.patch("wood", P, [[(u, k / 12), (u, (k + nb) / 12)], [(u + h / 2, k / 12), (u + h / 2, (k + nb) / 12)]], col, 30, out=n)
        for A, B, o_ in (((w, 0), (w, h), x), ((0, h), (w, h), UP)):
            self.quad("wood", [q(*A, .03), q(*B, .03), q(*B, 0), q(*A, 0)], col * 0.8, o_)
        self.quad("wood", [q(0, 0, 0), q(w, 0, 0), q(w, h, 0), q(0, h, 0)], col * 0.6, -n)
        for v in (0.16, h - 0.16):
            self.beam(q(0.03, v, .04), q(w - 0.03, v + self.r(0.006), .04), 0.07, 0.03, n, col * 0.9, omit="bl" if sg > 0 else "br", bow=0, spread=0.05)

    def door(self, fr, a, c, w=1.0, h=2.1, face=0.03, tone="door", trim="trim", glass=True, wreath=True, deep=0.14, casing=0.13, light=0.35, flip=False, iron=True, lintel=True):
        """Board door with strap hinges, a small lit pane and a wreath."""
        leaf = face - deep
        front = face + 0.06
        a0, a1, c1 = a - w / 2, a + w / 2, c + h
        t = self.tone(trim, 0.08)
        # jambs and head
        for x, sg in ((a0, 1), (a1, -1)):
            P = [[fr.pt(x - sg * casing, z, front), fr.pt(x, z, front), fr.pt(x, z, leaf - 0.04)] for z in (c, c1)]
            uv = self.wood_uv([[0] * 3, [h] * 3], [[0, .5, 1]] * 2)
            self.patch("wood", np.array(P)[:, :2], uv[:, :2], t, 30, out=fr.n)
            self.patch("wood", np.array(P)[:, 1:], uv[:, 1:], t * 0.9, 30, out=fr.a * sg)
            self.patch("wood", [[P[0][0], fr.pt(x - sg * casing, c, face - .03)], [P[1][0], fr.pt(x - sg * casing, c1, face - .03)]], uv[:, :2], t * .85, 30, out=-fr.a * sg)
        self.quad("wood", [fr.pt(a0, c1, front), fr.pt(a1, c1, front), fr.pt(a1, c1, leaf - .04), fr.pt(a0, c1, leaf - .04)], t * 0.8, -UP)
        if lintel:
            lw = w / 2 + casing + 0.08
            self.beam(fr.pt(a - lw, c1 + 0.09, face + 0.05), fr.pt(a + lw, c1 + 0.09 + self.r(0.015), face + 0.05), 0.18, 0.20, fr.n, trim, omit="b", ends="01", segs=2)
            self.snow_line(fr.pt(a - lw + 0.03, c1 + 0.178, face + 0.09), fr.pt(a + lw - 0.03, c1 + 0.178, face + 0.09), 0.17, 0.12, 5, droop=0.03, front=fr.n)
        # leaf, split around the pane
        col = self.tone(tone, 0.06)
        n = 5
        gw, gh = 0.30, 0.40
        gz = c + h - 0.62
        holes = [(a - gw / 2 - .02, a + gw / 2 + .02, gz - .02, gz + gh + .02)] if glass else []
        edges = np.linspace(a0, a1, n + 1)
        courses = [([(p, leaf - .010, .9), (q, leaf + .006, 1.0), (q, leaf - .010, .4)], np.clip(col * (1 + self.r(.10)), 0, 1), ()) for p, q in zip(edges, edges[1:])]
        self.strips(fr, courses, lambda x: c, lambda x: c1, holes, vertical=True, seg=9, crease=30, gaps=True)
        if glass:
            self.pane(fr, a, gz, gw, gh, leaf - 0.01, "door-light", flip)
            self.frame_ring(fr, a - gw / 2, a + gw / 2, gz, gz + gh, 0.05, leaf + .035, leaf - .01, leaf, tone, jitter=0, outer=False)
            self.beam(fr.pt(a, gz, leaf + .005), fr.pt(a, gz + gh, leaf + .005), .025, .03, fr.n, tone, omit="b", bow=0)
        if iron:
            black = (0.10, 0.095, 0.09)
            for z in (c + 0.32, c + h - 0.92 + 0.10):
                self.beam(fr.pt(a0 + .01, z, leaf + .008), fr.pt(a0 + w * 0.62, z, leaf + .008), .055, .016, fr.n, black, omit="b", mat="metal", bow=0, spread=0.02, dens=0.7)
            self.beam(fr.pt(a1 - .13, c + .92, leaf + .03), fr.pt(a1 - .13, c + 1.12, leaf + .03), .03, .05, fr.n, black, mat="metal", bow=0, ends="01", dens=0.7)
        if wreath:
            self.wreath(fr.pt(a, c + 1.13, leaf + 0.075), fr.n, 0.25)
        if light:
            self.lights.append(("window", fr.pt(a, gz + gh / 2, leaf + 0.05), fr.n, (gw * 0.9, gh * 0.9), light))

    def arch_path(self, w, h, n=8):
        """Outline of a round-headed opening, from the bottom right over the top to the bottom left."""
        r = w / 2
        pts = [(r, 0.0)] + [(r * math.cos(t), h - r + r * math.sin(t)) for t in np.linspace(0, math.pi, n + 1)] + [(-r, 0.0)]
        return pts

    def arch_holes(self, a, c, w, h, steps=5, extra=0.02):
        """Stack of rectangles that together contain a round-headed opening."""
        r = w / 2
        out = [(a - r, a + r, c, c + h - r + 0.001)]
        zs = np.linspace(0, r + extra, steps + 1)
        for z0, z1 in zip(zs, zs[1:]):
            x = math.sqrt(max(r * r - z0 * z0, 0)) + 0.005
            out.append((a - x, a + x, c + h - r + z0, c + h - r + z1))
        return out

    def arch_ring(self, mat, fr, a, c, w, h, width, d_front, d_back, d_side, tone, n=8, block=True):
        """Surround of a round-headed opening with the reveal behind it."""
        inner = self.arch_path(w, h, n)
        k = (w / 2 + width) / (w / 2)
        outer = [(w / 2 + width, 0.0)] + [((x) * k, h - w / 2 + (z - (h - w / 2)) * k) for x, z in inner[1:-1]] + [(-w / 2 - width, 0.0)]
        run = 0.0
        t = np.asarray(tone, float)
        o = self.rng.uniform(0, 1, 2)
        for i in range(len(inner) - 1):
            p, q = inner[i], inner[i + 1]
            L = math.dist(p, q)
            if L < 1e-4:
                continue
            dj = self.r(0.015) if block else 0
            tt = np.clip(t * (1 + self.r(0.14 if block else 0.05)), 0, 1)
            A = [[fr.pt(a + x, c + z, d) for (x, z), d in ((outer[i + e], d_side), (outer[i + e], d_front + dj), (inner[i + e], d_front + dj), (inner[i + e], d_back))] for e in (0, 1)]
            if mat == "wood":
                uv = self.wood_uv([[0] * 4, [L] * 4], [[0, .2, .7, 1]] * 2)
            else:
                s = materials.TILE[mat]
                uv = np.array([[(run / s, y / s) for y in (0, .1, .1 + width, .1 + width + d_front - d_back)], [((run + L) / s, y / s) for y in (0, .1, .1 + width, .1 + width + d_front - d_back)]]) + o
            A = np.array(A)
            m = fr.pt(a, c + h * 0.5 if i in (0, len(inner) - 2) else c + h - w / 2, d_back)
            mm = (A[0, 2] + A[1, 2]) / 2
            inward = m - mm
            if i in (0, len(inner) - 2):
                inward = fr.a * (-1 if i == 0 else 1)
            self.patch(mat, A[:, 1:3], uv[:, 1:3], tt, 30, out=fr.n)
            self.patch(mat, A[:, 2:4], uv[:, 2:4], tt * 0.85, 60, out=inward)
            self.patch(mat, A[:, 0:2], uv[:, 0:2], tt * 0.85, 60, out=-inward)
            run += L

    def arch_window(self, fr, a, c, w=1.0, h=2.4, face=0.0, mat="stone", tone=(0.9, 0.88, 0.85), width=0.17, light=1.0, deep=0.20, snow=0.17, n=8):
        glass = face - deep
        reg = REGIONS["window-arch"]["uv"]
        path = self.arch_path(w, h, n)
        pts = [fr.pt(a + x, c + z, glass) for x, z in path]
        uv = [(lerp(reg[0], reg[2], (x / w + 0.5)), lerp(reg[1], reg[3], z / h)) for x, z in path]
        order = list(range(len(pts)))
        nr = np.cross(pts[1] - pts[0], pts[len(pts) // 2] - pts[0])
        if nr @ fr.n < 0:
            order = order[::-1]
        self._add("windows", pts, [order], [[uv[i] for i in order]], [[np.ones(3)] * len(order)], 30)
        self.arch_ring(mat, fr, a, c, w, h, width, face + 0.07, glass, face - 0.03, tone, n=n)
        sw = w / 2 + width + 0.05
        if mat == "wood":
            self.beam(fr.pt(a - sw, c - 0.05, face + 0.05), fr.pt(a + sw, c - 0.05, face + 0.05), 0.10, 0.28, fr.n, "trim", omit="b", ends="01")
        else:
            self.beam(fr.pt(a - sw, c - 0.07, face + 0.05), fr.pt(a + sw, c - 0.07, face + 0.05), 0.14, 0.32, fr.n, tone, omit="b", ends="01", mat=mat, spread=0.05)
        self.snow_line(fr.pt(a - sw + 0.03, c - 0.005, face + 0.10), fr.pt(a + sw - 0.03, c - 0.005, face + 0.10), 0.24, snow, 4, droop=0.04, front=fr.n)
        self.lights.append(("window", fr.pt(a, c + h * 0.46, glass + 0.05), fr.n, (w * 0.85, h * 0.85), light))

    # ------------------------------------------------------------ decoration
    def wreath(self, c, n, r, bow=True, spikes=25):
        """Fir wreath: a lumpy ring with sprigs, berries and a red bow."""
        n = unit(n)
        x = unit(np.cross(UP, n))
        y = np.cross(n, x)
        c = np.asarray(c, float)
        green = arr(0.10, 0.20, 0.085)
        N, M = 12, 3
        P, C, cen = [], [], []
        for i in range(N + 1):
            t = 2 * math.pi * (i % N) / N
            d = x * math.cos(t) + y * math.sin(t)
            tube = r * 0.26 * (1 + 0.22 * wob(i % N * 1.7 + self.seed))
            q = c + d * r
            cen.append(q)
            P.append([q + d * tube * math.cos(p) + n * tube * 0.8 * math.sin(p) for p in np.linspace(-0.35, math.pi + 0.35, M + 1)])
            C.append([green * (0.8 + 0.5 * ((i * 7 + j * 3) % 5) / 5) for j in range(M + 1)])
        U = [[(i * r * 0.52 / 0.6, j * r * 0.27 / 0.6) for j in range(M + 1)] for i in range(N + 1)]
        self.patch("fabric", P, U, C, 80, center=np.array(cen), shade=False, dens=0.7)
        for i in range(spikes):
            t = 2 * math.pi * (i + self.r(0.35)) / spikes
            d = x * math.cos(t) + y * math.sin(t)
            tang = -x * math.sin(t) + y * math.cos(t)
            ring = [1.18, 0.80, 1.0][i % 3]
            q = c + d * r * ring + n * r * 0.10 * (1 + (i % 3 == 2))
            tip = q + unit(tang + d * (0.95 if ring > 1 else -0.7 if ring < 1 else 0.1) + n * self.r(0.15, 0.6)) * r * self.r(0.36, 0.52)
            self.spike("fabric", q, tip, r * 0.09, np.clip(green * self.r(0.8, 1.9) * arr(1, 1, .8), 0, 1), 3)
        for i in range(5):
            t = 0.5 + i * 1.25 + self.r(0.2)
            q = c + (x * math.cos(t) + y * math.sin(t)) * r * self.r(0.92, 1.1) + n * r * 0.24
            self.gem("fabric", q, r * 0.085, (0.62, 0.05, 0.04), 3)
        if bow:
            red, b = (0.62, 0.045, 0.045), c - y * r * 0.98 + n * r * 0.26
            for sg in (-1, 1):
                a0, a1 = b + x * sg * r * 0.52 + y * r * 0.24, b + x * sg * r * 0.50 - y * r * 0.16
                self.patch("fabric", [[b, b], [a0 + n * .02, a1 + n * .02], [a0 * .5 + a1 * .5 + x * sg * r * .08 - n * .02] * 2], [[(0, 0), (0, .1)], [(.3, 0), (.3, .3)], [(.4, 0), (.4, .3)]], red, 60, out=n, shade=False, dens=0.7)
                t0, t1 = b + x * sg * r * 0.16 - y * r * 0.62, b + x * sg * r * 0.42 - y * r * 0.54
                self.patch("fabric", [[b, b], [t0, t1]], [[(0, 0), (0, .1)], [(.4, 0), (.4, .2)]], np.asarray(red) * .85, 60, out=n, shade=False, dens=0.7)
            self.gem("fabric", b + n * .015, r * 0.11, red)

    def spike(self, mat, base, tip, r, col, sides=3, crease=80, uvs=None, dens=None, cap=False):
        base, tip = np.asarray(base, float), np.asarray(tip, float)
        ax = unit(tip - base)
        x = unit(np.cross(ax, arr(0.31, 0.77, 0.55)))
        y = np.cross(ax, x)
        ring = [base + (x * math.cos(t) + y * math.sin(t)) * r for t in np.arange(sides) * 2 * math.pi / sides]
        v = ring + [tip]
        s = materials.TILE[mat] or 1.0
        L = np.linalg.norm(tip - base)
        o = self.rng.uniform(0, 1, 2)
        f, u = [], []
        for i in range(sides):
            f.append([i, (i + 1) % sides, sides])
            u.append([(o[0] + i * r / s, o[1]), (o[0] + (i + 1) * r / s, o[1]), (o[0] + (i + .5) * r / s, o[1] + L / s)] if uvs is None else [uvs] * 3)
        if cap:
            f.append(list(range(sides))[::-1])
            u.append([(o[0] + i * r / s, o[1]) for i in range(sides)])
        self._add(mat, v, f, u, [[np.asarray(col, float)] * len(g) for g in f], crease, dens)

    def gem(self, mat, c, r, col, sides=4, stretch=1.0, uv=None, dens=None):
        """Small double pyramid with smooth shading: berries, bulbs, knots."""
        c = np.asarray(c, float)
        ph = self.r(0, 1.5)
        v = [c + arr(math.cos(t), math.sin(t), 0) * r for t in np.arange(sides) * 2 * math.pi / sides + ph] + [c + UP * r * stretch, c - UP * r * stretch]
        f = []
        for i in range(sides):
            j = (i + 1) % sides
            f += [[i, j, sides], [j, i, sides + 1]]
        if uv is None:
            o = self.rng.uniform(0, 1, 2)
            uvs = [[tuple(o + (v[k] - c)[[0, 2]] / (materials.TILE[mat] or 1)) for k in q] for q in f]
        else:
            uvs = [[uv] * 3 for _ in f]
        self._add(mat, v, f, uvs, [[np.asarray(col, float)] * 3] * len(f), 80, dens)

    def fruit(self, c, r, col):
        """Upper part of a small ball."""
        c = np.asarray(c, float)
        an = np.arange(6) * 2 * math.pi / 5 + self.r(0, 1.2)
        P = [[c + arr(math.cos(t) * q, math.sin(t) * q, z) * r for t in an] for q, z in ((0.92, -0.35), (0.80, 0.55), (0.0, 0.98))]
        self.patch("fabric", P, np.array(P)[..., [0, 2]] / 0.6, col, 85, center=c - UP * r * 0.3, shade=False)

    def bulb(self, p, r=0.042, sides=5):
        u0, v0, u1, v1 = REGIONS["bulb"]["uv"]
        # an egg: ring slightly above the middle, long lower half
        c = np.asarray(p, float)
        ph = self.r(0, 1.2)
        an = np.arange(sides) * 2 * math.pi / sides + ph
        v = [c + arr(math.cos(t), math.sin(t), 0) * r for t in an] + [c + UP * r * 1.15, c - UP * r * 1.35]
        f = []
        for i in range(sides):
            j = (i + 1) % sides
            f += [[i, j, sides], [j, i, sides + 1]]
        um, vm, k = (u0 + u1) / 2, (v0 + v1) / 2, (u1 - u0) * 0.38
        uv = [(um + math.cos(t) * k, vm + math.sin(t) * k * 0.5) for t in an] + [(um, vm + k), (um, vm - k)]
        self._add("eaves", v, f, [[uv[q] for q in g] for g in f], [[np.ones(3)] * 3] * len(f), 80)

    def flat_bulb(self, p, r, out):
        """Egg-shaped outline that bulges towards the viewer: round from the front for six triangles."""
        u0, v0, u1, v1 = REGIONS["bulb"]["uv"]
        n = unit(arr(out[0], out[1], 0))
        x = np.cross(UP, n)
        c = np.asarray(p, float)
        shape = [(0.55, 0.85), (-0.55, 0.85), (-1.0, -0.15), (-0.52, -1.15), (0.52, -1.15), (1.0, -0.15)]
        v = [c + x * a * r + UP * b * r for a, b in shape] + [c + n * r * 0.6]
        um, vm, k = (u0 + u1) / 2, (v0 + v1) / 2, (u1 - u0) * 0.36
        uv = [(um + a * k, vm + b * k) for a, b in shape] + [(um, vm)]
        f = [[i, (i + 1) % 6, 6] for i in range(6)]
        q = [v[i] for i in f[0]]
        if np.cross(q[1] - q[0], q[2] - q[0]) @ n < 0:
            f = [g[::-1] for g in f]
        if self.bulb_backs:
            f.append([g[0] for g in f][::-1] if f[0][0] == 0 else [5, 4, 3, 2, 1, 0][::-1])
        self._add("eaves", v, f, [[uv[i] for i in g] for g in f], [[np.ones(3)] * len(g) for g in f], 80)

    def light_string(self, path, hooks=1.0, gap=0.30, sag=0.10, out=(0, -1, 0), hang=0.055, r=0.045):
        """Bulbs on a cable that sags between hooks along the path."""
        path = [np.asarray(p, float) for p in path]
        for a, b in zip(path, path[1:]):
            L = np.linalg.norm(b - a)
            nh = max(1, round(L / hooks))
            cuts = np.linspace(0, 1, nh + 1)
            cuts[1:-1] += self.rng.uniform(-0.12, 0.12, nh - 1) / nh
            for t0, t1 in zip(cuts, cuts[1:]):
                n = max(2, round(L * (t1 - t0) / gap))
                sg = sag * self.r(0.75, 1.35)
                pts = [lerp(a, b, lerp(t0, t1, i / n)) - UP * sg * 4 * (i / n) * (1 - i / n) for i in range(n + 1)]
                w = np.asarray(out, float) * 0.35 + UP
                P = [[p, p - unit(w) * 0.022] for p in pts]
                run = np.arange(n + 1) * gap
                self.patch("metal", P, np.stack([np.stack([run, run], 1), np.array([[0, .02]] * (n + 1))], -1), (.05, .06, .05), 80, out=out, shade=False, dens=0.4)
                for i in range(n):
                    q = lerp(pts[i], pts[i + 1], 0.5) if n > 1 else pts[i]
                    self.flat_bulb(q - UP * (hang + self.r(0.012)) + np.asarray(out, float) * 0.012, r * self.r(0.92, 1.10), out)

    def icicles(self, a, b, density=3.2, longest=0.55, skip=(), r=0.027):
        """Clusters of icicles below an edge."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = np.linalg.norm(b - a)
        n = max(3, round(L * density))
        groups = max(1, round(L / 1.15))
        mids = (np.arange(groups) + self.rng.uniform(0.15, 0.85, groups)) * L / groups
        size = self.rng.uniform(0.45, 1.0, groups)
        for i in range(n):
            g = i % groups
            off = self.rng.normal(0, 0.17)
            t = min(max(mids[g] + off, 0.04), L - 0.04)
            if any(p <= t <= q for p, q in skip):
                continue
            ln = longest * size[g] * math.exp(-(off / 0.26) ** 2) * self.r(0.5, 1.0)
            ln = max(ln, 0.07)
            p = lerp(a, b, t / L) + UP * 0.03
            rr = r * (0.75 + 1.0 * ln / longest)
            lean = arr(self.r(0.02), self.r(0.02), 0) * ln * 2
            if ln > 0.30:
                m = p - UP * ln * 0.38 + lean * 0.4
                self.tube("ice", [p, m], [rr, rr * 0.58], 4, (1, 1, 1), crease=95, shade=False, dens=0.4, spin=self.r(1))
                self.tube_tip("ice", m, p - UP * ln + lean, rr * 0.58, 4)
            else:
                self.spike("ice", p, p - UP * ln + lean, rr, (1, 1, 1), 3, crease=125, dens=0.4)

    def tube_tip(self, mat, base, tip, r, sides):
        axis = unit(np.asarray(tip) - np.asarray(base))
        x = unit(np.cross(axis, arr(1, 0, 0)))
        y = np.cross(x, axis)
        an = np.arange(sides + 1) * 2 * math.pi / sides
        P = [[np.asarray(base) + (x * math.cos(t) + y * math.sin(t)) * r for t in an], [np.asarray(tip)] * (sides + 1)]
        P[0][-1] = P[0][0]
        U = [[(i * .01, 0) for i in range(sides + 1)], [(i * .01, .1) for i in range(sides + 1)]]
        self.patch(mat, P, U, (1, 1, 1), 80, center=(np.asarray(base) * .7 + np.asarray(tip) * .3), shade=False, dens=0.4)

    def lantern(self, p, power=1.0, bracket=None, s=1.0):
        """Iron lantern with a lit core. bracket is the wall point it hangs from."""
        p = np.asarray(p, float)
        iron = (0.09, 0.085, 0.08)
        h, w = 0.24 * s, 0.075 * s
        self.tube("metal", [p + UP * h, p + UP * (h + 0.10 * s)], [w * 1.5, 0.012], 4, iron, spin=math.pi / 4, crease=30, dens=0.7)
        self.patch("metal", [[p + arr(-w, -w, h) * arr(1.5, 1.5, 1) * 1.0, p + arr(w * 1.5, -w * 1.5, h)], [p + arr(-w * 1.5, w * 1.5, h), p + arr(w * 1.5, w * 1.5, h)]], [[(0, 0), (.1, 0)], [(0, .1), (.1, .1)]], iron, 30, out=-UP, dens=0.7)
        self.tube("metal", [p - UP * 0.02, p + UP * 0.015], [w * 1.25, w * 1.25], 4, iron, caps="01", spin=math.pi / 4, crease=30, dens=0.7)
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            self.beam(p + arr(sx * w * .82, sy * w * .82, 0), p + arr(sx * w * .82, sy * w * .82, h), .014, .014, (sx, sy, 0), iron, omit="b", mat="metal", bow=0, spread=.02, dens=0.7)
        self.bulb(p + UP * h * 0.50, 0.046 * s, 6)
        if bracket is not None:
            b = np.asarray(bracket, float)
            top = p + UP * (h + 0.10 * s)
            self.beam(b, arr(top[0], top[1], b[2]), .022, .022, UP, iron, mat="metal", bow=0, spread=.02, ends="1", dens=0.7)
            if b[2] > top[2] + 0.01:
                self.beam(top, arr(top[0], top[1], b[2]), .014, .014, arr(1, 0, 0), iron, mat="metal", bow=0, spread=.02, dens=0.7)
        if power:
            self.lights.append(("porch", p - UP * 0.11, None, (0.05,), power))  # below the housing, which would block it

    # ------------------------------------------------------------ roof
    def roof_snow(self, rf, base=0.24, slides=(), step=0.62, over=0.10, ends=(True, True), rows=(0.09, 0.42, 0.76), cover=None):
        """Snow blanket over both slopes. cover = {side: share} ends the snow short of the eave. slides are (side, centre s, width, share of the slope laid bare)."""
        s0, s1 = rf.s0, rf.s1
        n = max(3, round((s1 - s0) / step))
        cols = list(np.linspace(s0 + 0.06, s1 - 0.06, n + 1))
        for _, c, w, _ in slides:
            cols = [x for x in cols if abs(x - c) > w / 2 + 0.34 or x in (cols[0], cols[-1])]
            e = [c - w / 2 - 0.24, c - w / 2 + 0.05, c - w / 2 + 0.34, c + w / 2 - 0.26, c + w / 2 + 0.05, c + w / 2 + 0.26]
            cols += [x + self.r(0.03) for x in e if s0 + 0.2 < x < s1 - 0.2]
        cols = sorted(cols)
        lines = [(s0 + 0.02, 0.0, 0.0), (s0 - 0.075, 0.62, 0.7)] if ends[0] else []
        lines += [(c, 1.0 if 0 < i < n else 0.94, 1.0) for i, c in enumerate(cols)]
        lines += [(s1 + 0.075, 0.62, 0.7), (s1 - 0.02, 0.0, 0.0)] if ends[1] else []
        ph = self.seed
        P, U = [], []
        o = self.rng.uniform(0, 1, 2)
        ext = {}
        for s, hk, ek in lines:
            sc = min(max(s, s0), s1)
            row, uu = [], []
            halves = {}
            for side in (-1, 1):
                run, slope = rf.sides[side]
                cs = 1 / math.hypot(1, slope)
                L = run / cs
                bare = 0.0
                for sd, c, w, depth in slides:
                    if sd == side:
                        bare = max(bare, depth * smooth(w / 2 + 0.22, w / 2 - 0.34, abs(s - c)) * min(1.25, 1 + 0.45 * wob(s * 1.7 + ph, side)))
                if cover:
                    bare = max(bare, 1 - cover[side] * (1 + 0.22 * wob(s * 1.5 + ph, side * 2)))
                slid = bare > 0.03
                E = L * (1 - bare) if slid else L + over * (0.75 + 0.55 * wob(s * 1.15 + ph, side * 3.1)) * ek
                ext[(side, s)] = (E * cs, slid)

                def hh(d):
                    k = 0.86 + 0.42 * wob(s * 0.55 + ph, d * 0.5 * side, side) + 0.20 * wob(s * 1.5, d * 1.2 + ph, side * 5) + 0.12 * d / E
                    return min(max(base * k, 0.12), 0.35) * hk

                def at(d, h, drop=0.0):
                    t = d * cs * side
                    tc = min(abs(t), run) * side
                    q = rf.o + rf.S * s + rf.T * t
                    q[2] = rf.z(sc, t if t else 1e-6 * side)
                    nr = unit(rf.normal(sc, tc if tc else 1e-3 * side) + UP * 0.7)
                    return q + nr * h - UP * drop
                he = hh(E)
                drop = 0.0 if slid else (0.05 + 0.07 * abs(wob(s * 1.4 + ph, side, 9))) * ek
                pts = [(at(d * E, hh(d * E)), d * E) for d in rows]
                pts += [(at(E - 0.15, he * 0.98, drop * 0.2), E - 0.15), (at(E, he * 0.60, drop * 0.7), E),
                        (at(E - 0.005, he * 0.10, drop * 1.15), E + 0.15), (at((L if not slid else E) - 0.09, 0.0, 0.0), E + 0.25)]
                halves[side] = pts
            ridge = rf.o + rf.S * s
            ridge[2] = rf.z(sc, 1e-6) + base * (0.92 + 0.25 * wob(s * 0.7 + ph, 2)) * hk * (1.05 if hk else 0)
            line = halves[-1][::-1] + [(ridge, 0.0)] + halves[1]
            m = len(halves[-1])
            for i, (q, d) in enumerate(line):
                row.append(q)
                uu.append((s / 3.0 + o[0], (d if i > m else -d) / 3.0 + o[1]))
            P.append(row), U.append(uu)
        P = np.array(P)
        self.patch("snow", P, U, (1, 1, 1), 85, out=UP, shade=False)
        return ext

    def roof_shingles(self, rf, slides, tone=(1, 1, 1), margin=0.45):
        """Only the laid bare parts of the roof get shingles; the rest is hidden by snow."""
        s_ = materials.TILE["shingle"]
        for side, c, w, depth in slides:
            run, slope = rf.sides[side]
            cs = 1 / math.hypot(1, slope)
            L = run / cs
            a, b = max(rf.s0, c - w / 2 - margin), min(rf.s1, c + w / 2 + margin)
            n = max(2, round((b - a) / 0.8))
            ds = np.linspace(L * (1 - depth * 1.3) - 0.30, L + 0.004, 4)
            o = self.rng.uniform(0, 1, 2)
            P, U, C = [], [], []
            for i in range(n + 1):
                s = lerp(a, b, i / n)
                P.append([rf.o + rf.S * s + rf.T * (d * cs * side) + UP * (rf.zr - d * cs * slope + 0.004) for d in ds])
                U.append([(s * side / s_ + o[0], (L - d) / s_ + o[1]) for d in ds])
                C.append([np.asarray(tone, float) * (0.85 + 0.15 * wob(s * 1.3, d) + (0.12 if d > L - 0.4 else 0)) for d in ds])
            self.patch("shingle", P, U, C, 60, out=UP, dens=None)

    def roof_shell(self, rf, wall_t, wall_s, tone="soffit", rafters=0.75, purlins=(), barge=0.24, tails=True, gables=(True, True), fascia=True, split=None):
        """Underside, rafters, bargeboards and purlin ends. wall_t = {side: t}, wall_s = (s at gable 0, s at gable 1)."""
        th = rf.th
        col = lambda k=1.0: self.tone(tone, 0.06) * k
        for side in (-1, 1):
            run, slope = rf.sides[side]
            wt = wall_t[side]
            zz = lambda t: rf.zr - t * slope - th
            q = lambda s, t, dz=0.0: rf.o + rf.S * s + rf.T * (t * side) + UP * (zz(t) + dz)
            cs = 1 / math.hypot(1, slope)
            if run - wt > 0.05:
                # boards run along the ridge
                P = [[q(s, t) for t in (wt - 0.02, run)] for s in np.linspace(rf.s0, rf.s1, 4)]
                U = [[(s / 2.0, t / cs / 2.0) for t in (wt, run)] for s in np.linspace(rf.s0, rf.s1, 4)]
                c = col()
                self.patch("wood", P, U, [[c * 0.62, c * 0.95]] * 4, 30, out=-UP, shade=False)
            if fascia:
                e = [[rf.o + rf.S * s + rf.T * (run * side) + UP * (rf.zr - run * slope + dz) for dz in (-th, 0.012)] for s in np.linspace(rf.s0, rf.s1, 4)]
                self.patch("wood", e, self.wood_uv([[s, s] for s in np.linspace(0, rf.s1 - rf.s0, 4)], [[0, 1]] * 4), col(1.25), 30, out=rf.T * side)
            for g, (s_out, s_wall) in enumerate(((rf.s0, wall_s[0]), (rf.s1, wall_s[1]))):
                if not gables[g] or abs(s_wall - s_out) < 0.05:
                    continue
                c = col(0.8)
                t0 = split.get(g, 0.0) if split else 0.0
                P = [[q(s, t) for t in (t0, wt)] for s in (s_out, s_wall)]
                U = [[(t / cs / 2.0, s / 2.0) for t in (t0, wt)] for s in (s_out, s_wall)]
                self.patch("wood", P, U, c, 30, out=-UP, shade=False)
            for g, s_out in enumerate((rf.s0, rf.s1)):
                if not gables[g]:
                    continue
                d = -1 if g == 0 else 1
                top = split.get(g, 0.0) if split else 0.0  # bargeboards of a clipped gable start lower
                a, b = q(s_out + d * 0.02, top, th - barge / 2 + 0.03), q(s_out + d * 0.02, run + 0.03, th - barge / 2 + 0.03)
                self.beam(a, b, 0.05, barge, UP, "barge", omit="t", ends="1", segs=3, bow=0.008, taper=0.05)
            if tails and rafters:
                n = max(2, round((wall_s[1] - wall_s[0]) / rafters))
                for s in np.linspace(wall_s[0] + 0.12, wall_s[1] - 0.12, n + 1):
                    s = s + self.r(0.03)
                    self.beam(q(s, wt - 0.04, -0.06), q(s, run - self.r(0.05, 0.09), -0.06), 0.095, 0.13, UP, "beam", omit="t", ends="1")
        for t in purlins:
            side = 1 if t >= 0 else -1
            for g, (s_out, s_wall) in enumerate(((rf.s0, wall_s[0]), (rf.s1, wall_s[1]))):
                if not gables[g] or abs(s_wall - s_out) < 0.25 or (g == 1 and abs(t) not in (0.0, max(map(abs, purlins)))):
                    continue
                d = 1 if g == 0 else -1
                z = rf.z(0.5 * (rf.s0 + rf.s1), t if t else 1e-6) - th - 0.10
                a = rf.o + rf.S * (s_out + d * 0.07) + rf.T * t + UP * z
                b = rf.o + rf.S * (s_wall + d * 0.05) + rf.T * t + UP * z
                self.beam(a, b, 0.17, 0.20, UP, "beam", omit="t", ends="0")
                if g == 0:
                    k = min(abs(s_wall - s_out) * 0.72, 0.55)
                    self.beam(rf.o + rf.S * (s_wall - d * k) + rf.T * t + UP * (z - 0.08), rf.o + rf.S * (s_wall + d * 0.02) + rf.T * t + UP * (z - 0.08 - k), 0.11, 0.12, rf.S * -d, "beam", omit="")

    def eave_points(self, rf, side, dt=0.03, dz=-0.10, inset=0.05):
        run, slope = rf.sides[side]
        return [rf.o + rf.S * s + rf.T * (side * (run + dt)) + UP * (rf.zr - run * slope + dz) for s in (rf.s0 + inset, rf.s1 - inset)]

    def rake_points(self, rf, gable=0, ds=0.07, dz=-0.22, top=0.0):
        s = rf.s0 - ds if gable == 0 else rf.s1 + ds
        out = []
        for side, t in ((-1, rf.sides[-1][0]), (-1, top), (1, top), (1, rf.sides[1][0])):
            p = rf.o + rf.S * s + rf.T * (side * t) + UP * (rf.zr - t * rf.sides[side][1] + dz)
            if not out or np.linalg.norm(p - out[-1]) > 0.05:
                out.append(p)
        return out

    # ------------------------------------------------------------ chimney
    def chimney(self, x, y, z0, z1, sx, sy, tone=(0.95, 0.9, 0.86), fx=True, pots=1, slope_z=None):
        """Stone stack with a cap slab, clay pot and snow."""
        rows = max(2, round((z1 - z0) / 0.7))
        o = self.rng.uniform(0, 1, 2)
        P, U, C = [], [], []
        for i in range(rows + 1):
            z = lerp(z0, z1, i / rows)
            k = 1 + 0.03 * self.r() + 0.05 * (1 - i / rows)
            ring = [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]
            j = [(self.r(0.014), self.r(0.014)) for _ in range(4)]
            j.append(j[0])
            P.append([arr(x + a * sx / 2 * k + e[0], y + b * sy / 2 * k + e[1], z) for (a, b), e in zip(ring, j)])
            us = [0, sx, sx + sy, 2 * sx + sy, 2 * (sx + sy)]
            U.append([(u / 2.2 + o[0], z / 2.2 + o[1]) for u in us])
            C.append([np.asarray(tone, float) * (0.92 + self.r(0.10)) for _ in range(5)])
            C[-1][-1] = C[-1][0]
        self.patch("stone", P, U, C, 40, center=np.array([(x, y, p[0][2]) for p in P]))
        cap = np.asarray(tone, float)
        self.beam(arr(x - sx / 2 - .09, y, z1 + .06), arr(x + sx / 2 + .09, y, z1 + .06), sy + .18, .13, UP, cap, mat="stone", ends="01", bow=0, spread=.04, taper=0.02)
        self.snow_pad((x, y, z1 + 0.12), sx + 0.20, sy + 0.20, 0.17, n=3)
        for i in range(pots):
            px = x + (i - (pots - 1) / 2) * 0.32
            clay = arr(0.62, 0.36, 0.25)
            self.tube("plaster", [arr(px, y, z1 + .12), arr(px, y, z1 + .50)], [.12, .10], 7, clay, crease=60)
            self.tube("plaster", [arr(px, y, z1 + .50), arr(px, y, z1 + .30)], [.10, .075], 7, clay * .25, crease=60)
            # the inner wall looks inwards
            self._flip_last("plaster", 7)
            c = arr(px, y, z1 + .31)
            ring = [c + arr(math.cos(t), math.sin(t), 0) * .078 for t in np.arange(7) * 2 * math.pi / 7]
            self._add("plaster", ring, [list(range(7))], [[(p[0] / 2, p[1] / 2) for p in ring]], [[clay * .1] * 7], 30, 0.4)
        if fx:
            self.empties.append(("fx-chimney", arr(x, y, z1 + 0.55), 0.0))

    def _flip_last(self, mat, count):
        b = self.buf[mat]
        k = sum(len(f) for f in b.f[-count:])
        uv, col = b.uv[-k:], b.col[-k:]
        del b.uv[-k:], b.col[-k:]
        i = 0
        for q in range(len(b.f) - count, len(b.f)):
            m = len(b.f[q])
            b.f[q] = b.f[q][::-1]
            b.uv.extend(uv[i:i + m][::-1])
            b.col.extend(col[i:i + m][::-1])
            i += m

    # ------------------------------------------------------------ output
    def tris(self):
        return {m: sum(len(f) - 2 for f in b.f) for m, b in self.buf.items()}

    def density(self, P, faces, given):
        """Share of the lightmap resolution, from how well a face can be seen from the plaza."""
        out = np.empty(len(faces), np.float32)
        for i, f in enumerate(faces):
            if given[i] is not None:
                out[i] = given[i]
                continue
            q = P[f]
            n = sum((np.cross(q[k] - q[0], q[k + 1] - q[0]) for k in range(1, len(q) - 1)), np.zeros(3))
            n = unit(n)
            c = q.mean(0)
            v = n @ unit(arr(0, 0, 1.5) - c)
            d = 1.0 if v > 0.12 else 0.7 if v > -0.35 else 0.4
            if n[2] > 0.8 and c[2] > 3.0 and v < 0.12:
                d = 0.4
            if n[2] < -0.8:
                d = min(d, 0.7)
            out[i] = d
        return out

    def box_collider(self, cx, cy, hx, hy):
        p = self.world(arr(cx, cy, 0))
        self.colliders.append({"type": "box", "x": round(float(p[0]), 3), "z": round(float(-p[1]), 3),
                               "hx": round(hx, 3), "hz": round(hy, 3), "ry": round(self.angle, 4)})

    def round_collider(self, cx, cy, r):
        p = self.world(arr(cx, cy, 0))
        self.colliders.append({"type": "circle", "x": round(float(p[0]), 3), "z": round(float(-p[1]), 3), "r": round(r, 3)})


def build_mesh(name, chunks, material):
    """Join (vertices, faces, uv, col, density, crease) chunks in world space into one object."""
    V, F, U, C, D, K, n = [], [], [], [], [], [], 0
    for v, f, u, c, d, k in chunks:
        V.append(v)
        F += [[i + n for i in q] for q in f]
        U += list(u)
        C += list(c)
        D += list(d)
        K += list(k)
        n += len(v)
    V = np.concatenate(V)
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.round(V, 5).tolist(), [], F)
    if len(me.polygons) != len(F):
        raise RuntimeError(f"{name}: faces lost")
    layer = me.uv_layers.new(name="uv0")
    layer.uv.foreach_set("vector", np.asarray(U, np.float32).ravel())
    col = me.color_attributes.new(materials.COL, "FLOAT_COLOR", "CORNER")
    rgba = np.concatenate([np.clip(np.asarray(C, np.float32), 0, 1), np.ones((len(C), 1), np.float32)], 1)
    col.data.foreach_set("color", rgba.ravel())
    me.color_attributes.active_color = col
    me.color_attributes.render_color_index = me.color_attributes.find(materials.COL)
    den = me.attributes.new("lm-density", "FLOAT", "FACE")
    den.data.foreach_set("value", np.asarray(D, np.float32))
    # creases: an edge is sharp when its two faces turn by more than the smaller allowed angle
    me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    nr = np.empty(len(F) * 3, np.float32)
    me.polygons.foreach_get("normal", nr)
    nr = nr.reshape(-1, 3)
    le = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("edge_index", le)
    owner = np.repeat(np.arange(len(F)), [len(f) for f in F])
    sharp = np.zeros(len(me.edges), bool)
    seen = {}
    for e, p in zip(le.tolist(), owner.tolist()):
        if e in seen:
            q = seen[e]
            if nr[p] @ nr[q] < math.cos(math.radians(min(K[p], K[q]))):
                sharp[e] = True
        else:
            seen[e] = p
    at = me.attributes.new("sharp_edge", "BOOLEAN", "EDGE")
    at.data.foreach_set("value", sharp)
    me.validate()
    me.update()
    ob = bpy.data.objects.new(name, me)
    materials.assign(ob, material)
    return ob
