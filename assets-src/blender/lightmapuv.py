"""Lightmap UVs of the village (second UV layer): charts, packing and a rasterised check.

buildings(V, F, density, split)  many parts -> few charts -> one atlas
terrain(snow, stones, ice) seen from above, compressed smoothly along the radius
measure(...)               overlaps, gaps and coverage counted in pixels

Only numpy is used and nothing depends on time or chance, so equal input gives equal UVs.
UV origin is the bottom left, one unit is SIZE pixels.
"""
import heapq
import math
from collections import defaultdict

import numpy as np

SIZE = 2048
GAP = 4            # empty pixels between two charts
EDGE = 2           # empty pixels along the border of the atlas


# ---------------------------------------------------------------- small geometry helpers
def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def triangles_overlap(A, B, eps):
    """True if any triangle of A (n, 3, 2) overlaps any of B (m, 3, 2) by more than eps. Separating axes."""
    lo, hi = B.min((0, 1)) + eps, B.max((0, 1)) - eps
    A = A[(A[:, :, 0].min(1) < hi[0]) & (A[:, :, 0].max(1) > lo[0]) & (A[:, :, 1].min(1) < hi[1]) & (A[:, :, 1].max(1) > lo[1])]
    if len(A) == 0:
        return False
    for s in range(0, len(B), 64):
        b = B[s:s + 64]
        apart = np.zeros((len(A), len(b)), bool)
        for T in (A, b):
            for k in range(3):
                e = T[:, (k + 1) % 3] - T[:, k]
                n = np.stack([-e[:, 1], e[:, 0]], -1)
                n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
                if T is A:
                    pa, pb = np.einsum("nki,ni->nk", A, n)[:, None], np.einsum("mki,ni->nmk", b, n)
                else:
                    pa, pb = np.einsum("nki,mi->nmk", A, n), np.einsum("mki,mi->mk", b, n)[None]
                apart |= (pa.max(-1) < pb.min(-1) + eps) | (pb.max(-1) < pa.min(-1) + eps)
        if not apart.all():
            return True
    return False


# ---------------------------------------------------------------- charts
class Charts:
    """Splits a polygon soup into flat charts. Coordinates stay in metres until packing."""

    CONE = math.cos(math.radians(52))

    def __init__(self, V, F, density, split):
        self.F = F
        self.split = [np.asarray(t) for t in split]          # corner triples of every face, as the exporter cuts them
        self.density = np.asarray(density, float)
        key = np.round(np.asarray(V, float) / 2e-4).astype(np.int64)
        _, self.weld = np.unique(key, axis=0, return_inverse=True)
        self.weld = self.weld.reshape(-1)
        self.P = [np.asarray(V, float)[f] for f in F]
        n = np.array([sum((np.cross(p[k] - p[0], p[k + 1] - p[0]) for k in range(1, len(p) - 1)), np.zeros(3)) for p in self.P])
        length = np.linalg.norm(n, axis=1)
        self.area = length / 2
        self.N = n / np.maximum(length, 1e-12)[:, None]
        # neighbours over welded edges; both faces must run along the edge in opposite directions
        half = defaultdict(list)
        for i, f in enumerate(F):
            w = self.weld[f]
            for k in range(len(f)):
                half[(int(w[k]), int(w[(k + 1) % len(f)]))].append((i, k))
        self.near = [[] for _ in F]
        for (a, b), us in half.items():
            for i, k in us:
                for j, m in half.get((b, a), ()):
                    if i != j:
                        self.near[i].append((j, k, m))
        self.uv = [None] * len(F)
        self.owner = np.full(len(F), -1)
        self.members = {}
        self.grow()
        self.flat = len(self.members)
        self.join()
        self.close()

    def close(self):
        """Corners of one chart that meet in one point get exactly the same coordinates."""
        at = defaultdict(list)
        for c in sorted(self.members):
            for i in self.members[c]:
                for k, w in enumerate(self.weld[self.F[i]]):
                    at[(c, int(w))].append((i, k))
        for corners in at.values():
            kept = []
            for i, k in corners:
                q = self.uv[i][k]
                for o in kept:
                    if abs(o[0] - q[0]) < 4e-3 and abs(o[1] - q[1]) < 4e-3:
                        self.uv[i][k] = o
                        break
                else:
                    kept.append(q.copy())
        self.pts = {c: np.concatenate([self.uv[i] for i in m]) for c, m in self.members.items()}

    # ---- faces that look the same way become one chart by projection
    def tris(self, i):
        return self.uv[i][self.split[i]]

    def grow(self):
        order = np.argsort(-self.area, kind="stable")
        for seed in order:
            seed = int(seed)
            if self.owner[seed] >= 0:
                continue
            n = self.N[seed]
            up = np.array([0, 0, 1.0]) if abs(n[2]) < 0.8 else np.array([0, 1.0, 0])
            x = np.cross(up, n)
            x /= np.linalg.norm(x)
            y = np.cross(n, x)
            c = len(self.members)
            taken = np.zeros((0, 3, 2))
            heap, members = [(0.0, seed)], []
            tried = set()
            while heap:
                _, i = heapq.heappop(heap)
                if self.owner[i] >= 0 or i in tried:
                    continue
                tried.add(i)
                q = np.stack([self.P[i] @ x, self.P[i] @ y], -1)
                t = q[self.split[i]]
                if len(taken) and triangles_overlap(taken, t, 2e-4):
                    continue
                self.owner[i], self.uv[i] = c, q.copy()
                members.append(i)
                taken = np.concatenate([taken, t])
                for j, _, _ in self.near[i]:
                    d = float(self.N[j] @ n)
                    if self.owner[j] < 0 and j not in tried and d > self.CONE and abs(self.density[j] - self.density[seed]) < 0.35:
                        heapq.heappush(heap, (1 - d, j))
            self.members[c] = members

    # ---- neighbouring charts are unfolded into one plane where that saves space
    PIXELS = 30.0          # rough pixels per metre, only used to weigh padding against area

    def shape(self, q, d):
        """Best rectangle around points q: (padded pixel area, angle)."""
        q = np.unique(np.round(q, 5), axis=0)
        c = q - q.mean(0)
        if len(c) > 2:
            _, _, vt = np.linalg.svd(c, full_matrices=False)
            base = math.atan2(vt[0, 1], vt[0, 0])
        else:
            base = math.atan2(*(c[1] - c[0])[::-1]) if len(c) > 1 else 0.0
        a = np.concatenate([[0.0, base], base + np.radians(np.arange(-44, 45, 4))])
        u = np.outer(np.cos(a), c[:, 0]) + np.outer(np.sin(a), c[:, 1])
        v = np.outer(np.cos(a), c[:, 1]) - np.outer(np.sin(a), c[:, 0])
        s = self.PIXELS * d
        w, h = np.maximum(np.ptp(u, axis=1) * s, 2), np.maximum(np.ptp(v, axis=1) * s, 2)
        cost = (w + GAP) * (h + GAP)
        k = int(np.argmin(np.round(cost, 3)))
        return float(cost[k]), float(a[k])

    def chart_density(self, faces):
        d, a = self.density[faces], self.area[faces]
        return float(np.average(d, weights=np.maximum(a, 1e-9)))

    def join(self):
        pts = {c: np.concatenate([self.uv[i] for i in m]) for c, m in self.members.items()}
        dens = {c: self.chart_density(m) for c, m in self.members.items()}
        cost = {c: self.shape(pts[c], dens[c])[0] for c in self.members}
        version = {c: 0 for c in self.members}
        heap = []

        def offer(a, b):
            """Try to lay chart b beside chart a along their longest common edge."""
            if len(self.members[a]) < len(self.members[b]) or (len(self.members[a]) == len(self.members[b]) and a > b):
                a, b = b, a
            best = None
            for i in self.members[b]:
                for j, k, m in self.near[i]:
                    if self.owner[j] == a:
                        p, q = self.uv[i], self.uv[j]
                        e = p[(k + 1) % len(p)] - p[k]
                        g = q[m] - q[(m + 1) % len(q)]
                        le, lg = np.linalg.norm(e), np.linalg.norm(g)
                        if best is None or le > best[0] + 1e-6:
                            best = (le, lg, e, g, p[k], q[(m + 1) % len(q)])
            if best is None or best[0] < 0.004 or abs(best[0] - best[1]) > 0.003:
                return
            le, lg, e, g, p0, q0 = best
            t = math.atan2(g[1], g[0]) - math.atan2(e[1], e[0])
            R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
            mid = q0 + g / 2 - R @ (p0 + e / 2)
            moved = pts[b] @ R.T + mid
            da, db = dens[a], dens[b]
            aa, ab = self.area[self.members[a]].sum(), self.area[self.members[b]].sum()
            d = max((da * aa + db * ab) / max(aa + ab, 1e-9), 0.85 * max(da, db))
            new = self.shape(np.concatenate([pts[a], moved]), d)[0]
            gain = cost[a] + cost[b] - new
            if gain > 0.5:
                heapq.heappush(heap, (-round(gain, 4), a, b, version[a], version[b], R, mid, new, d))
        pairs = sorted({tuple(sorted((int(self.owner[i]), int(self.owner[j])))) for i in range(len(self.F)) for j, _, _ in self.near[i] if self.owner[i] != self.owner[j]})
        for a, b in pairs:
            offer(a, b)
        while heap:
            g, a, b, va, vb, R, mid, new, d = heapq.heappop(heap)
            if version.get(a) != va or version.get(b) != vb:
                continue
            moved = {i: self.uv[i] @ R.T + mid for i in self.members[b]}
            tb = np.concatenate([q[self.split[i]] for i, q in moved.items()])
            ta = np.concatenate([self.tris(i) for i in self.members[a]])
            if triangles_overlap(ta, tb, 3e-4):
                continue
            for i, q in moved.items():
                self.uv[i] = q
                self.owner[i] = a
            self.members[a] = self.members[a] + self.members[b]
            pts[a] = np.concatenate([pts[a], *moved.values()])
            dens[a], cost[a] = d, new
            version[a] += 1
            for x in (self.members, pts, dens, cost, version):
                del x[b]
            others = sorted({int(self.owner[j]) for i in self.members[a] for j, _, _ in self.near[i]} - {a})
            for o in others:
                offer(a, o)
        self.dens = dens
        self.pts = pts


# ---------------------------------------------------------------- pixels
def cover(tri, w, h, grow=0.5):
    """Pixels of a w x h image touched by the triangles (conservative for grow = 0.5, centres only for 0)."""
    out = np.zeros((h, w), bool)
    for t in tri:
        raster(t, w, h, grow, out)
    return out


def raster(t, w, h, grow, out=None):
    """Pixels of one triangle as (slice y, slice x, mask)."""
    x0, x1 = max(int(math.floor(t[:, 0].min() - 0.5)), 0), min(int(math.ceil(t[:, 0].max() + 0.5)), w)
    y0, y1 = max(int(math.floor(t[:, 1].min() - 0.5)), 0), min(int(math.ceil(t[:, 1].max() + 0.5)), h)
    if x1 <= x0 or y1 <= y0:
        return None
    if cross2(t[1] - t[0], t[2] - t[0]) < 0:
        t = t[::-1]
    X, Y = np.arange(x0, x1) + 0.5, (np.arange(y0, y1) + 0.5)[:, None]
    m = np.ones((y1 - y0, x1 - x0), bool)
    tiny = 1e-7
    for k in range(3):
        a, b = t[k], t[(k + 1) % 3]
        e = b - a
        reach = (abs(e[0]) + abs(e[1])) * grow * (1 - 1e-6)
        m &= e[0] * (Y - a[1]) - e[1] * (X - a[0]) > tiny - reach
    if grow:         # the box of the triangle bounds the touched pixels too
        m &= (X > t[:, 0].min() - grow + tiny) & (X < t[:, 0].max() + grow - tiny) & (Y > t[:, 1].min() - grow + tiny) & (Y < t[:, 1].max() + grow - tiny)
    s = (slice(y0, y1), slice(x0, x1))
    if out is not None:
        out[s] |= m
    return s[0], s[1], m


# ---------------------------------------------------------------- packing
class Item:
    __slots__ = ("chart", "w", "h", "mask", "tri", "to", "x", "y", "turned")


def make_items(ch, scale):
    out = []
    for c in sorted(ch.members):
        q = ch.pts[c]
        d = ch.dens[c]
        ang = ch.angle[c]
        R = np.array([[math.cos(ang), math.sin(ang)], [-math.sin(ang), math.cos(ang)]])
        r = q @ R.T
        lo, ext = r.min(0), np.ptp(r, axis=0)
        px = ext * scale * d
        w, h = (max(int(math.ceil(v - 0.15)), 2) for v in px)
        it = Item()
        it.chart, it.w, it.h, it.turned = c, w, h, False
        k = np.array([w, h]) / np.maximum(ext, 1e-9)
        k = np.where(ext < 1e-6, 0, k)
        it.to = (R, lo, k)
        it.mask = None
        if w * h > 900:
            t = (ch.tri[c] @ R.T - lo) * k
            m = cover(t, w, h)
            if m.mean() < 0.90:
                it.mask = m
        if h > w and it.mask is None:
            it.w, it.h, it.turned = h, w, True
        out.append(it)
    return out


def dilate(m, r):
    out = m.copy()
    for ax in (0, 1):
        src = out.copy()
        for s in range(1, r + 1):
            a = [slice(None)] * 2
            b = [slice(None)] * 2
            a[ax], b[ax] = slice(s, None), slice(None, -s)
            out[tuple(a)] |= src[tuple(b)]
            out[tuple(b)] |= src[tuple(a)]
    return out


def pack(items, size=SIZE, quiet=True):
    """Place every item. Shapes with large holes go first and keep their holes free, plain rectangles fill the rest."""
    occ = np.zeros((size, size), bool)
    room = GAP - EDGE
    big = sorted([i for i in items if i.mask is not None], key=lambda i: (-i.mask.size, i.chart))
    small = sorted([i for i in items if i.mask is None], key=lambda i: (-i.h, -i.w, i.chart))
    # big plain rectangles mixed with the shapes, so that no large rectangle is left for the end
    n = size + 2 * GAP
    Focc = np.zeros((n, n // 2 + 1), np.complex64)
    first = sorted(big + [i for i in small if i.w * i.h > 5000], key=lambda i: (-i.w * i.h, i.chart))
    for it in first:
        m = it.mask if it.mask is not None else np.ones((it.h, it.w), bool)
        pad = np.zeros((it.h + 2 * GAP, it.w + 2 * GAP), bool)
        pad[GAP:-GAP, GAP:-GAP] = m
        pad = dilate(pad, GAP)
        if it.h + 2 * EDGE > size or it.w + 2 * EDGE > size:
            return None
        hits = np.fft.irfft2(Focc * np.conj(np.fft.rfft2(pad.astype(np.float32), (n, n))), (n, n))
        free = hits[EDGE:size - EDGE - it.h + 1, EDGE:size - EDGE - it.w + 1] < 0.5
        k = int(np.argmax(free))
        if not free.flat[k]:
            return None
        y, x = divmod(k, free.shape[1])
        it.x, it.y = x + EDGE, y + EDGE
        occ[it.y:it.y + it.h, it.x:it.x + it.w] |= m
        one = np.zeros((n, n), np.float32)
        one[it.y + GAP:it.y + GAP + it.h, it.x + GAP:it.x + GAP + it.w] = m
        Focc += np.fft.rfft2(one)
    done = {id(i) for i in first}
    groups = defaultdict(list)
    for it in small:
        if id(it) not in done:
            groups[(it.h, it.w)].append(it)
    # occupancy with a frame, so that a query window may reach over the border by the missing gap
    big_occ = np.zeros((size + 2 * room, size + 2 * room), bool)
    big_occ[room:-room, room:-room] = occ
    for (h, w), its in sorted(groups.items(), key=lambda g: (-g[0][0], -g[0][1])):
        todo = list(its)
        for turn in (False, True):
            if not todo or (turn and h == w):
                continue
            hh, ww = (w, h) if turn else (h, w)
            sat = np.zeros((big_occ.shape[0] + 1, big_occ.shape[1] + 1), np.int32)
            np.cumsum(np.cumsum(big_occ, 0, dtype=np.int32), 1, out=sat[1:, 1:])
            H, W = hh + 2 * GAP, ww + 2 * GAP
            free = (sat[H:, W:] - sat[:-H, W:] - sat[H:, :-W] + sat[:-H, :-W]) == 0
            row, at = free.shape[1], 0
            flat = free.reshape(-1)
            while todo:
                k = at + int(np.argmax(flat[at:]))
                if not flat[k]:
                    break
                y, x = divmod(k, row)
                it = todo.pop(0)
                if turn:
                    it.w, it.h, it.turned = it.h, it.w, not it.turned
                it.x, it.y = x + GAP - room, y + GAP - room
                big_occ[y + GAP:y + GAP + hh, x + GAP:x + GAP + ww] = True
                # windows that would now touch the new rectangle
                free[max(y - hh - GAP + 1, 0):y + hh + GAP, max(x - ww - GAP + 1, 0):x + ww + GAP] = False
                at = k
        if todo:
            return None
    return items


def unfold_bent(flat, split):
    """A strongly bent quad can fold over in the plane. Its folded corner moves onto the diagonal, with all corners that meet it."""
    for q, tri in zip(flat, split):
        if len(tri) != 2:
            continue
        a = cross2(q[tri[:, 1]] - q[tri[:, 0]], q[tri[:, 2]] - q[tri[:, 0]])
        if a[0] * a[1] >= 0:
            continue
        k = int(np.argmin(np.abs(a)))
        tip = next(c for c in tri[k] if c not in tri[1 - k])
        u, v = (q[c] for c in tri[k] if c != tip)
        old, e = q[tip].copy(), v - u
        new = u + e * np.clip((old - u) @ e / max(e @ e, 1e-12), 0.02, 0.98)
        for p in flat:
            p[np.abs(p - old).max(1) < 1e-6] = new
    return flat


def settle(flat, split, w, h):
    """Unfolded faces may overlap by a hair. Shrink the chart a little until no pixel centre lies in such a sliver."""
    flat = unfold_bent([q.copy() for q in flat], split)
    half = np.array([w, h]) / 2
    amount = 0.05 if w * h > 400 else 0.25
    for step in range(240):
        k = 1 - amount * step / 240 * np.array([1.0, 0.25 + 0.75 * ((step * 0.618) % 1)])
        now = [(q - half) * k + half for q in flat]
        hits = np.zeros((h, w), int)
        for q, tri in zip(now, split):
            for corner in q[tri]:
                t = raster(corner, w, h, 0.0)
                if t:
                    hits[t[0], t[1]] += t[2]
        if hits.max() < 2:
            return now
    raise RuntimeError(f"a chart of {w} x {h} pixels overlaps itself")


def buildings(V, F, density, split, quiet=False):
    """UV per face corner (flat, in face order), the chart of every face and a few numbers."""
    ch = Charts(V, F, density, split)
    ch.angle, ch.tri = {}, {}
    for c, m in ch.members.items():
        ch.angle[c] = ch.shape(ch.pts[c], ch.dens[c])[1]
        ch.tri[c] = np.concatenate([ch.tris(i) for i in m])
    area = sum(ch.area)
    if not quiet:
        print(f"charts: {len(F)} faces, {ch.flat} flat pieces, {len(ch.members)} after unfolding, {area:.0f} m2", flush=True)
    lo, hi, best = 8.0, None, None

    def need(s):
        return sum((i.mask.sum() * 1.06 if i.mask is not None else (i.w + GAP) * (i.h + GAP)) for i in make_items(ch, s))
    # first guess from the area, then a fixed ladder of refinements
    a, b = 8.0, 80.0
    for _ in range(12):
        m = (a + b) / 2
        a, b = (m, b) if need(m) < 0.93 * SIZE * SIZE else (a, m)
    s, step = a, 0.02 * a
    for _ in range(9):
        items = pack(make_items(ch, s))
        if not quiet:
            print(f"  {s:.2f} px/m {'fits' if items else 'is too large'}", flush=True)
        if items:
            best, lo = (s, items), s
        else:
            hi = s
        if best and hi and hi - lo < 0.012 * lo:
            break
        s = (lo + hi) / 2 if best and hi else (s + step if best else s - step)
    scale, items = best
    out = [None] * len(F)
    for it in items:
        R, low, k = it.to
        members = ch.members[it.chart]
        flat = [(ch.uv[i] @ R.T - low) * k for i in members]
        if it.turned:                                     # quarter turn, never a mirror image
            flat = [np.stack([it.w - q[:, 1], q[:, 0]], -1) for q in flat]
        now = settle(flat, [ch.split[i] for i in members], it.w, it.h)
        for i, q in zip(members, now):
            out[i] = (q + [it.x, it.y]) / SIZE
    return np.concatenate(out), ch.owner.copy(), {"scale": scale, "charts": len(items), "area": float(area)}


# ---------------------------------------------------------------- terrain
def radial(r, full, free, limit, far):
    """Radius on the map in pixels: slope full up to free, then a slope that falls smoothly so that far lands on limit."""
    grid = np.linspace(0, far, 1201)
    lo, hi = 1e-3, 400.0
    limit = np.asarray(limit, float)
    lo, hi = np.full(limit.shape, lo), np.full(limit.shape, hi)

    def total(a):
        g = full / (1 + (np.maximum(grid - free, 0)[None] / a[:, None]) ** 2)
        c = np.concatenate([np.zeros((len(a), 1)), np.cumsum((g[:, 1:] + g[:, :-1]) / 2 * np.diff(grid), 1)], 1)
        return c
    for _ in range(50):
        m = np.sqrt(lo * hi)
        big = total(m)[:, -1] > limit
        lo, hi = np.where(big, lo, m), np.where(big, m, hi)
    c = total(lo)
    return np.array([np.interp(q, grid, row) for q, row in zip(np.asarray(r, float), c)])


PLAZA = 31.0           # pixels per metre around the tree
FREE = 12.0            # metres that keep this scale, beyond them it falls smoothly
CENTRE = 790.0         # pixels from the left and the lower border to the middle of the snow
SHEAR = 0.8            # largest change of the way per radian, relative
TURN = math.radians(135)   # south points at the corner with the stones, north has the longest way to the border


def spread(q, tri):
    """Move small detached pieces by a few pixels where they come too close to their neighbours."""
    piece = islands(q[tri])
    size = np.bincount(piece)
    for p in np.argsort(size, kind="stable")[:-1]:
        near = dilate(cover(q[tri[piece != p]], SIZE, SIZE), GAP)
        ids = np.unique(tri[piece == p])
        steps = sorted(((x, y) for x in range(-12, 13) for y in range(-12, 13)), key=lambda v: (v[0] ** 2 + v[1] ** 2, v))
        for v in steps:
            if not (cover(q[tri[piece == p]] + v, SIZE, SIZE) & near).any():
                q[ids] += v
                break
        else:
            raise RuntimeError("no room for a detached piece")
    return q


def terrain(snow, stones, ice, rink, far=60.0):
    """UVs per vertex for (vertices, triangles) of the snow, the paving and the ice.

    The snow fills the atlas around CENTRE. The stones lie in the opposite corner at the scale of the plaza.
    The ice takes the hole that the snow leaves for it, slightly shrunk to keep the gap.
    """
    R = np.array([[math.cos(TURN), -math.sin(TURN)], [math.sin(TURN), math.cos(TURN)]])
    q = np.asarray(stones[0], float)[:, :2] @ R.T * PLAZA
    q = q + (SIZE - EDGE - 1) - q.max(0)
    # free way from the middle of the snow in every direction: the square, cut by a straight line in front of the stones.
    # the region stays convex, so that the long outer edges of the terrain cannot leave it
    ang = np.arange(1440) / 1440 * 2 * math.pi
    d = np.stack([np.cos(ang), np.sin(ang)], -1)
    room = np.concatenate([(SIZE - EDGE - 1 - CENTRE) / np.maximum(d, 1e-9), (EDGE + 1 - CENTRE) / np.minimum(d, -1e-9)], 1)
    line = (q[np.unique(stones[1])].sum(1).min() - 2 * CENTRE) / math.sqrt(2) - GAP - 3
    way = np.minimum(room.min(1), line / np.maximum(d.sum(1) / math.sqrt(2), 1e-9))
    # neighbouring directions may differ only gently, or the map would be sheared
    turn = np.abs((ang[:, None] - ang[None] + math.pi) % (2 * math.pi) - math.pi)
    way = (way[None] * np.exp(SHEAR * turn)).min(1)

    # the rim of the terrain is a polygon: between two of its corners the border of the map is a straight line as well
    rim = np.asarray(snow[0], float)[:, :2] @ R.T
    rim = np.sort(np.arctan2(rim[:, 1], rim[:, 0])[np.hypot(rim[:, 0], rim[:, 1]) > far - 1e-3] % (2 * math.pi))
    reach = np.interp(rim, np.append(ang, 2 * math.pi), np.append(way, way[0]))
    rim, reach = np.concatenate([rim[-1:] - 2 * math.pi, rim, rim[:1] + 2 * math.pi]), np.concatenate([reach[-1:], reach, reach[:1]])

    def warp(xy):
        p = np.asarray(xy, float)[:, :2] @ R.T
        r, a = np.hypot(p[:, 0], p[:, 1]), np.arctan2(p[:, 1], p[:, 0]) % (2 * math.pi)
        k = np.clip(np.searchsorted(rim, a, side="right") - 1, 0, len(rim) - 2)

        def chord(w0, w1):
            return w0 * w1 * np.sin(rim[k + 1] - rim[k]) / (w0 * np.sin(a - rim[k]) + w1 * np.sin(rim[k + 1] - a))
        rho = radial(r * far / chord(far, far), PLAZA, FREE, chord(reach[k], reach[k + 1]), far)
        return p / np.maximum(r, 1e-9)[:, None] * rho[:, None] + CENTRE
    s = spread(warp(snow[0]), snow[1])
    near = dilate(cover(s[snow[1]], SIZE, SIZE), GAP)
    flat = np.asarray(ice[0], float)[:, :2]
    for k in np.arange(0.96, 0.6, -0.01):
        i = warp(rink + (flat - rink) * k)
        if not (cover(i[ice[1]], SIZE, SIZE) & near).any():
            break
    else:
        raise RuntimeError("the ice does not fit into the snow")
    return s / SIZE, q / SIZE, i / SIZE, {"ice_scale": round(float(k), 2), "way": [round(float(way.min())), round(float(way.max()))]}


# ---------------------------------------------------------------- the check
def islands(tri, eps=1e-6):
    """Connected pieces of a UV triangle soup (n, 3, 2): triangles that share a UV point."""
    q = np.round(tri.reshape(-1, 2) / eps).astype(np.int64)
    _, v = np.unique(q, axis=0, return_inverse=True)
    v = v.reshape(-1, 3)
    label = np.arange(v.max() + 1)
    while True:                                # smallest label spreads over every triangle until nothing changes
        low = label[v].min(1)
        new = label.copy()
        np.minimum.at(new, v.reshape(-1), np.repeat(low, 3))
        new = new[new]
        if (new == label).all():
            break
        label = new
    return np.unique(label[v[:, 0]], return_inverse=True)[1].reshape(-1)


def measure(tri, size=SIZE, reach=12):
    """tri: (n, 3, 2) UVs of one atlas. Pixels are counted at their centres, gaps between touched pixels."""
    T = tri * size
    piece = islands(tri)
    hits = np.zeros((size, size), np.int32)
    label = np.full((size, size), -1, np.int64)
    mixed = 0
    for t, p in zip(T, piece):
        r = raster(t, size, size, 0.0)
        if r:
            hits[r[0], r[1]] += r[2]
        r = raster(t, size, size, 0.5)
        if r:
            sub = label[r[0], r[1]]
            mixed += int((r[2] & (sub >= 0) & (sub != p)).sum())
            sub[r[2]] = p
    # smallest number of empty pixels between two pieces, rows, columns and diagonals (Chebyshev)
    gap = 0 if mixed else None
    if gap is None:
        for d in range(1, reach + 1):
            close = False
            for dy in range(0, d + 1):
                for dx in range(-d, d + 1):
                    if max(abs(dy), abs(dx)) != d:
                        continue
                    a = label[: size - dy, max(-dx, 0): size - max(dx, 0)]
                    b = label[dy:, max(dx, 0): size - max(-dx, 0)]
                    if ((a >= 0) & (b >= 0) & (a != b)).any():
                        close = True
                        break
                if close:
                    break
            if close:
                gap = d - 1
                break
    border = np.nonzero((label >= 0).any(1))[0], np.nonzero((label >= 0).any(0))[0]
    return {"pieces": int(piece.max()) + 1, "overlap_pixels": int((hits > 1).sum()), "min_gap_pixels": gap if gap is not None else f">{reach - 1}",
            "border_pixels": int(min(border[0][0], border[1][0], size - 1 - border[0][-1], size - 1 - border[1][-1])),
            "covered": float((label >= 0).mean()), "uv_min": tri.min((0, 1)).tolist(), "uv_max": tri.max((0, 1)).tolist()}
