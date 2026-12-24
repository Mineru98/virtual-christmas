"""Build the village ground: terrain, rink, lamps, switches, bonfire, benches, snow walls, mountains.

blender -b --factory-startup -P build-ground.py -- [--root DIR]
Writes blender/village-ground.blend and blender/colliders-ground.json below the output root.
"""
import argparse
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import groundkit as gk
import materials
from common import normalize, smoothstep
from groundkit import Part, SEED, TAU, lathe, placed, plank_uv, scaled_uv

UP = np.array([0.0, 0.0, 1.0])

# bake lights: radiant watts of Blender point lights and colour temperature
LAMP_WATTS, LAMP_K = 520.0, 2450
FIRE_WATTS, FIRE_K = 340.0, 2050

# colour multipliers of the shared textures
IRON = (0.050, 0.052, 0.060)
IRON_WORN = (0.12, 0.118, 0.125)
FIR = np.array([0.050, 0.140, 0.066])
RIBBON = (0.62, 0.030, 0.035)
RED_PAINT = (0.85, 0.060, 0.045)
WOOD = np.array([0.52, 0.36, 0.245])
WOOD_DARK = np.array([0.33, 0.215, 0.145])
BARK = np.array([0.26, 0.195, 0.150])
CUT = np.array([0.88, 0.72, 0.52])
CHAR = np.array([0.055, 0.048, 0.046])
SNOW = np.array([1.0, 1.0, 1.0])


def bottom_density(verts, faces, top=1.0, low=0.4):
    """Undersides are hardly seen and get fewer lightmap texels."""
    out = []
    v = np.asarray(verts, float)
    for f in faces:
        p = v[list(f)]
        n = np.cross(p[1] - p[0], p[2] - p[0]) if len(p) == 3 else np.cross(p[2] - p[0], p[3] - p[1])
        out.append(low if n[2] < -0.5 * np.linalg.norm(n) else top)
    return out


# ---------------------------------------------------------------- terrain
def spacing(x, y):
    """Wanted distance between terrain vertices in metres."""
    r = np.hypot(x, y)
    e = gk.edge_distance(x, y)
    plaza = np.where(e < 0, 0.33 + 0.9 * smoothstep(0.25, 0.8, -e), 0.33 + 0.54 * smoothstep(0.30, 1.1, e))
    d = gk.rink_distance(x, y)
    out = np.where(r < 16.0, plaza, 1.85)
    bank = np.stack([gk.plaza_bank(x + dx, y + dy) for dx, dy in ((0, 0), (0.6, 0), (-0.6, 0), (0, 0.6), (0, -0.6))]).max(0)
    out = np.where((bank > 0.002) & (r > 15), np.minimum(out, 0.66), out)
    m = gk.path_mask(x, y)
    edge = smoothstep(0.02, 0.2, m) * (1 - smoothstep(0.8, 0.98, m))
    out = np.where(r > 15.5, np.minimum(out, 1.55 - 0.45 * edge), out)
    out = np.where((r > 15.5) & (m >= 0.8), np.minimum(out, 1.0), out)
    out = np.where(d < 2.6, np.minimum(out, 0.47 + 0.9 * smoothstep(1.2, 2.6, d)), out)
    far = 1.75 + 3.9 * np.clip((r - 31) / 25, 0, 1)
    return np.where((r > 31) & (d > 2.6), np.maximum(far, out), out)


def print_points():
    """Vertices that carry the footprints: the edge of the dent and its floor."""
    out = []
    for px, py, h, _ in gk.prints():
        q = np.concatenate([gk.print_ring(1.16, 8), gk.print_ring(0.70, 6, 0.5)])
        out.append(np.stack([px + q[:, 0] * math.cos(h) - q[:, 1] * math.sin(h), py + q[:, 0] * math.sin(h) + q[:, 1] * math.cos(h)], -1))
    return np.concatenate(out)


def near_print(p):
    bad = np.zeros(len(p), bool)
    for px, py, h, _ in gk.prints():
        dx, dy = p[:, 0] - px, p[:, 1] - py
        u, v = dx * math.cos(h) + dy * math.sin(h), -dx * math.sin(h) + dy * math.cos(h)
        bad |= np.hypot(u / (gk.PRINT_LEN + 0.11), v / (gk.PRINT_WID + 0.11)) < 1
    return bad


def scatter_points(scale, edge, rails):
    rng = np.random.default_rng([SEED, 100])
    want = lambda x, y: spacing(x, y) * scale
    pts = []
    for lo, hi, n in ((0, 16.2, 330000), (16.2, 33, 260000), (33, gk.TERRAIN_R - 1.5, 30000)):
        r = np.sqrt(rng.uniform(lo * lo, hi * hi, n))
        a = rng.uniform(0, TAU, n)
        x, y = r * np.cos(a), r * np.sin(a)
        area = math.pi * (hi * hi - lo * lo) / n
        keep = rng.uniform(0, 1, n) < np.minimum(area * 9.0 / want(x, y) ** 2, 1.0)
        pts.append(np.stack([x[keep], y[keep]], -1))
    p = np.concatenate(pts)
    p = p[gk.rink_distance(p[:, 0], p[:, 1]) > -0.02]
    p = p[~near_print(p)]
    p = p[rng.permutation(len(p))]
    s = want(p[:, 0], p[:, 1])
    kd = KDTree(len(p))
    for i, q in enumerate(p):
        kd.insert((q[0], q[1], 0), i)
    kd.balance()
    alive = np.ones(len(p), bool)
    for q in edge:
        for _, j, _ in kd.find_range((q[0], q[1], 0), 0.16):
            alive[j] = False
    for q in rails:
        for _, j, _ in kd.find_range((q[0], q[1], 0), 0.52):
            alive[j] = False
    chosen = []
    for i in range(len(p)):
        if alive[i]:
            chosen.append(i)
            for _, j, _ in kd.find_range((p[i, 0], p[i, 1], 0), s[i]):
                alive[j] = False
    return p[chosen]


def terrain(collection):
    n_out, n_rink = 40, 96
    a = np.arange(n_out) / n_out * TAU
    outer = gk.TERRAIN_R * np.stack([np.cos(a), np.sin(a)], -1)
    b = np.arange(n_rink) / n_rink * TAU
    shore = gk.RINK_C + np.stack([np.cos(b), np.sin(b)], -1) * (gk.RINK_R - 0.34)
    lines = gk.cover_edges()
    edge = np.concatenate(lines)
    n_cover = len(edge)
    shores = gk.shore_line()
    lines = lines + shores
    edge = np.concatenate(lines)
    rails = gk.path_rails()
    inner = scatter_points(1.0, edge, rails)
    pts = np.concatenate([outer, shore, edge, inner, rails, print_points()])
    edges = [(i, (i + 1) % n_out) for i in range(n_out)] + [(n_out + i, n_out + (i + 1) % n_rink) for i in range(n_rink)]
    k0 = n_out + n_rink
    for line in lines:
        edges += [(k0 + i, k0 + (i + 1) % len(line)) for i in range(len(line))]
        k0 += len(line)
    first, count = n_out + n_rink, len(edge)
    fixed = {tuple(sorted(e)) for e in edges}
    for _ in range(3):
        v2, _, tris, orig, _, _ = delaunay_2d_cdt([Vector(p) for p in pts], edges, [], 0, 1e-6)
        if len(v2) != len(pts):
            raise RuntimeError("terrain points coincide")
        # a tongue of snow between two edges needs vertices of its own, or it would lie flat on the stones
        spans = {tuple(sorted((orig[t[i]][0], orig[t[(i + 1) % 3]][0]))) for t in tris for i in range(3)} - fixed
        spans = np.array(sorted(e for e in spans if first <= e[0] < first + n_cover and first <= e[1] < first + n_cover))
        mid = (pts[spans[:, 0]] + pts[spans[:, 1]]) / 2
        width = np.linalg.norm(pts[spans[:, 0]] - pts[spans[:, 1]], axis=1)
        high = gk.ground_height(mid[:, 0], mid[:, 1], False) - gk.stone_height(mid[:, 0], mid[:, 1])
        extra = []
        for p in mid[(width > 0.14) & (high > 0.010)]:
            if all(np.hypot(*(p - q)) > 0.13 for q in extra):
                extra.append(p)
        if not extra:
            break
        pts = np.concatenate([pts, extra])
    P = np.array([v[:] for v in v2])
    T = np.array(tris)
    c = P[T].mean(1)
    T = T[gk.rink_distance(c[:, 0], c[:, 1]) > -0.36]
    e1, e2 = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
    flip = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] < 0
    T[flip] = T[flip][:, ::-1]
    x, y = P[:, 0], P[:, 1]
    z = gk.ground_height(x, y)
    on_edge = np.array([any(n_out + n_rink <= k < n_out + n_rink + len(edge) for k in o) for o in orig])
    z[on_edge] = np.where(gk.rink_distance(x, y) < 0.6, 0.0, gk.stone_height(x, y) - 0.004)[on_edge]
    lift = z - gk.stone_height(x, y)
    # faces that lie wholly under the paving are never seen
    low = np.where(on_edge, 0.0, lift)
    c = P[T].mean(1)
    middle = gk.ground_height(c[:, 0], c[:, 1]) - gk.stone_height(c[:, 0], c[:, 1])
    buried = (low[T] <= 0).all(1) & (middle < 0.002) & (np.hypot(c[:, 0], c[:, 1]) < 16) & (gk.rink_distance(c[:, 0], c[:, 1]) > 0.7)
    T = T[~buried]
    used = np.unique(T)
    remap = np.full(len(P), -1)
    remap[used] = np.arange(len(used))
    P, z, lift, T = P[used], z[used], lift[used], remap[T]
    x, y = P[:, 0], P[:, 1]
    r = np.hypot(x, y)

    m = gk.path_mask(x, y) * gk.trodden_from(r)
    tone = 0.90 + 0.13 * gk.N_TONE(x, y, 6.5) + 0.08 * gk.N_TONE(x + 90, y, 2.7)
    tone = np.minimum(tone, 1.0)
    col = tone[:, None] * np.ones(3)
    # trampled snow: a little darker, slightly warm from the grit
    grit = 0.55 + 0.10 * gk.N_FINE(x, y, 1.3)
    walked = np.clip(m, 0, 1)[:, None]
    col = col * (1 - walked) + (grit[:, None] * np.array([1.02, 0.99, 0.95])) * walked
    # the thin margin over the stones is packed and wet
    thin = (1 - smoothstep(0.010, 0.048, lift)) * (r < 16)
    col = col * (1 - 0.30 * thin[:, None] * np.array([0.93, 1.0, 1.02]))
    col = col * (1 - 0.30 * gk.footprints(x, y)[1])[:, None]
    # hollows between the banks receive less light from the sky
    far = smoothstep(33, 50, r)
    col = col * (1 - 0.10 * far)[:, None]

    uv = gk.snow_uv(x, y)
    rc = np.hypot(*P[T].mean(1).T)
    mc = np.clip(m[T].mean(1), 0, 1)
    dens = np.where(rc < 16.4, 1.0, np.where(mc > 0.5, 1.0, np.where(rc < gk.WALK_R, 0.7, 0.25)))
    part = Part("snow")
    part.add(np.stack([x, y, z], -1), T.tolist(), [uv[t] for t in T], col, dens)
    snow = part.build("terrain-snow", collection, "terrain")

    # surface of the snow mesh itself, for hiding paving that is completely covered
    from mathutils.bvhtree import BVHTree
    tree = BVHTree.FromPolygons(np.stack([x, y, z], -1).tolist(), T.tolist())
    return snow, tree, np.concatenate(gk.cover_edges(0.08, 0.05, 0.0))


def paving(collection, snow_tree, edge):
    """Rings of stones around the tree. Texture rows run along the rings and every UV seam lies on a snowy joint."""
    rng = np.random.default_rng([SEED, 200])
    tile = materials.TILE["cobble"]
    joints = [0.0801, 0.4854, 0.7969]            # rows of the texture where the joint is continuous snow
    bands, v, r, k = [], joints[0], 0.55, 0
    while r < 16.2:
        nxt = joints[(k + 1) % 3] + (k + 1) // 3
        r1 = r + (nxt - v) * tile
        bands.append((r, r1, v, nxt))
        r, v, k = r1, nxt, k + 1
    n = 60
    ang = np.arange(n) / n * TAU
    radii = [b[0] for b in bands] + [bands[-1][1]]
    V = np.concatenate([np.stack([q * np.cos(ang), q * np.sin(ang), np.zeros(n)], -1) for q in radii])
    V[:, 2] = gk.stone_height(V[:, 0], V[:, 1])
    F, UV, C2 = [], [], []
    shift = rng.uniform(0, 1, len(bands))
    for i, (r0, r1, v0, v1) in enumerate(bands):
        mid = (r0 + r1) / 2
        rep = max(1, round(TAU * mid / tile))
        for j in range(n):
            q = (j + 1) % n
            u0, u1 = shift[i] - j / n * rep, shift[i] - (j + 1) / n * rep
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + q, i * n + q
            quad = [[u0, v0], [u0, v1], [u1, v1], [u1, v0]]
            for tri in ((0, 1, 2), (0, 2, 3)) if (i + j) % 2 else ((0, 1, 3), (1, 2, 3)):
                F.append([(a, b, c, d)[t] for t in tri])
                UV.append([quad[t] for t in tri])
    # centre below the planter
    V = np.concatenate([V, [[0, 0, 0]]])
    for j in range(n):
        q = (j + 1) % n
        F.append([len(V) - 1, j, q])
        UV.append([(V[k][:2] / tile).tolist() for k in F[-1]])

    def hidden(f):
        p = V[f]
        # an edge of the snow inside the face means that some of it shows
        m = np.linalg.solve(np.stack([p[1] - p[0], p[2] - p[0]], 1)[:2], (edge - p[0, :2]).T)
        if ((m[0] > -0.03) & (m[1] > -0.03) & (m.sum(0) < 1.03)).any():
            return False
        for w0 in np.linspace(0, 1, 9):
            for w1 in np.linspace(0, 1 - w0, 8):
                s = p[0] * w0 + p[1] * w1 + p[2] * (1 - w0 - w1)
                if gk.rink_distance(s[0], s[1]) < 0.8:
                    continue                     # snow or ice, and never level with the ice
                hit = snow_tree.ray_cast(Vector((s[0], s[1], 5.0)), Vector((0, 0, -1)), 10.0)
                if hit[0] is None or hit[0].z < s[2] + 0.004:
                    return False
        return True
    keep = [i for i, f in enumerate(F) if not hidden(f)]
    F, UV = [F[i] for i in keep], [UV[i] for i in keep]
    used = sorted({k for f in F for k in f})
    remap = {k: i for i, k in enumerate(used)}
    V = V[used]
    F = [[remap[k] for k in f] for f in F]
    x, y = V[:, 0], V[:, 1]
    rr = np.hypot(x, y)
    tone = 0.86 + 0.15 * gk.N_TONE(x, y, 5.0) + 0.09 * gk.N_TONE(x, y + 70, 2.4)
    wet = np.zeros(len(x))
    for line, half, k in gk.LANES.values():
        wet = np.maximum(wet, k * np.exp(-(gk.polyline_distance(x, y, line) / (half * 1.2)) ** 2))
    wet = np.maximum(wet, 1 - smoothstep(3.0, 6.5, rr))
    tone = tone * (1 - 0.20 * wet)
    col = np.clip(tone, 0.45, 1.0)[:, None] * np.array([1.0, 0.975, 0.95])
    part = Part("cobble")
    part.add(V, F, UV, col, 1.0)
    return part.build("terrain-cobble", collection, "terrain")


# ---------------------------------------------------------------- rink
def rink(collection):
    rings = [(0.36, 14), (0.70, 30), (1.0, 72)]
    P = [np.zeros((1, 2))]
    for k, n in rings:
        a = (np.arange(n) + 0.3 * (n < 72)) / n * TAU
        P.append(k * np.stack([np.cos(a), np.sin(a)], -1))
    P = np.concatenate(P)
    _, _, tris, _, _, _ = delaunay_2d_cdt([Vector(p) for p in P], [], [], 0, 1e-7)
    Q = gk.RINK_C + P * gk.RINK_R
    T = []
    for t in tris:
        a, b, c = Q[list(t)]
        e1, e2 = b - a, c - a
        T.append(list(t) if e1[0] * e2[1] - e1[1] * e2[0] > 0 else list(t)[::-1])
    x, y = Q[:, 0], Q[:, 1]
    q = np.hypot(P[:, 0], P[:, 1])
    tone = 0.80 + 0.13 * q ** 2 + 0.10 * gk.N_TONE(x, y, 4.0)
    ang = 0.55
    uv = np.stack([x * math.cos(ang) - y * math.sin(ang), x * math.sin(ang) + y * math.cos(ang)], -1)
    uv = (uv + 0.35 * np.stack([gk.N_WARP_U(x, y, 9.0), gk.N_WARP_V(x, y, 9.0)], -1)) / materials.TILE["ice"]
    part = Part("ice")
    part.add(np.stack([x, y, np.zeros(len(x))], -1), T, [uv[t] for t in T], np.clip(tone, 0, 1)[:, None] * np.ones(3), 1.0)
    return part.build("rink-ice", collection, "terrain")


# ---------------------------------------------------------------- soft snow on objects
def pillow(part, outline, z0, height, rng, rings=((1.0, 0.0), (1.05, 0.38), (0.80, 0.86)), top=1.0, skew=None, noise=0.10, tone=1.0, density=1.0):
    """Rounded snow over a star shaped outline (N, 2 or 3). rings: (scale, share of the height)."""
    o = np.asarray(outline, float)
    if o.shape[1] == 2:
        o = np.concatenate([o, np.full((len(o), 1), z0)], 1)
    c = o.mean(0)
    n = len(o)
    V = []
    for i, (k, h) in enumerate(rings):
        jit = 1 + noise * 0.35 * rng.standard_normal(n) * (i > 0)
        p = c + (o - c) * np.stack([k * jit, k * jit, np.ones(n)], -1)
        p[:, 2] += height * h * (1 + noise * rng.standard_normal(n))
        V.append(p)
    apex = c.copy()
    apex[2] += height * top
    if skew is not None:
        apex[:2] += skew
    V.append(apex[None])
    V = np.concatenate(V)
    F = []
    for i in range(len(rings) - 1):
        for j in range(n):
            k = (j + 1) % n
            F.append([i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j])
    last = (len(rings) - 1) * n
    F += [[last + j, last + (j + 1) % n, len(V) - 1] for j in range(n)]
    shade = np.concatenate([np.full(n, 0.86 if i == 0 else 0.96) for i in range(len(rings))] + [[1.0]])
    uv = (V[:, :2] + V[:, 2:] * [0.6, 0.8] + rng.uniform(0, 3, 2)) / materials.TILE["snow"]
    part.add(V, F, [uv[f] for f in F], shade[:, None] * tone * SNOW, density)


def skirt(part, center, radius, width, height, sides, rng):
    """Low mound of snow around a foot. Its rim dips just below the ground."""
    a = np.arange(sides) / sides * TAU
    wob = 1 + 0.16 * rng.standard_normal(sides)
    V = []
    for rad, z in ((radius + width, -0.008), (radius + width * 0.42, height * 0.34), (radius - 0.02, height)):
        q = radius + (rad - radius) * wob if rad > radius else np.full(sides, rad)
        x, y = center[0] + q * np.cos(a), center[1] + q * np.sin(a)
        base = np.maximum(gk.ground_height(x, y), gk.stone_height(x, y))
        V.append(np.stack([x, y, base + z], -1))
    V = np.concatenate(V)
    F = [[i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j] for i in range(2) for j in range(sides)]
    uv = gk.snow_uv(V[:, 0], V[:, 1])
    part.add(V, F, [uv[f] for f in F], (0.92, 0.92, 0.92))


# ---------------------------------------------------------------- lamps
def fir_bunch(rng, z_top, z_low, count):
    """Fir twigs tied to the post: slim pyramids that hang outwards in dense, uneven tiers."""
    V, F, col = [], [], []
    for i in range(count):
        t = (i + 0.5) / count
        a = i * 2.39996 + rng.uniform(-0.25, 0.25)
        z = z_top + (z_low - z_top) * t
        out = np.array([math.cos(a), math.sin(a), 0])
        side = np.array([-math.sin(a), math.cos(a), 0])
        dip = rng.uniform(0.25, 0.95) + 0.35 * t
        if i % 4 == 0:
            dip = -rng.uniform(0.1, 0.8)
        d = normalize(out * math.cos(dip) - UP * math.sin(dip) + side * rng.uniform(-0.35, 0.35))
        up = normalize(np.cross(side, d))
        up = up if up[2] > 0 else -up
        side = np.cross(d, up)
        L = rng.uniform(0.155, 0.225) * (1.10 - 0.55 * abs(t - 0.5))
        w, h = L * rng.uniform(0.17, 0.25), L * 0.12
        root = out * 0.028 + UP * z
        mid = root + d * L * 0.40 - up * h                       # both edges hang below the spine
        b = len(V)
        V += [root, mid + side * w, mid - side * w, root + d * L]
        F += outward(np.array(V[b:]), [[0, 1, 3], [0, 3, 2], [0, 2, 1], [1, 2, 3]], b)
        green = FIR * rng.uniform(0.75, 1.35)
        snow = float(smoothstep(0.35, 0.9, up[2])) * rng.uniform(0.0, 0.8) * (dip > 0)
        col += [green * 0.45 * (1 - snow) + 0.55 * snow, green, green, green * 1.6]
    V = np.array(V)
    return V, F, np.array(col)


def bow(z):
    """Flat ribbon bow in the plane y = 0 looking to -Y: two loops, two tails and a knot, with thickness."""
    V, F = [], []

    def slab(front, depth):
        """front: outline (x, z) counter-clockwise seen from -Y; its middle bulges forward."""
        o = np.array(front, float)
        n, b = len(o), len(V)
        c = o.mean(0)
        for px, pz in o:
            V.append([px, 0.0, z + pz])
        V.append([c[0], -depth, z + c[1]])
        V.append([c[0], depth * 0.6, z + c[1]])
        for i in range(n):
            j = (i + 1) % n
            F.append([b + i, b + j, b + n])
            F.append([b + j, b + i, b + n + 1])
    for s in (-1, 1):
        loop = [(0.0, -0.015), (0.075, -0.055), (0.125, -0.010), (0.105, 0.055), (0.045, 0.045), (0.0, 0.018)]
        tail = [(0.004, 0.0), (0.035, -0.140), (0.060, -0.115), (0.085, -0.150), (0.030, -0.010)]
        for shape, d in ((loop, 0.040), (tail, 0.014)):
            q = [(s * a, b) for a, b in shape]
            slab(q if s > 0 else q[::-1], d)
    slab([(-0.024, -0.024), (0.024, -0.024), (0.024, 0.024), (-0.024, 0.024)], 0.055)
    return np.array(V), F


def lamps(collection, spots_col, lights_col):
    iron, snow, cloth, glass = Part("metal"), Part("snow"), Part("fabric"), Part("glow")
    u0, v0, u1, v1 = materials.glow_regions()["bulb"]["uv"]
    um, vm, uw, vw = (u0 + u1) / 2, (v0 + v1) / 2, (u1 - u0) * 0.4, (v1 - v0) * 0.4
    foot = [(0.205, -0.03), (0.205, 0.10), (0.150, 0.155), (0.138, 0.42), (0.060, 0.62)]
    post = [(0.050, 0.575), (0.078, 0.68), (0.044, 0.77), (0.034, 2.52), (0.060, 2.58), (0.080, 2.80)]
    z0, z1, r0, r1 = 2.80, 3.13, 0.105, 0.175          # glass
    centers = []
    for k, p in enumerate(gk.LAMPS):
        rng = np.random.default_rng([SEED, 300, k])
        yaw = math.atan2(-p[1], -p[0]) + math.pi / 2          # front (-Y) looks at the plaza centre
        ground = float(max(gk.ground_height(*p), gk.stone_height(*p)))
        at = (p[0], p[1], 0.0)

        def put(part, V, F, uv=None, **kw):
            W = placed(V, at, yaw)
            kw.setdefault("density", bottom_density(W, F))
            part.add(W, F, uv, **kw)
        for prof, sides in ((foot, 8), (post, 6)):
            V, F, UV = lathe(prof, sides, math.pi / sides)
            put(iron, V, F, scaled_uv(UV, iron.tile), col=IRON)
        # glass, corner bars and roof of the lantern
        V, F, UV = lathe([(r0, z0), (r1, z1)], 6)
        W = placed(V, at, yaw)
        glass.add(W, F, [[[um - uw, vm - vw], [um + uw, vm - vw], [um + uw, vm + vw], [um - uw, vm + vw]]] * 6, smooth=False)
        a = np.arange(6) / 6 * TAU
        for q in a:
            d, s = np.array([math.cos(q), math.sin(q), 0]), np.array([-math.sin(q), math.cos(q), 0])
            V = []
            for rad, z in ((r0, z0), (r1, z1)):
                V += [d * (rad - 0.012) - s * 0.017 + UP * z, d * (rad + 0.014) + UP * z, d * (rad - 0.012) + s * 0.017 + UP * z]
            put(iron, V, [[0, 1, 4, 3], [1, 2, 5, 4]], col=IRON, smooth=False)
        V, F, UV = lathe([(0.045, z0 - 0.014), (r0 + 0.022, z0 - 0.006), (r0 + 0.018, z0 + 0.022), (r0 - 0.01, z0 + 0.022)], 6)
        put(iron, V, F[:12], scaled_uv(UV[:12], iron.tile), col=IRON, smooth=False)
        V, F, UV = lathe([(r1 - 0.03, z1 - 0.012), (r1 + 0.055, z1 - 0.004), (r1 + 0.047, z1 + 0.012), (0.09, z1 + 0.030)], 6)
        put(iron, V, F, scaled_uv(UV, iron.tile), col=IRON, smooth=False)
        # thick snow on the roof and the finial above it
        o = np.stack([(r1 + 0.054) * np.cos(np.arange(8) / 8 * TAU), (r1 + 0.054) * np.sin(np.arange(8) / 8 * TAU)], -1)
        q = placed(np.concatenate([o, np.full((8, 1), z1 + 0.001)], 1), at, yaw)
        pillow(snow, q, 0, 0.165, rng, rings=((0.78, 0.055), (1.07, 0.30), (0.74, 0.80)), noise=0.05,
               skew=rng.uniform(-0.015, 0.015, 2))
        V, F, UV = lathe([(0.018, z1 + 0.14), (0.034, z1 + 0.215), (0.004, 3.40)], 5)
        put(iron, V, F, scaled_uv(UV, iron.tile), col=IRON)
        # fir garland with ribbon, snow around the foot
        V, F, col = fir_bunch(rng, 2.49, 2.17, 34)
        put(cloth, V, F, col=col, smooth=False)
        V, F = bow(2.37)
        V = V * [1.15, 1, 1] + [0, -0.150, 0]
        shade = np.where(V[:, 1:2] < -0.165, 1.0, 0.62) * np.array(RIBBON)
        put(cloth, V, F, col=shade)
        skirt(snow, p, 0.20, 0.38, 0.075, 8, rng)
        c = np.array([p[0], p[1], 2.975])
        centers.append(c)
        empty(f"fx-lamp-{k + 1:02d}", c, spots_col)
        L = bpy.data.lights.new(f"light-lamp-{k + 1:02d}", "POINT")
        L.energy, L.color, L.shadow_soft_size = LAMP_WATTS, gk.blackbody(LAMP_K), 0.11
        lo = bpy.data.objects.new(L.name, L)
        lo.location = c
        lights_col.objects.link(lo)
    obs = [iron.build("lamps-metal", collection, "buildings", 50), snow.build("lamps-snow", collection, "buildings"),
           cloth.build("lamps-fabric", collection, "buildings", weld=False)]          # the loops of a bow touch in one point
    g = glass.build("emissive-lamps", collection)
    g.visible_shadow = False           # the bake lights sit inside the glass
    return obs + [g]


# ---------------------------------------------------------------- blocks of wood and iron
def bevel_box(size, bevel, bottom=False, back=True):
    """Box with chamfered edges around the origin of its base. Returns vertices, faces and an axis per face."""
    hx, hy, hz = size[0] / 2, size[1] / 2, size[2]
    V, ids = [], {}

    def vert(sx, sy, sz, ax):
        key = (sx, sy, sz, ax)
        if key not in ids:
            q = np.array([sx * hx, sy * hy, hz if sz > 0 else 0.0])
            for k, sg in enumerate((sx, sy, sz)):
                if k != ax and not (k == 2 and sz < 0 and not bottom):
                    q[k] -= sg * bevel
            ids[key] = len(V)
            V.append(q)
        return ids[key]
    F, A = [], []

    def face(vs, n, ax):
        p = np.array([V[i] for i in vs])
        c = np.cross(p[1] - p[0], p[2] - p[0])
        F.append(vs if c @ np.array(n, float) > 0 else vs[::-1])
        A.append(ax)
    for ax in range(3):
        for sg in (-1, 1):
            if (ax == 2 and sg < 0 and not bottom) or (ax == 1 and sg > 0 and not back):
                continue
            o = [k for k in range(3) if k != ax]
            vs = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                s = [0, 0, 0]
                s[ax], s[o[0]], s[o[1]] = sg, a, b
                vs.append(vert(*s, ax))
            n = [0, 0, 0]
            n[ax] = sg
            face(vs, n, ax)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        c = 3 - a - b
        for sa in (-1, 1):
            for sb in (-1, 1):
                if b == 2 and sb < 0 and not bottom:
                    continue
                if not back and ((a == 1 and sa > 0) or (b == 1 and sb > 0)):
                    continue
                vs = []
                for ax, sc in ((a, -1), (a, 1), (b, 1), (b, -1)):
                    s = [0, 0, 0]
                    s[a], s[b], s[c] = sa, sb, sc
                    vs.append(vert(*s, ax))
                n = [0, 0, 0]
                n[a], n[b] = sa, sb
                face(vs, n, a)
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                if (sz < 0 and not bottom) or (sy > 0 and not back):
                    continue
                face([vert(sx, sy, sz, 0), vert(sx, sy, sz, 1), vert(sx, sy, sz, 2)], (sx, sy, sz), 2)
    return np.array(V), F, A


def wood_uv(V, F, along, board):
    """Grain runs along the given axis, every piece stays inside one board of the texture."""
    out = []
    V = np.asarray(V, float)
    for f in F:
        p = V[f]
        n = np.abs(np.cross(p[1] - p[0], p[2] - p[0]))
        if n[along] > 0.9 * np.linalg.norm(n):                  # end grain
            a, b = (q for q in range(3) if q != along)
            out.append(plank_uv(p[:, a], p[:, b] - p[:, b].min(), board))
            continue
        n[along] = -1
        k = int(n.argmax())
        other = 3 - along - k
        out.append(plank_uv(p[:, along] + board * 0.37, p[:, other] - p[:, other].min(), board))
    return out


def outward(V, F, first=0):
    """Turn the faces of a convex shape to the outside. first is added to every index."""
    c = V.mean(0)
    out = []
    for f in F:
        p = V[f]
        f = [k + first for k in f]
        out.append(f if np.cross(p[1] - p[0], p[2] - p[0]) @ (p.mean(0) - c) > 0 else f[::-1])
    return out


def switches(collection, spots_col):
    wood, iron, snow = Part("wood"), Part("metal"), Part("snow")
    handles = []
    W, D, H = 0.50, 0.34, 0.98
    pivot = np.array([0.0, -(D / 2 + 0.075), 0.70])
    for i, (side, p) in enumerate(gk.SWITCHES.items()):
        rng = np.random.default_rng([SEED, 400, i])
        at = np.array([p[0], p[1], 0.0])

        def timber(size, pos, along, board, tone):
            V, F, _ = bevel_box(size, 0.010, bottom=True)
            uv = wood_uv(V, F, along, board)
            V = V + np.array(pos) + at
            wood.add(V, F, uv, col=np.array(tone) * rng.uniform(0.9, 1.1), density=[0.4 if n > 0.5 else 1.0 for n in facing(V, F)[:, 1]], smooth=False)

        def facing(V, F):
            q = np.array([np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]) for f in F])
            return normalize(q)
        def corner(sx, sy, rng):
            """Upright post: two outer faces, a chamfer between them and two narrow returns."""
            e, c, t, z1 = 0.010, 0.012, 0.066, H - 0.05
            o = [(W / 2 + e - t, D / 2 - 0.02), (W / 2 + e - t, D / 2 + e), (W / 2 + e - c, D / 2 + e), (W / 2 + e, D / 2 + e - c), (W / 2 + e, D / 2 + e - t), (W / 2 - 0.02, D / 2 + e - t)]
            V = np.array([[sx * a, sy * b, z] for z in (0.0, z1) for a, b in o])
            F = [[q, q + 1, q + 7, q + 6] for q in range(5)]
            if sx * sy > 0:
                F = [f[::-1] for f in F]
            run = np.array([0, 0.03, 0.03 + t - c, 0.045 + t - c, 0.045 + 2 * (t - c), 0.075 + 2 * (t - c)])
            board = 5 + sx + 3 * sy
            uv = [plank_uv(V[f][:, 2] + 0.3 * board, run[np.array(f) % 6], board) for f in F]
            tone = WOOD_DARK * 1.25 * rng.uniform(0.9, 1.1)
            wood.add(V + at, F, uv, np.repeat([tone * 0.75, tone], 6, 0), 1.0 if sy < 0 else 0.4, smooth=False)
        # walls: three upright boards per side straight from the texture, gaps included
        for n, w in (((0, -1), W - 0.06), ((1, 0), D - 0.06), ((0, 1), W - 0.06), ((-1, 0), D - 0.06)):
            n3 = np.array([n[0], n[1], 0.0])
            t = np.array([-n[1], n[0], 0.0])
            off = (W if n[0] else D) / 2 - 0.018
            q = [n3 * off + t * a * w / 2 + UP * z for a, z in ((-1, 0.02), (1, 0.02), (1, H - 0.05), (-1, H - 0.05))]
            c = 3 + i * 5
            k = w / gk.PLANK / 24
            uv = [[z / 2.0 + 0.13 * i, c / 12 + a * k + (0.5 / 12 if n[0] else 0.5 / 12)] for a, z in ((-1, 0.02), (1, 0.02), (1, H - 0.05), (-1, H - 0.05))]
            tone = np.array([WOOD * 0.72, WOOD * 0.72, WOOD, WOOD])
            wood.add(np.array(q) + at, [[0, 1, 2, 3]], [uv], col=tone, density=0.4 if n[1] > 0 else 1.0, smooth=False)
        for sx in (-1, 1):
            for sy in (-1, 1):
                corner(sx, sy, rng)
        timber((W + 0.10, D + 0.09, 0.055), (0, 0, H - 0.055), 0, 7 + i, WOOD_DARK * 1.35)
        # iron plate, ears of the hinge and bolts
        V, F, _ = bevel_box((0.24, 0.030, 0.40), 0.008, bottom=True, back=False)
        iron.add(V + at + [0, -(D / 2 - 0.016), 0.50], F, col=IRON_WORN, smooth=False)
        for sx in (-1, 1):
            V = np.array([[a, b, z] for a in (-0.011, 0.011) for b, z in ((0.05, -0.045), (-0.022, -0.034), (-0.052, 0.0), (-0.022, 0.034), (0.05, 0.045))])
            F = [[4, 3, 2, 1, 0], [5, 6, 7, 8, 9]] + [[q, q + 1, q + 6, q + 5] for q in range(4)]
            iron.add(V + at + [sx * 0.050, -(D / 2 + 0.066), pivot[2]], outward(V, F), col=IRON_WORN, smooth=False)
            for z in (0.545 if sx < 0 else 0.855,):
                V, F, UV = lathe([(0.015, 0), (0.011, 0.011)], 5, cap_top=True)
                V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], -1)
                iron.add(V + at + [sx * 0.088, -(D / 2 - 0.001), z], F, scaled_uv(UV, 1.0), col=IRON_WORN)
        # snow on the lid; at the foot the terrain itself lies thicker
        n = 10
        a = (np.arange(n) + 0.5) / n * TAU
        sup = lambda c: np.sign(c) * np.abs(c) ** 0.38
        o = np.stack([sup(np.cos(a)) * (W / 2 + 0.040), sup(np.sin(a)) * (D / 2 + 0.035)], -1) + p
        pillow(snow, o, H - 0.006, 0.118, rng, rings=((0.96, 0.0), (1.03, 0.36), (0.84, 0.84)), noise=0.07)

        # the lever: a bent bar with a red cross grip, modelled around its hinge
        h = Part("metal")
        rod = lambda prof, sides, axis: turned(prof, sides, axis)
        V, F, UV = rod([(0.020, -0.052), (0.020, 0.052)], 8, 0)
        h.add(V, F, scaled_uv(UV, 1.0), col=IRON_WORN)
        d = np.array([0, -math.sin(math.radians(50)), math.cos(math.radians(50))])       # middle position
        s = np.cross(d, [1.0, 0, 0])
        V = np.array([[a, b, z] for z in (0.0, 0.29) for a, b in ((-0.020, -0.012), (0.020, -0.012), (0.020, 0.012), (-0.020, 0.012))])
        F = [[q, (q + 1) % 4, 4 + (q + 1) % 4, 4 + q] for q in range(4)]
        V = V[:, :1] * [1.0, 0, 0] + V[:, 1:2] * -s + V[:, 2:] * d
        F = outward(V, F)
        h.add(V, F, col=IRON_WORN, smooth=False)
        V, F, UV = rod([(0.017, -0.108), (0.028, -0.090), (0.028, 0.090), (0.017, 0.108)], 7, 0)
        V, F, UV = V + d * 0.295, F, UV
        h.add(V, F, scaled_uv(UV, 1.0), col=RED_PAINT)
        for sx in (-1, 1):
            f = [j for j in range(7)] if sx < 0 else [21 + j for j in range(7)]
            c = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
            h.add(V[f], [list(range(7)) if c[0] * sx > 0 else list(range(7))[::-1]], col=RED_PAINT, smooth=False)
        ob = h.build(f"switch-{side}", collection, sharp_angle=45)
        ob.location = at + pivot
        handles.append(ob)
        q = p + np.array([0.0, -0.85])
        empty(f"spot-switch-{side}", (q[0], q[1], 0), spots_col, (0, 1))
    return [wood.build("switches-wood", collection, "buildings"), iron.build("switches-metal", collection, "buildings", 45),
            snow.build("switches-snow", collection, "buildings")] + handles


def turned(profile, sides, axis):
    """Lathe around X (axis 0). profile: (radius, x)."""
    V, F, UV = lathe(profile, sides, math.pi / sides)
    return np.stack([V[:, 2], V[:, 0], V[:, 1]], -1), F, UV


def drift(part, center, half, yaw, width, height, n, rng):
    """Snow blown against a rectangular foot: one closed ring that fades into the ground."""
    hx, hy = half
    way = np.linspace(0, 4 * (hx + hy), n, endpoint=False) + 0.35 * hy
    corner = np.cumsum([0, 2 * hy, 2 * hx, 2 * hy, 2 * hx])
    sq = np.stack([np.interp(way % corner[-1], corner, [hx, hx, -hx, -hx, hx]), np.interp(way % corner[-1], corner, [-hy, hy, hy, -hy, -hy])], -1)
    away = normalize(np.stack([np.sign(sq[:, 0]) * smoothstep(0.30, 0.0, hx - np.abs(sq[:, 0])), np.sign(sq[:, 1]) * smoothstep(0.30, 0.0, hy - np.abs(sq[:, 1]))], -1))
    wob = rng.uniform(0.85, 1.15, n)
    high = height * rng.uniform(0.7, 1.15, n)
    V = []
    for t, h in ((1.0, None), (0.40, 0.40), (-0.10, 1.0)):
        q = placed(np.concatenate([sq + away * (width * t * wob)[:, None], np.zeros((n, 1))], 1), (*center, 0), yaw)
        base = np.maximum(gk.ground_height(q[:, 0], q[:, 1]), gk.stone_height(q[:, 0], q[:, 1]))
        q[:, 2] = base - 0.008 if h is None else base + high * h
        V.append(q)
    V = np.concatenate(V)
    F = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(2) for j in range(n)]
    uv = gk.snow_uv(V[:, 0], V[:, 1]) + V[:, 2:] / 3.0
    part.add(V, F, [uv[f] for f in F], (0.96, 0.96, 0.96))


# ---------------------------------------------------------------- bonfire
STONE_CELLS = [(460, 675, 245, 395), (265, 440, 250, 400), (690, 940, 680, 820), (530, 765, 845, 990),   # whole blocks of
               (120, 325, 805, 965), (335, 555, 545, 670), (450, 660, 690, 820), (75, 300, 545, 665)]     # the stone texture


def boulder(part, center, size, yaw, rng, cell):
    sides = 8
    prof = [(0.88, 0.0), (1.0, 0.34), (0.88, 0.74), (0.50, 0.97)]
    a = np.arange(sides) / sides * TAU
    V = []
    lob = rng.uniform(0.86, 1.14, sides)
    for r, h in prof:
        q = r * lob * rng.uniform(0.94, 1.06, sides)
        sq = 1 / np.maximum(np.abs(np.cos(a)), np.abs(np.sin(a))) ** 0.45      # slightly square
        V.append(np.stack([q * sq * np.cos(a) * size[0] / 2, q * sq * np.sin(a) * size[1] / 2,
                           h * size[2] * rng.uniform(0.93, 1.07, sides)], -1))
    V = np.concatenate(V + [np.array([[0, 0, size[2]]])])
    F = [[i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j] for i in range(3) for j in range(sides)]
    F += [[3 * sides + j, 3 * sides + (j + 1) % sides, 4 * sides] for j in range(sides)]
    x0, x1, y0, y1 = STONE_CELLS[cell % len(STONE_CELLS)]
    u0, u1, v0, v1 = x0 / 1024, x1 / 1024, 1 - y1 / 1024, 1 - y0 / 1024
    # unfold from the outer foot over the top; the hidden inner side folds back
    side, over = V[:, 1] / size[1], (V[:, 2] / size[2] * 0.62 + (0.5 - V[:, 0] / size[0]) * 0.38)
    uv = np.stack([u0 + (u1 - u0) * np.clip(0.5 + side * 0.72, 0.02, 0.98), v0 + (v1 - v0) * np.clip(over, 0.02, 0.98)], -1)
    UV = [uv[f] for f in F]
    W = placed(V, center, yaw)
    inward = smoothstep(0.12, -0.12, (W[:, :2] - center[:2]) @ normalize(np.asarray(center[:2]) - gk.FIRE))
    tone = rng.uniform(0.72, 1.0)
    base = np.array([1.0, 0.95, 0.90]) * tone
    low = 1 - 0.25 * smoothstep(0.08, 0.0, W[:, 2])
    col = base * low[:, None] * (1 - inward[:, None] * np.array([0.66, 0.70, 0.74]))       # soot on the inner side
    part.add(W, F, UV, col)


def log(part, a, b, radius, rng, sides=7, seg=2, char=(0.0, 0.0), board=0, caps=(True, True), bark=BARK):
    """Round timber from a to b. char: share of charcoal at both ends."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    s = normalize(np.cross(d, UP if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])))
    t = np.cross(s, d)          # s x t = -d ... corrected by the winding below
    lob = rng.uniform(0.88, 1.12, sides)
    V, col = [], []
    for i in range(seg + 1):
        f = i / seg
        c = a + (b - a) * f + (s * rng.normal(0, 0.04) + t * rng.normal(0, 0.04)) * radius * (0 < i < seg)
        for j in range(sides):
            w = j / sides * TAU
            V.append(c + (s * math.cos(w) + t * math.sin(w)) * radius * lob[j] * rng.uniform(0.96, 1.04))
            k = char[0] * (1 - f) + char[1] * f
            col.append(np.asarray(bark) * rng.uniform(0.8, 1.2) * (1 - k) + CHAR * k)
    V, col = np.array(V), np.array(col)
    F, UV = [], []
    facet = TAU * radius / sides
    for i in range(seg):
        for j in range(sides):
            k = (j + 1) % sides
            f = [i * sides + j, i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j]
            al = np.array([i, i, i + 1, i + 1]) / seg * L + board * 0.31
            uv = plank_uv(al, np.array([j, j + 1, j + 1, j]) * facet, board)
            F.append(f)
            UV.append(uv)
    p = V[F[0]]
    if np.cross(p[1] - p[0], p[2] - p[0]) @ (p.mean(0) - (a + b) / 2 - d * ((p.mean(0) - (a + b) / 2) @ d)) < 0:
        F, UV = [f[::-1] for f in F], [u[::-1] for u in UV]
    part.add(V, F, UV, col, bottom_density(V, F))
    for on, i, n, k in ((caps[0], 0, -d, char[0]), (caps[1], seg, d, char[1])):
        if on:
            q = V[i * sides:(i + 1) * sides]
            f = list(range(sides))
            if np.cross(q[1] - q[0], q[2] - q[0]) @ n < 0:
                f = f[::-1]
            uv = plank_uv((q - q[0]) @ s, (q - q[0]) @ t * 0.45 + 0.05, board + 5)
            part.add(q, [f], [uv[f]], CUT * 0.72 * (1 - k) + CHAR * k, smooth=False)


def bonfire(collection, spots_col, lights_col):
    rng = np.random.default_rng([SEED, 500])
    stone, wood = Part("stone"), Part("wood")
    c3 = np.array([gk.FIRE[0], gk.FIRE[1], 0.0])
    n = 11
    w = rng.uniform(0.85, 1.15, n)
    ang = np.cumsum(w) / w.sum() * TAU
    for i in range(n):
        a = ang[i] - w[i] / w.sum() * math.pi
        width = w[i] / w.sum() * TAU * 0.585 * 1.06
        h = rng.uniform(0.17, 0.25)
        pos = c3 + np.array([math.cos(a), math.sin(a), 0]) * 0.565
        pos[2] = -0.03
        size = (0.255 * rng.uniform(0.92, 1.08), width, h + 0.03)
        boulder(stone, pos, size, a, rng, i)
    # ash bed, slightly hollow
    k = 11
    a = np.arange(k) / k * TAU
    V = np.concatenate([[[0, 0, 0.055]], np.stack([0.26 * np.cos(a), 0.26 * np.sin(a), np.full(k, 0.060) + rng.uniform(-0.01, 0.01, k)], -1),
                        np.stack([0.52 * np.cos(a), 0.52 * np.sin(a), np.full(k, 0.035)], -1)]) + c3
    F = [[0, 1 + j, 1 + (j + 1) % k] for j in range(k)] + [[1 + j, 1 + k + j, 1 + k + (j + 1) % k, 1 + (j + 1) % k] for j in range(k)]
    ash = np.concatenate([[[0.26, 0.24, 0.24]], np.full((k, 3), 0.17), np.full((k, 3), 0.10)])
    uv = [np.array([[0.56, 0.68]] * len(f)) + (V[f][:, :2] - c3[:2]) * 0.09 for f in F]
    stone.add(V, F, uv, ash)
    # stacked wood: two bearers, two across, and a leaning pile above them
    lay = [((-0.34, -0.13, 0.115), (0.33, -0.17, 0.110), 0.060), ((-0.32, 0.16, 0.112), (0.35, 0.13, 0.118), 0.058),
           ((-0.15, -0.35, 0.215), (-0.11, 0.33, 0.222), 0.055), ((0.14, -0.33, 0.220), (0.17, 0.34, 0.212), 0.057)]
    for i, (p, q, r) in enumerate(lay):
        log(wood, c3 + p, c3 + q, r, rng, 7, 1, (0.55, 0.45), i * 2)
    for i in range(5):
        a = i / 5 * TAU + 0.35 + rng.uniform(-0.15, 0.15)
        foot = np.array([0.33 * math.cos(a), 0.33 * math.sin(a), 0.045])
        head = np.array([-0.055 * math.cos(a + 0.5), -0.055 * math.sin(a + 0.5), rng.uniform(0.60, 0.72)])
        log(wood, c3 + foot, c3 + head, rng.uniform(0.042, 0.052), rng, 7, 2, (0.75, 0.90), i * 3 + 1, caps=(False, True))
    empty("fx-fire", c3 + [0, 0, 0.22], spots_col)
    L = bpy.data.lights.new("light-fire", "POINT")
    L.energy, L.color, L.shadow_soft_size = FIRE_WATTS, gk.blackbody(FIRE_K), 0.22
    lo = bpy.data.objects.new("light-fire", L)
    lo.location = c3 + [0, 0, 0.80]
    lights_col.objects.link(lo)

    # benches: split logs on two short cross logs
    bw, bs = Part("wood"), Part("snow")
    seat_z, length = 0.40, 2.0
    seat = 0
    for i, p in enumerate(gk.BENCHES):
        r2 = np.random.default_rng([SEED, 510, i])
        to_fire = normalize(gk.FIRE - p)
        yaw = math.atan2(to_fire[1], to_fire[0]) + math.pi / 2         # local -Y looks at the fire
        at = (p[0], p[1], 0.0)
        # half round section: flat top with rounded shoulders
        arc = np.radians(np.array([4, -22, -52, -90, -128, -158, -184]))
        sec = [(0.215 * math.cos(t), seat_z - 0.020 + 0.205 * math.sin(t)) for t in arc]
        sec += [(-0.190, seat_z), (0.0, seat_z + 0.002), (0.190, seat_z)]
        m, seg = len(sec), 3
        V, col = [], []
        for j in range(seg + 1):
            xx = (j / seg - 0.5) * length
            k = 1 + r2.normal(0, 0.018)
            for q, (yy, zz) in enumerate(sec):
                V.append([xx + (r2.normal(0, 0.012) if j in (0, seg) else 0), yy * k, zz if q >= 7 else seat_z + (zz - seat_z) * k])
                col.append(BARK * r2.uniform(0.85, 1.25) if q < 7 else CUT * r2.uniform(0.62, 0.74))
        V, col = np.array(V), np.array(col)
        F, UV = [], []
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.array(sec + sec[:1]), axis=0).T))])
        cols = []
        for j in range(seg):
            for q in range(m):
                q2 = (q + 1) % m
                f = [j * m + q, j * m + q2, (j + 1) * m + q2, (j + 1) * m + q]
                F.append(f)
                al = np.array([j, j, j + 1, j + 1]) / seg * length + 0.4 * i
                top = 7 <= q < 9
                UV.append(plank_uv(al, np.array([run[q], run[q + 1], run[q + 1], run[q]]) if not top else
                                   np.array([0.0, 0.13, 0.13, 0.0]) + 0.0, (2 + i * 4 + (q if top else 0)) % 12))
        W = placed(V, at, yaw)
        pf = W[F[3]]
        if np.cross(pf[1] - pf[0], pf[2] - pf[0])[2] > 0:           # face 3 lies at the bottom
            F, UV = [f[::-1] for f in F], [u[::-1] for u in UV]
        bw.add(W, F, UV, col, bottom_density(W, F), smooth=[not (7 <= (k % m) < 9) for k in range(len(F))])
        for j, sgn in ((0, -1), (seg, 1)):
            q = W[j * m:(j + 1) * m]
            f = list(range(m))
            ax = placed([[sgn, 0, 0]], (0, 0, 0), yaw)[0]
            nn = sum(np.cross(q[f[k]] - q.mean(0), q[f[(k + 1) % m]] - q.mean(0)) for k in range(m))
            if nn @ ax < 0:
                f = f[::-1]
            L2 = V[j * m:(j + 1) * m]
            bw.add(q, [f], [plank_uv(L2[f][:, 1], (L2[f][:, 2] - 0.15) * 0.5, 9 + i)], CUT * 0.66, smooth=False)
        for sx in (-1, 1):
            e = placed([[sx * 0.62, -0.20, 0.105], [sx * 0.62, 0.20, 0.105]], at, yaw)
            log(bw, e[0], e[1], 0.135, r2, 7, 1, board=3 + i * 2 + sx)
        # snow lies on both ends and along the back edge, the two seats are swept clean
        for sx in (-1, 1):
            n2 = 11
            aa = np.arange(n2) / n2 * TAU
            wide = r2.uniform(0.130, 0.160)
            o = np.stack([sx * (length / 2 - wide - 0.012) + wide * np.sign(np.cos(aa)) * np.abs(np.cos(aa)) ** 0.6,
                          0.196 * np.sign(np.sin(aa)) * np.abs(np.sin(aa)) ** 0.6, np.full(n2, seat_z - 0.012)], -1)
            pillow(bs, placed(o, at, yaw), 0, r2.uniform(0.11, 0.14), r2, rings=((1.0, 0.0), (1.02, 0.36), (0.80, 0.84)), noise=0.07)
        nn2 = 8
        xs = np.linspace(-0.80, 0.80, nn2 // 2 + 1)
        o = [[x, 0.120 + r2.uniform(-0.012, 0.012), seat_z - 0.004] for x in xs] + [[x, 0.200, seat_z - 0.022] for x in xs[::-1]]
        ridge = [[x, 0.158, seat_z + r2.uniform(0.035, 0.055) * (0.4 if abs(x) > 0.75 else 1)] for x in xs]
        k = len(xs)
        V = placed(np.array(o[:k] + ridge + o[k:][::-1]), at, yaw)
        F = [[a * k + b, a * k + b + 1, (a + 1) * k + b + 1, (a + 1) * k + b] for a in range(2) for b in range(k - 1)]
        uv = V[:, :2] / 3.0
        bs.add(V, F, [uv[f] for f in F], (0.92, 0.92, 0.92))
        for sx in (-0.38, 0.38):
            seat += 1
            q = placed([[sx, -0.03, seat_z]], at, yaw)[0]
            empty(f"spot-seat-{seat:02d}", q, spots_col, to_fire)
    return [stone.build("bonfire-stone", collection, "buildings"), wood.build("bonfire-wood", collection, "buildings", 60),
            bw.build("benches-wood", collection, "buildings", 60),
            bs.build("benches-snow", collection, "buildings")]


# ---------------------------------------------------------------- snow walls
def snow_walls(collection):
    part = Part("snow")
    width, height, thick = 2.5, 0.9, 0.42
    for i, p in enumerate(gk.WALLS):
        rng = np.random.default_rng([SEED, 600, i])
        # local frame: x along the wall, -y towards the other wall
        yaw = math.pi / 2 if p[0] < 0 else -math.pi / 2
        at = (p[0], p[1], 0.0)
        rows = [(-0.03, 0.31), (0.31, 0.61), (0.61, height)]
        cuts = [[-1.25, -0.77, -0.24, 0.27, 0.76, 1.25], [-1.25, -0.99, -0.49, 0.03, 0.52, 1.02, 1.25], [-1.25, -0.72, -0.22, 0.30, 0.79, 1.25]]
        for k, ((z0, z1), cut) in enumerate(zip(rows, cuts)):
            for a, b in zip(cut[:-1], cut[1:]):
                t = thick / 2 * rng.uniform(0.90, 1.08) - 0.012 * k
                dy = rng.uniform(-0.018, 0.018)
                top = z1 + (rng.uniform(-0.035, 0.0) if k == 2 else 0)
                bev = 0.055
                tone = rng.uniform(0.95, 1.0)
                last = k == 2
                sg = []
                for face in (-1, 1):            # front and back: raised block with a soft frame
                    y0, y1 = face * (thick / 2 - 0.075), dy + face * t
                    zt = height - 0.035 - bev if last else z1
                    outer = [(a, z0), (b, z0), (b, zt), (a, zt)]
                    ins = [(a + bev, z0 + bev * 0.8), (b - bev, z0 + bev * 0.8), (b - bev, top - bev * (2.0 if last else 0.8)), (a + bev, top - bev * (2.0 if last else 0.8))]
                    jit = rng.uniform(-0.018, 0.018, (4, 2))
                    V = [[x, y0, z] for x, z in outer] + [[x + j[0], y1 + rng.uniform(-0.014, 0.014), z + j[1]] for (x, z), j in zip(ins, jit)]
                    F = [[4, 5, 6, 7]] + [[q, (q + 1) % 4, 4 + (q + 1) % 4, 4 + q] for q in range(4)]
                    if face > 0:
                        F = [f[::-1] for f in F]
                    sg.append((np.array(V), F))
                V, F = np.concatenate([sg[0][0], sg[1][0]]), sg[0][1] + [[8 + q for q in f] for f in sg[1][1]]
                if last:                        # domed top between both faces
                    m = len(V)
                    xm = [a + bev * 0.6, b - bev * 0.6]
                    V = np.concatenate([V, [[xm[0], dy, top], [xm[1], dy, top]]])
                    F += [[3, 2, m + 1, m], [8 + 2, 8 + 3, m, m + 1], [2, 8 + 2, m + 1], [8 + 3, 3, m]]
                if a == cut[0]:
                    F.append([0, 3, 8 + 3, 8 + 0])
                if b == cut[-1]:
                    F.append([1, 8 + 1, 8 + 2, 2])
                shade = np.full(len(V), 0.87)
                shade[4:8] = shade[12:16] = tone
                if last:
                    shade[-2:] = 1.0
                    shade[[2, 3, 10, 11]] = 0.97
                W = placed(V, at, yaw)
                n0 = rng.uniform(0, 3, 2)
                uv = []
                for f in F:
                    q = V[f]
                    side = np.ptp(q[:, 0]) < 0.05
                    across = q[:, 1] if side else q[:, 0]          # the ends of the wall lie across it
                    up = q[:, 2] if side else q[:, 2] - np.abs(q[:, 1]) * 0.9
                    uv.append((np.stack([across, up], -1) + n0) / 3.0)
                part.add(W, F, uv, shade[:, None] * SNOW, 1.0)
        drift(part, p, (width / 2 - 0.02, thick / 2 - 0.03), yaw, 0.34, 0.15, 22, rng)
    return [part.build("snow-walls-snow", collection, "buildings")]


# ---------------------------------------------------------------- mountains
def mountains(collection):
    rng = np.random.default_rng([SEED, 700])
    N1, N2, N3 = gk.Noise(31), gk.Noise(32), gk.Noise(33)

    def ridge(a):
        x, y = np.cos(a) * 3, np.sin(a) * 3
        big = 0.5 + 0.5 * N1(x, y, 1.15)
        peak = 1 - np.abs(N2(x, y, 0.62))
        fine = 1 - np.abs(N3(x, y, 0.20))
        return 15 + 24 * big + 20 * peak ** 2 + 6.5 * fine + 2.5 * N1(x, y, 0.09)

    def surface(a, q):
        x, y = np.cos(a) * 3, np.sin(a) * 3
        r = 180 + q * (66 + 13 * N3(x + 9, y, 0.8))
        top = ridge(a)
        spur = N2(x * (1 + 0.35 * q) + 5, y * (1 + 0.35 * q), 0.30) + 0.5 * N1(x * (1 + 0.5 * q), y * (1 + 0.5 * q) + 9, 0.13)
        z = -14 + (top + 14) * (0.25 * q + 0.75 * q ** 1.7) + 10.5 * spur * q * (1 - q) * 2.0
        return np.stack([r * np.cos(a), r * np.sin(a), z], -1)
    n_top, n_low, n_side = 158, 46, 5
    top = np.linspace(-math.pi, math.pi, n_top + 1)
    top[1:-1] += rng.uniform(-0.3, 0.3, n_top - 1) * TAU / n_top
    low = np.linspace(-math.pi, math.pi, n_low + 1)
    side = np.linspace(0, 1, n_side + 2)[1:-1]
    pts = [(a, 1.0) for a in top] + [(a, 0.0) for a in low] + [(s * math.pi, q) for s in (-1, 1) for q in side]
    # inner points, denser towards the ridge
    inner = []
    tries = 0
    while len(inner) < 392 and tries < 200000:
        tries += 1
        a, q = rng.uniform(-math.pi + 0.03, math.pi - 0.03), rng.uniform() ** 0.62
        if not 0.10 < q < 0.94:
            continue
        gap = 0.054 * (1.25 - 0.55 * q)
        if all((a - b) ** 2 + ((q - c) * 0.42) ** 2 > gap ** 2 for b, c in inner):
            inner.append((a, q))
    pts = np.array(pts + inner)
    flat = pts * [1.0, 0.42]
    v2, _, tris, _, _, _ = delaunay_2d_cdt([Vector(p) for p in flat], [], [], 0, 1e-9)
    pts = np.array([v[:] for v in v2]) / [1.0, 0.42]
    V = surface(pts[:, 0], pts[:, 1])
    # close the seam at the western end
    key = {}
    remap = np.arange(len(V))
    for i, p in enumerate(V):
        k = tuple(np.round(p, 3))
        remap[i] = key.setdefault(k, i)
    F = []
    for t in tris:
        p = V[list(t)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        c = p.mean(0)
        if np.linalg.norm(n) < 1e-6:
            continue
        toward = -c / np.linalg.norm(c) + UP * 0.5
        F.append([int(remap[k]) for k in (t if n @ toward > 0 else t[::-1])])
    used = sorted({k for f in F for k in f})
    back = {k: i for i, k in enumerate(used)}
    V, pts = V[used], pts[used]
    F = [[back[k] for k in f] for f in F]
    # rock where the slope is steep, snow elsewhere
    nrm = np.zeros_like(V)
    for f in F:
        n = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
        for k in f:
            nrm[k] += n
    nrm = normalize(nrm)
    a, q = pts[:, 0], pts[:, 1]
    patch = N1(np.cos(a) * 3, np.sin(a) * 3 + q, 0.16)
    rock = smoothstep(0.50, 0.86, (1 - nrm[:, 2]) + 0.42 * patch) * smoothstep(0.10, 0.45, q)
    stone = np.array([0.20, 0.19, 0.225]) * (1 + 0.35 * patch[:, None])
    col = (0.96 + 0.04 * patch)[:, None] * (1 - rock[:, None]) + stone * rock[:, None]
    arc = a * 215 / 40.0
    uv = np.stack([arc, np.hypot(q * 70, V[:, 2] - V[:, 2].min()) / 40.0], -1)
    UV = []
    for f in F:
        t = uv[f].copy()
        if np.ptp(t[:, 0]) > 5:
            t[t[:, 0] < 0, 0] += TAU * 215 / 40.0
        UV.append(t)
    part = Part("snow")
    part.add(V, F, UV, col, 0.25)
    return part.build("backdrop-mountains", collection)


# ---------------------------------------------------------------- empties, colliders
def empty(name, position, collection, look=None):
    """Local -Y looks along the given ground direction."""
    ob = bpy.data.objects.new(name, None)
    ob.empty_display_size = 0.3
    ob.empty_display_type = "ARROWS"
    ob.location = [float(v) for v in position]
    if look is not None:
        ob.rotation_euler[2] = math.atan2(look[1], look[0]) + math.pi / 2
    collection.objects.link(ob)
    return ob


def spots(collection):
    for name, p in (("spot-spawn-a", (-0.8, -13)), ("spot-spawn-b", (0.8, -13)), ("spot-gift", (0, -5.6))):
        empty(name, (*p, 0), collection, -np.array(p, float))
    empty("spot-photo", (0, -9.5, 0), collection, (0, -1))
    empty("spot-snowman", (*gk.SNOWMAN, 0), collection, -gk.SNOWMAN)
    empty("spot-lantern", (*gk.LANTERN, 0), collection, -gk.LANTERN)


def colliders(path):
    out = []

    def circle(p, r):
        x, _, z = common.to_three((p[0], p[1], 0))
        out.append({"type": "circle", "x": round(x, 4) + 0.0, "z": round(z, 4) + 0.0, "r": r})

    def box(p, hx, hy, yaw):
        # a turn about Blender +Z is the same angle about three.js +Y
        x, _, z = common.to_three((p[0], p[1], 0))
        out.append({"type": "box", "x": round(x, 4) + 0.0, "z": round(z, 4) + 0.0, "hx": hx, "hz": hy, "ry": round(yaw, 5) + 0.0})
    circle((0, 0), 1.7)
    for p in gk.LAMPS:
        circle(p, 0.24)
    for p in gk.SWITCHES.values():
        box(p, 0.31, 0.30, 0.0)
    circle(gk.FIRE, 0.78)
    for p in gk.BENCHES:
        d = gk.FIRE - p
        box(p, 1.02, 0.23, math.remainder(math.atan2(d[1], d[0]) + math.pi / 2, TAU))
    for p in gk.WALLS:
        box(p, 1.27, 0.25, math.pi / 2)
    common.write_json(path, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    args = ap.parse_args(common.script_args())
    out = common.paths(args.root)
    sc = common.reset_scene()
    cols = {}
    for n in ("ground-static", "ground-nodes", "ground-empties", "bake-lights"):
        cols[n] = bpy.data.collections.new(n)
        sc.collection.children.link(cols[n])
    static, nodes, empties, lights = cols.values()
    snow, tree, edge = terrain(static)
    groups = {"terrain": [snow, paving(static, tree, edge)], "rink-ice": [rink(nodes)], "lamps": lamps(static, empties, lights),
              "switches": switches(static, empties), "bonfire": bonfire(static, empties, lights), "snow-walls": snow_walls(static),
              "backdrop-mountains": [mountains(nodes)]}
    spots(empties)
    for ob in list(static.objects):
        if "part" not in ob:
            static.objects.unlink(ob)
            nodes.objects.link(ob)
    total = 0
    for n, obs in groups.items():
        t = sum(gk.triangles(o) for o in obs)
        total += t
        print(f"{n:20s} {t:6d}  " + ", ".join(f"{o.name} {gk.triangles(o)}" for o in obs))
    print("total", total)
    colliders(os.path.join(out["blender"], "colliders-ground.json"))
    common.save_blend(os.path.join(out["blender"], "village-ground.blend"))


main()
