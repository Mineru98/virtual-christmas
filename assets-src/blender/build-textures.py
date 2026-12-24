"""Model needle branches, render them into the foliage atlas, and make bark and stone maps.

blender -b --factory-startup -P build-textures.py -- [--root DIR]
"""
import argparse
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from atlas import CELLS, SIZE

U = 0.01  # Blender units per texel in the modeling scene


class Bag:
    """Collects vertex blocks of one repeated topology kind after another."""

    def __init__(self):
        self.v, self.c, self.f, self.n = [], [], [], 0

    def add(self, verts, cols, faces):
        self.v.append(verts)
        self.c.append(cols)
        self.f.append(faces + self.n)
        self.n += len(verts)


def needles(bag, base, d, up, length, width, bend, col, rng):
    """Ridged tapered needles. All arguments are arrays over N needles (texel units)."""
    n = len(base)
    side = common.normalize(np.cross(d, up))
    top = np.cross(side, d)
    st = np.array([0.0, 0.14, 0.72, 1.0])
    wd = np.array([0.45, 1.0, 0.92, 0.18])
    V = np.empty((n, 12, 3))
    C = np.empty((n, 12, 3))
    for i in range(4):
        p = base + d * (st[i] * length)[:, None] + bend * (st[i] ** 2 * length)[:, None]
        w = (width * wd[i] * 0.5)[:, None]
        V[:, i * 3 + 0] = p - side * w
        V[:, i * 3 + 1] = p + top * w * 0.75
        V[:, i * 3 + 2] = p + side * w
        shade = 0.80 + 0.42 * st[i]           # older growth at the base, younger at the tip
        for k, ridge in enumerate((1.08, 0.82, 1.08)):  # darker midrib groove
            C[:, i * 3 + k] = col * shade * ridge
    q = []
    for i in range(3):
        a = i * 3
        q += [[a, a + 1, a + 4, a + 3], [a + 1, a + 2, a + 5, a + 4]]
    F = (np.array(q)[None] + (np.arange(n) * 12)[:, None, None]).reshape(-1, 4)
    bag.add(V.reshape(-1, 3), C.reshape(-1, 3), F)


def tube(bag, pts, radii, col, sides=6):
    pts = np.asarray(pts, float)
    t = common.normalize(np.gradient(pts, axis=0))
    a = common.normalize(np.cross(t, [0, 0, 1.0]))
    b = np.cross(a, t)
    ang = np.arange(sides) / sides * 2 * np.pi
    ring = (np.cos(ang)[None, :, None] * a[:, None] + np.sin(ang)[None, :, None] * b[:, None])
    V = (pts[:, None] + ring * np.asarray(radii)[:, None, None]).reshape(-1, 3)
    F = []
    for i in range(len(pts) - 1):
        for k in range(sides):
            k2 = (k + 1) % sides
            F.append([i * sides + k, i * sides + k2, (i + 1) * sides + k2, (i + 1) * sides + k])
    bag.add(V, np.tile(col, (len(V), 1)), np.array(F))


def twig_needles(bag, pts, rng, cell, nlen, nwid, spacing, tint):
    """Cover a twig polyline with needles pointing forward and outward."""
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    n = max(6, int(total / spacing))
    u = (np.arange(n) + rng.uniform(-0.4, 0.4, n)) / n * total
    u = np.clip(u, 0, total)
    P = np.stack([np.interp(u, s, pts[:, k]) for k in range(3)], 1)
    P2 = np.stack([np.interp(np.minimum(u + 1.0, total + 1), s, pts[:, k]) for k in range(3)], 1)
    P1 = np.stack([np.interp(np.maximum(u - 1.0, 0), s, pts[:, k]) for k in range(3)], 1)
    T = common.normalize(P2 - P1)
    S = common.normalize(np.cross([0, 0, 1.0], T))
    Z = np.cross(T, S)
    # around the twig: two combed side rows, one sparse upper row
    kind = rng.uniform(size=n)
    sgn = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    th = np.where(kind < 0.72, sgn * rng.uniform(62, 98, n), rng.uniform(-48, 48, n))
    th = np.radians(th)
    R = np.sin(th)[:, None] * S + np.cos(th)[:, None] * Z
    frac = u / total
    alpha = np.radians(rng.normal(58, 7, n) - 30 * frac ** 5)
    alpha = np.maximum(alpha, np.radians(8))
    D = common.normalize(np.cos(alpha)[:, None] * T + np.sin(alpha)[:, None] * R)
    L = nlen * rng.uniform(0.82, 1.12, n) * (1 - 0.28 * frac ** 4) * np.minimum(1, 0.7 + 3 * frac)
    W = nwid * rng.uniform(0.9, 1.12, n)
    bend = T * rng.uniform(0.02, 0.22, n)[:, None] + rng.normal(0, 0.03, (n, 3))
    # linear albedo: deep green to fresh green, varied per needle
    dark = common.srgb_decode(np.array([30, 54, 40]) / 255)
    lite = common.srgb_decode(np.array([108, 136, 86]) / 255)
    blue = common.srgb_decode(np.array([62, 94, 86]) / 255)
    m = np.clip(rng.beta(1.5, 2.0, n) * 0.85 + 0.22 * frac + tint, 0, 1)[:, None]
    col = dark * (1 - m) + lite * m
    b = (rng.uniform(size=n) < 0.16)[:, None]
    col = np.where(b, col * 0.4 + blue * 0.6, col)
    dead = (rng.uniform(size=n) < 0.006)[:, None]
    col = np.where(dead, common.srgb_decode(np.array([98, 78, 50]) / 255), col)
    x0, y0, w, h, m0 = cell
    tip = P + D * L[:, None] + bend * L[:, None]
    ok = (tip[:, 0] > x0 + m0) & (tip[:, 0] < x0 + w - m0) & (tip[:, 1] > y0 + m0) & (tip[:, 1] < y0 + h - m0)
    needles(bag, P[ok], D[ok], common.normalize(R[ok] * 0.6 + np.array([0, 0, 0.8])), L[ok], W[ok], bend[ok], col[ok], rng)


def curve(p0, ang, length, bow, z, rng, n=9):
    """Planar twig starting at p0 with heading ang (radians) that bows by `bow` radians."""
    a = ang + bow * np.linspace(0, 1, n) + np.cumsum(rng.normal(0, 0.025, n))
    step = length / (n - 1)
    x = p0[0] + np.concatenate([[0], np.cumsum(np.cos(a[:-1]) * step)])
    y = p0[1] + np.concatenate([[0], np.cumsum(np.sin(a[:-1]) * step)])
    zz = p0[2] + np.linspace(0, z, n)
    return np.stack([x, y, zz], 1)


def sprig(bag, twigs, cell, rng, laterals, angle, reach, sub, peak, nlen=27.0, nwid=4.0, spacing=1.7):
    """One flat fir spray. reach is the lateral half height in texels."""
    x0, y0, w, h, m0 = cell
    wood = common.srgb_decode(np.array([98, 74, 52]) / 255)
    length = w - 2 * m0 - 24
    main = curve((x0 + m0 + 1, y0 + h / 2, 0), rng.normal(0, 0.03), length, rng.normal(0, 0.08), 0, rng, 17)
    main[:, 1] -= np.linspace(0, 1, 17) ** 2 * (main[-1, 1] - (y0 + h / 2)) * 0.8
    tube(bag, main, np.linspace(4.6, 1.6, 17), wood)
    twig_needles(bag, main, rng, cell, nlen, nwid, spacing, 0.0)
    twigs.append(main)
    side = 1 if rng.uniform() < 0.5 else -1
    for i in range(laterals):
        t = 0.05 + 0.86 * (i + rng.uniform(-0.28, 0.28)) / (laterals - 1)
        t = float(np.clip(t, 0.03, 0.93))
        prof = (1 - ((t - peak) / (1 - peak)) ** 2 * 0.86) if t > peak else (0.62 + 0.38 * (t / peak))
        prof *= rng.uniform(0.74, 1.08)
        k = t * 16
        p = np.array([np.interp(k, range(17), main[:, c]) for c in range(3)])
        a = np.radians(rng.normal(angle, 5) - 8 * t)
        L = max(18.0, min(reach * prof / np.sin(a), (x0 + w - m0 - p[0]) / np.cos(a) - 30))
        lat = curve(p, side * a, L, -side * rng.uniform(0.05, 0.35), rng.uniform(-9, 9), rng)
        tube(bag, lat, np.linspace(2.6, 1.0, 9), wood, 5)
        tint = rng.normal(0.02, 0.07)
        twig_needles(bag, lat, rng, cell, nlen * 0.94, nwid, spacing, tint)
        twigs.append(lat)
        if sub and L > 74:
            s2 = 1
            for j in range(sub):
                tt = 0.3 + 0.5 * j / max(1, sub - 1) + rng.uniform(-0.05, 0.05)
                q = np.array([np.interp(tt * 8, range(9), lat[:, c]) for c in range(3)])
                aa = side * a + s2 * np.radians(rng.normal(42, 6))
                sl = curve(q, aa, L * (1 - tt) * rng.uniform(0.55, 0.8) + 12, -s2 * 0.15, rng.uniform(-6, 8), rng, 6)
                tube(bag, sl, np.linspace(1.8, 0.8, 6), wood, 5)
                twig_needles(bag, sl, rng, cell, nlen * 0.86, nwid, spacing, tint + 0.05)
                s2 = -s2
        side = -side


def blobs(bag, centers, radii, flat, rng):
    """Lumpy snow balls merged by overlap."""
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
    bm.verts.ensure_lookup_table()
    sv = np.array([v.co[:] for v in bm.verts])
    sf = np.array([[v.index for v in f.verts] for f in bm.faces])
    bm.free()
    base = common.srgb_decode(np.array([232, 238, 246]) / 255)
    for c, r, fl in zip(centers, radii, flat):
        ph = rng.uniform(0, 6.28, 6)
        lump = 1 + 0.09 * np.sin(3.1 * sv[:, 0] + ph[0]) * np.sin(2.7 * sv[:, 1] + ph[1]) \
            + 0.05 * np.sin(7 * sv[:, 0] + ph[2]) * np.sin(6.3 * sv[:, 1] + ph[3])
        v = sv * lump[:, None] * r * np.array([1, 1, fl]) + c
        bag.add(v, np.tile(base * rng.uniform(0.96, 1.0), (len(v), 1)), np.concatenate([sf, sf[:, 2:3]], 1))


def snow_on_twigs(bag, twigs, cell, rng, amount):
    x0, y0, w, h, m0 = cell
    cen, rad, fl = [], [], []
    for i, tw in enumerate(twigs):
        big = 1.0 if i == 0 else 0.72
        L = np.linalg.norm(tw[-1] - tw[0])
        u = 0.1
        while u < 0.97:
            if rng.uniform() < amount:
                k = u * (len(tw) - 1)
                p = np.array([np.interp(k, range(len(tw)), tw[:, c]) for c in range(3)])
                r = big * rng.uniform(12, 20) * (1.12 - 0.5 * u)
                p = p + [rng.normal(0, 3), rng.normal(0, 3), 16]
                if x0 + m0 + r < p[0] < x0 + w - m0 - r and y0 + m0 + r < p[1] < y0 + h - m0 - r:
                    cen.append(p); rad.append(r); fl.append(0.95)
            u += rng.uniform(6, 11) / L
    blobs(bag, cen, rad, fl, rng)


def snow_patch(bag, cell, rng):
    """Opaque pillow of snow with a crumbly outline."""
    x0, y0, w, h, m0 = cell
    cx, cy = x0 + w / 2, y0 + h / 2
    ax, ay = w / 2 - m0, h / 2 - m0
    cen, rad, fl = [], [], []
    ph = rng.uniform(0, 6.28, 4)
    for _ in range(420):
        a = rng.uniform(0, 2 * np.pi)
        edge = 0.86 + 0.07 * np.sin(3 * a + ph[0]) + 0.05 * np.sin(5 * a + ph[1]) + 0.04 * np.sin(9 * a + ph[2])
        q = np.sqrt(rng.uniform())
        r = rng.uniform(16, 34) * (1.12 - 0.72 * q)
        rr = q * edge
        p = [cx + np.cos(a) * rr * (ax - r * 0.6), cy + np.sin(a) * rr * (ay - r * 0.6), 26 * (1 - q * q)]
        if abs(p[0] - cx) + r * 1.12 < ax and abs(p[1] - cy) + r * 1.12 < ay:
            cen.append(p); rad.append(r); fl.append(0.42)
    blobs(bag, cen, rad, fl, rng)


def emission_material(name, normal):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(em.outputs[0], out.inputs[0])
    if normal:
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        ma = nt.nodes.new("ShaderNodeVectorMath")
        ma.operation = "MULTIPLY_ADD"
        ma.inputs[1].default_value = (0.5, 0.5, 0.5)
        ma.inputs[2].default_value = (0.5, 0.5, 0.5)
        nt.links.new(geo.outputs["Normal"], ma.inputs[0])
        nt.links.new(ma.outputs[0], em.inputs["Color"])
    else:
        att = nt.nodes.new("ShaderNodeAttribute")
        att.attribute_name = "Color"
        nt.links.new(att.outputs["Color"], em.inputs["Color"])
    return mat


def bake_atlas(out, samples):
    sc = common.reset_scene()
    bag = Bag()
    m = {k: v[:4] + (v[4],) for k, v in CELLS.items()}
    seeds = {k: 1000 + i * 17 for i, k in enumerate(CELLS)}
    spec = {
        "long-a": dict(laterals=17, angle=46, reach=64, sub=0, peak=0.30),
        "long-b": dict(laterals=14, angle=39, reach=60, sub=0, peak=0.45),
        "wide-a": dict(laterals=13, angle=50, reach=122, sub=2, peak=0.34),
        "wide-b": dict(laterals=15, angle=44, reach=116, sub=1, peak=0.22),
        "snowy-a": dict(laterals=13, angle=46, reach=92, sub=1, peak=0.35),
        "snowy-b": dict(laterals=15, angle=42, reach=88, sub=0, peak=0.25),
        "tip-a": dict(laterals=7, angle=40, reach=88, sub=1, peak=0.25),
        "tip-b": dict(laterals=9, angle=48, reach=78, sub=0, peak=0.40),
    }
    for name, kw in spec.items():
        rng = np.random.default_rng(seeds[name])
        twigs = []
        sprig(bag, twigs, m[name], rng, **kw)
        if name.startswith("snowy"):
            snow_on_twigs(bag, twigs, m[name], rng, 0.72)
    for name in ("snow-a", "snow-b"):
        snow_patch(bag, m[name], np.random.default_rng(seeds[name]))
    V, C, F = np.concatenate(bag.v) * U, np.concatenate(bag.c), np.concatenate(bag.f)
    me = bpy.data.meshes.new("atlas-branches")
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    # snow balls are stored as degenerate quads (a, b, c, c): split them back into triangles
    is_tri = F[:, 2] == F[:, 3]
    sizes = np.where(is_tri, 3, 4)
    keep = np.ones(F.shape, bool)
    keep[is_tri, 3] = False
    me.loops.add(int(sizes.sum()))
    me.loops.foreach_set("vertex_index", F[keep].astype(np.int32))
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", (np.cumsum(sizes) - sizes).astype(np.int32))
    me.polygons.foreach_set("use_smooth", is_tri)
    att = me.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT")
    att.data.foreach_set("color", np.concatenate([C, np.ones((len(C), 1))], 1).astype(np.float32).ravel())
    me.update()
    me.validate()
    ob = bpy.data.objects.new("atlas-branches", me)
    sc.collection.objects.link(ob)
    print("atlas source faces", len(F))

    cam = bpy.data.objects.new("atlas-camera", bpy.data.cameras.new("atlas-camera"))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = SIZE * U
    cam.data.clip_end = 100
    cam.location = (SIZE * U / 2, SIZE * U / 2, 10)
    sc.collection.objects.link(cam)
    sc.camera = cam

    common.setup_cycles(samples, SIZE, SIZE, denoise=False)
    sc.cycles.device = "CPU"             # GPU results differ by one level between runs
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.max_bounces = 0
    sc.cycles.pixel_filter_type = "BOX"
    sc.cycles.filter_width = 1.0
    sc.render.film_transparent = True
    sc.view_settings.view_transform = "Raw"
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "32"
    mats = {"color": emission_material("bake-color", False), "normal": emission_material("bake-normal", True)}
    me.materials.append(mats["color"])
    res = {}
    for key in ("color", "normal"):
        me.materials[0] = mats[key]
        sc.render.filepath = os.path.join(out["textures"], "tmp-%s.exr" % key)
        bpy.ops.render.render(write_still=True)
        img = common.read_image(sc.render.filepath)
        os.remove(sc.render.filepath)
        a = img[..., 3]
        res[key] = np.where(a[..., None] > 1e-4, img[..., :3] / np.maximum(a[..., None], 1e-4), 0)
        res["alpha"] = a
    me.materials[0] = mats["color"]
    common.save_blend(os.path.join(out["blender"], "branch-atlas.blend"))

    alpha = np.clip(res["alpha"], 0, 1)
    # Widen partial coverage a little so that thin tips survive minification.
    alpha = np.clip(alpha * 1.35, 0, 1)
    known = res["alpha"] > 0.02
    nrm = res["normal"] * 2 - 1
    nrm = common.normalize(nrm + np.array([0, 0, 0.35]))
    # Merge the creases between snow balls into one soft surface with a fine grain.
    grain = np.random.default_rng(29)
    gx, gy = (common.tile_noise(grain, SIZE, SIZE, 0.8, low=60) for _ in range(2))
    snow = common.smoothstep(0.45, 0.65, res["color"][..., 0]) * (alpha > 0.5)
    soft, wgt = nrm * snow[..., None], snow.copy()
    for _ in range(2):
        soft, wgt = box_blur(soft, 3), box_blur(wgt, 3)
    # pillows get wide soft swells, twig snow keeps its round ridges
    y1 = CELLS["snow-a"][1]
    x1 = CELLS["snow-a"][0]
    wide, ww = soft[y1:, x1:], wgt[y1:, x1:]
    for _ in range(3):
        wide, ww = box_blur(wide, 9), box_blur(ww, 9)
    soft[y1:, x1:], wgt[y1:, x1:] = wide, ww
    soft = common.normalize(soft / np.maximum(wgt, 1e-4)[..., None] + np.stack([gx * 0.10, gy * 0.10, gx * 0 + 0.15], -1))
    nrm = nrm * (1 - snow[..., None]) + soft * snow[..., None]
    nrm = np.where(known[..., None], nrm, np.array([0, 0, 1.0]))
    col = res["color"]
    fill = np.zeros((SIZE, SIZE, 3))
    for name, (x0, y0, w, h, _) in CELLS.items():
        sl = (slice(y0, y0 + h), slice(x0, x0 + w))
        c, k = dilate(col[sl], known[sl], 40)
        px = col[sl][known[sl]]
        c[~k] = (px if name.startswith("snow-") else px[px[:, 0] < 0.4]).mean(0)
        fill[sl] = c
        n, k = dilate(nrm[sl], known[sl], 40)
        nrm[sl] = np.where(k[..., None], n, np.array([0, 0, 1.0]))
    nrm = common.normalize(nrm)
    common.write_png(os.path.join(out["textures"], "branch-color.png"),
                     np.concatenate([common.srgb_encode(fill), alpha[..., None]], -1))
    common.write_png(os.path.join(out["textures"], "branch-normal.png"), nrm * 0.5 + 0.5)
    check_mips(alpha)


def box_blur(img, k):
    r = k // 2
    for ax in (0, 1):
        img = sum(np.roll(img, i, ax) for i in range(-r, r + 1)) / k
    return img


def dilate(img, known, steps):
    img, known = img * known[..., None], known.copy()
    for _ in range(steps):
        if known.all():
            break
        acc, cnt = np.zeros_like(img), np.zeros(known.shape)
        pi = np.pad(img, ((1, 1), (1, 1), (0, 0)))
        pk = np.pad(known, 1)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                acc += pi[dy:dy + img.shape[0], dx:dx + img.shape[1]]
                cnt += pk[dy:dy + img.shape[0], dx:dx + img.shape[1]]
        new = ~known & (cnt > 0)
        img[new] = acc[new] / cnt[new][:, None]
        known |= new
    return img, known


def check_mips(alpha):
    """Report the area above alpha 0.5 per cell at 1024, 256 and 128."""
    for name, (x0, y0, w, h, _) in CELLS.items():
        a = alpha[y0:y0 + h, x0:x0 + w]
        row = [float((a >= 0.5).mean())]
        for k in (4, 8):
            hh, ww = a.shape[0] // k * k, a.shape[1] // k * k
            s = a[:hh, :ww].reshape(hh // k, k, ww // k, k).mean((1, 3))
            row.append(float((s >= 0.5).mean()))
        print("mip-area %-8s 1024 %.3f  256 %.3f (%+.1f%%)  128 %.3f (%+.1f%%)" % (
            name, row[0], row[1], (row[1] / row[0] - 1) * 100, row[2], (row[2] / row[0] - 1) * 100))


def make_bark(out):
    n = 512
    rng = np.random.default_rng(71)
    wx = common.tile_noise(rng, n, n, 2.0) * 9
    a = common.tile_noise(rng, n, n, 1.5, (0.24, 1.0), 4).T
    yy, xx = np.mgrid[0:n, 0:n]
    a = a[yy, (xx + wx.astype(int)) % n]
    ridge = 1 - np.exp(-np.abs(a) * 2.3)                      # fissures where the noise crosses zero
    plates = common.tile_noise(rng, n, n, 1.3, (0.5, 1.0), 7)
    cross = 1 - np.exp(-np.abs(plates) * 5)
    fine = common.tile_noise(rng, n, n, 0.9)
    h = ridge * 0.72 + ridge * cross * 0.35 + fine * 0.035
    h = (h - h.min()) / (h.max() - h.min())
    lo = common.srgb_decode(np.array([52, 40, 33]) / 255)
    hi = common.srgb_decode(np.array([128, 117, 106]) / 255)
    red = common.srgb_decode(np.array([112, 90, 74]) / 255)
    m = np.clip(h + fine * 0.05, 0, 1)[..., None]
    t = common.smoothstep(-0.4, 1.6, common.tile_noise(rng, n, n, 1.8))[..., None] * 0.6
    col = lo * (1 - m) + (hi * (1 - t) + red * t) * m
    common.write_png(os.path.join(out["textures"], "bark-color.png"), common.srgb_encode(col))
    common.write_png(os.path.join(out["textures"], "bark-normal.png"), common.height_to_normal(h, 9))


def make_planter(out):
    """1024 x 512: rough granite on the left half, packed snow on the right half."""
    n = 512
    rng = np.random.default_rng(83)
    big, mid, fine = common.tile_noise(rng, n, n, 1.9), common.tile_noise(rng, n, n, 1.2, low=6), rng.standard_normal((n, n))
    fine = common.tile_noise(rng, n, n, 0.35, low=30)
    pits = np.clip(common.tile_noise(rng, n, n, 0.9, low=14) - 1.25, 0, 2)
    h = big * 0.10 + mid * 0.09 + fine * 0.02 - pits * 0.16
    base = common.srgb_decode(np.array([126, 124, 121]) / 255)
    warm = common.srgb_decode(np.array([146, 132, 114]) / 255)
    t = common.smoothstep(-1, 1.6, big)[..., None]
    stone = (base * (1 - t) + warm * t) * np.clip(1 + mid * 0.10 + fine * 0.13 - pits * 0.35, 0.25, 1.6)[..., None]
    lichen = common.smoothstep(1.35, 1.9, common.tile_noise(rng, n, n, 1.4, low=4))[..., None] * 0.55
    stone = stone * (1 - lichen) + common.srgb_decode(np.array([112, 118, 92]) / 255) * lichen
    sh = common.tile_noise(rng, n, n, 1.7, low=2) * 0.16 + common.tile_noise(rng, n, n, 0.5, low=20) * 0.022
    snow = common.srgb_decode(np.array([232, 238, 246]) / 255) * np.clip(1 + sh * 0.10, 0.9, 1.06)[..., None]
    common.write_png(os.path.join(out["textures"], "planter-color.png"), common.srgb_encode(np.concatenate([stone, snow], 1)))
    common.write_png(os.path.join(out["textures"], "planter-normal.png"),
                     np.concatenate([common.height_to_normal(h, 6), common.height_to_normal(sh, 3)], 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--samples", type=int, default=256)
    args = ap.parse_args(common.script_args())
    out = common.paths(args.root)
    bake_atlas(out, args.samples)
    make_bark(out)
    make_planter(out)
    print("textures done")
