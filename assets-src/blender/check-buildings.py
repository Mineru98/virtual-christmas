"""Check village-buildings.blend: budgets, attributes, names, mapping, visible back faces, bell clearance, colliders.

blender -b --factory-startup -P check-buildings.py -- [--root DIR] [--rays 60000]
Prints one line per check and exits with an error when one fails.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import materials

SPOTS = {"cottage-a": (6, 26), "cottage-b": (17, 21), "cottage-c": (-26, 9), "cottage-d": (-27, -5), "shop-bakery": (25, 10),
         "shop-toy": (-19, 20), "church": (-8, 27), "stall-a": (-9.5, 14), "stall-b": (10, 14)}
LIMITS = {"church": 7000, "stall-a": 2500, "stall-b": 2500}
TOTAL = 46000
SPECIAL = {"bell", "bell-rope", "emissive-windows", "emissive-eaves"}
bad = []


def report(ok, text):
    print(("ok    " if ok else "FAIL  ") + text)
    if not ok:
        bad.append(text)


def arrays(ob):
    me = ob.data
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    m = np.array(ob.matrix_world)
    return v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], [tuple(p.vertices) for p in me.polygons]


def attribute(me, name, width, kind):
    a = me.attributes[name]
    out = np.empty(len(a.data) * width, np.float32)
    a.data.foreach_get(kind, out)
    return out.reshape(-1, width)


def nearest(p):
    return min(SPOTS, key=lambda n: math.hypot(p[0] - SPOTS[n][0], p[1] - SPOTS[n][1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--rays", type=int, default=60000)
    args = ap.parse_args(common.script_args())
    folder = os.path.join(os.path.abspath(args.root or common.SRC_ROOT), "blender")
    bpy.ops.wm.open_mainfile(filepath=os.path.join(folder, "village-buildings.blend"))
    meshes = sorted((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: o.name)
    static = [o for o in meshes if o.name not in SPECIAL]

    # names, properties, transforms
    wrong = [o.name for o in static if not re.fullmatch("(%s)-(%s)" % ("|".join(SPOTS), "|".join(materials.NAMES)), o.name) or o.get("part") != "buildings"
             or not o.name.endswith("-" + o.data.materials[0].name)]
    report(not wrong, f"static names and part: {len(static)} objects {wrong}")
    moved = [o.name for o in static if (o.matrix_world - Matrix()).median_scale > 1 or any(abs(o.matrix_world[i][j] - (i == j)) > 1e-6 for i in range(4) for j in range(4))]
    report(not moved, f"static transforms applied {moved}")
    report(SPECIAL <= {o.name for o in meshes}, "separate nodes present")
    odd = [o.name for o in bpy.data.objects if not re.fullmatch("[a-z0-9-]+", o.name)]
    report(not odd, f"lower case names {odd}")
    mats = {m.name for o in meshes for m in o.data.materials}
    report(mats <= set(materials.NAMES), f"materials {sorted(mats)}")

    # attributes
    for key, test in (("uv0", lambda m: m.uv_layers[0].name == "uv0"), ("col", lambda m: m.attributes["col"].data_type == "FLOAT_COLOR" and m.attributes["col"].domain == "CORNER"),
                      ("lm-density", lambda m: m.attributes["lm-density"].data_type == "FLOAT" and m.attributes["lm-density"].domain == "FACE")):
        miss = []
        for o in meshes:
            try:
                ok = test(o.data)
            except (KeyError, IndexError):
                ok = False
            if not ok:
                miss.append(o.name)
        report(not miss, f"{key} on all {len(meshes)} meshes {miss}")
    hi, alpha, dens = 0, set(), set()
    for o in meshes:
        c = attribute(o.data, "col", 4, "color")
        hi, alpha = max(hi, float(c[:, :3].max())), alpha | set(np.unique(c[:, 3]).tolist())
        dens |= set(round(float(x), 2) for x in np.unique(attribute(o.data, "lm-density", 1, "value")))
    report(hi <= 1 and alpha == {1.0}, f"col max {hi:.3f}, alpha {alpha}")
    report(dens <= {0.4, 0.7, 1.0}, f"lm-density values {sorted(dens)}")

    # triangles per building
    count = {n: 0 for n in SPOTS}
    flat = 0
    for o in meshes:
        V, F = arrays(o)
        for f in F:
            count[nearest(V[list(f)].mean(0))] += len(f) - 2
        a = np.empty(len(F), np.float32)
        o.data.polygons.foreach_get("area", a)
        flat += int((a < 1e-7).sum())
    for n, t in count.items():
        report(t <= LIMITS.get(n, 6000), f"triangles {n}: {t} / {LIMITS.get(n, 6000)}")
    report(sum(count.values()) <= TOTAL, f"triangles total: {sum(count.values())} / {TOTAL}")
    report(flat == 0, f"faces without area: {flat}")

    # glow mapping: inside one region, true proportions
    ob = bpy.data.objects["emissive-windows"]
    V, F = arrays(ob)
    uv = attribute(ob.data, "uv0", 2, "vector")
    regions = materials.glow_regions()
    used, stretch, i = {}, 0, 0
    panes = []
    for f in F:
        u = uv[i:i + len(f)]
        i += len(f)
        mid = u.mean(0)
        name = next((n for n, r in regions.items() if r["uv"][0] <= mid[0] <= r["uv"][2] and r["uv"][1] <= mid[1] <= r["uv"][3]), None)
        if name is None:
            report(False, f"window outside every region {mid}")
            continue
        r = regions[name]
        P = V[list(f)]
        h = P[:, 2].max() - P[:, 2].min()
        w = max(math.dist(p[:2], q[:2]) for p in P for q in P)
        du, dv = u.max(0) - u.min(0)
        scale = (w / (du / (r["uv"][2] - r["uv"][0]) * r["size"][0]), h / (dv / (r["uv"][3] - r["uv"][1]) * r["size"][1]))
        stretch = max(stretch, abs(scale[0] / scale[1] - 1))
        used[name] = used.get(name, 0) + 1
        k = int(np.argmin(u @ np.array([1.0, 0.01])))
        panes.append((name, nearest(P.mean(0)), P.mean(0)))
    report(stretch < 0.03, f"window proportions, largest error {stretch:.3f}, regions {used}")
    twins = [(a[1], a[0]) for x, a in enumerate(panes) for b in panes[x + 1:] if a[0] == b[0] and a[1] == b[1] and a[0] not in ("window-arch", "door-light") and np.linalg.norm(a[2] - b[2]) < 2.8]
    report(not twins, f"same window picture side by side {twins}")

    # grain along the part, texture scale
    for o in static:
        s = materials.TILE[o.data.materials[0].name]
        V, F = arrays(o)
        uv = attribute(o.data, "uv0", 2, "vector")
        i, ratio, area = 0, [], []
        for f in F:
            P, u = V[list(f)[:3]], uv[i:i + 3] * s
            i += len(f)
            a3 = np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0]))
            a2 = abs(np.cross(np.append(u[1] - u[0], 0), np.append(u[2] - u[0], 0))[2])
            ratio.append(math.sqrt(a2 / max(a3, 1e-9)))
            area.append(a3)
        ratio, area = np.array(ratio), np.array(area)
        order = np.argsort(ratio)
        med = ratio[order][np.searchsorted(np.cumsum(area[order]), area.sum() / 2)]
        if not 0.5 < med < 2.0:
            report(False, f"texture scale {o.name}: {med:.2f}")
        smear = area[ratio < 0.12].sum() / area.sum()
        if smear > 0.01:
            report(False, f"texture scale {o.name}: {100 * smear:.1f} % of the surface is smeared")
    if not any("texture scale" in b for b in bad):
        report(True, "texture scale of every static mesh")

    with open(os.path.join(folder, "colliders-buildings.json"), encoding="utf-8") as f:
        cols = json.load(f)

    def inside(x, y, pad=0.25):
        for c in cols:
            dx, dz = x - c["x"], -y - c["z"]
            if c["type"] == "circle":
                if math.hypot(dx, dz) < c["r"] + pad:
                    return c
            else:
                a = c["ry"]     # three.js: local = rotate(-ry) about Y
                lx, lz = dx * math.cos(a) - dz * math.sin(a), dx * math.sin(a) + dz * math.cos(a)
                if abs(lx) < c["hx"] + pad and abs(lz) < c["hz"] + pad:
                    return c
        return None

    # rays from where people walk: a hit on the back of a face would be a hole on the web
    verts, faces, owner, base = [], [], [], 0
    for o in meshes:
        V, F = arrays(o)
        verts += [tuple(v) for v in V.tolist()]
        faces += [[k + base for k in f] for f in F]
        owner += [o.name] * len(F)
        base += len(V)
    tree = BVHTree.FromPolygons([Vector(v) for v in verts], faces)
    rng = np.random.default_rng(1)
    cen = np.array([np.mean([verts[k] for k in f], 0) for f in faces])
    hits = {}
    seen = np.zeros(len(faces), bool)
    total = 0
    for i in rng.integers(0, len(faces), args.rays):
        n = nearest(cen[i])
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(5.5, 14)
        eye = Vector((SPOTS[n][0] + r * math.cos(a), SPOTS[n][1] + r * math.sin(a), 1.45))
        if math.hypot(eye.x, eye.y) > 33 or inside(eye.x, eye.y, 0.3):
            continue
        d = (Vector(cen[i] + rng.normal(0, 0.03, 3)) - eye).normalized()
        loc, nor, idx, _ = tree.ray_cast(eye, d)
        if idx is None:
            continue
        total += 1
        seen[idx] = True
        if nor.dot(d) > 0.02:
            e = hits.setdefault(owner[idx], [0, {}])
            e[0] += 1
            key = tuple(np.round(cen[idx], 1).tolist())
            e[1][key] = e[1].get(key, 0) + 1
    back = sum(e[0] for e in hits.values())
    for n, (c, where) in sorted(hits.items(), key=lambda x: -x[1][0])[:8]:
        print("      back", n, c, sorted(where.items(), key=lambda x: -x[1])[:5])
    report(back / max(total, 1) < 0.01, f"back faces hit by {back} of {total} rays ({100 * back / max(total, 1):.2f} %)")

    # bell clearance
    bell = bpy.data.objects["bell"]
    others = [i for i, o in enumerate(owner) if o != "bell"]
    rest = BVHTree.FromPolygons([Vector(v) for v in verts], [faces[i] for i in others])
    touch = []
    for deg in range(-30, 31, 5):
        m = bell.matrix_world @ Matrix.Rotation(math.radians(deg), 4, "X")
        t = BVHTree.FromPolygons([m @ v.co for v in bell.data.vertices], [tuple(p.vertices) for p in bell.data.polygons])
        if t.overlap(rest):
            touch.append(deg)
    report(not touch, f"bell swings from -30 to 30 degrees without contact {touch}")

    sb = bpy.data.objects["spot-bell"]
    rope = bpy.data.objects["bell-rope"]
    low = min((rope.matrix_world @ v.co).z for v in rope.data.vertices)
    f = -(sb.matrix_world.to_3x3() @ Vector((0, 1, 0)))
    to = (rope.location - sb.location)
    to.z = 0
    report(inside(*sb.location[:2]) is None, f"spot-bell is free, faces the rope {f.angle(to) * 57.3:.1f} deg off, distance {to.length:.2f}, rope ends at {low:.2f}")
    a = math.atan2(8, 27)
    porch = Matrix.Rotation(a, 3, "Z") @ Vector((0, -4.2, 0)) + Vector((-8, 27, 0))
    report(inside(porch.x, porch.y) is None, "church porch is open")
    report(all(inside(*p, pad=-0.1) for p in SPOTS.values()), f"{len(cols)} colliders cover every building")

    lights = [o for o in bpy.data.collections["bake-lights"].objects]
    print("      lights:", sum(o.name.startswith("light-window-") for o in lights), "window,", sum(o.name.startswith("light-porch-") for o in lights), "porch,",
          "energy %.1f..%.1f W" % (min(o.data.energy for o in lights), max(o.data.energy for o in lights)))
    for n in ("bell", "bell-rope", "spot-bell"):
        o = bpy.data.objects[n]
        print("     ", n, [round(v, 4) for v in o.location], "rotation z %.3f deg" % math.degrees(o.rotation_euler.z), [round(v, 3) for v in o.dimensions])
    print("      empties:", sorted((o.name, [round(v, 2) for v in o.location]) for o in bpy.data.objects if o.type == "EMPTY"))
    h = hashlib.sha256()
    for o in meshes:
        h.update(o.name.encode())
        V, F = arrays(o)
        h.update(V.tobytes()), h.update(json.dumps(F).encode())
        for n, w, kind in (("uv0", 2, "vector"), ("col", 4, "color"), ("lm-density", 1, "value")):
            h.update(attribute(o.data, n, w, kind).tobytes())
    print("mesh digest", h.hexdigest())
    if bad:
        print(len(bad), "checks failed")
        sys.exit(1)
    print("all checks passed")


main()
