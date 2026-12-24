"""Check village-ground.blend, colliders-ground.json, forest.glb and forest.json against the contract.

blender -b --factory-startup -P check-ground.py -- [--root DIR]
Prints one line per check and exits with 1 if any of them fails.
"""
import argparse
import hashlib
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import groundkit as gk
import materials

FAILED = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f": {detail}" if detail != "" else ""))
    if not ok:
        FAILED.append(name)


def data(ob):
    me = ob.data
    v = np.array([(ob.matrix_world @ x.co)[:] for x in me.vertices])
    f = [list(p.vertices) for p in me.polygons]
    return v, f


def normal_area(v, f):
    p = v[f]
    n = np.zeros(3)
    for i in range(1, len(f) - 1):
        n += np.cross(p[i] - p[0], p[i + 1] - p[0]) / 2
    return n


def seen_from_behind(obs, scene, views=26):
    """Look at every object from outside and count first hits on back faces. Those are holes on the web."""
    V, F, own = [], [], []
    for ob in scene:
        v, _ = data(ob)
        ob.data.calc_loop_triangles()
        f = [list(t.vertices) for t in ob.data.loop_triangles]      # bent quads have no single normal
        b = sum(len(x) for x in V)
        V.append(v)
        F += [[b + k for k in q] for q in f]
        own += [ob.name] * len(f)
    V = np.concatenate(V)
    tree = BVHTree.FromPolygons(V.tolist(), F)
    rng = np.random.default_rng(1)
    names, bad, rays = {o.name for o in obs}, {}, 0
    for i, f in enumerate(F):
        if own[i] not in names:
            continue
        c = V[f].mean(0)
        for _ in range(views):
            a, d = rng.uniform(0, math.tau), rng.uniform(2.8, 5.0)
            eye = np.array([c[0] + d * math.cos(a), c[1] + d * math.sin(a), rng.uniform(0.5, 4.2)])
            to = c + rng.normal(0, 0.01, 3) - eye
            loc, n, idx, _ = tree.ray_cast(Vector(eye), Vector(to).normalized(), 12.0)
            rays += 1
            if idx is None or own[idx] not in names or n.dot(Vector(to)) <= 0:
                continue
            # a ray can slip through the seam of two faces, a real hole also shows from beside it
            again = 0
            for _ in range(4):
                e2 = Vector(eye + rng.normal(0, 0.004, 3))
                hit = tree.ray_cast(e2, (loc - e2).normalized(), 12.0)
                again += hit[2] is not None and own[hit[2]] in names and hit[1].dot(loc - e2) > 0
            if again == 4:
                bad.setdefault(own[idx], []).append([round(float(q), 2) for q in loc])
    # a real hole is met again and again, a slip along a seam is not
    return {k: v for k, v in bad.items() if len(v) > 0.002 * views * sum(o == k for o in own)}, rays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    args = ap.parse_args(common.script_args())
    out = common.paths(args.root)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(out["blender"], "village-ground.blend"))
    obj = bpy.data.objects
    meshes = [o for o in obj if o.type == "MESH"]
    static = list(bpy.data.collections["ground-static"].objects)
    nodes = [o for o in bpy.data.collections["ground-nodes"].objects]

    # ---- triangles
    tri = {o.name: gk.triangles(o) for o in meshes}
    items = {"terrain": (14000, ["terrain-"]), "rink-ice": (300, ["rink-ice"]), "lamps": (4000, ["lamps-", "emissive-lamps"]),
             "switches": (700, ["switches-", "switch-"]), "bonfire and benches": (1500, ["bonfire-", "benches-"]),
             "snow walls": (1000, ["snow-walls-"]), "backdrop-mountains": (1000, ["backdrop-mountains"])}
    seen = 0
    for name, (limit, pre) in items.items():
        n = sum(t for k, t in tri.items() if any(k.startswith(p) for p in pre))
        seen += n
        check(f"triangles {name}", 0 < n <= limit, f"{n} of {limit}")
    check("triangles total", seen == sum(tri.values()) and seen <= 28000, f"{sum(tri.values())} of 28000")

    # ---- attributes
    for o in meshes:
        me, bad = o.data, []
        if [l.name for l in me.uv_layers] != ["uv0"]:
            bad.append("uv0")
        c = me.color_attributes.get("col")
        if not c or c.domain != "CORNER" or c.data_type != "FLOAT_COLOR":
            bad.append("col")
        else:
            a = np.empty(len(c.data) * 4, np.float32)
            c.data.foreach_get("color", a)
            a = a.reshape(-1, 4)
            if a[:, :3].max() > 1 or a[:, :3].min() < 0 or (a[:, 3] != 1).any():
                bad.append("col range")
        d = me.attributes.get("lm-density")
        if not d or d.domain != "FACE" or d.data_type != "FLOAT":
            bad.append("lm-density")
        if len(o.material_slots) != 1 or o.material_slots[0].material.name not in materials.NAMES:
            bad.append("material")
        want = {"terrain-": "terrain"}.get(o.name[:8], "buildings")
        if o in static and (o.get("part") != want or o.name.split("-")[-1] != o.material_slots[0].material.name):
            bad.append("part or name")
        if any(abs(s - 1) > 1e-6 for s in o.scale) or any(abs(r) > 1e-6 for r in o.rotation_euler):
            bad.append("rotation or scale")
        if o in static and o.location.length > 0:
            bad.append("location")
        uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers[0].uv.foreach_get("vector", uv)
        if not np.isfinite(uv).all():
            bad.append("uv values")
        v, f = data(o)
        area = np.array([np.linalg.norm(normal_area(v, q)) for q in f])
        if (area < 1e-7).any():
            bad.append(f"{int((area < 1e-7).sum())} degenerate faces")
        used = {k for q in f for k in q}
        if len(used) != len(v):
            bad.append("loose vertices")
        if len({tuple(sorted(q)) for q in f}) != len(f):
            bad.append("double faces")
        check(f"mesh {o.name}", not bad, ", ".join(bad) or f"{tri[o.name]} tris, {len(v)} verts, {o.material_slots[0].material.name}")
        tile = materials.TILE[o.material_slots[0].material.name]
        if tile and o.name != "backdrop-mountains":
            uv = uv.reshape(-1, 2) * tile
            ratio = []
            for p, a in zip(me.polygons, area):
                q = uv[p.loop_start:p.loop_start + p.loop_total]
                s = abs(sum(q[i][0] * q[(i + 1) % len(q)][1] - q[(i + 1) % len(q)][0] * q[i][1] for i in range(len(q)))) / 2
                ratio.append((math.sqrt(max(s, 1e-12) / max(a, 1e-12)), a))
            r, w = np.array(ratio).T
            k = np.argsort(r)
            cum = np.cumsum(w[k]) / w.sum()
            lo, mid, hi = (r[k][np.searchsorted(cum, q)] for q in (0.05, 0.5, 0.95))
            print(f"     texture scale {lo:.2f} / {mid:.2f} / {hi:.2f} (5, 50, 95 percent of the area)")

    # ---- orientation
    snow, stones = obj["terrain-snow"], obj["terrain-cobble"]
    for o in (snow, stones, obj["rink-ice"]):
        v, f = data(o)
        check(f"facing up {o.name}", all(normal_area(v, q)[2] > 0 for q in f))
    v, f = data(obj["backdrop-mountains"])
    check("mountains face the village", all(normal_area(v, q) @ (Vector((0, 0, 60)) - Vector(v[q].mean(0))) > 0 for q in f))
    props = [o for o in meshes if o not in (snow, stones) and o.name not in ("rink-ice", "backdrop-mountains")]
    bad, rays = seen_from_behind(props, meshes)
    check("no back faces visible on props", not bad, {k: (len(v), v[:3]) for k, v in bad.items()} or f"{rays} sight lines")

    # ---- surfaces that lie on each other
    sv, sf = data(snow)
    cv, cf = data(stones)
    st, ct = BVHTree.FromPolygons(sv.tolist(), sf), BVHTree.FromPolygons(cv.tolist(), cf)
    q = np.arange(-16.4, 16.41, 0.05)
    gap, on_ice = [], 0
    for x in q:
        for y in q:
            c = ct.ray_cast(Vector((x, y, 5)), Vector((0, 0, -1)))[0]
            if c is None:
                continue
            on_ice += gk.rink_distance(x, y) < 0
            s = st.ray_cast(Vector((x, y, 5)), Vector((0, 0, -1)))[0]
            if s is not None:
                gap.append(s.z - c.z)
    gap = np.array(gap)
    check("no paving under the ice", on_ice == 0, on_ice)
    close = (np.abs(gap) < 0.0005).mean()
    check("snow and stones keep apart", close < 0.02, f"{close * 100:.2f} % of the shared area within 0.5 mm, {(gap < 0).mean() * 100:.1f} % of it is snow below the stones")

    # ---- ground height
    sv, sf = data(snow)
    cv, cf = data(stones)
    ground = BVHTree.FromPolygons(np.concatenate([sv, cv]).tolist(), sf + [[len(sv) + k for k in q] for q in cf])

    def height(x, y):
        return ground.ray_cast(Vector((x, y, 40)), Vector((0, 0, -1)))[0]
    g = np.arange(-32, 32.01, 0.2)
    X, Y = (a.ravel() for a in np.meshgrid(g, g))
    k = (np.hypot(X, Y) < 31.95) & (gk.rink_distance(X, Y) > 0.02)
    X, Y = X[k], Y[k]
    hits = [height(x, y) for x, y in zip(X, Y)]
    check("no holes inside radius 32", all(h is not None for h in hits), sum(h is None for h in hits))
    Z = np.array([h.z if h else np.nan for h in hits])
    near = np.stack([gk.plaza_bank(X + dx, Y + dy) + gk.rink_bank(X + dx, Y + dy) for dx in (-0.66, 0, 0.66) for dy in (-0.66, 0, 0.66)]).max(0)
    bank = near > 0.002                       # one mesh cell around a bank belongs to its slope
    r = np.hypot(X, Y)
    check("ground height without banks", np.nanmin(Z[~bank]) >= -0.06 and np.nanmax(Z[~bank]) <= 0.0605, f"{np.nanmin(Z[~bank]):.4f} to {np.nanmax(Z[~bank]):.4f}, highest at {X[~bank][np.nanargmax(Z[~bank])]:.1f}, {Y[~bank][np.nanargmax(Z[~bank])]:.1f}")
    check("height of the banks", np.nanmax(Z) <= 0.3, f"{np.nanmin(Z):.4f} to {np.nanmax(Z):.4f}")
    a = np.linspace(0, math.tau, 180)
    edge = [height(59.5 * math.cos(t), 59.5 * math.sin(t)).z for t in a]
    check("terrain rises to the wood", min(edge) > 2.0, f"{min(edge):.2f} to {max(edge):.2f} at radius 59.5")
    n = gk.RINK_C - gk.RINK_GATE
    n = n / np.linalg.norm(n)
    t = np.array([-n[1], n[0]])
    free = [w for w in np.arange(-3, 3.01, 0.05) if all((height(*(gk.RINK_GATE + t * w - n * q)) or Vector((0, 0, 0))).z <= 0.06 for q in np.arange(0.0, 2.2, 0.1))]
    check("rink entrance", max(free) - min(free) >= 2.5 and len(free) >= 50, f"{max(free) - min(free):.2f} m")
    for name in gk.BUILDINGS:
        if not name.startswith("stall"):
            line, half = gk.PATHS[name]
            inside, beside = [], []
            for p, q in zip(line[1:6], line[2:7]):
                d = (q - p) / np.linalg.norm(q - p)
                s = np.array([-d[1], d[0]])
                inside += [height(*(q + s * w)).z for w in (-0.4, 0, 0.4)]
                side = [q + s * w * (half + 0.9) for w in (-1, 1)]
                beside += [height(*e).z for e in side if gk.plaza_bank(*e) < 0.002 and gk.path_mask(*e) < 0.01]
            inside, beside = np.mean(inside), np.mean(beside)
            check(f"path {name}", 0.030 <= beside - inside <= 0.050, f"{(beside - inside) * 100:.1f} cm lower")

    # ---- nodes
    def at(name, p, tol=1e-4):
        o = obj.get(name)
        check(f"node {name}", o is not None and (o.matrix_world.translation - Vector(p)).length <= tol, "" if o is None else np.round(o.matrix_world.translation, 3).tolist())
        return o

    def looks(name, d):
        o = obj[name]
        f = o.matrix_world.to_3x3() @ Vector((0, -1, 0))
        d = Vector((*d, 0)).normalized()
        check(f"direction {name}", f.dot(d) > 0.9999)
    for name, p, d in (("spot-spawn-a", (-0.8, -13), (0.8, 13)), ("spot-spawn-b", (0.8, -13), (-0.8, 13)), ("spot-gift", (0, -5.6), (0, 1)),
                       ("spot-photo", (0, -9.5), (0, -1)), ("spot-snowman", (-9.5, -14.5), (9.5, 14.5)), ("spot-lantern", (9.5, -18.5), (-9.5, 18.5))):
        at(name, (*p, 0))
        looks(name, d)
    for i in range(8):
        a = math.radians(22.5 + 45 * i)
        at(f"fx-lamp-{i + 1:02d}", (14.5 * math.cos(a), 14.5 * math.sin(a), 2.975), 0.02)
    check("node fx-fire", (obj["fx-fire"].location.xy - Vector((-16, -9))).length < 1e-4)
    for side, x in (("left", -5.2), ("right", 5.2)):
        o = obj[f"spot-switch-{side}"]
        check(f"node {o.name}", abs(o.location.x - x) < 1e-4 and o.location.y < -4.2 and o.location.z == 0, np.round(o.location, 3).tolist())
        looks(o.name, (0, 1))
        h = obj[f"switch-{side}"]
        check(f"node {h.name}", abs(h.location.x - x) < 1e-4 and abs(h.location.y + 4.2) < 0.3, np.round(h.location, 3).tolist())
        box = []
        for q in ("switches-wood", "switches-metal", "switches-snow"):
            bv, bf = data(obj[q])
            box.append(BVHTree.FromPolygons(bv.tolist(), bf))
        hv, hf = np.array([p.co[:] for p in h.data.vertices]), [list(p.vertices) for p in h.data.polygons]
        lever = [q for q in hf if np.hypot(hv[q][:, 1], hv[q][:, 2]).max() > 0.05]      # the axle itself sits in the hinge
        hit = []
        for deg in range(-35, 36, 5):
            m = h.matrix_world @ Matrix.Rotation(math.radians(deg), 4, "X")
            tv = [(m @ Vector(p))[:] for p in hv]
            moving = BVHTree.FromPolygons(tv, lever)
            hit += [(deg, i) for i, b in enumerate(box) if b.overlap(moving)]
        check(f"travel of {h.name}", not hit, hit)
    wood = BVHTree.FromPolygons(*(x.tolist() if hasattr(x, "tolist") else x for x in data(obj["benches-wood"])))
    for i in range(1, 5):
        o = obj[f"spot-seat-{i:02d}"]
        q = wood.ray_cast(o.location + Vector((0, 0, 1)), Vector((0, 0, -1)))[0]
        f = o.matrix_world.to_3x3() @ Vector((0, -1, 0))
        to = (Vector((-16, -9, 0)) - Vector((o.location.x, o.location.y, 0))).normalized()
        check(f"node {o.name}", q is not None and abs(q.z - o.location.z) < 0.01 and f.dot(to) > 0.95, np.round(o.location, 3).tolist())
        snow_top = [p for p in data(obj["benches-snow"])[0] if math.hypot(p[0] - o.location.x, p[1] - o.location.y) < 0.10]
        check(f"seat {o.name} is clear", not snow_top)

    # ---- free places
    with open(os.path.join(out["blender"], "colliders-ground.json")) as fh:
        col = json.load(fh)
    pv = np.concatenate([data(o)[0] for o in props])
    for name, c in (("snowman", gk.SNOWMAN), ("lantern", gk.LANTERN)):
        d = np.hypot(pv[:, 0] - c[0], pv[:, 1] - c[1]).min()
        dc = min(math.hypot(k["x"] - c[0], -k["z"] - c[1]) - (k["r"] if k["type"] == "circle" else math.hypot(k["hx"], k["hz"])) for k in col)
        z = [height(c[0] + q * math.cos(t), c[1] + q * math.sin(t)).z for q in np.arange(0, 2.21, 0.2) for t in np.arange(0, 6.28, 0.3)]
        check(f"free place {name}", d > 2.2 and dc > 2.2 and max(z) - min(z) < 0.04, f"next object {d:.2f}, next collider {dc:.2f}, relief {max(z) - min(z):.3f}")
    kinds = [k["type"] for k in col]
    check("colliders", kinds.count("circle") == 10 and kinds.count("box") == 6, f"{len(col)} entries")
    # every prop vertex near the ground lies in a collider (loose snow excepted)
    miss = {}
    for o in props:
        if o.name.endswith("-snow") and o.name != "snow-walls-snow":
            continue
        for p in data(o)[0]:
            if 0.2 < p[2] < 1.4 and "switch-" not in o.name:
                inside = False
                for k in col:
                    dx, dy = p[0] - k["x"], p[1] + k["z"]
                    if k["type"] == "circle":
                        inside |= math.hypot(dx, dy) <= k["r"] + 0.03
                    else:
                        c, s = math.cos(k["ry"]), math.sin(k["ry"])
                        inside |= abs(dx * c + dy * s) <= k["hx"] + 0.03 and abs(-dx * s + dy * c) <= k["hz"] + 0.03
                if not inside:
                    miss[o.name] = miss.get(o.name, 0) + 1
    check("colliders cover the props", not miss, miss or "")
    lights = list(bpy.data.collections["bake-lights"].objects)
    check("bake lights", sorted(l.name for l in lights) == ["light-fire"] + [f"light-lamp-{i:02d}" for i in range(1, 9)],
          f"{len(lights)}, lamp {lights and obj['light-lamp-01'].data.energy:.0f} W, fire {obj['light-fire'].data.energy:.0f} W")
    check("no stand-ins in the file", not [o.name for o in obj if o.name.startswith("standin")])

    # ---- forest
    doc, blob = common.read_glb(os.path.join(out["export"], "forest.glb"))
    names = [n["name"] for n in doc["nodes"]]
    check("forest nodes", sorted(names) == ["forest-tree-a", "forest-tree-b"], names)
    for n in doc["nodes"]:
        ps = doc["meshes"][n["mesh"]]["primitives"]
        t = sum(doc["accessors"][p["indices"]]["count"] // 3 for p in ps)
        c = common.read_accessor(doc, blob, ps[0]["attributes"]["COLOR_0"])
        ok = t <= 450 and len(ps) == 1 and c[:, :3].max() <= 1 and (c.shape[1] == 3 or c[:, 3].min() > 0.999)
        check(f"glb {n['name']}", ok, f"{t} tris, colour {c[:, :3].min():.2f} to {c[:, :3].max():.2f}, {sorted(ps[0]['attributes'])}")
    m = doc["materials"]
    check("forest material", len(m) == 1 and m[0].get("alphaMode") == "MASK" and m[0].get("doubleSided") is True, m[0].get("alphaCutoff"))
    with open(os.path.join(out["export"], "forest.json")) as fh:
        wood = json.load(fh)
    p = np.array([common.from_three(k["p"]) for k in wood])
    rad = np.hypot(p[:, 0], p[:, 1])
    check("forest count", len(wood) >= 90 and {k["variant"] for k in wood} == {"a", "b"}, f"{len(wood)}, " + ", ".join(f"{v} {sum(k['variant'] == v for k in wood)}" for v in "ab"))
    check("forest radius", rad.min() >= 34 and rad.max() <= 55, f"{rad.min():.2f} to {rad.max():.2f}")
    dz = max(abs(height(q[0], q[1]).z - q[2]) for q in p)
    check("forest height", dz < 0.002, f"largest error {dz:.4f}")

    # ---- fingerprint for comparing two runs
    for o in sorted(meshes, key=lambda o: o.name):
        h = hashlib.sha256()
        me = o.data
        for seq, attr, n, t in ((me.vertices, "co", 3, np.float32), (me.loops, "vertex_index", 1, np.int32), (me.uv_layers[0].uv, "vector", 2, np.float32), (me.color_attributes["col"].data, "color", 4, np.float32)):
            b = np.empty(len(seq) * n, t)
            seq.foreach_get(attr, b)
            h.update(b.tobytes())
        print("mesh-hash", o.name, h.hexdigest()[:20])
    print("failed checks:", FAILED or "none")
    if FAILED:
        sys.exit(1)


main()
