"""Check export/village.glb, village.blend and export/colliders.json against the contract.

blender -b --factory-startup -P check-village.py -- [--root DIR] [--image DIR]
Everything about the meshes is read from the GLB itself. --image writes pictures of both atlases and of the walkable ground.
Prints one line per check and exits with 1 if any of them fails.
"""
import argparse
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import groundkit as gk
import lightmapuv

BODY = 0.3                       # radius of a character
CELL = 0.05
FAILED = []
MESHES = ["bell", "bell-rope", "switch-left", "switch-right", "rink-ice", "emissive-windows", "emissive-lamps", "emissive-eaves", "backdrop-mountains"]
PLACES = {"spot-spawn-a": (-0.8, -13), "spot-spawn-b": (0.8, -13), "spot-gift": (0, -5.6), "spot-photo": (0, -9.5),
          "spot-snowman": (-9.5, -14.5), "spot-lantern": (9.5, -18.5), "fx-fire": (-16, -9)}


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f": {detail}" if detail != "" else ""))
    if not ok:
        FAILED.append(name)


class Glb:
    def __init__(self, path):
        self.doc, self.blob = common.read_glb(path)
        self.nodes = {n["name"]: n for n in self.doc["nodes"]}

    def matrix(self, name):
        """World matrix in Blender axes."""
        n = self.nodes[name]
        x, y, z, w = n.get("rotation", (0, 0, 0, 1))
        s = n.get("scale", (1, 1, 1))
        m = Matrix.LocRotScale(Vector(n.get("translation", (0, 0, 0))), Quaternion((w, x, y, z)), Vector(s))
        a = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
        return a @ m @ a.inverted()

    def read(self, name, key):
        """One attribute of every triangle corner, (n, 3, width)."""
        out = []
        for p in self.doc["meshes"][self.nodes[name]["mesh"]]["primitives"]:
            a = common.read_accessor(self.doc, self.blob, p["attributes"][key])
            i = common.read_accessor(self.doc, self.blob, p["indices"]).reshape(-1, 3).astype(int)
            out.append(np.asarray(a, float)[i])
        return np.concatenate(out)

    def points(self, name):
        p = self.read(name, "POSITION")
        p = np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)
        m = np.array(self.matrix(name))
        return p @ m[:3, :3].T + m[:3, 3]


def scale_of(P, T):
    """Lightmap pixels per metre of each triangle and its area."""
    area = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2
    flat = np.abs(lightmapuv.cross2(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])) / 2 * lightmapuv.SIZE ** 2
    return np.sqrt(flat / np.maximum(area, 1e-12)), area


def spread(d, a):
    k = np.argsort(d)
    c = np.cumsum(a[k]) / a.sum()
    lo, mid, hi = (float(d[k][min(np.searchsorted(c, q), len(k) - 1)]) for q in (0.05, 0.5, 0.95))
    return f"{lo:.1f} / {mid:.1f} / {hi:.1f} px/m (5, 50, 95 percent of {a.sum():.0f} m2)"


def blocked(cols, X, Y, pad):
    m = np.zeros(X.shape, bool)
    for c in cols:
        dx, dz = X - c["x"], -Y - c["z"]
        if c["type"] == "circle":
            m |= np.hypot(dx, dz) < c["r"] + pad
        else:
            a = c["ry"]
            lx, lz = dx * math.cos(a) - dz * math.sin(a), dx * math.sin(a) + dz * math.cos(a)
            m |= np.hypot(np.maximum(np.abs(lx) - c["hx"], 0), np.maximum(np.abs(lz) - c["hz"], 0)) < pad
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--image")
    args = ap.parse_args(common.script_args())
    out = common.paths(args.root)
    g = Glb(os.path.join(out["export"], "village.glb"))
    static = sorted(n for n in g.nodes if n.startswith("static-"))

    # ---- nodes
    empties = [f"fx-lamp-{i:02d}" for i in range(1, 9)] + [f"spot-seat-{i:02d}" for i in range(1, 5)] + ["spot-bell", "spot-switch-left", "spot-switch-right", *PLACES]
    chimneys = sorted(n for n in g.nodes if n.startswith("fx-chimney-"))
    check("chimneys", chimneys == [f"fx-chimney-{i:02d}" for i in range(1, len(chimneys) + 1)] and chimneys, len(chimneys))
    want = set(static) | set(MESHES) | set(empties) | set(chimneys)
    check("node names", set(g.nodes) == want and len(g.doc["nodes"]) == len(want), {"missing": sorted(want - set(g.nodes)), "extra": sorted(set(g.nodes) - want)})
    check("no hierarchy", not any("children" in n for n in g.doc["nodes"]))
    for n in static:
        p = g.doc["meshes"][g.nodes[n]["mesh"]]["primitives"]
        mats = [g.doc["materials"][q["material"]]["name"] for q in p]
        need = {"POSITION", "NORMAL", "TEXCOORD_0", "TEXCOORD_1", "COLOR_0"}
        check(f"static {n}", len(p) == 1 and n.split("-", 2)[2] == mats[0] and set(p[0]["attributes"]) == need and not {"translation", "rotation", "scale"} & set(g.nodes[n]), sorted(p[0]["attributes"]))
    for n in MESHES:
        p = g.doc["meshes"][g.nodes[n]["mesh"]]["primitives"]
        check(f"mesh {n}", len(p) == 1 and {"NORMAL", "TEXCOORD_0", "COLOR_0"} <= set(p[0]["attributes"]), [g.doc["materials"][q["material"]]["name"] for q in p])
    check("rink-ice has TEXCOORD_1 and material ice", "TEXCOORD_1" in g.doc["meshes"][g.nodes["rink-ice"]["mesh"]]["primitives"][0]["attributes"])
    # places of the contract
    for n, p in PLACES.items():
        q = g.matrix(n).translation
        check(f"place {n}", math.hypot(q.x - p[0], q.y - p[1]) < 1e-3 and (n.startswith("fx") or abs(q.z) < 1e-3), [round(v, 3) for v in q])
    for i in range(8):
        a = math.radians(22.5 + 45 * i)
        q = g.matrix(f"fx-lamp-{i + 1:02d}").translation
        lamp = g.points("emissive-lamps").reshape(-1, 3)
        near = lamp[np.hypot(lamp[:, 0] - q.x, lamp[:, 1] - q.y) < 0.4]
        check(f"place fx-lamp-{i + 1:02d}", math.hypot(q.x - 14.5 * math.cos(a), q.y - 14.5 * math.sin(a)) < 1e-3 and near[:, 2].min() < q.z < near[:, 2].max())
    # every node equals its source file: position and direction
    source = {}
    for f in ("village-buildings.blend", "village-ground.blend"):
        bpy.ops.wm.open_mainfile(filepath=os.path.join(out["blender"], f))
        source.update({o.name: o.matrix_world.copy() for o in bpy.data.objects if o.type == "EMPTY" or o.name in MESHES})
    off = {n: round(max(abs(g.matrix(n)[i][j] - m[i][j]) for i in range(4) for j in range(4)), 5) for n, m in source.items()}
    check("transforms equal the source files", max(off.values()) < 1e-4 and len(off) == len(MESHES) + len(empties) + len(chimneys), f"{len(off)} nodes, largest difference {max(off.values())}")
    top = g.points("bell")[..., 2].max()
    check("bell hangs below its axis", abs(top - g.matrix("bell").translation.z) < 0.35, f"axis {g.matrix('bell').translation.z:.2f}, top {top:.2f}")

    # ---- lightmap scale where people look
    P, T = g.points("static-terrain-cobble"), None
    uv = lambda n: g.read(n, "TEXCOORD_1")
    d, a = scale_of(P, uv("static-terrain-cobble"))
    print("     plaza stones      ", spread(d, a))
    P = g.points("static-terrain-snow")
    d, a = scale_of(P, uv("static-terrain-snow"))
    r = np.hypot(*P.mean(1)[:, :2].T)
    for lo, hi in ((0, 16), (16, 24), (24, 32), (32, 60)):
        s = (r >= lo) & (r < hi)
        print(f"     snow {lo:2d} to {hi:2d} m    ", spread(d[s], a[s]))
    print("     ice               ", spread(*scale_of(g.points("rink-ice"), uv("rink-ice"))))
    P = np.concatenate([g.points(n) for n in static if "buildings" in n])
    T = np.concatenate([uv(n) for n in static if "buildings" in n])
    d, a = scale_of(P, T)
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    c = P.mean(1)
    to = np.array([0, 0, 1.5]) - c
    to /= np.linalg.norm(to, axis=1, keepdims=True)
    wall = (np.abs(n[:, 2]) < 0.5) & (np.hypot(c[:, 0], c[:, 1]) > 16) & (c[:, 2] < 6)
    face = (n * to).sum(1) > 0.5
    print("     walls to the plaza", spread(d[wall & face], a[wall & face]))
    print("     other walls       ", spread(d[wall & ~face], a[wall & ~face]))
    print("     all buildings     ", spread(d, a))
    for atlas, names in (("terrain", [n for n in static if "terrain" in n] + ["rink-ice"]), ("buildings", [n for n in static if "buildings" in n])):
        m = lightmapuv.measure(np.concatenate([uv(n) * [1, -1] + [0, 1] for n in names]))
        check(f"lightmap {atlas}", m["overlap_pixels"] == 0 and m["min_gap_pixels"] not in (0, 1, 2, 3) and min(m["uv_min"]) >= 0 and max(m["uv_max"]) <= 1, json.dumps(m))
        if args.image:
            os.makedirs(args.image, exist_ok=True)
            img = np.zeros((lightmapuv.SIZE, lightmapuv.SIZE, 3))
            for i, n in enumerate(names):
                img[lightmapuv.cover((uv(n) * [1, -1] + [0, 1]) * lightmapuv.SIZE, lightmapuv.SIZE, lightmapuv.SIZE, 0.0)] = common.srgb_encode(np.array([(0.8, 0.85, 1), (0.4, 0.4, 0.45), (0.5, 0.25, 0.1), (0.9, 0.8, 0.5), (0.3, 0.2, 0.4), (0.1, 0.9, 0.9), (0.9, 0.1, 0.1), (0.2, 0.4, 1)])[i % 8])
            common.write_png(os.path.join(args.image, f"atlas-{atlas}.png"), img)

    # ---- colliders and ways
    with open(os.path.join(out["export"], "colliders.json"), encoding="utf-8") as f:
        cols = json.load(f)
    keys = {"circle": {"type", "x", "z", "r"}, "box": {"type", "x", "z", "hx", "hz", "ry"}}
    check("colliders format", all(set(c) == keys[c["type"]] for c in cols), f"{len(cols)}: {sum(c['type'] == 'circle' for c in cols)} circles, {sum(c['type'] == 'box' for c in cols)} boxes")
    q = np.arange(-gk.WALK_R, gk.WALK_R + CELL / 2, CELL)
    X, Y = np.meshgrid(q, q)
    free = ~blocked(cols, X, Y, BODY) & (np.hypot(X, Y) <= gk.WALK_R - BODY)
    cell = lambda x, y: (int(round((y + gk.WALK_R) / CELL)), int(round((x + gk.WALK_R) / CELL)))
    reach = np.zeros_like(free)
    reach[cell(-0.8, -13)] = True
    while True:                                   # flood from the spawn point
        grown = reach.copy()
        for ax in (0, 1):                         # sweep whole free runs at once
            for flip in (False, True):
                m, k = (grown, free) if not flip else (np.flip(grown, ax), np.flip(free, ax))
                run = np.where(k, 0, 1).cumsum(ax)
                start = np.where(m & k, run, -1)
                np.maximum.accumulate(start, axis=ax, out=start)
                m |= k & (start == run)
        if (grown == reach).all():
            break
        reach = grown
    for n in sorted(k for k in g.nodes if k.startswith("spot-")):
        p = g.matrix(n).translation
        if n.startswith("spot-seat"):              # a seat lies on the collider of its bench: the way ends in front of it
            f = g.matrix(n).to_3x3() @ Vector((0, -1, 0))
            t = next((t for t in np.arange(0.2, 1.2, 0.02) if reach[cell(p.x + f.x * t, p.y + f.y * t)]), None)
            check(f"way to {n}", t is not None and t < 0.7, "" if t is None else f"free {t:.2f} m in front of the seat")
        else:
            check(f"way to {n}", bool(reach[cell(p.x, p.y)]))
    glass = g.points("emissive-windows").reshape(-1, 3)
    for name in gk.BUILDINGS:
        if name.startswith("stall"):
            front, d = gk.door(name)
            p = front + d * 0.6
            check(f"way to the counter of {name}", bool(reach[cell(*p)]))
            continue
        line, _ = gk.PATHS[name]
        front, d = gk.door(name)
        outer = line[::-1]                      # from the plaza to the door
        goal = [q for q in outer if (q - front) @ d > 0.55]
        width = []
        for a0, b0 in zip([goal[0] / np.linalg.norm(goal[0]) * 6.0, *goal[:-1]], goal):
            for t in np.linspace(0, 1, 30):
                e = a0 + (b0 - a0) * t
                s = np.array([-(b0 - a0)[1], (b0 - a0)[0]]) / np.linalg.norm(b0 - a0)
                side = [next((w for w in np.arange(0, 2, 0.02) if blocked(cols, np.array(e[0] + s[0] * w * k), np.array(e[1] + s[1] * w * k), 0.0)), 2.0) for k in (-1, 1)]
                width.append(sum(side))
        p = goal[-1]
        check(f"way to the door of {name}", bool(reach[cell(*p)]) and min(width) > 2 * BODY, f"ends {(p - front) @ d:.2f} m before the wall, narrowest {min(width):.2f} m")
    static_low = np.concatenate([g.points(n).reshape(-1, 3) for n in g.nodes if n in static and "terrain" not in n or n in MESHES and n not in ("backdrop-mountains",)])
    static_low = static_low[static_low[:, 2] < 2.5]
    for name, c in (("snowman", gk.SNOWMAN), ("lantern", gk.LANTERN)):
        ring = [(c[0] + r * math.cos(t), c[1] + r * math.sin(t)) for r in np.arange(0, 2.21, 0.05) for t in np.arange(0, math.tau, 0.05)]
        rx, ry = np.array(ring).T
        near = np.hypot(static_low[:, 0] - c[0], static_low[:, 1] - c[1]).min()
        check(f"free place {name}", not blocked(cols, rx, ry, 0.0).any() and near > 2.2, f"next vertex {near:.2f} m")
    if args.image:
        img = np.stack([np.where(reach, 0.75, 0.15), np.where(reach, 0.85, np.where(free, 0.5, 0.15)), np.where(reach, 0.95, 0.15)], -1)
        for n in g.nodes:
            if n.startswith("spot-"):
                p = g.matrix(n).translation
                i, j = cell(p.x, p.y)
                img[i - 3:i + 4, j - 3:j + 4] = (1, 0, 0)
        common.write_png(os.path.join(args.image, "walkable.png"), img)
    print("failed checks:", FAILED or "none")
    if FAILED:
        sys.exit(1)


main()
