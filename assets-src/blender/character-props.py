"""Puts the props of activity-props.glb into the hands of a character and measures how well they fit.

    BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
    $BLENDER -b --factory-startup -P character-props.py -- --char a --glb character-a.glb --model character-a-model.blend \
        --props activity-props.glb --stats stats-characters.json --out DIR

Every position comes from `usage` of the stats file, exactly as the web reads it (three.js axes). Writes
props-check-<char>.json to --out. Distances in metres: `palm` from the middle of the palm to the prop,
`mitten` how deep the mitten reaches into the prop, others how deep that part of the character reaches into it.
place() is also used by character-preview.py and character-render.py.
"""
import argparse
import importlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
clips = importlib.import_module("character-clips")
rig = importlib.import_module("character-rig")
check = importlib.import_module("character-check-motion")

CANDY = (0.0, 0.822, 0.0)               # marshmallow on the stick, activity-props.assembly
SNOWBALL = 0.10                         # diameter of the ball that is thrown
C = np.eye(4)
C[:3, :3] = check.TO_BLENDER            # three.js -> Blender


def matrix(p=(0, 0, 0), q=(0, 0, 0, 1), s=1.0):
    """4 x 4 from position, quaternion (x, y, z, w) and scale."""
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    m = np.eye(4)
    m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * s
    m[:3, 3] = p
    return m


def event(usage, clip, name):
    return next(e for e in usage["clips"][clip]["events"] if e["name"] == name)


def lantern_centre(usage, t):
    """Centre of the lower rim: held, then rising with the speed it had in the hands."""
    r, free = usage["clips"]["release"]["lantern"], event(usage, "release", "free")
    k = np.array(r["rim-height-while-held"])
    y = np.interp(t, k[:, 0], k[:, 1]) + max(0.0, t - free["time"]) * free["lantern-velocity"][1]
    return np.array([r["x"], y, r["z"]])


def place(usage, clip, t, hand):
    """[(node, 4 x 4 in three.js axes)] for the props of a clip at time t. hand: world matrix of hand-r (three.js)."""
    if clip == "roast":
        a = usage["attach"]["marshmallow-stick"]
        m = hand @ matrix(a["position"], a["quaternion"])
        return [("marshmallow-stick", m), ("marshmallow", m @ matrix(CANDY))]
    if clip == "throw" and t <= event(usage, "throw", "release")["time"] + 1e-6:
        a = usage["attach"]["snowball"]
        return [("snowball-large", hand @ matrix(np.array(a["palm"]) + np.array(a["normal"]) * SNOWBALL / 2, s=SNOWBALL))]
    if clip == "roll":
        b = usage["clips"]["roll"]["ball"]
        h = t * b["turn-per-second"] / 2
        return [("snowball-large", matrix(b["centre"], [np.sin(h) * k for k in b["turn-axis"]] + [np.cos(h)], 2 * b["radius"]))]
    if clip == "release" and t >= event(usage, "release", "hold")["time"] - 1e-6:
        return [("wish-lantern", matrix(lantern_centre(usage, t)))]
    if clip == "push":                      # the carrot goes into the head of the snowman
        a, b = event(usage, "push", "touch"), event(usage, "push", "full")
        k = np.clip((t - a["time"]) / (b["time"] - a["time"]), 0, 1)
        p = np.array(a["hand-r"]) * (1 - k) + np.array(b["hand-r"]) * k
        deep = np.array(b["hand-r"])
        return [("snowman-nose", matrix(p + [0.012, -0.010, 0.22], (0, 1, 0, 0))), ("snowball-large", matrix(deep + [0, 0, 0.16 + 0.25], s=0.5))]
    return []


def hand_matrix(view, i=0):
    return np.linalg.inv(C) @ view.W[i, view.g.index["hand-r"]]


def to_blender(m):
    return C @ m @ np.linalg.inv(C)


def load(path):
    """Imports the props, returns node -> object, hidden."""
    import bpy
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    out = {o.name: o for o in bpy.data.objects if o not in before and o.type == "MESH"}
    for o in out.values():
        o.hide_render = True
    return out


def measure(char, glb, model, props, usage):
    import bpy
    mesh_check = importlib.import_module("character-check-mesh")
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    bpy.ops.wm.read_factory_settings(use_empty=True)
    shapes = {}
    for n, o in load(props).items():
        me = o.data
        me.calc_loop_triangles()
        v, t = np.zeros(len(me.vertices) * 3), np.zeros(len(me.loop_triangles) * 3, int)
        me.vertices.foreach_get("co", v)
        me.loop_triangles.foreach_get("vertices", t)
        # one vertex per position, so that the surface is closed
        u, inv = np.unique(np.round(v.reshape(-1, 3), 5), axis=0, return_inverse=True)
        shapes[n] = (u, inv.ravel()[t.reshape(-1, 3)])
    g = check.Glb(glb)
    part, bind = mesh_check.vertex_parts(g, model)
    P = mesh_check.PARTS
    ids = lambda names: np.nonzero(np.isin(part, [P[n] for n in names]))[0]
    left = bind[:, 0] > 0
    groups = {"mitten-l": np.intersect1d(ids(["mitten"]), np.nonzero(left)[0]), "mitten-r": np.intersect1d(ids(["mitten"]), np.nonzero(~left)[0]),
              "legs": ids(["trousers", "boot", "boot-cuff", "boot-sole"]), "clothes": ids(["sweater", "sweater-hem", "scarf-ring", "scarf-tail"]),
              "head": ids(["head", "beanie", "beanie-cuff"]), "hair": ids(["hair"])}
    palms = rig.palms(char)
    ev = lambda clip, n: event(usage, clip, n)["time"]
    plan = {"roast": (np.arange(0, 3.0, 0.1), "marshmallow-stick", "r"),
            "release": (np.unique(np.concatenate([np.arange(ev("release", "hold"), ev("release", "free"), 0.05), [ev("release", "free")]])), "wish-lantern", "lr"),
            "roll": (np.arange(0, 1.2, 1 / 30), "snowball-large", "lr"), "throw": (np.arange(0, ev("throw", "release") + 1e-6, 0.03), "snowball-large", "r"),
            "push": (np.linspace(ev("push", "touch"), ev("push", "full"), 6), "snowman-nose", "r")}
    out = {}
    for clip, (times, node, sides) in plan.items():
        view = check.View(g, char, times, clip)
        rows = []
        for i, t in enumerate(times):
            m = to_blender(dict(place(usage, clip, float(t), hand_matrix(view, i)))[node])
            v, tri = shapes[node]
            w = v @ m[:3, :3].T + m[:3, 3]
            s = mesh_check.Surface(tri, np.arange(len(v)))
            s.pose(w)
            tree = BVHTree.FromPolygons(w.tolist(), tri.tolist())
            skin = g.skin(view.S[i:i + 1])[0]
            row = {"time": round(float(t), 3)}
            for sd in sides:
                p = view.carry("hand-" + sd, palms[sd]["surface"])[i]
                row["palm-" + sd] = float(tree.find_nearest(Vector(p))[3])
                d = np.array([tree.find_nearest(Vector(q))[3] for q in skin[groups["mitten-" + sd]]])
                row["gap-" + sd] = float(d.min())                      # nearest point of the mitten
            for k, sel in groups.items():
                if len(sel):
                    row[k] = float(s.inside(skin[sel]).max())
            rows.append(row)
        keys = [k for k in rows[0] if k != "time"]
        out[clip] = {"prop": node, "worst": {k: [round(max(r[k] for r in rows), 4), max(rows, key=lambda r: r[k])["time"]] for k in keys},
                     "at-events": [{k: round(v, 4) for k, v in r.items()} for r in (rows[0], rows[-1])] if clip in ("release", "push") else []}
    return out


def main():
    p = argparse.ArgumentParser()
    for n in ("char", "glb", "model", "props", "stats", "out"):
        p.add_argument("--" + n, required=True)
    p.add_argument("--root", default=os.getcwd())
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    at = lambda q: os.path.join(os.path.abspath(a.root), q)
    with open(at(a.stats)) as f:
        usage = json.load(f)["character-" + a.char]["usage"]
    rep = measure(a.char, at(a.glb), at(a.model), at(a.props), usage)
    os.makedirs(at(a.out), exist_ok=True)
    with open(os.path.join(at(a.out), "props-check-%s.json" % a.char), "w") as f:
        json.dump(rep, f, indent=1)
    for clip, r in rep.items():
        print("PROPS", a.char, clip, r["prop"], "  ".join("%s %.1fmm@%.2f" % (k, v[0] * 1000, v[1]) for k, v in r["worst"].items()))
        for e in r["at-events"]:
            print("     ", e)


if __name__ == "__main__":
    main()
