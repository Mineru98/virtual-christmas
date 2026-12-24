"""Measures an exported character GLB and records it with the values the web needs.

    BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
    $BLENDER -b --factory-startup -P character-measure.py -- --char a
    $BLENDER -b --factory-startup -P character-measure.py -- --char a --glb PATH --out PATH [--root DIR]

--glb   default assets-src/export/character-<char>.glb      --out   default assets-src/export/stats-characters.json
Relative paths start at --root (default: the repository root).

The GLB is imported into an empty scene and measured there. `usage` is computed from character-clips.py and from
the clips inside the GLB; its coordinates are those of three.js, relative to the character: (x, y up, z forwards).
Only the key character-<char> of the JSON is replaced. Exits with 1 when a limit is broken.
"""
import argparse
import importlib
import json
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
rig = importlib.import_module("character-rig")
motion = importlib.import_module("character-motion")
clips = importlib.import_module("character-clips")
check = importlib.import_module("character-check-motion")

FPS = 30
LIMITS = {"height": 0.002, "triangles": 10000, "bones": 40, "influences-per-vertex": 4, "materials": 1, "texture-size": [1024, 1024],
          "textures": 3, "clip-length": 0.001}
MORPHS = ["blink", "smile"]


def num(x, digits=4):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [num(v, digits) for v in x]
    return round(float(x), digits) + 0.0


def three(p):
    """Blender (x, y, z) -> three.js (x, z, -y)."""
    p = np.asarray(p, float)
    return num(np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1))


# ---------------------------------------------------------------- measured in Blender

def measure(path, char):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps, bpy.context.scene.render.fps_base = FPS, 1.0
    bpy.ops.import_scene.gltf(filepath=path, disable_bone_shape=True)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    arm, body = arms[0], meshes[0]
    arm.data.pose_position = "REST"
    bpy.context.view_layer.update()
    ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    co = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    m = np.array(ev.matrix_world)
    co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    lo, hi = co.min(0), co.max(0)
    data = body.data
    data.calc_loop_triangles()
    used = [[g.weight for g in v.groups if g.weight > 1e-6] for v in data.vertices]
    mats = [s.material for s in body.material_slots]
    images = sorted((i for i in bpy.data.images if i.size[0] and i.type == "IMAGE"), key=lambda i: i.name)
    raw = check.Glb(path).j
    lengths = {}
    for a in bpy.data.actions:
        name = next(n for n in sorted(clips.CLIPS, key=len, reverse=True) if a.name == n or a.name.startswith(n + "_"))
        lengths[name] = {"seconds": num(a.frame_range[1] / FPS), "start": num(a.frame_range[0] / FPS), "loop": clips.CLIPS[name][1]}
    out = {
        "file": os.path.basename(path), "bytes": os.path.getsize(path),
        "root-node": raw["nodes"][raw["scenes"][0]["nodes"][0]]["name"], "mesh-nodes": sorted(o.name for o in meshes),
        "other-objects": sorted(o.name for o in bpy.data.objects if o not in arms + meshes),
        "height": num(hi[2] - lo[2]), "bounds-three": {"min": num([lo[0], lo[2], -hi[1]]), "max": num([hi[0], hi[2], -lo[1]])},
        "triangles": len(data.loop_triangles), "vertices": raw["accessors"][raw["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["count"],
        "bones": len(arm.data.bones), "influences-per-vertex": max(len(u) for u in used),
        "weight-sum": num([min(sum(u) for u in used), max(sum(u) for u in used)]),
        "materials": [{"name": x.name, "alpha-mode": r.get("alphaMode", "OPAQUE"), "double-sided": r.get("doubleSided", False)}
                      for x, r in zip(mats, raw["materials"])],
        "textures": [{"name": i.name, "size": list(i.size)} for i in images],
        "morph-targets": [k.name for k in data.shape_keys.key_blocks[1:]] if data.shape_keys else [],
        "clips": {n: lengths[n] for n in clips.CLIPS if n in lengths},
    }
    ev.to_mesh_clear()
    want = rig.HEIGHT[char]
    out["limits"] = {
        "height": {"value": out["height"], "target": want, "tolerance": LIMITS["height"], "ok": abs(out["height"] - want) <= LIMITS["height"]},
        "materials": {"value": len(mats), "limit": LIMITS["materials"], "ok": len(mats) == LIMITS["materials"]},
        "textures": {"value": len(images), "limit": LIMITS["textures"], "size": LIMITS["texture-size"],
                     "ok": len(images) == LIMITS["textures"] and all(t["size"] == LIMITS["texture-size"] for t in out["textures"])},
        "morph-targets": {"value": out["morph-targets"], "target": MORPHS, "ok": sorted(out["morph-targets"]) == MORPHS},
        "clips": {"value": len(lengths), "target": len(clips.CLIPS),
                  "ok": set(lengths) == set(clips.CLIPS) and all(abs(v["seconds"] - clips.CLIPS[n][0]) <= LIMITS["clip-length"] and v["start"] == 0
                                                                 for n, v in lengths.items())},
        "nodes": {"ok": out["root-node"] == "character-" + char and out["mesh-nodes"] == ["character-%s-body" % char] and not out["other-objects"]},
    }
    for k in ("triangles", "bones", "influences-per-vertex"):
        out["limits"][k] = {"value": out[k], "limit": LIMITS[k], "ok": out[k] <= LIMITS[k]}
    out["within-limits"] = all(v["ok"] for v in out["limits"].values())
    return out


# ---------------------------------------------------------------- values for the web

def quaternion_from_y(d):
    """three.js quaternion (x, y, z, w) that turns +Y to d."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    q = np.array([d[2], 0.0, -d[0], 1.0 + d[1]])
    return num(q / np.linalg.norm(q), 5)


def usage(path, char):
    g = check.Glb(path)
    palms = rig.palms(char)
    view = lambda name, t, *more: check.View(g, char, np.atleast_1d(np.asarray(t, float)), name, *more)

    def hands(name, t, sides="lr", key="surface"):
        v = view(name, [t])
        return {"hand-" + s: three(v.palm(s, key)[0]) for s in sides}
    out = {"coordinates": "three.js, metres, relative to the character: x to its left, y up, z forwards. Hand positions are the middle of the palm surface.",
           "clips": {}}
    for n, (sec, loop) in clips.CLIPS.items():
        out["clips"][n] = {"seconds": sec, "loop": loop}
    c = out["clips"]
    for n, speed in (("walk", clips.WALK_SPEED), ("run", clips.RUN_SPEED), ("roll", clips.ROLL_SPEED)):
        c[n]["speed"] = speed
        c[n]["distance-per-loop"] = num(speed * clips.CLIPS[n][0])

    # throw
    ev = check.check_events(g, char)["clips"]["throw"]
    c["throw"]["events"] = [{"name": "release", "time": clips.THROW_RELEASE, "hand-r": three(ev["hand-at-release"]),
                             "hand-r-velocity": three(ev["velocity-at-release"]), "hand-r-speed": num(ev["speed-at-release"])}]
    c["reach"]["events"] = [dict({"name": "touch", "time": clips.REACH_AT}, **hands("reach", clips.REACH_AT, "r"))]
    c["pull"]["events"] = [dict({"name": n, "time": t}, **hands("pull", t)) for n, (t, _) in zip(("grab", "lowest"), clips.PULL_KEYS)]
    c["pull"]["rope"] = {"x": 0.0, "z": num(-clips.ROPE_Y), "grab-height": clips.PULL_KEYS[0][1], "lowest-height": clips.PULL_KEYS[1][1],
                         "travel": num(clips.PULL_KEYS[0][1] - clips.PULL_KEYS[1][1])}
    c["push"]["events"] = [dict({"name": n, "time": t}, **hands("push", t, "r")) for n, (t, _) in zip(("touch", "full"), clips.PUSH_KEYS)]
    c["cheer"]["events"] = [{"name": n, "time": t} for n, t in clips.CHEER.items()]

    # lantern
    rim = lambda t: float(clips.lantern_path(np.array([t]))[0])
    h = 1e-3
    lift = (rim(clips.LANTERN_FREE) - rim(clips.LANTERN_FREE - h)) / h
    c["release"]["events"] = [dict({"name": n, "time": t, "lantern-rim-centre": three([0, clips.LANTERN_Y, rim(t)])}, **hands("release", t))
                              for n, t in (("hold", clips.LANTERN_HOLD), ("free", clips.LANTERN_FREE))]
    c["release"]["events"][1]["lantern-velocity"] = num([0, lift, 0], 2)
    steps = np.linspace(clips.LANTERN_HOLD, clips.LANTERN_FREE, 14)
    c["release"]["lantern"] = {"point": "centre of the lower rim", "radius": clips.LANTERN_RADIUS, "height": clips.LANTERN_HEIGHT,
                               "x": 0.0, "z": num(-clips.LANTERN_Y), "rim-height-while-held": [[num(t), num(rim(t))] for t in steps]}

    # snowball
    c["roll"]["ball"] = {"centre": three(clips.BALL_CENTER), "radius": clips.BALL_RADIUS, "turn-per-second": num(clips.ROLL_SPEED / clips.BALL_RADIUS),
                         "turn-axis": [1.0, 0.0, 0.0]}

    # seat
    for n in ("sit", "roast"):
        v = view(n, check.times_of(n))
        soles = np.stack([p[:, 2] for p in v.soles().values()])
        hips = v.pos("hips").mean(0)
        c[n]["seat"] = {"height": clips.SEAT, "pelvis-forward": clips.SIT_FORWARD[char], "bench-centre": three([0, clips.BENCH["y"], clips.BENCH["z"]]),
                        "bench-half-depth": clips.BENCH["r"], "hips-mean": three(hips), "sole-height": num([soles.min(), soles.max()])}

    # props carried by the right hand: transform inside the node hand-r
    k = g.index["hand-r"]
    to_node = g.ibm[k]
    point = lambda p: (to_node @ np.append(np.array([p[0], p[2], -p[1]], float), 1))[:3]
    turn = lambda d: to_node[:3, :3] @ np.array([d[0], d[2], -d[1]], float)
    handle, along = clips.stick(char)
    v = view("roast", check.times_of("roast"))
    tip = v.carry("hand-r", handle + along * clips.STICK_LENGTH)
    p = palms["r"]
    normal = turn(p["normal"])
    normal = normal / np.linalg.norm(normal)
    out["attach"] = {
        "node": "hand-r",
        "marshmallow-stick": {"position": num(point(handle)), "quaternion": quaternion_from_y(turn(along)), "origin": "handle end", "axis": "+Y",
                              "length": clips.STICK_LENGTH, "tip-height-in-roast": num([tip[:, 2].min(), tip[:, 2].max()]),
                              "tip-mean-in-roast": three(tip.mean(0))},
        "snowball": {"palm": num(point(p["surface"])), "normal": num(normal), "quaternion": [0.0, 0.0, 0.0, 1.0],
                     "position": "palm + normal * radius of the ball"},
    }

    # two characters
    tips = {}
    for n, s in (("heart-left", "l"), ("heart-right", "r")):
        t = view(n, check.times_of(n)).carry("hand-" + s, palms[s]["tip"])
        tips[n] = {"hand": "hand-" + s, "finger-tip": three(t.mean(0)), "drift": num(np.linalg.norm(t - t.mean(0), axis=1).max(), 5)}
    d = clips.HEART_SPACING
    out["heart"] = {"spacing": d, "tip-height": tips["heart-left"]["finger-tip"][1], "heart-left": dict(tips["heart-left"], offset=num([-d / 2, 0, 0])),
                    "heart-right": dict(tips["heart-right"], offset=num([d / 2, 0, 0])),
                    "note": "offset: place in the pair, seen from the front with both looking along +z"}
    hold = {}
    for n, s in (("hold-left", "l"), ("hold-right", "r")):
        v = view("idle", [0.0], n)
        hold[n] = {"hand": "hand-" + s, "palm": three(v.palm(s)[0]), "finger-tip": three(v.carry("hand-" + s, palms[s]["tip"])[0]),
                   "bones": sorted(g.nodes[i]["name"] for i in g.track(n))}
    out["hold"] = dict({"spacing": num(2 * clips.HOLD[0]), "palm-height": hold["hold-left"]["palm"][1],
                        "tip-height": hold["hold-left"]["finger-tip"][1]}, **hold)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--char", choices=rig.CHARACTERS, required=True)
    p.add_argument("--glb")
    p.add_argument("--out", default="assets-src/export/stats-characters.json")
    p.add_argument("--root", default=os.path.dirname(os.path.dirname(HERE)))
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    root = os.path.abspath(a.root)
    path = os.path.join(root, a.glb or "assets-src/export/character-%s.glb" % a.char)
    out = os.path.join(root, a.out)
    entry = measure(path, a.char)
    entry["usage"] = usage(path, a.char)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    stats = {}
    if os.path.exists(out):                                        # other sessions write their own keys
        with open(out) as f:
            stats = json.load(f)
    stats["character-" + a.char] = entry
    tmp = out + ".tmp-%d" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(stats, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, out)
    print("MEASURE", json.dumps({k: v for k, v in entry.items() if k not in ("usage", "clips", "limits")}))
    print("LIMITS", {k: v["ok"] for k, v in entry["limits"].items()}, "all", entry["within-limits"])
    if not entry["within-limits"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
