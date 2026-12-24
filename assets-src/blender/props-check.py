"""Imports activity-props.glb into an empty scene, measures it and records the result in stats-characters.json.

    $BLENDER_EXE -b --factory-startup -P props-check.py -- [--root DIR]

Only the key "activity-props" of the file is written. Coordinates are three.js coordinates (x, z, -y).
Exits with an error when a limit is broken.
"""
import importlib
import json
import os
import struct
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
pc = importlib.import_module("props-common")
asm = importlib.import_module("props-assembly")

LIMIT = {"snowball-large": 900, "snowman-hat": 500, "snowman-scarf": 700, "snowman-nose": 120, "snowman-coal": 60,
         "snowman-arm": 250, "wish-lantern": 500, "marshmallow-stick": 120, "marshmallow": 200}
MATERIAL = {"snowball-large": "snowball-snow", "wish-lantern": "lantern-paper", "marshmallow": "marshmallow"}
TOLERANCE = 0.02


def measures(n, P, tri):
    """Named sizes of a node: name -> (measured, wanted). P: vertices in Blender axes."""
    lo, hi = P.min(0), P.max(0)
    d = hi - lo
    r = np.hypot(P[:, 0], P[:, 1])
    if n == "snowball-large":
        return {"diameter-x": (d[0], 1.0), "diameter-y": (d[1], 1.0), "diameter-z": (d[2], 1.0)}
    if n == "snowman-hat":
        return {"brim-x": (d[0], 0.5), "brim-y": (d[1], 0.5)}
    if n == "snowman-scarf":
        # free opening: distance from the axis to the nearest triangle edge of the ring
        a, b = P[tri[:, [0, 1, 2]].ravel(), :2], P[tri[:, [1, 2, 0]].ravel(), :2]
        t = np.clip(-(a * (b - a)).sum(1) / np.maximum(((b - a) ** 2).sum(1), 1e-12), 0, 1)
        return {"inner-diameter": (2 * np.linalg.norm(a + (b - a) * t[:, None], axis=1).min(), 0.42)}
    if n == "snowman-nose":
        return {"length": (d[1], 0.22)}
    if n == "snowman-coal":
        return {"diameter": (max(d[0], d[1]), 0.06)}
    if n == "snowman-arm":
        return {"length": (hi[0], 0.7)}
    if n == "wish-lantern":
        return {"height": (d[2], 0.75), "rim-diameter": (2 * r[P[:, 2] < 0.004].max(), 0.42), "largest-diameter": (max(d[0], d[1]), 0.46)}
    if n == "marshmallow-stick":
        return {"length": (d[2], 0.9)}
    return {"diameter-x": (d[0], 0.07), "diameter-y": (d[1], 0.07)}


def origin(n, P):
    """Checks that the origin and the direction are where the brief wants them."""
    lo, hi = P.min(0), P.max(0)
    mid = (lo + hi) / 2
    near = lambda *v: all(abs(x) < 0.002 for x in v)
    if n == "snowball-large":
        return "centre", near(*mid)
    if n == "snowman-hat":
        return "centre of the brim, lowest point of the brim", near(mid[0], mid[1], lo[2])
    if n == "snowman-scarf":
        ring = P[P[:, 1] > 0.05]                              # the rear half has no knot and no tail
        return "centre of the opening, underside of the ring", abs(ring[:, 2].min()) < 0.02 and lo[2] < -0.3 and P[P[:, 2].argmin(), 1] < -0.3
    if n == "snowman-nose":
        big = P[P[:, 1] > -0.004]
        return "middle of the thick end, point towards -Y", near(hi[1], big[:, 0].mean(), big[:, 2].mean()) and P[P[:, 1].argmin(), 1] < -0.21
    if n == "snowman-coal":
        return "centre of the flat side, outwards +Z", near(mid[0], mid[1], lo[2])
    if n == "snowman-arm":
        end = P[P[:, 0] < 0.004]
        return "middle of the cut end, along +X, twigs upwards", near(end[:, 1].mean(), end[:, 2].mean()) and hi[2] > 0.2 and lo[2] > -0.03
    if n == "marshmallow-stick":
        tip, end = P[P[:, 2].argmax()], P[P[:, 2] < 0.002]
        return "middle of the handle end, point towards +Z", near(tip[0], tip[1], end[:, 0].mean(), end[:, 1].mean(), lo[2])
    return "centre of the base, upwards +Z", near(mid[0], mid[1], lo[2])


def read_json(path):
    with open(path, "rb") as f:
        f.read(12)
        size, _ = struct.unpack("<II", f.read(8))
        return json.loads(f.read(size))


def main():
    P = pc.paths(pc.args({"root": ""})["root"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=P["glb"])
    bpy.context.view_layer.update()
    r4 = lambda v: round(float(v) + 0.0, 4)
    bad, nodes = [], {}

    def need(ok, text):
        if not ok:
            bad.append(text)
    objs = {o.name: o for o in bpy.data.objects}
    need(sorted(objs) == sorted(pc.NODES), "nodes: %s" % sorted(objs))
    for n in pc.NODES:
        o, me = objs[n], objs[n].data
        need(o.parent is None and o.matrix_world.is_identity, n + ": transform is not applied")
        V = np.array([v.co for v in me.vertices])
        me.calc_loop_triangles()
        tri = np.array([t.vertices[:] for t in me.loop_triangles])
        lo, hi = V.min(0), V.max(0)
        sizes = measures(n, V, tri)
        for k, (got, want) in sizes.items():
            need(abs(got / want - 1) <= TOLERANCE, "%s: %s is %.4f instead of %.4f" % (n, k, got, want))
        where, ok = origin(n, V)
        need(ok, n + ": origin or direction")
        need(len(tri) <= LIMIT[n], "%s: %d triangles" % (n, len(tri)))
        mats = [m.name for m in me.materials]
        need(mats == [MATERIAL.get(n, "props-atlas")], "%s: materials %s" % (n, mats))
        need(len(me.uv_layers) == 1, n + ": uv layers")
        nodes[n] = {"triangles": len(tri), "limit": LIMIT[n], "vertices": len(V), "material": mats[0],
                    "size": {k: r4(v[0]) for k, v in sizes.items()}, "origin": where,
                    "min": [r4(lo[0]), r4(lo[2]), r4(-hi[1])], "max": [r4(hi[0]), r4(hi[2]), r4(-lo[1])]}
        print("%-18s %4d / %3d  %-14s %s  origin %s" % (n, len(tri), LIMIT[n], mats[0], nodes[n]["size"], "ok" if ok else "WRONG"), flush=True)

    # the file itself
    j = read_json(P["glb"])
    image = lambda t: j["textures"][t["index"]]["source"]
    for q in j["nodes"]:
        need(not {"translation", "rotation", "scale", "matrix"} & set(q), q["name"] + ": node transform")
    materials = {}
    for m in j["materials"]:
        p = m["pbrMetallicRoughness"]
        need(image(m["occlusionTexture"]) == image(p["metallicRoughnessTexture"]), m["name"] + ": occlusion is not in the ORM image")
        need("normalTexture" in m and "baseColorTexture" in p, m["name"] + ": maps")
        need(("emissiveTexture" in m) == (m["name"] == "lantern-paper"), m["name"] + ": emissive")
        materials[m["name"]] = {"double-sided": m.get("doubleSided", False), "alpha": m.get("alphaMode", "OPAQUE"),
                                "textures": sorted(k for k in list(m) + list(p) if k.endswith("Texture"))}
    need(len(materials) <= 4, "%d materials" % len(materials))
    images = {i.name: list(i.size) for i in bpy.data.images if i.source == "FILE"}
    need(all(v == [pc.SIZE, pc.SIZE] for v in images.values()), "image sizes %s" % images)
    need(len(images) == len(j["images"]) == 13, "%d images" % len(images))
    print("materials", sorted(materials), "images", len(images), images and sorted(set(map(tuple, images.values()))), flush=True)

    total = sum(q["triangles"] for q in nodes.values())
    result = {"file": os.path.basename(P["glb"]), "bytes": os.path.getsize(P["glb"]), "triangles": total, "nodes": nodes, "materials": materials,
              "textures": {k: images[k] for k in sorted(images)},
              "assembly": {"snowman": [asm.to_three(i) for i in asm.snowman(objs)], "roast": [asm.to_three(i) for i in asm.roast(objs)]}}
    for text in bad:
        print("PROBLEM", text, flush=True)
    if bad:
        sys.exit(1)
    data = {}                                                 # shared with the characters: read just before writing
    if os.path.exists(P["stats"]):
        with open(P["stats"]) as f:
            data = json.load(f)
    data["activity-props"] = result
    tmp = P["stats"] + ".props-%d" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, P["stats"])
    print("CHECK passed:", total, "triangles ->", P["stats"], flush=True)


if __name__ == "__main__":
    main()
