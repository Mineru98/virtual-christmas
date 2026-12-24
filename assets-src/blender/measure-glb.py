"""Import GLB files into an empty scene and record what is really in them (export/stats.json).

blender -b --factory-startup -P measure-glb.py -- [--root DIR] [--files tree.glb village.glb forest.glb]
Entries of files that are not measured in this run are kept.
"""
import argparse
import json
import os
import struct
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import lightmapuv

LIMITS = {
    "tree.glb": {"tree-foliage": 45000, "tree-foliage-lod1": 14000, "tree-trunk": 1500, "tree-planter": 1500},
    "village.glb": {"backdrop-mountains": 1000},
    "forest.glb": {"forest-tree-a": 450, "forest-tree-b": 450},
}
# sums over all nodes whose name starts with the key; "" is the whole file
SUMS = {"village.glb": {"": 75000, "static-terrain-": 14000}}
MATERIALS = {"village.glb": 10}
TEXTURE_SIDE = {"village.glb": 1024, "forest.glb": 1024}
ATLASES = {"village.glb": {"terrain": ("static-terrain-", "rink-ice"), "buildings": ("static-buildings-",)}}


def texture_size(blob, view):
    raw = blob[view.get("byteOffset", 0):view.get("byteOffset", 0) + view["byteLength"]]
    return list(struct.unpack(">II", raw[16:24])) if raw[:4] == b"\x89PNG" else None


def measure(path):
    common.reset_scene()
    bpy.ops.import_scene.gltf(filepath=path)
    doc, blob = common.read_glb(path)
    limits = LIMITS.get(os.path.basename(path), {})
    nodes = {n["name"]: n for n in doc["nodes"]}
    out = {"bytes": os.path.getsize(path), "nodes": {}}
    for ob in sorted(bpy.context.scene.objects, key=lambda o: o.name):
        if ob.type != "MESH":
            out["nodes"][ob.name] = {"type": ob.type.lower(), "location_blender": [round(v, 4) for v in ob.matrix_world.translation]}
            continue
        me = ob.data
        co = np.array([ob.matrix_world @ v.co for v in me.vertices])
        prims = doc["meshes"][nodes[ob.name]["mesh"]]["primitives"]
        tris = sum(len(p.vertices) - 2 for p in me.polygons)
        e = {
            "type": "mesh",
            "triangles": tris,
            "triangle_limit": limits.get(ob.name),
            "within_limit": tris <= limits[ob.name] if ob.name in limits else None,
            "vertices": sum(doc["accessors"][p["attributes"]["POSITION"]]["count"] for p in prims),
            "materials": [doc["materials"][p["material"]]["name"] for p in prims],
            "bounds_blender": {"min": [round(float(v), 4) for v in co.min(0)], "max": [round(float(v), 4) for v in co.max(0)]},
            "max_radius_xy": round(float(np.hypot(co[:, 0], co[:, 1]).max()), 4),
            "attributes": sorted(prims[0]["attributes"]),
            "has_texcoord_1": all("TEXCOORD_1" in p["attributes"] for p in prims),
            "color_0": None,
        }
        if "COLOR_0" in prims[0]["attributes"]:
            i = prims[0]["attributes"]["COLOR_0"]
            c = common.read_accessor(doc, blob, i)
            acc = doc["accessors"][i]
            e["color_0"] = {"type": acc["type"], "component_type": acc["componentType"], "normalized": acc.get("normalized", False),
                            "min": [round(float(v), 4) for v in c.min(0)], "max": [round(float(v), 4) for v in c.max(0)],
                            "mean": [round(float(v), 4) for v in c.mean(0)]}
        out["nodes"][ob.name] = e
    out["total_triangles"] = sum(n.get("triangles", 0) for n in out["nodes"].values())
    out["materials"] = [{"name": m["name"], "alpha_mode": m.get("alphaMode", "OPAQUE"),
                         "alpha_cutoff": m.get("alphaCutoff", 0.5) if m.get("alphaMode") == "MASK" else None,
                         "double_sided": m.get("doubleSided", False)} for m in doc.get("materials", [])]
    out["textures"] = [{"name": im.get("name"), "mime": im["mimeType"], "size": texture_size(blob, doc["bufferViews"][im["bufferView"]]),
                        "bytes": doc["bufferViews"][im["bufferView"]]["byteLength"]} for im in doc.get("images", [])]
    name = os.path.basename(path)
    if name in SUMS:
        out["sums"] = {}
        for key, limit in SUMS[name].items():
            n = sum(e.get("triangles", 0) for k, e in out["nodes"].items() if k.startswith(key))
            out["sums"][key + "*"] = {"triangles": n, "triangle_limit": limit, "within_limit": n <= limit}
    if name in MATERIALS:
        out["material_limit"] = {"count": len(out["materials"]), "limit": MATERIALS[name], "within_limit": len(out["materials"]) <= MATERIALS[name]}
    if name in TEXTURE_SIDE:
        side = max(max(t["size"]) for t in out["textures"])
        out["texture_limit"] = {"largest_side": side, "limit": TEXTURE_SIDE[name], "within_limit": side <= TEXTURE_SIDE[name]}
        raw = [blob[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]] for v in (doc["bufferViews"][im["bufferView"]] for im in doc["images"])]
        out["duplicate_textures"] = len(raw) - len(set(raw))
    if name in ATLASES:
        out["lightmap_uv"] = {}
        for atlas, keys in ATLASES[name].items():
            soup = np.concatenate([lightmap_triangles(doc, blob, n) for k, n in nodes.items() if k.startswith(keys)])
            out["lightmap_uv"][atlas] = {"raster": lightmapuv.SIZE, **lightmapuv.measure(soup)}
    return out


def lightmap_triangles(doc, blob, node):
    """TEXCOORD_1 of a node as triangles, V pointing up as in Blender."""
    out = []
    for p in doc["meshes"][node["mesh"]]["primitives"]:
        uv = common.read_accessor(doc, blob, p["attributes"]["TEXCOORD_1"]).astype(float) * [1, -1] + [0, 1]
        out.append(uv[common.read_accessor(doc, blob, p["indices"]).reshape(-1, 3).astype(int)])
    return np.concatenate(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--files", nargs="+", default=["tree.glb"])
    args = ap.parse_args(common.script_args())
    ex = common.paths(args.root)["export"]
    target = os.path.join(ex, "stats.json")
    stats = {"files": {}}
    if os.path.exists(target):
        with open(target, encoding="utf-8") as f:
            stats = json.load(f)
    for name in args.files:
        stats["files"][name] = measure(os.path.join(ex, name))
    stats["blender"] = bpy.app.version_string
    common.write_json(target, stats)
    print(json.dumps(stats))
