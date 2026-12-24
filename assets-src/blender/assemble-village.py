"""Join the buildings and the ground, lay out the lightmap UVs and export the village.

blender -b --factory-startup -P assemble-village.py -- [--root DIR]
Reads   blender/village-buildings.blend, village-ground.blend, colliders-buildings.json, colliders-ground.json
Writes  blender/village.blend, export/village.glb, export/colliders.json
"""
import argparse
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import groundkit as gk
import lightmapuv
import materials

LIGHTMAP = "lightmap"          # name of the second UV layer, exported as TEXCOORD_1
SOURCES = ("village-buildings.blend", "village-ground.blend")


def base(name):
    return name.split(".")[0]


def load(folder):
    """Append everything, then rebuild the shared materials once so that no texture exists twice."""
    for name in SOURCES:
        with bpy.data.libraries.load(os.path.join(folder, name)) as (src, dst):
            dst.objects = list(src.objects)
    obs = list(bpy.data.objects)
    wanted = {ob: [base(m.name) for m in ob.data.materials] for ob in obs if ob.type == "MESH"}
    for ob in wanted:
        ob.data.materials.clear()
    for m in list(bpy.data.materials):
        bpy.data.materials.remove(m)
    for im in list(bpy.data.images):
        bpy.data.images.remove(im)
    for ob, names in wanted.items():
        materials.ensure_col(ob)
        for n in names:
            ob.data.materials.append(materials.get(n))
    return obs


class Mesh:
    """Plain arrays of one mesh in world space."""

    def __init__(self, ob):
        me = ob.data
        m = np.array(ob.matrix_world)
        if not np.allclose(m, np.eye(4), atol=1e-6):
            raise RuntimeError(f"{ob.name}: static meshes must have applied transforms")
        self.name, self.material = ob.name, me.materials[0].name
        self.v = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", self.v)
        self.v = self.v.reshape(-1, 3)
        self.f = [list(p.vertices) for p in me.polygons]
        self.smooth = np.empty(len(self.f), bool)
        me.polygons.foreach_get("use_smooth", self.smooth)
        self.uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers["uv0"].uv.foreach_get("vector", self.uv)
        col = me.color_attributes[materials.COL]
        if col.domain != "CORNER":
            raise RuntimeError(f"{ob.name}: col must be stored per corner")
        self.col = np.empty(len(me.loops) * 4, np.float32)
        col.data.foreach_get("color", self.col)
        self.density = np.empty(len(self.f), np.float32)
        me.attributes["lm-density"].data.foreach_get("value", self.density)
        me.calc_loop_triangles()          # the exporter cuts polygons the same way
        self.split = [[] for _ in self.f]
        for t in me.loop_triangles:
            first = me.polygons[t.polygon_index].loop_start
            self.split[t.polygon_index].append([k - first for k in t.loops])
        self.sharp = set()
        if "sharp_edge" in me.attributes:
            flag = np.empty(len(me.edges), bool)
            me.attributes["sharp_edge"].data.foreach_get("value", flag)
            self.sharp = {tuple(sorted(me.edges[i].vertices)) for i in np.nonzero(flag)[0]}
        nor = np.empty(len(me.loops) * 3, np.float32)
        me.corner_normals.foreach_get("vector", nor)
        self.normals = nor.reshape(-1, 3)


def build(name, parts, uv1, part, collection):
    """One object out of several meshes of the same material. Vertices are never welded."""
    F, sharp, n = [], set(), 0
    for p in parts:
        F += [[k + n for k in f] for f in p.f]
        sharp |= {(a + n, b + n) for a, b in p.sharp}
        n += len(p.v)
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.concatenate([p.v for p in parts]).tolist(), [], F)
    me.uv_layers.new(name="uv0").uv.foreach_set("vector", np.concatenate([p.uv for p in parts]))
    me.uv_layers.new(name=LIGHTMAP).uv.foreach_set("vector", np.asarray(uv1, np.float32).ravel())
    me.uv_layers.active_index = 0
    me.uv_layers["uv0"].active_render = True
    col = me.color_attributes.new(materials.COL, "FLOAT_COLOR", "CORNER")
    col.data.foreach_set("color", np.concatenate([p.col for p in parts]))
    me.color_attributes.active_color = me.color_attributes[materials.COL]
    me.color_attributes.render_color_index = me.color_attributes.find(materials.COL)
    me.polygons.foreach_set("use_smooth", np.concatenate([p.smooth for p in parts]))
    if sharp:
        edge = np.empty(len(me.edges) * 2, np.int32)
        me.edges.foreach_get("vertices", edge)
        flag = np.array([tuple(e) in sharp for e in np.sort(edge.reshape(-1, 2), 1).tolist()])
        if flag.sum() != len(sharp):
            raise RuntimeError(f"{name}: sharp edges were lost")
        me.attributes.new("sharp_edge", "BOOLEAN", "EDGE").data.foreach_set("value", flag)
    me.update()
    if me.validate(verbose=True):
        raise RuntimeError(f"{name}: invalid geometry")
    nor = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get("vector", nor)
    turned = np.linalg.norm(nor.reshape(-1, 3) - np.concatenate([p.normals for p in parts]), axis=1).max()
    if turned > 2e-3:
        raise RuntimeError(f"{name}: shading changed by {turned:.4f}")
    ob = bpy.data.objects.new(name, me)
    ob["part"] = part
    materials.assign(ob, parts[0].material)
    collection.objects.link(ob)
    return ob


def corners(uv, faces):
    return np.concatenate([uv[f] for f in faces])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    args = ap.parse_args(common.script_args())
    out = common.paths(args.root)
    sc = common.reset_scene()
    obs = load(out["blender"])
    cols = {}
    for n in ("village-static", "village-nodes", "village-empties", "bake-lights"):
        cols[n] = bpy.data.collections.new(n)
        sc.collection.children.link(cols[n])
    static, nodes = {"terrain": [], "buildings": []}, []
    for ob in sorted(obs, key=lambda o: o.name):
        if ob.type == "LIGHT":
            cols["bake-lights"].objects.link(ob)
        elif ob.type == "EMPTY":
            cols["village-empties"].objects.link(ob)
            nodes.append(ob)
        elif ob.name == "rink-ice" or "part" not in ob:
            cols["village-nodes"].objects.link(ob)
            nodes.append(ob)
        else:
            static[ob["part"]].append(ob)
    bpy.context.view_layer.update()

    # terrain atlas: snow, paving and ice seen from above
    ground = {ob.data.materials[0].name: Mesh(ob) for ob in static["terrain"]}
    if sorted(ground) != ["cobble", "snow"] or len(static["terrain"]) != 2:
        raise RuntimeError("the terrain must be one mesh of snow and one of cobble")
    rink = bpy.data.objects["rink-ice"]
    ice = Mesh(rink)
    flat = [(m.v, np.array(m.f)) for m in (ground["snow"], ground["cobble"], ice)]
    uv_snow, uv_cobble, uv_ice, info = lightmapuv.terrain(*flat, gk.RINK_C)
    print("terrain atlas", json.dumps(info))
    done = [build("static-terrain-snow", [ground["snow"]], corners(uv_snow, ground["snow"].f), "terrain", cols["village-static"]),
            build("static-terrain-cobble", [ground["cobble"]], corners(uv_cobble, ground["cobble"].f), "terrain", cols["village-static"])]
    rink.data.uv_layers.new(name=LIGHTMAP).uv.foreach_set("vector", corners(uv_ice, ice.f).astype(np.float32).ravel())
    rink.data.uv_layers.active_index = 0
    rink.data.uv_layers["uv0"].active_render = True

    # buildings atlas: everything else that never moves
    parts = [Mesh(ob) for ob in static["buildings"]]
    parts.sort(key=lambda p: (materials.NAMES.index(p.material), p.name))
    V, F, n = np.concatenate([p.v for p in parts]), [], 0
    for p in parts:
        F += [[k + n for k in f] for f in p.f]
        n += len(p.v)
    uv, _, info = lightmapuv.buildings(V, F, np.concatenate([p.density for p in parts]), [t for p in parts for t in p.split])
    print("buildings atlas", json.dumps(info))
    at = 0
    for name in dict.fromkeys(p.material for p in parts):
        group = [p for p in parts if p.material == name]
        k = sum(len(p.uv) // 2 for p in group)
        done.append(build(f"static-buildings-{name}", group, uv[at:at + k], "buildings", cols["village-static"]))
        at += k
    for ob in static["terrain"] + static["buildings"]:
        bpy.data.objects.remove(ob)
    bpy.data.orphans_purge(do_recursive=True)

    merged = []
    for name in ("colliders-ground.json", "colliders-buildings.json"):
        with open(os.path.join(out["blender"], name), encoding="utf-8") as f:
            merged += json.load(f)
    common.write_json(os.path.join(out["export"], "colliders.json"), merged)
    sc["lightmap-uv"] = LIGHTMAP
    common.save_blend(os.path.join(out["blender"], "village.blend"))
    common.export_glb(os.path.join(out["export"], "village.glb"), done + nodes, vertex_colors=True)
    tris = {ob.name: gk.triangles(ob) for ob in done + nodes if ob.type == "MESH"}
    print(json.dumps(tris, indent=1))
    print("total", sum(tris.values()), " materials", len(bpy.data.materials), " images", len(bpy.data.images), " colliders", len(merged))


main()
