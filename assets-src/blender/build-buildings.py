"""Build every village building into village-buildings.blend and colliders-buildings.json.

blender -b --factory-startup -P build-buildings.py -- [--root DIR] [--only cottage-a,church]
"""
import argparse
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import materials
from buildingkit import build_mesh
import villagechurch
import villagehouses

LIMITS = {"church": 7000, "stall-a": 2500, "stall-b": 2500}
TOTAL = 46000
SPECIAL = {"windows": "emissive-windows", "eaves": "emissive-eaves"}  # buffers shared by all buildings
WINDOW_KELVIN, PORCH_KELVIN = 2300, 2100
WINDOW_POWER = 45.0  # watts per square metre of glass
PORCH_POWER = 32.0  # watts of a lantern


def collection(name):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c


def chunk(kit, b):
    P = kit.world(np.concatenate(b.v))
    return P, b.f, b.uv, b.col, kit.density(P, b.f, b.den), b.crease


def add_lights(kits, coll):
    count = {"window": 0, "porch": 0}
    for k in kits:
        for kind, p, n, size, power in k.lights:
            count[kind] += 1
            name = f"light-{kind}-{k.name}-{count[kind]:02d}"
            li = bpy.data.lights.new(name, "AREA" if kind == "window" else "POINT")
            li.color = [float(c) for c in materials.blackbody(WINDOW_KELVIN if kind == "window" else PORCH_KELVIN)]
            ob = bpy.data.objects.new(name, li)
            ob.location = k.world(p)
            if kind == "window":
                li.shape, li.size, li.size_y = "RECTANGLE", size[0], size[1]
                li.energy = WINDOW_POWER * size[0] * size[1] * power
                ob.rotation_euler = Vector(k.R @ n).to_track_quat("-Z", "Y").to_euler()
                ob.visible_camera = False
            else:
                li.energy = PORCH_POWER * power
                li.shadow_soft_size = size[0]
            coll.objects.link(ob)
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--only")
    args = ap.parse_args(common.script_args())
    out = os.path.join(os.path.abspath(args.root or common.SRC_ROOT), "blender")
    os.makedirs(out, exist_ok=True)
    common.reset_scene()
    kits = [f() for f in villagehouses.HOUSES + villagechurch.OTHERS if not args.only or f.__name__.replace("_", "-") in args.only.split(",")]

    houses, nodes, lights = collection("buildings"), collection("nodes"), collection("bake-lights")
    shared = {}
    for k in kits:
        for mat, b in k.buf.items():
            if mat in SPECIAL:
                shared.setdefault(mat, []).append(chunk(k, b))
                continue
            ob = build_mesh(f"{k.name}-{mat}", [chunk(k, b)], mat)
            ob["part"] = "buildings"
            houses.objects.link(ob)
    for mat, chunks in shared.items():
        nodes.objects.link(build_mesh(SPECIAL[mat], chunks, "glow"))

    smoke = 0
    for k in kits:
        for name, p, turn in k.empties:
            if name == "fx-chimney":
                smoke += 1
                name = f"fx-chimney-{smoke:02d}"
            e = bpy.data.objects.new(name, None)
            e.empty_display_size = 0.3
            e.location = k.world(p)
            e.rotation_euler = (0, 0, k.angle + turn)
            nodes.objects.link(e)
        for name, mat, b, pivot, keep in k.nodes:
            place(k, name, mat, b, pivot, keep, nodes)
    count = add_lights(kits, lights)

    total = 0
    for k in kits:
        t = k.tris()
        for _, _, b, _, _ in k.nodes:
            t["nodes"] = t.get("nodes", 0) + sum(len(f) - 2 for f in b.f)
        n = sum(t.values())
        total += n
        limit = LIMITS.get(k.name, 6000)
        print("tris %-12s %5d / %d  %s" % (k.name, n, limit, json.dumps(t)))
        if n > limit:
            print("OVER LIMIT", k.name)
    print("tris total", total, "/", TOTAL, " lights", count)
    common.write_json(os.path.join(out, "colliders-buildings.json"), [c for k in kits for c in k.colliders])
    bpy.context.view_layer.update()
    common.save_blend(os.path.join(out, "village-buildings.blend"))


def place(k, name, mat, b, pivot, keep, coll):
    """Separate node with its origin on the pivot. keep leaves the turn about Z on the object."""
    P = np.concatenate(b.v) - np.asarray(pivot, float)
    W = P @ k.R.T
    den = np.full(len(b.f), 1.0)
    ob = build_mesh(name, [(P if keep else W, b.f, b.uv, b.col, den, b.crease)], mat)
    ob.location = k.world(pivot)
    if keep:
        ob.rotation_euler = (0, 0, k.angle)
    coll.objects.link(ob)


main()
