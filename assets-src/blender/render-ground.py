"""Early evening check renders of the ground and forest. Stand-in houses never enter a delivered file.

blender -b --factory-startup -P render-ground.py -- [--root DIR] [--tree FILE] --out DIR
        [--views spawn rink ...] [--scale 0.5] [--samples 48] [--day] [--backfaces]
"""
import argparse
import ast
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common
import groundkit as gk

EYE = 1.45
# position, target, vertical field of view, width, height
VIEWS = {
    "spawn": ((-0.8, -13, EYE), (0, 0, 1.7), 64, 780, 1688),
    "spawn-down": ((-0.8, -13, EYE), (-0.4, -9.2, 0), 58, 780, 1688),
    "plaza-close": ((3.4, -9.6, EYE), (0.6, -5.6, 0), 50, 1200, 900),
    "path": ((-12.2, 10.2, EYE), (-17.5, 18.3, 0.5), 55, 780, 1688),
    "plaza-edge": ((-9.0, -10.0, EYE), (-13.2, -13.6, 0.2), 55, 780, 1688),
    "rink": ((12.2, -9.0, EYE), (22.5, -11.8, 0.4), 60, 780, 1688),
    "rink-back": ((27.2, -13.6, EYE), (10, -6.5, 1.5), 62, 780, 1688),
    "rink-wide": ((14.5, -17.6, EYE), (19.0, -4.0, 0.8), 55, 1200, 900),
    "bonfire": ((-18.4, -11.9, EYE), (-14.6, -7.6, 0.55), 62, 780, 1688),
    "bonfire-close": ((-14.4, -10.9, 1.25), (-16.3, -8.9, 0.3), 45, 1200, 900),
    "bench": ((-15.2, -8.2, 1.3), (-17.2, -10.2, 0.35), 45, 1200, 900),
    "wall": ((0.6, -17.0, EYE), (-5.0, -20.3, 0.35), 40, 1200, 900),
    "wall-behind": ((-6.6, -19.2, EYE), (4.6, -20.2, 0.6), 58, 780, 1688),
    "lamp": ((3.6, -10.6, EYE), (5.55, -13.4, 1.9), 62, 780, 1688),
    "lamp-top": ((4.7, -12.0, 2.5), (5.55, -13.4, 2.75), 45, 900, 1200),
    "switch": ((-4.8, -6.1, 1.3), (-5.2, -4.2, 0.62), 45, 900, 1200),
    "snowman": ((-7.4, -9.6, EYE), (-9.8, -15.4, 0.4), 60, 780, 1688),
    "north": ((2.0, 9.0, EYE), (3.0, 40, 5.0), 62, 780, 1688),
    "east": ((9.0, 1.0, EYE), (40, 3.0, 5.0), 62, 780, 1688),
    "south": ((0.0, -8.5, EYE), (1.0, -40, 5.0), 62, 780, 1688),
    "west": ((-9.0, 0.5, EYE), (-40, 1.0, 5.0), 62, 780, 1688),
    "forest-near": ((-7.0, -31.0, EYE), (-9.6, -38, 2.6), 62, 780, 1688),
    "forest-edge": ((16.0, -27.6, EYE), (24, -36, 3.0), 60, 1200, 900),
    "paths": ((-3.0, 9.0, 3.4), (-16.5, 14.5, -0.6), 58, 1400, 1000),
    "zoom": ((1.0, -10.0, 9), (1.0, -9.99, 0), 50, 1400, 1100),
    "above": ((0, -46, 44), (0, -3, 0), 50, 1400, 1000),
    "top": ((0, 0, 90), (0, 0.01, 0), 42, 1400, 1400),
}


def tree_shader():
    """The foliage shader of render-tree.py, taken from its source because that file runs on import."""
    src = open(os.path.join(HERE, "render-tree.py"), encoding="utf-8").read()
    mod = ast.parse(src)
    mod.body = [n for n in mod.body if (isinstance(n, ast.FunctionDef) and n.name == "preview_foliage")
                or (isinstance(n, ast.Assign) and n.targets[0].id == "ALPHA_CUTOFF")]
    space = {"bpy": bpy, "math": math, "np": np}
    exec(compile(mod, "render-tree.py", "exec"), space)
    return space["preview_foliage"]


def stage():
    col = bpy.data.collections.new("stage")
    bpy.context.scene.collection.children.link(col)
    return col


def move(obs, col):
    for ob in obs:
        for c in list(ob.users_collection):
            c.objects.unlink(ob)
        col.objects.link(ob)


def import_glb(path, col):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    move(new, col)
    return new


def plain(name, color, rough=0.8, glow=0.0):
    m = bpy.data.materials.new(name)
    p = common.node_of(m.node_tree, "BSDF_PRINCIPLED")
    p.inputs["Base Color"].default_value = (*color, 1)
    p.inputs["Roughness"].default_value = rough
    if glow:
        p.inputs["Emission Color"].default_value = (*color, 1)
        p.inputs["Emission Strength"].default_value = glow
    return m


def sky(day):
    w = bpy.data.worlds.new("evening")
    bpy.context.scene.world = w
    nt = w.node_tree
    N, L = nt.nodes.new, nt.links.new
    bg = common.node_of(nt, "BACKGROUND")
    if day:
        bg.inputs["Color"].default_value = (0.62, 0.70, 0.85, 1)
        bg.inputs["Strength"].default_value = 0.8
        return
    tc, sep = N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ")
    L(tc.outputs["Generated"], sep.inputs[0])

    def ramp(stops):
        r = N("ShaderNodeValToRGB")
        e = r.color_ramp.elements
        while len(e) < len(stops):
            e.new(0.5)
        for k, (p, c) in zip(e, stops):
            k.position, k.color = p, (*c, 1)
        L(sep.outputs[2], r.inputs[0])
        return r
    # afterglow in the west and north-west, violet elsewhere
    warm = ramp([(0.0, (0.50, 0.165, 0.060)), (0.09, (0.330, 0.110, 0.105)), (0.22, (0.105, 0.060, 0.150)), (0.48, (0.030, 0.030, 0.092)), (1.0, (0.010, 0.012, 0.040))])
    cool = ramp([(0.0, (0.135, 0.075, 0.150)), (0.10, (0.088, 0.058, 0.145)), (0.25, (0.048, 0.042, 0.115)), (0.5, (0.024, 0.026, 0.080)), (1.0, (0.010, 0.012, 0.040))])
    dot = N("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    L(tc.outputs["Generated"], dot.inputs[0])
    dot.inputs[1].default_value = Vector((-0.86, 0.50, 0)).normalized()
    mr = N("ShaderNodeMapRange")
    mr.interpolation_type = "SMOOTHSTEP"
    L(dot.outputs["Value"], mr.inputs["Value"])
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = -0.75, 0.95
    mix = N("ShaderNodeMix")
    mix.data_type = "RGBA"
    L(mr.outputs[0], mix.inputs[0])
    L(cool.outputs[0], mix.inputs[6])
    L(warm.outputs[0], mix.inputs[7])
    L(mix.outputs[2], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.85


def houses(col):
    wall, roof = plain("standin-wall", (0.23, 0.13, 0.075)), plain("standin-roof", (0.80, 0.84, 0.90))
    pane = plain("standin-pane", tuple(gk.blackbody(2480)), glow=3.2)
    for name, (c, w, d) in gk.BUILDINGS.items():
        yaw = math.atan2(-c[1], -c[0]) + math.pi / 2
        stall = name.startswith("stall")
        h = {"church": 6.0, "cottage-a": 4.6}.get(name, 3.0 if not stall else 2.1)
        g = 0.5 * w * (1.15 if name == "church" else 0.85) if not stall else 0.7
        x, y = w / 2, d / 2
        V = [(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0), (-x, -y, h), (x, -y, h), (x, y, h), (-x, y, h), (0, -y, h + g), (0, y, h + g)]
        o = 0.35
        k = g / x
        R = [(-x - o, -y - o, h - o * k + 0.25), (0, -y - o, h + g + 0.25), (x + o, -y - o, h - o * k + 0.25),
             (-x - o, y + o, h - o * k + 0.25), (0, y + o, h + g + 0.25), (x + o, y + o, h - o * k + 0.25)]
        body = common.mesh_object("standin-body", gk.placed(V, (*c, 0), yaw), [[0, 1, 5, 8, 4], [1, 2, 6, 5], [2, 3, 7, 9, 6], [3, 0, 4, 7]], material=wall, smooth=False)
        top = common.mesh_object("standin-roof", gk.placed(R, (*c, 0), yaw), [[0, 1, 4, 3], [1, 2, 5, 4]], material=roof, smooth=False)
        W, F = [], []
        if stall:
            spots = [(0, 1.45, 2.4, 0.8)]
        elif name.startswith("shop"):
            spots = [(-1.7, 1.45, 2.2, 1.4), (1.8, 1.6, 1.0, 1.2)]
        else:
            spots = [(-w * 0.28, 1.5, 0.9, 1.2), (w * 0.28, 1.5, 0.9, 1.2)] + ([(-w * 0.25, 3.7, 0.9, 1.1), (w * 0.25, 3.7, 0.9, 1.1)] if h > 4 else [])
        for px, pz, pw, ph in spots:
            b = len(W)
            W += [(px - pw / 2, -y - 0.03, pz - ph / 2), (px + pw / 2, -y - 0.03, pz - ph / 2), (px + pw / 2, -y - 0.03, pz + ph / 2), (px - pw / 2, -y - 0.03, pz + ph / 2)]
            F.append([b, b + 1, b + 2, b + 3])
        win = common.mesh_object("standin-window", gk.placed(W, (*c, 0), yaw), F, material=pane, smooth=False)
        lt = bpy.data.lights.new("standin-light", "AREA")
        lt.shape, lt.size, lt.size_y, lt.energy, lt.color = "RECTANGLE", w * 0.7, 1.2, 170 if not stall else 90, gk.blackbody(2480)
        lo = bpy.data.objects.new("standin-light", lt)
        p = gk.placed([[0, -y - 0.12, 1.7 if h < 5 else 2.4]], (*c, 0), yaw)[0]
        lo.location = p
        lo.rotation_euler = Vector((-c[0], -c[1], -8.0)).to_track_quat("-Z", "Y").to_euler()
        bpy.context.scene.collection.objects.link(lo)
        move([body, top, win, lo], col)


def tree(path, anchors, col, day):
    obs = import_glb(path, col)
    for ob in obs:
        if ob.name.startswith("tree-foliage-lod1"):
            ob.hide_render = True
        elif ob.name.startswith("tree-foliage"):
            tree_shader()(ob.data.materials[0], ob.data.color_attributes[0].name)
    if day:
        return
    with open(anchors) as f:
        pts = json.load(f)["lights"]
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.024)
    src = bpy.context.object
    me = src.data
    bpy.data.objects.remove(src)
    me.materials.append(plain("standin-bulb", tuple(gk.blackbody(2450)), glow=26))
    for p in pts:
        ob = bpy.data.objects.new("standin-bulb", me)
        ob.location = common.from_three(p)
        ob.visible_diffuse = False          # their light comes from the soft lamps below, which render without noise
        ob.visible_shadow = False
        col.objects.link(ob)
    for z, r, n, e in ((1.6, 3.1, 7, 34), (4.2, 2.6, 5, 34), (7.0, 1.7, 4, 30)):
        for i in range(n):
            a = (i + z) / n * gk.TAU
            lt = bpy.data.lights.new("standin-tree-light", "POINT")
            lt.energy, lt.color, lt.shadow_soft_size = e, gk.blackbody(2450), 0.5
            lo = bpy.data.objects.new("standin-tree-light", lt)
            lo.location = (r * math.cos(a), r * math.sin(a), z)
            col.objects.link(lo)


def forest(root, col):
    glb = os.path.join(root, "export", "forest.glb")
    if not os.path.exists(glb):
        return
    obs = {o.name.split(".")[0]: o for o in import_glb(glb, col)}
    with open(os.path.join(root, "export", "forest.json")) as f:
        items = json.load(f)
    for it in items:
        src = obs["forest-tree-" + it["variant"]]
        ob = bpy.data.objects.new("standin-forest", src.data)
        ob.location = common.from_three(it["p"])
        ob.rotation_euler[2] = it["ry"]
        ob.scale = [it["s"]] * 3
        col.objects.link(ob)
    for o in obs.values():
        o.hide_render = True


def flame(col):
    n = 9
    V, F = [], []
    prof = [(0.16, 0.16), (0.21, 0.30), (0.14, 0.55), (0.06, 0.82), (0.005, 1.02)]
    V, F, _ = gk.lathe(prof, n)
    V = V + np.stack([0.05 * np.sin(V[:, 2] * 9), 0.05 * np.cos(V[:, 2] * 8), 0 * V[:, 2]], -1)
    ob = common.mesh_object("standin-flame", V + [*gk.FIRE, 0], F, material=plain("standin-flame", (1.0, 0.33, 0.055), glow=9))
    ob.visible_shadow = False
    ob.visible_diffuse = False
    move([ob], col)


def backface_view():
    """Paint back faces red so that flipped faces stand out."""
    for m in bpy.data.materials:
        if not m.get("village_material"):
            continue
        nt = m.node_tree
        out = common.node_of(nt, "OUTPUT_MATERIAL")
        old = out.inputs[0].links[0].from_socket
        geo, mix, em = nt.nodes.new("ShaderNodeNewGeometry"), nt.nodes.new("ShaderNodeMixShader"), nt.nodes.new("ShaderNodeEmission")
        em.inputs[0].default_value, em.inputs[1].default_value = (1, 0, 0, 1), 5
        nt.links.new(geo.outputs["Backfacing"], mix.inputs[0])
        nt.links.new(old, mix.inputs[1])
        nt.links.new(em.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", nargs="+", default=["spawn"])
    ap.add_argument("--scale", type=float, default=0.6)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--day", action="store_true", help="neutral light for judging shape")
    ap.add_argument("--backfaces", action="store_true")
    ap.add_argument("--buildings", action="store_true", help="show village-buildings.blend instead of the stand-in houses")
    ap.add_argument("--exposure", type=float, default=0.0)
    args = ap.parse_args(common.script_args())
    root = os.path.abspath(args.root or common.SRC_ROOT)
    os.makedirs(args.out, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(root, "blender", "village-ground.blend"))
    sc = bpy.context.scene
    col = stage()
    sky(args.day)
    sun = bpy.data.lights.new("standin-moon", "SUN")
    sun.energy, sun.color, sun.angle = (2.2, (1, 0.96, 0.9), 0.05) if args.day else (0.22, (0.56, 0.56, 1.0), math.radians(12))
    so = bpy.data.objects.new("standin-moon", sun)
    so.rotation_euler = Vector((-0.55, -0.60, 0.62)).to_track_quat("Z", "Y").to_euler()
    col.objects.link(so)
    real = os.path.join(common.SRC_ROOT, "blender", "village-buildings.blend")
    if args.buildings and os.path.exists(real):
        have = set(bpy.data.objects)
        with bpy.data.libraries.load(real) as (src, dst):
            dst.objects = list(src.objects)
        for ob in dst.objects:
            if ob is not None and ob not in have:
                col.objects.link(ob)
    else:
        houses(col)
    exp = os.path.join(common.SRC_ROOT, "export")
    tree(os.path.join(exp, "tree.glb"), os.path.join(exp, "tree-anchors.json"), col, args.day)
    forest(root, col)
    if args.day:
        for ob in list(bpy.data.objects):
            if ob.type == "LIGHT" and ob.name != "standin-moon":
                ob.hide_render = True
    else:
        flame(col)
        for glow in [m for m in bpy.data.materials if m.name.split(".")[0] == "glow"]:
            common.node_of(glow.node_tree, "BSDF_PRINCIPLED").inputs["Emission Strength"].default_value = 6.0
        for ob in bpy.data.objects:                      # the point lights already carry this light
            if ob.name.startswith("emissive-"):
                ob.visible_diffuse = False
    if args.backfaces:
        backface_view()
    common.setup_cycles(args.samples, 100, 100)
    sc.cycles.max_bounces = 5
    sc.cycles.diffuse_bounces = 2
    sc.cycles.transparent_max_bounces = 24
    sc.cycles.sample_clamp_indirect = 4
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = args.exposure
    sc.render.image_settings.file_format = "PNG"
    cam = bpy.data.cameras.new("check")
    co = bpy.data.objects.new("check", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    cam.sensor_fit = "VERTICAL"
    cam.clip_end = 1000
    for v in args.views:
        p, t, fov, w, h = VIEWS[v]
        co.location = p
        co.rotation_euler = (Vector(t) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
        cam.angle = math.radians(fov)
        sc.render.resolution_x, sc.render.resolution_y = int(w * args.scale), int(h * args.scale)
        sc.render.filepath = os.path.join(args.out, f"{v}.png")
        bpy.ops.render.render(write_still=True)
        print("view", v, flush=True)


main()
