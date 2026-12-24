"""Check renders of village-buildings.blend in the early evening scene.

blender -b --factory-startup -P render-buildings.py -- --out DIR [--root DIR] [--views spawn plaza:cottage-a near:church]
        [--samples 96] [--scale 1.0] [--exposure 0] [--clay] [--no-tree]
Views: spawn (portrait), wide, plaza:<building> (from the edge of the plaza), near:<building> (4 m in front),
left|right|back:<building>, eye:x,y,tx,ty,tz[,fov]
"""
import argparse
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
import materials

SPOTS = {"cottage-a": (6, 26, 6, 7.5), "cottage-b": (17, 21, 6, 6.5), "cottage-c": (-26, 9, 6, 6), "cottage-d": (-27, -5, 5.5, 5),
         "shop-bakery": (25, 10, 6, 7), "shop-toy": (-19, 20, 6, 7), "church": (-8, 27, 11, 13.5), "stall-a": (-9.5, 14, 2, 2.8), "stall-b": (10, 14, 2, 2.8)}


def tree_shader():
    """Reuse the foliage preview shader of the tree scripts without running their main()."""
    path = os.path.join(HERE, "render-tree.py")
    with open(path, encoding="utf-8") as f:
        src = f.read().rsplit("\nmain()", 1)[0]
    space = {"__file__": path, "__name__": "render_tree"}
    exec(compile(src, path, "exec"), space)
    return space["preview_foliage"]


def sky():
    w = bpy.data.worlds.new("evening")
    bpy.context.scene.world = w
    nt = w.node_tree
    N, L = nt.nodes.new, nt.links.new
    bg = common.node_of(nt, "BACKGROUND")
    tc, sep = N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ")
    L(tc.outputs["Generated"], sep.inputs[0])
    ramps = []
    for stops in (
        [(0.0, (0.30, 0.115, 0.050)), (0.06, (0.190, 0.070, 0.070)), (0.16, (0.070, 0.036, 0.088)), (0.34, (0.026, 0.022, 0.066)), (0.8, (0.0085, 0.0095, 0.034))],
        [(0.0, (0.100, 0.050, 0.075)), (0.06, (0.072, 0.040, 0.082)), (0.16, (0.042, 0.029, 0.078)), (0.34, (0.022, 0.020, 0.062)), (0.8, (0.0085, 0.0095, 0.034))],
    ):
        r = N("ShaderNodeValToRGB")
        while len(r.color_ramp.elements) < len(stops):
            r.color_ramp.elements.new(0.5)
        for e, (p, c) in zip(r.color_ramp.elements, stops):
            e.position, e.color = p, (*c, 1)
        L(sep.outputs[2], r.inputs[0])
        ramps.append(r)
    # the glow is strongest towards the north-west
    dot = N("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = Vector((-0.55, 0.83, 0)).normalized()
    L(tc.outputs["Generated"], dot.inputs[0])
    mr = N("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -0.5
    L(dot.outputs["Value"], mr.inputs[0])
    mix = N("ShaderNodeMix")
    mix.data_type = "RGBA"
    L(mr.outputs[0], mix.inputs[0]), L(ramps[1].outputs[0], mix.inputs[6]), L(ramps[0].outputs[0], mix.inputs[7])
    L(mix.outputs[2], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.6
    moon = bpy.data.lights.new("moon", "SUN")
    moon.energy, moon.color, moon.angle = 0.13, (0.62, 0.62, 1.0), math.radians(6)
    mo = bpy.data.objects.new("moon", moon)
    mo.rotation_euler = Vector((-0.55, -0.55, 0.75)).to_track_quat("Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(mo)


def ground():
    rng = np.random.default_rng(5)
    n = 200
    g = np.linspace(-1, 1, n)
    g = np.sign(g) * np.abs(g) ** 1.5 * 75
    X, Y = np.meshgrid(g, g)
    R = np.hypot(X, Y)
    k = rng.normal(0, 1, (10, 2)) * np.linspace(0.2, 1.6, 10)[:, None]
    ph = rng.uniform(0, 6.28, 10)
    Z = sum(np.sin(a * X + b * Y + p) * h for (a, b), p, h in zip(k, ph, np.linspace(0.02, 0.006, 10)))
    Z = np.clip(Z, -0.012, 0.0) + common.smoothstep(33, 75, R) * 3
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    i = np.arange(n * n).reshape(n, n)
    F = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    ob = common.mesh_object("check-ground", V, F, uvs=V[:, :2] / 3.0)
    materials.assign(ob, "snow")


def point(name, p, watts, kelvin, radius=0.12):
    li = bpy.data.lights.new(name, "POINT")
    li.energy, li.shadow_soft_size = watts, radius
    li.color = [float(c) for c in materials.blackbody(kelvin)]
    ob = bpy.data.objects.new(name, li)
    ob.location = p
    bpy.context.scene.collection.objects.link(ob)


def bulb_mesh(name, radius, kelvin, strength):
    me = bpy.data.meshes.new(name)
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=radius)
    bm.to_mesh(me)
    bm.free()
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()
    em, out = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
    em.inputs[0].default_value = (*[float(c) for c in materials.blackbody(kelvin)], 1)
    em.inputs[1].default_value = strength
    nt.links.new(em.outputs[0], out.inputs[0])
    me.materials.append(m)
    return me


def surroundings(tree=True):
    """Stand-ins for the lights that the terrain session makes, and the finished tree."""
    link = bpy.context.scene.collection.objects.link
    lamp = bulb_mesh("check-lamp", 0.13, 2300, 5)
    for i in range(8):
        a = math.radians(22.5 + 45 * i)
        p = (14.5 * math.cos(a), 14.5 * math.sin(a), 3.2)
        point("check-lamp", p, 170, 2200)
        ob = bpy.data.objects.new("check-lamp", lamp)
        ob.location, ob.visible_shadow, ob.visible_diffuse = p, False, False
        link(ob)
    point("check-fire", (-16, -9, 0.7), 60, 2000, 0.3)
    exp = os.path.join(common.SRC_ROOT, "export")
    if tree and os.path.exists(os.path.join(exp, "tree.glb")):
        bpy.ops.import_scene.gltf(filepath=os.path.join(exp, "tree.glb"))
        obs = bpy.data.objects
        bpy.data.objects.remove(obs["tree-foliage"])
        f = obs["tree-foliage-lod1"]
        tree_shader()(f.data.materials[0], f.data.color_attributes[0].name)
        with open(os.path.join(exp, "tree-anchors.json"), encoding="utf-8") as fh:
            lights = json.load(fh)["lights"]
        me = bulb_mesh("check-tree-bulb", 0.03, 2300, 6)
        for p in lights:
            ob = bpy.data.objects.new("check-tree-bulb", me)
            ob.location, ob.visible_diffuse = common.from_three(p), False
            link(ob)
        for i in range(10):
            a = i * 2.4
            r = 3.9 * (1 - i / 11)
            point("check-tree-light", (r * math.cos(a), r * math.sin(a), 1.6 + i * 0.95), 14, 2300, 0.3)


def brighten_bulbs(gain):
    """The bulbs of the light strings keep their look but light the scene as strongly as the bake should."""
    for name in ("emissive-eaves",):
        ob = bpy.data.objects.get(name)
        if ob is None:
            continue
        m = ob.data.materials[0].copy()
        ob.data.materials[0] = m
        nt = m.node_tree
        path, mix = nt.nodes.new("ShaderNodeLightPath"), nt.nodes.new("ShaderNodeMix")
        mix.inputs[2].default_value, mix.inputs[3].default_value = gain, 2.2
        nt.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
        nt.links.new(mix.outputs[0], common.node_of(nt, "BSDF_PRINCIPLED").inputs["Emission Strength"])


def mark_backfaces():
    """Flat grey fronts and magenta backs: the web culls backs, so every magenta spot would be a hole."""
    for m in bpy.data.materials:
        if not m.get("village_material"):
            continue
        nt = m.node_tree
        nt.nodes.clear()
        N, L = nt.nodes.new, nt.links.new
        geo, mix, em, out = N("ShaderNodeNewGeometry"), N("ShaderNodeMix"), N("ShaderNodeEmission"), N("ShaderNodeOutputMaterial")
        mix.data_type = "RGBA"
        mix.inputs[6].default_value, mix.inputs[7].default_value = (0.12, 0.12, 0.12, 1), (1, 0, 1, 1)
        L(geo.outputs["Backfacing"], mix.inputs[0]), L(mix.outputs[2], em.inputs[0]), L(em.outputs[0], out.inputs[0])


def clay():
    m = bpy.data.materials.new("clay")
    common.node_of(m.node_tree, "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.6, 0.6, 0.6, 1)
    return m


def camera(view):
    """(position, target, vertical field of view, width, height)"""
    kind, _, arg = view.partition(":")
    if kind == "spawn":
        return (-0.8, -13, 1.45), (-0.4, 0, 4.2), 68, 780, 1688
    if kind == "spawn-clear":
        return (-0.8, -13, 1.45), (0, 10, 4.2), 50, 1500, 900
    if kind == "wide":
        return (0, -30, 9), (0, 8, 3.5), 42, 1800, 1000
    if kind == "eye":
        v = [float(x) for x in arg.split(",")]
        return (v[0], v[1], 1.45), (v[2], v[3], v[4]), v[5] if len(v) > 5 else 60, 1000, 1000
    x, y, d, h = SPOTS[arg]
    r = math.hypot(x, y)
    f = np.array([-x / r, -y / r])      # towards the plaza
    side = np.array([-f[1], f[0]])      # to the right seen from the plaza is -side
    c = np.array([x, y])
    if kind == "plaza":
        turn = math.radians({"cottage-b": 17, "shop-toy": -12}.get(arg, 0))  # step aside where a stall is in the way
        g = np.array([f[0] * math.cos(turn) - f[1] * math.sin(turn), f[0] * math.sin(turn) + f[1] * math.cos(turn)])
        p = -g * 13.9 if r > 18 else -f * (r - 7.5)
        dist = np.linalg.norm(c - p) - d / 2
        fov = min(2 * math.degrees(math.atan(h * 0.62 / dist)) + 6, 75)
        return (*p, 1.45), (*c, h * 0.46), fov, 1100, 1100
    if kind == "near":
        p = c + f * (d / 2 + 4)
        return (*p, 1.45), (*(c + f * d / 2), min(h * 0.36, 3.4)), 75, 1000, 1300
    if kind in ("left", "right"):
        s = side if kind == "left" else -side
        p = c + s * 9 + f * 3.5
        return (*p, 1.45), (*c, h * 0.42), 56, 1100, 1000
    if kind == "back":
        p = c - f * (d / 2 + 6.5) + side * 3
        return (*p, 1.45), (*c, h * 0.42), 58, 1100, 1000
    if kind == "above":
        p = c + f * 14 + side * 5
        return (*p, 10), (*c, h * 0.42), 40, 1100, 1000
    raise SystemExit("unknown view " + view)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", nargs="+", default=["spawn"])
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--exposure", type=float, default=0.7)
    ap.add_argument("--bulbs", type=float, default=28.0, help="emission of the light strings for everything but the camera")
    ap.add_argument("--clay", action="store_true")
    ap.add_argument("--backfaces", action="store_true", help="paint faces seen from behind in magenta")
    ap.add_argument("--no-tree", action="store_true")
    ap.add_argument("--day", action="store_true")
    args = ap.parse_args(common.script_args())
    bpy.ops.wm.open_mainfile(filepath=os.path.join(os.path.abspath(args.root or common.SRC_ROOT), "blender", "village-buildings.blend"))
    os.makedirs(args.out, exist_ok=True)
    sc = common.setup_cycles(args.samples, 100, 100)
    sky(), ground(), surroundings(not args.no_tree)
    brighten_bulbs(args.bulbs)
    if args.day:
        bpy.data.lights["moon"].energy, bpy.data.lights["moon"].color = 2.5, (1, 0.97, 0.92)
        common.node_of(sc.world.node_tree, "BACKGROUND").inputs["Strength"].default_value = 10
    sc.cycles.max_bounces, sc.cycles.diffuse_bounces = 5, 3
    sc.cycles.transparent_max_bounces = 24
    sc.cycles.sample_clamp_indirect = 3.0
    sc.view_settings.view_transform, sc.view_settings.look = "AgX", "AgX - Medium High Contrast"
    sc.view_settings.exposure = args.exposure
    sc.render.image_settings.file_format, sc.render.image_settings.color_mode = "PNG", "RGB"
    if args.backfaces:
        mark_backfaces()
        sc.cycles.max_bounces, sc.cycles.use_denoising = 0, False
        sc.view_settings.view_transform, sc.view_settings.look, sc.view_settings.exposure = "Standard", "None", 0
    if args.clay:
        bpy.context.view_layer.material_override = clay()
    cam = bpy.data.objects.new("check-camera", bpy.data.cameras.new("check-camera"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.sensor_fit, cam.data.clip_start, cam.data.clip_end = "VERTICAL", 0.05, 400
    for v in args.views:
        pos, tgt, fov, w, h = camera(v)
        cam.location = pos
        cam.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        cam.data.angle = math.radians(fov)
        sc.render.resolution_x, sc.render.resolution_y = int(w * args.scale), int(h * args.scale)
        name = v.replace(":", "-").replace(",", "_")
        sc.render.filepath = os.path.join(args.out, f"{name}.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath, flush=True)


main()
