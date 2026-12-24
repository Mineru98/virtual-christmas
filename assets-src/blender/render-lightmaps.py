"""Show the village with nothing but its lightmaps: no lamps, no sky light, no bounces.

blender -b --factory-startup -P render-lightmaps.py -- --out DIR [--root DIR] [--bakes DIR] [--views spawn rink ...]
        [--only sky lamp tree fire] [--white] [--scale 1.0] [--exposure 0]
The groups are tinted roughly like on the web (src/world/lighting.ts). --white leaves out colours and textures.
"""
import argparse
import math
import os
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import materials

TINT = {"sky": ("7a6d9e", 0.42), "lamp": ("ffa347", 1.9), "tree": ("ffb45c", 1.0), "fire": ("ff7a2a", 2.4)}
EYE = 1.45
VIEWS = {     # position, target, vertical field of view, width, height
    "spawn": ((-0.8, -13, EYE), (0, 6, 2.4), 62, 1200, 900),
    "ground": ((-0.8, -13, EYE), (0.6, -6, 0), 60, 1200, 900),
    "rink": ((12.2, -9.0, EYE), (22.5, -11.8, 0.3), 62, 1200, 900),
    "shore": ((14.0, -15.2, EYE), (17.2, -14.2, 0.0), 50, 1200, 900),
    "bonfire": ((-12.2, -7.0, EYE), (-16.6, -9.4, 0.3), 55, 1200, 900),
    "fire-back": ((-20.0, -11.4, EYE), (-14.6, -7.6, 0.5), 60, 1200, 900),
    "cottage-a": ((4.4, 17.6, EYE), (6.0, 24, 1.7), 62, 1200, 900),
    "cottage-b": ((11.4, 14.6, EYE), (16, 19.8, 1.6), 62, 1200, 900),
    "cottage-c": ((-18.8, 7.6, EYE), (-24, 8.6, 1.5), 62, 1200, 900),
    "cottage-d": ((-19.4, -2.6, EYE), (-25, -4.4, 1.4), 62, 1200, 900),
    "bakery": ((17.8, 8.2, EYE), (23, 9.4, 1.6), 62, 1200, 900),
    "toy": ((-12.8, 14.6, EYE), (-17, 18, 1.6), 62, 1200, 900),
    "church": ((-5.6, 16.0, EYE), (-7.0, 23, 3.2), 70, 1200, 900),
    "porch": ((-6.0, 18.6, EYE), (-7.2, 24, 0.9), 55, 1200, 900),
    "stall-a": ((-6.4, 9.6, EYE), (-9.3, 13.4, 1.2), 58, 1200, 900),
    "corner": ((8.8, 20.6, 1.2), (8.0, 23.4, 0.2), 55, 1200, 900),
    "edge": ((-1.6, -11.6, 1.0), (-0.2, -9.6, 0.0), 50, 1200, 900),
    "lamp-foot": ((4.2, -11.4, EYE), (5.5, -13.4, 0.4), 55, 1200, 900),
    "wall-foot": ((22.2, 5.6, 1.1), (22.8, 7.4, 0.2), 60, 1200, 900),
    "gable": ((19.4, 7.9, EYE), (23, 9.2, 4.2), 45, 1200, 900),
    "planter": ((-1.5, -4.0, EYE), (0, -1.4, 0.1), 60, 1200, 900),
    "awning": ((-8.6, 11.0, 1.3), (-9.6, 13.6, 2.3), 60, 1200, 900),
    "eaves-back": ((-29.6, -10.0, EYE), (-28, -7, 2.0), 62, 1200, 900),
    "above": ((0, -34, 30), (0, 0, 0), 55, 1400, 1000),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--bakes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", nargs="+", default=["spawn", "rink", "bonfire", "cottage-a"])
    ap.add_argument("--only", nargs="+", default=list(TINT))
    ap.add_argument("--white", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--exposure", type=float, default=0.0)
    args = ap.parse_args(common.script_args())
    root = os.path.abspath(args.root or common.SRC_ROOT)
    bakes = os.path.abspath(args.bakes or os.path.join(root, "bakes"))
    os.makedirs(args.out, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(root, "blender", "village.blend"))
    sc = common.setup_cycles(16, 64, 64, denoise=False)
    sc.cycles.max_bounces = 0
    maps = {}
    for atlas in ("terrain", "buildings"):
        for g in args.only:
            im = bpy.data.images.load(os.path.join(bakes, f"{atlas}-{g}.exr"))
            im.colorspace_settings.name = "Non-Color"
            maps[atlas, g] = im

    def lit(base, atlas):
        m = base.copy()
        nt = m.node_tree
        N, L = nt.nodes.new, nt.links.new
        bsdf = common.node_of(nt, "BSDF_PRINCIPLED")
        albedo = bsdf.inputs["Base Color"].links[0].from_socket
        for n in nt.nodes:
            if n.type == "TEX_IMAGE":
                uv = N("ShaderNodeUVMap")
                uv.uv_map = "uv0"
                L(uv.outputs[0], n.inputs[0])
        uv = N("ShaderNodeUVMap")
        uv.uv_map = "lightmap"
        total = None
        for g in args.only:
            t = N("ShaderNodeTexImage")
            t.image, t.extension = maps[atlas, g], "EXTEND"
            L(uv.outputs[0], t.inputs[0])
            s = N("ShaderNodeVectorMath")
            s.operation = "SCALE"
            code, gain = TINT[g]
            tint = common.srgb_decode([int(code[i:i + 2], 16) / 255 for i in (0, 2, 4)]) * gain
            c = N("ShaderNodeVectorMath")
            c.operation = "MULTIPLY"
            c.inputs[1].default_value = (0.7, 0.7, 0.7) if args.white else tint
            sep = N("ShaderNodeSeparateColor")          # a file with the single channel Y arrives in red or in all three
            L(t.outputs[0], sep.inputs[0])
            same = N("ShaderNodeCombineXYZ")
            for i in range(3):
                L(sep.outputs[0], same.inputs[i])
            L(same.outputs[0], c.inputs[0])
            if total is None:
                total = c.outputs[0]
            else:
                a = N("ShaderNodeVectorMath")
                L(total, a.inputs[0]), L(c.outputs[0], a.inputs[1])
                total = a.outputs[0]
        if not args.white:
            a = N("ShaderNodeVectorMath")
            a.operation = "MULTIPLY"
            L(total, a.inputs[0]), L(albedo, a.inputs[1])
            total = a.outputs[0]
        em = N("ShaderNodeEmission")
        L(total, em.inputs[0]), L(em.outputs[0], common.node_of(nt, "OUTPUT_MATERIAL").inputs[0])
        return m
    made = {}
    for ob in [o for o in bpy.data.objects if o.type in ("MESH", "LIGHT")]:
        if ob.type == "LIGHT":
            ob.hide_render = True
        elif ob.name.startswith("static-") or ob.name == "rink-ice":
            atlas = "buildings" if ob.name.startswith("static-buildings") else "terrain"
            name = ob.data.materials[0].name
            if (name, atlas) not in made:
                made[name, atlas] = lit(bpy.data.materials[name], atlas)
            ob.data.materials[0] = made[name, atlas]
        elif ob.name.startswith("emissive-"):
            ob.hide_render = args.white
    if not args.white:                                  # dark outline of the tree, it has no lightmap
        bpy.ops.import_scene.gltf(filepath=os.path.join(root, "export", "tree.glb"))
        bpy.data.objects.remove(bpy.data.objects["tree-foliage-lod1"])
    w = bpy.data.worlds.new("dusk")
    sc.world = w
    bg = common.node_of(w.node_tree, "BACKGROUND")
    bg.inputs[0].default_value, bg.inputs[1].default_value = (0.05, 0.035, 0.075, 1), 1.0
    sc.view_settings.view_transform = "AgX" if not args.white else "Standard"
    sc.view_settings.exposure = args.exposure
    sc.render.image_settings.file_format, sc.render.image_settings.color_mode = "PNG", "RGB"
    cam = bpy.data.objects.new("check", bpy.data.cameras.new("check"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.sensor_fit, cam.data.clip_start, cam.data.clip_end = "VERTICAL", 0.05, 600
    for v in args.views:
        p, t, fov, wide, high = VIEWS[v]
        cam.location = p
        cam.rotation_euler = (Vector(t) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
        cam.data.angle = math.radians(fov)
        sc.render.resolution_x, sc.render.resolution_y = int(wide * args.scale), int(high * args.scale)
        sc.render.filepath = os.path.join(args.out, f"{v}.png")
        bpy.ops.render.render(write_still=True)
        print("view", v, flush=True)


main()
