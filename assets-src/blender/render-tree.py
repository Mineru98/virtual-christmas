"""Render previews from the exported tree.glb, never from the working scene.

blender -b --factory-startup -P render-tree.py -- [--root DIR] [--views full closeup] [--out DIR]
        [--scale 1.0] [--samples 256] [--lod1] [--clay]
"""
import argparse
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

ALPHA_CUTOFF = 0.5


def preview_foliage(mat, color_name):
    """Shader that reads COLOR_0 the way the web shader is expected to.

    ao   = mix(0.30, 1.0, R)
    snow = smoothstep(0.80, 0.98, 0.78*G + 0.34*N.up + 3.2*(tex.g - 0.09)) * (front ? 1.0 : 0.25)
    base = mix(tex.rgb, vec3(0.80, 0.86, 0.93), snow) * ao
    N is the normal-mapped world normal without the back face flip. tex is linear.
    """
    nt = mat.node_tree
    imgs = {n.image.name.split(".")[0]: n.image for n in nt.nodes if n.type == "TEX_IMAGE"}
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new

    def math_node(op, a, b=None, c=None):
        n = N("ShaderNodeMath")
        n.operation = op
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        return n.outputs[0]

    tex = N("ShaderNodeTexImage"); tex.image = imgs["branch-color"]
    tex.image.alpha_mode = "CHANNEL_PACKED"
    nor = N("ShaderNodeTexImage"); nor.image = imgs["branch-normal"]
    nor.image.colorspace_settings.name = "Non-Color"
    nm = N("ShaderNodeNormalMap"); L(nor.outputs[0], nm.inputs["Color"])
    vc = N("ShaderNodeVertexColor"); vc.layer_name = color_name
    sep = N("ShaderNodeSeparateColor"); L(vc.outputs["Color"], sep.inputs[0])
    tsep = N("ShaderNodeSeparateColor"); L(tex.outputs["Color"], tsep.inputs[0])
    geo = N("ShaderNodeNewGeometry")
    back = geo.outputs["Backfacing"]
    # undo the back face flip so that undersides keep the crown shading
    sign = math_node("MULTIPLY_ADD", back, -2.0, 1.0)
    vm = N("ShaderNodeVectorMath"); vm.operation = "SCALE"
    L(nm.outputs[0], vm.inputs[0]); L(sign, vm.inputs["Scale"])
    nsep = N("ShaderNodeSeparateXYZ"); L(vm.outputs[0], nsep.inputs[0])

    x = math_node("MULTIPLY", sep.outputs[1], 0.78)
    x = math_node("MULTIPLY_ADD", nsep.outputs[2], 0.34, x)
    x = math_node("MULTIPLY_ADD", tsep.outputs[1], 3.2, x)
    x = math_node("SUBTRACT", x, 0.288)
    mr = N("ShaderNodeMapRange"); mr.interpolation_type = "SMOOTHSTEP"
    L(x, mr.inputs["Value"])
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.80, 0.98
    snow = math_node("MULTIPLY", mr.outputs[0], math_node("MULTIPLY_ADD", back, -0.75, 1.0))
    mix = N("ShaderNodeMix"); mix.data_type = "RGBA"
    L(snow, mix.inputs[0]); L(tex.outputs["Color"], mix.inputs[6]); mix.inputs[7].default_value = (0.80, 0.86, 0.93, 1)
    ao = math_node("MULTIPLY_ADD", sep.outputs[0], 0.70, 0.30)
    sc = N("ShaderNodeVectorMath"); sc.operation = "SCALE"
    L(mix.outputs[2], sc.inputs[0]); L(ao, sc.inputs["Scale"])

    pr = N("ShaderNodeBsdfPrincipled")
    L(sc.outputs[0], pr.inputs["Base Color"]); L(vm.outputs[0], pr.inputs["Normal"])
    pr.inputs["Roughness"].default_value = 0.78
    pr.inputs["Specular IOR Level"].default_value = 0.35
    tl = N("ShaderNodeBsdfTranslucent"); L(sc.outputs[0], tl.inputs["Color"])
    m1 = N("ShaderNodeMixShader"); m1.inputs[0].default_value = 0.30
    L(pr.outputs[0], m1.inputs[1]); L(tl.outputs[0], m1.inputs[2])
    tr = N("ShaderNodeBsdfTransparent")
    m2 = N("ShaderNodeMixShader")
    L(math_node("LESS_THAN", tex.outputs["Alpha"], ALPHA_CUTOFF), m2.inputs[0])
    L(m1.outputs[0], m2.inputs[1]); L(tr.outputs[0], m2.inputs[2])
    out = N("ShaderNodeOutputMaterial"); L(m2.outputs[0], out.inputs[0])


def snow_ground():
    me = bpy.data.meshes.new("preview-ground")
    rng = np.random.default_rng(3)
    n = 220
    g = np.sign(np.linspace(-1, 1, n)) * np.abs(np.linspace(-1, 1, n)) ** 1.8 * 70
    X, Y = np.meshgrid(g, g)
    ph = rng.uniform(0, 6.28, (14, 1, 1))
    k = rng.normal(0, 1, (14, 2)) * np.linspace(0.3, 2.6, 14)[:, None]
    Z = (np.sin(k[:, 0, None, None] * X + k[:, 1, None, None] * Y + ph) * np.linspace(0.02, 0.004, 14)[:, None, None]).sum(0)
    R = np.hypot(X, Y)
    Z = np.minimum(Z - 0.035, 0.03) + common.smoothstep(18, 60, R) * 2.0
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    i = np.arange(n * n).reshape(n, n)
    F = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    ob = common.mesh_object("preview-ground", V, F)
    mat = bpy.data.materials.new("preview-snow")
    nt = mat.node_tree
    p = common.node_of(nt, "BSDF_PRINCIPLED")
    p.inputs["Base Color"].default_value = (0.78, 0.84, 0.91, 1)
    p.inputs["Roughness"].default_value = 0.7
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 260.0
    noise.inputs["Detail"].default_value = 5.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(noise.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], p.inputs["Normal"])
    ob.data.materials.append(mat)


def night(lights, bulbs):
    sc = bpy.context.scene
    w = bpy.data.worlds.new("preview-night")
    sc.world = w
    nt = w.node_tree
    bg = common.node_of(nt, "BACKGROUND")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.0135, 0.021, 0.042, 1)
    ramp.color_ramp.elements[1].color = (0.0020, 0.0040, 0.0115, 1)
    ramp.color_ramp.elements[1].position = 0.7
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs[2], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0
    moon = bpy.data.lights.new("preview-moon", "SUN")
    moon.energy = 1.0
    moon.color = (0.50, 0.68, 1.0)
    moon.angle = math.radians(1.5)
    mo = bpy.data.objects.new("preview-moon", moon)
    mo.rotation_euler = Vector((-0.62, -0.62, 0.62)).to_track_quat("Z", "Y").to_euler()   # light arrives from the south-west
    sc.collection.objects.link(mo)
    if not bulbs:
        return
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.020)
    src = bpy.context.object
    me = src.data
    bpy.data.objects.remove(src)
    mat = bpy.data.materials.new("preview-bulb")
    nt = mat.node_tree
    nt.nodes.clear()
    em, bb, out = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeBlackbody"), nt.nodes.new("ShaderNodeOutputMaterial")
    bb.inputs[0].default_value = 2300
    em.inputs["Strength"].default_value = 14
    nt.links.new(bb.outputs[0], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs[0])
    me.materials.append(mat)
    for p in lights:
        ob = bpy.data.objects.new("preview-bulb", me)
        ob.location = common.from_three(p)
        sc.collection.objects.link(ob)


def ornaments_preview(items):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.095)
    src = bpy.context.object
    bpy.ops.object.shade_smooth()
    me = src.data
    bpy.data.objects.remove(src)
    mat = bpy.data.materials.new("preview-ornament")
    p = common.node_of(mat.node_tree, "BSDF_PRINCIPLED")
    p.inputs["Base Color"].default_value = (0.5, 0.02, 0.02, 1)
    p.inputs["Metallic"].default_value = 0.8
    p.inputs["Roughness"].default_value = 0.25
    me.materials.append(mat)
    for it in items:
        ob = bpy.data.objects.new("preview-ornament", me)
        q = common.from_three(it["p"])
        ob.location = (q[0], q[1], q[2] - 0.115)
        bpy.context.scene.collection.objects.link(ob)


def camera(name, tree):
    """Return (position, target, vertical field of view in degrees, width, height)."""
    co = np.array([v.co[:] for v in tree.data.vertices])
    az = np.arctan2(co[:, 1], co[:, 0])

    def rim(a, lo, hi):
        d = np.abs((az - a + math.pi) % (2 * math.pi) - math.pi)
        s = (d < 0.14) & (co[:, 2] > lo) & (co[:, 2] < hi)
        return float(np.quantile(np.hypot(co[s, 0], co[s, 1]), 0.98))

    if name == "closeup":
        a = math.radians(-112)
        r = rim(a, 1.2, 2.6) + 2.0
        return (r * math.cos(a), r * math.sin(a), 1.45), (0.35, 0, 2.95), 58, 1170, 2532
    if name == "near":
        a = math.radians(-75)
        r = rim(a, 1.2, 2.6) + 2.0
        return (r * math.cos(a), r * math.sin(a), 1.45), (0, 0, 2.1), 40, 1200, 1200
    fixed = {
        "full": ((-0.8, -13, 1.45), (0, 0, 4.95), 76, 780, 1688),
        "walk": ((-0.4, -8.0, 1.45), (0, 0, 4.6), 70, 780, 1688),
        "east": ((13, 0.5, 1.45), (0, 0, 4.95), 76, 780, 1688),
        "north": ((3, 13, 1.45), (0, 0, 4.95), 76, 780, 1688),
        "west": ((-13, 1, 1.45), (0, 0, 4.95), 76, 780, 1688),
        "ortho": ((0, -40, 6), (0, 0, 6), 18.5, 1000, 1300),
        "below": ((-1.2, -4.1, 0.75), (0, 0, 6.0), 75, 1000, 1300),
        "above": ((-7, -9, 15), (0, 0, 5.5), 48, 1000, 1300),
        "planter": ((-1.6, -4.6, 1.3), (0, 0, 0.55), 42, 1200, 900),
    }
    return fixed[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--out")
    ap.add_argument("--views", nargs="+", default=["full", "closeup"])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--lod1", action="store_true")
    ap.add_argument("--day", action="store_true", help="neutral light for judging shape")
    ap.add_argument("--ornaments", action="store_true", help="stand-in balls at the ornament anchors")
    args = ap.parse_args(common.script_args())
    out = common.paths(args.root)
    common.reset_scene()
    bpy.ops.import_scene.gltf(filepath=os.path.join(out["export"], "tree.glb"))
    with open(os.path.join(out["export"], "tree-anchors.json"), encoding="utf-8") as f:
        anchors = json.load(f)
    obs = bpy.data.objects
    show = obs["tree-foliage-lod1" if args.lod1 else "tree-foliage"]
    bpy.data.objects.remove(obs["tree-foliage" if args.lod1 else "tree-foliage-lod1"])
    preview_foliage(show.data.materials[0], show.data.color_attributes[0].name)
    snow_ground()
    night(anchors["lights"], not args.day)
    if args.ornaments:
        ornaments_preview(anchors["ornaments"])
    sc = common.setup_cycles(args.samples, 100, 100)
    if args.day:
        bpy.data.lights["preview-moon"].energy = 2.2
        bpy.data.lights["preview-moon"].color = (1, 0.97, 0.92)
        common.node_of(sc.world.node_tree, "BACKGROUND").inputs["Strength"].default_value = 30
    sc.cycles.transparent_max_bounces = 48
    sc.cycles.max_bounces = 5
    sc.cycles.diffuse_bounces = 3
    sc.cycles.sample_clamp_indirect = 3.0
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = 0.0 if args.day else 1.1
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    cam = bpy.data.objects.new("preview-camera", bpy.data.cameras.new("preview-camera"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.sensor_fit = "VERTICAL"
    cam.data.clip_start = 0.02
    cam.data.clip_end = 400
    for v in args.views:
        pos, tgt, fov, w, h = camera(v, show)
        cam.location = pos
        cam.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        cam.data.angle = math.radians(fov)
        sc.render.resolution_x, sc.render.resolution_y = int(w * args.scale), int(h * args.scale)
        sc.render.filepath = os.path.join(args.out or out["previews"], "tree-%s.png" % v)
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)


main()
