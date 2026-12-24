"""Previews of the village from the exported GLB and JSON files, lit and tone mapped like the web page.

blender -b --factory-startup -P render-village.py -- [--root DIR] [--out DIR] [--views NAME ...]
        [--samples 256] [--scale 1.0] [--only sky lamp tree fire] [--linear DIR]
Views: village-from-spawn, village-from-spawn-portrait, village-from-rink, village-from-bonfire, lightmap-check,
       and light:<view> / maps:<view> for one half of the comparison.

Real light: the lamps of blender/village.blend and the strengths of bake-lightmaps.py, tinted with the colours that
src/world/lighting.ts gives to the four lightmaps. Sky, fog, bloom and tone mapping follow src/world/sky.ts,
lighting.ts, village.ts, core/bloom.ts and core/engine.ts. These files are only read.
"""
import argparse
import importlib.util
import json
import math
import os
import re
import sys
import tempfile

import bpy
import numpy as np
import OpenEXR
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common
import groundkit as gk

WEB = os.environ.get("VILLAGE_WEB_SRC", os.path.join(os.path.dirname(common.SRC_ROOT), "src"))
GROUPS = ("sky", "lamp", "tree", "fire")
EYE = 1.45
FOV_WIDE, FOV_TALL = 42, 58                # core/engine.ts
EXPOSURE = math.log2(1 / 0.6)              # three.js divides by 0.6 before the ACES curve; ACES 1.3 of Blender does not
GAIN = (1.8, 1.0, 1.0, 1.0)                # factors on the four colours of world/lighting.ts
VIEWS = {   # position, target, vertical field of view, width, height
    "village-from-spawn": ((-0.8, -13, EYE), (0.3, 0, 3.7), FOV_WIDE, 1920, 1080),
    "village-from-spawn-portrait": ((-0.8, -13, EYE), (-0.2, 0, 4.9), FOV_TALL, 1170, 2532),
    "village-from-rink": ((25.6, -14.2, EYE), (3.0, 3.4, 3.2), FOV_WIDE, 1920, 1080),
    "village-from-bonfire": ((-20.6, -12.4, EYE), (-7.0, 1.6, 2.3), FOV_WIDE, 1920, 1080),
    "lightmap-check": ((-9.4, 2.0, EYE), (-14.6, 14.6, 2.0), 50, 1280, 1100),
    "check-fire": ((-10.6, -5.2, EYE), (-18.4, -9.4, 0.9), 50, 1280, 1100),
    "check-east": ((11.0, 3.6, EYE), (20.0, 12.6, 2.0), 50, 1280, 1100),
}


def module(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


bake = module("bake-lightmaps")


# ---------------------------------------------------------------- values of the web page
def rgb(code):
    return common.srgb_decode(np.array([int(code[i:i + 2], 16) / 255 for i in (0, 2, 4)]))


def web_values():
    def read(*p):
        with open(os.path.join(WEB, *p), encoding="utf-8") as f:
            return f.read()

    def color(text, name):
        m = re.search(name + r":\s*\{\s*value:\s*(?:linear\('#(\w{6})',\s*([\d.]+)\)|new Color\('#(\w{6})'\))", text)
        if not m:
            raise RuntimeError("cannot find " + name)
        return rgb(m[1]) * float(m[2]) if m[1] else rgb(m[3])

    def vector(text, name):
        m = re.search(name + r":\s*\{\s*value:\s*new Vector3\(([^)]*)\)", text)
        return Vector(common.from_three([float(v) for v in m[1].split(",")])).normalized()
    light, sky, village = read("world", "lighting.ts"), read("world", "sky.ts"), read("world", "village.ts")
    out = {g: color(light, n) for g, n in zip(GROUPS, ("uSky", "uLamp", "uTree", "uFire"))}
    out.update(fog=color(light, "uFog"), moon_dir=vector(light, "uMoonDir"), glow_dir=vector(sky, "uGlowDir"), shade=color(village, "uShade"))
    out["density"] = float(re.search(r"uFogDensity:\s*\{\s*value:\s*([\d.]+)", light)[1])
    for n in ("uZenith", "uMiddle", "uHorizon", "uGlow"):
        out[n] = color(sky, n)
    if (out["moon_dir"] - Vector(common.from_three(bake.MOON_DIR)).normalized()).length > 1e-3:
        print("WARNING: uMoonDir differs from the direction used in the bake")
    return out


def dome(web, path, w=8192):
    """The sky of world/sky.ts as a panorama, with its moon and a fixed set of stars."""
    h = w // 2
    lat = ((np.arange(h) + 0.5) / h - 0.5) * math.pi
    lon = (0.5 - (np.arange(w) + 0.5) / w) * 2 * math.pi
    z = np.repeat(np.sin(lat)[:, None], w, 1)
    x, y = np.cos(lat)[:, None] * np.cos(lon), np.cos(lat)[:, None] * np.sin(lon)
    up = np.maximum(z, 0)
    g = web["glow_dir"]
    side = np.maximum(np.cos(lon) * g.x + np.sin(lon) * g.y, 0)[None].repeat(h, 0)
    mix = lambda a, b, t: a + (b - a) * t[..., None]
    c = mix(web["uHorizon"] * 0.55, web["uHorizon"], side)
    c = mix(c, web["uMiddle"], common.smoothstep(0, 0.2, up))
    c = mix(c, web["uZenith"], common.smoothstep(0.1, 0.62, up))
    c = c + web["uGlow"] * (side ** 2.4 * np.exp(-up * 9) * 0.55)[..., None]
    m = web["moon_dir"]
    d = np.tan(np.arccos(np.clip(x * m.x + y * m.y + z * m.z, 0.5, 1))) * 300 / 45
    disc = 1 - common.smoothstep(0.145, 0.155, d)
    c = c + np.array([1, 0.93, 0.8]) * (disc * 1.4 + np.maximum(1 - d, 0) ** 4 * 0.32)[..., None]
    rng = np.random.default_rng([gk.SEED, 950])
    for _ in range(620):
        sz, a, s = rng.uniform(0.16, 1), rng.uniform(0, math.tau), 0.35 + rng.uniform() ** 5 * 2.4
        i, j = (math.asin(sz) / math.pi + 0.5) * h, (0.5 - a / math.tau) % 1 * w
        i0, j0 = int(i), int(j)
        rad = max(s * 0.0024 / 2, 0.0007) * 0.75 * w / math.tau
        ii, jj = np.mgrid[i0 - 6:i0 + 7, j0 - 24:j0 + 25]
        q = np.hypot(ii + 0.5 - i, (jj + 0.5 - j) * math.sqrt(1 - sz * sz)) / max(rad, 0.8)
        light = np.exp(-1.6 * q * q) * min(s, 1.4) * float(common.smoothstep(0.16, 0.5, sz)) * 0.8
        c[np.clip(ii, 0, h - 1), jj % w] += light[..., None] * np.array([1, 0.93, 0.86])
    bake.write_rgb(path, c)


# ---------------------------------------------------------------- scene
def nodes(mat):
    nt = mat.node_tree
    return nt, nt.nodes.new, nt.links.new


def occluded_albedo(mat):
    """Colour times baked cavities, as in world/surface.ts. Returns the colour socket."""
    nt, N, L = nodes(mat)
    bsdf = common.node_of(nt, "BSDF_PRINCIPLED")
    base = bsdf.inputs["Base Color"].links[0].from_socket
    orm = next((n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image and "-orm" in n.image.name), None)
    if orm is None:
        return base
    sep, ao, s = N("ShaderNodeSeparateColor"), N("ShaderNodeMath"), N("ShaderNodeVectorMath")
    ao.operation, s.operation = "MULTIPLY_ADD", "SCALE"
    ao.inputs[1].default_value, ao.inputs[2].default_value = 0.75, 0.25
    L(orm.outputs[0], sep.inputs[0]), L(sep.outputs[0], ao.inputs[0]), L(base, s.inputs[0]), L(ao.outputs[0], s.inputs["Scale"])
    L(s.outputs[0], bsdf.inputs["Base Color"])
    return s.outputs[0]


def glowing(mat, gain, light=None):
    """Light sources: their picture for the camera and mirrors, and the strength of the bake for everything else."""
    nt, N, L = nodes(mat)
    bsdf = common.node_of(nt, "BSDF_PRINCIPLED")
    picture = bsdf.inputs["Emission Color"].links[0].from_socket
    path, seen, em, out = N("ShaderNodeLightPath"), N("ShaderNodeMath"), N("ShaderNodeEmission"), common.node_of(nt, "OUTPUT_MATERIAL")
    seen.operation = "MAXIMUM"
    L(path.outputs["Is Camera Ray"], seen.inputs[0]), L(path.outputs["Is Glossy Ray"], seen.inputs[1])
    a, mix = N("ShaderNodeVectorMath"), N("ShaderNodeMix")
    a.operation = "SCALE"
    a.inputs["Scale"].default_value = gain
    mix.data_type, mix.clamp_result = "RGBA", False
    mix.inputs[6].default_value = (*(light if light is not None else (0, 0, 0)), 1)
    L(picture, a.inputs[0]), L(seen.outputs[0], mix.inputs[0]), L(a.outputs[0], mix.inputs[7])
    L(mix.outputs[2], em.inputs[0]), L(em.outputs[0], out.inputs[0])


def fogged(mat, web, reach=1.0):
    """applyFog() of world/lighting.ts for everything the camera sees. Cut-out leaves stay cut out."""
    nt, N, L = nodes(mat)
    out = common.node_of(nt, "OUTPUT_MATERIAL")
    end = out.inputs["Surface"]
    if end.links[0].from_node.type == "MIX_SHADER" and end.links[0].from_node.inputs[2].links[0].from_node.type == "BSDF_TRANSPARENT":
        end = end.links[0].from_node.inputs[1]                      # leaves of the big tree
    elif end.links[0].from_node.type == "BSDF_PRINCIPLED" and end.links[0].from_node.inputs["Alpha"].is_linked:
        bsdf = end.links[0].from_node                               # leaves of the forest
        cut, clear = N("ShaderNodeMixShader"), N("ShaderNodeBsdfTransparent")
        alpha = bsdf.inputs["Alpha"].links[0]
        L(alpha.from_socket, cut.inputs[0]), L(clear.outputs[0], cut.inputs[1]), L(bsdf.outputs[0], cut.inputs[2]), L(cut.outputs[0], end)
        nt.links.remove(bsdf.inputs["Alpha"].links[0])
        bsdf.inputs["Alpha"].default_value = 1.0
        end = cut.inputs[2]
    surface = end.links[0].from_socket

    def calc(op, a, b):
        n = N("ShaderNodeMath")
        n.operation = op
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        return n.outputs[0]
    far, ray, em, mix = N("ShaderNodeCameraData"), N("ShaderNodeLightPath"), N("ShaderNodeEmission"), N("ShaderNodeMixShader")
    thick = calc("POWER", calc("MULTIPLY", far.outputs["View Distance"], web["density"] * reach), 1.35)
    amount = calc("SUBTRACT", 1.0, calc("POWER", math.e, calc("MULTIPLY", thick, -1.0)))
    em.inputs[0].default_value = (*web["fog"], 1)
    mat.cycles.emission_sampling = "NONE" if not mat.name.startswith("glow") else mat.cycles.emission_sampling
    L(calc("MULTIPLY", amount, ray.outputs["Is Camera Ray"]), mix.inputs[0]), L(surface, mix.inputs[1]), L(em.outputs[0], mix.inputs[2]), L(mix.outputs[0], end)


def mountains(ob, web):
    """mountainMaterial() of world/village.ts, haze included."""
    ob.data.materials[0] = m = bpy.data.materials.new("mountains")
    nt, N, L = nodes(m)
    nt.nodes.clear()
    geo, col, sep = N("ShaderNodeNewGeometry"), N("ShaderNodeVertexColor"), N("ShaderNodeSeparateXYZ")
    col.layer_name = ob.data.color_attributes[0].name
    d = Vector((web["moon_dir"].x, web["moon_dir"].y, web["moon_dir"].z * 0.45)).normalized()
    dot, top, power, light = N("ShaderNodeVectorMath"), N("ShaderNodeMath"), N("ShaderNodeMath"), N("ShaderNodeMath")
    dot.operation, top.operation, power.operation, light.operation = "DOT_PRODUCT", "MAXIMUM", "POWER", "MULTIPLY_ADD"
    dot.inputs[1].default_value, top.inputs[1].default_value, power.inputs[1].default_value = d, 0, 1.4
    light.inputs[1].default_value, light.inputs[2].default_value = 0.95, 0.34
    L(geo.outputs["Normal"], dot.inputs[0]), L(dot.outputs["Value"], top.inputs[0]), L(top.outputs[0], power.inputs[0]), L(power.outputs[0], light.inputs[0])
    a, b = N("ShaderNodeVectorMath"), N("ShaderNodeVectorMath")
    a.operation, b.operation = "MULTIPLY", "SCALE"
    a.inputs[1].default_value = web["shade"]
    L(col.outputs[0], a.inputs[0]), L(a.outputs[0], b.inputs[0]), L(light.outputs[0], b.inputs["Scale"])
    haze, mix = N("ShaderNodeMapRange"), N("ShaderNodeMix")
    haze.interpolation_type = "SMOOTHSTEP"
    for k, v in (("From Min", -4), ("From Max", 30), ("To Min", 0.90), ("To Max", 0.16)):
        haze.inputs[k].default_value = v
    L(geo.outputs["Position"], sep.inputs[0]), L(sep.outputs[2], haze.inputs["Value"])
    mix.data_type = "RGBA"
    mix.inputs[7].default_value = (*web["fog"], 1)
    em, out = N("ShaderNodeEmission"), N("ShaderNodeOutputMaterial")
    L(haze.outputs[0], mix.inputs[0]), L(b.outputs[0], mix.inputs[6]), L(mix.outputs[2], em.inputs[0]), L(em.outputs[0], out.inputs[0])
    ob.visible_diffuse = False


def flame():
    """Stand-in for the animated fire of the web page: soft tongues, bright inside and clear at the rim."""
    m = bpy.data.materials.new("flame")
    nt, N, L = nodes(m)
    nt.nodes.clear()
    co, sep, face = N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ"), N("ShaderNodeLayerWeight")
    face.inputs["Blend"].default_value = 0.5
    ramp, noise = N("ShaderNodeValToRGB"), N("ShaderNodeTexNoise")
    e = ramp.color_ramp.elements
    e.new(0.35), e.new(0.7)
    for k, (p, c) in zip(e, ((0.0, (1, 0.50, 0.12)), (0.35, (1, 0.36, 0.055)), (0.7, (1, 0.17, 0.016)), (1.0, (0.8, 0.06, 0.004)))):
        k.position, k.color = p, (*c, 1)
    noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = 3.2, 3
    L(co.outputs["Generated"], sep.inputs[0]), L(sep.outputs[2], ramp.inputs[0]), L(co.outputs["Object"], noise.inputs["Vector"])

    def calc(op, a, b):
        n = N("ShaderNodeMath")
        n.operation = op
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        return n.outputs[0]
    core = calc("POWER", calc("SUBTRACT", 1.0, face.outputs["Facing"]), 2.2)
    fade = calc("POWER", calc("SUBTRACT", 1.0, sep.outputs[2]), 0.8)
    root = calc("MINIMUM", calc("MULTIPLY", sep.outputs[2], 5.0), 1.0)
    body = calc("MULTIPLY", calc("MULTIPLY", core, calc("MULTIPLY", fade, root)), calc("MULTIPLY", noise.outputs[0], 1.7))
    em, clear, mix, out = N("ShaderNodeEmission"), N("ShaderNodeBsdfTransparent"), N("ShaderNodeMixShader"), N("ShaderNodeOutputMaterial")
    L(ramp.outputs[0], em.inputs[0]), L(calc("ADD", calc("MULTIPLY", body, 1.6), 1.5), em.inputs[1])
    L(calc("MINIMUM", calc("MULTIPLY", body, 1.5), 0.94), mix.inputs[0]), L(clear.outputs[0], mix.inputs[1]), L(em.outputs[0], mix.inputs[2]), L(mix.outputs[0], out.inputs[0])
    rng = np.random.default_rng([gk.SEED, 960])
    for i in range(11):
        a, far = i * 2.4, 0.0 if i == 0 else rng.uniform(0.07, 0.24)
        tall, wide = (1.05, 0.20) if i == 0 else (rng.uniform(0.42, 0.85) * (1.15 - far), rng.uniform(0.085, 0.14))
        z = np.linspace(0, 1, 22)
        r = wide * np.sin(np.pi * np.clip(z * 0.93 + 0.07, 0, 1) ** 0.62) ** 0.9 * (1 - 0.35 * z) + 0.001
        V, F, _ = gk.lathe(np.stack([r, z * tall], -1), 18)
        t = V[:, 2] / tall
        ph = rng.uniform(0, math.tau, 2)
        V[:, 0] += 0.055 * t * np.sin(5.2 * t + ph[0]) - 0.35 * far * math.cos(a) * t
        V[:, 1] += 0.055 * t * np.sin(4.6 * t + ph[1]) - 0.35 * far * math.sin(a) * t
        ob = common.mesh_object("flame", V, F, material=m)
        ob.location = (gk.FIRE[0] + far * math.cos(a), gk.FIRE[1] + far * math.sin(a), 0.16)
        ob.visible_shadow = ob.visible_diffuse = False


def load(root):
    ex = os.path.join(root, "export")
    common.reset_scene()
    village = bake.import_glb(os.path.join(ex, "village.glb"))
    tree = bake.import_glb(os.path.join(ex, "tree.glb"))
    bpy.data.objects.remove(tree.pop("tree-foliage-lod1"))
    leaf = tree["tree-foliage"]
    # the shader of render-tree.py without running that script
    with open(os.path.join(HERE, "render-tree.py"), encoding="utf-8") as f:
        src = f.read().rsplit("\nmain()", 1)[0]
    space = {"__file__": os.path.join(HERE, "render-tree.py"), "__name__": "render_tree"}
    exec(compile(src, "render-tree.py", "exec"), space)
    space["preview_foliage"](leaf.data.materials[0], leaf.data.color_attributes[0].name)
    wood = bake.import_glb(os.path.join(ex, "forest.glb"))
    with open(os.path.join(ex, "forest.json"), encoding="utf-8") as f:
        for it in json.load(f):
            ob = bpy.data.objects.new("forest", wood["forest-tree-" + it["variant"]].data)
            ob.location, ob.rotation_euler[2], ob.scale = common.from_three(it["p"]), it["ry"], [it["s"]] * 3
            bpy.context.scene.collection.objects.link(ob)
    for ob in wood.values():
        bpy.data.objects.remove(ob)
    return village, tree


def real_light(root, web, only, village):
    """The lights of the bake with the colours of the web page."""
    with bpy.data.libraries.load(os.path.join(root, "blender", "village.blend")) as (src, dst):
        dst.objects = [n for n in src.objects if n.startswith("light-")]
    for ob in dst.objects:
        bpy.context.scene.collection.objects.link(ob)
    groups = bake.lights(os.path.join(root, "export"))
    for g, obs in groups.items():
        for data in {ob.data for ob in obs}:
            peak = float(web[g].max())
            data.color = [float(v) for v in web[g] / peak]
            data.energy = data.energy * peak if g in only else 0.0
        for ob in obs:
            ob.hide_render = g not in only
            ob.visible_camera = ob.visible_glossy = False
    village["emissive-lamps"].visible_shadow = False


def world(web, only, work, lit):
    w = bpy.data.worlds.new("dusk")
    bpy.context.scene.world = w
    nt = w.node_tree
    N, L = nt.nodes.new, nt.links.new
    bg = common.node_of(nt, "BACKGROUND")
    path = os.path.join(work, "dome.exr")
    dome(web, path)
    env = N("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(path)
    env.image.colorspace_settings.name = "Linear Rec.709"
    tc, sep, up, s = N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ"), N("ShaderNodeMath"), N("ShaderNodeVectorMath")
    up.operation, up.use_clamp, s.operation = "MULTIPLY_ADD", True, "SCALE"
    up.inputs[1].default_value, up.inputs[2].default_value = 1 - bake.SKY_HORIZON, bake.SKY_HORIZON
    s.inputs[0].default_value = web["sky"] * bake.SKY_STRENGTH * (lit and "sky" in only)
    L(tc.outputs["Generated"], sep.inputs[0]), L(sep.outputs[2], up.inputs[0]), L(up.outputs[0], s.inputs["Scale"])
    ray, seen, mix = N("ShaderNodeLightPath"), N("ShaderNodeMath"), N("ShaderNodeMix")
    seen.operation = "MAXIMUM"
    L(ray.outputs["Is Camera Ray"], seen.inputs[0]), L(ray.outputs["Is Glossy Ray"], seen.inputs[1])
    mix.data_type = "RGBA"
    L(seen.outputs[0], mix.inputs[0]), L(s.outputs[0], mix.inputs[6]), L(env.outputs[0], mix.inputs[7])
    L(mix.outputs[2], bg.inputs[0])


def bulbs(root, web):
    """What the eye sees of the tree lights. Their light comes from the point lights inside."""
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.026)
    src = bpy.context.object
    me = src.data
    bpy.data.objects.remove(src)
    m = bake.plain("bulb", 1.0, 5.5)
    common.node_of(m.node_tree, "EMISSION").inputs[0].default_value = (1.0, 0.50, 0.17, 1)
    me.materials.append(m)
    with open(os.path.join(root, "export", "tree-anchors.json"), encoding="utf-8") as f:
        for p in json.load(f)["lights"]:
            ob = bpy.data.objects.new("bulb", me)
            ob.location = common.from_three(p)
            ob.visible_shadow = ob.visible_diffuse = False
            bpy.context.scene.collection.objects.link(ob)


def mapped(mat, albedo, atlas, only, web, folder):
    """Colour times lightmaps and nothing else."""
    nt, N, L = nodes(mat)
    uv = N("ShaderNodeUVMap")
    uv.uv_map = "UVMap.001"
    total = None
    for g in only:
        t, sep, s = N("ShaderNodeTexImage"), N("ShaderNodeSeparateColor"), N("ShaderNodeVectorMath")
        t.image = bpy.data.images.load(os.path.join(folder, f"{atlas}-{g}.exr"), check_existing=True)
        t.image.colorspace_settings.name = "Non-Color"
        t.extension, s.operation = "EXTEND", "SCALE"
        s.inputs[0].default_value = web[g]
        L(uv.outputs[0], t.inputs[0]), L(t.outputs[0], sep.inputs[0]), L(sep.outputs[0], s.inputs["Scale"])
        if total is None:
            total = s.outputs[0]
        else:
            a = N("ShaderNodeVectorMath")
            L(total, a.inputs[0]), L(s.outputs[0], a.inputs[1])
            total = a.outputs[0]
    a, em = N("ShaderNodeVectorMath"), N("ShaderNodeEmission")
    a.operation = "MULTIPLY"
    L(total, a.inputs[0]), L(albedo, a.inputs[1]), L(a.outputs[0], em.inputs[0]), L(em.outputs[0], common.node_of(nt, "OUTPUT_MATERIAL").inputs[0])


def prepare(root, web, only, work, maps):
    """maps: False for real light, True for lightmaps alone."""
    village, tree = load(root)
    eaves = web["lamp"] * bake.EAVES_GAIN * bake.bulb_level() if "lamp" in only and not maps else None
    done = {}
    for name, ob in village.items():
        if ob.type != "MESH":
            continue
        if name == "backdrop-mountains":
            mountains(ob, web)
            continue
        # objects share materials: every use gets its own copy
        old = ob.data.materials[0]
        atlas = "buildings" if name.startswith("static-buildings-") else "terrain" if name.startswith(("static-terrain-", "rink-ice")) else ""
        kind = name if name.startswith("emissive-") else atlas
        if (old.name, kind) not in done:
            m = done[old.name, kind] = old.copy()
            if name.startswith("emissive-"):
                glowing(m, 1.7 if name == "emissive-windows" else 3.4, eaves if name == "emissive-eaves" else None)
            else:
                albedo = occluded_albedo(m)
                if maps and atlas:
                    mapped(m, albedo, atlas, only, web, os.path.join(root, "bakes"))
        ob.data.materials[0] = done[old.name, kind]
        if name in ("emissive-windows", "emissive-lamps"):
            ob.visible_diffuse = False
    world(web, only, work, not maps)
    if not maps:
        real_light(root, web, only, village)
    for m in {s.material for ob in bpy.data.objects if ob.type == "MESH" and ob.name.split(".")[0] != "backdrop-mountains" for s in ob.material_slots}:
        fogged(m, web, 0.7 if m.name.startswith("glow") else 1.0)
    bulbs(root, web)
    flame()
    sc = common.setup_cycles(64, 100, 100)
    c = sc.cycles
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transparent_max_bounces = 6, 4, 3, 48
    c.sample_clamp_indirect, c.caustics_reflective, c.caustics_refractive = 4.0, False, False
    if maps:
        c.max_bounces = 0
    cam = bpy.data.objects.new("preview-camera", bpy.data.cameras.new("preview-camera"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.sensor_fit, cam.data.clip_start, cam.data.clip_end = "VERTICAL", 0.05, 900


# ---------------------------------------------------------------- picture
def shoot(view, samples, scale, work):
    """Render to linear colour, first row on top."""
    sc, cam = bpy.context.scene, bpy.context.scene.camera
    pos, target, fov, w, h = VIEWS[view]
    cam.location = pos
    cam.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    cam.data.angle = math.radians(fov)
    r = sc.render
    r.resolution_x, r.resolution_y = round(w * scale), round(h * scale)
    sc.cycles.samples = samples
    f = r.image_settings
    f.media_type = "MULTI_LAYER_IMAGE"
    f.file_format, f.color_depth = "OPEN_EXR_MULTILAYER", "32"
    r.filepath = os.path.join(work, "view.exr")
    bpy.ops.render.render(write_still=True)
    with OpenEXR.File(r.filepath, separate_channels=True) as x:
        ch = {k: np.array(v.pixels, np.float64) for part in x.parts for k, v in part.channels.items() if ".Combined." in k}
    return np.stack([next(v for k, v in ch.items() if k.endswith("." + c)) for c in "RGB"], -1)


def resize(a, h, w):
    y = np.clip((np.arange(h) + 0.5) * a.shape[0] / h - 0.5, 0, a.shape[0] - 1)
    x = np.clip((np.arange(w) + 0.5) * a.shape[1] / w - 0.5, 0, a.shape[1] - 1)
    y0, x0 = y.astype(int), x.astype(int)
    y1, x1 = np.minimum(y0 + 1, a.shape[0] - 1), np.minimum(x0 + 1, a.shape[1] - 1)
    fy, fx = (y - y0)[:, None, None], (x - x0)[None, :, None]
    return (a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx) * (1 - fy) + (a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx) * fy


def blur(a):
    for ax in (0, 1):
        n = a.shape[ax]
        i = np.arange(n)
        a = (np.take(a, np.maximum(i - 1, 0), ax) + 2 * a + np.take(a, np.minimum(i + 1, n - 1), ax)) / 4
    return a


def finish(c):
    """Bloom and vignette of core/bloom.ts."""
    h, w = c.shape[:2]
    peak = c.max(-1, keepdims=True)
    level, levels = c * np.maximum(peak - 0.9, 0) / np.maximum(peak, 1e-4), []
    for i in range(5):                                         # sizes of a 1.5x display of about 900 lines
        k = 2 ** (i + 1) * max(h, 1) / 1300
        level = blur(resize(blur(level), max(2, round(h / k)), max(2, round(w / k))))
        levels.append(np.minimum(level, 24))
    glow = levels[-1]
    for a in levels[-2::-1]:
        glow = a + blur(resize(glow, *a.shape[:2]))
    c = c + 0.16 * resize(glow, h, w)
    x, y = np.meshgrid((np.arange(w) + 0.5) / w - 0.5, (np.arange(h) + 0.5) / h - 0.5)
    return c * (1 - 0.42 * common.smoothstep(0.18, 0.62, (x * x + y * y) * 1.6))[..., None]


def develop(color, path):
    """Linear picture, first row on top, through ACES 1.3 into an 8 bit PNG."""
    h, w = color.shape[:2]
    im = bpy.data.images.new("develop", w, h, float_buffer=True)
    im.colorspace_settings.name = "Linear Rec.709"
    im.pixels.foreach_set(np.concatenate([color[::-1], np.ones((h, w, 1))], -1).astype(np.float32).ravel())
    im.update()
    sc = bpy.data.scenes.new("develop")
    sc.display_settings.display_device = "sRGB"
    v, f = sc.view_settings, sc.render.image_settings
    v.view_transform, v.exposure, v.gamma = "ACES 1.3", EXPOSURE, 1.0
    f.file_format, f.color_mode, f.color_depth, f.compression = "PNG", "RGB", "8", 90
    im.save_render(path, scene=sc)
    bpy.data.scenes.remove(sc)
    bpy.data.images.remove(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--out")
    ap.add_argument("--views", nargs="+", default=[v for v in VIEWS if v.startswith("village-")] + ["lightmap-check"])
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--only", nargs="+", default=list(GROUPS), choices=GROUPS)
    ap.add_argument("--gain", nargs=4, type=float, default=GAIN, metavar=("SKY", "LAMP", "TREE", "FIRE"), help="factors on the colours of lighting.ts")
    ap.add_argument("--clear", action="store_true", help="no fog, for comparing brightness")
    ap.add_argument("--linear", help="folder for the linear pictures before bloom (.npy)")
    args = ap.parse_args(common.script_args())
    root = os.path.abspath(args.root or common.SRC_ROOT)
    out = os.path.abspath(args.out or os.path.join(root, "previews"))
    os.makedirs(out, exist_ok=True)
    web = web_values()
    for g, k in zip(GROUPS, args.gain):
        web[g] = web[g] * k
    if args.clear:
        web["density"] = 0.0
    jobs = []                                                 # (lightmaps?, camera, file)
    for v in args.views:
        half, _, cam = v.rpartition(":")
        if v == "lightmap-check":
            jobs += [(True, v, "maps"), (False, v, "light")]
        else:
            jobs.append((half == "maps", cam, v.replace(":", "-")))
    halves = {}
    with tempfile.TemporaryDirectory() as work:
        for maps in (False, True):
            todo = [j for j in jobs if j[0] == maps]
            if not todo:
                continue
            prepare(root, web, args.only, work, maps)
            for _, cam, name in todo:
                color = shoot(cam, 32 if maps else args.samples, args.scale, work)
                if args.linear:
                    os.makedirs(args.linear, exist_ok=True)
                    np.save(os.path.join(args.linear, name + ".npy"), color.astype(np.float32))
                picture = finish(color)
                if cam == "lightmap-check" and name in ("maps", "light"):
                    halves[name] = picture
                else:
                    develop(picture, os.path.join(out, name + ".png"))
                    print("rendered", name, flush=True)
    if halves:                                                # left: lightmaps alone, right: real light
        gap = np.zeros((halves["maps"].shape[0], max(2, round(12 * args.scale)), 3))
        develop(np.concatenate([halves["maps"], gap, halves["light"]], 1), os.path.join(out, "lightmap-check.png"))
        print("rendered lightmap-check", flush=True)


if __name__ == "__main__":
    main()
