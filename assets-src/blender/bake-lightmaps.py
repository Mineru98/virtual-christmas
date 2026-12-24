"""Bake the eight lightmaps of the village: terrain and buildings, each for sky, lamp, tree and fire.

blender -b --factory-startup -P bake-lightmaps.py -- [--root DIR] [--out DIR] [--size 2048] [--samples 256]
        [--groups sky lamp tree fire] [--atlases terrain buildings]
Reads  blender/village.blend, export/tree.glb, tree-anchors.json, forest.glb, forest.json
Writes <atlas>-<group>.exr (half float, one channel Y, ZIP, linear) and lightmaps.json to <root>/bakes or --out.

Every light is white. A texel holds the outgoing radiance of a white matt surface: irradiance / pi, in Blender units.
Colour, size and samples aside nothing depends on the arguments, so a small test shows the brightness of the final maps.
Every texel is baked as OVER x OVER smaller ones. Points buried in snow or timber are found by the share of back faces
they see. They take their light from the nearest open texels of the same chart and never darken a visible edge.
"""
import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time

import bpy
import numpy as np
import OpenEXR
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import lightmapuv
import materials

GROUPS = ("sky", "lamp", "tree", "fire")
ATLASES = {"terrain": ("static-terrain-", "rink-ice"), "buildings": ("static-buildings-",)}
OVER = 2                                   # texels are split this often in both directions
ENOUGH = 0.25 * OVER ** 2                  # open part of a texel, in parts, below which its neighbours replace it

# ---- light, white, the same for tests and final maps
MOON_DIR = (-0.45, 0.62, 0.64)             # towards the moon in three.js axes: uMoonDir of src/world/lighting.ts
MOON_ANGLE = 8.0                           # degrees, soft shadows
MOON_SHARE, SKY_SHARE = 0.30, 0.70         # of the light on open flat ground, which is 1.0 in the sky maps
SKY_HORIZON = 0.30                         # radiance at the horizon relative to the zenith
BULB_WATTS, BULB_RADIUS = 4.0, 0.03        # one bulb of the tree
EAVES_GAIN = 28.0                          # emission of the light strings, see render-buildings.py
FOLIAGE_CUTOFF, FOREST_CUTOFF = 0.5, 0.42


# ---------------------------------------------------------------- scene
def gray(nt, color, low=0.05, high=0.88):
    """Luminance of a colour socket, kept away from pure black so that the light can be divided out again."""
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(color, bw.inputs[0])
    clamp = nt.nodes.new("ShaderNodeClamp")
    clamp.inputs["Min"].default_value, clamp.inputs["Max"].default_value = low, high
    nt.links.new(bw.outputs[0], clamp.inputs[0])
    return clamp.outputs[0]


def texture(nt, image, layer):
    uv, tex = nt.nodes.new("ShaderNodeUVMap"), nt.nodes.new("ShaderNodeTexImage")
    uv.uv_map, tex.image = layer, image
    nt.links.new(uv.outputs[0], tex.inputs[0])
    return tex


def matt(mat):
    """Replace a village material by a matt grey one of the same lightness. Normal maps and gloss belong to the web."""
    nt = mat.node_tree
    image = next(n.image for n in nt.nodes if n.type == "TEX_IMAGE" and n.image.name.split(".")[0].endswith("-color"))
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    col, mix = N("ShaderNodeVertexColor"), N("ShaderNodeMix")
    col.layer_name = materials.COL
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    L(texture(nt, image, "uv0").outputs[0], mix.inputs[6]), L(col.outputs[0], mix.inputs[7])
    bsdf, out = N("ShaderNodeBsdfDiffuse"), N("ShaderNodeOutputMaterial")
    L(gray(nt, mix.outputs[2]), bsdf.inputs[0]), L(bsdf.outputs[0], out.inputs[0])


def leaves(mat, cutoff):
    """Alpha tested, thin, a third of the light shines through."""
    nt = mat.node_tree
    image = next(n.image for n in nt.nodes if n.type == "TEX_IMAGE" and "color" in n.image.name)
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    tex = N("ShaderNodeTexImage")
    tex.image = image
    image.alpha_mode = "CHANNEL_PACKED"
    tone = gray(nt, tex.outputs[0])
    front, back, both = N("ShaderNodeBsdfDiffuse"), N("ShaderNodeBsdfTranslucent"), N("ShaderNodeMixShader")
    L(tone, front.inputs[0]), L(tone, back.inputs[0])
    both.inputs[0].default_value = 0.3
    L(front.outputs[0], both.inputs[1]), L(back.outputs[0], both.inputs[2])
    cut, clear, end, out = N("ShaderNodeMath"), N("ShaderNodeBsdfTransparent"), N("ShaderNodeMixShader"), N("ShaderNodeOutputMaterial")
    cut.operation = "LESS_THAN"
    cut.inputs[1].default_value = cutoff
    L(tex.outputs["Alpha"], cut.inputs[0]), L(cut.outputs[0], end.inputs[0])
    L(both.outputs[0], end.inputs[1]), L(clear.outputs[0], end.inputs[2]), L(end.outputs[0], out.inputs[0])


def plain(name, tone, glow=0.0):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if glow:
        s = nt.nodes.new("ShaderNodeEmission")
        s.inputs[1].default_value = glow
    else:
        s = nt.nodes.new("ShaderNodeBsdfDiffuse")
        s.inputs[0].default_value = (tone, tone, tone, 1)
    nt.links.new(s.outputs[0], out.inputs[0])
    return m


def import_glb(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    return {o.name.split(".")[0]: o for o in bpy.data.objects if o not in before}


def surroundings(export):
    """The tree on the plaza and the forest. They cast shadows and receive no lightmap."""
    tree = import_glb(os.path.join(export, "tree.glb"))
    bpy.data.objects.remove(tree.pop("tree-foliage-lod1"))
    for name, ob in tree.items():
        for m in ob.data.materials:
            if name == "tree-foliage":
                leaves(m, FOLIAGE_CUTOFF)
        if name != "tree-foliage":
            ob.data.materials.clear()
            ob.data.materials.append(plain(name, 0.12 if name == "tree-trunk" else 0.35))
    wood = import_glb(os.path.join(export, "forest.glb"))
    for m in {m for ob in wood.values() for m in ob.data.materials}:
        leaves(m, FOREST_CUTOFF)
    obs = list(tree.values())
    with open(os.path.join(export, "forest.json"), encoding="utf-8") as f:
        for it in json.load(f):
            ob = bpy.data.objects.new("forest", wood["forest-tree-" + it["variant"]].data)
            ob.location, ob.rotation_euler[2], ob.scale = common.from_three(it["p"]), it["ry"], [it["s"]] * 3
            bpy.context.scene.collection.objects.link(ob)
            obs.append(ob)
    for ob in wood.values():
        bpy.data.objects.remove(ob)
    return obs


def bulb_level():
    """Brightest channel of the bulb picture, the counterpart of the strongest channel of a coloured light."""
    im = common.read_image(os.path.join(materials.TEXTURES, "glow", "glow-emissive.png"))
    x, y, w, h = materials.GLOW_LAYOUT["bulb"][:4]
    return float(common.srgb_decode(im[y:y + h, x:x + w, :3]).max(-1).mean())


def lights(export):
    """Group -> objects that are switched on only for that group."""
    out = {g: [] for g in GROUPS}
    for ob in bpy.data.objects:
        if ob.type == "LIGHT":
            ob.data.color = (1, 1, 1)
            if ob.name.startswith(("light-window-", "light-porch-", "light-lamp-")):
                out["lamp"].append(ob)
            elif ob.name == "light-fire":
                out["fire"].append(ob)
            else:
                raise RuntimeError("unknown light " + ob.name)
    link = bpy.context.scene.collection.objects.link
    moon = bpy.data.lights.new("moon", "SUN")
    d = Vector(common.from_three(MOON_DIR)).normalized()
    moon.energy, moon.angle = MOON_SHARE * math.pi / d.z, math.radians(MOON_ANGLE)
    ob = bpy.data.objects.new("moon", moon)
    ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    link(ob)
    out["sky"].append(ob)
    bulb = bpy.data.lights.new("tree-bulb", "POINT")
    bulb.energy, bulb.shadow_soft_size = BULB_WATTS, BULB_RADIUS
    with open(os.path.join(export, "tree-anchors.json"), encoding="utf-8") as f:
        for p in json.load(f)["lights"]:
            ob = bpy.data.objects.new("tree-bulb", bulb)
            ob.location = common.from_three(p)
            link(ob)
            out["tree"].append(ob)
    return out


def world():
    """White sky, bright above and dim at the horizon. Returns the background node."""
    w = bpy.data.worlds.new("bake-sky")
    bpy.context.scene.world = w
    nt = w.node_tree
    bg = common.node_of(nt, "BACKGROUND")
    N, L = nt.nodes.new, nt.links.new
    tc, sep, up = N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ"), N("ShaderNodeMath")
    L(tc.outputs["Generated"], sep.inputs[0])
    up.operation, up.use_clamp = "MULTIPLY_ADD", True
    up.inputs[1].default_value, up.inputs[2].default_value = 1 - SKY_HORIZON, SKY_HORIZON
    L(sep.outputs[2], up.inputs[0]), L(up.outputs[0], bg.inputs[0])
    return bg


SKY_STRENGTH = SKY_SHARE / (SKY_HORIZON + (1 - SKY_HORIZON) * 2 / 3)      # open flat ground receives SKY_SHARE


def join(prefixes, name):
    """One mesh per atlas, so that every map needs a single bake."""
    obs = sorted((o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith(prefixes)), key=lambda o: o.name)
    with bpy.context.temp_override(active_object=obs[0], object=obs[0], selected_objects=obs, selected_editable_objects=obs):
        bpy.ops.object.join()
    obs[0].name = name
    return obs[0]


# ---------------------------------------------------------------- baking
def bake(ob, size, kind, **kw):
    """Bake one pass of the object. Returns (size, size, 3), row 0 at v = 0, and the mask of the baked texels."""
    im = bpy.data.images.new("bake", size, size, float_buffer=True, is_data=True)
    im.pixels.foreach_set(np.full(size * size * 4, -1.0, np.float32))
    for m in ob.data.materials:
        n = m.node_tree.nodes.new("ShaderNodeTexImage")
        n.name, n.image = "bake-target", im
        m.node_tree.nodes.active = n
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    if bpy.ops.object.bake(type=kind, use_clear=False, margin=0, uv_layer="lightmap", target="IMAGE_TEXTURES", **kw) != {"FINISHED"}:
        raise RuntimeError("bake failed")
    a = np.empty(size * size * 4, np.float32)
    im.pixels.foreach_get(a)
    for m in ob.data.materials:
        m.node_tree.nodes.remove(m.node_tree.nodes["bake-target"])
    bpy.data.images.remove(im)
    a = a.reshape(size, size, 4)[..., :3]
    return a, a[..., 0] > -0.99 if kind != "NORMAL" else (a != -1).any(-1)


def buried(ob, size, samples, hidden):
    """Share of the view of every texel that ends on the back of a face: 0 in the open, 1 inside something solid."""
    m = bpy.data.materials.new("buried")
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    geo, d, e, mix, out = N("ShaderNodeNewGeometry"), N("ShaderNodeBsdfDiffuse"), N("ShaderNodeEmission"), N("ShaderNodeMixShader"), N("ShaderNodeOutputMaterial")
    d.inputs[0].default_value = (1, 1, 1, 1)
    L(geo.outputs["Backfacing"], mix.inputs[0]), L(d.outputs[0], mix.inputs[1]), L(e.outputs[0], mix.inputs[2]), L(mix.outputs[0], out.inputs[0])
    m.cycles.emission_sampling = "NONE"
    sc, layer = bpy.context.scene, bpy.context.view_layer
    old = [(o, [s.material for s in o.material_slots]) for o in sc.objects if o.type == "MESH" and o not in hidden]
    for o, _ in old:
        for s in o.material_slots:
            s.material = m
    state = [(o, o.hide_render) for o in hidden]
    for o in hidden:
        o.hide_render = True
    # the same material sits in every slot, a single target node is enough
    keep = sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.samples
    sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.samples = 1, 1, samples
    slots = ob.data.materials
    names = [s for s in slots]
    ob.data.materials.clear()
    ob.data.materials.append(m)
    index = np.empty(len(ob.data.polygons), np.int32)
    ob.data.polygons.foreach_get("material_index", index)
    ob.data.polygons.foreach_set("material_index", np.zeros(len(index), np.int32))
    layer.update()
    a, _ = bake(ob, size, "DIFFUSE", pass_filter={"DIRECT", "INDIRECT"})
    ob.data.materials.clear()
    for s in names:
        ob.data.materials.append(s)
    ob.data.polygons.foreach_set("material_index", index)
    for o, ms in old:
        for s, x in zip(o.material_slots, ms):
            s.material = x
    for o, h in state:
        o.hide_render = h
    sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.samples = keep
    bpy.data.materials.remove(m)
    layer.update()
    return a.mean(-1)


# ---------------------------------------------------------------- texels
def soup(ob):
    me = ob.data
    me.calc_loop_triangles()
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers["lightmap"].uv.foreach_get("vector", uv)
    t = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("loops", t)
    return uv.reshape(-1, 2).astype(float)[t].reshape(-1, 3, 2)


def labels(tri, size):
    """Chart number of every texel that its chart touches, -1 elsewhere."""
    out = np.full((size, size), -1, np.int32)
    piece = lightmapuv.islands(tri)
    for grow in (0.5, 0.0):                           # texels whose centre is covered have the last word
        for t, p in zip(tri * size, piece):
            r = lightmapuv.raster(t, size, size, grow)
            if r:
                out[r[0], r[1]][r[2]] = p
    return out


def shrink(a, k):
    h, w = a.shape[0] // k, a.shape[1] // k
    return a.reshape(h, k, w, k, *a.shape[2:]).sum((1, 3))


def spread(value, known, label):
    """Fill unknown texels of a chart from the known ones around them, ring by ring."""
    size = known.shape[0]
    v = np.pad(value, ((1, 1), (1, 1), (0, 0))).reshape(-1, value.shape[2])
    k = np.pad(known, 1).reshape(-1)
    l = np.pad(label, 1, constant_values=-2).reshape(-1)
    step = np.array([-1, 1, -size - 2, size + 2, -size - 3, -size - 1, size + 1, size + 3])
    todo = np.nonzero(~k & (l >= 0))[0]
    while len(todo):
        near = todo[:, None] + step
        ok = k[near] & (l[near] == l[todo][:, None])
        n = ok.sum(1)
        hit = n > 0
        if not hit.any():
            break
        w = ok[hit][..., None]
        v[todo[hit]] = (v[near[hit]] * w).sum(1) / n[hit][:, None]
        k[todo[hit]] = True
        todo = todo[~hit]
    s = slice(1, -1)
    return v.reshape(size + 2, size + 2, -1)[s, s], k.reshape(size + 2, size + 2)[s, s]


def margin(value, known):
    """Colour the empty texels from their surroundings, near ones first, so that smaller mip levels stay clean."""
    levels = [(value * known[..., None], known.astype(np.float32))]
    while levels[-1][1].shape[0] > 1:
        v, w = levels[-1]
        sv, sw = shrink(v, 2), shrink(w, 2)
        full = np.maximum(sw, 1e-9)
        levels.append((sv / full[..., None] * (sw > 0)[..., None], (sw > 0).astype(np.float32)))
    out = levels[-1][0]
    for v, w in levels[-2::-1]:
        out = np.where(w[..., None] > 0, v, out.repeat(2, 0).repeat(2, 1))
    return out


# ---------------------------------------------------------------- files
def write_exr(path, a):
    """a: (h, w), row 0 at v = 0. The first line of the file is the top of the picture, v = 1."""
    a = np.clip(a, 0, 65000).astype(np.float16)[::-1]
    OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, {"Y": np.ascontiguousarray(a)}).write(path)


def write_rgb(path, a):
    a = np.ascontiguousarray(a.astype(np.float32)[::-1])
    OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, {"RGB": a}).write(path)


def denoise(value, normal, label, work):
    """Open Image Denoise through the compositor. Charts have their own guide colour, so light does not run across them."""
    size = value.shape[0]
    rng = np.random.default_rng(7)
    tone = rng.uniform(0.15, 0.9, (label.max() + 2, 3))
    paths = [os.path.join(work, n) for n in ("noisy.exr", "normal.exr", "albedo.exr")]
    for p, a in zip(paths, (np.repeat(value[..., None], 3, -1), normal, tone[label])):
        write_rgb(p, a)
    sc = bpy.data.scenes.new("denoise")
    cam = bpy.data.objects.new("denoise", bpy.data.cameras.new("denoise"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.render.resolution_x = sc.render.resolution_y = size
    sc.render.resolution_percentage = 100
    sc.render.use_compositing = True
    f = sc.render.image_settings
    f.file_format, f.color_mode, f.color_depth = "OPEN_EXR", "RGB", "32"
    g = bpy.data.node_groups.new("denoise", "CompositorNodeTree")
    g.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    dn, out = g.nodes.new("CompositorNodeDenoise"), g.nodes.new("NodeGroupOutput")
    images = []
    for p, socket in zip(paths, ("Image", "Normal", "Albedo")):
        n = g.nodes.new("CompositorNodeImage")
        n.image = bpy.data.images.load(p, check_existing=False)
        n.image.colorspace_settings.name = "Linear Rec.709"
        images.append(n.image)
        g.links.new(n.outputs[0], dn.inputs[socket])
    g.links.new(dn.outputs[0], out.inputs[0])
    sc.compositing_node_group = g
    sc.render.filepath = os.path.join(work, "clean.exr")
    bpy.ops.render.render(write_still=True, scene=sc.name)
    with OpenEXR.File(sc.render.filepath) as f:
        ch = f.channels()
        a = np.array(ch["RGB"].pixels if "RGB" in ch else ch["RGBA"].pixels, np.float32)[::-1, :, :3].mean(-1)
    for i in images:
        bpy.data.images.remove(i)
    bpy.data.node_groups.remove(g)
    bpy.data.scenes.remove(sc)
    if a.shape != value.shape:
        raise RuntimeError(f"denoiser returned {a.shape}")
    return np.maximum(a, 0)


def same_uv(ob_names, glb):
    """The maps must fit the delivered GLB: compare its TEXCOORD_1 with the layer that is baked."""
    doc, blob = common.read_glb(glb)
    nodes = {n["name"]: n for n in doc["nodes"]}
    for name in ob_names:
        p = doc["meshes"][nodes[name]["mesh"]]["primitives"][0]
        a = common.read_accessor(doc, blob, p["attributes"]["TEXCOORD_1"]).astype(float) * [1, -1] + [0, 1]
        me = bpy.data.objects[name].data
        b = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers["lightmap"].uv.foreach_get("vector", b)
        a, b = (np.unique(np.round(q.reshape(-1, 2) * 1e5).astype(np.int64), axis=0) / 1e5 for q in (a, b.astype(float)))
        from mathutils.kdtree import KDTree
        kd = KDTree(len(b))
        for i, q in enumerate(b):
            kd.insert((q[0], q[1], 0), i)
        kd.balance()
        far = max(kd.find((q[0], q[1], 0))[2] for q in a)
        if far > 5e-5:
            raise RuntimeError(f"{name}: lightmap UVs differ from village.glb by {far}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--out")
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--samples", type=int, default=256, help="paths per texel of the finished map")
    ap.add_argument("--groups", nargs="+", default=list(GROUPS), choices=GROUPS)
    ap.add_argument("--atlases", nargs="+", default=list(ATLASES), choices=list(ATLASES))
    ap.add_argument("--debug", help="folder for the mask of buried texels")
    args = ap.parse_args(common.script_args())
    root = os.path.abspath(args.root or common.SRC_ROOT)
    export, target = os.path.join(root, "export"), os.path.abspath(args.out or os.path.join(root, "bakes"))
    bpy.ops.wm.open_mainfile(filepath=os.path.join(root, "blender", "village.blend"))
    same_uv([o.name for o in bpy.data.objects if o.name.startswith(("static-", "rink-ice"))], os.path.join(export, "village.glb"))
    sc = common.setup_cycles(1, 64, 64, denoise=False)
    c = sc.cycles
    c.use_adaptive_sampling, c.use_light_tree = False, True
    c.max_bounces, c.diffuse_bounces, c.transmission_bounces, c.transparent_max_bounces = 6, 4, 4, 16
    c.sample_clamp_direct, c.sample_clamp_indirect, c.caustics_reflective, c.caustics_refractive = 0, 10, False, False
    sc.view_layers[0].use_pass_diffuse_direct = True
    for m in [m for m in bpy.data.materials if m.get("village_material")]:
        matt(m)
    eaves, dark = bpy.data.objects["emissive-eaves"], bpy.data.materials["glow"]
    shine = plain("eaves-on", 1.0, EAVES_GAIN * bulb_level())
    plants, bg, groups = surroundings(export), world(), lights(export)
    targets = {a: join(p, "bake-" + a) for a, p in ATLASES.items()}
    total = lambda g: sum(o.data.energy for o in groups[g])
    print(f"light: lamp {total('lamp'):.0f} W + eaves emission {EAVES_GAIN * bulb_level():.2f}, tree {len(groups['tree'])} x {BULB_WATTS} W, "
          f"fire {total('fire'):.0f} W, moon {groups['sky'][0].data.energy:.3f} W/m2, sky {SKY_STRENGTH:.3f}", flush=True)

    def switch(group):
        for g, obs in groups.items():
            for o in obs:
                o.hide_render = g != group
        eaves.material_slots[0].material = shine if group == "lamp" else dark
        bg.inputs[1].default_value = SKY_STRENGTH if group == "sky" else 0.0
        bpy.context.view_layer.update()

    big = args.size * OVER
    fine = max(1, math.ceil(args.samples / OVER ** 2))
    work = tempfile.mkdtemp(prefix="lightmaps-")
    ready, stats, report = os.path.join(work, "ready"), {}, {}
    os.makedirs(ready)
    for atlas in args.atlases:
        ob = targets[atlas]
        t0 = time.time()
        label_big = labels(soup(ob), big)
        label = shrink_label(label_big)
        switch(None)
        hidden = buried(ob, big, 32, [o for o in plants if not o.name.startswith("tree-planter")])       # the planter stands on the paving
        normal, _ = bake(ob, big, "NORMAL", normal_space="OBJECT")
        open_share = 1 - common.smoothstep(0.12, 0.45, hidden)
        raw, seconds = [], {}
        done = None
        c.samples = fine
        for g in args.groups:
            t1 = time.time()
            switch(g)
            a, done = bake(ob, big, "DIFFUSE", pass_filter={"DIRECT", "INDIRECT"})
            raw.append(a @ np.array([0.2126, 0.7152, 0.0722], np.float32))
            seconds[g] = round(time.time() - t1, 1)
        raw = np.stack(raw, -1)
        weight = open_share * done
        some, any_w = shrink(weight, OVER), shrink(done.astype(np.float32), OVER)
        value = np.where(some[..., None] > ENOUGH, shrink(raw * weight[..., None], OVER) / np.maximum(some, 1e-6)[..., None],
                         shrink(raw * done[..., None], OVER) / np.maximum(any_w, 1e-6)[..., None]).astype(np.float32)
        known, used = some > ENOUGH, label >= 0
        value, filled = spread(value, known & used, label)
        # charts without a single open texel keep what was baked, texels that no ray started from take their neighbours
        value, filled = spread(value, filled | (used & (any_w > 0)), label)
        value = margin(value, filled)
        nor = shrink(normal * done[..., None], OVER) / np.maximum(any_w, 1)[..., None]
        nor = margin(common.normalize(nor * 2 - 1) if nor.min() >= 0 else common.normalize(nor), any_w > 0)
        print(f"{atlas}: {used.mean() * 100:.1f} % of the map used, {(used & ~known).sum() / used.sum() * 100:.1f} % of it buried, "
              f"{(used & ~filled).sum()} texels taken from other charts", flush=True)
        if args.debug:
            os.makedirs(args.debug, exist_ok=True)
            common.write_png(os.path.join(args.debug, f"buried-{atlas}.png"), np.stack([used * (1 - known), used * known * np.clip(some / OVER ** 2, 0, 1), used * 0.3], -1))
        near = margin((label + 1)[..., None].astype(np.float32), used)[..., 0].astype(int)       # guide colour of the empty texels
        for i, g in enumerate(args.groups):
            clean = denoise(value[..., i], nor, near, work)
            clean = margin(clean[..., None], used)[..., 0]
            name = f"{atlas}-{g}.exr"
            write_exr(os.path.join(ready, name), clean)
            v = np.sort(np.clip(clean, 0, 65000).astype(np.float16)[used].astype(float))
            stats[name] = {"max": round(float(v[-1]), 5), "p995": round(float(v[int(0.995 * (len(v) - 1))]), 5)}
            report[name] = {**stats[name], "mean": round(float(v.mean()), 5), "median": round(float(v[len(v) // 2]), 5), "seconds": seconds[g]}
            print(name, json.dumps(report[name]), flush=True)
        print(f"{atlas}: {time.time() - t0:.0f} s", flush=True)
    # everything appears at once, and only when it is complete
    os.makedirs(target, exist_ok=True)
    index = os.path.join(target, "lightmaps.json")
    if os.path.exists(index) and len(stats) < len(GROUPS) * len(ATLASES):
        with open(index, encoding="utf-8") as f:
            stats = {**json.load(f), **stats}
    common.write_json(os.path.join(ready, "lightmaps.json"), stats)
    names = sorted(os.listdir(ready))
    for n in names:
        shutil.copyfile(os.path.join(ready, n), os.path.join(target, f".{n}.part"))
    for n in names:
        os.replace(os.path.join(target, f".{n}.part"), os.path.join(target, n))
    shutil.rmtree(work)
    print("REPORT " + json.dumps({"size": args.size, "samples": fine * OVER ** 2, "maps": report}))


def shrink_label(a):
    """Chart of a texel out of its parts. Two charts never share one, they lie at least four parts apart."""
    h = a.shape[0] // OVER
    return a.reshape(h, OVER, h, OVER).max((1, 3))


if __name__ == "__main__":
    main()
