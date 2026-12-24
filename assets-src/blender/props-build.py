"""Builds the activity props: textures, meshes, occlusion bake, props-activity.blend, activity-props.glb.

    $BLENDER_EXE -b --factory-startup -P props-build.py -- [--root DIR]

--root is a folder with the layout of assets-src (default: the assets-src folder of this repository).
"""
import importlib
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
pc = importlib.import_module("props-common")
tex = importlib.import_module("props-textures")
mesh = importlib.import_module("props-mesh")

SAMPLES = 256
# how far a surface looks for neighbours that shade it, in metres
REACH = {"snowman-hat": 0.10, "snowman-scarf": 0.06, "snowman-nose": 0.03, "snowman-coal": 0.03, "snowman-arm": 0.04,
         "wish-lantern": 0.06, "marshmallow-stick": 0.03, "marshmallow": 0.03}


def bake_ao(o, uv, size, distance, samples=SAMPLES):
    """Cycles ambient occlusion of one object into a new image. uv: loops x 2, faces outside 0..1 only cast."""
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"                                  # the same result on every run
    sc.cycles.samples, sc.cycles.seed, sc.cycles.use_denoising = samples, 1, False
    sc.world.light_settings.distance = distance
    me = o.data
    keep = [m for m in me.materials]
    hidden, o.hide_render = o.hide_render, False
    me.materials.clear()
    mat = bpy.data.materials.new("bake")
    if mat.node_tree is None:
        mat.use_nodes = True
    me.materials.append(mat)
    layer = me.uv_layers.new(name="bake")
    layer.data.foreach_set("uv", np.asarray(uv, np.float32).ravel())
    me.uv_layers.active = layer
    img = bpy.data.images.new("bake", size, size, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(np.full(size * size * 4, -1.0, np.float32))
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = img
    mat.node_tree.nodes.active = node
    bpy.context.view_layer.update()
    for other in bpy.context.view_layer.objects:
        other.select_set(other == o)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.bake(type="AO", margin=6, margin_type="EXTEND", use_clear=False, target="IMAGE_TEXTURES")
    a = np.zeros(size * size * 4, np.float32)
    img.pixels.foreach_get(a)
    o.hide_render = hidden
    me.uv_layers.remove(me.uv_layers["bake"])
    me.materials.clear()
    for m in keep:
        me.materials.append(m)
    bpy.data.materials.remove(mat)
    bpy.data.images.remove(img)
    a = a.reshape(size, size, 4)[:, :, 0].astype(np.float64)
    return np.where(a < 0, np.nan, a)


def object_ao(o, distance):
    """Mean over the copies that share an island, nan where the object has no texels."""
    me = o.data
    uv = np.zeros(len(me.loops) * 2, np.float32)
    me.uv_layers["uv"].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    rep = np.zeros(len(me.polygons), np.int32)
    me.attributes["rep"].data.foreach_get("value", rep)
    loops = np.repeat(rep, [p.loop_total for p in me.polygons])
    total, count = np.zeros((pc.SIZE, pc.SIZE)), np.zeros((pc.SIZE, pc.SIZE))
    for r in sorted(set(rep[rep >= 0])):
        moved = uv.copy()
        if o.name == "wish-lantern":                          # the sheet goes round twice, second turn one tile back
            moved[loops == 1, 0] -= 1
        moved[loops != r] += 9
        a = bake_ao(o, moved, pc.SIZE, distance)
        ok = ~np.isnan(a)
        total[ok] += a[ok]
        count += ok
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def snow_ao(height):
    """Occlusion of the snow relief, baked on a displaced sheet that continues on all sides."""
    n = pc.SIZE // 2
    h = pc.shrink(height, 2) / 2                              # in cells of the sheet
    h = np.pad(h, 41, mode="wrap")
    m = h.shape[0]
    y, x = np.mgrid[0:m, 0:m]
    P = np.stack([x - 41 + 0.5, y - 41 + 0.5, h], 2).reshape(-1, 3) / n
    i = (y * m + x)[:-1, :-1].ravel()
    faces = np.stack([i, i + 1, i + m + 1, i + m], 1)
    me = bpy.data.meshes.new("sheet")
    me.from_pydata(P.tolist(), [], faces.tolist())
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    o = bpy.data.objects.new("sheet", me)
    bpy.context.scene.collection.objects.link(o)
    vi = np.zeros(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", vi)
    uv = P[vi, :2]
    a = bake_ao(o, uv, pc.SIZE, 24 / n, 128)
    bpy.data.objects.remove(o)
    bpy.data.meshes.remove(me)
    a = np.where(np.isnan(a), 1, a)
    return (a + np.rot90(a, 1) + np.rot90(a, 2) + np.rot90(a, 3)) / 4


def make_material(name, root, double):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    mat.use_backface_culling = not double
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    nodes = {}
    for k, kind in enumerate(pc.MATERIALS[name]):
        img = bpy.data.images.load(pc.texture(root, name, kind))
        img.name = "%s-%s" % (name, kind)
        img.colorspace_settings.name = "sRGB" if kind in ("color", "emissive") else "Non-Color"
        nodes[kind] = nt.nodes.new("ShaderNodeTexImage")
        nodes[kind].image, nodes[kind].location = img, (-700, 300 - 300 * k)
    nt.links.new(nodes["color"].outputs["Color"], bsdf.inputs["Base Color"])
    split = nt.nodes.new("ShaderNodeSeparateColor")
    split.location = (-350, 0)
    nt.links.new(nodes["orm"].outputs["Color"], split.inputs[0])
    nt.links.new(split.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(split.outputs["Blue"], bsdf.inputs["Metallic"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.location = (-350, -300)
    nt.links.new(nodes["normal"].outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if "emissive" in nodes:
        nt.links.new(nodes["emissive"].outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 1.0
    group = bpy.data.node_groups.get("glTF Material Output")
    if group is None:
        group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        group.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
        group.nodes.new("NodeGroupInput")
    out = nt.nodes.new("ShaderNodeGroup")
    out.node_tree, out.location = group, (100, -300)
    nt.links.new(split.outputs["Red"], out.inputs["Occlusion"])
    return mat


def main():
    root = pc.args({"root": ""})["root"]
    P = pc.paths(root)
    for k in ("textures", "blend", "glb"):
        os.makedirs(P[k] if k == "textures" else os.path.dirname(P[k]), exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.world = bpy.data.worlds.new("world")

    shapes = mesh.all_shapes()
    panels = tex.atlas_panels()
    rects, high = pc.pack({n: p.color.shape[1::-1] for n, p in panels.items()}, pc.SIZE)
    print("ATLAS", high, "of", pc.SIZE, flush=True)
    place = {n: (r[0] + tex.PAD, r[1] + tex.PAD) for n, r in rects.items()}
    blank = bpy.data.materials.new("blank")
    obj = {n: mesh.to_object(s, blank, place) for n, s in shapes.items()}
    for n, s in shapes.items():
        print("SHAPE %-18s %4d tris" % (n, len(obj[n].data.polygons)), flush=True)
    for o in obj.values():
        o.hide_render = True

    # occlusion
    baked = {m: np.full((pc.SIZE, pc.SIZE), np.nan) for m in pc.MATERIALS}
    for n, o in obj.items():
        if n not in REACH:
            continue
        a = object_ao(o, REACH[n])
        m = shapes[n].material
        baked[m] = np.where(np.isnan(baked[m]), a, baked[m])
        print("AO %-18s mean %.3f" % (n, np.nanmean(a)), flush=True)
    x, y, w, h = rects["knit"]                                # the knit only keeps the shading across the band
    s = (slice(y, y + h), slice(x, x + w))
    baked["props-atlas"][s] = np.nanmean(baked["props-atlas"][s], axis=0, keepdims=True)
    x, y, w, h = rects["bark"]
    s = (slice(y, y + h), slice(x, x + w))
    baked["props-atlas"][s] = 0.5 + 0.5 * np.where(np.isnan(baked["props-atlas"][s]), 1, baked["props-atlas"][s])

    # textures
    snow = tex.snow()
    baked["snowball-snow"] = snow_ao(snow.height)
    print("AO snow mean %.3f" % baked["snowball-snow"].mean(), flush=True)
    snow.ao[:] = 1.0                                          # the bake replaces the painted cavity
    atlas = tex.Atlas((0.03, 0.03, 0.03))
    for n, p in panels.items():
        atlas.paste(p, rects[n][0], rects[n][1])
    whole = {"snowball-snow": snow, "props-atlas": atlas, "lantern-paper": tex.lantern(mesh.lantern_profile()), "marshmallow": tex.marshmallow()}
    for n, t in whole.items():
        t.save(root, n, np.where(np.isnan(baked[n]), 1, baked[n]))

    mats = {n: make_material(n, root, n == "lantern-paper") for n in pc.MATERIALS}
    for n, o in obj.items():
        o.data.materials.clear()
        o.data.materials.append(mats[shapes[n].material])
        o.data.attributes.remove(o.data.attributes["rep"])
        o.hide_render = False
    bpy.data.materials.remove(blank)
    sc.render.engine = "BLENDER_EEVEE"
    bpy.ops.wm.save_as_mainfile(filepath=P["blend"], relative_remap=True, compress=True)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_mainfile(compress=True)
    for extra in (P["blend"] + "1",):
        if os.path.exists(extra):
            os.remove(extra)

    for o in bpy.context.view_layer.objects:
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=P["glb"], export_format="GLB", use_selection=True, export_yup=True, export_apply=False,
                              export_animations=False, export_skins=False, export_morph=False, export_tangents=False,
                              export_attributes=False, export_vertex_color="NONE", export_cameras=False, export_lights=False)
    print("GLB", P["glb"], os.path.getsize(P["glb"]), flush=True)


if __name__ == "__main__":
    main()
