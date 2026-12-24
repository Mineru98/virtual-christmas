"""Shared helpers for the virtual-christmas asset scripts (Blender 5.3, headless)."""
import json
import math
import os
import struct
import sys
import zlib

import bpy
import numpy as np

SRC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # assets-src


# ---------------------------------------------------------------- arguments and paths
def script_args():
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def paths(root):
    """Output folders below an output root laid out like assets-src."""
    root = os.path.abspath(root or SRC_ROOT)
    p = {
        "root": root,
        "blender": os.path.join(root, "blender"),
        "textures": os.path.join(root, "blender", "textures"),
        "export": os.path.join(root, "export"),
        "previews": os.path.join(root, "previews"),
    }
    for d in p.values():
        os.makedirs(d, exist_ok=True)
    return p


# ---------------------------------------------------------------- scene and render
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.scale_length = 1.0
    return sc


def use_metal():
    """Turn on Cycles METAL for this process only. Preferences are never saved."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "METAL"
    bpy.context.scene.cycles.device = "GPU"


def setup_cycles(samples, width, height, denoise=True, seed=0):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    use_metal()
    sc.cycles.samples = samples
    sc.cycles.seed = seed
    sc.cycles.use_denoising = denoise
    sc.render.resolution_x = width
    sc.render.resolution_y = height
    sc.render.resolution_percentage = 100
    return sc


def save_blend(path):
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True, relative_remap=True)


# ---------------------------------------------------------------- coordinates
def to_three(p):
    """Blender (x, y, z) to three.js (x, z, -y)."""
    return [float(p[0]), float(p[2]), float(-p[1])]


def from_three(p):
    return [float(p[0]), float(-p[2]), float(p[1])]


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def normalize(v):
    v = np.asarray(v, dtype=float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ---------------------------------------------------------------- images
def srgb_encode(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def srgb_decode(x):
    x = np.asarray(x, dtype=float)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def write_png(path, arr):
    """Write HxWx3 or HxWx4 floats in 0..1, row 0 at the bottom (Blender order).

    bpy image saving can alter RGB where alpha is 0, so the file is written directly.
    """
    a = np.round(np.clip(arr, 0, 1) * 255).astype(np.uint8)[::-1]
    h, w, c = a.shape
    # PNG "up" filter: far smaller files than no filter for smooth data
    up = np.zeros_like(a)
    up[0] = a[0]
    up[1:] = a[1:] - a[:-1]
    raw = np.concatenate([np.full((h, 1), 2, np.uint8), up.reshape(h, -1)], axis=1).tobytes()

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, {3: 2, 4: 6}[c], 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
        f.write(chunk(b"IEND", b""))


def read_image(path):
    """Read raw stored values as HxWx4 floats, row 0 at the bottom."""
    img = bpy.data.images.load(path, check_existing=False)
    img.colorspace_settings.name = "Non-Color"
    img.alpha_mode = "CHANNEL_PACKED"
    w, h = img.size
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img)
    return buf.reshape(h, w, 4).astype(float)


def tile_noise(rng, h, w, beta=1.8, aniso=(1.0, 1.0), low=1.0):
    """Tileable spectral noise with zero mean and unit deviation."""
    fy = np.fft.fftfreq(h)[:, None] * h * aniso[0]
    fx = np.fft.fftfreq(w)[None, :] * w * aniso[1]
    f = np.sqrt(fx * fx + fy * fy)
    amp = np.where(f >= low, 1.0 / np.maximum(f, 1e-6) ** beta, 0.0)
    n = np.fft.ifft2(np.fft.fft2(rng.standard_normal((h, w))) * amp).real
    return (n - n.mean()) / n.std()


def height_to_normal(height, strength):
    """OpenGL (+Y up) tangent normals from a tileable height field in pixels."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5 * strength
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5 * strength
    n = normalize(np.stack([-dx, -dy, np.ones_like(dx)], axis=-1))
    return n * 0.5 + 0.5


# ---------------------------------------------------------------- meshes
def mesh_object(name, verts, faces, uvs=None, normals=None, colors=None, material=None, smooth=True):
    """Build an object. uvs, normals and colors are per vertex. colors are linear RGBA."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts, dtype=float).tolist(), [], [list(map(int, f)) for f in faces])
    n_loops = len(me.loops)
    vi = np.empty(n_loops, dtype=np.int64)
    me.loops.foreach_get("vertex_index", vi)
    if uvs is not None:
        layer = me.uv_layers.new(name="UVMap")
        layer.uv.foreach_set("vector", np.asarray(uvs, dtype=np.float32)[vi].ravel())
    me.polygons.foreach_set("use_smooth", np.full(len(me.polygons), smooth))
    if colors is not None:
        # FLOAT_COLOR keeps linear data. BYTE_COLOR would apply an sRGB transfer.
        att = me.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT")
        att.data.foreach_set("color", np.asarray(colors, dtype=np.float32).ravel())
        me.color_attributes.active_color = att
        me.color_attributes.render_color_index = 0
    me.update()
    if normals is not None:
        me.normals_split_custom_set_from_vertices(normalize(normals).tolist())
    if material is not None:
        me.materials.append(material)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def tri_count(faces):
    return int(sum(len(f) - 2 for f in faces))


# ---------------------------------------------------------------- materials
def node_of(tree, node_type):
    return next(n for n in tree.nodes if n.type == node_type)


def load_texture(path, data=False):
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = "Non-Color" if data else "sRGB"
    if not data:
        img.alpha_mode = "CHANNEL_PACKED"
    return img


def texture_material(name, color_path, normal_path, roughness=0.85, normal_strength=1.0,
                     alpha_cutoff=None, double_sided=False):
    """Principled material that the glTF exporter maps one to one."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = node_of(nt, "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = 0.0
    col = nt.nodes.new("ShaderNodeTexImage")
    col.image = load_texture(color_path)
    nt.links.new(col.outputs["Color"], bsdf.inputs["Base Color"])
    nor = nt.nodes.new("ShaderNodeTexImage")
    nor.image = load_texture(normal_path, data=True)
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = normal_strength
    nt.links.new(nor.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    if alpha_cutoff is not None:
        # "1 - (alpha < cutoff)" is the pattern the exporter writes as alphaMode MASK
        lt = nt.nodes.new("ShaderNodeMath")
        lt.operation = "LESS_THAN"
        lt.inputs[1].default_value = alpha_cutoff
        inv = nt.nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        nt.links.new(col.outputs["Alpha"], lt.inputs[0])
        nt.links.new(lt.outputs[0], inv.inputs[1])
        nt.links.new(inv.outputs[0], bsdf.inputs["Alpha"])
    mat.use_backface_culling = not double_sided
    return mat


# ---------------------------------------------------------------- glTF
def export_glb(path, objects, vertex_colors=False):
    bpy.ops.object.select_all(action="DESELECT")
    for ob in objects:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.export_scene.gltf(
        filepath=path, export_format="GLB", use_selection=True, export_yup=True,
        export_apply=False, export_texcoords=True, export_normals=True, export_tangents=False,
        export_materials="EXPORT", export_image_format="AUTO",
        export_vertex_color="ACTIVE" if vertex_colors else "NONE",
        export_all_vertex_colors=False, export_active_vertex_color_when_no_material=False,
        export_animations=False, export_skins=False, export_morph=False,
        export_cameras=False, export_lights=False, export_extras=False,
        export_draco_mesh_compression_enable=False,
    )


def read_glb(path):
    """Return (json dict, binary chunk) of a GLB."""
    with open(path, "rb") as f:
        data = f.read()
    n = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + n])
    return doc, data[20 + n + 8:]


def read_accessor(doc, blob, index):
    """Decode an accessor to floats, applying normalization."""
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    dt = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
    nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride", 0) or nc * dt().itemsize
    raw = np.frombuffer(blob, np.uint8, stride * (acc["count"] - 1) + nc * dt().itemsize, start)
    if stride == nc * dt().itemsize:
        out = raw.view(dt).reshape(-1, nc)
    else:
        idx = np.arange(acc["count"])[:, None] * stride + np.arange(nc * dt().itemsize)[None, :]
        out = raw[idx].copy().view(dt).reshape(-1, nc)
    if acc.get("normalized"):
        return out.astype(float) / np.iinfo(dt).max
    return out


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
