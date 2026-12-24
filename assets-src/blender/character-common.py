"""Shared helpers for the character scripts: arguments, PNG files, noise, image filters, colours.

Everything except use_metal() works without bpy. Images are float arrays, row 0 is the bottom row.
"""
import os
import struct
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


# ---------------------------------------------------------------- arguments

def args(defaults):
    """Reads --key value pairs after "--". Keys come from `defaults`."""
    out = dict(defaults)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    i = 0
    while i < len(argv):
        key = argv[i].lstrip("-")
        if key not in out:
            raise SystemExit("unknown argument --" + key + ", known: " + ", ".join(sorted(out)))
        if isinstance(out[key], bool):
            out[key] = True
            i += 1
        else:
            out[key] = type(out[key])(argv[i + 1])
            i += 2
    return out


def paths(root, char):
    """Output files of one character below `root` (the assets-src/blender folder by default)."""
    tex = os.path.join(root, "textures", "character-" + char)
    return {"textures": tex,
            "color": os.path.join(tex, "color.png"),
            "normal": os.path.join(tex, "normal.png"),
            "orm": os.path.join(tex, "orm.png"),
            "blend": os.path.join(root, "character-%s-model.blend" % char)}


# ---------------------------------------------------------------- colour

def to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def hex_linear(h):
    h = h.lstrip("#")
    return to_linear([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def linear_hex(c):
    return "#%02X%02X%02X" % tuple(int(round(float(v) * 255)) for v in to_srgb(c))


# ---------------------------------------------------------------- png

def write_png(path, img):
    """Writes an 8 bit PNG without any time stamp. img: h x w x (1, 3, 4), 0..1, bottom row first."""
    a = np.asarray(img)
    if a.ndim == 2:
        a = a[:, :, None]
    a = (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)[::-1]
    h, w, c = a.shape
    kind = {1: 0, 3: 2, 4: 6}[c]
    left = np.zeros_like(a)
    left[:, 1:] = a[:, :-1]
    up = np.zeros_like(a)
    up[1:] = a[:-1]
    options = [a, a - left, a - up]
    cost = np.stack([np.abs(o.astype(np.int8).astype(np.int32)).sum(axis=(1, 2)) for o in options])
    best = cost.argmin(axis=0)
    rows = bytearray()
    for y in range(h):
        rows.append(int(best[y]))
        rows += options[best[y]][y].tobytes()

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, kind, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b""))
    os.replace(tmp, path)


def read_png(path):
    """Reads an 8 bit PNG, returns h x w x c floats 0..1, bottom row first."""
    data = open(path, "rb").read()
    pos, idat = 8, b""
    while pos < len(data):
        n, tag = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if tag == b"IHDR":
            w, h, bits, kind = struct.unpack(">IIBB", body[:10])
            assert bits == 8, path
        elif tag == b"IDAT":
            idat += body
        pos += 12 + n
    c = {0: 1, 2: 3, 4: 2, 6: 4}[kind]
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + w * c)
    out = np.zeros((h, w * c), np.uint8)
    prev = np.zeros(w * c, np.int32)
    for y in range(h):
        f, line = raw[y, 0], raw[y, 1:].astype(np.int32)
        if f == 0:
            cur = line
        elif f == 2:
            cur = (line + prev) & 255
        elif f == 1:
            cur = np.cumsum(line.reshape(w, c), axis=0).reshape(-1) & 255
        else:
            cur = np.zeros(w * c, np.int32)
            for x in range(w * c):
                a = cur[x - c] if x >= c else 0
                b = prev[x]
                if f == 3:
                    p = (a + b) >> 1
                else:
                    d = prev[x - c] if x >= c else 0
                    pa, pb, pc = abs(b - d), abs(a - d), abs(a + b - 2 * d)
                    p = a if pa <= pb and pa <= pc else (b if pb <= pc else d)
                cur[x] = (line[x] + p) & 255
        out[y] = cur
        prev = cur
    return out.reshape(h, w, c)[::-1].astype(np.float64) / 255


# ---------------------------------------------------------------- noise and filters

def value_noise(h, w, cells_y, cells_x, seed):
    """Smooth periodic noise, about -1..1."""
    g = np.random.default_rng(seed).uniform(-1, 1, (cells_y, cells_x))
    y, x = (np.arange(h) + 0.5) / h * cells_y, (np.arange(w) + 0.5) / w * cells_x
    yi, xi = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = y - yi, x - xi

    def wts(t):
        return np.stack([(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3]) / 6

    wy, wx = wts(fy), wts(fx)
    rows = sum(g[:, (xi + k - 1) % cells_x] * wx[k] for k in range(4))
    return sum(rows[(yi + k - 1) % cells_y] * wy[k][:, None] for k in range(4)) * 1.9


def fbm(h, w, cells_y, cells_x, octaves, seed, gain=0.5):
    out, amp, tot = np.zeros((h, w)), 1.0, 0.0
    for o in range(octaves):
        cy, cx = max(1, int(round(cells_y * 2 ** o))), max(1, int(round(cells_x * 2 ** o)))
        out += amp * value_noise(h, w, cy, cx, seed + 101 * o)
        tot += amp
        amp *= gain
    return out / tot


def worley(h, w, cells_y, cells_x, seed):
    """Periodic cell noise: distance to the nearest and second nearest point (in cells) and the cell id."""
    r = np.random.default_rng(seed)
    py, px = r.uniform(0.1, 0.9, (cells_y, cells_x)), r.uniform(0.1, 0.9, (cells_y, cells_x))
    y, x = np.meshgrid((np.arange(h) + 0.5) / h * cells_y, (np.arange(w) + 0.5) / w * cells_x, indexing="ij")
    yi, xi = np.floor(y).astype(int), np.floor(x).astype(int)
    f1, f2, cell = np.full((h, w), 9.0), np.full((h, w), 9.0), np.zeros((h, w), int)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cy, cx = yi + dy, xi + dx
            iy, ix = cy % cells_y, cx % cells_x
            d = np.hypot(cy + py[iy, ix] - y, cx + px[iy, ix] - x)
            near = d < f1
            f2 = np.where(near, f1, np.minimum(f2, d))
            cell = np.where(near, iy * cells_x + ix, cell)
            f1 = np.where(near, d, f1)
    return f1, f2, cell


def blur(a, sigma):
    """Gaussian blur, edges repeated."""
    if sigma <= 0:
        return a
    r = max(1, int(np.ceil(sigma * 2.6)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r, r)
        p = np.pad(a, pad, mode="edge")
        out = np.zeros_like(a, dtype=np.float64)
        n = a.shape[axis]
        for i, kk in enumerate(k):
            out += kk * (p[i:i + n] if axis == 0 else p[:, i:i + n])
        a = out
    return a


def shrink(a, n):
    """Box average by an integer factor."""
    h, w = a.shape[0] // n, a.shape[1] // n
    return a[:h * n, :w * n].reshape((h, n, w, n) + a.shape[2:]).mean(axis=(1, 3))


def grow(rgb, known, steps):
    """Extends colours outwards from `known` texels by `steps` texels."""
    rgb, known = rgb.copy(), known.copy()
    for _ in range(steps):
        if known.all():
            break
        acc, cnt = np.zeros_like(rgb), np.zeros(known.shape)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                k = np.roll(known, (dy, dx), (0, 1))
                acc += np.roll(rgb, (dy, dx), (0, 1)) * k[:, :, None]
                cnt += k
        new = (~known) & (cnt > 0)
        rgb[new] = acc[new] / cnt[new][:, None]
        known |= new
    return rgb


def smooth(x, a, b):
    """Smoothstep from 0 at a to 1 at b (a may be larger than b)."""
    t = np.clip((np.asarray(x, dtype=np.float64) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- blender

def use_metal(scene):
    """Cycles on the Metal GPU for this process only. Returns True when a GPU is active."""
    import bpy
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        on = False
        for d in prefs.devices:
            d.use = d.type == "METAL"
            on = on or d.use
    except TypeError:
        on = False
    scene.cycles.device = "GPU" if on else "CPU"
    return on


def make_material(name, images):
    """One material: colour with a 0.5 alpha mask, OpenGL normal map, ORM. images: color, normal, orm -> bpy image."""
    import bpy
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    mat.use_backface_culling = True
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    def tex(key, x, y):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image, n.location = images[key], (x, y)
        return n
    color, normal, orm = tex("color", -700, 300), tex("normal", -700, -300), tex("orm", -700, 0)
    nt.links.new(color.outputs["Color"], bsdf.inputs["Base Color"])
    clip = nt.nodes.new("ShaderNodeMath")
    clip.operation, clip.location = "ROUND", (-300, 200)
    nt.links.new(color.outputs["Alpha"], clip.inputs[0])
    nt.links.new(clip.outputs[0], bsdf.inputs["Alpha"])
    split = nt.nodes.new("ShaderNodeSeparateColor")
    split.location = (-350, 0)
    nt.links.new(orm.outputs["Color"], split.inputs[0])
    nt.links.new(split.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(split.outputs["Blue"], bsdf.inputs["Metallic"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.location = (-350, -300)
    nt.links.new(normal.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    group = bpy.data.node_groups.get("glTF Material Output")
    if group is None:
        group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        group.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
        group.nodes.new("NodeGroupInput")
    out = nt.nodes.new("ShaderNodeGroup")
    out.node_tree, out.location = group, (100, -300)
    nt.links.new(split.outputs["Red"], out.inputs["Occlusion"])
    return mat


def bake_occlusion(obj, faces_of_pass, hidden_faces, size, samples, distance, margin=6):
    """Bakes ambient occlusion of the bind pose with Cycles. faces_of_pass: list of boolean face masks.

    Overlapping UV islands are separated by moving the other faces out of the 0..1 square. Returns one
    size x size array per pass (nan where nothing was baked), bottom row first.
    """
    import bpy
    sc = bpy.context.scene
    engine = sc.render.engine
    sc.render.engine = "CYCLES"
    use_metal(sc)
    sc.cycles.samples = samples
    sc.cycles.seed = 1
    sc.cycles.use_denoising = False
    if sc.world is None:
        sc.world = bpy.data.worlds.new("world")
    sc.world.light_settings.distance = distance
    me = obj.data.copy()
    me.materials.clear()
    mat = bpy.data.materials.new("bake")
    if mat.node_tree is None:
        mat.use_nodes = True
    me.materials.append(mat)
    tmp = bpy.data.objects.new("bake", me)
    sc.collection.objects.link(tmp)
    if me.shape_keys:
        tmp.shape_key_clear()
    import bmesh
    masks = np.array(faces_of_pass + [hidden_faces]).astype(np.int32)
    code = sum(masks[i] << i for i in range(len(masks)))
    me.attributes.new("code", "INT", "FACE").data.foreach_set("value", code.astype(np.int32))
    bm = bmesh.new()
    bm.from_mesh(me)
    layer = bm.faces.layers.int["code"]
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f[layer] >> len(faces_of_pass) & 1], context="FACES")
    bm.to_mesh(me)
    bm.free()
    code = np.zeros(len(me.polygons), np.int32)
    me.attributes["code"].data.foreach_get("value", code)
    hide = obj.hide_render
    obj.hide_render = True
    for o in list(bpy.context.view_layer.objects.selected):
        o.select_set(False)
    bpy.context.view_layer.objects.active = tmp
    tmp.select_set(True)
    uv = np.zeros(len(me.loops) * 2, np.float32)
    me.uv_layers[0].data.foreach_get("uv", uv)
    loops = np.repeat(code, [p.loop_total for p in me.polygons])
    img = bpy.data.images.new("bake", size, size, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = img
    mat.node_tree.nodes.active = node
    results = []
    for i in range(len(faces_of_pass)):
        moved = uv.reshape(-1, 2).copy()
        moved[(loops >> i & 1) == 0] += 8.0
        me.uv_layers[0].data.foreach_set("uv", moved.ravel())
        img.pixels.foreach_set(np.full(size * size * 4, -1.0, np.float32))
        bpy.ops.object.bake(type="AO", margin=margin, margin_type="EXTEND", use_clear=False, target="IMAGE_TEXTURES")
        a = np.zeros(size * size * 4, np.float32)
        img.pixels.foreach_get(a)
        a = a.reshape(size, size, 4)[:, :, 0].astype(np.float64)
        results.append(np.where(a < 0, np.nan, a))
    obj.hide_render = hide
    bpy.data.objects.remove(tmp)
    bpy.data.meshes.remove(me)
    bpy.data.materials.remove(mat)
    bpy.data.images.remove(img)
    sc.render.engine = engine
    return results


def export_glb(armature, meshes, path):
    """Test export with the settings the characters need."""
    import bpy
    for o in list(bpy.context.view_layer.objects.selected):
        o.select_set(False)
    for o in [armature] + list(meshes):
        o.select_set(True)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_yup=True, export_apply=False,
                              export_skins=True, export_morph=True, export_morph_normal=True, export_animations=False,
                              export_tangents=False, export_attributes=False, export_vertex_color="NONE",
                              export_influence_nb=4, export_all_influences=False, export_def_bones=False,
                              export_rest_position_armature=True)
