"""Shared PBR materials for the Christmas village (Blender 5.3, headless).

Use from a modeling script:

    import materials
    materials.assign(obj, "wood")            # white "col" if missing + material slot
    mat = materials.get("snow")              # material only
    size = materials.TILE["snow"]            # metres covered by one texture repeat
    materials.glow_regions()["window-a"]     # {"uv": [u0, v0, u1, v1], "size": [w, h]}

Rebuild the textures from textures/source (see build-materials.sh):

    Blender -b --factory-startup -P materials.py -- [--only snow,ice] [--out DIR]
"""
import json
import math
import os
import struct
import sys
import zlib

import bmesh
import bpy
import mathutils
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TEXTURES = os.path.join(HERE, "textures")
SOURCE = os.path.join(TEXTURES, "source")

COL = "col"  # colour attribute exported as COLOR_0

# Metres covered by one repeat of the texture, in both U and V.
TILE = {
    "snow": 3.0,
    "cobble": 2.5,
    "stone": 2.2,
    "wood": 2.0,
    "plaster": 2.0,
    "shingle": 3.0,
    "metal": 1.0,
    "fabric": 0.6,
    "ice": 4.0,
    "glow": None,  # atlas, see glow_regions()
}
NAMES = tuple(TILE)
RES = {n: 512 if n in ("plaster", "metal", "fabric") else 1024 for n in NAMES}

# The wood texture is WOOD_PLANKS equal boards stacked along V. The gaps lie on v = k / WOOD_PLANKS.
WOOD_PLANKS = 12

# Atlas rectangles in pixels from the bottom left: x, y, width, height, then metres.
GLOW_RES = 1024
GLOW_PAD = 12  # edge colour is extended this far; neighbouring regions are at least 24 px apart
GLOW_LAYOUT = {
    "shopfront-bakery": (24, 670, 519, 330, 2.2, 1.4),
    "shopfront-toy": (24, 316, 519, 330, 2.2, 1.4),
    "window-arch": (567, 434, 236, 566, 1.0, 2.4),
    "window-a": (24, 24, 189, 260, 0.8, 1.1),
    "window-b": (237, 24, 189, 260, 0.8, 1.1),
    "window-c": (450, 24, 189, 260, 0.8, 1.1),
    "window-d": (663, 24, 189, 260, 0.8, 1.1),
    "door-light": (827, 780, 165, 220, 0.3, 0.4),
    "bulb": (876, 24, 116, 116, 0.1, 0.1),
}


def glow_regions():
    """Atlas regions: name -> {"uv": [u0, v0, u1, v1] from the bottom left, "size": [w, h] in metres}."""
    s = GLOW_RES
    return {n: {"uv": [x / s, y / s, (x + w) / s, (y + h) / s], "size": [mw, mh]}
            for n, (x, y, w, h, mw, mh) in GLOW_LAYOUT.items()}


# ---------------------------------------------------------------- materials
def ensure_col(target):
    """Give a mesh a white colour attribute "col" unless it has one. Call it before joining meshes."""
    mesh = getattr(target, "data", target)
    if COL not in mesh.color_attributes:
        attr = mesh.color_attributes.new(COL, "FLOAT_COLOR", "CORNER")
        attr.data.foreach_set("color", np.ones(len(attr.data) * 4, np.float32))
        mesh.color_attributes.render_color_index = mesh.color_attributes.find(COL)
    return mesh.color_attributes[COL]


@bpy.app.handlers.persistent
def _fill_missing_col(*_):
    """A missing attribute reads as black, so fill it before any render or bake."""
    ours = {m for m in bpy.data.materials if m.get("village_material")}
    for ob in bpy.data.objects:
        if ob.type == "MESH" and any(s.material in ours for s in ob.material_slots):
            ensure_col(ob)


def _register_handlers():
    for name in ("render_init", "object_bake_pre"):
        handlers = getattr(bpy.app.handlers, name)
        for h in [h for h in handlers if h.__name__ == "_fill_missing_col"]:
            handlers.remove(h)
        handlers.append(_fill_missing_col)


def assign(obj, name):
    """Put the material on every face of the object and make sure "col" exists."""
    ensure_col(obj)
    obj.data.materials.clear()
    obj.data.materials.append(get(name))
    return obj


def _image(path, data):
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = "Non-Color" if data else "sRGB"
    return img


def _gltf_output_group():
    """Node group the glTF exporter reads the occlusion texture from."""
    g = bpy.data.node_groups.get("glTF Material Output")
    if g is None:
        g = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        g.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
        g.nodes.new("NodeGroupInput")
    return g


def get(name):
    """Return the named material, building it on first use."""
    if name not in TILE:
        raise KeyError(f"unknown material {name!r}, expected one of {', '.join(NAMES)}")
    mat = bpy.data.materials.get(name)
    if mat is not None and mat.get("village_material"):
        return mat
    if mat is not None:
        raise RuntimeError(f"another material is already called {name!r}")
    mat = bpy.data.materials.new(name)
    mat["village_material"] = True
    mat.use_backface_culling = True
    tree = mat.node_tree
    nodes, link = tree.nodes, tree.links.new
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    link(bsdf.outputs["BSDF"], out.inputs["Surface"])

    def texture(kind, data, y):
        n = nodes.new("ShaderNodeTexImage")
        n.image = _image(os.path.join(TEXTURES, name, f"{name}-{kind}.png"), data)
        n.label, n.location = kind, (-900, y)
        return n

    # base colour = texture * COLOR_0; the glTF exporter recognises this exact pattern
    col = nodes.new("ShaderNodeVertexColor")
    col.layer_name, col.location = COL, (-900, 500)
    mix = nodes.new("ShaderNodeMix")
    mix.data_type, mix.blend_type, mix.location = "RGBA", "MULTIPLY", (-500, 300)
    mix.inputs[0].default_value = 1.0
    link(texture("color", False, 250).outputs["Color"], mix.inputs[6])
    link(col.outputs["Color"], mix.inputs[7])
    link(mix.outputs[2], bsdf.inputs["Base Color"])

    if name == "glow":
        link(texture("emissive", False, -100).outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 1.0
        bsdf.inputs["Roughness"].default_value = 0.35
        bsdf.inputs["Metallic"].default_value = 0.0
    else:
        sep = nodes.new("ShaderNodeSeparateColor")
        sep.location = (-500, -100)
        link(texture("orm", True, -100).outputs["Color"], sep.inputs["Color"])
        link(sep.outputs["Green"], bsdf.inputs["Roughness"])
        link(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        extra = nodes.new("ShaderNodeGroup")
        extra.node_tree, extra.location = _gltf_output_group(), (0, -500)
        link(sep.outputs["Red"], extra.inputs["Occlusion"])
        nmap = nodes.new("ShaderNodeNormalMap")
        nmap.location = (-500, -450)
        link(texture("normal", True, -450).outputs["Color"], nmap.inputs["Color"])
        link(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


_register_handlers()


# ---------------------------------------------------------------- image files
# Arrays are bottom-up: row index grows with V, so +row is +Y of an OpenGL normal map.
def load(asset, kind, gray=False):
    """Read a source map as float values 0-1 exactly as encoded in the file."""
    folder = os.path.join(SOURCE, asset)
    hits = [f for f in sorted(os.listdir(folder)) if kind in f]
    if len(hits) != 1:
        raise FileNotFoundError(f"{asset}: expected one file matching {kind!r}, found {hits}")
    img = bpy.data.images.load(os.path.join(folder, hits[0]))
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size
    a = np.empty(w * h * img.channels, np.float32)
    img.pixels.foreach_get(a)
    a = a.reshape(h, w, img.channels)[..., :3]
    bpy.data.images.remove(img)
    return a[..., 0].copy() if gray else a


def write_png(path, a):
    """8-bit PNG without metadata, so equal pixels give equal files."""
    a = np.clip(np.rint(np.asarray(a) * 255), 0, 255).astype(np.uint8)[::-1]
    h, w, c = a.shape
    raw = a.reshape(h, w * c).astype(np.int16)
    up = np.vstack([np.zeros((1, w * c), np.int16), raw[:-1]])
    left = np.hstack([np.zeros((h, c), np.int16), raw[:, :-c]])
    diag = np.hstack([np.zeros((h, c), np.int16), up[:, :-c]])
    p = left + up - diag
    pa, pb, pc = abs(p - left), abs(p - up), abs(p - diag)
    paeth = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, diag))
    options = [(raw - q).astype(np.uint8) for q in (np.zeros_like(raw), left, up, (left + up) // 2, paeth)]
    cost = np.stack([np.abs(o.astype(np.int8).astype(np.int32)).sum(1) for o in options])
    pick = cost.argmin(0)
    rows = b"".join(bytes([k]) + options[k][y].tobytes() for y, k in enumerate(pick))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


# ---------------------------------------------------------------- periodic image tools
def to_linear(a):
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def to_srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


def lum(c):
    return c @ np.array([0.2126, 0.7152, 0.0722])


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def blur(a, sigma, sigma_y=None):
    """Gaussian blur that wraps around the edges."""
    if a.ndim == 3:
        return np.stack([blur(a[..., i], sigma, sigma_y) for i in range(a.shape[2])], -1)
    h, w = a.shape
    gx = np.exp(-2 * (math.pi * sigma * np.fft.rfftfreq(w)) ** 2)
    gy = np.exp(-2 * (math.pi * (sigma if sigma_y is None else sigma_y) * np.fft.fftfreq(h)) ** 2)
    return np.fft.irfft2(np.fft.rfft2(a) * gx * gy[:, None], s=(h, w))


def noise(seed, size, coarse, fine, power=1.0):
    """Tileable noise with mean 0 and deviation 1; coarse and fine are wavelengths in pixels."""
    spec = np.fft.rfft2(np.random.default_rng(seed).standard_normal((size, size)))
    f = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size))
    f[0, 0] = 1
    band = np.exp(-((1 / coarse) / f) ** 4) * np.exp(-(f * fine) ** 4) / f ** power
    band[0, 0] = 0
    n = np.fft.irfft2(spec * band, s=(size, size))
    return n / n.std()


def slopes(h, scale):
    """Tangent-space slope (x, y) of a height field."""
    return np.stack([np.roll(h, 1, 1) - np.roll(h, -1, 1), np.roll(h, 1, 0) - np.roll(h, -1, 0)], -1) * scale / 2


def normal_slopes(rgb):
    n = rgb * 2 - 1
    return n[..., :2] / np.maximum(n[..., 2:], 0.15)


def normal_rgb(s):
    n = np.dstack([s, np.ones(s.shape[:2])])
    return n / np.linalg.norm(n, axis=-1, keepdims=True) * 0.5 + 0.5


def rms(s, target):
    return s * (target / np.sqrt((s ** 2).sum(-1).mean()))


def shrink(a, size):
    k = a.shape[0] // size
    return a if k == 1 else a.reshape((size, k, size, k) + a.shape[2:]).mean((1, 3))


def even(a, sigma, mean=0.8, spread=0.0):
    """Remove conspicuous large patches: level the local mean, and optionally the local contrast."""
    m = blur(a, sigma)
    g = m.mean((0, 1))
    d = a - m
    if spread:
        dev = np.sqrt(np.maximum(blur((d ** 2 if a.ndim == 2 else (d ** 2).mean(-1)), sigma), 1e-8))
        k = (dev.mean() / dev) ** spread
        d = d * (k if a.ndim == 2 else k[..., None])
    return g + (m - g) * (1 - mean) + d


def regrade(c, target, contrast=1.0, chroma=1.0):
    """Move a linear colour map to a mean colour, scaling its light and colour variation."""
    y = np.maximum(lum(c), 1e-4)
    ratio = c / y[..., None]
    ratio = (ratio / ratio.mean((0, 1))) ** chroma
    v = (y / y.mean()) ** contrast
    out = ratio * v[..., None] * np.asarray(target)
    return out * (np.asarray(target) / out.mean((0, 1)))


def soft_limit(x, lo, hi, knee=0.6):
    """Compress values towards the range lo..hi without a hard clip."""
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    t = (x - mid) / half
    over = np.abs(t) > knee
    return mid + half * np.where(over, np.sign(t) * (knee + (1 - knee) * np.tanh((np.abs(t) - knee) / (1 - knee))), t)


def label(mask):
    """Connected regions of a tileable mask, 0 outside."""
    ids = np.arange(1, mask.size + 1, dtype=np.int64).reshape(mask.shape) * mask
    while True:
        new = ids
        for axis in (0, 1):
            for step in (1, -1):
                new = np.maximum(new, np.roll(new, step, axis))
        new = new * mask
        if np.array_equal(new, ids):
            break
        ids = new
    return np.unique(ids, return_inverse=True)[1].reshape(mask.shape)


def grow(ids, steps):
    for _ in range(steps):
        for axis in (0, 1):
            for step in (1, -1):
                ids = np.where(ids == 0, np.roll(ids, step, axis), ids)
    return ids


def per_region(ids, value):
    """Mean of value over each region, spread back over the image."""
    n = np.maximum(np.bincount(ids.ravel()), 1)
    return (np.bincount(ids.ravel(), value.ravel()) / n)[ids]


def level_stones(c, mask, amount, spread=0.0, steps=8):
    """Pull the colour, and optionally the contrast, of every stone towards the common mean."""
    ids = grow(label(mask), steps)
    inside = ids > 0
    out = c.copy()
    dev = None
    for i in range(3):
        mean = per_region(ids, c[..., i])
        goal = c[..., i][inside].mean()
        d = c[..., i] - mean
        if dev is None:
            dev = np.sqrt(per_region(ids, d ** 2)) / mean
            k = (np.median(dev[inside]) / np.maximum(dev, 1e-4)) ** spread
            k = np.minimum(k, 1.0)
        out[..., i] = np.where(inside, (mean + d * k) * (goal / mean) ** amount, c[..., i])
    return out, ids


def save(name, out, color, slope, ao, rough, metal=None):
    size = RES[name]
    rough = shrink(np.clip(rough, 0.03, 1), size)
    orm = np.dstack([shrink(np.clip(ao, 0, 1), size), rough,
                     np.zeros_like(rough) if metal is None else shrink(metal, size)])
    d = os.path.join(out, name)
    write_png(os.path.join(d, f"{name}-color.png"), to_srgb(shrink(np.clip(color, 0.015, 1), size)))
    write_png(os.path.join(d, f"{name}-normal.png"), normal_rgb(shrink(slope, size)))
    write_png(os.path.join(d, f"{name}-orm.png"), orm)


# ---------------------------------------------------------------- tiling textures
def build_snow(out):
    n = 2048
    disp = blur(load("Snow010A", "Displacement", True), 5)
    disp = disp - blur(disp, 170)  # large lumps would show as a grid
    drift = rms(slopes(disp, 1), 0.11)
    crust = load("Snow005", "NormalGL")
    crust = normal_slopes(crust)
    crust = rms(crust - blur(crust, 24), 0.17)
    grain = rms(slopes(noise(11, n, 16, 4.0, 0.5), 1), 0.17)
    slope = drift + crust + grain
    h = disp / disp.std()
    fine = noise(12, n, 60, 4, 0.8)
    y = 0.825 + 0.010 * np.clip(h, -2, 2) + 0.010 * np.clip(fine, -2.5, 2.5)
    color = np.clip(y[..., None] * np.array([0.975, 1.0, 1.035]), 0.752, 0.878)
    # sparse ice crystals: smoother flakes that glint under the lamps
    glint = smooth(noise(13, n, 9, 5, 0), 3.0, 3.6)
    rough = 0.80 + 0.05 * np.clip(fine, -2, 2) - 0.42 * glint
    slope = slope + glint[..., None] * rms(np.dstack([noise(14, n, 40, 8), noise(15, n, 40, 8)]), 0.45)
    ao = 1 - 0.06 * smooth(-h, 0.3, 2.2)
    save("snow", out, color, slope, ao, rough)


def build_cobble(out):
    a = "cobblestone_floor_08"
    n = 2048
    c, h = to_linear(load(a, "_diff_")), load(a, "_disp_", True)
    slope, ao, rough = normal_slopes(load(a, "_nor_gl_")), load(a, "_ao_", True), load(a, "_rough_", True)
    c = c / np.maximum(ao, 0.35)[..., None] ** 0.5  # lift the shading baked into the photo
    # some stones lie low in the scan, so height alone misses them; use height and AO together
    stone = blur((blur(h, 3) > blur(h, 45) - 0.02) & (blur(ao, 4) > 0.66), 6) > 0.55
    ids = label(stone)
    ids = np.where(np.bincount(ids.ravel())[ids] > 4000, ids, 0)  # drop crumbs in the joints
    c, _ = level_stones(c, ids > 0, 0.70, 0.5, steps=10)
    c = regrade(c, (0.215, 0.208, 0.200), 1.0, 0.8)
    # distance from the joint in pixels: snow lies on the joints and creeps over the stone rims
    inside, reach = ids > 0, np.zeros((n, n))
    for _ in range(48):
        reach += inside
        inside = inside & np.roll(inside, 1, 0) & np.roll(inside, -1, 0) & np.roll(inside, 1, 1) & np.roll(inside, -1, 1)
    reach = blur(reach, 5)
    dip = blur(h, 40) - blur(h, 6)  # hollows in a stone keep more snow
    cover_by_stone = np.random.default_rng(21).uniform(-3, 9, ids.max() + 1)[ids]
    creep = 13 + cover_by_stone + 60 * dip + 4.0 * noise(22, n, 260, 60) + 1.3 * noise(23, n, 60, 16)
    edge = creep - reach
    snow = smooth(edge, -3.0, 4.0)
    dust = 0.30 * smooth(edge, -26, 0) * smooth(noise(24, n, 30, 4, 0.6), -0.4, 1.6)
    cover = np.maximum(snow, dust)[..., None]
    grain = noise(25, n, 40, 4, 0.7)
    white = (0.77 + 0.015 * np.clip(grain, -2, 2) + 0.012 * noise(26, n, 300, 50))[..., None] * np.array([0.97, 1, 1.035])
    color = c * (1 - cover) + white * cover
    # packed snow: soft pillow that rises towards the middle of the joint
    pillow = rms(slopes(blur(snow, 7), 1), 0.24) + rms(slopes(grain, 1), 0.12) + rms(slopes(noise(27, n, 200, 30), 1), 0.05)
    slope = slope * 0.9 * (1 - snow[..., None]) + pillow * snow[..., None]
    ao = np.clip(ao * (1 - snow) + (0.93 + 0.07 * smooth(blur(snow, 6), 0.5, 1)) * snow, 0, 1)
    rough = np.clip(even(rough, 80) * 0.80, 0.38, 0.8) * (1 - cover[..., 0]) + (0.78 + 0.04 * grain) * cover[..., 0]
    save("cobble", out, color, slope, ao, rough)


def build_stone(out):
    a = "japanese_stone_wall"
    c, h = to_linear(load(a, "_diff_")), load(a, "_disp_", True)
    slope, ao, rough = normal_slopes(load(a, "_nor_gl_")), load(a, "_ao_", True), load(a, "_rough_", True)
    c = c / np.maximum(ao, 0.35)[..., None] ** 0.35
    mask = blur(h, 2) > blur(h, 60) - 0.09
    c, ids = level_stones(c, mask, 0.75, 0.85, steps=3)
    y = lum(c)
    base = np.where(ids > 0, per_region(ids, y), y)
    spot = blur(y, 14) / blur(base, 14)
    c = c * (np.clip(spot, 0.88, 1.14) / spot)[..., None]  # stains inside a block
    pit = lum(c) / np.maximum(blur(lum(c), 14), 1e-3)
    c = c * (np.maximum(pit, 0.45) / np.maximum(pit, 1e-3))[..., None]  # black mineral specks
    # keep a little random tone per block so that the wall does not look poured
    tone = np.random.default_rng(31).uniform(0.86, 1.14, ids.max() + 1)[ids]
    tone[ids == 0] = 1
    c = even(c * blur(tone, 2)[..., None], 260, 0.6)
    joint = blur((ids == 0).astype(float), 2)[..., None]
    c = c * (1 - joint) + c * (0.85 * lum(c).mean() / np.maximum(lum(blur(c, 6)), 1e-3))[..., None] * joint
    c = regrade(np.maximum(c, 0.004), (0.255, 0.245, 0.232), 0.95, 0.65)
    save("stone", out, c, slope * 1.05, ao, np.clip(even(rough, 120, 0.7), 0.55, 0.95))


def build_wood(out):
    a = "Planks023A"
    n = 2048
    maps = np.dstack([to_linear(load(a, "Color")), normal_slopes(load(a, "NormalGL")),
                      load(a, "AmbientOcclusion", True), load(a, "Roughness", True), load(a, "Displacement", True)])
    rng = np.random.default_rng(41)
    edges = np.rint(np.arange(WOOD_PLANKS + 1) * n / WOOD_PLANKS).astype(int)
    x = np.arange(n)
    for lo, hi in zip(edges[:-1], edges[1:]):
        row = maps[lo:hi]
        inner = row[(hi - lo) // 5: -(hi - lo) // 5, :, 7]
        step = np.abs(np.roll(blur(inner, 1), -3, 1) - np.roll(blur(inner, 1), 3, 1)).mean(0)
        joint = int(step.argmax())
        # cover the butt joint with grain from half a plank away, then slide the plank
        near = np.abs((x - joint + n // 2) % n - n // 2)
        w = (1 - smooth(near, 90, 230))[None, :, None]
        row = row * (1 - w) + np.roll(row, n // 2, 1) * w
        m = row.mean((0, 1))
        row[..., :3] *= (maps[..., :3].mean((0, 1)) / m[:3]) ** 0.75
        maps[lo:hi] = np.roll(row, int(rng.integers(n)), 1)
    c, slope, ao, rough = maps[..., :3], maps[..., 3:5], maps[..., 5], maps[..., 6]
    # level knots and stains along the grain only, so that the grain itself stays
    m = np.stack([blur(c[..., i], 70, 12) for i in range(3)], -1)
    c = c * (m.mean((0, 1)) / m) ** 0.85
    y = lum(c)
    base = blur(y, 60, 3)
    spot = blur(y, 7, 5) / base
    c = c * (np.clip(spot, 0.86, 1.16) / spot)[..., None]
    c = c * (0.30 + 0.70 * smooth(ao, 0.25, 0.75))[..., None]
    c = regrade(c, (0.470, 0.392, 0.310), 1.15, 0.7)
    save("wood", out, soft_limit(c, 0.05, 0.80), slope * 1.35, ao, np.clip(0.74 + 2.2 * (rough / rough.mean() - 1), 0.5, 0.95))


def build_plaster(out):
    a = "Plaster001"
    n = 2048
    c, h = to_linear(load(a, "Color")), load(a, "Displacement", True)
    c = even(even(c, 130, 0.85), 30, 0.45)
    c = regrade(c, (0.720, 0.690, 0.640), 1.5, 1.0)
    stain = noise(51, n, 420, 24, 0.9)
    c = c * (1 + 0.016 * stain)[..., None]
    slope = normal_slopes(load(a, "NormalGL")) * 1.6 + rms(slopes(noise(52, n, 420, 90), 1), 0.05)
    dip = blur(h, 30) - h
    rough = load(a, "Roughness", True)
    save("plaster", out, soft_limit(c, 0.40, 0.84), slope, 1 - 0.5 * smooth(dip, 0.02, 0.25),
         np.clip(rough / rough.mean() * 0.86, 0.7, 0.97))


def build_shingle(out):
    a = "roof_slates_02"
    c = to_linear(load(a, "_diff_"))
    slope, ao, rough = normal_slopes(load(a, "_nor_gl_")), load(a, "_ao_", True), load(a, "_rough_", True)
    c = c / np.maximum(ao, 0.35)[..., None] ** 0.35
    m = blur(c, 110)
    c = c * (m.mean((0, 1)) / m) ** 0.85
    s = blur(c, 14)
    c = c * (s.mean((0, 1)) / s) ** 0.35  # a few shingles were much lighter than the rest
    c = regrade(c, (0.190, 0.168, 0.145), 1.0, 0.7)
    ao = np.clip(ao / np.maximum(blur(ao, 110), 0.2) * ao.mean(), 0, 1)
    save("shingle", out, c, slope, ao, np.clip(even(rough, 110, 0.8) + 0.02, 0.55, 0.95))


def build_metal(out):
    a = "Metal038"
    n = 2048
    c = even(to_linear(load(a, "Color")), 200, 0.7)
    wear = noise(61, n, 500, 20, 1.1)
    c = soft_limit(even(c, 40, 0.7), c.mean() * 0.72, c.mean() * 1.28)  # flakes of spangle stood out in clusters
    c = regrade(c, (0.600, 0.595, 0.585), 0.9, 0.6) * (1 + 0.03 * wear)[..., None]
    r = even(load(a, "Roughness", True), 200, 0.6)
    rough = 0.43 + 0.7 * (r - r.mean()) + 0.03 * wear
    slope = normal_slopes(load(a, "NormalGL"))
    slope = rms(slope, 0.05) + rms(slopes(noise(62, n, 160, 40), 1), 0.035)
    save("metal", out, soft_limit(c, 0.35, 0.85), slope, np.ones((n, n)), np.clip(rough, 0.26, 0.72), np.ones((n, n)))


def build_fabric(out):
    a = "Fabric036"
    c = even(to_linear(load(a, "Color")), 60, 0.8)
    c = regrade(c, (0.780, 0.770, 0.745), 0.8, 0.5)
    slope = normal_slopes(load(a, "NormalGL")) * 1.3
    ao = load(a, "AmbientOcclusion", True)
    rough = load(a, "Roughness", True)
    save("fabric", out, soft_limit(c, 0.42, 0.90), slope, 0.4 + 0.6 * ao, np.clip(rough / rough.mean() * 0.88, 0.75, 1))


def scratches(seed, n, count, length, radius, tile):
    """Additive mask of skate marks: long shallow arcs, faded at both ends, wrapped around the tile."""
    rng = np.random.default_rng(seed)
    acc = np.zeros(n * n)
    for _ in range(count):
        size = rng.uniform(*length) * n / tile
        bend = rng.choice([-1, 1]) / (rng.uniform(*radius) * n / tile)
        t = np.arange(0, size, 0.5)
        ang = rng.uniform(0, 2 * math.pi) + bend * t
        x = rng.uniform(0, n) + np.cumsum(np.cos(ang)) * 0.5
        y = rng.uniform(0, n) + np.cumsum(np.sin(ang)) * 0.5
        s = t / size
        w = np.sin(math.pi * s) ** 0.6 * rng.uniform(0.25, 1.0) ** 1.5 * 0.5
        w = w * (0.75 + 0.25 * np.sin(s * rng.uniform(8, 40) + rng.uniform(0, 6)))
        ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - ix, y - iy
        for dx, dy, k in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            acc += np.bincount((iy + dy) % n * n + (ix + dx) % n, w * k, n * n)
    return acc.reshape(n, n)


def fractures(seed, n, cells):
    """Fracture lines inside the ice, and the pale sheets that lean away from one side of them."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    x = x + (34 * noise(seed + 1, n, 420, 90, 1.0) + 2 * noise(seed + 2, n, 70, 14, 1.0)).astype(np.float32)
    y = y + (34 * noise(seed + 3, n, 420, 90, 1.0) + 2 * noise(seed + 4, n, 70, 14, 1.0)).astype(np.float32)
    first, second = np.full((n, n), 1e9, np.float32), np.full((n, n), 1e9, np.float32)
    owner = np.zeros((n, n), int)
    for k, (px, py) in enumerate(rng.uniform(0, n, (cells, 2)).astype(np.float32)):
        dx, dy = (x - px + n / 2) % n - n / 2, (y - py + n / 2) % n - n / 2
        d = np.hypot(dx, dy)
        near = d < first
        second = np.where(near, first, np.minimum(second, d))
        owner[near] = k
        first = np.where(near, d, first)
    gap = second - first
    fade = smooth(noise(seed + 5, n, 420, 80, 1.0), -0.5, 1.0)  # most fractures die out
    line = np.exp(-(gap / 3.6) ** 2) * fade
    lean = rng.uniform(0, 1, cells)[owner] ** 2
    return line, np.exp(-gap / 60) * lean * fade * (0.8 + 0.25 * noise(seed + 6, n, 60, 8, 0.8))


def build_ice(out):
    a = "Ice003"
    n = 2048
    y = lum(to_linear(load(a, "Color")))
    for sigma, over in ((5, 1.4), (12, 1.35), (24, 1.5)):  # drop the white specks and flakes
        y = np.minimum(y, blur(y, sigma) * over)
    y = np.log(np.maximum(y, 0.01))
    broad = even(blur(y, 14), 90, 0.92, 0.6)  # cloudy body of the ice
    broad = soft_limit((broad - broad.mean()) / broad.std(), -1.6, 1.6, 0.2)
    crack, sheet = fractures(77, n, 30)
    veil = noise(71, n, 520, 24, 1.1)
    t = np.clip(0.27 + 0.045 * broad + 0.060 * veil + 0.34 * crack + 0.17 * sheet, 0, 1)
    ramp = np.array([[0.085, 0.190, 0.270], [0.200, 0.355, 0.450], [0.430, 0.590, 0.680], [0.720, 0.810, 0.860]])
    color = np.stack([np.interp(t, [0, 0.33, 0.66, 1], ramp[:, i]) for i in range(3)], -1)
    deep = scratches(72, n, 240, (0.5, 3.2), (1.5, 14), TILE["ice"])
    light = scratches(73, n, 900, (0.15, 1.4), (0.8, 9), TILE["ice"])
    cut = np.clip(blur(deep, 0.9) * 2.4, 0, 1)
    hair = np.clip(blur(light, 0.7) * 1.1, 0, 1)
    scrape = np.clip(cut + 0.45 * hair, 0, 1)
    color = color + (np.array([0.74, 0.81, 0.86]) - color) * (0.62 * scrape)[..., None]
    frost = smooth(noise(74, n, 420, 14, 0.9), 0.0, 3.0)
    color = color + (np.array([0.70, 0.78, 0.84]) - color) * (0.16 * frost)[..., None]
    rough = 0.09 + 0.015 * veil + 0.10 * frost + 0.42 * scrape
    slope = rms(slopes(noise(75, n, 900, 160), 1), 0.012) + slopes(cut + 0.4 * hair, -0.30)
    save("ice", out, color, slope, np.ones((n, n)), np.clip(rough, 0.07, 0.65))


# ---------------------------------------------------------------- glow atlas
# Small rooms are modelled and rendered through each window opening under white light. The light colour,
# the blur and the frost on the pane are added afterwards.
def blackbody(kelvin):
    """Linear Rec.709 colour of a black body between 1700 and 4000 K, brightest channel 1."""
    t = 1000.0 / kelvin
    x = -0.2661239 * t ** 3 - 0.2343589 * t ** 2 + 0.8776956 * t + 0.179910
    if kelvin < 2222:
        y = -1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683
    else:
        y = -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
    xyz = np.array([x / y, 1.0, (1 - x - y) / y])
    rgb = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]]) @ xyz
    return np.clip(rgb / rgb.max(), 0, 1)


class Room:
    """Primitive modelling kit. The opening is the plane y = 0, the room lies at y > 0, z is measured from the floor."""

    def __init__(self, seed):
        self.scene = bpy.data.scenes.new("room")
        self.mats = {}
        self.rng = np.random.default_rng(seed)

    def mat(self, color, rough=0.6, emit=0.0, grain=0.0):
        key = (tuple(color), rough, emit, grain)
        if key not in self.mats:
            m = bpy.data.materials.new("room")
            t = m.node_tree
            b = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
            b.inputs["Base Color"].default_value = (*color, 1)
            b.inputs["Roughness"].default_value = rough
            if emit:
                b.inputs["Emission Color"].default_value = (*color, 1)
                b.inputs["Emission Strength"].default_value = emit
            if grain:
                tex, ramp = t.nodes.new("ShaderNodeTexNoise"), t.nodes.new("ShaderNodeMix")
                tex.inputs["Scale"].default_value = grain
                tex.inputs["Detail"].default_value = 6
                ramp.data_type = "RGBA"
                ramp.inputs[6].default_value = (*(c * 0.45 for c in color), 1)
                ramp.inputs[7].default_value = (*(min(c * 1.5, 1) for c in color), 1)
                t.links.new(tex.outputs[0], ramp.inputs[0])
                t.links.new(ramp.outputs[2], b.inputs["Base Color"])
            self.mats[key] = m
        return self.mats[key]

    def add(self, make, loc, scale, mat, rot=(0, 0, 0), flat=False):
        me = bpy.data.meshes.new("part")
        bm = bmesh.new()
        make(bmesh.ops, bm)
        for f in bm.faces:
            f.smooth = not flat
        bm.to_mesh(me)
        bm.free()
        me.materials.append(mat)
        ob = bpy.data.objects.new("part", me)
        ob.location, ob.scale, ob.rotation_euler = loc, scale, rot
        self.scene.collection.objects.link(ob)
        return ob

    def box(self, loc, size, mat, rot=(0, 0, 0), bevel=0.0):
        ob = self.add(lambda o, b: o.create_cube(b, size=1), loc, size, mat, rot, True)
        if bevel:
            ob.data.transform(mathutils.Matrix.Diagonal((*size, 1)))
            ob.scale = (1, 1, 1)
            mod = ob.modifiers.new("b", "BEVEL")
            mod.width, mod.segments = bevel, 4
        return ob

    def ball(self, loc, size, mat, rot=(0, 0, 0)):
        size = (size,) * 3 if np.isscalar(size) else size
        return self.add(lambda o, b: o.create_uvsphere(b, u_segments=24, v_segments=14, radius=1), loc, size, mat, rot)

    def cone(self, loc, r1, r2, h, mat, rot=(0, 0, 0)):
        return self.add(lambda o, b: o.create_cone(b, cap_ends=True, segments=28, radius1=r1, radius2=r2, depth=h),
                        loc, (1, 1, 1), mat, rot)

    def light(self, loc, power, radius=0.05):
        d = bpy.data.lights.new("lamp", "POINT")
        d.energy, d.shadow_soft_size = power, radius
        ob = bpy.data.objects.new("lamp", d)
        ob.location = loc
        self.scene.collection.objects.link(ob)

    # --- furniture
    def shell(self, wall, floor=(0.16, 0.09, 0.05), w=3.4, d=2.6, h=2.6, panel=None):
        m = self.mat(wall, 0.85, 0, 1.5)
        wood = self.mat(floor, 0.5, 0, 6)
        self.box((0, d + 0.05, h / 2), (w, 0.1, h), m)
        self.box((-w / 2 - 0.05, d / 2, h / 2), (0.1, d, h), m)
        self.box((w / 2 + 0.05, d / 2, h / 2), (0.1, d, h), m)
        self.box((0, d / 2, -0.05), (w, d, 0.1), wood)
        self.box((0, d / 2, h + 0.05), (w, d, 0.1), self.mat((0.5, 0.42, 0.34), 0.8))
        for x in (-1.0, 0.0, 1.0):  # ceiling beams
            self.box((x, d / 2, h - 0.07), (0.13, d, 0.14), wood)
        if panel:
            for i in range(int(w / 0.16)):
                self.box((-w / 2 + 0.08 + i * 0.16, d - 0.015, 0.5), (0.15, 0.03, 1.0), self.mat(panel, 0.55, 0, 5), bevel=0.008)
            self.box((0, d - 0.03, 1.02), (w, 0.07, 0.05), self.mat(panel, 0.5, 0, 5))

    def curtain(self, x, width, z0, z1, color, y=0.10):
        """Pleated curtain hanging just behind the glass."""
        n = 60
        xs = np.linspace(-width / 2, width / 2, n)
        ys = 0.022 * np.sin(np.linspace(0, width * 75, n) + 0.6 * np.sin(np.linspace(0, 9, n)))
        verts = [(float(px), float(py * (1.25 if z == z0 else 0.8)), z) for z in (z0, z1) for px, py in zip(xs, ys)]
        me = bpy.data.meshes.new("curtain")
        me.from_pydata(verts, [], [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)])
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        m = bpy.data.materials.new("curtain")
        t = m.node_tree
        t.nodes.clear()
        out, both = t.nodes.new("ShaderNodeOutputMaterial"), t.nodes.new("ShaderNodeMixShader")
        both.inputs[0].default_value = 0.65  # mostly lit from the room behind it
        for k, kind in ((1, "ShaderNodeBsdfDiffuse"), (2, "ShaderNodeBsdfTranslucent")):
            n = t.nodes.new(kind)
            n.inputs["Color"].default_value = (*color, 1)
            t.links.new(n.outputs[0], both.inputs[k])
        t.links.new(both.outputs[0], out.inputs["Surface"])
        me.materials.append(m)
        ob = bpy.data.objects.new("curtain", me)
        ob.location = (x, y, 0)
        self.scene.collection.objects.link(ob)

    def shade_lamp(self, x, y, z, s=1.0, power=16):
        self.cone((x, y, z + 0.015 * s), 0.07 * s, 0.07 * s, 0.03 * s, self.mat((0.25, 0.14, 0.06), 0.4))
        self.cone((x, y, z + 0.14 * s), 0.018 * s, 0.03 * s, 0.24 * s, self.mat((0.30, 0.17, 0.08), 0.35))
        self.cone((x, y, z + 0.34 * s), 0.15 * s, 0.09 * s, 0.19 * s, self.mat((1.0, 0.86, 0.66), 0.8, 1.1))
        self.light((x, y - 0.02, z + 0.50 * s), power * 0.5, 0.08)
        self.light((x, y - 0.17 * s, z + 0.22 * s), power * 0.5, 0.06)

    def candle(self, x, y, z, h=0.12, power=0.8):
        self.cone((x, y, z + h / 2), 0.02, 0.02, h, self.mat((0.80, 0.70, 0.52), 0.6, 0.15))
        self.ball((x, y, z + h + 0.025), (0.009, 0.009, 0.024), self.mat((1.0, 0.85, 0.55), 0.5, 30))
        self.light((x, y - 0.02, z + h + 0.05), power, 0.015)

    def tree(self, x, y, h):
        green = [self.mat(c, 0.85, 0, 30) for c in ((0.035, 0.085, 0.035), (0.05, 0.11, 0.045))]
        self.cone((x, y, 0.10), 0.05, 0.05, 0.2, self.mat((0.2, 0.1, 0.05)))
        for k in range(260):  # short overlapping boughs instead of clean cones
            t = (k + 0.5) / 260
            a, r = k * 2.39996, (1 - t) * h * 0.30 + 0.02
            self.cone((x + 0.55 * r * math.cos(a), y + 0.55 * r * math.sin(a), 0.2 + t * (h - 0.25)), 0.055, 0.01, r * 1.05 + 0.05,
                      green[k % 2], (0, math.radians(108), a))
        for k in range(60):
            t = (k + 0.5) / 60
            a, r = k * 2.39996 + 0.4, (1 - t) * h * 0.30 + 0.05
            loc = (x + r * math.cos(a), y + r * math.sin(a), 0.2 + t * (h - 0.27))
            if k % 3:
                self.ball(loc, 0.011, self.mat((1.0, 0.86, 0.60), 0.5, 26))
            else:
                self.ball(loc, 0.036, self.mat(((0.55, 0.03, 0.02), (0.75, 0.45, 0.10), (0.7, 0.65, 0.6))[k // 3 % 3], 0.2))
        self.ball((x, y, h + 0.02), 0.045, self.mat((1.0, 0.8, 0.4), 0.4, 9))
        self.light((x, y - 0.35, h * 0.6), 2.5, 0.2)

    def books(self, x0, x1, y, z):
        x = x0
        tones = ((0.30, 0.05, 0.04), (0.07, 0.12, 0.09), (0.08, 0.10, 0.20), (0.42, 0.27, 0.12), (0.55, 0.45, 0.32), (0.16, 0.08, 0.05))
        while x < x1 - 0.05:
            w, h = self.rng.uniform(0.022, 0.050), self.rng.uniform(0.17, 0.25)
            if self.rng.random() < 0.10:
                x += self.rng.uniform(0.04, 0.12)
                continue
            self.box((x + w / 2, y, z + h / 2), (w * 0.94, 0.16, h), self.mat(tones[self.rng.integers(6)], 0.6),
                     (0, self.rng.uniform(-0.03, 0.05), 0))
            x += w

    def shelf(self, w, y, zs, tone=(0.24, 0.13, 0.07), depth=0.24, x=0.0):
        m = self.mat(tone, 0.5, 0, 5)
        for z in zs:
            self.box((x, y, z - 0.015), (w, depth, 0.03), m)
        for side in (-w / 2, w / 2):
            self.box((x + side, y, (zs[0] + zs[-1]) / 2 + 0.1), (0.035, depth, zs[-1] - zs[0] + 0.25), m)

    def pendant(self, x, y, z, ceiling=2.6, power=22, color=(0.10, 0.16, 0.13)):
        self.cone((x, y, (z + 0.1 + ceiling) / 2), 0.006, 0.006, ceiling - z - 0.1, self.mat((0.03, 0.03, 0.03)))
        self.cone((x, y, z + 0.06), 0.15, 0.03, 0.13, self.mat(color, 0.35))
        self.ball((x, y, z), 0.045, self.mat((1.0, 0.9, 0.7), 0.5, 22))
        self.light((x, y, z - 0.07), power, 0.05)

    def picture(self, x, y, z, w, h, tone):
        self.box((x, y, z), (w, 0.03, h), self.mat((0.45, 0.28, 0.10), 0.35), bevel=0.01)
        self.box((x, y - 0.018, z), (w * 0.8, 0.01, h * 0.78), self.mat(tone, 0.6, 0, 9))

    # --- the views
    def view(self, name):
        getattr(self, "view_" + name.replace("-", "_"))()

    def view_window_a(self):
        self.shell((0.62, 0.50, 0.36), panel=(0.30, 0.18, 0.10))
        self.tree(-0.36, 1.75, 1.95)
        self.box((0.62, 2.0, 0.42), (0.62, 0.55, 0.26), self.mat((0.36, 0.08, 0.05), 0.9), bevel=0.08)
        self.box((0.62, 2.28, 0.80), (0.64, 0.18, 0.80), self.mat((0.36, 0.08, 0.05), 0.9), bevel=0.08)
        self.picture(0.45, 2.57, 1.72, 0.52, 0.40, (0.30, 0.34, 0.30))
        self.box((0.24, 1.15, 0.66), (0.36, 0.36, 0.04), self.mat((0.28, 0.15, 0.08), 0.4))
        self.shade_lamp(0.24, 1.15, 0.90, 1.0, 20)
        self.box((0.24, 1.15, 0.78), (0.20, 0.16, 0.20), self.mat((0.16, 0.20, 0.14), 0.6))
        self.curtain(-0.43, 0.22, 0.6, 2.2, (0.62, 0.52, 0.38))

    def view_window_b(self):
        self.shell((0.52, 0.42, 0.31))
        stone = [self.mat(c, 0.85, 0, 8) for c in ((0.34, 0.29, 0.24), (0.27, 0.23, 0.19), (0.40, 0.34, 0.27))]
        for row in range(20):  # chimney breast with the hearth left open
            z = 0.06 + row * 0.13
            for k in range(8):
                x = -0.78 + k * 0.20 + (row % 2) * 0.10
                if abs(x) < 0.36 and z < 1.08:
                    continue
                self.box((x, 2.2, z), (0.19, 0.5, 0.12), stone[(row * 3 + k * 5) % 3], bevel=0.018)
        self.box((0, 2.5, 0.6), (0.9, 0.05, 1.2), self.mat((0.05, 0.035, 0.03), 0.9))
        for k, a in enumerate((0.3, -0.35, 0.1)):
            self.cone((0.02 * k, 2.15, 0.62 + 0.06 * k), 0.05, 0.045, 0.55, self.mat((0.12, 0.06, 0.03), 0.9), (math.pi / 2, 0, math.pi / 2 + a))
        for k in range(16):
            f = self.rng.uniform(0, 1)
            self.ball((self.rng.uniform(-0.2, 0.2), 2.12, 0.74 + 0.16 * f), (0.035, 0.03, 0.12 - 0.05 * f),
                      self.mat((1.0, 0.62 - 0.12 * (k % 3), 0.22), 0.5, 3.2), (0, self.rng.uniform(-0.3, 0.3), 0))
        self.light((0, 1.90, 0.80), 13, 0.16)
        self.box((0, 1.98, 1.24), (1.75, 0.34, 0.09), self.mat((0.26, 0.14, 0.07), 0.45, 0, 5), bevel=0.012)
        for x, c in ((-0.32, (0.50, 0.05, 0.04)), (-0.10, (0.10, 0.22, 0.10)), (0.14, (0.50, 0.05, 0.04)), (0.36, (0.62, 0.52, 0.40))):
            self.box((x, 1.78, 1.08), (0.085, 0.05, 0.22), self.mat(c, 0.95), bevel=0.02)
            self.box((x + 0.03, 1.77, 0.97), (0.14, 0.05, 0.08), self.mat(c, 0.95), bevel=0.02)
            self.box((x, 1.775, 1.18), (0.10, 0.06, 0.05), self.mat((0.75, 0.68, 0.58), 0.95), bevel=0.015)
        for x, h in ((-0.40, 0.18), (-0.30, 0.11), (0.33, 0.14), (0.43, 0.20)):
            self.candle(x, 1.95, 1.285, h, 1.6)
        self.picture(0, 1.93, 1.72, 0.46, 0.58, (0.24, 0.30, 0.34))
        self.curtain(0.42, 0.20, 0.6, 2.2, (0.55, 0.30, 0.20))

    def view_window_c(self):
        self.shell((0.48, 0.40, 0.30))
        self.shelf(1.7, 2.45, (0.45, 0.80, 1.13, 1.46, 1.79, 2.12))
        for k, z in enumerate((0.45, 0.80, 1.13, 1.46, 1.79)):
            self.books(-0.82, 0.82, 2.42, z)
        self.box((0.05, 1.05, 0.88), (1.3, 0.6, 0.05), self.mat((0.30, 0.17, 0.09), 0.35, 0, 5), bevel=0.01)
        self.shade_lamp(0.20, 1.05, 0.905, 1.25, 32)
        self.box((-0.18, 0.98, 0.93), (0.24, 0.17, 0.05), self.mat((0.40, 0.10, 0.06), 0.6), (0, 0, 0.3))
        self.box((-0.16, 0.98, 0.975), (0.20, 0.15, 0.035), self.mat((0.60, 0.50, 0.36), 0.6), (0, 0, -0.1))
        self.cone((-0.02, 0.86, 0.95), 0.035, 0.042, 0.09, self.mat((0.62, 0.58, 0.52), 0.25))
        self.curtain(-0.42, 0.24, 0.6, 2.2, (0.34, 0.42, 0.30))
        self.curtain(0.45, 0.12, 0.6, 2.2, (0.34, 0.42, 0.30))

    def view_window_d(self):
        self.shell((0.64, 0.55, 0.42), panel=(0.42, 0.36, 0.27))
        self.pendant(0.03, 1.25, 1.56, power=40, color=(0.38, 0.08, 0.05))
        self.box((0, 1.25, 0.86), (1.5, 0.75, 0.05), self.mat((0.36, 0.21, 0.11), 0.4, 0, 5), bevel=0.012)
        self.box((0, 1.25, 0.888), (0.42, 0.77, 0.008), self.mat((0.45, 0.06, 0.05), 0.9))
        for x in (-0.36, 0.36):
            self.cone((x, 1.12, 0.892), 0.12, 0.135, 0.016, self.mat((0.75, 0.70, 0.62), 0.2))
            self.cone((x * 0.55, 1.35, 0.95), 0.03, 0.045, 0.12, self.mat((0.70, 0.55, 0.35), 0.15))
        self.ball((0.0, 1.22, 0.96), (0.13, 0.13, 0.07), self.mat((0.50, 0.30, 0.13), 0.6))
        for k in range(5):
            self.ball((0.07 * math.cos(k * 1.26), 1.2 + 0.07 * math.sin(k * 1.26), 1.03), 0.036, self.mat((0.55, 0.07, 0.03), 0.3))
        self.shelf(1.25, 2.45, (1.42, 1.78), depth=0.2)
        for k in range(11):
            x, z = -0.52 + 0.105 * k, 1.42
            self.cone((x, 2.42, z + 0.075), 0.040, 0.036, 0.15, self.mat(((0.55, 0.40, 0.22), (0.45, 0.14, 0.07), (0.30, 0.34, 0.20), (0.7, 0.62, 0.5))[k % 4], 0.3))
        for k in range(7):
            self.cone((-0.48 + 0.16 * k, 2.42, 1.86), 0.07, 0.075, 0.13, self.mat((0.72, 0.66, 0.56), 0.25))
        self.curtain(-0.40, 0.18, 1.35, 2.2, (0.66, 0.58, 0.46))
        self.curtain(0.40, 0.18, 1.35, 2.2, (0.66, 0.58, 0.46))

    def view_door_light(self):
        self.shell((0.60, 0.48, 0.34), w=1.5, d=2.4, panel=(0.32, 0.19, 0.10))
        self.box((0.0, 2.36, 1.0), (0.72, 0.06, 2.0), self.mat((0.30, 0.17, 0.09), 0.5, 0, 5))
        self.box((-0.33, 1.7, 1.52), (0.30, 0.16, 0.62), self.mat((0.28, 0.10, 0.07), 0.95), bevel=0.07)
        self.box((0.22, 1.9, 1.02), (0.7, 0.3, 0.05), self.mat((0.28, 0.15, 0.08), 0.4))
        self.shade_lamp(0.04, 1.8, 1.05, 1.15, 16)

    def loaf(self, x, y, z, kind):
        c = ((0.52, 0.27, 0.10), (0.42, 0.20, 0.07), (0.62, 0.37, 0.16))[self.rng.integers(3)]
        m = self.mat(c, 0.6, 0, 14)
        cut = self.mat((0.74, 0.55, 0.32), 0.8)
        turn = self.rng.uniform(-0.25, 0.25)
        if kind == 0:  # round country loaf
            self.ball((x, y, z + 0.055), (0.11, 0.11, 0.075), m)
            for k in (-1, 0, 1):
                self.box((x + 0.045 * k, y, z + 0.122 - 0.012 * abs(k)), (0.010, 0.12, 0.012), cut, (0, 0, turn))
        elif kind == 1:  # long loaf
            self.ball((x, y, z + 0.045), (0.17, 0.06, 0.055), m, (0, 0, turn))
            for k in (-2, -1, 0, 1, 2):
                self.box((x + 0.05 * k, y, z + 0.095 - 0.004 * k * k), (0.012, 0.07, 0.012), cut, (0, 0, 0.6 + turn))
        elif kind == 2:  # rolls
            for dx, dy, dz in ((-0.07, 0, 0), (0.07, 0.01, 0), (0, -0.06, 0), (0, 0.02, 0.075)):
                self.ball((x + dx, y + dy, z + 0.04 + dz), (0.066, 0.066, 0.048), m)
        else:  # pretzel ring
            me = [(x + 0.075 * math.cos(a), y, z + 0.09 + 0.075 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 14)[:-1]]
            for loc in me:
                self.ball(loc, 0.026, m)

    def view_shopfront_bakery(self):
        self.shell((0.58, 0.46, 0.33), w=4.4, d=2.4, panel=(0.40, 0.26, 0.15))
        for x in (-0.72, 0.0, 0.72):
            self.pendant(x, 1.05, 1.62, power=26, color=(0.16, 0.10, 0.06))
        self.shelf(3.4, 2.2, (0.75, 1.08, 1.41, 1.74), depth=0.34)
        for r, z in enumerate((0.75, 1.08, 1.41, 1.74)):
            for k in range(11):
                if self.rng.random() < 0.9:
                    self.loaf(-1.5 + 0.30 * k + self.rng.uniform(-0.03, 0.03), 2.12, z, (r + k // 3) % 3)
        # stepped display right behind the glass
        cloth = self.mat((0.66, 0.60, 0.50), 0.9)
        self.box((0, 0.62, 0.66), (2.6, 0.42, 0.10), self.mat((0.34, 0.20, 0.11), 0.5, 0, 5), bevel=0.01)
        self.box((0, 0.30, 0.52), (2.6, 0.40, 0.08), self.mat((0.34, 0.20, 0.11), 0.5, 0, 5), bevel=0.01)
        self.box((0, 0.60, 0.715), (2.2, 0.36, 0.012), cloth)
        for x, kind in ((-0.92, 0), (-0.60, 1), (-0.26, 0), (0.34, 2), (0.64, 1), (0.95, 0)):
            self.loaf(x, 0.58, 0.72, kind)
        for x, kind in ((-0.85, 2), (-0.50, 3), (-0.30, 3), (0.28, 0), (0.62, 2), (0.92, 3)):
            self.loaf(x, 0.28, 0.56, kind)
        # iced ring cake on a stand
        self.cone((0.03, 0.60, 0.80), 0.03, 0.03, 0.16, self.mat((0.72, 0.68, 0.60), 0.2))
        self.cone((0.03, 0.60, 0.885), 0.17, 0.17, 0.015, self.mat((0.72, 0.68, 0.60), 0.2))
        self.cone((0.03, 0.60, 0.95), 0.14, 0.13, 0.12, self.mat((0.36, 0.17, 0.08), 0.7))
        self.cone((0.03, 0.60, 1.02), 0.137, 0.12, 0.03, self.mat((0.82, 0.78, 0.70), 0.4))
        for k in range(8):
            self.ball((0.03 + 0.095 * math.cos(k * 0.785), 0.60 + 0.095 * math.sin(k * 0.785), 1.045), 0.017, self.mat((0.60, 0.04, 0.03), 0.3))
        for x in (-1.0, 1.0):  # baguettes standing in baskets
            self.cone((x * 0.98, 0.95, 0.80), 0.12, 0.15, 0.26, self.mat((0.40, 0.25, 0.12), 0.9, 0, 40))
            for k in range(7):
                a = k * 0.9
                self.ball((x * 0.98 + 0.07 * math.cos(a), 0.95 + 0.07 * math.sin(a), 1.02), (0.032, 0.032, 0.26),
                          self.mat((0.55, 0.30, 0.12), 0.6, 0, 14), (0.12 * math.sin(a), 0.14 * math.cos(a), 0))

    def bear(self, x, y, z, s, tone):
        m, light = self.mat(tone, 0.95, 0, 40), self.mat((0.62, 0.48, 0.32), 0.95)
        dark = self.mat((0.02, 0.015, 0.01), 0.25)
        self.ball((x, y, z + 0.16 * s), (0.12 * s, 0.10 * s, 0.15 * s), m)
        self.ball((x, y - 0.045 * s, z + 0.15 * s), (0.08 * s, 0.07 * s, 0.10 * s), light)
        self.ball((x, y - 0.01, z + 0.37 * s), 0.10 * s, m)
        self.ball((x, y - 0.09 * s, z + 0.345 * s), (0.045 * s, 0.04 * s, 0.035 * s), light)
        self.ball((x, y - 0.13 * s, z + 0.36 * s), 0.014 * s, dark)
        for k in (-1, 1):
            self.ball((x + 0.075 * k * s, y, z + 0.455 * s), 0.038 * s, m)
            self.ball((x + 0.037 * k * s, y - 0.092 * s, z + 0.395 * s), 0.011 * s, dark)
            self.ball((x + 0.135 * k * s, y - 0.04 * s, z + 0.20 * s), (0.042 * s, 0.045 * s, 0.09 * s), m, (0.5, -0.5 * k, 0))
            self.ball((x + 0.085 * k * s, y - 0.12 * s, z + 0.045 * s), (0.05 * s, 0.085 * s, 0.048 * s), m)
        self.box((x, y - 0.075 * s, z + 0.275 * s), (0.11 * s, 0.04 * s, 0.035 * s), self.mat((0.55, 0.04, 0.03), 0.6), bevel=0.01)

    def gift(self, x, y, z, s, tone, ribbon):
        self.box((x, y, z + s / 2), (s, s, s), self.mat(tone, 0.5), bevel=0.006)
        r = self.mat(ribbon, 0.35)
        self.box((x, y, z + s / 2), (s * 0.18, s * 1.02, s * 1.02), r)
        self.box((x, y, z + s / 2), (s * 1.02, s * 0.18, s * 1.02), r)
        for k in (-1, 1):
            self.ball((x + 0.15 * s * k, y, z + 1.08 * s), (0.17 * s, 0.07 * s, 0.09 * s), r, (0, -0.4 * k, 0))

    def soldier(self, x, y, z, s):
        red, blue, skin = self.mat((0.50, 0.04, 0.03), 0.35), self.mat((0.06, 0.09, 0.20), 0.4), self.mat((0.72, 0.48, 0.32), 0.5)
        black, gold = self.mat((0.03, 0.03, 0.03), 0.4), self.mat((0.70, 0.45, 0.12), 0.3)
        for k in (-1, 1):
            self.cone((x + 0.03 * k * s, y, z + 0.08 * s), 0.026 * s, 0.026 * s, 0.16 * s, blue)
            self.cone((x + 0.078 * k * s, y, z + 0.24 * s), 0.019 * s, 0.022 * s, 0.16 * s, red)
        self.cone((x, y, z + 0.24 * s), 0.058 * s, 0.062 * s, 0.17 * s, red)
        self.cone((x, y, z + 0.17 * s), 0.061 * s, 0.061 * s, 0.022 * s, gold)
        self.ball((x, y, z + 0.37 * s), 0.048 * s, skin)
        self.cone((x, y, z + 0.45 * s), 0.052 * s, 0.056 * s, 0.13 * s, black)
        self.cone((x, y, z + 0.395 * s), 0.056 * s, 0.056 * s, 0.012 * s, gold)

    def view_shopfront_toy(self):
        self.shell((0.50, 0.46, 0.36), w=4.4, d=2.4, panel=(0.22, 0.28, 0.24))
        for x in (-0.72, 0.0, 0.72):
            self.pendant(x, 1.05, 1.64, power=26, color=(0.40, 0.07, 0.05))
        self.shelf(3.4, 2.2, (0.75, 1.10, 1.45, 1.80), tone=(0.34, 0.22, 0.13), depth=0.34)
        paint = ((0.55, 0.06, 0.04), (0.10, 0.25, 0.14), (0.72, 0.48, 0.14), (0.12, 0.18, 0.36), (0.72, 0.64, 0.52))
        for r, z in enumerate((0.75, 1.10, 1.45, 1.80)):
            for k in range(12):
                x, pick = -1.52 + 0.277 * k + self.rng.uniform(-0.03, 0.03), int(self.rng.integers(5))
                tone = paint[int(self.rng.integers(5))]
                if pick == 0:
                    self.bear(x, 2.12, z, 0.55, ((0.42, 0.24, 0.11), (0.58, 0.42, 0.26))[k % 2])
                elif pick == 1:
                    self.gift(x, 2.12, z, self.rng.uniform(0.13, 0.2), tone, paint[(k + 2) % 5])
                elif pick == 2:
                    self.ball((x, 2.1, z + 0.09), 0.09, self.mat(tone, 0.3))
                elif pick == 3:
                    self.soldier(x, 2.1, z, 0.52)
                else:
                    self.box((x, 2.14, z + 0.10), (0.20, 0.16, 0.20), self.mat(tone, 0.6), bevel=0.006)
        wood = self.mat((0.36, 0.22, 0.12), 0.5, 0, 5)
        self.box((0, 0.68, 0.64), (2.6, 0.44, 0.10), wood, bevel=0.01)
        self.box((0, 0.32, 0.52), (2.6, 0.40, 0.08), wood, bevel=0.01)
        self.bear(-0.74, 0.66, 0.69, 1.05, (0.46, 0.26, 0.12))
        self.bear(0.44, 0.66, 0.69, 0.80, (0.60, 0.44, 0.28))
        self.soldier(0.80, 0.66, 0.69, 1.05)
        self.soldier(1.00, 0.66, 0.69, 1.05)
        self.gift(-0.36, 0.68, 0.69, 0.22, paint[1], paint[2])
        self.gift(-0.12, 0.70, 0.69, 0.16, paint[0], paint[4])
        # drum
        self.cone((0.14, 0.66, 0.78), 0.13, 0.13, 0.17, self.mat(paint[0], 0.4))
        for z in (0.70, 0.865):
            self.cone((0.14, 0.66, z), 0.137, 0.137, 0.022, self.mat(paint[2], 0.3))
        self.cone((0.14, 0.66, 0.88), 0.125, 0.125, 0.008, self.mat((0.78, 0.72, 0.60), 0.6))
        # train on the front step
        for k, tone in enumerate((paint[0], paint[1], paint[2], paint[3])):
            x = -0.62 + 0.25 * k
            self.box((x, 0.28, 0.625), (0.20, 0.10, 0.04), self.mat((0.12, 0.08, 0.06), 0.5))
            for dx in (-0.06, 0.06):
                self.cone((x + dx, 0.225, 0.592), 0.032, 0.032, 0.02, self.mat((0.05, 0.04, 0.04), 0.4), (math.pi / 2, 0, 0))
            if k == 0:
                self.cone((x - 0.03, 0.28, 0.69), 0.045, 0.045, 0.15, self.mat(tone, 0.35), (0, math.pi / 2, 0))
                self.box((x + 0.07, 0.28, 0.72), (0.08, 0.10, 0.16), self.mat(tone, 0.35), bevel=0.005)
                self.cone((x - 0.07, 0.28, 0.76), 0.014, 0.024, 0.08, self.mat((0.05, 0.04, 0.04), 0.4))
            else:
                self.box((x, 0.28, 0.685), (0.18, 0.09, 0.08), self.mat(tone, 0.4), bevel=0.005)
                self.ball((x, 0.28, 0.735), (0.075, 0.04, 0.03), self.mat(paint[(k + 1) % 5], 0.4))
        for x, r, t in ((0.62, 0.075, 2), (0.50, 0.05, 3), (0.93, 0.085, 0)):
            self.ball((x, 0.28, 0.56 + r), r, self.mat(paint[t], 0.25))

    def render(self, w, h, px, py, centre):
        """Linear image of the opening w x h metres, seen from 3.2 m outside."""
        s, dist = self.scene, 3.2
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        s.collection.objects.link(cam)
        s.camera = cam
        cam.location, cam.rotation_euler = (0, -dist, centre), (math.pi / 2, 0, 0)
        cam.data.angle = 2 * math.atan(max(w, h) / 2 / dist)
        cam.data.clip_start = dist
        s.render.engine = "CYCLES"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "METAL"
        s.cycles.device = "GPU"
        s.cycles.samples, s.cycles.seed, s.cycles.use_adaptive_sampling = 192, 0, False
        s.cycles.use_denoising, s.cycles.denoiser = True, "OPENIMAGEDENOISE"
        s.cycles.sample_clamp_indirect = 4
        s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = px, py, 100
        s.render.pixel_aspect_x, s.render.pixel_aspect_y = 1, 1
        s.render.image_settings.file_format = "OPEN_EXR"
        s.render.image_settings.color_depth = "32"
        s.render.use_compositing = s.render.use_sequencer = False
        path = os.path.join(bpy.app.tempdir, "room.exr")
        s.render.filepath = path
        bpy.ops.render.render(write_still=True, scene=s.name)
        img = bpy.data.images.load(path)
        a = np.empty(px * py * img.channels, np.float32)
        img.pixels.foreach_get(a)
        a = a.reshape(py, px, img.channels)[..., :3].astype(np.float64)
        bpy.data.images.remove(img)
        for ob in list(s.objects):
            bpy.data.objects.remove(ob)
        bpy.data.scenes.remove(s)
        return a


def blur_clamped(a, sigma):
    p = int(sigma * 3) + 1
    pad = np.pad(a, ((p, p), (p, p)) + ((0, 0),) * (a.ndim - 2), "edge")
    return blur(pad, sigma)[p:-p, p:-p]


def frost_mask(seed, w, h, amount=1.0):
    """Ice on the pane: thick in the corners and along the lower edge, feathered inwards."""
    size = 2048
    y, x = np.mgrid[0:h, 0:w]
    edge = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y * 0.75, (h - 1 - y) * 1.25)) / 60.0
    corner = np.minimum(np.hypot(x, y * 0.8), np.hypot(w - 1 - x, y * 0.8)) / 150.0
    big = noise(seed, size, 260, 30, 1.2)[:h, :w]
    # crystals: fine grain combed outwards from the corners by a slowly turning direction
    turn = noise(seed + 2, size, 500, 200, 1.0)[:h, :w] * 1.2
    grains = [blur(noise(seed + 3 + i, size, 40, 2.5, 0.6), *sg)[:h, :w] for i, sg in enumerate(((7, 0.8), (0.8, 7), (3, 3)))]
    grains = [g / g.std() for g in grains]
    way = [np.maximum(np.cos(turn), 0), np.maximum(np.sin(np.abs(turn)), 0), 0.5 * np.ones((h, w))]
    ridges = np.clip(0.5 + 0.26 * sum(g * k for g, k in zip(grains, way)), 0, 1)
    d = np.minimum(edge, corner) + 0.30 * big - 0.22 * (ridges - 0.5)
    return np.clip(1 - smooth(d, -0.10, 1.20), 0, 1) * amount, ridges


def balance(lit, kelvin, level):
    """Light a neutral picture with a black body. Half of the tint of the room's own colours is taken back, so
    that the average stays near the lamp colour, and the average luminance becomes level."""
    lit = lit * blackbody(kelvin)
    mean = lit.mean((0, 1))
    goal = blackbody(kelvin)
    lit = lit * ((goal / lum(goal)) / (mean / lum(mean))) ** 0.55
    return lit * level / lum(lit).mean()


def pane(image, seed, kelvin, level, peak=0.92, amount=1.0):
    """Turn a white-light interior into the emissive and base colour of a frosted window."""
    h, w = image.shape[:2]
    frost, ridges = frost_mask(seed, w, h, amount)
    layers = [image, blur_clamped(image, 2.2), blur_clamped(image, 6), blur_clamped(image, 16), blur_clamped(image, 42)]
    # a thin film of condensation blurs the whole pane, the frost blurs it more
    f = np.clip(1.15 + 2.6 * frost, 0, 4)[..., None]
    seen = sum(layer * np.clip(1 - np.abs(f - k), 0, 1) for k, layer in enumerate(layers))
    haze = layers[4]
    seen = seen * (1 - 0.10 - 0.25 * frost[..., None]) + haze * (0.10 + (0.16 + 0.42 * ridges) * frost)[..., None]
    y = lum(seen)
    gain = 0.22 / np.exp(np.log(np.maximum(y, 1e-4)).mean())
    y2 = y * gain
    y2 = np.where(y2 > 0.22, 0.22 + (peak - 0.22) * (1 - np.exp(-(y2 - 0.22) / 1.1)), y2)
    lit = seen * (y2 / np.maximum(y, 1e-6))[..., None]
    lit = balance(lit, kelvin, level)
    base = np.array([0.030, 0.034, 0.040]) + (0.06 + 0.42 * ridges * frost + 0.16 * frost)[..., None] * np.array([0.92, 0.97, 1.0])
    return np.clip(lit, 0, 1), base


def stained_glass(w, h, scale):
    """Arched church window: leaded glass lit by candles. Pixel size is 1 / scale metres, spring line at 1.9 m."""
    y, x = np.mgrid[0:h, 0:w]
    x, y = (x + 0.5) / scale - 0.5, (y + 0.5) / scale
    rng = np.random.default_rng(91)
    # distance to the outline of the round-headed opening, negative inside
    rim = np.where(y > 1.9, np.hypot(x, y - 1.9), np.abs(x)) - 0.5
    rim = np.maximum(rim, -y)
    red, blue, green = (0.62, 0.030, 0.018), (0.010, 0.085, 0.85), (0.10, 0.27, 0.050)
    amber, gold, pale = (0.95, 0.36, 0.045), (1.0, 0.52, 0.12), (0.95, 0.62, 0.27)
    color, lead = np.zeros((h, w, 3)), np.full((h, w), 9.0)
    piece = np.zeros((h, w), int)

    def paint(mask, tone, ids):
        color[mask] = tone
        piece[mask] = ids[mask] if isinstance(ids, np.ndarray) else ids

    def line(d, mask=None):
        nonlocal lead
        lead = np.minimum(lead, np.where(mask, np.abs(d), 9.0) if mask is not None else np.abs(d))

    # diamond quarries in the field
    u, v = x / 0.15 + y / 0.21, x / 0.15 - y / 0.21
    iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
    ids = (iu * 73 + iv * 151) % 997
    field = np.stack([np.choose(ids % 7, [pale[i], gold[i], pale[i], amber[i], pale[i], green[i] * 2.2, gold[i]]) for i in range(3)], -1)
    color[:], piece[:] = field, ids
    n = math.hypot(1 / 0.15, 1 / 0.21)
    line(np.minimum(np.minimum(u - iu, 1 + iu - u), np.minimum(v - iv, 1 + iv - v)) / n)
    # medallions
    for cx, cy, r, ring, petal, heart in ((0, 0.50, 0.29, blue, red, gold), (0, 1.17, 0.29, red, blue, pale), (0, 1.86, 0.31, blue, amber, red)):
        d, a = np.hypot(x - cx, y - cy), np.arctan2(y - cy, x - cx)
        inside = d < r
        lead = np.where(inside, 9.0, lead)
        seg = np.floor(a / (math.pi / 6)).astype(int)
        paint(inside, ring, 1000 + seg + int(cy * 100))
        line((a / (math.pi / 6) - seg - 0.5) * math.pi / 6 * d, inside & (d > r * 0.80))
        line(d - r * 0.80, inside)
        a8 = (a + math.pi / 8) % (math.pi / 4) - math.pi / 8
        leaf = r * (0.42 + 0.34 * np.cos(8 * a8))  # eight rounded petals
        body = d < r * 0.80
        k8 = np.floor((a + math.pi / 8) / (math.pi / 4)).astype(int)
        paint(body, green, 2000 + k8 + int(cy * 100))
        paint(d < leaf, petal, 3000 + k8 + int(cy * 100))
        line((d - leaf) * 0.75, body & (d > r * 0.26))
        line((np.abs(a8) - math.pi / 8) * d, body & (d > r * 0.26))
        core = d < r * 0.26
        lead = np.where(core, 9.0, lead)
        paint(core, heart, 4000 + int(cy * 100))
        line(d - r * 0.26)
        line(d - r)
    # border that follows the arch
    border = rim > -0.105
    lead = np.where(border, 9.0, lead)
    run = np.where(y > 1.9, 1.9 + np.arctan2(y - 1.9, np.abs(x)) * 0.5, y)
    run = np.where((-y > np.abs(x) - 0.5) & (y < 0.105), 10 + np.abs(x), run)
    b = np.floor(run / 0.157).astype(int)
    paint(border & (b % 2 == 0), red, 5000 + b + 50 * (x > 0))
    paint(border & (b % 2 == 1), blue, 5000 + b + 50 * (x > 0))
    line(np.minimum(run - b * 0.157, (b + 1) * 0.157 - run), border)
    line(rim + 0.105)
    paint(rim > -0.028, gold, 6000 + b)
    lead = np.where(rim > -0.026, 9.0, lead)
    line(rim + 0.028)
    # every piece has its own density; the glass itself is streaky and seedy
    tone = rng.uniform(0.62, 1.20, 8000)[piece % 8000]
    size = 2048
    streak = noise(92, size, 120, 8, 1.0)[:h, :w]
    streak = 1 + 0.16 * streak + 0.07 * noise(93, size, 14, 3, 0.5)[:h, :w]
    glow = 0.30 + 0.95 * np.exp(-((x / 0.42) ** 2 + ((y - 0.75) / 0.62) ** 2)) + 0.45 * np.exp(-((x - 0.12) ** 2 + (y - 1.75) ** 2) / 0.09)
    glow = glow * (1 + 0.12 * noise(94, size, 420, 90, 1.0)[:h, :w])
    came = smooth(lead, 0.0045, 0.0085)
    lit = color * (tone * streak * glow * (0.04 + 0.96 * came))[..., None]
    lit = 0.90 * lit + 0.10 * blur_clamped(lit, 14)
    base = (0.05 + 0.10 * color / max(gold)) * came[..., None] + 0.09 * (1 - came)[..., None]
    frost, ridges = frost_mask(95, w, h, 0.45)
    lit = lit * (1 - 0.25 * frost)[..., None] + blur_clamped(lit, 12) * (0.22 * frost)[..., None]
    base = base + ((0.10 + 0.40 * ridges) * frost)[..., None]
    return np.clip(balance(lit, 2640, 0.16), 0, 0.98), base


def build_glow(out):
    size, k = GLOW_RES, 2
    # name: seed, colour temperature, height of the opening's centre above the floor, mean luminance
    rooms = {
        "window-a": (101, 2530, 1.35, 0.17), "window-b": (102, 2530, 1.35, 0.17), "window-c": (103, 2530, 1.35, 0.16),
        "window-d": (104, 2580, 1.35, 0.20), "shopfront-bakery": (105, 2640, 1.12, 0.23), "shopfront-toy": (106, 2560, 1.12, 0.22),
        "door-light": (107, 2560, 1.50, 0.18),
    }
    parts = {}
    for name, (x, y, w, h, mw, mh) in GLOW_LAYOUT.items():
        if name == "bulb":
            parts[name] = (np.ones((h, w, 3)) * blackbody(2400) * 0.96, np.ones((h, w, 3)) * [0.80, 0.76, 0.68])
            continue
        if name == "window-arch":
            lit, base = stained_glass(w * k, h * k, w * k / mw)
        else:
            seed, kelvin, centre, level = rooms[name]
            room = Room(seed)
            room.view(name)
            image = room.render(mw, mh, w * k, h * k, centre)
            lit, base = pane(image, seed, kelvin, level)
        parts[name] = tuple(a.reshape(h, k, w, k, 3).mean((1, 3)) for a in (lit, base))
        print("  glow", name, flush=True)
    # every atlas pixel takes the nearest region's edge colour, so mipmaps never mix in a foreign background
    yy, xx = np.mgrid[0:size, 0:size]
    best = np.full((size, size), 1e9)
    atlas = [np.zeros((size, size, 3)), np.zeros((size, size, 3))]
    for name, (x, y, w, h, *_) in GLOW_LAYOUT.items():
        cx, cy = np.clip(xx, x, x + w - 1), np.clip(yy, y, y + h - 1)
        d = np.maximum(np.abs(xx - cx), np.abs(yy - cy))
        near = d < best
        best = np.where(near, d, best)
        for target, part in zip(atlas, parts[name]):
            target[near] = part[(cy - y)[near], (cx - x)[near]]
    folder = os.path.join(out, "glow")
    write_png(os.path.join(folder, "glow-emissive.png"), to_srgb(atlas[0]))
    write_png(os.path.join(folder, "glow-color.png"), to_srgb(atlas[1]))
    data = {"image": [size, size], "origin": "bottom-left", "padding": GLOW_PAD,
            "regions": [{"name": n, **{k: [round(v, 6) for v in r[k]] for k in ("uv", "size")}} for n, r in glow_regions().items()]}
    with open(os.path.join(folder, "glow-atlas.json"), "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


BUILDERS = {
    "snow": build_snow, "cobble": build_cobble, "stone": build_stone, "wood": build_wood, "plaster": build_plaster,
    "shingle": build_shingle, "metal": build_metal, "fabric": build_fabric, "ice": build_ice,
    "glow": build_glow,
}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    opts = dict(zip(argv[::2], argv[1::2]))
    if set(opts) - {"--only", "--out"} or len(argv) % 2:
        raise SystemExit("usage: materials.py -- [--only name,name] [--out DIR]")
    out = os.path.abspath(opts.get("--out", TEXTURES))
    names = opts["--only"].split(",") if "--only" in opts else list(BUILDERS)
    for name in names:
        BUILDERS[name](out)
        print("built", name, flush=True)


if __name__ == "__main__":
    main()
