"""Fixed camera and light set-ups for checking a character model.

    Blender -b --factory-startup -P character-review.py -- --blend character-a-model.blend --out DIR [--only front,face] [--clay]
    [--glb FILE] renders a GLB instead of the .blend

Images: front, back, side, three-quarter, three-quarter-back, face, face-morphs, fabric, dusk, stress, wire, overlay.
"""
import importlib
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
cc = importlib.import_module("character-common")

O = cc.args({"blend": "", "glb": "", "out": "/tmp", "only": "", "clay": False, "prefix": "", "samples": 48, "shine": False})
WANT = [w for w in O["only"].split(",") if w]
ALL = ["front", "back", "side", "three-quarter", "three-quarter-back", "face", "face-morphs", "fabric", "dusk", "stress", "wire"]


def want(n):
    return n in (WANT or ALL)


def out(n):
    return os.path.join(O["out"], O["prefix"] + n + ".png")


def load():
    if O["glb"]:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=O["glb"])
        for o in list(bpy.data.objects):
            if o.type == "MESH" and not o.data.uv_layers:
                bpy.data.objects.remove(o)
    else:
        bpy.ops.wm.open_mainfile(filepath=O["blend"])
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    body = next(o for o in bpy.data.objects if o.type == "MESH" and o.find_armature())
    return arm, body


ARM, BODY = load()
SC = bpy.context.scene
SC.render.engine = "BLENDER_EEVEE"
SC.eevee.taa_render_samples = O["samples"]
SC.eevee.use_raytracing = True
SC.eevee.use_shadows = True
SC.view_settings.view_transform = "AgX"
SC.view_settings.look = "AgX - Medium High Contrast"
SC.render.image_settings.file_format = "PNG"
SC.render.film_transparent = False
if SC.world is None:
    SC.world = bpy.data.worlds.new("review")
ARM.hide_render = True


def world(color, strength):
    if SC.world.node_tree is None:
        SC.world.use_nodes = True
    n = next(n for n in SC.world.node_tree.nodes if n.type == "BACKGROUND")
    n.inputs[0].default_value, n.inputs[1].default_value = (*color, 1), strength


if O["clay"]:
    m = bpy.data.materials.new("clay")
    if m.node_tree is None:
        m.use_nodes = True
    s = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    s.inputs["Base Color"].default_value, s.inputs["Roughness"].default_value = (0.42, 0.40, 0.38, 1), 0.75
    m.use_backface_culling = True
    BODY.data.materials[0] = m

rig_objects = []


def clear():
    for o in rig_objects:
        bpy.data.objects.remove(o)
    rig_objects.clear()


def add(name, data, loc, target=None):
    o = bpy.data.objects.new(name, data)
    SC.collection.objects.link(o)
    o.location = loc
    if target is not None:
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    rig_objects.append(o)
    return o


def area(loc, target, size, energy, color=(1, 1, 1)):
    d = bpy.data.lights.new("area", "AREA")
    d.size, d.energy, d.color = size, energy, color
    return add("area", d, loc, target)


def point(loc, energy, color, radius=0.05):
    d = bpy.data.lights.new("point", "POINT")
    d.energy, d.color, d.shadow_soft_size = energy, color, radius
    return add("point", d, loc)


def floor(color=(0.55, 0.56, 0.58), rough=0.9):
    me = bpy.data.meshes.new("floor")
    me.from_pydata([(-30, -30, 0), (30, -30, 0), (30, 30, 0), (-30, 30, 0)], [], [(0, 1, 2, 3)])
    m = bpy.data.materials.new("floor")
    if m.node_tree is None:
        m.use_nodes = True
    s = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    s.inputs["Base Color"].default_value, s.inputs["Roughness"].default_value = (*color, 1), rough
    me.materials.append(m)
    return add("floor", me, (0, 0, 0))


def studio(turn=0.0, power=1.0):
    """Soft neutral light. turn follows the camera so that every view is lit the same way."""
    clear()
    r = Matrix.Rotation(turn, 3, "Z")
    c = (0, 0, 0.8)
    area(r @ Vector((-1.9, -2.4, 2.5)), c, 1.3, 62 * power, (1, 0.97, 0.93))
    area(r @ Vector((2.4, -1.7, 1.3)), c, 1.8, 20 * power, (0.93, 0.96, 1))
    area(r @ Vector((1.2, 2.4, 2.3)), c, 0.9, 46 * power)
    world((0.62, 0.66, 0.72), 0.42)
    floor()


def camera(loc, target, res, ortho=None, fov=None, shift=(0, 0)):
    d = bpy.data.cameras.new("cam")
    d.clip_start, d.clip_end = 0.02, 100
    if ortho:
        d.type, d.ortho_scale = "ORTHO", ortho
    elif fov:
        d.sensor_fit, d.angle = "VERTICAL", math.radians(fov)
    o = add("cam", d, loc, target)
    SC.camera = o
    SC.render.resolution_x, SC.render.resolution_y = res
    return o


def shoot(path):
    SC.render.filepath = path
    bpy.ops.render.render(write_still=True)


def montage(files, path, cols, gap=6):
    im = [cc.read_png(f)[:, :, :3] for f in files]
    h, w = max(i.shape[0] for i in im), max(i.shape[1] for i in im)
    rows = -(-len(im) // cols)
    s = np.full((rows * (h + gap) - gap, cols * (w + gap) - gap, 3), 0.12)
    for k, i in enumerate(im):
        r, c = divmod(k, cols)
        y = (rows - 1 - r) * (h + gap)
        s[y:y + i.shape[0], c * (w + gap):c * (w + gap) + i.shape[1]] = i
    cc.write_png(path, s)
    for f in files:
        os.remove(f)


def morph(blink, smile):
    for k in BODY.data.shape_keys.key_blocks:
        if k.name in ("blink", "smile"):
            k.value = blink if k.name == "blink" else smile


VIEWS = {"front": 0, "back": 180, "side": 90, "three-quarter": 35, "three-quarter-back": 145}
for name, deg in VIEWS.items():
    if want(name):
        a = math.radians(deg)
        studio(a)
        p = Matrix.Rotation(a, 3, "Z") @ Vector((0, -5.0, 0.86))
        camera(p, (0, 0, 0.745), (1000, 1400), fov=18.6)
        shoot(out(name))

if want("overlay"):
    studio(0)
    camera((0, -6, 0.75), (0, 0, 0.75), (1000, 1400), ortho=1.6)
    shoot(out("overlay"))

if want("face"):
    studio(0)
    camera((0, -1.7, 1.06), (0, 0, 1.075), (1000, 1000), fov=17.0)
    shoot(out("face"))
    files = []
    for i, deg in enumerate((40, 90)):
        a = math.radians(deg)
        studio(a)
        camera(Matrix.Rotation(a, 3, "Z") @ Vector((0, -1.7, 1.06)), (0, 0, 1.075), (700, 700), fov=17.0)
        files.append(out("face-angle-%d" % i))
        shoot(files[-1])
    montage(files, out("face-angles"), 2)

if want("face-morphs"):
    files = []
    for i, (bl, sm) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        morph(bl, sm)
        studio(0)
        camera((0.25, -1.7, 1.06), (0, 0, 1.075), (600, 600), fov=17.0)
        files.append(out("m%d" % i))
        shoot(files[-1])
    morph(0, 0)
    montage(files, out("face-morphs"), 2)

if want("fabric"):
    # 1,350 px per metre, light from the side
    files = []
    spots = [((-0.10, -0.15, 0.62), 0), ((0.08, -0.2, 1.33), 0), ((0.07, -0.18, 0.80), 0), ((0.44, 0.0, 0.52), 0), ((0.10, -0.06, 0.16), 35),
             ((0, 0.15, 0.66), 180), ((0, 0.2, 1.02), 180), ((0.0, 0.1, 0.26), 150)]
    for i, (c, deg) in enumerate(spots):
        clear()
        a = math.radians(deg)
        r = Matrix.Rotation(a, 3, "Z")
        area(Vector(c) + r @ Vector((-1.7, -0.75, 0.75)), c, 0.35, 34, (1, 0.93, 0.85))
        area(Vector(c) + r @ Vector((1.5, -1.8, 0.2)), c, 1.4, 5, (0.85, 0.92, 1))
        world((0.6, 0.65, 0.75), 0.22)
        n = 432
        camera(Vector(c) + r @ Vector((0, -2.0, 0)), c, (n, n), ortho=n / 1350)
        files.append(out("f%d" % i))
        shoot(files[-1])
    montage(files, out("fabric"), 4)


def warm(k=2200):
    return (1.0, 0.42, 0.115) if k == 2200 else (1.0, 0.5, 0.18)


if want("dusk"):
    clear()
    world((0.16, 0.15, 0.34), 0.35)
    floor((0.75, 0.78, 0.85), 0.8)
    point((-1.9, 2.6, 2.7), 330, warm(), 0.12)
    point((2.6, 0.6, 3.1), 210, warm(), 0.12)
    point((-3.0, -4.5, 2.2), 240, warm(), 0.12)
    area((-2.5, -3, 6), (0, 0, 0.7), 5, 26, (0.45, 0.42, 1.0))
    camera((0, 3.5, 1.7), (0, 0, 0.86), (780, 1688), fov=50)
    ex = SC.view_settings.exposure
    SC.view_settings.exposure = 0.5
    shoot(out("dusk"))
    SC.view_settings.exposure = ex

if want("occlusion"):
    m = bpy.data.materials.new("occlusion")
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    img = next(i for i in bpy.data.images if i.name.split(".")[0].endswith("orm"))
    t, sp, em = nt.nodes.new("ShaderNodeTexImage"), nt.nodes.new("ShaderNodeSeparateColor"), nt.nodes.new("ShaderNodeEmission")
    t.image = img
    nt.links.new(t.outputs[0], sp.inputs[0])
    nt.links.new(sp.outputs[0], em.inputs[0])
    nt.links.new(em.outputs[0], next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL").inputs[0])
    m.use_backface_culling = True
    old, BODY.data.materials[0] = BODY.data.materials[0], m
    SC.view_settings.view_transform = "Raw"
    files = []
    for deg in (0, 90, 180):
        a = math.radians(deg)
        clear()
        camera(Matrix.Rotation(a, 3, "Z") @ Vector((0, -5.0, 0.86)), (0, 0, 0.745), (700, 980), fov=18.6)
        files.append(out("o%d" % deg))
        shoot(files[-1])
    montage(files, out("occlusion"), 3)
    BODY.data.materials[0] = old
    SC.view_settings.view_transform = "AgX"

if want("shine"):
    clear()
    world((0.1, 0.1, 0.12), 0.3)
    point((-0.7, -1.6, 1.7), 26, (1, 1, 1), 0.01)
    point((0.9, -1.2, 0.5), 9, (1, 1, 1), 0.01)
    camera((0, -4, 0.9), (0, 0, 0.75), (1000, 1400), fov=22.5)
    shoot(out("shine"))

# ---------------------------------------------------------------- poses


def turn(bone, axis, deg):
    """Rotates a pose bone about an armature space axis through its head, after the rotation of its parents."""
    pb = ARM.pose.bones[bone]
    rest = pb.bone.matrix_local.to_quaternion()
    q = Quaternion(Vector(axis), math.radians(deg))
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = (rest.inverted() @ q @ rest) @ pb.rotation_quaternion


def reset():
    for pb in ARM.pose.bones:
        pb.matrix_basis = Matrix()


def both(fn):
    fn("l", 1)
    fn("r", -1)


def pose_up():
    def f(s, g):
        turn("shoulder-" + s, (0, 1, 0), -30 * g)
        turn("upper-arm-" + s, (0, 1, 0), -85 * g)
    both(f)


def pose_forward():
    def f(s, g):
        turn("upper-arm-" + s, (0, 1, 0), -45 * g)
        turn("upper-arm-" + s, (0, 0, 1), -78 * g)
        turn("shoulder-" + s, (0, 0, 1), -12 * g)
    both(f)


def pose_elbow():
    both(lambda s, g: turn("lower-arm-" + s, (0.7071 * g, 0, 0.7071), -120 * g if False else -120 * g))


def pose_sit():
    def f(s, g):
        turn("upper-leg-" + s, (1, 0, 0), -90)
        turn("lower-leg-" + s, (1, 0, 0), 90)
        turn("hem-front-" + s, (1, 0, 0), -72)
        turn("hem-side-" + s, (0, 1, 0), -16 * g)
        turn("hem-side-" + s, (1, 0, 0), -18)
        turn("hem-back-" + s, (1, 0, 0), 8)
    both(f)


def pose_walk():
    turn("upper-leg-l", (1, 0, 0), -45)
    turn("upper-leg-r", (1, 0, 0), 35)
    turn("lower-leg-r", (1, 0, 0), 20)
    turn("hem-front-l", (1, 0, 0), -30)
    turn("hem-side-l", (1, 0, 0), -10)
    turn("hem-back-r", (1, 0, 0), 24)
    turn("hem-side-r", (1, 0, 0), 8)


def pose_head(d):
    def f():
        turn("neck", (0, 0, 1), d * 0.35)
        turn("head", (0, 0, 1), d * 0.65)
    return f


def pose_nod():
    turn("neck", (1, 0, 0), 8)
    turn("head", (1, 0, 0), 17)


def pose_twist():
    turn("spine", (0, 0, 1), 12.5)
    turn("chest", (0, 0, 1), 12.5)


POSES = [("up", pose_up, 0), ("up", pose_up, 160), ("forward", pose_forward, 35), ("forward", pose_forward, 150), ("elbow", pose_elbow, 10),
         ("elbow", pose_elbow, 160), ("sit", pose_sit, 30), ("sit", pose_sit, 90), ("sit", pose_sit, 150), ("walk", pose_walk, 60),
         ("walk", pose_walk, 145), ("walk", pose_walk, 250), ("head", pose_head(45), 0), ("head", pose_head(-45), 150),
         ("nod", pose_nod, 60), ("twist", pose_twist, 0), ("twist", pose_twist, 180), ("up", pose_up, 70)]
if want("stress"):
    files = []
    for i, (n, f, deg) in enumerate(POSES):
        reset()
        f()
        a = math.radians(deg)
        studio(a)
        camera(Matrix.Rotation(a, 3, "Z") @ Vector((0, -5.0, 0.95)), (0, 0, 0.78), (430, 520), fov=20)
        files.append(out("s%02d" % i))
        shoot(files[-1])
    reset()
    montage(files, out("stress"), 6)

if want("wire"):
    studio(0)
    m = bpy.data.materials.new("wire")
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    s = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    w = nt.nodes.new("ShaderNodeWireframe")
    w.use_pixel_size, w.inputs[0].default_value = True, 1.0
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    c = [i for i in mix.inputs if i.type == "RGBA"]
    c[0].default_value, c[1].default_value = (0.55, 0.56, 0.58, 1), (0.02, 0.03, 0.05, 1)
    nt.links.new(w.outputs[0], mix.inputs[0])
    nt.links.new([o for o in mix.outputs if o.type == "RGBA"][0], s.inputs["Base Color"])
    m.use_backface_culling = True
    old = BODY.data.materials[0]
    BODY.data.materials[0] = m
    files = []
    for deg in (0, 160):
        a = math.radians(deg)
        studio(a)
        camera(Matrix.Rotation(a, 3, "Z") @ Vector((0, -5.0, 0.86)), (0, 0, 0.745), (800, 1100), fov=18.6)
        files.append(out("w%d" % deg))
        shoot(files[-1])
    BODY.data.materials[0] = old
    # UV layout over the colour map
    n = 1100
    img = np.full((n, n, 3), 0.1)
    tex = next((i for i in bpy.data.images if i.size[0] == 1024 and i.colorspace_settings.name == "sRGB"), None)
    if tex and not O["clay"]:
        a = np.zeros(1024 * 1024 * 4, np.float32)
        tex.pixels.foreach_get(a)
        a = a.reshape(1024, 1024, 4)
        k = (np.arange(n) * 1024 / n).astype(int)
        img = a[k][:, k, :3].astype(float) * 0.75 + 0.1
    me = BODY.data
    uv = np.zeros(len(me.loops) * 2, np.float32)
    me.uv_layers[0].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    for p in me.polygons:
        l = list(p.loop_indices)
        for i, j in zip(l, l[1:] + l[:1]):
            t = np.linspace(0, 1, 40)[:, None]
            q = np.clip(((uv[i] * (1 - t) + uv[j] * t) * n).astype(int), 0, n - 1)
            img[q[:, 1], q[:, 0]] = (0.95, 0.85, 0.3)
    files.append(out("w-uv"))
    cc.write_png(files[-1], img)
    montage(files, out("wire"), 3)
print("review done")
