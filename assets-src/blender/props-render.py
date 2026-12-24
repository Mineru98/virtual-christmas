"""Renders the exported activity-props.glb: close-ups, the assembled snowman, small sizes and the preview.

    $BLENDER_EXE -b --factory-startup -P props-render.py -- --job preview [--root DIR] [--out FILE] [--samples N]
    $BLENDER_EXE -b --factory-startup -P props-render.py -- --job snowman-hat --out DIR/hat.png [--light day|dusk] [--engine eevee|cycles]

--job    preview, snowman, roast, lit, small, or the name of a node (four views)
The GLB is imported into an empty scene.
"""
import importlib
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
pc = importlib.import_module("props-common")
asm = importlib.import_module("props-assembly")

K2200 = (1.0, 0.36, 0.075)                          # 2200 K, linear
SKY = (0.20, 0.21, 0.46)
# four views per node: azimuth from the front, elevation, height of the picture in metres, target
VIEWS = {
    "snowball-large": [(20, 12, 1.25, (0, 0, 0)), (-140, 35, 1.25, (0, 0, 0)), (45, 35, 0.5, (0.1, -0.1, 0.1)), (0, 80, 1.25, (0, 0, 0))],
    "snowman-hat": [(25, 18, 0.50, (0, 0, 0.1)), (-60, 40, 0.50, (0, 0, 0.1)), (30, 12, 0.22, (0.09, -0.12, 0.08)), (15, -30, 0.50, (0, 0, 0.08))],
    "snowman-scarf": [(10, 8, 0.66, (0, 0, -0.14)), (15, 10, 0.26, (0.12, -0.33, -0.28)), (15, 25, 0.36, (0.07, -0.24, 0.03)), (170, 20, 0.62, (0, 0, -0.10))],
    "snowman-nose": [(35, 15, 0.22, (0, -0.11, 0)), (90, 10, 0.24, (0, -0.11, 0)), (-20, 50, 0.24, (0, -0.11, 0)), (150, 15, 0.14, (0, -0.03, 0))],
    "snowman-coal": [(20, 30, 0.085, (0, 0, 0.018)), (130, 25, 0.085, (0, 0, 0.018)), (0, 85, 0.085, (0, 0, 0.018)), (-80, 10, 0.085, (0, 0, 0.018))],
    "snowman-arm": [(0, 10, 0.60, (0.35, 0, 0.12)), (0, 80, 0.60, (0.35, 0, 0.1)), (-20, 15, 0.20, (0.2, 0, 0.05)), (-60, 15, 0.12, (0.02, 0, 0))],
    "wish-lantern": [(20, 8, 0.95, (0, 0, 0.375)), (10, -55, 0.60, (0, 0, 0.05)), (30, 5, 0.32, (0.08, -0.18, 0.12)), (10, 60, 0.75, (0, 0, 0.5))],
    "marshmallow-stick": [(0, 10, 0.95, (0, 0, 0.45)), (15, 10, 0.25, (0, 0, 0.43)), (15, 15, 0.16, (0, 0, 0.84)), (15, 25, 0.16, (0, 0, 0.06))],
    "marshmallow": [(20, 20, 0.10, (0, 0, 0.033)), (100, 10, 0.10, (0, 0, 0.033)), (0, 75, 0.10, (0, 0, 0.033)), (0, -60, 0.10, (0, 0, 0.033))]}


class Set:
    def __init__(self, glb, engine, samples, light, cpu=False):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = self.sc = bpy.context.scene
        bpy.ops.import_scene.gltf(filepath=glb)
        self.obj = {n: bpy.data.objects[n] for n in pc.NODES}
        for o in self.obj.values():
            o.hide_render = True
        if engine == "cycles":
            sc.render.engine = "CYCLES"
            if cpu:                                           # slower, but the same picture on every run
                sc.cycles.device = "CPU"
            else:
                pc.use_metal(sc)
            sc.cycles.samples, sc.cycles.seed = samples, 1
            sc.cycles.use_denoising = True
        else:
            sc.render.engine = "BLENDER_EEVEE"
            sc.eevee.taa_render_samples = samples
            sc.eevee.use_raytracing = True
        sc.view_settings.view_transform, sc.view_settings.look = "AgX", "AgX - Medium High Contrast"
        sc.render.image_settings.file_format = "PNG"
        sc.world = bpy.data.worlds.new("world")
        if sc.world.node_tree is None:
            sc.world.use_nodes = True
        self.bg = next(n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND")
        self.cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        self.cam.data.sensor_fit, self.cam.data.clip_start = "VERTICAL", 0.01
        sc.collection.objects.link(self.cam)
        sc.camera = self.cam
        self.lights, self.light, self.shown = [], light, []

    def glow(self, strength):
        m = self.obj["wish-lantern"].data.materials[0]
        next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Emission Strength"].default_value = strength

    def area(self, loc, target, size, power, color, spread=180.0):
        d = bpy.data.lights.new("area", "AREA")
        d.spread = np.radians(spread)
        d.size, d.energy, d.color = size, power, color
        o = bpy.data.objects.new("area", d)
        self.sc.collection.objects.link(o)
        o.location = loc
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        self.lights.append(o)

    def rig(self, target, size, azimuth=0.0):
        """Lights around a subject of the given size; they follow the camera azimuth."""
        for o in self.lights:
            bpy.data.lights.remove(o.data)
        self.lights = []
        t = Vector(target)

        def put(az, el, dist, s, power, color):
            a, e = np.radians(az + azimuth), np.radians(el)
            v = Vector((np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e))) * dist * size
            self.area(t + v, t, s * size, power * size ** 2, color)
        if self.light == "day":
            self.bg.inputs[0].default_value, self.bg.inputs[1].default_value = (0.62, 0.66, 0.72, 1), 0.40
            put(-48, 42, 2.4, 0.9, 95, (1, 0.96, 0.90)), put(65, 20, 2.6, 1.6, 22, (0.9, 0.95, 1)), put(155, 40, 2.4, 0.9, 70, (1, 1, 1))
        else:
            self.bg.inputs[0].default_value, self.bg.inputs[1].default_value = (*SKY, 1), 0.38
            put(-52, 30, 2.4, 0.7, 170, K2200), put(70, 14, 2.6, 0.9, 40, K2200), put(165, 35, 2.4, 0.8, 75, K2200)

    def look(self, target, azimuth, elevation, high, w, h, lens=26.0):
        a, e = np.radians(azimuth), np.radians(elevation)
        t = Vector(target)
        dist = high / 2 / np.tan(np.radians(lens) / 2)
        self.cam.data.angle = np.radians(lens)
        self.cam.location = t + Vector((np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e))) * dist
        self.cam.rotation_euler = (t - self.cam.location).to_track_quat("-Z", "Y").to_euler()
        self.sc.render.resolution_x, self.sc.render.resolution_y, self.sc.render.resolution_percentage = w, h, 100

    def floor(self, z, size=60.0):
        """Trodden snow under the subject, with the snowball texture."""
        me = bpy.data.meshes.new("floor")
        n = 90
        g = np.linspace(-1, 1, n)
        g = np.sign(g) * np.abs(g) ** 2.2 * size / 2
        y, x = np.meshgrid(g, g, indexing="ij")
        fall = np.clip(1 - np.hypot(x, y) / 25, 0, 1)
        h = (0.016 * np.sin(2.1 * x + 1) * np.sin(1.7 * y) + 0.010 * np.sin(4.3 * x + 2 * y)) * fall
        i = (np.arange(n * n).reshape(n, n))[:-1, :-1].ravel()
        me.from_pydata(np.stack([x, y, z + h - 0.012], 2).reshape(-1, 3).tolist(), [], np.stack([i, i + 1, i + n + 1, i + n], 1).tolist())
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        lay = me.uv_layers.new(name="uv")
        vi = np.zeros(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", vi)
        lay.data.foreach_set("uv", (np.stack([x.ravel(), y.ravel()], 1)[vi] / 0.45).ravel().astype(np.float32))
        me.materials.append(self.obj["snowball-large"].data.materials[0])
        o = bpy.data.objects.new("floor", me)
        self.sc.collection.objects.link(o)
        return o

    def put(self, items, at=(0, 0, 0), turn=0.0):
        self.shown += asm.place(items, self.obj, self.sc.collection, at, turn)

    def one(self, node, at=(0, 0, 0), q=(1, 0, 0, 0)):
        from mathutils import Quaternion
        self.put([dict(node=node, name=node, p=Vector((0, 0, 0)), q=Quaternion(q), s=1)], at)

    def clear(self):
        for o in self.shown:
            bpy.data.objects.remove(o)
        self.shown = []

    def shoot(self, path):
        self.sc.render.filepath = path
        bpy.ops.render.render(write_still=True)


def join(files, columns, path, gap=4):
    pics = [pc.read_png(f)[::-1, :, :3] for f in files]
    h, w = pics[0].shape[:2]
    rows = (len(pics) + columns - 1) // columns
    out = np.ones((rows * (h + gap) - gap, columns * (w + gap) - gap, 3))
    for i, a in enumerate(pics):
        r, c = divmod(i, columns)
        out[r * (h + gap):r * (h + gap) + h, c * (w + gap):c * (w + gap) + w] = a
    pc.write_png(path, out[::-1])
    for f in files:
        os.remove(f)


def turned(axis, degrees, more=None):
    from mathutils import Quaternion
    q = Quaternion(axis, np.radians(degrees))
    return (Quaternion(*more) @ q if more else q)[:]


def wood(name, color, grain):
    """Plain wood for the stand-ins of the preview. grain: noise scale along x, y, z."""
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = 0.8
    co, mp, no, ra, bu = [nt.nodes.new("ShaderNode" + k) for k in ("TexCoord", "Mapping", "TexNoise", "ValToRGB", "Bump")]
    mp.inputs["Scale"].default_value = grain
    no.inputs["Detail"].default_value = 6
    ra.color_ramp.elements[0].position, ra.color_ramp.elements[1].position = 0.30, 0.72
    ra.color_ramp.elements[0].color = (*[c * 0.35 for c in color], 1)
    ra.color_ramp.elements[1].color = (*color, 1)
    bu.inputs["Strength"].default_value, bu.inputs["Distance"].default_value = 0.6, 0.004
    nt.links.new(co.outputs["Object"], mp.inputs["Vector"]), nt.links.new(mp.outputs["Vector"], no.inputs["Vector"])
    nt.links.new(no.outputs[0], ra.inputs["Fac"]), nt.links.new(ra.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(no.outputs[0], bu.inputs["Height"]), nt.links.new(bu.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def stand_in(s, kind, size, at, turn, material):
    """A stump for the scarf and a board for the small props."""
    import bmesh
    bm = bmesh.new()
    if kind == "stump":
        bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=size[0], radius2=size[1], depth=size[2])
    else:
        bmesh.ops.create_cube(bm, size=1)
        for v in bm.verts:
            v.co = [c * k for c, k in zip(v.co, size)]
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=0.004, segments=2, affect="EDGES")
    me = bpy.data.meshes.new(kind)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(material)
    o = bpy.data.objects.new(kind, me)
    s.sc.collection.objects.link(o)
    o.location, o.rotation_euler = at, (0, 0, np.radians(turn))


def preview(s):
    """All nine props next to the assembled snowman, on snow, at one scale. Stump and board are only stand-ins."""
    s.glow(2.0)
    s.floor(0.0)
    s.put(asm.snowman(s.obj), (0.89, 0.45, 0), -10)
    s.one("snowball-large", (-0.30, 0.95, 0.47), turned((0, 0, 1), 40))
    s.one("wish-lantern", (-0.62, 1.35, 1.22), turned((0, 0, 1), 20))
    stand_in(s, "stump", (0.200, 0.186, 0.56), (-1.28, 0.05, 0.27), 0, wood("stump", (0.20, 0.12, 0.07), (14, 14, 2)))
    s.one("snowman-scarf", (-1.28, 0.05, 0.40), turned((0, 0, 1), 6))
    s.one("snowman-hat", (-0.47, -0.20, 0.0), turned((0, 0, 1), 20))
    s.one("snowman-arm", (-1.28, -0.84, 0.02), turned((0, 0, 1), 2))
    stand_in(s, "board", (1.16, 0.30, 0.05), (0.56, -0.70, 0.035), -3, wood("board", (0.40, 0.27, 0.17), (1.5, 22, 22)))
    top = 0.060
    s.one("marshmallow-stick", (0.10, -0.800, top + 0.008), turned((0, 1, 0), 90))
    s.one("snowman-nose", (0.16, -0.655, top + 0.027), turned((0, 0, 1), 78))
    s.one("snowman-coal", (0.58, -0.66, top), turned((0, 0, 1), 25))
    s.one("marshmallow", (0.84, -0.66, top))


def main():
    a = pc.args({"root": "", "job": "preview", "out": "", "samples": 0, "light": "day", "engine": "", "glb": "", "with": "", "cell": 560})
    P = pc.paths(a["root"])
    out = os.path.abspath(a["out"] or P["preview"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    job = a["job"]
    engine = a["engine"] or ("cycles" if job == "preview" else "eevee")
    s = Set(a["glb"] or P["glb"], engine, a["samples"] or (128 if engine == "cycles" else 32), a["light"], cpu=job == "preview")
    tmp = out[:-4] + "-cell-%d.png"
    c = a["cell"]
    if job in VIEWS:
        s.one(job)
        files = []
        if a["light"] == "dusk":
            s.glow(2.0)
        else:
            s.glow(0.0)
        for i, (az, el, high, t) in enumerate(VIEWS[job]):
            s.rig(t, high, az)
            s.look(t, az, el, high, c, c)
            s.shoot(tmp % i)
            files.append(tmp % i)
        join(files, 4, out)
    elif job == "snowman":
        s.floor(0.0)
        if a["with"]:                                         # a character for comparison, only for review
            old = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=a["with"], disable_bone_shape=True)
            for o in set(bpy.data.objects) - old:
                if o.parent is None:
                    o.location.x -= 0.95
        s.put(asm.snowman(s.obj))
        files = []
        for i, (az, el, high, t) in enumerate(((0, 3, 2.55, (-0.3 if a["with"] else 0, 0, 1.12)), (38, 8, 2.55, (0, 0, 1.12)), (12, 0, 1.05, (0, 0, 1.72)), (170, 8, 2.55, (0, 0, 1.12)))):
            s.rig(t, 2.0, az)
            s.look(t, az, el, high, c, int(c * 1.45) if high > 1 else int(c * 1.45))
            s.shoot(tmp % i)
            files.append(tmp % i)
        join(files, 4, out)
    elif job == "roast":
        s.put(asm.roast(s.obj))
        files = []
        for i, (az, el, high, t) in enumerate(((10, 8, 1.0, (0, 0, 0.45)), (10, 15, 0.20, (0, 0, 0.84)), (100, 30, 0.16, (0, 0, 0.86)), (30, -35, 0.16, (0, 0, 0.84)))):
            s.rig(t, high, az)
            s.look(t, az, el, high, c, c)
            s.shoot(tmp % i)
            files.append(tmp % i)
        join(files, 4, out)
    elif job == "lit":                                        # the lantern in the evening, only sky and its own light
        s.one("wish-lantern")
        s.bg.inputs[0].default_value, s.bg.inputs[1].default_value = (*SKY, 1), 0.12
        files = []
        for i, (g, az, el, high, t) in enumerate(((1, 20, 5, 0.95, (0, 0, 0.375)), (2, 20, 5, 0.95, (0, 0, 0.375)), (4, 20, 5, 0.95, (0, 0, 0.375)), (2, 10, -50, 0.70, (0, 0, 0.1)))):
            s.glow(g)
            s.look(t, az, el, high, c, c)
            s.shoot(tmp % i)
            files.append(tmp % i)
        join(files, 4, out)
    elif job == "small":                                      # every picture is 200 texels high, as on a phone
        s.floor(0.0)
        s.sc.eevee.taa_render_samples = 8
        man = asm.snowman(s.obj)
        files = []
        for i in range(4):
            s.clear()
            if i == 0:
                s.put(man)
                t, high, az = (0, 0, 1.12), 2.5, 15
            elif i == 1:
                s.put(man)
                t, high, az = (0, 0, 1.12), 5.0, 15
            elif i == 2:
                s.put(asm.roast(s.obj), (0, 0, 0.5))
                t, high, az = (0, 0, 0.9), 2.5, 15
            else:
                s.one("wish-lantern", (0, 0, 0.9))
                t, high, az = (0, 0, 1.1), 2.5, 15
            s.rig(t, 2.0, az)
            s.look(t, az, 4, high, 200, 200)
            s.shoot(tmp % i)
            files.append(tmp % i)
        join(files, 4, out)
    elif job == "preview":
        preview(s)
        s.sc.view_settings.view_transform = "ACES 1.3"        # the site uses the ACES curve of three.js
        nt = s.sc.world.node_tree                             # the camera sees the sky as dark as the far snow
        seen, mix, path = nt.nodes.new("ShaderNodeBackground"), nt.nodes.new("ShaderNodeMixShader"), nt.nodes.new("ShaderNodeLightPath")
        s.bg.inputs[0].default_value, s.bg.inputs[1].default_value = (*SKY, 1), 0.42
        seen.inputs[0].default_value, seen.inputs[1].default_value = (*SKY, 1), 0.42 * 0.84
        out_node = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD")
        nt.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
        nt.links.new(s.bg.outputs[0], mix.inputs[1]), nt.links.new(seen.outputs[0], mix.inputs[2]), nt.links.new(mix.outputs[0], out_node.inputs[0])
        # narrow lights: the lantern hangs outside of them, so that its own light stays visible
        s.area((-3.7, -2.5, 1.8), (0.35, -0.35, 0.65), 0.40, 62, K2200, 58)
        s.area((3.2, -2.9, 1.6), (0.7, -0.2, 0.55), 0.7, 22, K2200, 60)
        s.area((2.4, 3.6, 2.8), (0.45, 0.2, 0.8), 0.8, 40, K2200, 56)
        s.look((0.02, 0.0, 0.93), 0, 11, 2.62, 1600, 1200, 28)
        s.shoot(out)
        pc.write_png(out, pc.read_png(out)[:, :, :3])         # without the render date that Blender stores in the file
    print("RENDER", out, flush=True)


if __name__ == "__main__":
    main()
