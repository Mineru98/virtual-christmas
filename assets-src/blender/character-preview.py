"""Preview renders of character-a and character-b from the exported GLB files, with the real props.

    BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
    $BLENDER -b --factory-startup -P character-preview.py --                          all images into assets-src/previews
    $BLENDER -b --factory-startup -P character-preview.py -- --only front face --out DIR --samples 32

--only     front back face fabric clips
--root     folder with export/ (default: assets-src of this repository)      --out   default <root>/previews
--a --b    other GLB files           --stats   other stats file

characters-front.png, characters-back.png   the couple holding hands, 1600 x 1600
characters-face.png      both faces: neutral, blink, smile
characters-fabric.png    materials at 1,350 pixels per metre
characters-clips.png     a typical pose of all 18 clips, props placed by character-props.py from the stats file
"""
import argparse
import importlib
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
clips = importlib.import_module("character-clips")
check = importlib.import_module("character-check-motion")
props = importlib.import_module("character-props")

K2200 = (1.0, 0.36, 0.075)              # 2200 K, linear
WARM = (1.0, 0.72, 0.46)                # the same light after the eye has adapted, for the side that shows the materials
SKY = (0.42, 0.45, 0.80)                # pale blue violet
DENSITY = 1350


def material(name, color, rough, metal=0.0):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    s = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    s.inputs["Base Color"].default_value, s.inputs["Roughness"].default_value = (*color, 1), rough
    s.inputs["Metallic"].default_value = metal
    return m


class Actor:
    def __init__(self, char, path, usage):
        before, acts = set(bpy.data.objects), set(bpy.data.actions)
        bpy.ops.import_scene.gltf(filepath=path, disable_bone_shape=True)
        new = [o for o in bpy.data.objects if o not in before]
        self.char, self.usage, self.glb = char, usage, check.Glb(path)
        self.arm = next(o for o in new if o.type == "ARMATURE")
        self.body = next(o for o in new if o.type == "MESH" and o.parent == self.arm)
        for o in new:
            if o not in (self.arm, self.body):
                bpy.data.objects.remove(o)
        self.arm.hide_render = True
        for t in list(self.arm.animation_data.nla_tracks):
            self.arm.animation_data.nla_tracks.remove(t)
        self.arm.animation_data.action = None
        mine = [a for a in bpy.data.actions if a not in acts]
        self.actions = {n: next(a for a in mine if a.name.split(".")[0] in (n, n + "_" + self.arm.name.split(".")[0])) for n in clips.CLIPS}

    def pose(self, name, t, at=(0, 0, 0), turn=0.0, morph=None):
        """Applies a clip and keeps the pose, so that the other character can use another clip and time."""
        sc, ad = bpy.context.scene, self.arm.animation_data
        for b in self.arm.pose.bones:
            b.matrix_basis = Matrix()
        layers = ("idle", name) if name.startswith("hold-") else (name,)
        basis = {}
        for n in layers:
            ad.action = self.actions[n]
            ad.action_slot = ad.action.slots[0]
            f = t * 30
            sc.frame_set(int(f), subframe=f - int(f))
            keyed = {fc.data_path.split('"')[1] for fc in ad.action.layers[0].strips[0].channelbags[0].fcurves}
            basis.update({b.name: b.matrix_basis.copy() for b in self.arm.pose.bones if b.name in keyed})
        ad.action = None
        for b in self.arm.pose.bones:
            b.matrix_basis = basis.get(b.name, Matrix())
        self.arm.matrix_world = Matrix.Translation(at) @ Matrix.Rotation(np.radians(turn), 4, "Z")
        for k in self.body.data.shape_keys.key_blocks[1:]:
            k.value = (morph or {}).get(k.name.split(".")[0], 0.0)
        self.body.hide_render = False
        self.layers, self.t = layers, t

    def hand(self):
        return props.hand_matrix(check.View(self.glb, self.char, [self.t], *self.layers))


class Stage:
    def __init__(self, a, samples):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = self.sc = bpy.context.scene
        sc.render.fps, sc.render.fps_base = 30, 1.0
        with open(a.stats) as f:
            stats = json.load(f)
        self.props = props.load(a.props)
        self.actors = {c: Actor(c, getattr(a, c), stats["character-" + c]["usage"]) for c in "ab"}
        self.extra = []
        sc.render.engine = "CYCLES"
        p = bpy.context.preferences.addons["cycles"].preferences     # not saved
        try:
            p.compute_device_type = "METAL"
            p.get_devices()
            for d in p.devices:
                d.use = True
            sc.cycles.device = "GPU"
        except TypeError:
            sc.cycles.device = "CPU"
        sc.cycles.samples, sc.cycles.seed, sc.cycles.use_denoising = samples, 1, True
        sc.view_settings.view_transform = "ACES 1.3"                 # the site uses the ACES curve of three.js
        sc.render.image_settings.file_format, sc.render.image_settings.color_mode = "PNG", "RGB"
        sc.world = bpy.data.worlds.new("world")
        if sc.world.node_tree is None:
            sc.world.use_nodes = True
        self.bg = next(n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND")
        self.rig = bpy.data.objects.new("rig", None)
        sc.collection.objects.link(self.rig)
        self.cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        self.cam.data.sensor_fit, self.cam.data.clip_start = "VERTICAL", 0.02
        sc.collection.objects.link(self.cam)
        sc.camera = self.cam
        self.lights = []
        self.floor()

    def floor(self):
        """Trodden snow with the texture of the snowball."""
        n, size = 120, 60.0
        g = np.linspace(-1, 1, n)
        g = np.sign(g) * np.abs(g) ** 2.2 * size / 2
        y, x = np.meshgrid(g, g, indexing="ij")
        # flat where the characters stand
        r = np.hypot(x, y)
        h = (0.030 * np.sin(1.7 * x + 1) * np.sin(1.3 * y) + 0.012 * np.sin(4.3 * x + 2 * y)) * np.clip((r - 0.7) / 1.5, 0, 1) * np.clip(1 - r / 25, 0, 1)
        i = (np.arange(n * n).reshape(n, n))[:-1, :-1].ravel()
        me = bpy.data.meshes.new("floor")
        me.from_pydata(np.stack([x, y, h], 2).reshape(-1, 3).tolist(), [], np.stack([i, i + 1, i + n + 1, i + n], 1).tolist())
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        lay = me.uv_layers.new(name="uv")
        vi = np.zeros(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", vi)
        lay.data.foreach_set("uv", (np.stack([x.ravel(), y.ravel()], 1)[vi] / 0.45).ravel().astype(np.float32))
        me.materials.append(self.props["snowball-large"].data.materials[0])
        self.ground = bpy.data.objects.new("floor", me)
        self.sc.collection.objects.link(self.ground)

    def light(self, turn, items, sky, strength):
        """items: (position, target, size, watts, colour). The rig turns with the camera."""
        for o in self.lights:
            bpy.data.objects.remove(o)
        self.lights = []
        self.rig.rotation_euler = Euler((0, 0, np.radians(turn)))
        for loc, target, size, power, color in items:
            d = bpy.data.lights.new("area", "AREA")
            d.size, d.energy, d.color = size, power, color
            o = bpy.data.objects.new("area", d)
            self.sc.collection.objects.link(o)
            o.parent, o.location = self.rig, loc
            o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
            self.lights.append(o)
        self.bg.inputs[0].default_value, self.bg.inputs[1].default_value = (*sky, 1), strength

    def evening(self, turn=0.0, power=1.0):
        c = (0, 0, 0.8)
        self.light(turn, [((-2.3, -2.7, 2.3), c, 1.1, 105 * power, WARM), ((2.9, -1.5, 1.4), c, 0.9, 42 * power, K2200),
                          ((1.6, 2.6, 2.2), c, 0.7, 95 * power, K2200), ((-2.2, 2.2, 1.9), c, 0.7, 50 * power, K2200)], SKY, 0.62)

    def look(self, target, high, w, h, turn=0.0, tilt=4.0, lens=24.0):
        """high: metres seen at the distance of the target."""
        t, a, e = Vector(target), np.radians(turn), np.radians(tilt)
        dist = high / 2 / np.tan(np.radians(lens) / 2)
        self.cam.data.angle = np.radians(lens)
        self.cam.location = t + Vector((np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e))) * dist
        self.cam.rotation_euler = (t - self.cam.location).to_track_quat("-Z", "Y").to_euler()
        r = self.sc.render
        r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100

    def clear(self):
        for o in self.extra:
            bpy.data.objects.remove(o)
        self.extra = []
        for a in self.actors.values():
            a.body.hide_render = True

    def add(self, data, world, name="extra"):
        o = bpy.data.objects.new(name, data)
        self.sc.collection.objects.link(o)
        o.matrix_world = Matrix(world.tolist()) if isinstance(world, np.ndarray) else world
        self.extra.append(o)
        return o

    def use_props(self, actor, clip):
        root = np.array(actor.arm.matrix_world)
        for node, m in props.place(actor.usage, clip, actor.t, actor.hand()):
            self.add(self.props[node].data, root @ props.to_blender(m), node)

    def solid(self, kind, color, rough, metal=0.0, **k):
        """Stand-ins for things of the village: rope, bauble, bench."""
        import bmesh
        me, bm = bpy.data.meshes.new(kind), bmesh.new()
        if kind == "sphere":
            bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=20, radius=k["r"])
        else:
            bmesh.ops.create_cone(bm, cap_ends=True, segments=k.get("n", 24), radius1=k["r"], radius2=k["r"], depth=k["h"])
        bm.to_mesh(me)
        bm.free()
        me.polygons.foreach_set("use_smooth", [kind == "sphere" or k.get("n", 24) > 30] * len(me.polygons))
        me.materials.append(material(kind, color, rough, metal))
        return self.add(me, k["world"], kind)

    def bench(self):
        b = clips.BENCH
        import bmesh
        me, bm = bpy.data.meshes.new("bench"), bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=b["r"], radius2=b["r"], depth=0.9)
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(np.pi / 2, 3, "Y"), verts=bm.verts)
        bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), plane_co=(0, 0, 0), plane_no=(0, 0, 1), clear_outer=True)
        bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary])
        bm.to_mesh(me)
        bm.free()
        me.materials.append(material("wood", (0.20, 0.105, 0.05), 0.8))
        self.add(me, Matrix.Translation((0, b["y"], b["z"])))
        for x in (-0.3, 0.3):
            self.solid("cone", (0.13, 0.07, 0.035), 0.9, r=0.075, h=b["z"] - b["r"] + 0.05, n=32, world=Matrix.Translation((x, b["y"], (b["z"] - b["r"] + 0.05) / 2)))

    def label(self, text, size=0.052):
        """Small text at the lower left edge of the picture, in front of everything."""
        cu = bpy.data.curves.new("label", "FONT")
        cu.body, cu.size = text, size
        m = material("label", (0, 0, 0), 1.0)
        s = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        s.inputs["Emission Color"].default_value, s.inputs["Emission Strength"].default_value = (1, 1, 1, 1), 1.6
        cu.materials.append(m)
        o = self.add(cu, Matrix())
        d = 1.0
        k = 2 * np.tan(self.cam.data.angle / 2) * d
        r = self.sc.render
        o.data.size = size * k
        o.matrix_world = Matrix.Translation(self.cam.location) @ self.cam.rotation_euler.to_matrix().to_4x4() @ Matrix.Translation(
            (-k * r.resolution_x / r.resolution_y / 2 + 0.03 * k, -k / 2 + 0.03 * k, -d))
        o.visible_diffuse = o.visible_glossy = o.visible_shadow = False
        return o

    def shoot(self, tmp):
        self.sc.render.filepath = tmp
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(tmp)
        w, h = im.size
        a = np.zeros(w * h * 4, np.float32)
        im.pixels.foreach_get(a)
        bpy.data.images.remove(im)
        os.remove(tmp)
        return a.reshape(h, w, 4)[::-1]


def save(rows, path, gap=6):
    h, w = rows[0][0].shape[:2]
    cols = max(len(r) for r in rows)
    out = np.ones((len(rows) * (h + gap) - gap, cols * (w + gap) - gap, 4), np.float32)
    for i, r in enumerate(rows):
        for k, a in enumerate(r):
            out[i * (h + gap):i * (h + gap) + h, k * (w + gap):k * (w + gap) + w] = a
    im = bpy.data.images.new("sheet", out.shape[1], out.shape[0], alpha=False)
    im.pixels.foreach_set(out[::-1].ravel())
    im.filepath_raw, im.file_format = path, "PNG"
    im.save()
    bpy.data.images.remove(im)
    print("PREVIEW", path, "%d x %d" % (out.shape[1], out.shape[0]), flush=True)


# ---------------------------------------------------------------- pictures

def couple(s, left="a", right="b", clip="hold", spacing=None, times=(0.0, 0.0)):
    """The character on the left seen from the front uses its left hand."""
    u = s.actors[left].usage
    d = spacing or (u["heart"]["spacing"] if clip == "heart" else u["hold"]["spacing"])
    s.actors[left].pose(clip + "-left", times[0], (-d / 2, 0, 0))
    s.actors[right].pose(clip + "-right", times[1], (d / 2, 0, 0))


def pair(s, tmp, back):
    s.clear()
    couple(s)
    turn = 180 if back else 0
    s.evening(turn)
    s.look((0, 0, 0.76), 1.86, 1600, 1600, turn, 5)
    return [[s.shoot(tmp)]]


def faces(s, tmp):
    rows = []
    for c in "ab":
        z = {"a": 1.075, "b": 0.995}[c]
        row = []
        for morph in ({}, {"blink": 1.0}, {"smile": 1.0}):
            s.clear()
            s.actors[c].pose("idle", 0.0, morph=morph)
            s.evening(-12, 0.95)
            s.look((0, -0.12, z), 0.60, 700, 700, -12, 2)
            s.label(" ".join(["character-" + c] + list(morph)), 0.034)
            row.append(s.shoot(tmp))
        rows.append(row)
    return rows


# label, character, target, turn, tilt
FABRIC = (("sweater", "a", (0.0, -0.155, 0.665), -8, 2), ("beanie, pompom", "a", (0.0, -0.10, 1.375), -15, 12), ("scarf", "a", (0.075, -0.16, 0.845), 10, 4),
          ("boots", "a", (-0.03, -0.05, 0.135), -35, 12), ("coat, toggles", "b", (0.0, -0.15, 0.58), -10, 2), ("fur hem", "b", (0.10, -0.17, 0.33), 25, 4),
          ("long hair", "b", (0.0, 0.22, 0.74), 180, 4), ("fur cuff, boots", "b", (0.03, -0.03, 0.130), 30, 12))


def fabric(s, tmp, cell=620):
    pics = []
    for text, c, target, turn, tilt in FABRIC:
        s.clear()
        s.actors[c].pose("idle", 0.0)
        s.evening(turn, 0.95)
        s.look(target, cell / DENSITY, cell, cell, turn, tilt)
        s.label(text, 0.036)
        pics.append(s.shoot(tmp))
    return [pics[:4], pics[4:]]


# clip: (character, second, turn of the camera, height of the picture, target)
WHOLE = (1.92, (0, 0, 0.78))
POSES = {"idle": ("a", 1.0, -28), "walk": ("b", 0.02, -42), "run": ("a", 0.09, -48), "skate": ("b", 0.55, -30), "sit": ("a", 0.8, -34),
         "heart-left": ("ab", 0.0, 0), "heart-right": ("ba", 0.0, 180), "wave": ("b", 0.55, -14), "throw": ("a", clips.THROW_RELEASE, -40),
         "reach": ("b", clips.REACH_AT, -50), "pull": ("a", clips.PULL_KEYS[0][0], -52), "push": ("b", clips.PUSH_KEYS[1][0], -62),
         "cheer": ("a", clips.CHEER["apex"], -20), "roll": ("b", 0.15, -66), "release": ("a", 0.80, -52), "roast": ("b", 0.6, -40),
         "hold-left": ("ab", 0.0, 14), "hold-right": ("ba", 0.0, 194)}


def overview(s, tmp, w=440, h=560):
    pics = []
    for name in clips.CLIPS:
        who, t, turn = POSES[name]
        s.clear()
        high, target = WHOLE
        if len(who) == 2:
            couple(s, who[0], who[1], name.split("-")[0])
            high, target = 2.02, (0, 0, 0.80)
        else:
            a = s.actors[who]
            a.pose(name, t)
            s.use_props(a, name)
            if name in ("sit", "roast"):
                s.bench()
            if name == "roast":
                high, target = 2.0, (0, -0.36, 0.74)
            if name == "pull":
                s.solid("cone", (0.42, 0.29, 0.15), 0.9, r=0.011, h=2.2, n=32, world=Matrix.Translation((0, clips.ROPE_Y, 1.65)))
            if name == "reach":
                x, y, z = clips.REACH
                s.solid("sphere", (0.62, 0.025, 0.03), 0.18, 0.85, r=0.055, world=Matrix.Translation((x + 0.01, y - 0.062, z - 0.050)))
            if name in ("roll", "release", "push"):
                high, target = {"roll": (2.1, (0, -0.42, 0.78)), "release": (2.25, (0, -0.22, 0.90)), "push": (1.95, (0, -0.32, 0.78))}[name]
        s.evening(turn)
        if name == "release":
            next(n for n in s.props["wish-lantern"].data.materials[0].node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Emission Strength"].default_value = 2.0
        s.look(target, high, w, h, turn, 5)
        s.label(name, 0.040)
        pics.append(s.shoot(tmp))
        print("CLIP", name, flush=True)
    return [pics[i:i + 6] for i in range(0, 18, 6)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.dirname(HERE))
    p.add_argument("--only", nargs="*", default=["front", "back", "face", "fabric", "clips"])
    for n in ("a", "b", "props", "stats", "out"):
        p.add_argument("--" + n)
    p.add_argument("--samples", type=int, default=128)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ex = os.path.join(os.path.abspath(a.root), "export")
    a.a, a.b = os.path.abspath(a.a or ex + "/character-a.glb"), os.path.abspath(a.b or ex + "/character-b.glb")
    a.props, a.stats = os.path.abspath(a.props or ex + "/activity-props.glb"), os.path.abspath(a.stats or ex + "/stats-characters.json")
    out = os.path.abspath(a.out or os.path.join(a.root, "previews"))
    os.makedirs(out, exist_ok=True)
    s = Stage(a, a.samples)
    tmp = os.path.join(bpy.app.tempdir, "cell.png")
    make = {"front": lambda: pair(s, tmp, False), "back": lambda: pair(s, tmp, True), "face": lambda: faces(s, tmp),
            "fabric": lambda: fabric(s, tmp), "clips": lambda: overview(s, tmp)}
    for n in a.only:
        save(make[n](), os.path.join(out, "characters-%s.png" % n))


if __name__ == "__main__":
    main()
