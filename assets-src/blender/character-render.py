"""Renders the clips of an exported character GLB with its textures, in EEVEE.

    BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
    $BLENDER -b --factory-startup -P character-render.py -- --glb character-a.glb --char a --out DIR
    $BLENDER ... -- --glb G --char a --out DIR --clips walk run            only these sheets
    $BLENDER ... -- --glb G --char a --out DIR --overview                  only clips.png
    $BLENDER ... -- --glb G --char a --out DIR --clips sit --views side --times 0 1.5 --cell 700 --focus 0,-0.1,0.5,0.8 --suffix -hem

--clips A B      clips to draw (default: all, and clips.png)
--views          rows of a sheet: quarter side back back-quarter front top (default: quarter side back)
--times          seconds, default: --frames evenly spaced times
--cell PX        width of one picture
--focus x,y,z,h  centre of the picture and its height in metres (default: the whole character)
--suffix         added to the file name

The GLB is imported into an empty scene. Nothing outside --out is written.
"""
import argparse
import importlib
import os
import sys

import bpy
import numpy as np
from mathutils import Euler, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
clips = importlib.import_module("character-clips")
check = importlib.import_module("character-check-motion")

VIEWS = {"front": 0, "quarter": -35, "side": 90, "back": 180, "back-quarter": 145, "top": 0}
# whole character: centre height, height and width / height of a picture
FRAME = {"z": 0.80, "h": 1.78, "ratio": 0.60}
WIDE = {"roll": 1.45, "roast": 1.45, "release": 1.1, "heart-left": 1.0, "heart-right": 1.0}
# the moment that shows the clip best
KEY = {"idle": 1.0, "walk": 0.0, "run": 0.0, "skate": 0.55, "sit": 0.8, "heart-left": 0.5, "heart-right": 0.5, "wave": 0.55,
       "throw": clips.THROW_RELEASE, "reach": clips.REACH_AT, "pull": clips.PULL_KEYS[0][0], "push": clips.PUSH_KEYS[1][0],
       "cheer": clips.CHEER["apex"], "roll": 0.2, "release": clips.LANTERN_FREE, "roast": 0.6, "hold-left": 0.0, "hold-right": 0.0}


class Props(check.Stage):
    """The simple props of character-clips.py, with materials EEVEE can shade."""

    def __init__(self):
        self.bpy, self.items, self.mats = bpy, [], {}

    def mat(self, color):
        if color not in self.mats:
            self.mats[color] = material("prop", color, 0.85)
        return self.mats[color]

    def aid(self, item, yaw=0.0, at=(0, 0, 0)):
        if item["kind"] == "ring":
            item = dict(kind="sphere", center=item["center"], radius=item["radius"], color=(0.80, 0.84, 0.90))
        super().aid(item, yaw, at)


def material(name, color, rough):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    s = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    s.inputs["Base Color"].default_value, s.inputs["Roughness"].default_value = (*color, 1), rough
    return m


class Set:
    def __init__(self, path, char, samples):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = self.sc = bpy.context.scene
        sc.render.fps, sc.render.fps_base = 30, 1.0
        bpy.ops.import_scene.gltf(filepath=path, disable_bone_shape=True)
        self.char, self.glb = char, check.Glb(path)
        self.arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
        self.body = next(o for o in bpy.data.objects if o.type == "MESH")
        self.arm.hide_render = True
        ad = self.arm.animation_data
        for t in list(ad.nla_tracks):
            ad.nla_tracks.remove(t)
        self.actions = {n: next(a for a in bpy.data.actions if a.name == n or a.name.startswith(n + "_")) for n in clips.CLIPS}
        self.props = Props()
        sc.render.engine = "BLENDER_EEVEE"
        sc.eevee.taa_render_samples = samples
        sc.eevee.use_shadows = True
        sc.view_settings.view_transform, sc.view_settings.look = "AgX", "AgX - Medium High Contrast"
        sc.render.image_settings.file_format = "PNG"
        sc.world = bpy.data.worlds.new("render")
        if sc.world.node_tree is None:
            sc.world.use_nodes = True
        bg = next(n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND")
        bg.inputs[0].default_value, bg.inputs[1].default_value = (0.62, 0.66, 0.72, 1), 0.42
        me = bpy.data.meshes.new("floor")
        me.from_pydata([(-30, -30, 0), (30, -30, 0), (30, 30, 0), (-30, 30, 0)], [], [(0, 1, 2, 3)])
        me.materials.append(material("floor", (0.55, 0.56, 0.58), 0.9))
        sc.collection.objects.link(bpy.data.objects.new("floor", me))
        # camera and lights turn together, so every view is lit the same way
        self.turn = bpy.data.objects.new("turn", None)
        sc.collection.objects.link(self.turn)
        for loc, size, power, color in (((-1.9, -2.4, 2.5), 1.3, 62, (1, 0.97, 0.93)), ((2.4, -1.7, 1.3), 1.8, 20, (0.93, 0.96, 1)),
                                        ((1.2, 2.4, 2.3), 0.9, 46, (1, 1, 1))):
            d = bpy.data.lights.new("area", "AREA")
            d.size, d.energy, d.color = size, power, color
            self.child(d, loc, (0, 0, 0.8))
        cam = bpy.data.cameras.new("cam")
        cam.sensor_fit, cam.clip_start, cam.clip_end = "VERTICAL", 0.05, 100
        self.cam = self.child(cam, (0, -5, 1), (0, 0, 0.8))
        sc.camera = self.cam

    def child(self, data, loc, target):
        o = bpy.data.objects.new(data.name, data)
        self.sc.collection.objects.link(o)
        o.parent, o.location = self.turn, loc
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        return o

    def pose(self, name, t):
        # the hold clips only move one arm, the rest comes from idle
        for n in (("idle", name) if name.startswith("hold-") else (name,)):
            ad = self.arm.animation_data
            ad.action = self.actions[n]
            ad.action_slot = ad.action.slots[0]
            f = t * 30
            self.sc.frame_set(int(f), subframe=f - int(f))
        self.props.clear()
        view = check.View(self.glb, self.char, [t], *(("idle", name) if name.startswith("hold-") else (name,)))
        for item in clips.props(self.char, name, t, view, 0):
            self.props.aid(item)

    def shoot(self, view, w, h, focus, tmp):
        x, y, z, high = focus
        self.turn.rotation_euler = Euler((0, 0, np.radians(VIEWS[view])))
        c = Vector((x, y, z))
        c.rotate(Euler((0, 0, -np.radians(VIEWS[view]))))
        dist = 5.0
        loc = c + (Vector((0, -0.05, dist)) if view == "top" else Vector((0, -dist, 0.45 if high > 1.2 else 0.30 * high)))
        self.cam.location = loc
        self.cam.rotation_euler = (c - loc).to_track_quat("-Z", "Y").to_euler()
        self.cam.data.angle = 2 * np.arctan(high / 2 / dist)
        r = self.sc.render
        r.resolution_x, r.resolution_y, r.resolution_percentage, r.filepath = w, h, 100, tmp
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(tmp)
        a = np.zeros(w * h * 4, np.float32)
        im.pixels.foreach_get(a)
        bpy.data.images.remove(im)
        os.remove(tmp)
        return a.reshape(h, w, 4)[::-1]


def save(rows, path, gap=4):
    """Joins pictures (top row first) into one PNG."""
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
    print("SHEET", path, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--glb", required=True)
    p.add_argument("--char", choices=("a", "b"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--root", default=os.getcwd())
    p.add_argument("--clips", nargs="*")
    p.add_argument("--overview", action="store_true")
    p.add_argument("--views", nargs="*", default=["quarter", "side", "back"])
    p.add_argument("--times", nargs="*", type=float)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--cell", type=int, default=400)
    p.add_argument("--focus")
    p.add_argument("--suffix", default="")
    p.add_argument("--samples", type=int, default=16)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    root = os.path.abspath(a.root)
    out = os.path.join(root, a.out)
    os.makedirs(out, exist_ok=True)
    s = Set(os.path.join(root, a.glb), a.char, a.samples)
    tmp = os.path.join(out, "cell-%d.png" % os.getpid())
    names = [] if a.overview and a.clips is None else (a.clips or list(clips.CLIPS))
    for name in names:
        T, loop = clips.CLIPS[name]
        times = a.times or ([0.0] if T == 0 else [T * i / (a.frames if loop else a.frames - 1) for i in range(a.frames)])
        wide = WIDE.get(name, 1.0)
        focus = tuple(float(v) for v in a.focus.split(",")) if a.focus else (0, -0.12 * (wide > 1.2), FRAME["z"], FRAME["h"] * max(1.0, wide * 0.8))
        w = a.cell
        h = int(round(w / (FRAME["ratio"] * (1.25 if wide > 1.2 else 1.0)))) if not a.focus else w
        rows = [[] for _ in a.views]
        for t in times:
            s.pose(name, float(t))
            for r, v in zip(rows, a.views):
                r.append(s.shoot(v, w, h, focus, tmp))
        save(rows, os.path.join(out, "sheet-%s%s.png" % (name, a.suffix)))
    if a.overview or a.clips is None:
        w, h = a.cell, int(round(a.cell / 0.75))
        pics = []
        for name in clips.CLIPS:
            s.pose(name, KEY[name])
            pics.append(s.shoot("quarter", w, h, (0, -0.10, FRAME["z"], 1.95), tmp))
        save([pics[i:i + 6] for i in range(0, 18, 6)], os.path.join(out, "clips.png"))


if __name__ == "__main__":
    main()
