"""Exports one character with its 18 clips as an uncompressed GLB.

    BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
    $BLENDER -b --factory-startup -P character-export.py -- --char a --out <dir>/character-a.glb
    $BLENDER -b --factory-startup -P character-export.py -- --char a --mesh character-a-model.blend --out ...

    --char a|b        character
    --mesh PATH       .blend with the finished meshes, skinned to the bones of character-rig.py.
                      Without it a proxy doll is built from the measured dimensions.
    --objects A B     mesh objects to take from the .blend (default: every mesh with an armature modifier)
    --out PATH        output GLB. Relative paths start at --root
    --root PATH       output root (default: the repository root)
    --clips A B       only these clips (default: all)
    --blend PATH      also saves the scene (mesh, armature, clips as actions) as a .blend

Nothing outside --out and --blend is written.
"""
import argparse
import importlib
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
rig = importlib.import_module("character-rig")
motion = importlib.import_module("character-motion")


# ---------------------------------------------------------------- proxy doll

COLORS = {
    "a": {"skin": "F1C8A2", "hair": "33251F", "hat": "6F7C8D", "cuff": "5A6475", "pompom": "F2F4F7", "top": "27466B",
          "sleeve": "1F395A", "knit": "B4303B", "legs": "2A3342", "boot": "6A452E", "sole": "2B1C15",
          "trim": "2F5480", "dark": "221A18", "blush": "E79C86"},
    "b": {"skin": "F1C8A2", "hair": "4B3026", "hat": "EEF2F6", "cuff": "CBD4E1", "pompom": "B4303B", "top": "B4303B",
          "sleeve": "93242F", "knit": "27466B", "legs": "3B3140", "boot": "8A5A3C", "sole": "2B1C15",
          "trim": "EEF2F6", "dark": "221A18", "blush": "E79C86"},
}


class Parts:
    def __init__(self):
        self.v, self.f, self.w, self.m, self.names = [], [], [], [], []

    def add(self, name, mat, verts, faces, weights):
        base = sum(len(x) for x in self.v)
        self.v.append(np.asarray(verts, float))
        self.f += [tuple(base + i for i in f) for f in faces]
        self.m += [mat] * len(faces)
        self.w += list(weights)
        self.names += [name] * len(verts)

    def loft(self, name, mat, rings, weights, cap=True):
        """rings: list of (K,3) loops, weights: per ring a dict or a list of K dicts."""
        k = len(rings[0])
        v = np.concatenate(rings)
        f = [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j)
             for i in range(len(rings) - 1) for j in range(k)]
        w = []
        for x in weights:
            w += list(x) if isinstance(x, list) else [x] * k
        if cap:
            for ring, at, flip in ((rings[0], 0, True), (rings[-1], (len(rings) - 1) * k, False)):
                c = len(v)
                v = np.concatenate([v, ring.mean(0)[None]])
                w.append(w[at])
                f += [(at + (j + 1) % k, at + j, c) if flip else (at + j, at + (j + 1) % k, c) for j in range(k)]
        self.add(name, mat, v, f, w)

    def ellipsoid(self, name, mat, center, radii, weight, axes=None, nu=16, nv=10):
        axes = np.eye(3) if axes is None else np.asarray(axes)
        rings, ws = [], []
        for i in range(nv + 1):
            t = np.pi * (i + 0.02) / (nv + 0.04)
            a = np.linspace(0, 2 * np.pi, nu, endpoint=False)
            p = np.stack([np.sin(t) * np.cos(a) * radii[0], np.sin(t) * np.sin(a) * radii[1],
                          np.full(nu, -np.cos(t) * radii[2])], 1)
            rings.append(p @ axes + center)
            ws.append(weight)
        self.loft(name, mat, rings, ws)


def _circle(c, x, y, r0, r1, k):
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    return c + np.outer(np.cos(a) * r0, x) + np.outer(np.sin(a) * r1, y)


def _mix(a, b, t):
    t = float(np.clip(t, 0, 1))
    out = {}
    for src, s in ((a, 1 - t), (b, t)):
        for k, v in src.items():
            if v * s > 1e-4:
                out[k] = out.get(k, 0) + v * s
    return out


def proxy_parts(char):
    b = motion.Body(char)
    d, H, T, s = b.dims, b.head, b.tail, b.scale
    P = Parts()
    X, Y, Z = np.eye(3)

    # torso with hem
    th, tc = d["torso-hem"], d["torso-chest"]
    hem_z = H["hem-side-l"][2]
    K = 48
    ang = np.linspace(0, 2 * np.pi, K, endpoint=False)
    anchors = [(0, "hem-side-l"), (np.radians(52), "hem-back-l"), (np.radians(128), "hem-back-r"), (np.pi, "hem-side-r"),
               (np.radians(232), "hem-front-r"), (np.radians(308), "hem-front-l"), (2 * np.pi, "hem-side-l")]

    def around(a):
        for (a0, n0), (a1, n1) in zip(anchors, anchors[1:]):
            if a <= a1:
                return _mix({n0: 1.0}, {n1: 1.0}, (a - a0) / (a1 - a0))

    def spine_w(z):
        for lo, hi in (("hips", "spine"), ("spine", "chest")):
            mid = H[hi][2]
            if z < mid + 0.04 * s:
                return _mix({lo: 1.0}, {hi: 1.0}, (z - mid + 0.04 * s) / (0.08 * s))
        return {"chest": 1.0}

    rings, ws = [], []
    top = H["neck"][2] + 0.01
    for z in np.concatenate([[top, top - 0.012], np.linspace(tc["z"], th["z-side"], 22)]):
        ra, rb = b.torso_radii(min(z, tc["z"]))
        if z > tc["z"]:
            k = np.sqrt(max(0.05, 1 - ((z - tc["z"]) / (top - tc["z"] + 1e-6)) ** 2)) if z < top else 0.45
            ra, rb = ra * k, rb * k
        u = np.clip((H["spine"][2] - z) / (H["spine"][2] - th["z-side"]), 0, 1)
        dz = (th["z-side"] - th["z-front"]) * u * np.abs(np.sin(ang)) ** 1.5
        rings.append(np.stack([np.cos(ang) * ra, np.sin(ang) * rb, z - dz], 1))
        base = spine_w(z)
        h = np.clip((hem_z - z) / (0.09 * s), 0, 1)
        h = h * h * (3 - 2 * h)
        ws.append([_mix(base, around(a), h) for a in ang])
    P.loft("torso", "top", rings, ws, cap=False)
    if th["rim"]:
        edge, r = rings[-1], th["rim"] * 0.8
        nr = 10
        tube = []
        for q in np.linspace(0, 2 * np.pi, nr, endpoint=False):
            out = np.stack([np.cos(ang) / th["rx"], np.sin(ang) / th["ry"], 0 * ang], 1)
            out /= np.linalg.norm(out, axis=1)[:, None]
            tube.append(edge + out * np.cos(q) * r * 0.7 + Z * np.sin(q) * r)
        P.loft("torso", "trim", tube + [tube[0]], [ws[-1]] * (nr + 1), cap=False)

    # scarf ring and tail
    sc = d["scarf-ring"]
    zc, rz_, rt = (sc["z0"] + sc["z1"]) / 2, (sc["z1"] - sc["z0"]) / 2, 0.045 * s
    tube, k = [], 32
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    for q in np.linspace(0, 2 * np.pi, 13):
        tube.append(np.stack([np.cos(a) * (sc["rx"] - rt + rt * np.cos(q)), np.sin(a) * (sc["ry"] - rt + rt * np.cos(q)),
                              zc + rz_ * np.sin(q) + 0 * a], 1))
    P.loft("scarf-ring", "knit", tube, [{"chest": 0.7, "neck": 0.3}] * 13, cap=False)
    st = d["scarf-tail"]
    pts = [H["scarf-1"], (H["scarf-1"] + H["scarf-2"]) / 2, H["scarf-2"], (H["scarf-2"] + H["scarf-3"]) / 2, H["scarf-3"],
           (H["scarf-3"] + T["scarf-3"]) / 2, T["scarf-3"]]
    wt = [{"scarf-1": 1}, {"scarf-1": 1}, {"scarf-1": .5, "scarf-2": .5}, {"scarf-2": 1}, {"scarf-2": .5, "scarf-3": .5},
          {"scarf-3": 1}, {"scarf-3": 1}]
    P.loft("scarf-tail", "knit", [_circle(p, X, Y, (st["x1"] - st["x0"]) / 2, 0.012, 12) for p in pts], wt)

    # head
    hd, he = d["head"], {"head": 1.0}
    P.ellipsoid("head", "skin", np.array([0, 0, hd["z"]]), (hd["rx"], hd["ry"], hd["z"] - hd["chin"]), he, nu=28, nv=18)
    bn, bc = d["beanie"], d["beanie-cuff"]
    prof = [(np.cos(q), np.sin(q)) for q in np.linspace(0, np.pi / 2 * 0.98, 8)]
    P.loft("beanie", "hat", [_circle(np.array([0, 0, bc["z1"] - 0.02 + (bn["top"] - bc["z1"] + 0.02) * v]), X, Y,
                                     bn["rx"] * c, bn["ry"] * c, 28) for c, v in prof], [he] * 8)
    zc, hz = (bc["z0"] + bc["z1"]) / 2, (bc["z1"] - bc["z0"]) / 2
    P.loft("beanie", "cuff", [_circle(np.array([0, 0, zc + hz * np.sin(q)]), X, Y, bc["rx"] - 0.04 + 0.04 * np.cos(q),
                                      bc["ry"] - 0.04 + 0.04 * np.cos(q), 28) for q in np.linspace(-np.pi, np.pi, 13)], [he] * 13)
    pm = d["pompom"]
    P.ellipsoid("pompom", "pompom", np.array([0, 0, pm["z"]]), (pm["r"],) * 3, {"pompom": 1.0})

    def face_y(x, z):
        q = 1 - (x / hd["rx"]) ** 2 - ((z - hd["z"]) / (hd["z"] - hd["chin"])) ** 2
        return -hd["ry"] * np.sqrt(max(q, 0.01))
    for g in (1, -1):
        e, bl = d["eye"], d["blush"]
        P.ellipsoid("face", "dark", np.array([g * e["x"], face_y(e["x"], e["z"]), e["z"]]), (e["rx"], 0.008, e["rz"]), he, nu=10, nv=6)
        P.ellipsoid("face", "blush", np.array([g * bl["x"], face_y(bl["x"], bl["z"]) + 0.004, bl["z"]]), (bl["rx"] * .8, 0.008, bl["rz"]), he, nu=10, nv=6)
        if "ear" in d:
            P.ellipsoid("head", "skin", np.array([g * d["ear"]["x"], 0, d["ear"]["z"]]), (0.03, 0.02, d["ear"]["r"]), he, nu=10, nv=6)
    n, m = d["nose"], d["mouth"]
    P.ellipsoid("face", "blush", np.array([0, face_y(0, n["z"]), n["z"]]), (n["rx"], 0.012, 0.010), he, nu=8, nv=6)
    P.ellipsoid("face", "dark", np.array([0, face_y(0, m["z-mid"]), m["z-mid"]]), (m["rx"] * .8, 0.006, 0.005), he, nu=8, nv=6)
    if char == "a":
        P.ellipsoid("hair", "hair", np.array([0, 0.012, hd["z"] + 0.01]), (hd["rx"] + .004, hd["ry"] + .004, 0.19), he, nu=24, nv=14)
    else:
        hr = d["hair"]
        rings, ws = [], []
        for z in np.linspace(1.10, hr["back-z0"] + 0.02, 14):
            u = (1.10 - z) / (1.10 - hr["back-z0"])
            y0 = 0.205 - 0.02 * u
            q = np.linspace(-1, 1, 14)
            wd = hr["rx"] * (0.92 + 0.08 * np.sin(np.pi * u))
            front = np.stack([q * wd, y0 - 0.02 - 0.17 * np.abs(q) ** 3, z + 0 * q], 1)
            back = np.stack([q[::-1] * wd, y0 + 0.022 - 0.17 * np.abs(q[::-1]) ** 3, z + 0 * q], 1)
            rings.append(np.concatenate([front, back]))
            z1, z2 = H["hair-back-1"][2], H["hair-back-2"][2]
            w = _mix(he, {"hair-back-1": 1.0}, (z1 + .02 - z) / 0.08) if z > z2 + 0.05 else \
                _mix({"hair-back-1": 1.0}, {"hair-back-2": 1.0}, (z2 + 0.05 - z) / 0.1)
            ws.append(w)
        P.loft("hair-back", "hair", rings, ws)
        for g, sd in ((1, "l"), (-1, "r")):
            h1, h2 = "hair-%s-1" % sd, "hair-%s-2" % sd
            pts = [H[h1] + Z * .03, H[h1] * .5 + H[h2] * .5, H[h2], H[h2] * .5 + T[h2] * .5, T[h2] - Z * .06]
            wt = [he, {h1: 1}, {h1: .5, h2: .5}, {h2: 1}, {h2: 1}]
            P.loft("hair-side", "hair", [_circle(p, X, Y, 0.024, 0.06 - 0.008 * i, 12) for i, p in enumerate(pts)], wt)

    # arms, gloves, legs, boots
    ar, gl, lg, bt, cu = d["arm"], d["glove"], d["leg"], d["boot"], d["boot-cuff"]
    for sd in ("l", "r"):
        g = motion.SIGN[sd]
        su, el, wr, tip = H["upper-arm-" + sd], H["lower-arm-" + sd], H["hand-" + sd], T["hand-" + sd]
        u, lo, h, sh = "upper-arm-" + sd, "lower-arm-" + sd, "hand-" + sd, "shoulder-" + sd
        ax = motion.unit(wr - su)
        side = motion.unit(np.cross(ax, Y))
        rings, ws = [], []
        for q in (-0.02, 0.02, 0.06, 0.10, 0.13, 0.16, 0.175, 0.19, 0.22, 0.26, 0.30, 0.335):
            q = q * s
            l1 = np.linalg.norm(el - su)
            c = su + motion.unit(el - su) * q if q < l1 else el + motion.unit(wr - el) * (q - l1)
            r = ar["r"] * (0.72 if q < 0 else 0.9 if q < 0.03 * s else 1.0)
            rings.append(_circle(c, side, Y, r, r, 20))
            w = _mix({sh: 1.0}, {u: 1.0}, (q + 0.03 * s) / (0.06 * s))
            ws.append(_mix(w, {lo: 1.0}, (q - l1 + 0.035 * s) / (0.07 * s)))
        P.loft("arm-" + sd, "sleeve", rings, ws)
        P.loft("arm-" + sd, "trim", [_circle(wr - ax * (0.045 - 0.0225 * (1 + np.cos(q))) * s, side, Y,
                                             ar["cuff"] * (0.82 + 0.18 * np.sin(q)), ar["cuff"] * (0.82 + 0.18 * np.sin(q)), 20)
                                     for q in np.linspace(np.pi, 0, 7)], [{lo: 1.0}] * 7)
        pl = b.palm[sd]
        f, n = motion.unit(tip - wr), pl["normal"]
        t = pl["thumb"]
        P.ellipsoid("glove-" + sd, "knit", wr + (tip - wr) * 0.53, (gl["rx"] * 0.92, 0.058 * s, gl["length"] * 0.47), {h: 1.0},
                    axes=np.stack([t, n, f]), nu=16, nv=10)
        ta = motion.unit(f * 0.8 + t * 0.6)
        P.ellipsoid("glove-" + sd, "knit", wr + f * 0.055 * s + t * 0.062 * s, (0.026 * s, 0.026 * s, 0.045 * s), {h: 1.0},
                    axes=np.stack([np.cross(n, ta), n, ta]), nu=10, nv=8)

        hp, kn, an = H["upper-leg-" + sd], H["lower-leg-" + sd], H["foot-" + sd]
        ul, ll, ft, to = "upper-leg-" + sd, "lower-leg-" + sd, "foot-" + sd, "toe-" + sd
        rings, ws = [], []
        for z in np.linspace(hp[2] + 0.03, cu["z1"] - 0.03, 14):
            t_ = np.clip((hp[2] - z) / (hp[2] - kn[2]), 0, 1)
            y = hp[1] + (kn[1] - hp[1]) * t_ if z > kn[2] else kn[1] + (an[1] - kn[1]) * (kn[2] - z) / (kn[2] - an[2])
            rings.append(_circle(np.array([hp[0], y, z]), X, Y, lg["r"], lg["r"], 16))
            w = _mix({"hips": 1.0}, {ul: 1.0}, (hp[2] + 0.03 - z) / 0.04)
            ws.append(_mix(w, {ll: 1.0}, (kn[2] + 0.03 * s - z) / (0.06 * s)))
        P.loft("leg-" + sd, "legs", rings, ws)
        zc, hz = (cu["z0"] + cu["z1"]) / 2, (cu["z1"] - cu["z0"]) / 2
        P.loft("boot-" + sd, "trim" if char == "b" else "boot",
               [_circle(np.array([hp[0], 0.008, zc + hz * np.sin(q)]), X, Y, cu["rx"] - .02 + .02 * np.cos(q),
                        cu["rx"] - .02 + .02 * np.cos(q), 18) for q in np.linspace(-np.pi, np.pi, 9)], [{ll: 1.0}] * 9, cap=False)
        shaft = [_circle(np.array([hp[0], 0.008, z]), X, Y, bt["rx"] * .92, bt["rx"] * .92, 18) for z in (cu["z0"] + .01, an[2] + .02 * s)]
        P.loft("boot-" + sd, "boot", shaft, [{ll: 1.0}, {ll: .5, ft: .5}])

        def outline(z, grow):
            q = np.linspace(0, 2 * np.pi, 28, endpoint=False)
            cy, ry_ = (bt["y0"] + bt["y1"]) / 2, (bt["y1"] - bt["y0"]) / 2
            c, s_ = np.cos(q), np.sin(q)
            e = 0.62
            return np.stack([hp[0] + np.sign(c) * np.abs(c) ** e * bt["rx"] * grow,
                             cy + np.sign(s_) * np.abs(s_) ** e * ry_ * grow, 0 * q + z], 1)

        def foot_w(ring):
            j = H[to][1]
            return [_mix({ft: 1.0}, {to: 1.0}, (j + 0.012 * s - p[1]) / (0.024 * s)) for p in ring]
        rr = [outline(z, k_) for z, k_ in ((0.0, 0.93), (0.006, 0.99), (bt["sole"], 1.0))]
        P.loft("boot-" + sd, "sole", rr, [foot_w(r) for r in rr])
        rr = [outline(bt["sole"], 0.97), outline(0.070 * s, 0.93), outline(0.095 * s, 0.75)]
        rr[1][:, 1] = np.maximum(rr[1][:, 1], bt["y0"] + 0.012)
        rr[2][:, 1] = np.maximum(rr[2][:, 1], bt["y0"] + 0.045)
        P.loft("boot-" + sd, "boot", rr, [foot_w(r) for r in rr])
    return P


def srgb(hexa):
    c = np.array([int(hexa[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)) + (1.0,)


def build_proxy(char, arm_obj):
    import bmesh
    import bpy
    parts = proxy_parts(char)
    me = bpy.data.meshes.new("proxy-" + char)
    verts = np.concatenate(parts.v)
    me.from_pydata([tuple(v) for v in verts], [], parts.f)
    mats = sorted(set(parts.m))
    for m in mats:
        mat = bpy.data.materials.new("proxy-" + m)
        mat.use_nodes = True
        col = srgb(COLORS[char][m])
        mat.diffuse_color = col
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                node.inputs["Base Color"].default_value = col
                node.inputs["Roughness"].default_value = 0.85
        me.materials.append(mat)
    me.polygons.foreach_set("material_index", [mats.index(m) for m in parts.m])
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.update()
    obj = bpy.data.objects.new("proxy-" + char, me)
    bpy.context.scene.collection.objects.link(obj)
    groups = {}
    for i, w in enumerate(parts.w):
        top = sorted(w.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
        total = sum(v for _, v in top)
        for name, v in top:
            groups.setdefault(name, []).append((i, v / total))
    for name in rig.BONES:
        if name in groups:
            vg = obj.vertex_groups.new(name=name)
            for i, v in groups[name]:
                vg.add([i], v, "REPLACE")
    obj.parent = arm_obj
    mod = obj.modifiers.new("armature", "ARMATURE")
    mod.object = arm_obj
    return obj


def load_meshes(char, path, names, arm_obj):
    """Appends the skinned meshes of the model file and binds them to our armature."""
    import bpy
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        dst.objects = list(src.objects)
    objs = []
    for o in dst.objects:
        if o is None:
            continue
        skinned = o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)
        if not skinned or (names and o.name.split(".")[0] not in names):
            continue
        bpy.context.scene.collection.objects.link(o)
        for m in o.modifiers:
            if m.type == "ARMATURE":
                if m.object is not None:
                    check_rest(char, m.object)
                m.object = arm_obj
        world = o.matrix_world.copy()
        o.parent = arm_obj
        o.matrix_parent_inverse.identity()
        o.matrix_world = world
        o.hide_viewport = o.hide_render = False
        unknown = [g.name for g in o.vertex_groups if g.name not in rig.BONES]
        if unknown:
            print("WARNING vertex groups without a bone in", o.name, unknown)
        objs.append(o)
    for o in list(bpy.data.objects):
        if o is not arm_obj and o not in objs:
            bpy.data.objects.remove(o)
    if not objs:
        raise SystemExit("no skinned mesh found in " + path)
    return objs


def check_rest(char, other):
    """The model must be bound to the bind pose of character-rig.py."""
    joints = rig.joints(char)
    for name, p in joints.items():
        q = other.data.bones[name].head_local
        if max(abs(a - b) for a, b in zip(p, q)) > 1e-4:
            raise SystemExit("bind pose of %s differs at %s: %s, expected %s" % (other.name, name, tuple(q), p))


# ---------------------------------------------------------------- actions

def write_action(arm_obj, name, clip):
    """clip["keys"]: bone -> (local rotations (F,3,3), offsets (F,3) or None) from character-motion.py."""
    import bpy
    from bpy_extras import anim_utils
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    slot = act.slots.new("OBJECT", arm_obj.name)
    act.layers.new("base").strips.new(type="KEYFRAME")
    bag = anim_utils.action_ensure_channelbag_for_slot(act, slot)
    lin = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value

    def write(path, group, values):
        frames = np.arange(len(values), dtype=float)
        for i in range(values.shape[1]):
            fc = bag.fcurves.new(path, index=i, group_name=group)
            fc.keyframe_points.add(len(values))
            fc.keyframe_points.foreach_set("co", np.stack([frames, values[:, i]], 1).ravel())
            fc.keyframe_points.foreach_set("interpolation", [lin] * len(values))
            fc.update()

    for bone in rig.BONES:
        if bone not in clip["keys"]:
            continue
        L, off = clip["keys"][bone]
        R = np.array(arm_obj.data.bones[bone].matrix_local.to_3x3())
        q = motion.to_quat(R.T @ L @ R)
        if q[0, 0] < 0:
            q[0] = -q[0]
        for i in range(1, len(q)):
            if q[i] @ q[i - 1] < 0:
                q[i] = -q[i]
        base = arm_obj.pose.bones[bone].path_from_id()
        write(base + ".rotation_quaternion", bone, q)
        if off is not None:
            write(base + ".location", bone, off @ R)
    return act


# ---------------------------------------------------------------- GLB

def read_glb(path):
    data = open(path, "rb").read()
    n = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20:20 + n]), data[20 + n + 8:]


def tidy_glb(path, order):
    """Fixed order for clips, channels and their data. The exporter shuffles channels of one-key clips."""
    j, blob = read_glb(path)
    rank = {n: i for i, n in enumerate(order)}
    j["animations"].sort(key=lambda a: rank.get(a["name"], 99))
    old_acc, old_view = j["accessors"], j["bufferViews"]
    moved = []                                          # animation accessors in their new order
    for an in j["animations"]:
        an["channels"].sort(key=lambda c: (c["target"]["node"], c["target"]["path"]))
        an["samplers"] = [an["samplers"][c["sampler"]] for c in an["channels"]]
        for i, c in enumerate(an["channels"]):
            c["sampler"] = i
        for smp in an["samplers"]:
            moved += [k for k in (smp["input"], smp["output"]) if k not in moved]
    views = [old_acc[k]["bufferView"] for k in moved]
    sparse = [part for a in old_acc if "sparse" in a for part in (a["sparse"]["indices"], a["sparse"]["values"])]
    others = {a.get("bufferView") for i, a in enumerate(old_acc) if i not in moved} \
        | {im.get("bufferView") for im in j.get("images", [])} | {part["bufferView"] for part in sparse}
    assert len(set(views)) == len(views) and not others & set(views), "animation data shares buffer views"
    acc_order = [i for i in range(len(old_acc)) if i not in moved] + moved
    view_order = [i for i in range(len(old_view)) if i not in views] + views
    new_acc = {k: i for i, k in enumerate(acc_order)}
    new_view = {k: i for i, k in enumerate(view_order)}
    data = b""
    j["bufferViews"] = []
    for k in view_order:
        v = dict(old_view[k])
        start = v.get("byteOffset", 0)
        v["byteOffset"] = len(data)
        data += blob[start:start + v["byteLength"]]
        data += b"\0" * (-len(data) % 4)
        j["bufferViews"].append(v)
    j["buffers"][0]["byteLength"] = len(data)
    j["accessors"] = [dict(old_acc[k], bufferView=new_view[old_acc[k]["bufferView"]]) if "bufferView" in old_acc[k] else old_acc[k]
                      for k in acc_order]
    for part in sparse:
        part["bufferView"] = new_view[part["bufferView"]]
    for im in j.get("images", []):
        if "bufferView" in im:
            im["bufferView"] = new_view[im["bufferView"]]
    for sk in j.get("skins", []):
        if "inverseBindMatrices" in sk:
            sk["inverseBindMatrices"] = new_acc[sk["inverseBindMatrices"]]
    for me in j.get("meshes", []):
        for pr in me["primitives"]:
            for group in [pr["attributes"]] + pr.get("targets", []):
                for k in group:
                    group[k] = new_acc[group[k]]
            if "indices" in pr:
                pr["indices"] = new_acc[pr["indices"]]
    for an in j["animations"]:
        for smp in an["samplers"]:
            smp["input"], smp["output"] = new_acc[smp["input"]], new_acc[smp["output"]]
    text = json.dumps(j, separators=(",", ":"), ensure_ascii=False).encode()
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(data)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(text), b"JSON") + text
                + struct.pack("<I4s", len(data), b"BIN\0") + data)
    return j


def save_blend(arm, path):
    """Source file with every clip as an action. idle is the active one. Image paths are relative."""
    import bpy
    act = bpy.data.actions["idle"] if "idle" in bpy.data.actions else bpy.data.actions[0]
    arm.animation_data.action = act
    arm.animation_data.action_slot = act.slots[0]
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 0, int(act.frame_range[1])
    scene.frame_set(0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-6] + "-tmp.blend"
    bpy.ops.wm.save_as_mainfile(filepath=tmp, compress=True, relative_remap=True)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_as_mainfile(filepath=tmp, compress=True)
    os.replace(tmp, path)
    if os.path.exists(tmp + "1"):
        os.remove(tmp + "1")
    print("BLEND", path, os.path.getsize(path))


def export(char, out, mesh=None, objects=None, only=None, blend=None):
    import bpy
    clips = importlib.import_module("character-clips")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = motion.FPS, 1.0
    arm = rig.build_armature(char)
    if mesh:
        load_meshes(char, os.path.abspath(mesh), objects, arm)
    else:
        build_proxy(char, arm)
    arm.animation_data_create()
    for name in clips.CLIPS:
        if only and name not in only:
            continue
        write_action(arm, name, clips.build(char, name))
    scene.frame_set(0)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=out, export_format="GLB", export_yup=True, export_animations=True, export_animation_mode="ACTIONS",
        export_force_sampling=False, export_optimize_animation_size=False, export_rest_position_armature=True,
        export_def_bones=False, export_skins=True, export_morph=True, export_morph_normal=True,
        export_morph_animation=False, export_materials="EXPORT", export_image_format="AUTO", export_tangents=False)
    j = tidy_glb(out, list(clips.CLIPS))
    print("EXPORT " + json.dumps({"file": out, "bytes": os.path.getsize(out), "joints": len(j["skins"][0]["joints"]),
                                  "clips": [a["name"] for a in j["animations"]]}))
    if blend:
        save_blend(arm, blend)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--char", choices=rig.CHARACTERS, required=True)
    p.add_argument("--mesh")
    p.add_argument("--objects", nargs="*")
    p.add_argument("--out", required=True)
    p.add_argument("--root", default=os.path.dirname(os.path.dirname(HERE)))
    p.add_argument("--clips", nargs="*")
    p.add_argument("--blend")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    export(a.char, os.path.join(os.path.abspath(a.root), a.out), a.mesh, a.objects, a.clips,
           os.path.join(os.path.abspath(a.root), a.blend) if a.blend else None)


if __name__ == "__main__":
    main()
