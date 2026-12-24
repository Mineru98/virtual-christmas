"""Checks the clips inside exported character GLBs and draws review sheets.

    BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
    $BLENDER -b --factory-startup -P character-check-motion.py -- --a A.glb --b B.glb --out DIR
    $BLENDER ... -- --a A.glb --b B.glb --out DIR --sheets            all sheets and pair images
    $BLENDER ... -- --a A.glb --b B.glb --out DIR --sheets walk run   only these sheets
    $BLENDER ... -- --a A.glb --b B.glb --out DIR --no-check --pairs  only pair-heart.png and pair-hold.png

Everything is read from the GLB files: node transforms, skin and animation samplers are evaluated here,
at 120 Hz, the way three.js does it (linear and spherical interpolation between keys).
Writes motion-check.json, sheet-<clip>.png (a above b), pair-heart.png and pair-hold.png to --out.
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
clips = importlib.import_module("character-clips")

RATE = 120
SIDES = ("l", "r")
TO_BLENDER = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)      # (X, Y, Z) glTF -> (x, y, z)
COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


# ---------------------------------------------------------------- GLB

class Glb:
    def __init__(self, path):
        data = open(path, "rb").read()
        n = struct.unpack("<I", data[12:16])[0]
        self.j = j = json.loads(data[20:20 + n])
        self.bin = data[20 + n + 8:]
        self.nodes = j["nodes"]
        self.parent = {c: i for i, nd in enumerate(self.nodes) for c in nd.get("children", [])}
        skin = j["skins"][0]
        self.joints = skin["joints"]
        self.names = [self.nodes[i]["name"] for i in self.joints]
        self.ibm = self.read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
        self.anims = {a["name"]: a for a in j.get("animations", [])}
        self.index = {n: k for k, n in enumerate(self.names)}
        self.mesh()

    def read(self, i):
        a = self.j["accessors"][i]
        v = self.j["bufferViews"][a["bufferView"]]
        dt, w = np.dtype(COMPONENT[a["componentType"]]), WIDTH[a["type"]]
        start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = v.get("byteStride", dt.itemsize * w)
        raw = np.frombuffer(self.bin, np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * w, offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, (a["count"], dt.itemsize * w), (stride, 1))
        out = np.frombuffer(rows.tobytes(), dt).reshape(a["count"], w)
        if a.get("normalized"):
            out = out / np.iinfo(dt).max
        return out[:, 0] if w == 1 else out

    def mesh(self):
        pos, jn, wt, tri, mat, nrm = [], [], [], [], [], []
        base = 0
        for i, nd in enumerate(self.nodes):
            if "mesh" not in nd or "skin" not in nd:
                continue
            for p in self.j["meshes"][nd["mesh"]]["primitives"]:
                at = p["attributes"]
                pos.append(self.read(at["POSITION"]).astype(float))
                nrm.append(self.read(at["NORMAL"]).astype(float))
                jn.append(self.read(at["JOINTS_0"]).astype(int))
                wt.append(self.read(at["WEIGHTS_0"]).astype(float))
                tri.append(self.read(p["indices"]).reshape(-1, 3).astype(int) + base)
                mat += [self.j["materials"][p["material"]]["name"]] * len(pos[-1])
                base += len(pos[-1])
        self.pos, self.jn, self.wt = np.concatenate(pos), np.concatenate(jn), np.concatenate(wt)
        self.nrm, self.tri, self.mat = np.concatenate(nrm), np.concatenate(tri), np.array(mat)
        self.wt = self.wt / self.wt.sum(1, keepdims=True)
        full = np.zeros((len(self.pos), len(self.joints)))
        for k in range(4):
            np.add.at(full, (np.arange(len(full)), self.jn[:, k]), self.wt[:, k])
        self.full = full

    def track(self, name):
        """node -> path -> (times, values)"""
        out = {}
        an = self.anims[name]
        for ch in an["channels"]:
            s = an["samplers"][ch["sampler"]]
            assert s.get("interpolation", "LINEAR") == "LINEAR", s
            out.setdefault(ch["target"]["node"], {})[ch["target"]["path"]] = (
                self.read(s["input"]).astype(float), self.read(s["output"]).astype(float))
        return out

    def evaluate(self, times, *layers):
        """World matrices of the joints in Blender axes (F, joints, 4, 4). Later layers override earlier ones.
        A layer is a clip name; looping is the caller's business (times are clamped)."""
        tracks = {}
        for name in layers:
            for node, paths in self.track(name).items():
                tracks.setdefault(node, {}).update(paths)
        F = len(times)
        world = {}

        def at(tv, default):
            if tv is None:
                return np.broadcast_to(np.asarray(default, float), (F, len(default)))
            x, y = tv
            if len(x) == 1:
                return np.broadcast_to(y[0], (F, y.shape[1]))
            i = np.clip(np.searchsorted(x, times, side="right") - 1, 0, len(x) - 2)
            u = np.clip((times - x[i]) / (x[i + 1] - x[i]), 0, 1)[:, None]
            a, b = y[i], y[i + 1]
            if y.shape[1] == 3:
                return a + (b - a) * u
            d = np.sum(a * b, 1, keepdims=True)
            b = np.where(d < 0, -b, b)
            th = np.arccos(np.clip(np.abs(d), -1, 1))
            sn = np.sin(th)
            near = sn < 1e-4
            sn = np.where(near, 1, sn)
            q = np.where(near, 1 - u, np.sin((1 - u) * th) / sn) * a + np.where(near, u, np.sin(u * th) / sn) * b
            return q / np.linalg.norm(q, axis=1, keepdims=True)

        def matrix(i):
            if i in world:
                return world[i]
            nd, tk = self.nodes[i], tracks.get(i, {})
            t = at(tk.get("translation"), nd.get("translation", [0, 0, 0]))
            q = at(tk.get("rotation"), nd.get("rotation", [0, 0, 0, 1]))
            m = np.zeros((F, 4, 4))
            m[:, :3, :3] = motion.from_quat(q[:, [3, 0, 1, 2]]) * np.asarray(nd.get("scale", [1, 1, 1]), float)
            m[:, :3, 3], m[:, 3, 3] = t, 1
            if i in self.parent:
                m = matrix(self.parent[i]) @ m
            world[i] = m
            return m
        W = np.stack([matrix(i) for i in self.joints], 1)
        self.skin_m = W @ self.ibm[None]                                  # glTF bind space -> glTF posed
        C = np.eye(4)
        C[:3, :3] = TO_BLENDER
        return C @ W, C @ self.skin_m @ C.T                                # and the same in Blender axes

    def skin(self, S, select=None, normals=False):
        """Deformed vertices (F, V, 3) in Blender axes for skin matrices S."""
        sel = slice(None) if select is None else select
        p = self.pos[sel] @ TO_BLENDER.T
        w = self.full[sel]
        M = np.einsum("vj,fjab->fvab", w, S)
        v = np.einsum("fvab,vb->fva", M[..., :3, :3], p) + M[..., :3, 3]
        if not normals:
            return v
        n = np.einsum("fvab,vb->fva", M[..., :3, :3], self.nrm[sel] @ TO_BLENDER.T)
        return v, n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


class View:
    """A clip sampled at times: joint positions, rotations and points carried by bones."""

    def __init__(self, glb, char, times, *layers):
        self.g, self.char, self.t = glb, char, np.asarray(times, float)
        self.W, self.S = glb.evaluate(self.t, *layers)

    def pos(self, bone):
        return self.W[:, self.g.index[bone], :3, 3]

    def carry(self, bone, p):
        m = self.S[:, self.g.index[bone]]
        return np.einsum("fab,b->fa", m[:, :3, :3], np.asarray(p, float)) + m[:, :3, 3]

    def turn(self, bone, v):
        return np.einsum("fab,b->fa", self.S[:, self.g.index[bone], :3, :3], np.asarray(v, float))

    def palm(self, s, key="surface"):
        return self.carry("hand-" + s, rig.palms(self.char)[s][key])

    def soles(self):
        return {n: self.carry(b, p) for n, (b, p) in rig.contacts(self.char).items()}


def times_of(name):
    sec = clips.CLIPS[name][0]
    return np.arange(int(round(sec * RATE)) + 1) / RATE


# ---------------------------------------------------------------- checks

def r4(x):
    return round(float(x), 4)


def check_names(g):
    out = {"missing": [n for n in clips.CLIPS if n not in g.anims], "extra": [n for n in g.anims if n not in clips.CLIPS],
           "clips": {}, "joints": len(g.joints), "ok": True}
    arm = {b + "-" + s for b in ("shoulder", "upper-arm", "lower-arm", "hand") for s in SIDES}
    for n in clips.CLIPS:
        if n not in g.anims:
            continue
        tk = g.track(n)
        first = {float(x[0]) for p in tk.values() for x, _ in p.values()}
        last = {float(x[-1]) for p in tk.values() for x, _ in p.values()}
        cnt = {len(x) for p in tk.values() for x, _ in p.values()}
        step = max((float(np.max(np.abs(np.diff(x) - 1 / 30))) for p in tk.values() for x, _ in p.values() if len(x) > 1), default=0)
        paths = {q for p in tk.values() for q in p}
        ok = first == {0.0} and all(abs(x - clips.CLIPS[n][0]) < 1e-5 for x in last) and len(cnt) == 1 \
            and paths <= {"rotation", "translation"} and step < 1e-5
        names = {g.nodes[i]["name"] for i in tk}
        if n.startswith("hold-"):
            want = {b for b in arm if b.endswith("-" + n[5])}
            ok = ok and cnt == {1} and names == want
        ok = ok and "root" not in names
        out["clips"][n] = {"length": r4(max(last)), "keys": max(cnt), "bones": len(names), "ok": bool(ok)}
        out["ok"] = out["ok"] and bool(ok)
    out["ok"] = bool(out["ok"] and not out["missing"] and not out["extra"] and len(g.joints) == 38)
    return out


def check_floor(g, char):
    out, worst = {}, 9.0
    soles = [i for i, nm in enumerate(g.names) if nm.startswith(("foot-", "toe-"))]
    sel = np.where(g.full[:, soles].sum(1) > 0.5)[0]
    low = sel[np.argsort(g.pos[sel, 1])[:400]]
    for n in clips.CLIPS:
        if n.startswith("hold-") or n not in g.anims:
            continue
        v = View(g, char, times_of(n), n)
        pts = v.soles()
        z = np.stack([p[:, 2] for p in pts.values()], 1)
        i = np.unravel_index(np.argmin(z), z.shape)
        mz = g.skin(v.S[::2], low)[..., 2].min()
        out[n] = {"min": r4(z.min()), "time": r4(v.t[i[0]]), "point": list(pts)[i[1]], "mesh-min": r4(mz)}
        worst = min(worst, z.min())
    return {"clips": out, "min": r4(worst), "ok": bool(worst >= -0.002)}


def check_slip(g, char):
    out, ok = {}, True
    for n, speed in (("walk", clips.WALK_SPEED), ("run", clips.RUN_SPEED), ("roll", clips.ROLL_SPEED)):
        if n not in g.anims:
            continue
        T = clips.CLIPS[n][0]
        t = np.arange(int(round(2 * T * RATE)) + 1) / RATE
        v = View(g, char, np.mod(t, T), n)
        low_any, worst, where = {}, 0.0, None
        for name, p in v.soles().items():
            ground = p[:, :2] - np.stack([0 * t, speed * t], 1)
            low = p[:, 2] <= 0.008
            low_any.setdefault(name[-1], np.zeros(len(t), bool))
            low_any[name[-1]] |= low
            i = 0
            while i < len(t):
                if low[i]:
                    k = i
                    while k + 1 < len(t) and low[k + 1]:
                        k += 1
                    d = np.linalg.norm(ground[i:k + 1].max(0) - ground[i:k + 1].min(0))
                    if d > worst:
                        worst, where = d, (name, r4(np.mod(t[i], T)), r4(np.mod(t[k], T)))
                    i = k + 1
                else:
                    i += 1
        m = len(t) // 2
        l, r = low_any["l"][:m], low_any["r"][:m]
        out[n] = {"max-slip": r4(worst), "where": where, "contact-l": r4(l.mean()), "contact-r": r4(r.mean()),
                  "both": r4((l & r).mean()), "flight": r4((~l & ~r).mean())}
        ok = ok and worst <= 0.015
        if n == "run":
            ok = ok and out[n]["flight"] > 0
    return {"clips": out, "ok": bool(ok)}


def check_seam(g, char):
    out, ok = {}, True
    for n, (T, loop) in clips.CLIPS.items():
        if not loop or n not in g.anims:
            continue
        f = int(round(T * 30))
        v = View(g, char, np.arange(f + 1) / 30, n)
        p = v.W[:, :, :3, 3]
        gap = np.linalg.norm(p[-1] - p[0], axis=1)
        vel = np.diff(p, axis=0) * 30
        inner = np.linalg.norm(np.diff(vel, axis=0), axis=2).max(0)
        seam = np.linalg.norm(vel[0] - vel[-1], axis=1)
        ratio = np.where(seam > 0.02, seam / np.maximum(inner, 1e-6), 0)
        k = int(np.argmax(ratio))
        good = gap.max() <= 0.0005 and ratio.max() <= 1.001
        out[n] = {"gap": float("%.2g" % gap.max()), "velocity-ratio": r4(ratio.max()), "bone": g.names[k], "ok": bool(good)}
        ok = ok and good
    # one-shot clips start and end in the first frame of idle
    base = View(g, char, [0.0], "idle").W[0, :, :3, 3] if "idle" in g.anims else None
    for n, (T, loop) in clips.CLIPS.items():
        if loop or n not in g.anims or n.startswith("hold-") or base is None:
            continue
        p = View(g, char, [0.0, T], n).W[:, :, :3, 3]
        d = np.linalg.norm(p - base, axis=2).max(1)
        out[n] = {"start-to-idle": r4(d[0]), "end-to-idle": r4(d[1]), "ok": bool(d.max() < 0.0005)}
        ok = ok and d.max() < 0.0005
    return {"clips": out, "ok": bool(ok)}


def bend(v, body, chain, s):
    """Signed bend of knee or elbow in degrees, positive in the natural direction."""
    n = body.hinge[chain[0] + "-" + s]
    a, b, c = (v.pos(x + "-" + s) for x in chain)
    u, w = motion.unit(b - a), motion.unit(c - b)
    hinge = v.turn(chain[0] + "-" + s, n)
    return np.degrees(np.arctan2(np.sum(np.cross(u, w) * hinge, 1), np.sum(u * w, 1)))


SOFT = motion.SOFT


POP = 24.0      # degrees in one frame, with quiet frames on both sides
POP_RUN = 30.0  # shins and feet of run: a cycle has only 10.5 frames, landing and toe-off take one or two of them


def check_joints(g, char):
    body = motion.Body(char)
    out, ok = {}, True
    for n, (T, loop) in clips.CLIPS.items():
        if n not in g.anims or n.startswith("hold-"):
            continue
        v = View(g, char, times_of(n), n)
        row = {}
        for label, chain in (("knee", ("upper-leg", "lower-leg", "foot")), ("elbow", ("upper-arm", "lower-arm", "hand"))):
            lo = min(float(bend(v, body, chain, s).min()) for s in SIDES)
            hi = max(float(bend(v, body, chain, s).max()) for s in SIDES)
            row[label] = [round(lo, 1), round(hi, 1)]
            ok = ok and lo > -0.5
        f = int(round(T * 30))
        k = View(g, char, np.arange(f + 1) / 30, n)
        R = k.S[:, :, :3, :3]
        par = [g.index[rig.PARENT[b]] if rig.PARENT[b] else None for b in g.names]
        worst, pops = (0, None, 0), []
        for i, b in enumerate(g.names):
            L = R[:, i] if par[i] is None else motion.tr(R[:, par[i]]) @ R[:, i]
            d = motion.tr(L[:-1]) @ L[1:]
            ang = np.degrees(np.arccos(np.clip((np.trace(d, axis1=1, axis2=2) - 1) / 2, -1, 1)))
            if ang.max() > worst[0]:
                worst = (float(ang.max()), b, int(np.argmax(ang)))
            stride = n == "run" and b.startswith(("lower-leg-", "foot-", "toe-"))
            pop = POP_RUN if stride else POP
            for x in range(1, len(ang) - 1):
                if ang[x] > pop and ang[x - 1] < 0.35 * ang[x] and ang[x + 1] < 0.35 * ang[x]:
                    pops.append([b, x, round(float(ang[x]), 1)])
            for x in range(1, len(ang) - 2):                       # the same over two frames
                top = max(ang[x], ang[x + 1])
                if not stride and ang[x] + ang[x + 1] > 2.2 * pop and max(ang[x - 1], ang[x + 2]) < 0.35 * top:
                    pops.append([b, x, round(float(ang[x] + ang[x + 1]), 1), "two frames"])
        row["max-turn-per-frame"] = [round(worst[0], 1), worst[1], worst[2]]
        row["pops"] = pops
        ok = ok and not pops
        out[n] = row
    return {"clips": out, "ok": bool(ok)}


def check_targets(gs):
    out, ok = {}, True

    def put(char, clip, what, value, limit=0.01, extra=None):
        nonlocal ok
        good = value <= limit
        out.setdefault(clip, {}).setdefault(char, {})[what] = r4(value) if extra is None else [r4(value), extra]
        ok = ok and bool(good)

    tips = {}
    for char, g in gs.items():
        for s, n in (("l", "hold-left"), ("r", "hold-right")):
            if n in g.anims:
                p = View(g, char, [0.0], "idle", n).palm(s)[0]
                w = np.array([motion.SIGN[s] * clips.HOLD[0], p[1], clips.HOLD[2]])
                put(char, n, "palm", np.linalg.norm(p - w))
        for n, items in clips.targets(char).items():
            if n not in g.anims:
                continue
            for what, s, t, want in items:
                p = View(g, char, [t], n).palm(s)[0]
                want = np.asarray(want, float)
                m = ~np.isnan(want)
                put(char, n, "%s@%.2f" % (what, t), np.linalg.norm((p - want)[m]))
        for n in ("heart-left", "heart-right"):
            if n in g.anims:
                s = "l" if n == "heart-left" else "r"
                tip = View(g, char, times_of(n), n).carry("hand-" + s, rig.palms(char)[s]["tip"])
                put(char, n, "tip-drift", np.linalg.norm(tip - tip[0], axis=1).max(), 0.001)
                tips[char, n] = tip
        if "roll" in g.anims:
            v = View(g, char, times_of("roll"), "roll")
            for s in SIDES:
                d = np.linalg.norm(v.palm(s) - np.array(clips.BALL_CENTER), axis=1) - clips.BALL_RADIUS
                put(char, "roll", "palm-to-surface-" + s, np.abs(d).max())
            legs = 9.0
            for s in SIDES:
                for a, b, r in (("upper-leg", "lower-leg", rig.dims(char)["leg"]["r"]), ("lower-leg", "foot", rig.dims(char)["boot-cuff"]["rx"])):
                    for u in np.linspace(0, 1, 6):
                        q = v.pos(a + "-" + s) * (1 - u) + v.pos(b + "-" + s) * u
                        legs = min(legs, (np.linalg.norm(q - np.array(clips.BALL_CENTER), axis=1) - clips.BALL_RADIUS - r).min())
            for nme, q in v.soles().items():
                q = q + np.array([0, 0, 0.05])
                legs = min(legs, (np.linalg.norm(q - np.array(clips.BALL_CENTER), axis=1) - clips.BALL_RADIUS).min())
            out["roll"][char]["leg-clearance"] = r4(legs)
            ok = ok and legs > 0
    pairs = {}
    for left in gs:
        for right in gs:
            if (left, "heart-left") in tips and (right, "heart-right") in tips:
                a = tips[left, "heart-left"] + [-0.35, 0, 0]
                b = tips[right, "heart-right"] + [0.35, 0, 0]
                d = np.linalg.norm(a[:, None] - b[None], axis=2).max()      # any time offset between the two phones
                pairs[left + "+" + right] = {"gap": r4(d), "height": r4(a[:, 2].mean())}
                ok = ok and d <= 0.01
    return {"clips": out, "heart-pairs": pairs, "ok": bool(ok)}


class Regions:
    """Vertex sets of the GLB mesh by the bones that carry them. Works for the proxy and the real model."""

    def __init__(self, g, char):
        w = {b: g.full[:, i] for b, i in g.index.items()}
        d = rig.dims(char)
        z = g.pos[:, 1]
        total = lambda names: sum(w[b] for b in names)
        hem = [b for b in rig.BONES if b.startswith("hem-")]
        scarf = ["scarf-1", "scarf-2", "scarf-3"]
        rad = np.hypot(g.pos[:, 0] / d["scarf-ring"]["rx"], g.pos[:, 2] / d["scarf-ring"]["ry"])
        ring = (total(["chest", "neck", "head"]) > 0.9) & (z > d["scarf-ring"]["z0"] - 0.01) & (z < d["scarf-ring"]["z1"] + 0.01) & (rad > 0.93) & (w["head"] < 0.5)
        body = (total(["hips", "spine", "chest"] + hem) > 0.93) & ~ring & (z > d["torso-hem"]["z-front"] - 0.05)
        leg_r = d["leg"]["r"] + 0.01
        inner = np.hypot(np.abs(g.pos[:, 0]) - rig.joints(char)["upper-leg-l"][0], g.pos[:, 2]) < leg_r
        self.torso = np.where(body & ~((z < d["torso-hem"]["z-side"] + 0.1) & inner))[0]
        self.hem = np.where(body & (total(hem) > 0.5) & ~inner)[0]
        hd, cu = d["head"], d["beanie-cuff"]
        skull = (g.pos[:, 0] / hd["rx"]) ** 2 + (g.pos[:, 2] / hd["ry"]) ** 2 + ((z - hd["z"]) / (hd["z"] - hd["chin"])) ** 2 < 1.12
        self.head = np.where((w["head"] > 0.6) & (rad > 0.5) & (skull | (z > cu["z0"] - 0.005)))[0]      # loose hair is soft
        self.scarf = np.where(total(scarf) > 0.6)[0]
        self.ring = np.where(ring)[0]
        leg = [b for b in rig.BONES if b.startswith(("upper-leg-", "lower-leg-", "foot-", "toe-"))]
        self.legs = np.where(total(leg) > 0.7)[0]


def _segments(a, b, n):
    u = np.linspace(0, 1, n)[None, :, None]
    return a[:, None] * (1 - u) + b[:, None] * u


def _depth(axis, radius, verts, normals):
    """How deep spheres around axis points reach into a surface given by vertices with outward normals.
    axis (F,A,3), radius (A,), verts (F,V,3) -> (F,A)"""
    out = np.zeros(axis.shape[:2])
    axis, verts, normals = (np.asarray(x, np.float32) for x in (axis, verts, normals))
    for f in range(len(axis)):
        lo, hi = axis[f].min(0) - 0.15, axis[f].max(0) + 0.15
        keep = np.all((verts[f] > lo) & (verts[f] < hi), axis=1)
        if not keep.any():
            out[f] = -1
            continue
        vf, nf = verts[f][keep], normals[f][keep]
        d = axis[f][:, None] - vf[None]
        q = np.einsum("avk,avk->av", d, d)
        i = np.argmin(q, 1)
        dist = np.sqrt(q[np.arange(len(i)), i])
        near = d[np.arange(len(i)), i]
        inside = (np.einsum("ak,ak->a", near, nf[i]) < -0.5 * dist) & (dist < 0.15)
        out[f] = np.where(inside, radius + dist, radius - dist)
    return out


PART = ["upper"] * 3 + ["fore"] * 6 + ["hand"] * 4


def check_overlap(g, char):
    """Depth in metres by clip. The first part of the upper arm is inside the shoulder by design and is skipped."""
    rg = Regions(g, char)
    body = motion.Body(char)
    d = rig.dims(char)
    ar, cu, lg = d["arm"]["r"], d["arm"]["cuff"], d["leg"]["r"]
    s_ = body.scale
    out, ok = {}, True
    layers = [(n, (n,)) for n in clips.CLIPS if n in g.anims and not n.startswith("hold-")]
    layers += [("walk+" + n, ("walk", n)) for n in ("hold-left", "hold-right") if n in g.anims]
    for label, layer in layers:
        T = clips.CLIPS[layer[0]][0]
        t = np.arange(int(round(T * RATE)) + 1)[::2 if T > 1.5 else 1] / RATE
        v = View(g, char, t, *layer)
        torso, tn = g.skin(v.S, rg.torso, True)
        head, hn = g.skin(v.S, rg.head, True)
        ring, rn = g.skin(v.S, rg.ring, True)
        row = {}
        worst = {}

        def note(what, dep):
            i = np.unravel_index(np.argmax(dep), dep.shape)
            if dep[i] > worst.get(what, (-9,))[0]:
                worst[what] = (float(dep[i]), float(v.t[i[0]]), PART[i[1]] + "-" + s if what.startswith("arm") else "")
        for s in SIDES:
            e, w = v.pos("lower-arm-" + s), v.pos("hand-" + s)
            sh = v.pos("upper-arm-" + s)
            tip = v.carry("hand-" + s, rig.palms(char)[s]["tip"])
            upper = _segments(sh + (e - sh) * 0.75, e, 3)
            fore = _segments(e, w, 6)
            hand = _segments(w + (tip - w) * 0.2, w + (tip - w) * 0.72, 4)
            ax = np.concatenate([upper, fore, hand], 1)
            rad = np.concatenate([np.full(3, ar), np.linspace(ar, cu, 6), np.full(4, 0.052 * s_)])
            note("arm-torso", _depth(ax, rad, torso, tn))
            note("arm-head", _depth(ax, rad, head, hn))
            note("arm-scarf-ring", _depth(ax, rad, ring, rn))
            # legs through the hem: hem vertices inside the leg
            hemv = g.skin(v.S, rg.hem)
            hp, kn, an = v.pos("upper-leg-" + s), v.pos("lower-leg-" + s), v.pos("foot-" + s)
            for a, b in ((hp, kn), (kn, an)):
                ab = b - a
                rel = hemv - a[:, None]
                u = np.einsum("fvk,fk->fv", rel, ab) / np.sum(ab * ab, 1)[:, None]
                dist = np.linalg.norm(rel - np.clip(u, 0, 1)[..., None] * ab[:, None], axis=2)
                note("leg-hem", np.where((u > -0.05) & (u < 1), lg - dist, -1))
        sv = g.skin(v.S, rg.scarf)
        near = np.zeros((len(t), sv.shape[1]))
        for f in range(len(t)):
            dd = sv[f][:, None] - torso[f][None]
            i = np.argmin(np.einsum("avk,avk->av", dd, dd), 1)
            near[f] = -np.einsum("ak,ak->a", dd[np.arange(len(i)), i], tn[f][i])
        note("scarf-chest", near)
        if layer[0] in ("sit", "roast"):
            b = clips.BENCH
            for part, sel in (("legs-bench", rg.legs), ("clothes-bench", rg.hem)):
                q = g.skin(v.S, sel)
                dy, dz = q[..., 1] - b["y"], q[..., 2] - b["z"]
                note(part, np.where(dz < 0, np.minimum(-dz, b["r"] - np.hypot(dy, dz)), -1))
        if layer[0] == "release":                                  # the lantern in the hands against the head
            held = (t >= clips.LANTERN_HOLD) & (t <= clips.LANTERN_FREE + clips.LET_GO)
            rim = clips.lantern_path(t)[:, None]
            gap = np.hypot(head[..., 0], head[..., 1] - clips.LANTERN_Y) - clips.LANTERN_RADIUS
            note("lantern-head", np.where(held[:, None] & (head[..., 2] > rim) & (head[..., 2] < rim + clips.LANTERN_HEIGHT), -gap, -1))
        for k, (x, at, part) in worst.items():
            row[k] = [r4(max(x, 0)), r4(at)] + ([part] if part else [])
            ok = ok and x <= 0.01
        out[label] = row
    top = {}
    for label, row in out.items():
        for k, (x, *_) in row.items():
            if x >= top.get(k, (-1, ""))[0]:
                top[k] = (x, label)
    return {"clips": out, "worst": top, "ok": bool(ok)}


def check_events(g, char):
    """Release of the snowball: speed and direction of the hand."""
    out, ok = {}, True
    if "throw" in g.anims:
        v = View(g, char, times_of("throw"), "throw")
        p = v.palm("r")
        sp = np.gradient(p, v.t, axis=0)
        sm = np.stack([np.convolve(sp[:, k], np.ones(5) / 5, "same") for k in range(3)], 1)
        speed = np.linalg.norm(sm, axis=1)
        i, k = int(np.argmax(speed)), int(round(clips.THROW_RELEASE * RATE))
        out["throw"] = {"fastest-at": r4(v.t[i]), "speed": r4(speed[i]), "speed-at-release": r4(speed[k]),
                        "velocity-at-release": [r4(x) for x in sm[k]], "hand-at-release": [r4(x) for x in p[k]]}
        ok = abs(v.t[i] - clips.THROW_RELEASE) <= 0.034 and sm[k][1] < 0 and sm[k][2] > 0
    return {"clips": out, "ok": bool(ok)}


def run_checks(gs):
    rep = {}
    for char, g in gs.items():
        rep[char] = {"names": check_names(g), "floor": check_floor(g, char), "slip": check_slip(g, char),
                     "seam": check_seam(g, char), "joints": check_joints(g, char), "overlap": check_overlap(g, char),
                     "events": check_events(g, char)}
    rep["targets"] = check_targets(gs)
    rep["ok"] = all(x["ok"] for c in gs for x in rep[c].values()) and rep["targets"]["ok"]
    return rep


# ---------------------------------------------------------------- pictures

CELL, ROW = 1.0, 1.72
WIDE = {"roll": 1.55, "roast": 1.45, "release": 1.15}
VIEWS = {"front": 0.0, "quarter": 35.0, "side": 90.0, "back": 180.0, "back-quarter": 215.0}


class Stage:
    """Puts posed copies of the meshes side by side and renders them in one orthographic image."""

    def __init__(self, paths):
        import bpy
        self.bpy = bpy
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.src = {}
        for char, path in paths.items():
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=path)
            new = [o for o in bpy.data.objects if o not in before]
            self.src[char] = [o.data for o in new if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)]
            for o in new:
                bpy.data.objects.remove(o)
        for a in list(bpy.data.actions):
            bpy.data.actions.remove(a)
        self.items = []
        sc = bpy.context.scene
        sc.render.engine = "BLENDER_WORKBENCH"
        sh = sc.display.shading
        sh.light, sh.color_type = "STUDIO", "TEXTURE" if any(m.node_tree and any(n.type == "TEX_IMAGE" for n in m.node_tree.nodes) for m in bpy.data.materials) else "MATERIAL"
        sh.show_cavity, sh.cavity_type = True, "WORLD"
        sh.show_shadows, sh.shadow_intensity = False, 0.3
        sc.display.render_aa = "8"
        sc.view_settings.view_transform = "Standard"
        sc.world = bpy.data.worlds.new("sheet")
        sc.world.color = (0.30, 0.34, 0.42)
        sh.background_type = "WORLD"
        self.mats = {}

    def mat(self, color):
        if color not in self.mats:
            m = self.bpy.data.materials.new("aid")
            m.diffuse_color = color + (1,)
            self.mats[color] = m
        return self.mats[color]

    def clear(self):
        for o in self.items:
            me = o.data
            self.bpy.data.objects.remove(o)
            if me and me.users == 0:
                (self.bpy.data.meshes if hasattr(me, "polygons") else self.bpy.data.cameras).remove(me)
        self.items = []

    def link(self, data, name="item"):
        o = self.bpy.data.objects.new(name, data)
        self.bpy.context.scene.collection.objects.link(o)
        self.items.append(o)
        return o

    @staticmethod
    def place(p, yaw, at):
        return np.asarray(p) @ motion.rz(yaw).T + np.asarray(at)

    def doll(self, char, verts, yaw, at):
        """verts: posed vertices of the GLB in Blender axes, in GLB order."""
        i = 0
        p = self.place(verts, yaw, at)
        for me in self.src[char]:
            c = me.copy()
            n = len(c.vertices)
            c.vertices.foreach_set("co", p[i:i + n].astype(np.float32).ravel())
            if c.shape_keys:
                o = self.link(c)
                o.shape_key_clear()
            else:
                self.link(c)
            c.attributes.remove(c.attributes["custom_normal"]) if "custom_normal" in c.attributes else None
            c.update()
            i += n
        assert i == len(p), (i, len(p))

    def mesh(self, verts, faces, color):
        me = self.bpy.data.meshes.new("aid")
        me.from_pydata([tuple(map(float, v)) for v in verts], [], faces)
        me.materials.append(self.mat(color))
        me.polygons.foreach_set("use_smooth", [True] * len(faces))
        me.update()
        return self.link(me)

    def box(self, lo, hi, color):
        v = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return self.mesh(v, f, color)

    def ruler(self, x0, x1, z, y=0.9):
        self.box((x0, y, z - 0.006), (x1, y + 0.01, z), (0.95, 0.75, 0.2))
        k = 0
        x = x0
        while x < x1 + 1e-6:                                       # 5 cm ticks on the floor line
            h = 0.035 if k % 2 == 0 else 0.018
            self.box((x - 0.0015, y, z - h), (x + 0.0015, y + 0.01, z), (0.95, 0.75, 0.2))
            x += 0.05
            k += 1
        for k in range(31):                                       # 5 cm ticks upwards
            h = 0.06 if k % 10 == 0 else 0.035 if k % 2 == 0 else 0.02
            self.box((x0, y, z + 0.05 * k - 0.0015), (x0 + h, y + 0.01, z + 0.05 * k + 0.0015), (0.95, 0.75, 0.2))

    def aid(self, item, yaw, at):
        kind = item["kind"]
        color = item.get("color", (0.75, 0.80, 0.88))
        if kind == "ring":                                         # outline of a ball
            c, r, q = np.array(item["center"]), item["radius"], np.linspace(0, 2 * np.pi, 61)
            for u, w in (((0, 1, 0), (0, 0, 1)), ((1, 0, 0), (0, 0, 1)), ((1, 0, 0), (0, 1, 0))):
                p = c + r * (np.outer(np.cos(q), u) + np.outer(np.sin(q), w))
                for a, b in zip(p[:-1], p[1:]):
                    self.aid(dict(kind="rod", a=a, b=b, radius=0.004, color=color), yaw, at)
            return
        if kind == "bench":                                        # half log, flat side up
            q = np.linspace(np.pi, 2 * np.pi, 17)
            ring = np.stack([0 * q, item["y"] + item["r"] * np.cos(q), item["z"] + item["r"] * np.sin(q)], 1)
            n, w = len(ring), np.array([0.32, 0, 0])
            f = [(k, k + 1, n + k + 1, n + k) for k in range(n - 1)] + [(n - 1, 0, n, 2 * n - 1), tuple(range(n))[::-1], tuple(range(n, 2 * n))]
            o = self.mesh(self.place(np.concatenate([ring - w, ring + w]), yaw, at), f, color)
            o.data.polygons.foreach_set("use_smooth", [False] * len(f))
            return
        if kind == "sphere":
            c, r = np.array(item["center"]), item["radius"]
            v, f, nu, nv = [], [], 24, 12
            for i in range(nv + 1):
                t = np.pi * i / nv
                for k in range(nu):
                    a = 2 * np.pi * k / nu
                    v.append(c + r * np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)]))
            f = [(i * nu + k, (i + 1) * nu + k, (i + 1) * nu + (k + 1) % nu, i * nu + (k + 1) % nu) for i in range(nv) for k in range(nu)]
        else:                                                      # rod: a, b, radius (and radius at b)
            a, b = np.array(item["a"], float), np.array(item["b"], float)
            ax = motion.unit(b - a)
            e = motion.unit(np.cross(ax, [0.3, 0.9, 0.2]))
            g = np.cross(ax, e)
            nu = 20
            q = np.linspace(0, 2 * np.pi, nu, endpoint=False)
            ring = np.outer(np.cos(q), e) + np.outer(np.sin(q), g)
            v = np.concatenate([a + ring * item["radius"], b + ring * item.get("radius-b", item["radius"])])
            f = [(k, (k + 1) % nu, nu + (k + 1) % nu, nu + k) for k in range(nu)] + ([tuple(range(nu))[::-1], tuple(range(nu, 2 * nu))] if item.get("cap", True) else [])
        self.mesh(self.place(v, yaw, at), f, color)

    def shoot(self, path, x0, x1, z0, z1, ppm):
        bpy = self.bpy
        sc = bpy.context.scene
        cam = bpy.data.cameras.new("sheet")
        cam.type, cam.clip_end = "ORTHO", 50
        w, h = x1 - x0, z1 - z0
        cam.ortho_scale = max(w, h)
        o = self.link(cam)
        o.location, o.rotation_euler = ((x0 + x1) / 2, -10, (z0 + z1) / 2), (np.pi / 2, 0, 0)
        sc.camera = o
        sc.render.resolution_x, sc.render.resolution_y = int(w * ppm), int(h * ppm)
        sc.render.resolution_percentage = 100
        sc.render.image_settings.file_format = "PNG"
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)


def sheet(stage, gs, name, path, rows, count=8, ppm=250, span=None, layers=None):
    """rows: list of (char, view). Frames are evenly spaced over the clip."""
    T, loop = clips.CLIPS[name]
    t0, t1 = span or (0, T)
    if name.startswith("hold-"):
        times, layers = np.zeros(1), ("idle", name)
    else:
        times = t0 + (t1 - t0) * np.arange(count) / (count if loop and not span else count - 1)
    stage.clear()
    n = len(times)
    cell = WIDE.get(name, CELL)
    ppm = ppm * CELL / cell
    for r, (char, view) in enumerate(rows):
        g = gs[char]
        v = View(g, char, times, *(layers or (name,)))
        verts = g.skin(v.S)
        z = -r * ROW
        for i in range(n):
            at = (i * cell, 0, z)
            stage.doll(char, verts[i], VIEWS[view], at)
            for item in clips.props(char, name, float(times[i]), v, i):
                stage.aid(item, VIEWS[view], at)
        stage.ruler(-CELL / 2, (n - 0.5) * cell, z)
    stage.shoot(path, -CELL / 2, (n - 0.5) * cell, -(len(rows) - 1) * ROW - 0.08, ROW - 0.06, ppm)


def pair_heart(stage, gs, path):
    stage.clear()
    T = clips.CLIPS["heart-left"][0]
    combos = [("a", "b"), ("b", "a")]
    for k, (left, right) in enumerate(combos):
        for char, clip, x, t in ((left, "heart-left", -0.35, 0.0), (right, "heart-right", 0.35, 0.4 * T)):
            g = gs[char]
            v = View(g, char, [t], clip)
            stage.doll(char, g.skin(v.S)[0], 0, (k * 1.9 + x, 0, 0))
    stage.ruler(-0.95, 2.85, 0)
    stage.shoot(path, -0.95, 2.85, -0.08, 1.66, 420)


def pair_hold(stage, gs, path):
    stage.clear()
    combos = [("a", "b"), ("b", "a")]
    times = [0.0, 0.125, 0.25, 0.375]
    for k, (left, right) in enumerate(combos):
        for row, yaw in ((0, 0.0), (1, 180.0)):
            for i, t in enumerate(times):
                # `left` stands at -X of the pair, so its inner arm is the left one
                for char, clip, x in ((left, "hold-left", -0.36), (right, "hold-right", 0.36)):
                    g = gs[char]
                    v = View(g, char, [t], "walk", clip)
                    verts = g.skin(v.S)[0] + [x, 0, 0]
                    stage.doll(char, verts, yaw, ((k * 4 + i) * 1.6, 0, -row * ROW))
    for row in (0, 1):
        stage.ruler(-0.8, 7 * 1.6 + 0.8, -row * ROW)
    stage.shoot(path, -0.8, 7 * 1.6 + 0.8, -ROW - 0.08, ROW - 0.06, 200)


def draw(paths, gs, out, names, pairs, count, ppm, only_char=None):
    stage = Stage(paths)
    for name in names:
        chars = [c for c in gs if only_char in (None, c)]
        views = ["quarter", "side"] + (["back"] if name in ("walk", "run") else [])
        sheet(stage, gs, name, os.path.join(out, "sheet-%s.png" % name), [(c, w) for c in chars for w in views], count, ppm)
        print("SHEET", name)
    if pairs and len(gs) == 2:
        pair_heart(stage, gs, os.path.join(out, "pair-heart.png"))
        pair_hold(stage, gs, os.path.join(out, "pair-hold.png"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a")
    p.add_argument("--b")
    p.add_argument("--out", required=True)
    p.add_argument("--root", default=os.getcwd())
    p.add_argument("--no-check", action="store_true")
    p.add_argument("--sheets", nargs="*")
    p.add_argument("--pairs", action="store_true")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--ppm", type=int, default=250)
    p.add_argument("--char")
    p.add_argument("--report", default="motion-check.json")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    out = os.path.join(os.path.abspath(a.root), a.out)
    os.makedirs(out, exist_ok=True)
    paths = {c: os.path.join(os.path.abspath(a.root), q) for c, q in (("a", a.a), ("b", a.b)) if q}
    gs = {c: Glb(q) for c, q in paths.items()}
    if not a.no_check:
        rep = run_checks(gs)
        with open(os.path.join(out, a.report), "w") as f:
            json.dump(rep, f, indent=1, sort_keys=True)
        for c in gs:
            print("CHECK", c, {k: v["ok"] for k, v in rep[c].items()})
        print("CHECK targets", rep["targets"]["ok"], "all", rep["ok"])
    if a.sheets is not None or a.pairs:
        names = [] if a.sheets is None else (a.sheets or list(clips.CLIPS))
        draw(paths, gs, out, [n for n in names if all(n in g.anims for g in gs.values())],
             a.pairs or a.sheets == [], a.frames, a.ppm, a.char)


if __name__ == "__main__":
    main()
