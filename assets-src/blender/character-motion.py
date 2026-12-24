"""Pose maths for the characters: curves, FK, IK, foot contact and follow-through.

Pure numpy, no bpy. character-clips.py writes channels into a Pose, Body.solve turns them into
bone transforms at 240 Hz, follow_through adds scarf, hem, hair and pompom, and
sample_keys reduces the result to 30 fps keys.

All rotations are kept in armature axes (Blender: X left, -Y forward, Z up). D is the rotation of a
bone away from the bind pose in armature space, L is the same relative to the parent bone.
Angles are degrees: pitch + leans forward, yaw + turns left, roll + leans to the left.
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
rig = importlib.import_module("character-rig")

FPS = 30
SUB = 8
RATE = FPS * SUB
SIDES = ("l", "r")
SIGN = {"l": 1.0, "r": -1.0}


# ---------------------------------------------------------------- vectors and rotations

def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def mv(m, v):
    return np.einsum("...ij,...j->...i", m, v)


def tr(m):
    return np.swapaxes(m, -1, -2)


def axis_angle(axis, deg):
    """Rotation matrices about `axis` ((3,) or (F,3)) by `deg` (scalar or (F,))."""
    a = unit(axis)
    t = np.radians(np.asarray(deg, float))
    a, _ = np.broadcast_arrays(a, np.zeros(t.shape + (3,)) if a.ndim == 1 else a)
    t = np.broadcast_to(t, a.shape[:-1])
    x, y, z = a[..., 0], a[..., 1], a[..., 2]
    c, s = np.cos(t), np.sin(t)
    k = 1 - c
    return np.stack([
        np.stack([c + x * x * k, x * y * k - z * s, x * z * k + y * s], -1),
        np.stack([y * x * k + z * s, c + y * y * k, y * z * k - x * s], -1),
        np.stack([z * x * k - y * s, z * y * k + x * s, c + z * z * k], -1)], -2)


def rx(d):
    return axis_angle((1, 0, 0), d)


def ry(d):
    return axis_angle((0, 1, 0), d)


def rz(d):
    return axis_angle((0, 0, 1), d)


def euler(pyr):
    """(pitch, yaw, roll) -> matrix, yaw outermost."""
    e = np.asarray(pyr, float)
    return rz(e[..., 1]) @ ry(e[..., 2]) @ rx(e[..., 0])


def frame(x, n):
    """Orthonormal frame with columns x, n (made perpendicular), x cross n."""
    x = unit(x)
    n = np.asarray(n, float)
    n = unit(n - np.sum(n * x, -1, keepdims=True) * x)
    return np.stack([x, n, np.cross(x, n)], -1)


def between(a, b):
    """Shortest rotation from direction a to direction b."""
    a, b = np.broadcast_arrays(unit(a), unit(b))
    v = np.cross(a, b)
    c = np.sum(a * b, -1)
    k = 1.0 / np.maximum(1.0 + c, 1e-6)
    z = np.zeros_like(c)
    vx = np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1),
                   np.stack([v[..., 2], z, -v[..., 0]], -1),
                   np.stack([-v[..., 1], v[..., 0], z], -1)], -2)
    return np.eye(3) + vx + (vx @ vx) * k[..., None, None]


def to_quat(m):
    """Matrices -> quaternions (w, x, y, z)."""
    m = np.asarray(m)
    t = np.stack([1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2],
                  1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
                  1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
                  1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]], -1)
    a = m[..., 2, 1] - m[..., 1, 2]
    b = m[..., 0, 2] - m[..., 2, 0]
    c = m[..., 1, 0] - m[..., 0, 1]
    d = m[..., 0, 1] + m[..., 1, 0]
    e = m[..., 0, 2] + m[..., 2, 0]
    f = m[..., 1, 2] + m[..., 2, 1]
    cand = np.stack([np.stack([t[..., 0], a, b, c], -1), np.stack([a, t[..., 1], d, e], -1),
                     np.stack([b, d, t[..., 2], f], -1), np.stack([c, e, f, t[..., 3]], -1)], -2)
    i = np.argmax(t, -1)
    return unit(np.take_along_axis(cand, i[..., None, None], -2)[..., 0, :])


def from_quat(q):
    q = unit(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def slerp(a, b, w):
    """Between rotation matrices, w = 0 gives a, w = 1 gives b."""
    qa, qb = to_quat(a), to_quat(b)
    qa, qb = np.broadcast_arrays(qa, qb)
    w = np.broadcast_to(np.asarray(w, float), qa.shape[:-1])[..., None]
    d = np.sum(qa * qb, -1, keepdims=True)
    qb = np.where(d < 0, -qb, qb)
    th = np.arccos(np.clip(np.abs(d), 0, 1))
    s = np.sin(th)
    small = s < 1e-5
    s = np.where(small, 1, s)
    return from_quat(np.where(small, 1 - w, np.sin((1 - w) * th) / s) * qa
                     + np.where(small, w, np.sin(w * th) / s) * qb)


# ---------------------------------------------------------------- curves

def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def curve(t, keys, loop=None):
    """Cubic curve through (time, value[, slope]) keys without overshoot.

    Tangents are automatic (flat at extremes) unless a slope is given. With `loop` = period the
    curve is periodic. Values may be scalars or tuples.
    """
    t = np.asarray(t, float)
    ks = sorted(keys, key=lambda k: k[0])
    x = np.array([k[0] for k in ks], float)
    y = np.array([np.asarray(k[1], float) for k in ks])
    flat = y.ndim == 1
    if flat:
        y = y[:, None]
    slope = [np.asarray(k[2], float) if len(k) > 2 else None for k in ks]
    if loop:
        t = np.mod(t - x[0], loop) + x[0]
        n = len(x)
        x = np.concatenate([x - loop, x, x + loop])
        y = np.concatenate([y, y, y])
        slope = slope * 3
    if len(x) == 1:
        out = np.broadcast_to(y[0], t.shape + y[0].shape).copy()
        return out[..., 0] if flat else out
    h = np.diff(x)
    d = np.diff(y, axis=0) / h[:, None]
    m = np.zeros_like(y)
    for i in range(1, len(x) - 1):
        w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
        ok = d[i - 1] * d[i] > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            v = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
        m[i] = np.where(ok, v, 0)
    for i, s in enumerate(slope):
        if s is not None:
            m[i] = s
    i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(h) - 1)
    u = np.clip((t - x[i]) / h[i], 0, 1)[..., None]
    hh = h[i][..., None]
    out = ((1 + 2 * u) * (1 - u) ** 2 * y[i] + u * (1 - u) ** 2 * hh * m[i]
           + u * u * (3 - 2 * u) * y[i + 1] + u * u * (u - 1) * hh * m[i + 1])
    return out[..., 0] if flat else out


def smooth(x, seconds, loop):
    """Gaussian filter over time (first axis). Periodic for loops, clamped ends otherwise."""
    if seconds <= 0 or len(x) < 3:
        return x
    s = seconds * RATE
    r = int(np.ceil(3 * s))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    idx = np.arange(len(x))[:, None] + np.arange(-r, r + 1)[None]
    idx = np.mod(idx, len(x)) if loop else np.clip(idx, 0, len(x) - 1)
    return np.tensordot(np.moveaxis(np.asarray(x)[idx], 1, -1), k, axes=([-1], [0]))


# ---------------------------------------------------------------- body

class Pose:
    """Channels over time. Missing channels are zero. Times are seconds at RATE Hz."""

    def __init__(self, seconds, loop):
        self.seconds, self.loop = seconds, loop
        n = int(round(seconds * RATE))
        self.t = np.arange(n if loop else n + 1) / RATE
        self.n = len(self.t)
        self.c = {}

    def set(self, name, value):
        self.c[name] = np.asarray(value, float)

    def add(self, name, value):
        self.c[name] = self.c[name] + value if name in self.c else np.asarray(value, float)

    def get(self, name, size=None):
        v = self.c.get(name, 0.0)
        shape = (self.n,) if size is None else (self.n, size)
        return np.broadcast_to(np.asarray(v, float), shape)

    def key(self, name, keys, add=False):
        v = curve(self.t, keys, self.seconds if self.loop else None)
        (self.add if add else self.set)(name, v)


class Body:
    """Bind pose data of one character and the solver."""

    def __init__(self, char):
        self.char = char
        self.scale = rig.BODY_SCALE[char]
        self.head = {k: np.array(v) for k, v in rig.joints(char).items()}
        self.tail = {k: np.array(v) for k, v in rig.tails(char).items()}
        self.dims = rig.dims(char)
        self.palm = {s: {k: (np.array(v) if k != "bone" else v) for k, v in p.items()}
                     for s, p in rig.palms(char).items()}
        self.sole = {s: [(n, b, np.array(p)) for n, (b, p) in rig.contacts(char).items() if n.endswith("-" + s)]
                     for s in SIDES}
        self.hinge = {}
        for s in SIDES:
            for chain in (("upper-leg", "lower-leg", "foot"), ("upper-arm", "lower-arm", "hand")):
                a, b, c = (self.head[x + "-" + s] for x in chain)
                n = unit(np.cross(b - a, c - b))
                self.hinge[chain[0] + "-" + s] = n
                u, w = unit(b - a), unit(c - b)
                self.hinge[chain[0] + "-rest-" + s] = np.degrees(np.arccos(np.clip(u @ w, -1, 1)))

    # -------- feet

    def foot_offsets(self, side, pitch, toe):
        """Sole points relative to the ankle for a foot pitched by `pitch` with toes bent by `toe`."""
        ankle, joint = self.head["foot-" + side], self.head["toe-" + side]
        rf, rt = rx(pitch), rx(np.asarray(pitch) + toe)
        out = []
        for name, bone, p in self.sole[side]:
            if bone.startswith("foot"):
                out.append(mv(rf, p - ankle))
            else:
                out.append(mv(rf, joint - ankle) + mv(rt, p - joint))
        return np.stack(out, 0)

    def ankle_height(self, side, pitch, toe, clearance=0.0):
        """Ankle height that keeps the lowest sole point at `clearance`."""
        return clearance - np.min(self.foot_offsets(side, pitch, toe)[..., 2], axis=0)

    TOE_BEND = 42.0

    def roll_foot(self, side, pitch):
        """Ankle offset (y, z) from the flat position and toe bend for a foot rolling on the floor.

        Negative pitch pivots on the heel, positive pitch on the ball, then on the toe tip.
        """
        pitch = np.asarray(pitch, float)
        ankle, joint = self.head["foot-" + side], self.head["toe-" + side]
        pts = {n[:-2]: p for n, _, p in self.sole[side]}
        flat = np.array([0.0, ankle[1], ankle[2]])
        heel = pts["heel"] * [0, 1, 1]
        back = heel + mv(rx(np.minimum(pitch, 0)), flat - heel)
        bend = np.clip(pitch, 0, self.TOE_BEND)
        extra = np.maximum(pitch - self.TOE_BEND, 0)
        tip, jnt = pts["toe"] * [0, 1, 1], joint * [0, 1, 1]
        j = tip + mv(rx(extra), jnt - tip)
        front = j + mv(rx(np.maximum(pitch, 0)), flat - jnt)
        pos = np.where((pitch < 0)[..., None], back, front)
        return (pos - flat)[..., 1:], -bend

    # -------- limbs

    @staticmethod
    def share_stretch(stretch, segment):
        """The sleeve hides a longer upper arm, a longer forearm would pull the mitten out of the cuff."""
        return 1 + (stretch - 1) * (1.65, 0.35)[segment]

    def two_bone(self, chain, side, origin, target, pole, stretch=None):
        """Rotations of the upper and lower segment. `pole` is where the middle joint points."""
        n1, n2, n3 = (x + "-" + side for x in chain)
        a, b, c = self.head[n1], self.head[n2], self.head[n3]
        l1, l2 = np.linalg.norm(b - a), np.linalg.norm(c - b)
        if stretch is not None:
            l1, l2 = l1 * self.share_stretch(stretch, 0), l2 * self.share_stretch(stretch, 1)
        full = l1 + l2
        v = target - origin
        d = np.linalg.norm(v, axis=-1)
        soft, limit = 0.990 * full, 0.9988 * full
        over = np.maximum(d - soft, 0)
        reach = np.where(d > soft, soft + (limit - soft) * (1 - np.exp(-over / (limit - soft))), d)
        reach = np.maximum(reach, np.abs(l1 - l2) + 0.02)
        u = unit(v)
        cosa = np.clip((l1 ** 2 + reach ** 2 - l2 ** 2) / (2 * l1 * reach), -1, 1)
        p = unit(pole - np.sum(pole * u, -1, keepdims=True) * u)
        mid = origin + u * (l1 * cosa)[..., None] + p * (l1 * np.sqrt(1 - cosa ** 2))[..., None]
        end = origin + u * reach[..., None]
        s1, s2 = unit(mid - origin), unit(end - mid)
        n = unit(np.cross(s1, s2))
        hinge = self.hinge[chain[0] + "-" + side]
        up = frame(s1, n) @ frame(b - a, hinge).T
        low = frame(s2, n) @ frame(c - b, hinge).T
        return up, low, end, d / full

    def arm_fk(self, side, abduct, flex, twist, elbow):
        """Shoulder and elbow rotation relative to the chest. Elbow 0 is a straight arm."""
        s = SIGN[side]
        a, b = self.head["upper-arm-" + side], self.head["lower-arm-" + side]
        up = rx(-np.asarray(flex)) @ ry(s * (45 - np.asarray(abduct))) @ axis_angle(b - a, s * np.asarray(twist))
        low = axis_angle(self.hinge["upper-arm-" + side], np.asarray(elbow) - self.hinge["upper-arm-rest-" + side])
        return up, low

    def wrist(self, side, flex, deviate, twist):
        """Hand relative to the forearm. flex + towards the palm, deviate + towards the thumb."""
        p = self.palm[side]
        f = unit(p["tip"] - self.head["hand-" + side])
        n = unit(p["normal"] - (p["normal"] @ f) * f)
        th = unit(p["thumb"] - (p["thumb"] @ f) * f)
        s = SIGN[side]
        return axis_angle(f, s * np.asarray(twist)) @ axis_angle(np.cross(f, th), deviate) @ axis_angle(np.cross(f, n), flex)

    def hand_world(self, side, finger, normal):
        """Hand rotation from the finger direction and the palm normal."""
        p = self.palm[side]
        f = p["tip"] - self.head["hand-" + side]
        return frame(finger, normal) @ frame(f, p["normal"]).T

    # -------- everything

    def solve(self, pose):
        """Channels -> (L rotations, bone offsets, D rotations, positions)."""
        H, n = self.head, pose.n
        g = pose.get
        D, P, off = {}, {}, {}
        eye = np.broadcast_to(np.eye(3), (n, 3, 3))
        D["root"], P["root"] = eye, np.zeros((n, 3))
        off["hips"] = g("hips-pos", 3)
        D["hips"] = euler(g("hips", 3))
        P["hips"] = H["hips"] + off["hips"]

        def place(name, parent, offset=0.0):
            P[name] = P[parent] + mv(D[parent], H[name] - H[parent] + offset)

        for name, parent in (("spine", "hips"), ("chest", "spine")):
            place(name, parent)
            D[name] = D[parent] @ euler(g(name, 3))
        place("neck", "chest")
        look = euler(g("look", 3))                     # head orientation in armature space
        share = slerp(eye, tr(D["chest"]) @ look, pose.c.get("neck-share", 0.45))
        D["neck"] = D["chest"] @ share @ euler(g("neck", 3))
        place("head", "neck")
        D["head"] = look

        self.report = {}
        for s in SIDES:
            u, l, f, o = "upper-leg-" + s, "lower-leg-" + s, "foot-" + s, "toe-" + s
            place(u, "hips")
            ankle = H[f] + g("foot-%s-pos" % s, 3)
            D[f] = euler(g("foot-" + s, 3))
            fwd = mv(slerp(D["hips"], D[f], 0.5), np.array([0, -1.0, 0]))
            pole = fwd + mv(D["hips"], np.array([SIGN[s], 0, 0])) * g("knee-out-" + s)[:, None]
            D[u], D[l], P[f], ratio = self.two_bone(("upper-leg", "lower-leg", "foot"), s, P[u], ankle, pole)
            self.report["leg-" + s] = ratio
            P[l] = P[u] + mv(D[u], H[l] - H[u])
            place(o, f)
            D[o] = D[f] @ rx(g("toe-" + s))

        for s in SIDES:
            c, u, l, h = "shoulder-" + s, "upper-arm-" + s, "lower-arm-" + s, "hand-" + s
            sg = SIGN[s]
            place(c, "chest")
            D[c] = D["chest"] @ rz(-sg * g("shrug-fwd-" + s)) @ ry(-sg * g("shrug-up-" + s))
            place(u, c)
            a = g("arm-" + s, 4)
            fu, fl = self.arm_fk(s, a[:, 0], a[:, 1], a[:, 2], a[:, 3])
            hang = pose.c.get("arm-hang", 0.0)
            base = slerp(D["chest"], rz(g("chest-yaw-ref")), hang)
            fk_u = base @ fu
            fk_l = fk_u @ fl
            w3 = g("wrist-" + s, 3)
            fk_h = fk_l @ self.wrist(s, w3[:, 0], w3[:, 1], w3[:, 2])
            w = g("ik-" + s)
            stretch = 1.0 + g("stretch-" + s)
            if np.any(w > 0):
                grip = self.palm[s][pose.c.get("grip-" + s, "surface")]
                rel = grip - H[h]
                target = g("palm-" + s, 3)
                pole = g("elbow-" + s, 3)
                hw3 = g("ik-wrist-" + s, 3)
                local = self.wrist(s, hw3[:, 0], hw3[:, 1], hw3[:, 2])
                free = g("ik-free-" + s)
                world = None
                if "finger-" + s in pose.c:
                    world = self.hand_world(s, g("finger-" + s, 3), g("normal-" + s, 3))
                dh = world if world is not None else fk_h
                for _ in range(12 if world is None or np.any(free > 0) else 1):
                    ik_u, ik_l, _, ratio = self.two_bone(("upper-arm", "lower-arm", "hand"), s, P[u],
                                                         target - mv(dh, rel), pole, stretch)
                    dh = ik_l @ local if world is None else slerp(world, ik_l @ local, free)
                self.report["arm-" + s] = np.where(w > 0.99, ratio, 0)
                # share the hand twist with the forearm so the sleeve does not wring at the wrist
                axis = unit(H[h] - H[l])
                q = to_quat(tr(ik_l) @ dh)
                tw = np.degrees(2 * np.arctan2(q[:, 1:] @ axis, q[:, 0]))
                tw = (tw + 180) % 360 - 180
                ik_l2 = ik_l @ axis_angle(axis, np.clip(tw, -150, 150) * pose.c.get("twist-share", 0.5))
                dc = tr(D[c])
                Lu = slerp(dc @ fk_u, dc @ ik_u, w)
                Ll = slerp(tr(fk_u) @ fk_l, tr(ik_u) @ ik_l2, w)
                Lh = slerp(tr(fk_l) @ fk_h, tr(ik_l2) @ dh, w)
                D[u] = D[c] @ Lu
                D[l] = D[u] @ Ll
                D[h] = D[l] @ Lh
            else:
                D[u], D[l], D[h] = fk_u, fk_l, fk_h
            if np.any(stretch != 1.0):
                off[l] = (H[l] - H[u]) * (self.share_stretch(stretch, 0) - 1)[:, None]
            place(l, u, off.get(l, 0.0))
            if np.any(stretch != 1.0):
                off[h] = (H[h] - H[l]) * (self.share_stretch(stretch, 1) - 1)[:, None]
            place(h, l, off.get(h, 0.0))
        for name in rig.BONES:
            if name not in D:
                D[name] = D[rig.PARENT[name]]
                place(name, rig.PARENT[name])
        return D, P, off

    def settle_feet(self, pose, rounds=4):
        """Lifts the feet where the straight line between two 30 fps keys would push a sole into the floor."""
        n = pose.n
        frames = int(round(pose.seconds * FPS))
        idx = np.arange(frames + 1) * SUB
        idx = idx % n if pose.loop else np.minimum(idx, n - 1)
        u = np.arange(1, 8) / 8.0
        for _ in range(rounds):
            D, P, off = self.solve(pose)
            L = local_rotations({k: D[k] for k in rig.BONES if k in D})
            hips = P["hips"][idx]
            again = False
            for s in SIDES:
                chain = ["upper-leg-" + s, "lower-leg-" + s, "foot-" + s, "toe-" + s]
                need = np.zeros(frames)
                low = np.full((frames, len(u)), 9.0)
                for k, w in enumerate(u):
                    Dk = slerp(D["hips"][idx[:-1]], D["hips"][idx[1:]], w)
                    Pk = hips[:-1] * (1 - w) + hips[1:] * w
                    par, dd, pp = "hips", {}, {}
                    for b in chain:
                        pp[b] = Pk + mv(Dk, self.head[b] - self.head[par])
                        Dk = Dk @ slerp(L[b][idx[:-1]], L[b][idx[1:]], w)
                        dd[b], Pk, par = Dk, pp[b], b
                    for name, bone, p in self.sole[s]:
                        low[:, k] = np.minimum(low[:, k], (pp[bone] + mv(dd[bone], p - self.head[bone]))[:, 2])
                need = np.maximum(0.0003 - low.min(1), 0)
                if need.max() < 0.0008:
                    continue
                again = True
                lift = np.zeros(frames + 1)
                lift[:-1] = need
                lift[1:] = np.maximum(lift[1:], need)
                if pose.loop:
                    lift[0] = lift[-1] = max(lift[0], lift[-1])
                else:
                    lift[0] = lift[-1] = 0
                add = np.interp(pose.t, np.arange(frames + 1) / FPS, lift)
                ch = np.array(pose.get("foot-%s-pos" % s, 3))
                ch[:, 2] += add
                pose.set("foot-%s-pos" % s, ch)
            if not again:
                break

    def reposition(self, D, P, off, names):
        H = self.head
        for name in names:
            par = rig.PARENT[name]
            P[name] = P[par] + mv(D[par], H[name] - H[par] + off.get(name, 0.0))

    def palm_at(self, D, P, side, key="surface"):
        h = "hand-" + side
        return P[h] + mv(D[h], self.palm[side][key] - self.head[h])

    def point_at(self, D, P, bone, point):
        return P[bone] + mv(D[bone], np.asarray(point) - self.head[bone])

    def leg_radius(self):
        return self.dims["leg"]["r"]

    # -------- torso as an elliptic cone, used as a collider

    def torso_radii(self, z):
        c, h = self.dims["torso-chest"], self.dims["torso-hem"]
        u = np.clip((c["z"] - z) / (c["z"] - h["z-side"]), -0.15, 1.1)
        return c["rx"] + (h["rx"] - c["rx"]) * u, c["ry"] + (h["ry"] - c["ry"]) * u

    @staticmethod
    def radial(x, y):
        """1 on the outline of the torso. The knitwear is fuller at the corners than an ellipse."""
        return (np.abs(x) ** 3 + np.abs(y) ** 3) ** (1 / 3)

    def push_out(self, p, D, P, margin):
        """Moves points out of the torso surface plus margin. The torso bends between hips and chest."""
        out, weight = [], None
        for bone in ("chest", "hips"):
            q = mv(D[bone].T, p - P[bone]) + self.head[bone]
            if weight is None:
                lo, hi = self.head["hips"][2], self.head["chest"][2]
                weight = np.clip((q[..., 2] - lo) / (hi - lo), 0, 1)[..., None]
            a, b = self.torso_radii(q[..., 2])
            a, b = a + margin, b + margin
            k = self.radial(q[..., 0] / a, q[..., 1] / b)
            s = np.where(k < 1, 1 / np.maximum(k, 1e-3), 1.0)
            q = np.stack([q[..., 0] * s, q[..., 1] * s, q[..., 2]], -1)
            out.append(P[bone] + mv(D[bone], q - self.head[bone]))
        return out[0] * weight + out[1] * (1 - weight)


# ---------------------------------------------------------------- hem against thighs and seat

HEM = {"hem-front": np.array([0, -1.0, 0]), "hem-side": np.array([1.0, 0, 0]), "hem-back": np.array([0, 1.0, 0])}


def hem_cloth(body, name):
    """Point of the real hem edge next to a hem bone, in the bind pose."""
    kind, s = name[:-2], SIGN[name[-1]]
    d = body.dims["torso-hem"]
    x = abs(body.head[name][0])
    if kind == "hem-side":
        return np.array([s * d["rx"], body.head[name][1], d["z-side"]])
    y = d["ry"] * np.sqrt(max(0.0, 1 - (x / d["rx"]) ** 2)) + (0.01 if d["rim"] else 0.0)
    z = d["z-front"] + (d["z-side"] - d["z-front"]) * (x / d["rx"]) ** 2
    return np.array([s * x, -y if kind == "hem-front" else y, z])


def hem_angles(body, D, P, loop, seat=None):
    """Smallest outward swing of every hem bone that clears the thighs, the shins and the seat."""
    n = len(P["hips"])
    inv = tr(D["hips"])
    alpha = np.radians(np.arange(0, 131, 2.0))
    out = {}
    thick = {"a": 0.030, "b": 0.024}[body.char] + (0.006 if seat is not None else 0.0)      # cloth and half of the fur rim
    for name in (k + "-" + s for k in HEM for s in SIDES):
        kind, s = name[:-2], name[-1]
        # seated, the front hem of a needs more room, its corners sag between the front and side bones
        R = body.leg_radius() + (0.034 if seat is not None and body.char == "a" and kind == "hem-front" else thick)
        o = HEM[kind] * (SIGN[s] if kind == "hem-side" else 1)
        axis = 0 if kind == "hem-side" else 1
        sign = o[axis]
        head = body.head[name]
        cloth = hem_cloth(body, name) - head
        r = np.hypot(cloth[axis], cloth[2])
        a0 = np.arctan2(cloth[axis] * sign, -cloth[2])
        worst = np.zeros(n)
        seg = np.linspace(0.45, 1.0, 7)
        ang = alpha + a0
        pts = np.stack([np.outer(seg, np.sin(ang)) * r * sign + head[axis], head[2] - np.outer(seg, np.cos(ang)) * r], -1)
        bad = np.zeros((n, len(alpha)), bool)
        for leg in SIDES if kind != "hem-side" else (s,):
            weight = leg == s
            a = mv(inv, P["upper-leg-" + leg] - P["hips"]) + body.head["hips"]
            b = mv(inv, P["lower-leg-" + leg] - P["hips"]) + body.head["hips"]
            c = mv(inv, P["foot-" + leg] - P["hips"]) + body.head["hips"]
            hit = np.zeros((n, len(alpha)), bool)
            for q0, q1 in ((a, b), (b, b + (c - b) * 0.5)):
                q0, q1 = q0[:, [axis, 2]], q1[:, [axis, 2]]
                v = q1 - q0
                w = pts[None] - q0[:, None, None]
                u = np.clip(np.einsum("fijk,fk->fij", w, v) / np.maximum(np.sum(v * v, -1), 1e-9)[:, None, None], 0, 1)
                dist = np.linalg.norm(w - u[..., None] * v[:, None, None], axis=-1)
                hit |= np.any(dist < R, axis=1)
            last = np.where(hit.any(1), len(alpha) - np.argmax(hit[:, ::-1], 1), 0) * 2.0
            worst = np.maximum(worst, last if weight else last * 0.35)
        if seat is not None:                             # cloth lies on the bench, not in it
            for i in range(len(alpha)):
                for k in (2, 4, 6):
                    p = np.zeros(3) + head
                    p[axis], p[2] = pts[k, i, 0], pts[k, i, 1]
                    q = P["hips"] + mv(D["hips"], p - body.head["hips"])
                    dy, dz = q[:, 1] - seat["y"], q[:, 2] - seat["z"]
                    inside = (dz < 0.004 + thick + (0.022 if body.char == "b" else 0.0)) & (np.hypot(dy, np.minimum(dz, 0)) < seat["r"] + 0.015)
                    worst = np.maximum(worst, np.where(inside, (i + 1) * 2.0, 0))
        out[name] = smooth(worst, 0.022, loop)
    return out


# ---------------------------------------------------------------- follow-through

# name: (frequency Hz, damping ratio, share of gravity in the rest direction, air drag, largest swing in degrees)
SPRING = {
    "scarf-1": (3.0, 0.60, 0.55, 0.9, 30), "scarf-2": (2.6, 0.52, 0.70, 1.2, 36), "scarf-3": (2.3, 0.48, 0.80, 1.5, 42),
    "hair-back-1": (3.4, 0.66, 0.35, 0.5, 26), "hair-back-2": (2.5, 0.55, 0.60, 0.8, 32),
    "hair-l-1": (3.6, 0.68, 0.30, 0.5, 24), "hair-l-2": (2.7, 0.58, 0.50, 0.8, 30),
    "hair-r-1": (3.6, 0.68, 0.30, 0.5, 24), "hair-r-2": (2.7, 0.58, 0.50, 0.8, 30),
    "pompom": (4.6, 0.32, 0.0, 0.3, 24),
}
HEM_SPRING = {"a": (4.2, 0.55, 0.35, 0.3, 180), "b": (2.7, 0.42, 0.55, 0.6, 180)}
SOFT = tuple(n for n in rig.BONES if n in SPRING or n.startswith("hem-"))


def follow_through(body, pose, D, P, off, wind=0.0, seat=None, aside=0.0):
    """Adds the soft bones to D and P with a damped spring per bone, simulated at RATE Hz.

    aside: sideways lean of the hanging scarf towards the middle of the body, as a share of its length."""
    loop = pose.loop
    n = pose.n
    H = body.head
    dt = 1.0 / RATE
    hem_min = hem_angles(body, D, P, loop, seat)
    levels = [["scarf-1", "hair-back-1", "hair-l-1", "hair-r-1", "pompom"] + sorted(hem_min),
              ["scarf-2", "hair-back-2", "hair-l-2", "hair-r-2"], ["scarf-3"]]
    ident = np.eye(3)
    data = []
    for names in levels:
        k = [SPRING.get(x) or HEM_SPRING[body.char] for x in names]
        clear = []
        for x in names:                                 # keep part of the bind clearance to the torso
            t = body.tail[x]
            a, b = body.torso_radii(t[2])
            q = max(float(body.radial(t[0] / a, t[1] / b)), 1e-6)
            gap = (1 - 1 / q) * np.hypot(t[0], t[1])
            clear.append(max(gap * 0.8, 0.014) if not x.startswith("hem-") and x != "pompom" else -1.0)
        data.append(dict(
            names=names, par=[rig.PARENT[x] for x in names],
            rel=np.array([H[x] - H[rig.PARENT[x]] for x in names]),
            r0=np.array([body.tail[x] - H[x] for x in names]),
            w=np.array([2 * np.pi * x[0] for x in k]), z=np.array([x[1] for x in k]),
            g=np.array([x[2] for x in k])[:, None], drag=np.array([x[3] for x in k]), most=np.radians([x[4] for x in k]),
            clear=np.array(clear)))
        data[-1]["len"] = np.linalg.norm(data[-1]["r0"], axis=1)
        data[-1]["aside"] = np.array([-aside if x.startswith("scarf-") else 0.0 for x in names]) * data[-1]["len"]
    hem_names = sorted(hem_min)
    hem_at = 5
    out_dir = np.array([HEM[x[:-2]] * (SIGN[x[-1]] if x.startswith("hem-side") else 1) for x in hem_names])
    hmin = np.stack([hem_min[x] for x in hem_names], 1)
    arms = [(P["upper-arm-" + s], P["lower-arm-" + s]) for s in SIDES]
    result = {x: np.zeros((n, 3, 3)) for x in SOFT}
    cycles = max(3, int(np.ceil(4.0 / pose.seconds))) if loop else 1
    settle = 0 if loop else RATE
    state = [None] * len(levels)
    hold = {}
    arm_r = body.dims["arm"]["r"]
    for step in range(-settle, n * cycles):
        i = step % n if loop else max(step, 0)
        keep = step >= n * (cycles - 1)
        cur_d, cur_p, cur_v = {}, {}, {}
        prev = (i - 1) % n if loop else max(i - 1, 0)
        for li, lv in enumerate(data):
            if li == 0:
                Dp = np.stack([D[x][i] for x in lv["par"]])
                base = np.stack([P[x][i] for x in lv["par"]]) + mv(Dp, lv["rel"])
                Dq = np.stack([D[x][prev] for x in lv["par"]])
                bv = (base - np.stack([P[x][prev] for x in lv["par"]]) - mv(Dq, lv["rel"])) / dt
            else:
                Dp = np.stack([cur_d[x] for x in lv["par"]])
                base = np.stack([cur_p[x] for x in lv["par"]]) + mv(Dp, lv["rel"])
                bv = np.stack([cur_v[x] for x in lv["par"]])
            stiff = mv(Dp, lv["r0"])
            goal = stiff * (1 - lv["g"]) + lv["r0"] * lv["g"]
            goal[:, 0] += lv["aside"]
            goal = unit(goal) * lv["len"][:, None]
            if state[li] is None:
                state[li] = [base + goal, np.zeros_like(base)]
            x, v = state[li]
            acc = (lv["w"] ** 2)[:, None] * (base + goal - x) - (2 * lv["z"] * lv["w"])[:, None] * (v - bv)
            acc = acc - lv["drag"][:, None] * v
            acc[:, 1] += wind * lv["drag"] * 1.9
            v2 = v + acc * dt
            y = x + v2 * dt
            aim, d = unit(goal), unit(y - base)          # soft limit of the swing
            over = np.arccos(np.clip(np.sum(aim * d, 1), -1, 1))
            k = np.where(over > 1e-4, lv["most"] * np.tanh(over / lv["most"]) / np.maximum(over, 1e-4), 1.0)
            d = unit(aim * (np.sin((1 - k) * over) / np.maximum(np.sin(over), 1e-6))[:, None]
                     + d * (np.sin(k * over) / np.maximum(np.sin(over), 1e-6))[:, None])
            d = np.where((over > 1e-4)[:, None], d, aim)
            y = base + d * lv["len"][:, None]
            if li == 0:                                  # hem: swing outwards at least hem_min
                hd = mv(D["hips"][i].T, (y - base)[hem_at:])
                rest = lv["r0"][hem_at:]
                L = lv["len"][hem_at:]
                ang = np.degrees(np.arctan2(np.sum(hd * out_dir, 1), -hd[:, 2]))
                side = np.cross(out_dir, np.array([0, 0, 1.0]))
                lat = np.clip(np.sum(hd * side, 1), -0.35 * L, 0.35 * L)
                low = hmin[i]
                ang = np.where(ang < low, low, np.minimum(ang, low + 28))
                ang = np.maximum(ang, -4.0)
                a = np.radians(ang)
                m = np.sqrt(L ** 2 - lat ** 2)
                hd = out_dir * (np.sin(a) * m)[:, None] - np.array([0, 0, 1.0]) * (np.cos(a) * m)[:, None] + side * lat[:, None]
                y[hem_at:] = base[hem_at:] + mv(D["hips"][i], hd)
            use = lv["clear"] > -0.5
            Dc = {x: D[x][i] for x in ("chest", "hips")}
            Pc = {x: P[x][i] for x in ("chest", "hips")}
            for frac in (0.5, 1.0):                      # torso collision at the middle and the end
                q = base + (y - base) * frac
                m = lv["clear"] * (1.0 if frac == 1.0 else 0.8)
                qq = body.push_out(q, Dc, Pc, np.where(use, m, -0.1))
                for j, nm in enumerate(lv["names"]):     # hair against raised arms
                    if nm.startswith("hair-") and nm != "hair-back-1":
                        for a0, b0 in arms:
                            ab = b0[i] - a0[i]
                            u = np.clip((qq[j] - a0[i]) @ ab / (ab @ ab), 0, 1)
                            deep = arm_r - np.linalg.norm(qq[j] - a0[i] - u * ab)
                            # always to the front and with a delay, so the strand never flips over the arm
                            key = (nm, frac, id(a0))
                            hold[key] = hold.get(key, 0.0) + (np.clip(deep, 0, 0.024) - hold.get(key, 0.0)) * dt / 0.07
                            qq[j] = qq[j] - Dc["chest"][:, 1] * hold[key]
                y = np.where(use[:, None], y + (qq - q) / frac, y)
                scarf = np.array([nm.startswith("scarf-") for nm in lv["names"]])
                if scarf.any():                          # the inner edge of the broad scarf touches first
                    edge = base + (y - base) * frac + Dc["chest"] @ np.array([-0.045 * body.scale, 0, 0])
                    push = body.push_out(edge, Dc, Pc, np.full(len(edge), 0.016 * frac)) - edge
                    y = np.where(scarf[:, None], y + push / frac, y)
            d = unit(y - base)
            y = base + d * lv["len"][:, None]
            v3 = (y - x) / dt
            lim = np.linalg.norm(v3, axis=1, keepdims=True)
            v3 = v3 * np.minimum(1, 8.0 / np.maximum(lim, 1e-6))
            state[li] = [y, v3]
            Dn = between(stiff, d) @ Dp
            for j, nm in enumerate(lv["names"]):
                cur_d[nm], cur_p[nm], cur_v[nm] = Dn[j], base[j], v3[j]
                if keep:
                    result[nm][i] = Dn[j]
    for nm in rig.BONES:
        if nm in result:
            D[nm] = result[nm]
            body.reposition(D, P, off, [nm])
    return hem_min


# ---------------------------------------------------------------- keys

def local_rotations(D):
    out = {}
    for name in rig.BONES:
        par = rig.PARENT[name]
        out[name] = D[name] if par is None else tr(D[par]) @ D[name]
    return out


def sample_keys(pose, D, off):
    """30 fps keys: bone -> (L matrices, offset or None). Loops repeat the first frame at the end."""
    frames = int(round(pose.seconds * FPS))
    idx = np.arange(frames + 1) * SUB
    idx = idx % pose.n if pose.loop else np.minimum(idx, pose.n - 1)
    L = local_rotations(D)
    keys = {}
    for name in rig.BONES:
        if name == "root":
            continue
        o = off.get(name)
        keys[name] = [L[name][idx].copy(), None if o is None else np.array(o)[idx].copy()]
    return keys
