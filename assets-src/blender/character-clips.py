"""The 18 clips of character-a and character-b.

    clips = importlib.import_module("character-clips")
    clip = clips.build("a", "walk")
    clip["keys"]      bone -> (local rotations (F,3,3), offsets (F,3) or None), 30 fps
    clip["seconds"], clip["loop"]

Every clip is computed for the proportions of the character. Positions fixed by the contract
(hands, seat, snowball, lantern, rope) are the constants below and are the same for both.
Positions are Blender axes in metres: the character looks along -Y, its left side is +X.
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
rig = importlib.import_module("character-rig")
motion = importlib.import_module("character-motion")

Pose, Body, curve, smooth = motion.Pose, motion.Body, motion.curve, motion.smooth
smoothstep, SIDES, SIGN = motion.smoothstep, motion.SIDES, motion.SIGN

# name: (seconds, loop)
CLIPS = {
    "idle": (4.0, True), "walk": (1.0, True), "run": (0.7, True), "skate": (1.6, True), "sit": (3.0, True),
    "heart-left": (2.0, True), "heart-right": (2.0, True), "wave": (1.6, False), "throw": (0.9, False),
    "reach": (1.2, False), "pull": (1.2, False), "push": (1.0, False), "cheer": (1.6, False), "roll": (1.2, True),
    "release": (1.8, False), "roast": (3.0, True), "hold-left": (0.0, False), "hold-right": (0.0, False),
}

WALK_SPEED, RUN_SPEED, ROLL_SPEED = 1.5, 3.6, 1.0


# ---------------------------------------------------------------- contract positions

SEAT = 0.42                                     # height of the seat surface for sit and roast
# half log bench around the seat: centre line behind the origin, half depth of the flat top
BENCH = {"y": 0.03, "z": SEAT, "r": 0.215}
SIT_FORWARD = {"a": 0.050, "b": 0.055}          # pelvis in front of the origin so that the shins clear the edge
SCARF_ASIDE = {"a": 0.20, "b": 0.0}             # seated, the end of the scarf hangs between the hands
HOLD = (0.36, -0.02, 0.55)                      # palm of hold-left
BALL_CENTER, BALL_RADIUS = (0.0, -0.80, 0.50), 0.50
THROW_RELEASE = 0.42
REACH_AT, REACH = 0.60, (-0.10, -0.33, 1.03)
ROPE_Y, PULL_KEYS = -0.25, ((0.35, 1.05), (0.75, 0.70))
PUSH_KEYS = ((0.35, (0.0, -0.30, 0.95)), (0.60, (0.0, -0.40, 0.88)))
LANTERN_HOLD, LANTERN_FREE = 0.40, 1.05         # seconds
LET_GO = 0.02                                   # the hands leave the rim this much later, on the next key
LANTERN_Z = (0.62, 1.06)                        # height of the lower rim at those times
LANTERN_Y, LANTERN_RADIUS, LANTERN_HEIGHT = -0.50, 0.21, 0.75
LANTERN_GRIP = (0.135, LANTERN_Y + 0.161)       # hands on the lower rim, 50 degrees towards the character
HEART_SPACING = 0.70
HEART_TIP = (0.35, 0.0, 1.31)                 # finger tip of heart-left relative to the character
STICK_LENGTH = 0.90


def wave_(t, period, phase=0.0):
    """Cosine with its maximum at `phase` (fraction of the period)."""
    return np.cos(2 * np.pi * (t / period - phase))


# ---------------------------------------------------------------- standing

def rest_arm(char):
    # abduction, forward swing, inward turn, elbow
    return {"a": (41.0, 5.0, 62.0, 30.0), "b": (52.0, 6.0, 64.0, 36.0)}[char]


REST_WRIST = (8.0, 0.0, 4.0)
STAND_DROP = 0.0045


def stand(body, pose):
    s = body.scale
    pose.set("hips-pos", np.tile([0.0, 0.0, -STAND_DROP * s], (pose.n, 1)))
    pose.set("hips", np.zeros((pose.n, 3)))
    pose.set("spine", np.tile([1.0, 0, 0], (pose.n, 1)))
    pose.set("chest", np.tile([1.0, 0, 0], (pose.n, 1)))
    pose.set("look", np.zeros((pose.n, 3)))
    for sd in SIDES:
        g = SIGN[sd]
        pose.set("foot-" + sd, np.tile([0.0, 7.0 * g, 0.0], (pose.n, 1)))
        pose.set("foot-%s-pos" % sd, np.zeros((pose.n, 3)))
        pose.set("arm-" + sd, np.tile(rest_arm(body.char), (pose.n, 1)))
        pose.set("wrist-" + sd, np.tile(REST_WRIST, (pose.n, 1)))


def col(*parts):
    n = max(np.size(p) for p in parts)
    return np.stack([np.broadcast_to(np.asarray(p, float), (n,)) for p in parts], -1)


def clip_idle(body, pose):
    stand(body, pose)
    t, T, s = pose.t, 4.0, body.scale
    # breathing: a quicker breath in, a longer breath out, once per loop
    breath = curve(t, [(0.0, 0.0), (1.55, 1.0), (1.85, 0.97), (3.75, 0.0)], T)
    late = np.roll(breath, int(0.10 * motion.RATE))
    # weight: rests on the right leg, moves over, rests on the left leg
    sway = curve(t, [(0.0, -0.25), (0.75, -1.0), (1.35, -0.92), (2.65, 1.0), (3.2, 0.94)], T)
    sway_late = np.roll(sway, int(0.13 * motion.RATE))
    pose.add("hips-pos", col(sway * 0.019 * s, 0.003 * sway_late * s, 0.0025 * breath - 0.0035 * np.abs(sway) * s))
    pose.add("hips", col(-0.6 * breath, -2.0 * sway, -1.6 * sway))
    pose.add("spine", col(-1.0 * breath, 1.0 * sway_late, 1.6 * sway_late))
    pose.add("chest", col(-1.8 * breath, 2.4 * sway_late, 1.5 * sway_late))
    # the head looks around in small, unequal steps and tilts a little
    yaw = curve(t, [(0.0, 0.0), (0.35, 0.0), (0.95, 6.5), (1.75, 5.5), (2.45, -5.0), (3.2, -6.0), (3.85, 0.0)], T)
    nod = curve(t, [(0.0, 0.0), (0.6, 2.0), (1.0, 0.0), (1.7, -1.8), (2.4, 1.6), (3.0, -0.6), (3.7, 0.2)], T)
    tilt = curve(t, [(0.0, 0.0), (1.2, -2.4), (1.9, -1.6), (2.9, 2.8), (3.5, 1.6)], T)
    pose.add("look", col(nod, yaw, tilt))
    for sd in SIDES:
        g = SIGN[sd]
        pose.set("shrug-up-" + sd, 2.4 * breath)
        pose.add("arm-" + sd, col(1.8 * late - 1.0 * g * sway_late, 2.0 * g * sway_late, 0, 3.0 * late))
        lag = np.roll(late, int(0.12 * motion.RATE))
        pose.add("wrist-" + sd, col(3.0 * lag, 0, 0))
    pose.smoothing = 0.05


# ---------------------------------------------------------------- walk and run

def feet(body, pose, cycle, speed, duty, front, strike, push, lift, inward, toe_out, phase=0.0, heel_off=0.55, flat=0.16,
         swing_kick=8.0, land=0.4, start=0.35, match=1.0, apart=0.0):
    """Feet of a gait. Returns the phase of the left foot (0 at its heel strike).

    front: how far ahead of the standing position the foot lands, strike / push: foot angle at the first
    and last contact, lift: sole clearance as (phase of the swing, height) pairs, land: sinking speed.
    apart: how far the swinging foot moves outwards while it passes the other boot.
    """
    t = pose.t
    for sd, shift in (("l", 0.0), ("r", 0.5)):
        g = SIGN[sd]
        ph = np.mod(t / cycle + phase - shift, 1.0)
        sw = 1.0 - duty
        pk = [(0.0, -strike), (duty * flat, 0.0), (duty * heel_off, 0.0), (duty, push, push / (duty * (1 - heel_off)) * 1.1),
              (duty + sw * 0.20, push + swing_kick), (duty + sw * 0.62, 4.0), (duty + sw * 0.88, -strike - 3)]
        pitch = curve(ph, pk, 1.0)
        grid = np.arange(0, 1, 1 / 2000.0)
        gp = curve(grid, pk, 1.0)

        def ground(p, pit):
            (o, toe) = body.roll_foot(sd, pit)
            return -front + speed * cycle * p + o[..., 0], toe
        yg, toe_g = ground(grid, gp)
        on = grid <= duty
        k = int(round(duty * 2000))
        s0 = (yg[k] - yg[k - 8]) * 2000 / 8
        s1 = (yg[8] - yg[0]) * 2000 / 8 * match
        y0, y1 = yg[k], yg[0]
        u = np.clip((ph - duty) / sw, 0, 1)
        h00, h10 = (1 + 2 * u) * (1 - u) ** 2, u * (1 - u) ** 2
        h01, h11 = u * u * (3 - 2 * u), u * u * (u - 1)
        y_sw = h00 * y0 + h10 * sw * s0 + h01 * y1 + h11 * sw * s1
        y_st, toe_st = ground(ph, pitch)
        stance = ph <= duty
        y = np.where(stance, y_st, y_sw)
        toe_end = toe_g[k]
        toe_sw = toe_end * (1 - smoothstep(u / 0.45)) + 6 * np.sin(np.pi * np.clip((u - .3) / .7, 0, 1))
        toe = np.where(stance, toe_st, toe_sw)
        ck = [(0.0, 0.0, start * cycle * sw)] + [(q, h) for q, h in lift] + [(1.0, 0.0, -land * cycle * sw)]
        clear = np.where(stance, 0.0, curve(u, ck))
        z = body.ankle_height(sd, pitch, toe, np.maximum(clear, 0)) - body.head["foot-" + sd][2]
        side = -g * inward + g * apart * np.where(stance, 0.0, np.sin(np.pi * u) ** 2)
        pose.set("foot-%s-pos" % sd, col(side + 0 * y, y, z))
        pose.set("foot-" + sd, col(pitch, g * toe_out, 0))
        pose.set("toe-" + sd, toe)
        pose.marks["stance-" + sd] = stance
    return np.mod(t / cycle + phase, 1.0)


def clip_walk(body, pose):
    s, cycle, v = body.scale, 0.5, WALK_SPEED
    t = pose.t
    stand(body, pose)
    ph = feet(body, pose, cycle, v, duty=0.56, front=0.198 if body.char == "a" else 0.200, strike=22, push=50,
              lift=[(0.35, 0.032), (0.75, 0.030)], inward=(0.012 if body.char == "a" else 0.022) * s, toe_out=5, phase=0.2, start=0.8, flat=0.22,
              apart=0.012 if body.char == "a" else 0.0)
    c1 = lambda p: np.cos(2 * np.pi * (ph - p))
    c2 = lambda p: np.cos(4 * np.pi * (ph - p))
    # pelvis: low just after each heel strike, high at mid stance, over the standing foot
    bob = curve(np.mod(ph, 0.5), [(0.06, -1.0), (0.32, 1.0)], 0.5)
    pose.set("hips-pos", col(0.021 * s * c1(0.27), -0.010 * s + 0.004 * c2(0.10), (-0.0265 + 0.0100 * bob) * s))
    pose.set("hips", col(3.0 + 1.2 * c2(0.05), -10.0 * c1(0.02), -5.0 * c1(0.20)))
    pose.set("spine", col(2.0 - 1.0 * c2(0.10), 8.0 * c1(0.05), 4.4 * c1(0.24)))
    pose.set("chest", col(1.5 - 1.2 * c2(0.13), 10.0 * c1(0.08), 4.0 * c1(0.28)))
    pose.set("look", col(1.5 - 1.6 * c2(0.17), 1.2 * c1(0.10), 1.5 * c1(0.30)))
    ab, fl, tw, el = rest_arm(body.char)
    for sd in SIDES:
        g = SIGN[sd]
        # the left arm is forward when the right leg is forward
        q = 0.5 if sd == "l" else 0.0
        a = curve(np.mod(ph - q, 1.0), [(0.05, 1.0), (0.53, -1.0)], 1.0)
        e = curve(np.mod(ph - q, 1.0), [(0.10, 1.0), (0.60, 0.0)], 1.0)
        h = curve(np.mod(ph - q, 1.0), [(0.13, 1.0), (0.64, -1.0)], 1.0)
        pose.set("arm-" + sd, col(ab + 1.5 + 1.5 * np.abs(a), 3 + 33 * a, tw - 26 + 20 * a, 32 + 22 * e))
        pose.set("wrist-" + sd, col(6 - 14 * h, 3 * h, 4))
        pose.set("shrug-fwd-" + sd, 5 * a)
        pose.set("shrug-up-" + sd, 2.0 + 1.5 * c2(0.10))
    pose.wind = 1.5
    pose.smoothing = 0.010


def clip_run(body, pose):
    s, cycle, v = body.scale, 0.35, RUN_SPEED
    stand(body, pose)
    ph = feet(body, pose, cycle, v, duty=0.30, front=0.155 if body.char == "a" else 0.150, strike=5, push=46,
              lift=[(0.38, 0.086 * s), (0.70, 0.060 * s)], inward=(0.012 if body.char == "a" else 0.030) * s, toe_out=3, heel_off=0.20, flat=0.14,
              swing_kick=22.0, land=1.15, start=1.0, phase=0.2, match=0.75, apart=0.024 if body.char == "a" else 0.0)
    c1 = lambda p: np.cos(2 * np.pi * (ph - p))
    c2 = lambda p: np.cos(4 * np.pi * (ph - p))
    # low in mid stance, highest in the flight after push-off
    pose.set("hips-pos", col(0.010 * s * c1(0.15), -0.020 * s, (-0.030 + 0.021 * c2(0.40)) * s - (0.007 if body.char == "b" else 0.0)))
    pose.set("hips", col(10.0 + 2.0 * c2(0.15), -13.0 * c1(-0.02), -4.5 * c1(0.12)))
    pose.set("spine", col(5.0 - 1.5 * c2(0.20), 10.0 * c1(0.01), 3.5 * c1(0.16)))
    pose.set("chest", col(4.0 - 2.0 * c2(0.24), 13.0 * c1(0.04), 3.5 * c1(0.20)))
    pose.set("look", col(1.0 - 2.5 * c2(0.30), 1.5 * c1(0.10), 2.0 * c1(0.24)))
    ab, fl, tw, el = rest_arm(body.char)
    for sd in SIDES:
        q = 0.5 if sd == "l" else 0.0
        a = curve(np.mod(ph - q, 1.0), [(0.03, 1.0), (0.52, -1.0)], 1.0)
        e = curve(np.mod(ph - q, 1.0), [(0.08, 1.0), (0.58, 0.0)], 1.0)
        pose.set("arm-" + sd, col(ab + 3, 2 + 46 * a, 12 + 22 * a, 80 + 20 * e))
        pose.set("wrist-" + sd, col(8 - 10 * np.roll(a, 8), 0, 0))
        pose.set("shrug-fwd-" + sd, 7 * a)
        pose.set("shrug-up-" + sd, 5 + 2.5 * c2(0.30))
    pose.wind = 3.6
    pose.smoothing = 0.006


# ---------------------------------------------------------------- helpers for the other clips

def neutral(body, pose):
    """Starts a one-shot clip from the first frame of idle. Keys added later are offsets from it."""
    _, idle, _, _, _ = solve(body.char, "idle")
    for k, v in idle.c.items():
        v = np.asarray(v)
        pose.set(k, np.repeat(v[:1], pose.n, 0) if v.ndim else v)
    pose.one_shot = True


def window(pose, a, b):
    return smoothstep(pose.t / a) * smoothstep((pose.seconds - pose.t) / b)


def shoulder(body, side, d):
    """Point relative to the bind shoulder joint, scaled with the body. x grows outwards."""
    h = body.head["upper-arm-" + side]
    return np.array([h[0] + SIGN[side] * d[0] * body.scale, h[1] + d[1] * body.scale, h[2] + d[2] * body.scale])


def neutral_hand(body, side):
    """Palm, elbow direction, finger direction and palm normal in the first frame of idle."""
    _, _, D, P, _ = solve(body.char, "idle")
    h, l, u = "hand-" + side, "lower-arm-" + side, "upper-arm-" + side
    a, b, c = P[u][0], P[l][0], P[h][0]
    p = body.palm[side]
    axis = motion.unit(c - a)
    return {"palm": tuple(body.palm_at(D, P, side)[0]), "elbow": tuple(motion.unit((b - a) - ((b - a) @ axis) * axis)),
            "finger": tuple(D[h][0] @ motion.unit(p["tip"] - body.head[h])), "normal": tuple(D[h][0] @ p["normal"])}


def hand(body, pose, side, weight, palm, elbow, finger=None, normal=None, wrist=None, grip="surface"):
    """Hand on a path. weight, palm, elbow, finger, normal are key lists (or arrays)."""
    loop = pose.seconds if pose.loop else None

    def value(x, start=None):
        if isinstance(x, np.ndarray):
            return x
        if isinstance(x, tuple):
            if start is None:
                return np.tile(np.asarray(x, float), (pose.n, 1))
            x = [(0.35 * pose.seconds, x), (0.65 * pose.seconds, x)]
        if start is not None:                   # leave from and return to the neutral arm
            x = [(0.0, start)] + [k for k in x if 0.02 < k[0] < pose.seconds - 0.02] + [(pose.seconds, start)]
        return curve(pose.t, x, loop)
    home = neutral_hand(body, side) if pose.one_shot else {}
    if pose.one_shot:
        ease = 0.25 if pose.seconds > 0.95 else 0.12               # the throw is too short for a slow start
        weight = [(0, 0), (ease, 1), (pose.seconds - 0.22, 1), (pose.seconds, 0)]
        pose.c["twist-share"] = 0.5 * window(pose, 0.36, 0.36)      # the neutral forearm carries no hand twist
    pose.set("ik-" + side, np.ones(pose.n) if weight is None else np.clip(curve(pose.t, weight, loop), 0, 1))
    pose.set("palm-" + side, value(palm, home.get("palm")))
    pose.set("elbow-" + side, value(elbow, home.get("elbow")))
    if finger is not None:
        pose.set("finger-" + side, value(finger, home.get("finger")))
        pose.set("normal-" + side, value(normal, home.get("normal")))
    if wrist is not None:
        pose.set("ik-wrist-" + side, value(wrist))
    pose.c["grip-" + side] = grip


def plant(body, pose, side, pitch, step=None, clear=None):
    """Standing foot that rolls over heel, ball or toe. pitch, step (x, y), clear are key lists or arrays."""
    loop = pose.seconds if pose.loop else None

    def value(x):
        return x if isinstance(x, np.ndarray) else curve(pose.t, x, loop)
    p = value(pitch)
    o, toe = body.roll_foot(side, p)
    yaw = np.array(pose.get("foot-" + side, 3))[:, 1]
    shift = motion.mv(motion.rz(yaw), np.stack([0 * p, o[:, 0], 0 * p], -1))
    if step is not None:
        q = value(step)
        shift = shift + np.stack([q[:, 0], q[:, 1], 0 * p], -1)
    c = 0.0 if clear is None else np.maximum(value(clear), 0)
    if clear is not None:                       # toes relax in the air
        toe = toe * (1 - 0.8 * smoothstep(c / 0.13))
    shift[:, 2] = body.ankle_height(side, p, toe, c) - body.head["foot-" + side][2]
    pose.set("foot-%s-pos" % side, shift)
    pose.set("foot-" + side, col(p, yaw, 0))
    pose.set("toe-" + side, toe)


def offset(pose, name, keys):
    pose.key(name, keys, add=True)


# ---------------------------------------------------------------- skate

def clip_skate(body, pose):
    s, T, t = body.scale, 1.6, pose.t
    stand(body, pose)
    c = lambda p: np.cos(2 * np.pi * (t / T - p))
    for sd, shift in (("l", 0.0), ("r", 0.5)):
        g = SIGN[sd]
        ph = np.mod(t / T - shift, 1.0)
        # 0.00 - 0.50 glide on this leg, 0.40 - 0.64 push to the side and back, 0.64 - 0.98 swing back in
        near = (-0.040, -0.034, -0.032) if body.char == "a" else (-0.050, -0.040, -0.045)
        x = curve(ph, [(0.02, near[0]), (0.34, near[1]), (0.62, 0.115), (0.72, 0.120), (0.94, near[2])], 1.0) * s
        y = curve(ph, [(0.02, -0.035), (0.34, 0.010), (0.63, 0.150), (0.74, 0.165), (0.95, -0.045)], 1.0) * s
        yaw = curve(ph, [(0.02, 2.0), (0.34, 7.0), (0.62, 34.0), (0.74, 30.0), (0.95, 3.0)], 1.0)
        pitch = curve(ph, [(0.0, 0.0), (0.50, 0.0), (0.64, 20.0), (0.74, 34.0), (0.90, 6.0), (0.97, 0.0)], 1.0)
        clear = curve(ph, [(0.0, 0.0), (0.63, 0.0), (0.76, 0.055), (0.88, 0.040), (0.985, 0.0)], 1.0) * s
        pose.set("foot-" + sd, col(0, g * yaw, 0))
        plant(body, pose, sd, pitch, np.stack([g * x, y], -1), clear)
        # arms swing across, opposite to the legs
        q = 0.0 if sd == "r" else 0.5
        a = curve(np.mod(t / T - q, 1.0), [(0.16, 1.0), (0.62, -1.0)], 1.0)
        e = curve(np.mod(t / T - q, 1.0), [(0.22, 1.0), (0.68, 0.0)], 1.0)
        ab, fl, tw, el = rest_arm(body.char)
        pose.set("arm-" + sd, col(ab + 6 + 5 * (1 - a), 6 + 36 * a, tw - 10 + 16 * a, 30 + 30 * e))
        pose.set("wrist-" + sd, col(5 - 12 * np.roll(a, 14), 0, 4))
        pose.set("shrug-fwd-" + sd, 6 * a)
    sway = curve(t / T, [(0.18, 1.0), (0.68, -1.0)], 1.0)
    sink = np.cos(4 * np.pi * (t / T - 0.44))
    pose.set("hips-pos", col(0.040 * sway * s, 0.020 * s, (-0.058 - 0.014 * sink) * s))
    pose.set("hips", col(13 + 2 * sink, 7 * c(0.30), 5.0 * c(0.22)))
    pose.set("spine", col(9 + 1.5 * sink, -5 * c(0.34), -1.5 * c(0.26)))
    pose.set("chest", col(6 + 1.5 * np.roll(sink, 12), -7 * c(0.36), -2.0 * c(0.30)))
    pose.set("look", col(3 - 2 * np.roll(sink, 20), 3 * c(0.36), 3.0 * c(0.28)))
    pose.wind, pose.smoothing = 2.0, 0.02


# ---------------------------------------------------------------- sitting

def seat_hips(body):
    """Height of the hips bone when the thighs rest on the seat."""
    return SEAT + body.leg_radius() + 0.022 + (body.head["hips"][2] - body.head["upper-leg-l"][2])


def sit_leg(body, pose, side, thigh, shin, out, foot):
    """Leg by angles: thigh below horizontal, shin forward from vertical, both in degrees."""
    u, l, f = (body.head[x + "-" + side] for x in ("upper-leg", "lower-leg", "foot"))
    l1, l2 = np.linalg.norm(l - u), np.linalg.norm(f - l)
    Dh = motion.euler(pose.get("hips", 3))
    hip = body.head["hips"] + pose.get("hips-pos", 3) + motion.mv(Dh, u - body.head["hips"])
    a, b, o = np.radians(thigh), np.radians(shin), np.radians(out) * SIGN[side]
    n = pose.n
    a, b, o = (np.broadcast_to(x, (n,)) for x in (a, b, o))
    knee = hip + l1 * np.stack([np.sin(o) * np.cos(a), -np.cos(o) * np.cos(a), -np.sin(a)], -1)
    ankle = knee + l2 * np.stack([np.sin(o) * np.sin(b), -np.cos(o) * np.sin(b), -np.cos(b)], -1)
    pose.set("foot-%s-pos" % side, ankle - f)
    pose.set("foot-" + side, col(foot, np.degrees(o), 0))
    pose.set("toe-" + side, 0 * o)
    return knee


def thigh_palm(body, pose, side, along=0.62, inward=0.0):
    """Place for a hand resting on the thigh."""
    u = body.head["upper-leg-" + side]
    Dh = motion.euler(pose.get("hips", 3))
    hip = body.head["hips"] + pose.get("hips-pos", 3) + motion.mv(Dh, u - body.head["hips"])
    f = body.head["foot-" + side] + pose.get("foot-%s-pos" % side, 3)
    l1 = np.linalg.norm(body.head["lower-leg-" + side] - u)
    v = f - hip
    ahead = motion.unit(v * [1, 1, 0])
    top = body.leg_radius() + (0.030 if body.char == "b" else 0.020)
    return hip + ahead * (l1 * along) + np.array([-SIGN[side] * inward, 0, top])


def rest_hand(body, pose, sd):
    """Palm on the thigh, elbow out to the side."""
    g = SIGN[sd]
    along, out, up = {"a": (1.20, 0.060, 0.026), "b": (1.22, 0.042, 0.010)}[body.char]
    palm = thigh_palm(body, pose, sd, along, -out) + np.array([0, 0, up])
    hand(body, pose, sd, None, palm, (g * 1.0, 0.0, 0.25), finger=(-0.58 * g, -0.76, -0.30), normal=(0.05 * g, -0.10, -1.0))


def sitting(body, pose):
    stand(body, pose)
    t, T, s = pose.t, 3.0, body.scale
    breath = curve(t, [(0.0, 0.0), (1.15, 1.0), (1.4, 0.97), (2.8, 0.0)], T)
    sway = curve(t, [(0.0, 0.0), (0.7, 0.8), (1.5, 0.1), (2.2, -0.9)], T)
    pose.set("hips-pos", col(0.004 * sway * s, -body.head["hips"][1] - SIT_FORWARD[body.char], seat_hips(body) - body.head["hips"][2]))
    pose.set("hips", col(-3.0 - 0.8 * breath, 0.8 * sway, 1.2 * sway))
    pose.set("spine", col(4.0 - 1.4 * breath, 1.0 * np.roll(sway, 20), 1.0 * np.roll(sway, 20)))
    pose.set("chest", col(3.0 - 2.2 * breath, 1.5 * np.roll(sway, 30), 0.8 * np.roll(sway, 30)))
    for sd in SIDES:
        pose.set("shrug-up-" + sd, 2.4 * breath)
    return breath, sway


def dangle(body, pose, sd, kick):
    """kick: forward swing of the shin around the hanging position, the foot follows late."""
    late = np.roll(kick, int(0.08 * motion.RATE))
    base = {"a": 35.0, "b": 34.0}[body.char]
    # the ankle is loose: the toes hang down a little and trail the shin
    return sit_leg(body, pose, sd, -1.0 - 0.10 * kick, base + kick, 5.0, 4.0 - 0.45 * late + 0.6 * (late - kick))


def clip_sit(body, pose):
    t, T = pose.t, 3.0
    breath, sway = sitting(body, pose)
    # the feet swing in turn, two swings per loop with unequal height
    kl = curve(t, [(0.10, 15.0), (0.72, -5.0), (1.42, 11.0), (2.15, -3.0)], T)
    kr = curve(t, [(0.05, -4.0), (0.80, 12.0), (1.50, -5.0), (2.25, 16.0)], T)
    for sd, k in (("l", kl), ("r", kr)):
        g = SIGN[sd]
        dangle(body, pose, sd, k)
        rest_hand(body, pose, sd)
    pose.set("look", col(2.0 + curve(t, [(0.2, 0.0), (0.9, -3.0), (1.7, 1.0), (2.4, 3.0)], T),
                         curve(t, [(0.0, 3.0), (0.6, 8.0), (1.3, 6.5), (2.0, -7.0), (2.6, -5.0)], T), 3.0 * np.roll(sway, 30)))
    pose.seat, pose.smoothing = BENCH, 0.03
    pose.aside = SCARF_ASIDE[body.char]


def clip_roast(body, pose):
    t, T, s = pose.t, 3.0, body.scale
    breath, sway = sitting(body, pose)
    kl = curve(t, [(0.30, 7.0), (1.10, -2.0), (1.95, 5.0), (2.60, -2.0)], T)
    kr = curve(t, [(0.20, -2.0), (1.40, 4.0), (2.30, -1.0)], T)
    for sd, k in (("l", kl), ("r", kr)):
        dangle(body, pose, sd, k)
    pose.add("chest", col(3.0, 5.0, 0))
    rest_hand(body, pose, "l")
    bob = curve(t, [(0.0, 0.0), (0.45, 1.0), (0.95, -0.5), (1.55, 0.7), (2.25, -1.0)], T)
    late = np.roll(bob, int(0.09 * motion.RATE))
    # the stick lies along the fingers; palm turned inwards, thumb on top
    base = {"a": (-0.185, -0.330, SEAT + 0.262), "b": (-0.180, -0.315, SEAT + 0.235)}[body.char]
    palm = np.array(base) + col(0.003 * late, -0.006 * bob, 0.010 * bob + 0.004 * breath)
    tilt = np.radians(1.5 + 2.6 * late)
    hand(body, pose, "r", None, palm, (-1.0, 0.25, -0.45), finger=col(0.06 + 0.012 * bob, -np.cos(tilt), np.sin(tilt)),
         normal=(1.0, 0.06, -0.12))
    pose.set("look", col(6.0 - 1.5 * late, curve(t, [(0.0, -2.0), (0.9, -3.0), (1.6, 2.5), (2.4, 1.0)], T), 2.5 * np.roll(sway, 30)))
    pose.seat, pose.smoothing = BENCH, 0.03
    pose.aside = SCARF_ASIDE[body.char]


# ---------------------------------------------------------------- one-shot clips

def clip_wave(body, pose):
    neutral(body, pose)
    s, t = body.scale, pose.t
    # a dip, the arm comes up, three swings that get smaller, the arm drops
    offset(pose, "hips-pos", [(0, (0, 0, 0)), (0.12, (-0.004, 0, -0.012 * s)), (0.42, (0.018 * s, 0, -0.006 * s)), (1.12, (0.016 * s, 0, -0.006 * s)),
                              (1.40, (0.004, 0, -0.006 * s)), (1.6, (0, 0, 0))])
    offset(pose, "hips", [(0, (0, 0, 0)), (0.12, (2, -2, 1.5)), (0.42, (-1.5, 3, -4)), (1.12, (-1, 2, -3.5)), (1.45, (0.5, 0, 0)), (1.6, (0, 0, 0))])
    offset(pose, "spine", [(0, (0, 0, 0)), (0.15, (2, -2, 0)), (0.48, (-3, 5, 5)), (1.12, (-2, 4, 5)), (1.6, (0, 0, 0))])
    offset(pose, "chest", [(0, (0, 0, 0)), (0.17, (2.5, -3, -2)), (0.50, (-3, 6, 5)), (1.14, (-2, 5, 4.5)), (1.6, (0, 0, 0))])
    offset(pose, "look", [(0, (0, 0, 0)), (0.16, (4, 0, 2)), (0.52, (-4, -2, 9)), (0.80, (-3, 1, 6)), (1.08, (-3.5, -1, 9)), (1.38, (2, 0, 1)), (1.6, (0, 0, 0))])
    offset(pose, "shrug-up-r", [(0, 0), (0.36, 16), (1.14, 14), (1.5, 0)])
    k = [(0.36, 0.0), (0.50, -1.0), (0.68, 1.0), (0.86, -0.9), (1.03, 0.8), (1.18, -0.2)]
    swing = curve(t, k)
    late = curve(t, [(a + 0.045, b) for a, b in k])
    p = shoulder(body, "r", (0.232, -0.100, 0.262)) + col(0.060 * swing * s, 0, -0.012 * np.abs(swing))
    go = curve(t, [(0.05, 0.0), (0.40, 1.05), (0.52, 1.0), (1.10, 1.0), (1.55, 0.0)])[:, None]
    p = np.array(neutral_hand(body, "r")["palm"]) * (1 - go) + p * go + col(-0.075 * s * np.sin(np.pi * np.clip(go[:, 0], 0, 1)), 0, 0)
    tilt = np.radians(-10 + 24 * late)
    hand(body, pose, "r", None, p, [(0.20, (-0.42 if body.char == "a" else -0.85, 0.42, -0.90)), (0.42, (-0.8, 0.25, -1.0)), (1.08, (-0.8, 0.25, -1.0)), (1.32, (-0.42 if body.char == "a" else -0.95, 0.40, -0.85))],
         finger=np.array(neutral_hand(body, "r")["finger"]) * (1 - go) + col(np.sin(tilt), -0.10 - 1.2 * np.sin(np.pi * np.clip(go[:, 0], 0, 1)), np.cos(tilt)) * go,
         normal=[(0.36, (0.08, -1.0, -0.05)), (1.12, (0.08, -1.0, -0.05))])
    offset(pose, "arm-l", [(0, (0, 0, 0, 0)), (0.18, (3, -6, -8, 4)), (0.50, (7, 5, 0, 8)), (1.15, (6, 4, 0, 7)), (1.6, (0, 0, 0, 0))])
    pose.smoothing = 0.018


def clip_throw(body, pose):
    neutral(body, pose)
    s, t = body.scale, pose.t
    R = THROW_RELEASE
    b = body.char == "b"
    k = 0.7 if b else 1.0                        # the wide coat leaves less room for the arm across the body
    offset(pose, "hips-pos", [(0, (0, 0, 0)), (0.25, (-0.022 * s, 0.030 * s, -0.020 * s)), (R, (0.010 * s, -0.024 * s, -0.006 * s)),
                              (0.56, (0.016 * s, -0.036 * s, -0.016 * s)), (0.9, (0, 0, 0))])
    offset(pose, "hips", [(0, (0, 0, 0)), (0.23, (-4, -18, -3)), (0.38, (4, 6, 1)), (0.54, (8 * k, 11 * k, 2)), (0.9, (0, 0, 0))])
    offset(pose, "spine", [(0, (0, 0, 0)), (0.26, (-5, -10, -3)), (0.41, (2, 6, 2)), (0.56, (8 * k, 9 * k, 3)), (0.9, (0, 0, 0))])
    offset(pose, "chest", [(0, (0, 0, 0)), (0.28, (-6, -13, -4)), (0.43, (2, 9, 3)), (0.58, (8 * k, 13 * k, 3)), (0.9, (0, 0, 0))])
    offset(pose, "look", [(0, (0, 0, 0)), (0.24, (-5, 2, 5)), (R, (-3, 0, 7)), (0.60, (4, -2, 4)), (0.9, (0, 0, 0))])
    offset(pose, "shrug-up-r", [(0, 0), (0.27, 10), (R, 14), (0.62, 0)])
    offset(pose, "shrug-fwd-r", [(0, 0), (0.27, -14), (0.46, 16), (0.62, 10), (0.9, 0)])
    P = lambda x, y, z: tuple(shoulder(body, "r", (x, y, z)))
    v = np.array([0.5, -4.6, 2.5]) * s
    path = [(0.13, P(0.215, 0.060, -0.190)), (0.295, P(0.235 if b else 0.200, 0.120 if b else 0.140, 0.095 if b else 0.075)), (R, P(0.150, -0.165, 0.255), v),
            (0.50, P(0.115, -0.350, 0.245)), (0.62, P(0.070, -0.425, 0.020 if b else -0.030)), (0.76, P(0.200 if b else 0.160, -0.29, -0.24 if b else -0.27))]
    hand(body, pose, "r", [(0.0, 0), (0.25, 1), (0.64, 1), (0.88, 0)], path,
         [(0.29, (-1, 0.20, -0.60)), (0.52, (-0.60, -0.10, -0.75)), (0.62, (-0.95, -0.25, -0.20) if b else (-0.80, -0.35, -0.45)), (0.75, (-1.0, -0.10, 0.10))],
         wrist=[(0.0, (0, 0, 0)), (0.29, (-32, 0, -10)), (R - 0.03, (-18, 0, 0)), (0.52, (32, 0, 0)), (0.75, (8, 0, 0))])
    offset(pose, "arm-l", [(0, (0, 0, 0, 0)), (0.25, (6, 56, -20, 10)), (R, (16, 12, -20, 24)), (0.58, (18, -24, -25, 20)), (0.9, (0, 0, 0, 0))])
    plant(body, pose, "r", [(0, 0), (0.28, 0), (0.44, 24), (0.58, 34), (0.76, 6), (0.86, 0)])
    plant(body, pose, "l", [(0, 0), (0.22, 12), (0.36, 0), (0.9, 0)])
    pose.smoothing = 0.010


def clip_reach(body, pose):
    neutral(body, pose)
    s, t = body.scale, pose.t
    b = body.char == "b"
    A = REACH_AT
    toe, rise = (30.0, 0.032) if b else (17.0, 0.018)
    pit, yaw = (4.0, 7.0) if b else (1.0, 3.0)
    offset(pose, "hips-pos", [(0, (0, 0, 0)), (0.17, (0, 0.010, -0.028 * s)), (A, (-0.006, -0.014 * s, rise)), (0.74, (-0.006, -0.014 * s, rise)),
                              (1.00, (0, -0.002, -0.010 * s)), (1.2, (0, 0, 0))])
    offset(pose, "hips", [(0, (0, 0, 0)), (0.17, (4, -3, 0)), (A, (pit * 0.6, yaw, 2)), (0.74, (pit * 0.6, yaw, 2)), (1.2, (0, 0, 0))])
    offset(pose, "spine", [(0, (0, 0, 0)), (0.19, (4, -4, 0)), (A, (pit * 0.7, yaw * 0.8, 4)), (0.76, (pit * 0.7, yaw * 0.8, 4)), (1.2, (0, 0, 0))])
    offset(pose, "chest", [(0, (0, 0, 0)), (0.21, (4, -5, 0)), (A, (pit * 0.6, yaw, 5)), (0.76, (pit * 0.6, yaw, 5)), (1.2, (0, 0, 0))])
    offset(pose, "look", [(0, (0, 0, 0)), (0.20, (5, -4, 0)), (0.56, (-12, 3, 5)), (0.78, (-11, 2, 7)), (1.02, (-2, 0, 1)), (1.2, (0, 0, 0))])
    offset(pose, "shrug-up-r", [(0, 0), (A, 14), (0.76, 14), (1.1, 0)])
    offset(pose, "shrug-fwd-r", [(0, 0), (A, 14), (0.76, 14), (1.1, 0)])
    x, y, z = REACH
    path = [(0.0, (x - 0.20, y + 0.12, z - 0.42 * s)), (0.27, (x - 0.15, y + 0.06, z - 0.34 * s)), (0.45, (x - 0.045, y + 0.010, z - 0.085)),
            (A, REACH), (0.68, (x, y, z)), (0.80, (x - 0.03, y + 0.020, z + 0.002)), (1.05, (x - 0.19, y + 0.13, z - 0.36 * s))]
    hand(body, pose, "r", [(0.03, 0), (0.42, 1), (0.82, 1), (1.16, 0)], path, (-1.0, 0.30, -0.80),
         finger=[(0.27, (0.05, -0.80, 0.30)), (A, (0.10, -0.72, 0.66)), (0.70, (0.10, -0.80, 0.50)), (0.95, (0.0, -0.9, 0.1))],
         normal=[(0.29, (0.55, -0.10, -0.80)), (A, (0.35, -0.40, -0.75)), (0.76, (0.35, -0.40, -0.75)), (0.98, (0.55, -0.1, -0.8))])
    offset(pose, "arm-l", [(0, (0, 0, 0, 0)), (0.20, (0, 10, 0, 8)), (A, (10, -20, 0, 6)), (0.76, (10, -20, 0, 6)), (1.2, (0, 0, 0, 0))])
    for sd in SIDES:
        k = 1.0 if sd == "r" else 0.8
        plant(body, pose, sd, [(0, 0), (0.22, 0), (A - 0.04, toe * k), (0.76, toe * k), (1.0, 0), (1.2, 0)])
    pose.smoothing = 0.016


def clip_pull(body, pose):
    neutral(body, pose)
    s, t = body.scale, pose.t
    b = body.char == "b"
    (t0, z0), (t1, z1) = PULL_KEYS
    up, back, toe = (0.034, -0.006, 34.0) if b else (0.010, 0.012, 12.0)
    offset(pose, "hips-pos", [(0, (0, 0, 0)), (0.12, (0, 0.006, -0.016 * s)), (t0, (0, back, up)), (0.54, (0, back + 0.022, up * 0.3 - 0.012)),
                              (t1, (0, 0.062 * s, -0.092 * s)), (0.84, (0, 0.056 * s, -0.086 * s)), (1.02, (0, 0.004, 0.0)), (1.2, (0, 0, 0))])
    offset(pose, "hips", [(0, (0, 0, 0)), (0.13, (4, 0, 0)), (t0, (-1, 0, 0)), (t1, (5, 0, 0)), (0.84, (4, 0, 0)), (1.2, (0, 0, 0))])
    offset(pose, "spine", [(0, (0, 0, 0)), (0.15, (3, 0, 0)), (t0, (-2, 0, 0)), (0.52, (-2, 0, 0)), (t1 + 0.02, (2, 0, 0)), (1.2, (0, 0, 0))])
    offset(pose, "chest", [(0, (0, 0, 0)), (0.17, (3, 0, 0)), (t0, (-1, 0, 0)), (0.54, (-3, 0, 0)), (t1 + 0.03, (1, 0, 0)), (1.2, (0, 0, 0))])
    offset(pose, "look", [(0, (0, 0, 0)), (0.12, (5, 0, 0)), (t0, (-15, 0, 2)), (0.52, (-15, 0, 2)), (t1, (-7, 0, 4)), (0.95, (-10, 0, 4)), (1.2, (0, 0, 0))])
    for sd in SIDES:
        g = SIGN[sd]
        offset(pose, "shrug-up-" + sd, [(0, 0), (t0, 35 if b else 27), (0.62, 28), (t1, -2), (1.1, 0)])
        offset(pose, "shrug-fwd-" + sd, [(0, 0), (t0, 36 if b else 29), (0.62, 32), (t1, 10), (1.1, 0)])
        path = [(0.0, (g * 0.27, -0.16, z0 - 0.46 * s)), (0.18, (g * 0.24, -0.27, z0 - 0.26)), (0.285, (g * 0.075, -0.285, z0 - 0.035)),
                (t0, (0, ROPE_Y, z0)), (0.42, (0, ROPE_Y, z0 - 0.012)), (t1, (0, ROPE_Y, z1)), (0.80, (0, ROPE_Y, z1 + 0.004)),
                (0.95, (g * 0.14, -0.29, z1 - 0.02)), (1.1, (g * 0.28, -0.18, z1 - 0.14))]
        hand(body, pose, sd, [(0.02, 0), (0.28, 1), (0.88, 1), (1.17, 0)], path,
             [(0.18, (g, 0.10, -0.40)), (t0, (g, -0.25, -0.05)), (0.47, (g, -0.36, -0.10)), (0.60, (g, -0.10, 0.10)), (t1, (g, 0.0, -0.10)), (0.95, (g, 0.2, -0.4))],
             finger=[(0.23, (0, -0.80, 0.55)), (t0, (0, -0.62, 0.78)), (0.52, (0, -0.28, 0.96)), (0.62, (0, -0.30, 0.95)), (t1, (0, -0.60, 0.80)), (1.0, (0, -0.95, 0.1))],
             normal=[(0.20, (-0.9 * g, 0.12, -0.35)), (0.31, (-g, 0, 0.0)), (0.82, (-g, 0, 0.0)), (1.05, (-g, 0, -0.5))])
        plant(body, pose, sd, [(0, 0), (0.16, 0), (t0, toe), (0.62, 0), (1.2, 0)])
    pose.smoothing = 0.012


def clip_push(body, pose):
    neutral(body, pose)
    s, t = body.scale, pose.t
    b = body.char == "b"
    (t0, p0), (t1, p1) = PUSH_KEYS
    lean = 5.0 if b else 4.0
    yaw = 11.0 if b else 9.0
    y0, y1 = (-0.004, -0.046) if b else (0.022, -0.030)
    offset(pose, "hips-pos", [(0, (0, 0, 0)), (0.17, (-0.006, 0.030 * s, -0.012 * s)), (t0, (0, y0, -0.010 * s)),
                              (t1, (0.012 * s, y1, -0.018 * s)), (0.68, (0.012 * s, y1, -0.018 * s)), (1.0, (0, 0, 0))])
    offset(pose, "hips", [(0, (0, 0, 0)), (0.17, (-3, -8, 0)), (t0, (0, 5, 0)), (t1, (lean, yaw, 1)), (0.68, (lean, yaw, 1)), (1.0, (0, 0, 0))])
    offset(pose, "spine", [(0, (0, 0, 0)), (0.19, (-3, -6, 0)), (t0, (-1, 5, 2)), (t1 + 0.01, (lean, yaw * 0.7, 2)), (1.0, (0, 0, 0))])
    offset(pose, "chest", [(0, (0, 0, 0)), (0.21, (-3, -8, 0)), (t0, (-1, 8, 2)), (t1 + 0.02, (lean, yaw, 2)), (1.0, (0, 0, 0))])
    offset(pose, "look", [(0, (0, 0, 0)), (0.18, (3, -2, -2)), (t0, (-1, 0, 5)), (t1, (-5, 0, 7)), (0.78, (-3, 0, 3)), (1.0, (0, 0, 0))])
    offset(pose, "shrug-fwd-r", [(0, 0), (0.18, -8), (t0, 18 if b else 4), (t1, 26), (0.71, 27), (0.9, 0)])
    offset(pose, "shrug-up-r", [(0, 0), (t0, 16 if b else 2), (t1, 8), (0.70, 8), (0.9, 0)])
    d = (np.array(p1) - p0) / (t1 - t0)
    path = [(0.0, (-0.28, -0.12, 0.50 * s)), (0.21, (-0.240, -0.19, 0.775 * s)), (t0, p0, 0.45 * d), (t1, p1), (0.66, p1),
            (0.79, (-0.230, -0.40, 0.78 * s)), (0.95, (-0.28, -0.14, 0.52 * s))]
    hand(body, pose, "r", [(0.0, 0), (0.28, 1), (0.70, 1), (0.97, 0)], path, [(0.23, (-1.0, 0.25, -0.5)), (t0, (-0.65, -0.10, -0.75)), (t1, (-0.9, -0.2, -0.40)), (0.70, (-1.0, -0.1, -0.25)), (0.82, (-1.0, 0.1, -0.45))],
         finger=[(0.22, (0.1, -0.85, 0.2)), (t0, (0.18, -0.42, 0.90)), (t1, (0.18, -0.24, 0.96)), (0.82, (0.10, -0.62, 0.62))],
         normal=[(0.22, (0.45, -0.15, -0.9)), (t0, (0.10, -0.90, -0.42)), (t1, (0.10, -0.94, -0.30)), (0.85, (0.3, -0.3, -0.9))])
    offset(pose, "arm-l", [(0, (0, 0, 0, 0)), (0.18, (4, 20, 0, 12)), (t0, (4, 2, 0, 10)), (t1, (10, -28, 0, 20)), (1.0, (0, 0, 0, 0))])
    plant(body, pose, "r", [(0, 0), (t0 - 0.05, 0), (t1, 30), (0.70, 28), (0.88, 0), (1.0, 0)])
    plant(body, pose, "l", [(0, 0), (0.18, 8), (0.30, 0), (1.0, 0)])
    pose.smoothing = 0.012


CHEER = {"takeoff": 0.36, "apex": 0.53, "land": 0.70}


def clip_cheer(body, pose):
    neutral(body, pose)
    s, t = body.scale, pose.t
    a, b = CHEER["takeoff"], CHEER["land"]
    g = 9.81
    v = g * (b - a) / 2
    high = v * v / (2 * g)
    z_off, z_land = 0.046 * s, 0.026 * s
    z = curve(t, [(0, 0), (0.21, -0.082 * s), (a, z_off, v), (0.5 * (a + b), z_off + high - 0.004, 0), (b, z_land, -v), (0.80, -0.058 * s),
                  (0.98, 0.013 * s), (1.13, -0.022 * s), (1.32, 0.001), (1.6, 0)])
    air = (t > a) & (t < b)
    u = (t - a) / (b - a)
    z = np.where(air, z_off * (1 - u) + z_land * u + 4 * high * u * (1 - u), z)
    offset(pose, "hips-pos", [(0, (0, 0, 0)), (0.21, (0, 0.022 * s, 0)), (a, (0, -0.004, 0)), (b, (0, 0.0, 0)), (0.80, (0, 0.016 * s, 0)), (1.0, (0, 0, 0))])
    pose.add("hips-pos", col(0, 0, z))
    offset(pose, "hips", [(0, (0, 0, 0)), (0.21, (13, 0, 0)), (a, (-4, 0, 0)), (0.53, (-3, 0, 0)), (0.80, (10, 0, 0)), (1.0, (-1, 0, -3)), (1.18, (2, 0, 2)), (1.6, (0, 0, 0))])
    offset(pose, "spine", [(0, (0, 0, 0)), (0.22, (10, 0, 0)), (a + 0.03, (-7, 0, 0)), (0.80, (6, 0, 0)), (1.02, (-4, 0, 3)), (1.2, (0, 0, -2)), (1.6, (0, 0, 0))])
    offset(pose, "chest", [(0, (0, 0, 0)), (0.23, (9, 0, 0)), (a + 0.05, (-8, 0, 0)), (0.82, (3, 0, 0)), (1.03, (-5, 0, 4)), (1.22, (-1, 0, -2)), (1.6, (0, 0, 0))])
    offset(pose, "look", [(0, (0, 0, 0)), (0.20, (9, 0, 0)), (0.42, (-12, 0, 0)), (0.62, (-8, 0, 0)), (0.80, (3, 0, 0)), (1.04, (-8, 3, 6)), (1.24, (-3, -2, -4)), (1.6, (0, 0, 0))])
    ab, fl, tw, el = rest_arm(body.char)
    for sd in SIDES:
        d = 0.0 if sd == "r" else 0.02
        q = 0 if sd == "r" else 1
        offset(pose, "arm-" + sd, [(0, (0, 0, 0, 0)), (0.20 + d, (4, -44, -10, 14)), (0.30 + d, (30, 25, -30, 42)), (0.42 + d, (100 - ab + 20, 10, -tw - 6, 34 - el)),
                                   (0.56 + d, (100 - ab + 24, 5, -tw - 4, 24 - el)), (0.76 + d, (100 - ab + 16, 8, -tw, 36 - el)),
                                   (0.98 + d, (100 - ab + 24, 5, -tw - 4, 26 - el)), (1.14 + d, (100 - ab + 19, 8, -tw, 32 - el)),
                                   (1.38 + d, (14, 8, -10, 16)), (1.6, (0, 0, 0, 0))])
        offset(pose, "wrist-" + sd, [(0, (0, 0, 0)), (0.22, (10, 0, 0)), (0.36, (24, 0, 0)), (0.50, (-16, 0, 0)), (0.80, (14, 0, 0)), (1.02, (-14, 0, 0)), (1.3, (8, 0, 0)), (1.6, (0, 0, 0))])
        offset(pose, "shrug-up-" + sd, [(0, 0), (0.22, -4), (0.44, 24), (0.76, 16), (1.0, 22), (1.2, 14), (1.45, 0)])
        pitch = [(0, 0), (0.24, 0), (a, 48, 130), (0.47 + 0.02 * q, 58), (0.60, 40), (b, 24), (0.76, 0), (0.86, 0), (0.98, 16), (1.10, 0), (1.6, 0)]
        lift = np.where(air, 4 * (high + (0.030 + 0.014 * q) * s) * u * (1 - u), 0.0)
        plant(body, pose, sd, pitch, None, lift)
    pose.smoothing = 0.008


def lantern_path(t):
    """Height of the lower rim while the lantern is held."""
    z0, z1 = LANTERN_Z
    return curve(t, [(0.0, z0 - 0.02), (LANTERN_HOLD, z0), (0.54, z0 - 0.018), (LANTERN_FREE, z1, 0.85), (LANTERN_FREE + LET_GO, z1 + 0.85 * LET_GO, 0.85)])


def clip_release(body, pose):
    neutral(body, pose)
    s, t = body.scale, pose.t
    b = body.char == "b"
    t0, t1 = LANTERN_HOLD, LANTERN_FREE
    z0, z1 = LANTERN_Z
    toe, up = (38.0, 0.036) if b else (20.0, 0.022)
    offset(pose, "hips-pos", [(0, (0, 0, 0)), (t0, (0, 0.040 * s, -0.072 * s)), (0.57, (0, 0.040 * s, -0.082 * s)), (t1, (0, -0.030 * s, up)),
                              (1.20, (0, -0.016 * s, up)), (1.52, (0, 0.0, -0.010)), (1.8, (0, 0, 0))])
    offset(pose, "hips", [(0, (0, 0, 0)), (t0, (4, 0, 0)), (0.57, (4, 0, 0)), (t1, (6 if b else 4, 0, 0)), (1.25, (1, 0, 0)), (1.8, (0, 0, 0))])
    offset(pose, "spine", [(0, (0, 0, 0)), (t0, (2, 0, 0)), (0.59, (2, 0, 0)), (t1, (5 if b else 3, 0, 0)), (1.28, (-3, 0, 0)), (1.8, (0, 0, 0))])
    offset(pose, "chest", [(0, (0, 0, 0)), (t0, (1, 0, 0)), (0.61, (0, 0, 0)), (t1, (4 if b else 2, 0, 0)), (1.30, (-5, 0, 0)), (1.8, (0, 0, 0))])
    offset(pose, "look", [(0, (0, 0, 0)), (0.22, (7, 0, 0)), (t0, (-5, 0, 0)), (0.62, (-9, 0, 0)), (t1, (-24, 0, 0)), (1.36, (-25, 0, 3)), (1.8, (0, 0, 0))])
    x, y = LANTERN_GRIP
    for sd in SIDES:
        g = SIGN[sd]
        offset(pose, "shrug-up-" + sd, [(0, 0), (t0, 0), (t1, 37 if b else 22), (1.3, 20 if b else 14), (1.7, 0)])
        offset(pose, "shrug-fwd-" + sd, [(0, 0), (t0, 28), (0.6, 28), (t1, 34 if b else 28), (1.3, 10), (1.7, 0)])
        held = np.stack([np.full(pose.n, g * x), np.full(pose.n, y), lantern_path(t)], -1)
        pre = curve(t, [(0.0, (g * 0.31, -0.16, z0 - 0.18 * s)), (0.22, (g * 0.26, -0.24, z0 - 0.05)), (t0, (g * x, y, z0))])
        post = curve(t, [(t1 + LET_GO, (g * x, y, float(lantern_path(np.array([t1 + LET_GO]))[0])), (g * 0.9, 0.2, 0.75)), (1.21, (g * (0.25 if b else 0.29), y + 0.07, z1 - (0.04 if b else 0.01))), (1.36, (g * (0.29 if b else 0.335), y + 0.13, z1 - (0.12 if b else 0.06))),
                         (1.58, (g * 0.35, -0.20, z1 - 0.38)), (1.8, (g * 0.31, -0.16, z0 - 0.14))])
        path = np.where((t < t0)[:, None], pre, np.where((t <= t1 + LET_GO)[:, None], held, post))
        go = window(pose, 0.22, 0.24)[:, None]
        path = np.array(neutral_hand(body, sd)["palm"]) * (1 - go) + path * go
        hand(body, pose, sd, [(0.0, 0), (0.30, 1), (1.36, 1), (1.77, 0)], path, [(t0, (g, 0.05, -0.20)), (t1, (g, -0.20, -0.42)), (1.25, (g, -0.10, -0.35)), (1.5, (g, 0.1, -0.2))],
             finger=[(0.18, (0, -0.9, -0.2)), (t0, (0.10 * g, -0.98, 0.16)), (t1, (0.10 * g, -0.70, 0.70)), (1.22, (0.45 * g, -0.45, 0.75)), (1.6, (0.1 * g, -0.8, -0.3))],
             normal=[(0.18, (-g, 0, -0.1)), (t0, (-0.60 * g, -0.10, 0.78)), (t1, (-0.62 * g, -0.45, 0.62)), (1.22, (-0.35 * g, -0.75, 0.40)), (1.6, (-g, 0, -0.2))])
        plant(body, pose, sd, [(0, 0), (0.62, 0), (t1, toe), (1.24, toe * 0.9), (1.5, 0), (1.8, 0)])
    pose.smoothing = 0.010


# ---------------------------------------------------------------- rolling the snowball

def clip_roll(body, pose):
    s, cycle, v = body.scale, 0.6, ROLL_SPEED
    t = pose.t
    stand(body, pose)
    ph = feet(body, pose, cycle, v, duty=0.62, front=0.120, strike=8, push=44, lift=[(0.35, 0.028), (0.75, 0.022)],
              inward=0.010 * s, toe_out=8, phase=0.2, start=0.7, heel_off=0.5)
    c1 = lambda p: np.cos(2 * np.pi * (ph - p))
    c2 = lambda p: np.cos(4 * np.pi * (ph - p))
    a = body.char == "a"
    pose.set("hips-pos", col(0.018 * s * c1(0.30), (0.070 if a else 0.045) * s, (-0.040 + 0.006 * c2(0.33)) * s))
    pose.set("hips", col((15 if a else 13) + 1.5 * c2(0.1), -7 * c1(0.02), -4 * c1(0.22)))
    pose.set("spine", col((10 if a else 9) + 1.2 * c2(0.15), 4 * c1(0.05), 3.0 * c1(0.26)))
    pose.set("chest", col((7 if a else 6) + 1.0 * c2(0.18), 5 * c1(0.08), 2.0 * c1(0.30)))
    pose.set("look", col(9 + 1.5 * c2(0.24), 1.5 * c1(0.12), 3.0 * c1(0.30)))
    C, R = np.array(BALL_CENTER), BALL_RADIUS
    for sd in SIDES:
        g = SIGN[sd]
        q = 0.5 if sd == "l" else 0.0
        push = curve(np.mod(ph - q, 1.0), [(0.05, -1.0), (0.60, 1.0)], 1.0)
        x = g * (0.165 + 0.006 * push)
        z = (0.225 if a else 0.190) + 0.040 * push
        y = np.sqrt(R * R - x * x - z * z)
        d = np.stack([x, y, z], -1) / R
        hand(body, pose, sd, None, C + d * R, (g * 1.0, 0.5, -0.30), finger=np.stack([-0.25 * g + 0 * z, -z, y], -1), normal=-d)
        pose.set("shrug-fwd-" + sd, 10 + 5 * push)
        pose.set("shrug-up-" + sd, 6 + 4 * push)
    pose.wind, pose.smoothing = 1.0, 0.010


# ---------------------------------------------------------------- heart and hand holding

HEART = {
    # hips x, hips z, foot pitch, hips roll, spine roll, chest roll, look roll, shoulder up, stretch, hand angle from vertical.
    # Rolls are for heart-left: negative leans away from the partner, which lifts the inner shoulder.
    "a": dict(x=0.0, z=-0.006, toe=0.0, hips=-0.5, spine=-8.0, chest=-8.0, look=-14.5, up=25.0, stretch=0.14, lean=50.0),
    "b": dict(x=0.074, z=0.030, toe=44.5, hips=-0.5, spine=-1.5, chest=-20.5, look=-17.5, up=34.5, stretch=0.20, lean=32.5),
}


def heart(body, pose, side):
    """side: the inner arm. "l" for the character on the left seen from the front."""
    stand(body, pose)
    h, s, t, T, g = HEART[body.char], body.scale, pose.t, 2.0, SIGN[side]
    o = "r" if side == "l" else "l"
    breath = curve(t, [(0.0, 0.0), (0.85, 1.0), (1.9, 0.0)], T)
    sway = curve(t, [(0.25, 1.0), (1.30, -1.0)], T)
    late = np.roll(sway, int(0.12 * motion.RATE))
    pose.add("hips-pos", col(g * (h["x"] + 0.005 * sway * s), 0.0, h["z"] + 0.003 * breath - 0.003 * np.abs(sway)))
    pose.set("hips", col(0.0, g * -2.0, g * (h["hips"] + 1.2 * sway)))
    pose.set("spine", col(-1.0 - 0.8 * breath, 0, g * (h["spine"] - 0.8 * late)))
    pose.set("chest", col(-1.0 - 1.4 * breath, 0, g * (h["chest"] - 0.8 * late)))
    pose.set("look", col(-2.0 - 1.5 * breath, g * (6.0 + 1.5 * late), g * (h["look"] + 2.2 * late)))
    pose.c["neck-share"] = 0.55
    pose.set("shrug-up-" + side, h["up"] + 0 * t)
    a = np.radians(h["lean"])
    x, y, z = HEART_TIP
    hand(body, pose, side, None, (g * x, y, z), (g * 1.0, 0.25, 0.0), finger=(g * float(np.sin(a)), 0.0, float(np.cos(a))),
         normal=(g * float(np.cos(a)), 0.0, -float(np.sin(a))), grip="tip")
    pose.set("stretch-" + side, h["stretch"] + 0 * t)
    # outer hand on the hip
    waist = np.array([-g * (body.torso_radii(0.52 * s)[0] + 0.022), -0.03 * s, 0.535 * s + h["z"] * 0.8])
    hip = waist + col(g * h["x"], 0, 0) + col(g * 0.005 * sway * s, 0, 0.003 * breath)
    hand(body, pose, o, None, hip, (-g * 1.0, 0.45, 0.10), finger=(g * 0.45, -0.75, -0.50), normal=(g * 1.0, 0.25, 0.10))
    for sd in SIDES:
        plant(body, pose, sd, np.full(pose.n, h["toe"]) + (1.5 * breath if h["toe"] else 0.0))
    pose.smoothing = 0.03


def clip_heart_left(body, pose):
    heart(body, pose, "l")


def clip_heart_right(body, pose):
    heart(body, pose, "r")


def hold(body, pose, side):
    neutral(body, pose)
    pose.one_shot = False                       # one constant pose, no way in or out
    g = SIGN[side]
    hand(body, pose, side, None, (g * HOLD[0], HOLD[1], HOLD[2]), (g * 0.7, 1.0, 0.0),
         finger=(g * 0.22, -0.30, -0.93), normal=(g * 0.80, 0.55, 0.0))


def clip_hold_left(body, pose):
    hold(body, pose, "l")


def clip_hold_right(body, pose):
    hold(body, pose, "r")


# ---------------------------------------------------------------- build

FUNCS = {
    "idle": clip_idle, "walk": clip_walk, "run": clip_run, "skate": clip_skate, "sit": clip_sit, "heart-left": clip_heart_left,
    "heart-right": clip_heart_right, "wave": clip_wave, "throw": clip_throw, "reach": clip_reach, "pull": clip_pull, "push": clip_push,
    "cheer": clip_cheer, "roll": clip_roll, "release": clip_release, "roast": clip_roast, "hold-left": clip_hold_left,
    "hold-right": clip_hold_right,
}
# contacts are already smooth and must stay exact
EXACT = ("twist-share", "foot-", "toe-", "palm-", "neck-share", "grip-")
_cache = {}


def solve(char, name):
    """Full rate solution of a clip: (body, pose, D, P, off)."""
    key = (char, name)
    if key in _cache:
        return _cache[key]
    seconds, loop = CLIPS[name]
    body = Body(char)
    pose = Pose(seconds, loop)
    pose.marks, pose.wind, pose.seat, pose.smoothing, pose.one_shot = {}, 0.0, None, 0.0, False
    pose.aside = 0.0
    FUNCS[name](body, pose)
    still = {k: np.asarray(v)[:1] for k, v in solve(char, "idle")[1].c.items() if np.ndim(v)} if pose.one_shot else {}
    win = window(pose, 0.06, 0.06) if pose.one_shot else None
    for k, v in list(pose.c.items()):
        if np.ndim(v) == 0 or len(v) != pose.n:
            continue
        if not k.startswith(EXACT):
            v = smooth(v, pose.smoothing, loop)
        if pose.one_shot and (k in still or k.startswith(("shrug", "wrist"))):
            w = win.reshape((-1,) + (1,) * (v.ndim - 1))
            v = still.get(k, 0.0) * (1 - w) + v * w
        pose.c[k] = v
    if pose.one_shot:
        for sd in SIDES:
            pose.c["ik-" + sd] = pose.get("ik-" + sd) * smoothstep(pose.t / 0.04) * smoothstep((seconds - pose.t) / 0.04)
    if seconds > 0:
        body.settle_feet(pose)
    D, P, off = body.solve(pose)
    pose.hem = {}
    if seconds > 0:
        pose.hem = motion.follow_through(body, pose, D, P, off, pose.wind, pose.seat, pose.aside)
    if pose.one_shot:                           # soft bones leave from and return to the idle pose
        _, _, Di, _, _ = solve(char, "idle")
        w = window(pose, 0.12, 0.28)
        for b in motion.SOFT:
            par = rig.PARENT[b]
            L0 = motion.tr(Di[par][0]) @ Di[b][0]
            L = motion.tr(D[par]) @ D[b]
            pose.marks[b] = motion.slerp(L0, L, w)
        for b in motion.SOFT:
            D[b] = D[rig.PARENT[b]] @ pose.marks.pop(b)
            body.reposition(D, P, off, [b])
    _cache[key] = (body, pose, D, P, off)
    return _cache[key]


def build(char, name):
    seconds, loop = CLIPS[name]
    body, pose, D, P, off = solve(char, name)
    keys = motion.sample_keys(pose, D, off)
    if name.startswith("hold-"):
        keys = {b: k for b, k in keys.items() if b in [x + "-" + name[5] for x in ("shoulder", "upper-arm", "lower-arm", "hand")]}
    return {"name": name, "seconds": seconds, "loop": loop, "keys": keys}


# ---------------------------------------------------------------- what the checks and the review images need

def targets(char):
    """clip -> [(label, side, seconds, palm position)]. nan leaves an axis free."""
    out = {"reach": [("touch", "r", REACH_AT, REACH)],
           "pull": [("%s-%s" % (lab, sd), sd, k[0], (0, ROPE_Y, k[1])) for lab, k in zip(("grab", "low"), PULL_KEYS) for sd in SIDES],
           "push": [(lab, "r", k[0], k[1]) for lab, k in zip(("touch", "full"), PUSH_KEYS)],
           "release": [("%s-%s" % (lab, sd), sd, k, (SIGN[sd] * LANTERN_GRIP[0], LANTERN_GRIP[1], z)) for lab, k, z in
                       (("hold", LANTERN_HOLD, LANTERN_Z[0]), ("free", LANTERN_FREE, LANTERN_Z[1])) for sd in SIDES]}
    return out


def stick(char):
    """Marshmallow stick in the bind space of hand-r: (handle end, direction), Blender axes."""
    b = Body(char)
    p = b.palm["r"]
    f = motion.unit(p["tip"] - b.head["hand-r"])
    n = motion.unit(p["normal"] - (p["normal"] @ f) * f)
    return p["surface"] + n * 0.012 - f * 0.070 * b.scale, f


def props(char, name, t, view, i):
    """Simple shapes for the review sheets."""
    if name == "roll":
        return [dict(kind="ring", center=BALL_CENTER, radius=BALL_RADIUS)]
    if name == "pull":
        return [dict(kind="rod", a=(0, ROPE_Y, 0.55), b=(0, ROPE_Y, 1.55), radius=0.010, color=(0.75, 0.6, 0.35))]
    if name == "push":
        return [dict(kind="rod", a=(-0.05, -0.43, 0.90), b=(0.05, -0.43, 0.90), radius=0.018, color=(0.8, 0.3, 0.2))]
    if name == "reach":
        return [dict(kind="sphere", center=(REACH[0], REACH[1] - 0.05, REACH[2] - 0.06), radius=0.04, color=(0.9, 0.7, 0.2))]
    if name == "release" and LANTERN_HOLD - 1e-6 <= t < LANTERN_FREE + 0.02:
        z = float(lantern_path(np.array([min(t, LANTERN_FREE)]))[0]) + max(0.0, t - LANTERN_FREE) * 0.6
        return [dict(kind="rod", a=(0, LANTERN_Y, z), b=(0, LANTERN_Y, z + LANTERN_HEIGHT), radius=LANTERN_RADIUS - 0.02,
                     **{"radius-b": LANTERN_RADIUS - 0.03}, color=(0.95, 0.65, 0.3))]
    if name in ("sit", "roast"):
        out = [dict(kind="bench", color=(0.45, 0.32, 0.22), **BENCH)]
        if name == "roast":
            a, d = stick(char)
            p = view.carry("hand-r", a)[i]
            q = view.carry("hand-r", a + d * STICK_LENGTH)[i]
            out.append(dict(kind="rod", a=tuple(p), b=tuple(q), radius=0.008, color=(0.5, 0.35, 0.2)))
        return out
    return []
