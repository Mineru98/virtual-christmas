"""Builds character-b: mesh, UVs, textures, weights and morph targets.

    Blender -b --factory-startup -P character-b.py -- [--root DIR] [--glb FILE] [--clay] [--samples 192]

--root   output folder, default is the folder of this script
--glb    also writes a test GLB without clips
--clay   shape only: skips the textures and the occlusion bake
"""
import importlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
cc = importlib.import_module("character-common")
tx = importlib.import_module("character-textures")
ms = importlib.import_module("character-mesh")
ct = importlib.import_module("character-coat")
rig = importlib.import_module("character-rig")
ca = importlib.import_module("character-a")                     # face, eye and boot panels are the same

CHAR = "b"
SIZE, PAD = 1024, ca.PAD
SKIN, HAIR, NAVY, RED, WHITE = "#F1C8A6", "#4B3026", "#27466B", "#B4303B", "#EEF2F6"
TIGHTS, BOOT, SOLE, WOOD, TAB = "#3B3140", "#8A5A3C", "#2B1D16", "#E7D3B5", "#5E3B28"

KNIT = {"beanie": (14, 29, 14.3, 11.6), "beanie-cuff": (18, 14, 12.6, 10.6), "scarf": (12, 23, 15.5, 12.0), "mitten": (16, 17, 13.0, 10.4)}
ISL = {n: (c * w, r * h) for n, (c, r, w, h) in KNIT.items()}
ISL.update({"face": (262, 282), "eye": (40, 48), "hair": (150, 250), "locks": (228, 350), "fur": (110, 110), "tuft-a": (60, 66),
            "tuft-b": (60, 66), "edge-a": (62, 40), "edge-b": (62, 40), "coat": (214, 400), "placket": (50, 330), "sleeve": (196, 280),
            "rib": (160, 104), "boot-cuff": (110, 90), "trousers": (120, 190), "boot": (230, 176), "sole": (230, 44), "tread": (70, 186),
            "fringe": (18, 60), "wood": (70, 34), "leather": (38, 34), "cord": (12, 30)})
LOCKS = [(57 * j + 3, 57 * j + 54, 0, 350) for j in range(4)]


def build(b):
    D, J, T = rig.dims(CHAR), rig.joints(CHAR), rig.tails(CHAR)
    k = rig.BODY_SCALE[CHAR]
    hd, eye, mouth = D["head"], D["eye"], D["mouth"]
    cz, chin = hd["z"], hd["chin"]
    top = cz + (cz - chin)
    surf = ms.head(b, hd["rx"], hd["ry"], cz, chin, top, (eye["x"], eye["z"]), D["nose"]["z"],
                   (mouth["rx"], mouth["z-end"], mouth["z-mid"]), (D["blush"]["x"], D["blush"]["z"]), *ISL["face"], hide_z=cz + 0.036)
    ms.eyes(b, surf, eye["x"], eye["z"], eye["rx"], eye["rz"], ISL["eye"])
    ct.trim_head(b, 84)
    ct.lashes(b, surf, eye["x"], eye["z"], eye["rx"], eye["rz"], ISL["eye"])
    bare = lambda a, z: ms.head_surface(a, z, hd["rx"], hd["ry"], cz, chin, top)

    bn, bc = D["beanie"], D["beanie-cuff"]
    ms.beanie(b, bc["rx"], bc["ry"], bc["z0"], bc["z1"], (bn["rx"], bn["ry"]), bn["top"], (ISL["beanie"], ISL["beanie-cuff"]),
              cols=48, dome_rows=6, seed=8)
    pp = D["pompom"]
    ms.pompom(b, (0, 0.004, pp["z"] - 0.0092), pp["r"], ISL["fur"], {n: ISL[n] for n in ("tuft-a", "tuft-b")}, cards=68, core=(12, 5), seed=15)

    # coat
    S, E = np.array(J["upper-arm-l"]), np.array(J["lower-arm-l"])
    d = ms.unit(E - S)
    n = ms.unit(np.cross((0, -1, 0), d))
    n = n if n[2] > 0 else -n
    arm = (S, d, n)
    hem = [h + s for h in ("hem-front", "hem-side", "hem-back") for s in ("-l", "-r")]
    table = [(0.300, .243, .206, .206), (0.343, .239, .202, .202), (0.420, .219, .183, .182), (0.500, .200, .165, .163), (0.580, .183, .148, .145),
             (0.660, .168, .133, .130), (0.720, .160, .124, .121), (0.760, .147, .111, .106), (0.785, .122, .096, .092), (0.810, .086, .077, .075)]
    zr = [0.343, 0.390, 0.440, 0.490, 0.540, 0.585, 0.630, 0.664, 0.696, 0.7275, 0.7576, 0.802]
    hd_ = D["torso-hem"]
    loops, near, body = ct.coat(b, table, zr, hd_["z-side"] - hd_["z-front"], arm, ISL["coat"], J, hem, scale=k, hole=(6, 11))
    edge = {n_: ISL[n_] for n_ in ("edge-a", "edge-b")}
    for s in (1, -1):
        first = b.count
        ms.sleeve(b, s, loops[s], J, D["arm"]["r"], D["arm"]["cuff"] + 0.003, (ISL["sleeve"], (ISL["rib"][0], ISL["rib"][1])), scale=k)
        P, W, _ = b.arrays()
        ring_ = np.arange(first, b.count)
        cuffs = sorted({i for f, p in zip(b.faces, b.part) if p == ms.PARTS["sleeve-cuff"] for i in f if i >= first})
        H = np.array(J["hand-l"]) * ms.vec(s, 1, 1)
        da = ms.unit(H - np.array(J["lower-arm-l"]) * ms.vec(s, 1, 1))
        cu = np.array(cuffs)
        along = (P[cu] - H) @ da
        rad = np.linalg.norm(P[cu] - H - along[:, None] * da, axis=1)
        m = 18
        rows = cu[:7 * m].reshape(7, m)
        for r_, sg, seed in ((4, 1.0, 21), (1, -1.0, 23)):
            L = P[rows[r_]]
            o = ms.unit(L - L.mean(0))
            ct.cuff_fringe(b, L, o, np.repeat(da[None] * sg, m, 0), W[rows[r_]], 0.020 if sg > 0 else 0.015, edge, "sleeve-cuff", seed + s)
        first = b.count
        ms.mitten(b, s, J, T["hand-l"], 0.069 * k, 0.057 * k, ISL["mitten"], (0.074 * k, 0.0255 * k), scale=k, cols=14)
        ct.mitten_neck(b, np.arange(first, first + 14), s, J, 0.034, ISL["mitten"], k)
    b.relax(near, 3, 0.45)
    ct.fur_hem(b, body[0], hd_["rim"], arm, J, hem, ISL["rib"], edge, (0, 0.005, J["upper-leg-l"][2] - 0.020), scale=k)
    front = ms.front_depth(b, body)
    ct.placket(b, front, -0.024, 0.030, [0.325, 0.36, 0.41, 0.46, 0.51, 0.56, 0.62, 0.68, 0.735, 0.785], arm, J, hem, ISL["placket"], k)
    for z in D["buttons"]["z"]:
        ct.toggle(b, front, z, arm, J, hem, {n_: ISL[n_] for n_ in ("wood", "leather", "cord")}, k)

    # scarf
    sr = D["scarf-ring"]
    zc = lambda f: sr["z0"] + f * (sr["z1"] - sr["z0"])
    ms.scarf_ring(b, [
        dict(rx=sr["rx"], front=0.172 * k, back=0.170 * k, z=(zc(0.20), zc(0.30), zc(0.33)), height=0.066 * k, thick=0.058 * k, phase=0.6,
             u=(0.0, 0.93), neck=(0.10, 0.25), tilt=0.006, **{"from": -150}, knot=0.55, lean=-0.4),
        dict(rx=sr["rx"] - 0.007, front=0.160 * k, back=0.166 * k, z=(zc(0.46), zc(0.68), zc(0.80)), height=0.068 * k, thick=0.060 * k, phase=2.4,
             u=(0.0, 0.93), neck=(0.30, 0.60), tilt=-0.010, knot=0.60, lean=0.6),
    ], ISL["scarf"], cols=28, pts=7)
    ms.neck_plug(b, (0, 0.004, zc(0.77)), 0.164 * k, 0.140 * k, ISL["scarf"], {"chest": 0.6, "neck": 0.4})
    ms.scarf_floor(b, (0, 0.004), 0.168 * k, 0.146 * k, 0.144 * k, (zc(0.20), zc(0.30), zc(0.33)), {"chest": 0.85, "neck": 0.15})
    ms.scarf_knot(b, (0.099 * k, -0.154 * k, 0.8095), (0.052 * k, 0.044 * k, 0.040 * k), -0.25, ISL["scarf"], {"chest": 0.70, "neck": 0.12, "scarf-1": 0.18})
    path, slope = [(0.099 * k, -0.164 * k, 0.8145), (0.103 * k, -0.171 * k, 0.7785)], [0.15, 0.25]
    for x, z in ((0.1025, 0.741), (0.1060, 0.698), (0.1080, 0.639), (0.1095, 0.585)):
        path.append((x, front(x, z) - 0.022 - 0.015 * max(0.0, (z - 0.698) / 0.043), z))
        slope.append(0.62 * (front(x + 0.032, z) - front(x - 0.032, z)) / 0.064)
    b.fringe_island = ISL["fringe"]
    ms.scarf_tail(b, path, ([0, 0.2, 0.45, 0.75, 1], [0.058, 0.075, 0.097, 0.108, 0.112]), 0.020, ISL["scarf"], (0.02, 0.62), 0.98,
                  ["scarf-1", "scarf-2", "scarf-3"], [0.118, 0.196], fringe=8, fringe_len=0.046, rows=8, slope=slope)

    # legs
    zl = np.array([0.480, 0.408, 0.370, 0.330, 0.290, 0.262, 0.235, 0.205, 0.172]) * k
    first = b.count
    ms.trousers(b, J, D["leg"]["r"], (0.172 * k, 0.128 * k), 0.480 * k, 0.408 * k, 0.172 * k, ISL["trousers"], scale=k, rows_leg=list(zl[::-1]))
    ct.slim_legs(b, first, J["upper-leg-l"][0], [(0.150, .0540), (0.190, .0545), (0.215, .0520), (0.250, .0525), (0.305, .0560)])
    bt, bk = D["boot"], D["boot-cuff"]
    for s in (1, -1):
        P, W = ms.boot(b, s, J, bt["rx"], bt["y0"], bt["y1"], bt["sole"], (bk["z0"], bk["z1"], bk["rx"]), 0.066 * k,
                       {"boot": ISL["boot"], "sole": ISL["sole"], "tread": ISL["tread"], "cuff": ISL["boot-cuff"]}, scale=k, cols=16)
        for r_, sg in ((1, -1.0), (4, 1.0)):
            o = (P[r_] - P[r_].mean(0)) * ms.vec(1, 1, 0)
            order = np.arange(16) if s > 0 else np.arange(15, -1, -1)
            ct.cuff_fringe(b, P[r_][order], o[order], np.repeat(ms.vec(0, 0, sg)[None], 16, 0), W[r_][order], 0.020 if sg < 0 else 0.015, edge, "boot-cuff", 40 + s)

    # hair
    hair = ct.LongHair(bare, cz, J,
                       width=[(1.02, .238), (0.85, .240), (0.76, .237), (0.66, .224), (0.56, .200)],
                       back=[(1.02, .226), (0.85, .214), (0.76, .209), (0.66, .214), (0.56, .212)],
                       edge=[(1.02, .050), (0.85, .085), (0.76, .102), (0.66, .116), (0.56, .128)],
                       front=[(1.02, .238, .030, .195, -.105), (0.85, .232, .010, .186, -.096), (0.78, .222, -.030, .180, -.100), (0.70, .206, -.066, .168, -.112)])
    hide = cz + 0.036
    hair.shell(b, hide, 0.778, 0.583, 0.728, ISL["hair"], LOCKS)
    rng = np.random.default_rng(31)
    # seven broad locks, every second one lies deeper; they swing a little and gather at the ends
    for i in range(7):
        a = 180 + (i - 3) * 23.0 + rng.uniform(-2.5, 2.5)
        e = 180 + (a - 180) * 0.90 + rng.uniform(-3, 3)
        sway = (-1) ** i * rng.uniform(2.0, 4.0)
        up = 0.009 * (i % 2)
        hair.strand(b, [a, a + sway, a - sway * 0.6, e], [hide, 0.935, 0.76, 0.572 + rng.uniform(-0.014, 0.014) - 0.004 * abs(i - 3)],
                    [0.001, 0.004 + up, 0.006 + up, up * 0.4], 0.104 - 0.010 * (i % 2), 0.0165, LOCKS[i % 4], 8, taper=0.46)
    # finer ones on top, of uneven length
    for i, (off, z, w) in enumerate(((-58, 0.690, .046), (-36, 0.625, .040), (-11, 0.665, .050), (13, 0.610, .036), (33, 0.680, .050), (57, 0.640, .042))):
        a = 180 + off
        e = a + rng.uniform(-9, 9)
        hair.strand(b, [a, a + rng.uniform(-3, 3), (a + e) / 2, e], [hide, 0.94, 0.80, z], [0.010, 0.019, 0.021, 0.008], w, 0.0095, LOCKS[(i * 3 + 1) % 4], 7, taper=0.6)
    for s in (1, -1):                                           # beside the face, over and behind the shoulders
        q = lambda v: v if s > 0 else 360 - v
        for a, e, z, w, l, m in ((86, 88, 0.745, 0.060, 0.003, 6), (70, 73, 0.717, 0.056, 0.000, 7), (79, 79, 0.775, 0.036, 0.012, 6),
                                 (97, 93, 0.772, 0.076, 0.012, 7), (107, 103, 0.690, 0.070, 0.010, 7)):
            hair.strand(b, [q(a), q(a), q((a + e) / 2), q(e)], [hide, 0.96, 0.86, z], [l, l + 0.003, l + 0.003, l], w, 0.0085, LOCKS[int(a) % 4], m, taper=0.72 if a > 90 else 0.5)
    # fringe swept to one side
    for a0, a1, z, w, l in ((-4, -26, 1.034, 0.066, 0.000), (-16, -44, 1.016, 0.066, 0.002), (-28, -57, 0.990, 0.060, 0.004), (12, -8, 1.046, 0.062, 0.003),
                            (24, 42, 1.032, 0.058, 0.001), (36, 58, 1.000, 0.058, 0.004)):
        hair.strand(b, [a0 - (a1 - a0) * 0.45, a1], [hide + 0.024, z], [l - 0.010, l - 0.012], w, 0.0045, (LOCKS[(a0 + 40) % 4][0], LOCKS[(a0 + 40) % 4][1], 0, 170), 4, taper=0.35)
    return b


# ---------------------------------------------------------------- textures

class Scaled:
    """Lets the panel painters of character-a read positions in the size of character-a."""

    def __init__(self, b, k):
        self.b, self.k, self.boot_uv = b, k, b.boot_uv

    def raster(self, *a):
        p, known = self.b.raster(*a)
        return p / self.k, known


def panels(b):
    D = rig.dims(CHAR)
    k = rig.BODY_SCALE[CHAR]
    out = {}

    def knit(name, fn, colors, seed, **kw):
        c, r, w, h = KNIT[name]
        out[name] = fn(c, r, w, h, PAD, colors, seed, **kw)
        return out[name]
    ct.white(knit("beanie", tx.rib, {0: WHITE}, 4, macro=ca.ripple(*ISL["beanie"], 2.0, 4, 2, 63)), WHITE, floor=0.22)
    ct.white(knit("beanie-cuff", tx.rib, {0: WHITE}, 5), WHITE, floor=0.22)
    knit("scarf", tx.rib, {0: NAVY}, 6, period=KNIT["scarf"][1]).tone(NAVY)
    knit("mitten", tx.stockinette, {0: NAVY}, 7).tone(NAVY)
    out["face"] = ca.face_panel(b, *ISL["face"], D)
    out["eye"] = ca.eye_panel(*ISL["eye"])
    out["hair"] = ct.silk_hair(*ISL["hair"], PAD, HAIR, 8, count=1500, solid=True).tone(HAIR)
    lw, lh = ISL["locks"]
    lk = tx.flat(lw, lh, PAD, HAIR)
    lk.alpha[:] = 0
    for j, (u0, u1, v0, v1) in enumerate(LOCKS):
        q = ct.silk_hair(u1 - u0, v1, 3, HAIR, 20 + j, count=560, tips=(0.26, 0.20, 0.30, 0.23)[j], wave=0.06)
        y0, x0 = PAD - 3, PAD + u0 - 3
        s = (slice(y0, y0 + q.color.shape[0]), slice(x0, x0 + q.color.shape[1]))
        for a in ("color", "normal", "rough", "ao", "alpha"):
            getattr(lk, a)[s] = getattr(q, a)
        lk.alpha[y0 + q.color.shape[0]:, s[1]] = q.alpha[-1]
    lk.tone(HAIR, lk.alpha > 0.5)
    v = np.linspace(0, 1, lk.ao.shape[0])[:, None]
    lk.ao *= 1 - 0.45 * cc.smooth(v, 0.90, 1.0)                  # below the rim of the hat
    out["locks"] = lk
    for n in ("hair", "locks"):
        out[n].rough = np.clip(out[n].rough, 0.50, 0.65)
    out["fur"] = tx.fur_tile(*ISL["fur"], PAD, RED, 9, length=13, clump=8, density=1.0, r=0.46).tone(RED)
    for j, n in enumerate(("tuft-a", "tuft-b")):
        t = tx.fur_card(*ISL[n], PAD, RED, 30 + j)
        out[n] = t.tone(RED, t.alpha > 0.5)
    for j, n in enumerate(("edge-a", "edge-b")):
        out[n] = ct.white(tx.fur_card(*ISL[n], PAD, WHITE, 50 + j, count=190, spread=0.4), WHITE, level=60)
    out["rib"] = ct.white(ct.fur_band(*ISL["rib"], PAD, WHITE, 12), WHITE, level=62, floor=0.52)
    out["boot-cuff"] = ct.white(ct.fur_band(*ISL["boot-cuff"], PAD, WHITE, 13), WHITE, level=62, floor=0.52)
    cw, ch = ISL["coat"]
    out["coat"] = ct.felt(cw, ch, PAD, RED, 1, seams=[[(cw, -9), (cw, ch + 9)], [(cw * 0.50, -9), (cw * 0.52, ch * 0.5), (cw * 0.60, ch * 0.80)],
                                                      [(-9, ch * 0.80), (cw + 9, ch * 0.80)]]).tone(RED)
    sw, sh = ISL["sleeve"]
    out["sleeve"] = ct.felt(sw, sh, PAD, RED, 2, seams=[[(sw, -9), (sw, sh + 9)], [(-9, sh - 3), (sw + 9, sh - 3)]], macro=ca.ripple(sw, sh, 3.0, 7, 3, 62)).tone(RED)
    pw, ph = ISL["placket"]
    out["placket"] = ct.felt(pw, ph, PAD, RED, 3, seams=[[(pw * 0.80, -9), (pw * 0.80, ph + 9)]]).tone(RED)
    out["trousers"] = ct.fine_rib(*ISL["trousers"], PAD, TIGHTS, 10).tone(TIGHTS)
    out["boot"] = ca.boot_panel(Scaled(b, k), *ISL["boot"]).tone(BOOT)
    out["sole"] = tx.rubber(*ISL["sole"], PAD, SOLE, 12).tone(SOLE)
    out["tread"] = tx.rubber(*ISL["tread"], PAD, SOLE, 13, lugs=12).tone(SOLE)
    out["fringe"] = tx.yarn_end(*ISL["fringe"], PAD, NAVY, 14).tone(NAVY)
    out["wood"] = ct.wood(*ISL["wood"], PAD, WOOD, 15).tone(WOOD)
    w, h = ISL["leather"]
    lt = tx.leather(w, h, PAD, TAB, 16, grain=4.0, rough=0.66).tone(TAB)
    out["leather"] = tx.stitches(lt, [(w * .16, h * .16), (w * .60, h * .12), (w * .84, h * .34), (w * .84, h * .66), (w * .60, h * .88), (w * .16, h * .84), (w * .16, h * .16)],
                                 "#C9A77C", length=3.4, gap=2.2, r=0.7)
    out["cord"] = tx.yarn_end(*ISL["cord"], PAD, TAB, 17).tone(TAB)
    return out


def main():
    import bpy
    o = cc.args({"root": cc.HERE, "glb": "", "clay": False, "samples": 192})
    t0 = time.time()
    files = cc.paths(os.path.abspath(o["root"]), CHAR)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    b = build(ms.Builder(rig.BONES))
    for p in ms.PARTS:
        print("part %-12s %5d" % (p, b.triangles(p)))
    print("triangles", b.triangles())
    rects, used = tx.pack({n: (w + 2 * PAD, h + 2 * PAD) for n, (w, h) in ISL.items()}, SIZE)
    print("atlas height used", used)
    atlas = tx.Atlas(SIZE)
    if not o["clay"]:
        for n, p in panels(b).items():
            atlas.paste(p, *rects[n][:2])
    os.makedirs(files["textures"], exist_ok=True)
    print("textures %.1f s" % (time.time() - t0))
    arm = rig.build_armature(CHAR)
    obj = b.to_object("character-%s-body" % CHAR, arm, bpy.data.materials.new("stand-in"), rects, SIZE, PAD)
    ao = None
    if not o["clay"]:
        rep = np.array(b.rep)
        hidden = np.array([i.startswith(("tuft", "edge")) or i in ("eye", "locks") for i in b.island])
        a, c = cc.bake_occlusion(obj, [(rep & 1) > 0, (rep & 2) > 0], hidden, SIZE, o["samples"], 0.20)
        ao = np.nanmean(np.stack([np.where(np.isnan(a), c, a), np.where(np.isnan(c), a, c)]), axis=0)
        # front and back of the coat share their texels: neither the placket nor the hair may leave a shadow on the other side
        x, y, w, h = rects["coat"]
        s = (slice(y, y + h), slice(x, x + w))
        ao[s] = np.fmax(a[s], c[s])
        ao = np.where(np.isnan(ao), 1, ao)
        ao = 0.12 + 0.88 * cc.blur(ao, 1.0) ** 0.70              # keep some sky light in the folds
        # islands that several parts share: keep only the part of the shading that suits all of them
        for name, keep in (("scarf", 0.45), ("mitten", 0.40), ("rib", 0.45), ("coat", 0.75), ("hair", 0.60)):
            x, y, w, h = rects[name]
            s = (slice(y, y + h), slice(x, x + w))
            shade = ao[s].mean(axis=0, keepdims=True) if name == "scarf" else ao[s]
            ao[s] = 1 - keep * (1 - shade)
        print("occlusion %.1f s" % (time.time() - t0))
    atlas.save(files["color"], files["normal"], files["orm"], ao)
    images = {}
    for n in ("color", "normal", "orm"):
        im = bpy.data.images.load(files[n])
        im.name = "character-%s-%s" % (CHAR, n)
        im.colorspace_settings.name = "sRGB" if n == "color" else "Non-Color"
        images[n] = im
    mat = cc.make_material("character-" + CHAR, images)
    old = obj.data.materials[0]
    obj.data.materials[0] = mat
    bpy.data.materials.remove(old)
    tmp = files["blend"][:-6] + "-tmp.blend"
    bpy.ops.wm.save_as_mainfile(filepath=tmp, compress=True, relative_remap=True)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_as_mainfile(filepath=tmp, compress=True)
    os.replace(tmp, files["blend"])
    if os.path.exists(tmp + "1"):
        os.remove(tmp + "1")
    if o["glb"]:
        cc.export_glb(arm, [obj], os.path.abspath(o["glb"]))
    P = np.array([v.co[:] for v in obj.data.vertices])
    print("height %.4f" % P[:, 2].max())
    print("done %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
