"""Builds character-a: mesh, UVs, textures, weights and morph targets.

    Blender -b --factory-startup -P character-a.py -- [--root DIR] [--glb FILE] [--clay] [--samples 256]

--root   output folder, default is the folder of this script
--glb    also writes a test GLB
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
rig = importlib.import_module("character-rig")

CHAR = "a"
SIZE, PAD = 1024, 5
SKIN, HAIR, NAVY, RED, WHITE = "#F1C8A6", "#33251F", "#27466B", "#B4303B", "#EEF2F6"
PINK, GREY, PANTS, BOOT, FLEECE, SOLE = "#E0656C", "#6F7C8D", "#2A3342", "#6A452E", "#8A5A3C", "#2B1D16"

# islands: name -> size in texels without padding. Knits: columns x stitch width, rows x stitch height.
KNIT = {
    "sweater": (30, 66, 11.0, 8.4), "rib": (30, 11, 11.0, 9.2), "sleeve": (24, 44, 10.0, 7.6),
    "beanie": (14, 29, 14.3, 11.6), "beanie-cuff": (18, 14, 12.6, 10.6), "scarf": (12, 23, 15.5, 12.0),
    "mitten": (16, 17, 13.0, 10.4),
}
ISL = {n: (c * w, r * h) for n, (c, r, w, h) in KNIT.items()}
ISL.update({"face": (262, 282), "ear": (44, 44), "eye": (40, 48), "hair": (150, 190), "locks": (224, 170), "fur": (128, 128),
            "tuft-a": (64, 70), "tuft-b": (64, 70), "tuft-c": (64, 70), "trousers": (170, 300), "boot": (250, 190),
            "boot-cuff": (130, 110), "sole": (250, 46), "tread": (74, 200), "fringe": (18, 60)})
LOCKS = [(56 * j + 3, 56 * j + 53, 0, 170) for j in range(4)]
RIB_HEM = 62.0
CUFF_COLS = 22


def build(b):
    D, J, T = rig.dims(CHAR), rig.joints(CHAR), rig.tails(CHAR)
    k = rig.BODY_SCALE[CHAR]
    hd, eye, mouth = D["head"], D["eye"], D["mouth"]
    cz, chin = hd["z"], hd["chin"]
    top = cz + (cz - chin)
    surf = ms.head(b, hd["rx"], hd["ry"], cz, chin, top, (eye["x"], eye["z"]), D["nose"]["z"],
                   (mouth["rx"], mouth["z-end"], mouth["z-mid"]), (D["blush"]["x"], D["blush"]["z"]), *ISL["face"], hide_z=cz + 0.036)
    ms.eyes(b, surf, eye["x"], eye["z"], eye["rx"], eye["rz"], ISL["eye"])
    ms.ears(b, D["ear"]["x"] + 0.004, 0.004, D["ear"]["z"], D["ear"]["r"], ISL["ear"])
    bare = lambda a, z: ms.head_surface(a, z, hd["rx"], hd["ry"], cz, chin, top)
    ms.short_hair(b, bare, cz, cz + 0.036, 0.930, {"hair": ISL["hair"], "locks": LOCKS})

    bn, bc = D["beanie"], D["beanie-cuff"]
    ms.beanie(b, bc["rx"], bc["ry"], bc["z0"], bc["z1"], (bn["rx"], bn["ry"]), bn["top"], (ISL["beanie"], ISL["beanie-cuff"]))
    pp = D["pompom"]
    # lowered so that the tips of the tufts, not the core, end at the height of the character
    ms.pompom(b, (0, 0.004, pp["z"] - 0.0066), pp["r"], ISL["fur"], {n: ISL[n] for n in ("tuft-a", "tuft-b", "tuft-c")})

    # torso
    S, E = np.array(J["upper-arm-l"]), np.array(J["lower-arm-l"])
    d = ms.unit(E - S)
    n = ms.unit(np.cross((0, -1, 0), d))
    n = n if n[2] > 0 else -n
    arm = (S, d, n)
    hem = [h + s for h in ("hem-front", "hem-side", "hem-back") for s in ("-l", "-r")]
    table = [(0.36, .198, .152, .150), (0.400, .200, .154, .152), (0.436, .198, .152, .150), (0.456, .206, .162, .158), (0.485, .211, .169, .163),
             (0.530, .208, .167, .159), (0.600, .198, .156, .149), (0.690, .188, .146, .140), (0.760, .181, .138, .131),
             (0.810, .173, .128, .122), (0.845, .150, .113, .108), (0.868, .122, .098, .095), (0.888, .094, .084, .082)]
    zr = [0.400, 0.4075, 0.432, 0.456, 0.480, 0.508, 0.540, 0.575, 0.612, 0.650, 0.690, 0.727, 0.762, 0.797, 0.830, 0.879]
    # front 0 .. back 1 around the half body, height, end point, width, height of the ridge, side
    lines = [(0.30, 0.55, 0.62, 0.50, 0.022, 0.0120), (0.62, 0.60, 0.92, 0.545, 0.024, 0.0110), (0.05, 0.500, 0.34, 0.482, 0.020, 0.0085),
             (0.70, 0.500, 1.00, 0.478, 0.020, 0.0085), (0.36, 0.66, 0.20, 0.56, 0.022, 0.0100, 1), (0.40, 0.67, 0.28, 0.55, 0.022, 0.0095, -1),
             (0.62, 0.69, 0.78, 0.60, 0.022, 0.0100, 1), (0.60, 0.675, 0.74, 0.575, 0.022, 0.0105, -1), (0.42, 0.592, 0.56, 0.580, 0.016, -0.0080),
             (0.85, 0.80, 0.68, 0.74, 0.020, 0.0045), (0.10, 0.53, 0.30, 0.56, 0.015, -0.0045)]
    lines = [f[:5] + (f[5] * 1.45,) + f[6:] for f in lines]
    hd_ = D["torso-hem"]
    loops, near, body = ms.sweater(b, table, zr, hd_["z-side"] - hd_["z-front"], 3, arm,
                                   (ISL["sweater"], (ISL["rib"][0], RIB_HEM)), J, hem, fold_lines=lines, scale=k)
    for s in (1, -1):
        ms.sleeve(b, s, loops[s], J, D["arm"]["r"], D["arm"]["cuff"],
                  (ISL["sleeve"], (CUFF_COLS * KNIT["rib"][2], ISL["rib"][1])), scale=k)
        ms.mitten(b, s, J, T["hand-l"], 0.069 * k, 0.057 * k, ISL["mitten"], (0.074 * k, 0.0255 * k), scale=k)
    b.relax(near, 3, 0.45)
    cuffs = [i for f, p in zip(b.faces, b.part) if p == ms.PARTS["sleeve"] for i in f]
    b.relax(sorted(set(cuffs) - set(int(v) for v in near) - set(b.sleeve_end)), 1, 0.35)

    b.relax(body[4:9], 2, 0.45)

    # scarf: front hangs below the chin, back rises to the nape
    sr = D["scarf-ring"]
    zc = lambda f: sr["z0"] + f * (sr["z1"] - sr["z0"])
    ms.scarf_ring(b, [
        dict(rx=sr["rx"], front=0.172, back=0.170, z=(zc(0.20), zc(0.30), zc(0.33)), height=0.066, thick=0.058, phase=0.6, u=(0.0, 0.93),
             neck=(0.10, 0.25), tilt=0.006, **{"from": -150}, knot=0.55, lean=-0.4),
        dict(rx=sr["rx"] - 0.007, front=0.160, back=0.166, z=(zc(0.46), zc(0.68), zc(0.80)), height=0.068, thick=0.060, phase=2.4, u=(0.0, 0.93),
             neck=(0.30, 0.60), tilt=-0.010, knot=0.60, lean=0.6),
    ], ISL["scarf"])
    ms.neck_plug(b, (0, 0.004, zc(0.77)), 0.164, 0.140, ISL["scarf"], {"chest": 0.6, "neck": 0.4})
    ms.scarf_floor(b, (0, 0.004), 0.168, 0.146, 0.144, (zc(0.20), zc(0.30), zc(0.33)), {"chest": 0.85, "neck": 0.15})
    ms.scarf_knot(b, (0.099, -0.154, 0.886), (0.052, 0.044, 0.040), -0.25, ISL["scarf"], {"chest": 0.70, "neck": 0.12, "scarf-1": 0.18})
    front = ms.front_depth(b, body)
    path, slope = [(0.099, -0.164, 0.892), (0.104, -0.171, 0.853)], [0.15, 0.25]
    for x, z in ((0.110, 0.812), (0.1155, 0.765), (0.1185, 0.700), (0.1205, 0.640)):
        path.append((x, front(x, z) - 0.024 - 0.017 * max(0.0, (z - 0.765) / 0.047), z))
        slope.append(0.62 * (front(x + 0.035, z) - front(x - 0.035, z)) / 0.070)
    b.fringe_island = ISL["fringe"]
    ms.scarf_tail(b, path, ([0, 0.2, 0.45, 0.75, 1], [0.064, 0.082, 0.106, 0.119, 0.123]), 0.022, ISL["scarf"], (0.02, 0.62), 0.98,
                  ["scarf-1", "scarf-2", "scarf-3"], [0.130, 0.215], fringe=8, fringe_len=0.050, rows=8, slope=slope)

    # legs
    zl = [0.500, 0.450, 0.408, 0.378, 0.345, 0.312, 0.284, 0.262, 0.240, 0.222, 0.205, 0.172]
    ms.trousers(b, J, D["leg"]["r"], (0.172, 0.128), 0.500, 0.408, 0.172, ISL["trousers"], scale=k, rows_leg=zl[::-1])
    bt, bk = D["boot"], D["boot-cuff"]
    b.fur_loops = []
    for s in (1, -1):
        b.fur_loops.append(ms.boot(b, s, J, bt["rx"], bt["y0"], bt["y1"], bt["sole"], (bk["z0"], bk["z1"], bk["rx"]), 0.066 * k,
                                   {"boot": ISL["boot"], "sole": ISL["sole"], "tread": ISL["tread"], "cuff": ISL["boot-cuff"]}, scale=k))
    return b


# ---------------------------------------------------------------- textures

def nordic(row0):
    """Colour of a stitch: two dashed lines and a band of lozenges around row0. Keys 0 ground, 1 white, 2 pink."""
    half = [0, 0, 1, 1, 2, 2, 2, 1, 1, 0, 0]

    def pick(c, r):
        c = np.abs(c)
        i = r - row0 + 5
        idx = np.zeros(len(c), int)
        w = np.where((i >= 0) & (i < 11), np.array(half)[np.clip(i, 0, 10)], -1)
        d = np.abs(np.mod(c + 3, 6) - 3)
        odd = np.floor((c + 3) / 6).astype(int) % 2
        idx = np.where(d <= w, np.where(odd == 0, 2, 1), idx)
        dash = ((r == row0 - 10) | (r == row0 + 10)) & (np.mod(c, 3) != 1)
        return np.where(dash, 1, idx)
    return pick


def ripple(w, h, amp, cy, cx, seed, dirx=1.0):
    """Small cloth wrinkles as extra height in texels."""
    H, W = int(np.ceil(h) + 2 * PAD), int(np.ceil(w) + 2 * PAD)
    n = cc.fbm(H, W, cy, cx, 2, seed)
    return amp * (1 - np.abs(n) * 1.6)


def face_panel(b, w, h, D, seed=31):
    p = tx.skin(w, h, PAD, SKIN, seed)
    P, known = b.raster("face", w, h, PAD, 1)
    x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
    fr = cc.smooth(y, 0.02, -0.04)

    def mix(mask, color, amount):
        m = np.clip(mask * amount, 0, 1)[:, :, None]
        p.color = p.color * (1 - m) + p.color * (cc.hex_linear(color) / cc.hex_linear(SKIN)) * m
    bl, m, e = D["blush"], D["mouth"], D["eye"]
    r2 = ((x - bl["x"]) / (bl["rx"] * 1.02)) ** 2 + ((z - bl["z"]) / (bl["rz"] * 1.25)) ** 2
    mix(np.exp(-1.15 * r2) * fr, "#E8877B", 0.62)
    nz = D["nose"]["z"]
    mix(np.exp(-(x / 0.015) ** 2 - ((z - nz) / 0.012) ** 2) * fr, "#E58E7C", 0.42)
    mix(np.exp(-((z - 0.93) / 0.03) ** 2) * fr, "#E3A78A", 0.25)
    # soft shade line around the sunk eyes
    q = np.hypot((x - e["x"]) / e["rx"], (z - e["z"]) / e["rz"])
    ring_ = np.exp(-((q - 1.02) / 0.16) ** 2) * fr
    mix(ring_, "#C08A70", 0.16)
    # mouth: satin stitched thread
    mw = m["rx"]
    t = np.clip(x / mw, 0, 1.0)
    line = m["z-mid"] + (m["z-end"] - m["z-mid"]) * t ** 2
    slope = 2 * (m["z-end"] - m["z-mid"]) * t / mw
    dist = np.hypot((z - line) / np.sqrt(1 + slope ** 2), np.maximum(x - mw, 0))
    half = m["thickness"] / 2 * (0.86 - 0.40 * t ** 2.5)
    prof = np.clip(1 - (dist / half) ** 2, 0, 1) * fr
    cover = cc.smooth(dist, half * 1.10, half * 0.80) * fr
    s = x * np.sqrt(1 + slope ** 2)
    thread = 0.5 + 0.5 * np.cos(2 * np.pi * (s / 0.0030 + (z - line) / 0.022))
    col = cc.hex_linear("#AE5B4C")[None, None, :] * (0.80 + 0.36 * thread)[:, :, None]
    p.color = p.color * (1 - cover[:, :, None]) + col * cover[:, :, None]
    bed = np.exp(-(np.maximum(dist - half, 0) / 0.0035) ** 2) * fr * (1 - cover)
    p.color *= (1 - 0.22 * bed)[:, :, None]
    p.ao *= 1 - 0.30 * bed
    height = 2.6 * np.sqrt(prof) + 0.5 * thread * cover - 1.0 * np.exp(-(np.maximum(dist - half, 0) / 0.004) ** 2) * fr
    gy, gx = np.gradient(cc.blur(height, 0.5))
    n = p.normal + np.stack([-gx, -gy, 0 * gx], 2)
    p.normal = n / np.linalg.norm(n, axis=2, keepdims=True)
    p.rough = p.rough * (1 - cover) + 0.66 * cover
    return p


def ear_panel(w, h):
    p = tx.skin(w, h, PAD, SKIN, 33)
    H, W = p.color.shape[:2]
    y, x = np.mgrid[0:H, 0:W] + 0.5
    r = np.hypot((x - W / 2) / (w / 2), (y - H / 2) / (h / 2))
    m = (0.42 * cc.smooth(r, 0.62, 0.10) + 0.16)[:, :, None]
    p.color = p.color * (1 - m) + p.color * cc.hex_linear("#E08873") / cc.hex_linear(SKIN) * m
    return p


def eye_panel(w, h):
    H, W = int(h + 2 * PAD), int(w + 2 * PAD)
    y, x = np.mgrid[0:H, 0:W] + 0.5
    u, v = (x - W / 2) / (w / 2), (y - H / 2) / (h / 2)
    r = np.hypot(u, v)
    dark, warm = cc.hex_linear("#2B201D"), cc.hex_linear("#5A3A2A")
    glow = (cc.smooth(np.hypot(u * 1.0, (v + 0.42) * 1.25), 0.62, 0.05) * cc.smooth(r, 0.95, 0.75))[:, :, None] * 0.55
    rgb = dark * (1 - glow) + warm * glow
    big = cc.smooth(np.hypot((u - 0.26) / 0.23, (v - 0.36) / 0.20), 1.15, 0.80)[:, :, None]
    small = cc.smooth(np.hypot((u + 0.26) / 0.11, (v + 0.34) / 0.09), 1.3, 0.6)[:, :, None] * 0.35
    rgb = rgb * (1 - big) + np.array([0.90, 0.92, 0.95]) * big
    rgb = rgb * (1 - small) + np.array([0.75, 0.68, 0.62]) * small
    nrm = np.zeros((H, W, 3))
    nrm[:, :, 2] = 1
    return tx.Panel(rgb, nrm, np.full((H, W), 0.18) + 0.25 * cc.smooth(r, 0.93, 1.05), np.ones((H, W)), None, PAD)


def boot_panel(b, w, h):
    P, U, V = b.boot_uv
    H, W = int(h + 2 * PAD), int(w + 2 * PAD)
    y, x = np.mgrid[0:H, 0:W] + 0.5
    # crease lines over the instep and rubbed toe
    pos, _ = b.raster("boot", w, h, PAD, 1)
    Y, Z = pos[..., 1], pos[..., 2]
    n = cc.fbm(H, W, 7, 5, 3, 51)
    macro = np.zeros((H, W))
    for z0, a, s in ((0.112, -1.5, 0.0026), (0.121, 1.2, 0.0035), (0.131, -1.3, 0.0026), (0.100, 0.9, 0.0040)):
        zz = z0 + 0.012 * np.sin(Y * 45 + z0 * 300) + 0.005 * n
        macro += a * np.exp(-((Z - zz) / s) ** 2) * cc.smooth(Y, 0.035, -0.02)
    wear = np.clip(0.32 * cc.smooth(n + 0.6 * cc.smooth(Y, -0.10, -0.137) + 0.35 * cc.smooth(Z, 0.075, 0.045), 0.55, 1.1), 0, 0.4)
    # seams as curves of the 3D surface: toe cap, heel counter
    cap = Y - (-0.072 - 0.25 * (Z - 0.045))
    counter = Y - (0.030 + 0.55 * np.maximum(0.10 - Z, -0.05) * 0.6)
    macro += 1.5 * cc.smooth(cap, 0.0010, -0.0010) + 1.5 * cc.smooth(counter, -0.0010, 0.0010)
    p = tx.leather(w, h, PAD, BOOT, 41, grain=6.0, macro=cc.blur(macro, 0.7), wear=wear, relief=0.9, rough=0.60)
    for f, off, sign in ((cap, 0.0035, -1), (cap, 0.0062, -1), (counter, 0.0035, 1), (counter, 0.0062, 1)):
        g = f * sign - off
        pts = []
        for r in range(PAD, H - PAD):
            row = g[r, PAD:W - PAD]
            c = np.nonzero((row[:-1] < 0) != (row[1:] < 0))[0]
            if len(c):
                i = c[0]
                pts.append((i + row[i] / (row[i] - row[i + 1]) + 0.5, r - PAD + 0.5))
        if len(pts) > 8:
            pts = np.array(pts)[::3]
            tx.stitches(p, pts, "#B08A5E", length=4.2, gap=2.4, r=0.80)
    return p


def panels(b):
    D = rig.dims(CHAR)
    out = {}

    def knit(name, fn, colors, seed, **kw):
        c, r, w, h = KNIT[name]
        out[name] = fn(c, r, w, h, PAD, colors, seed, **kw)
        return out[name]
    # row of the middle of the pattern from the finished shape
    P, known = b.raster("sweater", *ISL["sweater"], PAD, 1)
    col = P[:, P.shape[1] // 2, 2]
    row0 = int(round((np.argmin(np.abs(col - 0.672)) - PAD) / KNIT["sweater"][3]))
    knit("sweater", tx.stockinette, {0: NAVY, 1: WHITE, 2: PINK}, 1, pick=nordic(row0),
         macro=ripple(*ISL["sweater"], 6.0, 7, 3, 61))
    ground = nordic(row0)
    p = out["sweater"]
    c, r, w, h = KNIT["sweater"]
    yy, xx = np.mgrid[0:p.color.shape[0], 0:p.color.shape[1]]
    plain = np.abs((yy - PAD) / h - row0) > 13
    p.color *= cc.hex_linear(NAVY) / p.color[plain].mean(axis=0) * 0.35 + 0.65
    knit("sleeve", tx.stockinette, {0: NAVY}, 2, macro=ripple(*ISL["sleeve"], 5.0, 8, 3, 62)).tone(NAVY)
    knit("rib", tx.rib, {0: NAVY}, 3).tone(NAVY)
    knit("beanie", tx.rib, {0: GREY}, 4, heather=0.10, macro=ripple(*ISL["beanie"], 2.0, 4, 2, 63)).tone(GREY)
    knit("beanie-cuff", tx.rib, {0: GREY}, 5, heather=0.10).tone(GREY)
    knit("scarf", tx.rib, {0: RED}, 6, period=KNIT["scarf"][1]).tone(RED)
    knit("mitten", tx.stockinette, {0: RED}, 7).tone(RED)
    out["face"] = face_panel(b, *ISL["face"], D)
    out["ear"], out["eye"] = ear_panel(*ISL["ear"]), eye_panel(*ISL["eye"])
    out["hair"] = tx.hair_lock(*ISL["hair"], PAD, HAIR, 8, count=520, solid=True).tone(HAIR)
    lw, lh = ISL["locks"]
    lk = tx.flat(lw, lh, PAD, HAIR)
    lk.alpha[:] = 0
    for j, (u0, u1, v0, v1) in enumerate(LOCKS):
        q = tx.hair_lock(u1 - u0, v1, 3, HAIR, 20 + j, count=170, tips=(0.38, 0.30, 0.45, 0.34)[j])
        y0, x0 = PAD - 3, PAD + u0 - 3
        s = (slice(y0, y0 + q.color.shape[0]), slice(x0, x0 + q.color.shape[1]))
        for a in ("color", "normal", "rough", "ao", "alpha"):
            getattr(lk, a)[s] = getattr(q, a)
        lk.alpha[y0 + q.color.shape[0]:, s[1]] = q.alpha[-1]
    out["locks"] = lk.tone(HAIR, lk.alpha > 0.5)
    out["fur"] = tx.fur_tile(*ISL["fur"], PAD, WHITE, 9, length=13, clump=8, density=1.0, r=0.46).tone(WHITE)
    for j, n in enumerate(("tuft-a", "tuft-b", "tuft-c")):
        t = tx.fur_card(*ISL[n], PAD, WHITE, 30 + j)
        out[n] = t.tone(WHITE, t.alpha > 0.5)
    out["trousers"] = tx.twill(*ISL["trousers"], PAD, PANTS, 10, macro=ripple(*ISL["trousers"], 5.0, 9, 3, 64)).tone(PANTS)
    out["boot"] = boot_panel(b, *ISL["boot"]).tone(BOOT)
    out["boot-cuff"] = tx.fur_tile(*ISL["boot-cuff"], PAD, FLEECE, 11, length=17, clump=9, density=1.0, r=0.62, curl=5.5, relief=0.8, tone=0.22, root=0.35).tone(FLEECE)
    out["sole"] = tx.rubber(*ISL["sole"], PAD, SOLE, 12).tone(SOLE)
    out["tread"] = tx.rubber(ISL["tread"][0], ISL["tread"][1], PAD, SOLE, 13, lugs=12).tone(SOLE)
    out["fringe"] = tx.yarn_end(*ISL["fringe"], PAD, RED, 14).tone(RED)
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
        hidden = np.array([i.startswith("tuft") or i in ("eye", "locks") for i in b.island])
        a, c = cc.bake_occlusion(obj, [(rep & 1) > 0, (rep & 2) > 0], hidden, SIZE, o["samples"], 0.22)
        ao = np.nanmean(np.stack([np.where(np.isnan(a), c, a), np.where(np.isnan(c), a, c)]), axis=0)
        ao = np.where(np.isnan(ao), 1, ao)
        ao = 0.12 + 0.88 * cc.blur(ao, 1.0) ** 0.70          # keep some sky light in the folds
        # islands that several parts share: keep only the part of the shading that suits all of them
        for name, keep in (("scarf", 0.45), ("mitten", 0.40)):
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
    print("done %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
