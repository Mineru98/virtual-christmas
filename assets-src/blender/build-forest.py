"""Build the snowy firs of the forest and place them on the terrain.

blender -b --factory-startup -P build-forest.py -- [--root DIR]
Reads blender/village-ground.blend of the output root and the branch atlas of the plaza tree.
Writes blender/forest.blend, blender/textures/forest/*.png, export/forest.glb and export/forest.json.
"""
import argparse
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import groundkit as gk
from atlas import CELLS, SIZE
from common import normalize, smoothstep

UP = np.array([0.0, 0.0, 1.0])
SEED = gk.SEED
CUTOFF = 0.42
WIDE, LONG, SNOWY, TIP = ("wide-a", "wide-b"), ("long-a", "long-b"), ("snowy-a", "snowy-b"), ("tip-a", "tip-b")


# ---------------------------------------------------------------- texture
def half_atlas(source, target):
    """Halve the branch atlas. Colour is weighted by alpha so that no background bleeds into the needles."""
    os.makedirs(target, exist_ok=True)
    c = common.read_image(os.path.join(source, "branch-color.png"))
    n = common.read_image(os.path.join(source, "branch-normal.png"))[..., :3] * 2 - 1
    box = lambda a: (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4
    a = c[..., 3:]
    w = a + 1e-3
    rgb = box(common.srgb_decode(c[..., :3]) * w) / box(w)
    nor = normalize(box(n * w) / box(w)) * 0.5 + 0.5
    # needles thinner than a texel would vanish under the alpha test
    alpha = np.clip(box(a) * 1.25, 0, 1)
    paths = [os.path.join(target, "forest-branch-color.png"), os.path.join(target, "forest-branch-normal.png")]
    common.write_png(paths[0], np.concatenate([common.srgb_encode(rgb), alpha], -1))
    common.write_png(paths[1], nor)
    return paths, alpha[..., 0]


def material(color, normal):
    """Atlas times COLOR_0, alpha test, both sides: a plain glTF metallic-roughness material."""
    m = common.texture_material("forest-branch", color, normal, roughness=0.86, alpha_cutoff=CUTOFF, double_sided=True)
    nt = m.node_tree
    bsdf = common.node_of(nt, "BSDF_PRINCIPLED")
    tex = bsdf.inputs["Base Color"].links[0].from_socket
    vc, mix = nt.nodes.new("ShaderNodeVertexColor"), nt.nodes.new("ShaderNodeMix")
    vc.layer_name = "col"
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    nt.links.new(tex, mix.inputs[6])
    nt.links.new(vc.outputs["Color"], mix.inputs[7])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    return m


# ---------------------------------------------------------------- tree
class Tree:
    def __init__(self, alpha):
        self.alpha = alpha
        self.V, self.N, self.UV, self.C, self.F = [], [], [], [], []
        self.hull = {k: self.outline(k) for k in CELLS}

    def outline(self, cell):
        """Half heights of the drawn branch at its root, middle and end, as shares of the cell."""
        x, y, w, h, m = (v // 2 for v in CELLS[cell])
        a = self.alpha[y + 1:y + h - 1, x + m:x + w - m] > 0.3
        mid = a.shape[0] / 2
        rows = np.arange(a.shape[0]) + 0.5 - mid
        reach = np.array([[max(rows[c].max(), 0) if c.any() else 0, max(-rows[c].min(), 0) if c.any() else 0] for c in a.T])
        n = len(reach)
        part = lambda lo, hi: reach[int(lo * n):max(int(hi * n), int(lo * n) + 1)].max(0) + 1.5
        return np.minimum(np.array([part(0, 0.22), part(0.2, 0.8), part(0.72, 1.0)]), h / 2 - 0.5) / (w - 2 * m)

    def card(self, root, d, n, length, cell, segs, bend, fold, shade, puff, center):
        """One spray: a folded strip that starts at root, follows d and droops by bend."""
        x0, y0, w, h, m = CELLS[cell]
        d = normalize(d)
        n = normalize(n - d * (n @ d))
        s = np.cross(n, d)
        ts = np.linspace(0, 1, segs + 1)
        half = self.hull[cell]
        base = sum(len(v) for v in self.V)
        p = np.array(root, float)
        V, N, UV, C = [], [], [], []
        for i, t in enumerate(ts):
            a = bend * t
            nt = n * math.cos(a) + d * math.sin(a)
            if i:
                am = bend * (t - 0.5 / segs)
                p = p + (d * math.cos(am) - n * math.sin(am)) * length / segs
            if segs == 1:
                up, dn = np.maximum(half[1] if i else half[0] * 1.6, half[1] * 0.72)
            else:
                up, dn = half[min(i, 2) if segs == 2 else i]
            cy = y0 + h / 2
            for side, reach in ((-1, dn), (0, 0.0), (1, up)):
                q = p + (s * side * math.cos(fold) - nt * abs(side) * math.sin(fold)) * reach * length
                V.append(q)
                out = normalize((q - center) * [1, 1, 0.35] + UP * 0.25)
                N.append(normalize(nt * 0.45 + out * puff + s * side * 0.25))
                UV.append([(x0 + m + t * (w - 2 * m)) / SIZE, (cy + side * reach * (w - 2 * m)) / SIZE])
                C.append(shade[0] + (shade[1] - shade[0]) * t)
        F = []
        for i in range(segs):
            for j in (0, 1):
                a, b, c, e = (base + i * 3 + j, base + i * 3 + j + 1, base + (i + 1) * 3 + j + 1, base + (i + 1) * 3 + j)
                F += [[a, c, b], [a, e, c]] if j == 0 else [[a, e, b], [b, e, c]]
        self.V.append(np.array(V)); self.N.append(np.array(N)); self.UV.append(np.array(UV)); self.C.append(np.array(C))
        self.F += F

    def trunk(self, height, radius, lean):
        base = sum(len(v) for v in self.V)
        sides, zs = 5, (-0.30, height * 0.30, height * 0.90)
        x0, y0, w, h, m = CELLS["wide-b"]
        V, N, UV, C = [], [], [], []
        for i, z in enumerate(zs):
            r = radius * (1 - max(z, 0) / height * 0.9)
            for j in range(sides + 1):
                a = j / sides * math.tau
                V.append([r * math.cos(a) + lean[0] * max(z, 0) / height, r * math.sin(a) + lean[1] * max(z, 0) / height, z])
                N.append([math.cos(a), math.sin(a), 0.1])
                # a strip along the woody axis, dark enough to pass for bark
                UV.append([(x0 + w * (0.25 + 0.2 * i)) / SIZE, (y0 + h * (0.485 + 0.03 * j / sides)) / SIZE])
                C.append([0.42, 0.26, 0.24] if i == 0 else [0.24, 0.17, 0.16])
        for i in range(2):
            for j in range(sides):
                a, b, c, d = base + i * 6 + j, base + i * 6 + j + 1, base + (i + 1) * 6 + j + 1, base + (i + 1) * 6 + j
                self.F += [[a, b, c], [a, c, d]]
        self.V.append(np.array(V)); self.N.append(normalize(np.array(N))); self.UV.append(np.array(UV)); self.C.append(np.array(C))

    def build(self, name, mat, limit):
        V, N, UV, C = (np.concatenate(x) for x in (self.V, self.N, self.UV, self.C))
        assert len(self.F) <= limit, (name, len(self.F))
        col = np.concatenate([np.clip(C, 0, 1), np.ones((len(C), 1))], 1)
        ob = common.mesh_object(name, V, self.F, UV, N, col, mat)
        ob.data.uv_layers[0].name = "uv0"
        ob.data.color_attributes[0].name = "col"
        return ob


SHAPES = {
    # height, reach at the foot, lowest tier, tiers, exponent of the outline, lean, share of snowy sprays
    "a": dict(height=8.8, reach=1.95, low=1.30, tiers=13, power=0.92, lean=(0.10, -0.06), snowy=0.78, ring=[8, 7, 6, 4]),
    "b": dict(height=6.5, reach=2.35, low=1.12, tiers=11, power=0.78, lean=(-0.16, 0.10), snowy=0.72, ring=[9, 9, 7, 5]),
}


def grow(name, alpha, mat):
    k = SHAPES[name]
    rng = np.random.default_rng([SEED, 800, ord(name)])
    t = Tree(alpha)
    H, lean = k["height"], np.array([*k["lean"], 0.0])
    t.trunk(H, 0.17 if name == "a" else 0.19, k["lean"])
    axis = lambda z: UP * z + lean * z / H
    turn = rng.uniform(0, math.tau)
    lop = rng.uniform(0, math.tau, 2)
    for i in range(k["tiers"]):
        f = i / (k["tiers"] - 1)
        z = k["low"] + (H * 0.955 - k["low"]) * (f ** 0.94) + rng.normal(0, 0.05)
        reach = k["reach"] * (1 - f) ** k["power"] + 0.36
        reach *= rng.uniform(0.86, 1.12)
        near = i < 2
        n = int(round(np.interp(f, [0, 0.35, 0.75, 1], k["ring"])))
        turn += 2.4
        for j in range(n):
            a = turn + (j + rng.uniform(-0.26, 0.26)) / n * math.tau
            r = np.array([math.cos(a), math.sin(a), 0.0])
            side = np.array([-math.sin(a), math.cos(a), 0.0])
            L = reach * rng.uniform(0.80, 1.16) * (1 + 0.10 * math.sin(a + lop[0]) + 0.08 * math.sin(2 * a + lop[1] + z))
            pitch = np.interp(f, [0, 0.5, 1], [-0.60, -0.52, -0.30]) + rng.normal(0, 0.12) + (0.24 if near else 0)
            d = r * math.cos(pitch) + UP * math.sin(pitch) + side * rng.normal(0, 0.12)
            nn = normalize(UP + r * 0.35 + side * rng.normal(0, 0.34))
            snowy = rng.uniform() < k["snowy"] * (1.0 if f < 0.85 else 0.6)
            cell = str(rng.choice(SNOWY if snowy else WIDE))
            inset = 0.16 * L * rng.uniform(0.4, 1.3) * (1 - f)
            length = max(L * 1.06 - inset, 0.50)
            root = axis(z + rng.normal(0, 0.10)) + r * (0.03 + inset)
            if snowy:
                length *= 1.04
            dark = 0.40 + 0.14 * f
            tip = rng.uniform(0.90, 1.0)
            bend, fold = rng.uniform(0.35, 0.65) if near else 0.0, rng.uniform(0.34, 0.60)
            # the folded edges must stay above the rising ground, or it would cut the spray along a straight line
            for _ in range(30):
                low = root[2] + length * math.sin(math.asin(np.clip(normalize(d)[2], -1, 1)) - bend * 0.55) - 0.30 * length * math.sin(fold)
                if low > 0.36:
                    break
                d, bend = d + UP * 0.05, bend * 0.93
            t.card(root, d, nn, length, cell, 2 if near else 1, bend, fold, (np.full(3, dark), np.full(3, tip)), 0.75, axis(z - 0.6))
    # leader
    for j in range(3):
        a = turn + j * 2.1
        r = np.array([math.cos(a), math.sin(a), 0.0])
        t.card(axis(H * 0.90), UP + r * 0.06, r, H * 0.10, str(LONG[j % 2]), 1, 0.0, 0.3, (np.full(3, 0.6), np.ones(3)), 0.6, axis(H * 0.8))
    ob = t.build("forest-tree-" + name, mat, 450)
    return ob


# ---------------------------------------------------------------- placement
def ground_tree(path):
    with bpy.data.libraries.load(path) as (src, dst):
        dst.objects = ["terrain-snow"]
    ob = dst.objects[0]
    me = ob.data
    bvh = BVHTree.FromPolygons([v.co[:] for v in me.vertices], [p.vertices[:] for p in me.polygons])
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    for m in [m for m in bpy.data.materials if m.get("village_material")]:
        bpy.data.materials.remove(m)
    bpy.data.orphans_purge(do_recursive=True)
    return bvh


def place(bvh):
    rng = np.random.default_rng([SEED, 900])
    clump = gk.Noise(41)
    out = []

    def fits(x, y, s, gap):
        return all((x - o[0]) ** 2 + (y - o[1]) ** 2 > (gap * (0.55 + 0.225 * (s + o[2]))) ** 2 for o in out)
    for lo, hi, gap, tries, count in ((34.2, 39.0, 2.85, 5000, 60), (39.0, 46.0, 3.5, 5000, 50), (46.0, 54.6, 4.2, 5000, 38)):
        got = 0
        for _ in range(tries):
            if got >= count:
                break
            r, a = math.sqrt(rng.uniform(lo * lo, hi * hi)), rng.uniform(0, math.tau)
            x, y = r * math.cos(a), r * math.sin(a)
            s = float(np.clip(rng.lognormal(0.0, 0.20), 0.66, 1.42))
            if lo < 35 and rng.uniform() < 0.22:
                s = rng.uniform(0.50, 0.68)                # young trees at the edge of the wood
            if fits(x, y, s, gap * (1 - 0.18 * float(clump(x, y, 9.0)))):
                out.append((x, y, s))
                got += 1
    # close the gaps that a visitor in the plaza would look through
    sight = np.linspace(-math.pi, math.pi, 1440, endpoint=False)

    def open_sight(eye):
        seen = np.zeros(len(sight))
        for x, y, s in out:
            dx, dy = x - eye[0], y - eye[1]
            dist = math.hypot(dx, dy)
            half = math.atan(1.5 * s / dist)
            seen += np.abs((sight - math.atan2(dy, dx) + math.pi) % math.tau - math.pi) < half
        return seen
    for _ in range(40):
        seen = open_sight((0, 0))
        if seen.min() >= 1:
            break
        a = float(rng.choice(sight[seen == 0]))
        for _ in range(60):
            r = rng.uniform(37, 53)
            x, y, s = r * math.cos(a), r * math.sin(a), float(rng.uniform(0.95, 1.35))
            if fits(x, y, s, 2.2):
                out.append((x, y, s))
                break
    print("open sight lines from the centre:", int((open_sight((0, 0)) == 0).sum()), "of", len(sight))
    items = []
    for x, y, s in out:
        z = bvh.ray_cast(Vector((x, y, 50)), Vector((0, 0, -1)))[0].z
        items.append({"variant": "a" if rng.uniform() < 0.56 else "b", "p": [round(v, 4) for v in common.to_three((x, y, z))],
                      "ry": round(float(rng.uniform(0, math.tau)), 4), "s": round(s, 3)})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    args = ap.parse_args(common.script_args())
    out = common.paths(args.root)
    sc = common.reset_scene()
    bvh = ground_tree(os.path.join(out["blender"], "village-ground.blend"))
    (color, normal), alpha = half_atlas(os.path.join(common.SRC_ROOT, "blender", "textures"), os.path.join(out["textures"], "forest"))
    mat = material(color, normal)
    trees = [grow(n, alpha, mat) for n in ("a", "b")]
    for ob in trees:
        print(ob.name, gk.triangles(ob))
    items = place(bvh)
    print("trees placed", len(items))
    common.export_glb(os.path.join(out["export"], "forest.glb"), trees, vertex_colors=True)
    common.write_json(os.path.join(out["export"], "forest.json"), items)
    # placed copies for viewing; the two sources stay at the origin and are hidden
    wood = bpy.data.collections.new("forest-placed")
    sc.collection.children.link(wood)
    for i, it in enumerate(items):
        ob = bpy.data.objects.new(f"forest-{i + 1:03d}", trees["ab".index(it["variant"])].data)
        ob.location, ob.scale = common.from_three(it["p"]), [it["s"]] * 3
        ob.rotation_euler[2] = it["ry"]
        wood.objects.link(ob)
    for ob in trees:
        ob.hide_render = True
    common.save_blend(os.path.join(out["blender"], "forest.blend"))


main()
