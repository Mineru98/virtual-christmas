"""Surface against surface check of an exported character: which parts of the real mesh reach into each other.

    BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
    $BLENDER -b --factory-startup -P character-check-mesh.py -- --char a --glb character-a.glb --model character-a-model.blend --out DIR
    --clips A B    only these clips     --hz 60    samples per second

The GLB is posed the way three.js does it. The parts come from the vertex attribute `part` of the model file.
A vertex counts as inside another part when it lies behind the nearest face of that part, straight below the
surface, and the part surrounds it (winding number of its triangles above 0.5, which also works for open tubes). Vertices that are already inside in the bind pose belong to a seam and are skipped, for hidden parts
(trousers under the hem) it is the other way round: they start inside and must not come out.
Writes mesh-check.json to --out: clip -> pair -> depth in metres, time, part, position (Blender axes).
"""
import argparse
import importlib
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
clips = importlib.import_module("character-clips")
check = importlib.import_module("character-check-motion")
PARTS = importlib.import_module("character-mesh").PARTS
NAMES = {v: k for k, v in PARTS.items()}

ARM, TORSO, LEG = ("sleeve", "sleeve-cuff", "mitten"), ("sweater", "sweater-hem"), ("boot", "boot-cuff", "boot-sole")
# label: (parts, side) against (parts, side). Side "" is the whole part.
PAIRS = {}
for s in "lr":
    PAIRS["arm-%s sweater" % s] = ((ARM, s), (TORSO, ""))
    PAIRS["arm-%s scarf" % s] = ((ARM, s), (("scarf-ring",), ""))
    PAIRS["arm-%s scarf-tail" % s] = ((ARM, s), (("scarf-tail",), ""))
    PAIRS["arm-%s head" % s] = ((ARM, s), (("head", "ear"), ""))
    PAIRS["arm-%s beanie" % s] = ((ARM, s), (("beanie", "beanie-cuff"), ""))
    PAIRS["arm-%s legs" % s] = ((ARM, s), (("trousers",) + LEG, ""))
PAIRS["arm-l arm-r"] = ((ARM, "l"), (ARM, "r"))
PAIRS["scarf-tail sweater"] = ((("scarf-tail",), ""), (TORSO, ""))
PAIRS["head scarf"] = ((("head",), ""), (("scarf-ring", "scarf-tail"), ""))
PAIRS["boot-l boot-r"] = ((LEG, "l"), (LEG, "r"))
PAIRS["trousers-l trousers-r"] = ((("trousers",), "l"), (("trousers",), "r"))
PAIRS["boots hem"] = ((LEG, ""), (TORSO, ""))
# cloth that sinks into the legs, so that they show through it
SUNK = {"hem into legs": (TORSO, ("trousers",) + LEG)}
OUTSIDE = {"trousers out of hem": (("trousers",), TORSO), "sweater out of scarf": (("sweater",), ("scarf-ring",))}


def vertex_parts(g, model):
    """Part of every GLB vertex, from the nearest triangle centre of the model file."""
    with bpy.data.libraries.load(model, link=False) as (src, dst):
        dst.meshes = [m for m in src.meshes]
    me = next(m for m in dst.meshes if m and "part" in m.attributes)
    n = len(me.vertices)
    co, part = np.zeros(n * 3), np.zeros(n, int)
    me.vertices.foreach_get("co", co)
    me.attributes["part"].data.foreach_get("value", part)
    me.calc_loop_triangles()
    tri = np.zeros(len(me.loop_triangles) * 3, int)
    me.loop_triangles.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3)
    mid = co.reshape(-1, 3)[tri].mean(1)
    kd = KDTree(len(mid))
    for i, p in enumerate(mid):
        kd.insert(p, i)
    kd.balance()
    out, worst = np.zeros(len(g.pos), int), 0.0
    bind = g.pos @ check.TO_BLENDER.T
    for t in g.tri:
        _, i, d = kd.find(bind[t].mean(0))
        worst = max(worst, d)
        out[t] = part[tri[i][0]]
    if worst > 1e-4:
        raise SystemExit("the GLB and the model file differ by %.5f m" % worst)
    return out, bind


class Surface:
    def __init__(self, tri, ids, bind=None):
        used = np.isin(tri, ids).all(1)
        if bind is not None:                                       # only faces that look away from the axis of the body
            p = bind[tri]
            n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            used &= np.sum(n[:, :2] * p.mean(1)[:, :2], 1) > 0.3 * np.linalg.norm(n, axis=1) * np.linalg.norm(p.mean(1)[:, :2], axis=1)
        self.tri = tri[used]
        self.ids = np.unique(self.tri)
        back = np.full(tri.max() + 1, -1)
        back[self.ids] = np.arange(len(self.ids))
        self.local = back[self.tri]

    def pose(self, verts):
        self.v = verts[self.ids]
        self.lo, self.hi = self.v.min(0), self.v.max(0)
        self.tree = BVHTree.FromPolygons(self.v.tolist(), self.local.tolist())

    def winding(self, points):
        """How often the surface surrounds each point (1 inside, 0 outside)."""
        t = self.v[self.local][None] - points[:, None, None]
        a, b, c = t[:, :, 0], t[:, :, 1], t[:, :, 2]
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
        det = np.einsum("pti,pti->pt", a, np.cross(b, c))
        dot = la * lb * lc + np.einsum("pti,pti->pt", a, b) * lc + np.einsum("pti,pti->pt", b, c) * la + np.einsum("pti,pti->pt", c, a) * lb
        return np.arctan2(det, dot).sum(1) / (2 * np.pi)

    def inside(self, points):
        """Depth below the surface, 0 outside."""
        d = np.nan_to_num(self.depth(points), nan=0.0)
        i = np.nonzero(d > 0.0005)[0]
        out = np.zeros(len(points))
        for k in range(0, len(i), 64):
            j = i[k:k + 64]
            out[j] = np.where(self.winding(points[j]) > 0.5, d[j], 0)
        return out

    def depth(self, points, reach=0.16):
        """Signed distance: positive behind the surface, nan where the nearest point is an open edge."""
        out = np.full(len(points), np.nan)
        near = np.all((points > self.lo - reach) & (points < self.hi + reach), 1)
        for i in np.nonzero(near)[0]:
            p, n, _, d = self.tree.find_nearest(Vector(points[i]), reach)
            if p is None:
                continue
            c = (Vector(points[i]) - p).dot(n)
            if d < 1e-6 or abs(c) > 0.75 * d:
                out[i] = -c
        return out


def run(g, char, model, names, hz):
    part, bind = vertex_parts(g, model)
    side = np.where(bind[:, 0] > 0, "l", "r")

    def ids(spec):
        names_, s = spec
        m = np.isin(part, [PARTS[n] for n in names_])
        return np.nonzero(m & ((side == s) if s else True))[0]
    keys = {}
    for a, b in PAIRS.values():
        keys[a], keys[b] = None, None
    for a, b in OUTSIDE.values():
        keys[(a, "")], keys[(b, "")] = None, None
    for k in keys:
        keys[k] = Surface(g.tri, ids(k))
        keys[k].pose(bind)
    for _, b in SUNK.values():
        keys[b, ""] = Surface(g.tri, ids((b, "")))
        keys[b, ""].pose(bind)
    outer = {b: Surface(g.tri, ids((b, "")), bind) for b in [b for _, b in OUTSIDE.values()] + [a for a, _ in SUNK.values()]}
    for s in outer.values():
        s.pose(bind)
    seam = {}
    for label, (a, b) in PAIRS.items():
        seam[label] = tuple(~(np.nan_to_num(keys[y].depth(keys[x].v), nan=-1.0) > -0.0015) | (keys[y].winding(keys[x].v) < 0.2) for x, y in ((a, b), (b, a)))
    inside = {label: np.nan_to_num(outer[b].depth(keys[a, ""].v), nan=-1.0) > 0.0005 for label, (a, b) in OUTSIDE.items()}
    # how far the scarf tail floats in front of the sweater
    tail, cloth = keys[("scarf-tail",), ""], keys[TORSO, ""]
    tail_low = np.nonzero(tail.v[:, 2] < 0.80)[0]
    report = {"bind": {"scarf-tail gap": [round(float(-np.nanmax(tail.depth(tail.v[tail_low]) * 0 + cloth.depth(tail.v[tail_low]))), 4)]}}
    todo = [(n, (n,)) for n in names if not n.startswith("hold-")] + [("walk+" + n, ("walk", n)) for n in names if n.startswith("hold-")]
    for label, layer in todo:
        T = clips.CLIPS[layer[0]][0]
        times = np.arange(int(round(T * hz)) + 1) / hz
        row, gaps = {}, []

        def note(pair, depth, t, src, pts):
            if len(depth) == 0:
                return
            i = int(np.argmax(depth))
            if depth[i] > max(0.001, row.get(pair, [0])[0]):
                row[pair] = [round(float(depth[i]), 4), round(float(t), 3), NAMES[part[src.ids[i]]], [round(float(x), 3) for x in pts[i]],
                             int((depth > 0.003).sum())]
        view = check.View(g, char, times, *layer)
        for f in range(0, len(times), 16):
            block = g.skin(view.S[f:f + 16])
            for k, verts in enumerate(block):
                t = times[f + k]
                for s in list(keys.values()) + list(outer.values()):
                    s.pose(verts)
                for pair, (a, b) in PAIRS.items():
                    for x, y, free in ((a, b, seam[pair][0]), (b, a, seam[pair][1])):
                        d = keys[y].inside(keys[x].v)
                        note(pair, np.where(free, d, 0), t, keys[x], keys[x].v)
                for pair, (a, b) in OUTSIDE.items():
                    d = np.nan_to_num(-outer[b].depth(keys[a, ""].v, 0.05), nan=0.0)
                    note(pair, np.where(inside[pair], d, 0), t, keys[a, ""], keys[a, ""].v)
                for pair, (a, b) in SUNK.items():
                    note(pair, keys[b, ""].inside(outer[a].v), t, outer[a], outer[a].v)
                q = -cloth.depth(tail.v[tail_low], 0.3)
                gaps.append([np.nanmin(q), np.nanmedian(q), np.nanmax(q)])
        gaps = np.array(gaps)
        row["scarf-tail gap"] = [round(float(gaps[:, 0].min()), 4), round(float(np.median(gaps[:, 1])), 4), round(float(gaps[:, 2].max()), 4)]
        report[label] = row
        print("MESH %-16s" % label, "  ".join("%s %.1fmm@%.2f %s x%d" % (p, r[0] * 1000, r[1], r[2], r[4]) for p, r in sorted(row.items()) if p != "scarf-tail gap" and r[0] > 0.003),
              "| tail gap %s" % row["scarf-tail gap"], flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--char", choices=("a", "b"), required=True)
    p.add_argument("--glb", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--root", default=os.getcwd())
    p.add_argument("--clips", nargs="*")
    p.add_argument("--hz", type=float, default=60)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    root = os.path.abspath(a.root)
    rep = run(check.Glb(os.path.join(root, a.glb)), a.char, os.path.join(root, a.model), a.clips or list(clips.CLIPS), a.hz)
    os.makedirs(os.path.join(root, a.out), exist_ok=True)
    with open(os.path.join(root, a.out, "mesh-check.json"), "w") as f:
        json.dump(rep, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
