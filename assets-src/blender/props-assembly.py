"""Where the props go when they are put together: snowman, marshmallow on its stick.

    items = importlib.import_module("props-assembly").snowman(objects)    # objects: node name -> imported object
    [{"node", "name", "p", "q", "s"}], Blender axes, q = (w, x, y, z). to_three() converts to three.js.
"""
import importlib
import os
import sys

import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
mesh = importlib.import_module("props-mesh")

BALL_TURN = (0.0, 100.0, 215.0)                     # degrees around the vertical axis, so that the copies look different
MARSHMALLOW_AT = 0.822                              # height on the stick: the point sticks out 12 mm


def _direction(azimuth, elevation):
    """azimuth from the front (-Y) towards +X."""
    a, e = np.radians(azimuth), np.radians(elevation)
    return Vector((np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)))


def snowman(objects):
    out, trees = [], []
    ball = objects["snowball-large"].data
    for i, ((z, d), turn) in enumerate(zip(mesh.BALLS, BALL_TURN)):
        q = Quaternion((0, 0, 1), np.radians(turn))
        m = Matrix.LocRotScale(Vector((0, 0, z)), q, Vector((d, d, d)))
        out.append(dict(node="snowball-large", name=("bottom", "middle", "head")[i], p=Vector((0, 0, z)), q=q, s=d))
        trees.append((Vector((0, 0, z)), BVHTree.FromPolygons([m @ v.co for v in ball.vertices], [p.vertices[:] for p in ball.polygons])))

    def on(k, azimuth, elevation, sink):
        c, tree = trees[k]
        d = _direction(azimuth, elevation)
        hit = tree.ray_cast(c + d * 2, -d)[0]
        return hit - d * sink, d

    head, middle = 2, 1
    top = trees[head][0].z + np.sqrt(0.25 ** 2 - 0.152 ** 2) - 0.012
    out.append(dict(node="snowman-hat", name="hat", p=Vector((0.006, 0.0, top)), q=Quaternion((0, 1, 0), np.radians(4)) @ Quaternion((1, 0, 0), np.radians(-3)), s=1))
    out.append(dict(node="snowman-scarf", name="scarf", p=Vector((0, 0, mesh.SCARF_Z)), q=Quaternion(), s=1))
    p, _ = on(head, 0, 1, 0.014)
    out.append(dict(node="snowman-nose", name="nose", p=p, q=Quaternion((1, 0, 0), np.radians(3)), s=1))
    coal = [("eye-1", head, -20, 19, 0), ("eye-2", head, 20, 20, 140)]
    coal += [("mouth-%d" % (k + 1), head, a, e, 67 * k + 20) for k, (a, e) in enumerate(((-29, -10), (-16, -18), (-1, -21), (14, -18.5), (28, -11)))]
    coal += [("button-%d" % (k + 1), middle, a, e, 100 * k + 40) for k, (a, e) in enumerate(((-2, 27), (0, 4), (-1, -20)))]
    for name, k, a, e, spin in coal:
        p, d = on(k, a, e, 0.009)
        q = d.to_track_quat("Z", "Y") @ Quaternion((0, 0, 1), np.radians(spin))
        out.append(dict(node="snowman-coal", name=name, p=p, q=q, s=0.72 if name.startswith("mouth") else 1.0))
    for name, a, e, turn, lift in (("arm-1", 84, 18, -8, 14), ("arm-2", -86, 20, 188, 20)):
        p, _ = on(middle, a, e, 0.055)
        q = Quaternion((0, 0, 1), np.radians(turn)) @ Quaternion((0, 1, 0), np.radians(-lift))
        out.append(dict(node="snowman-arm", name=name, p=p, q=q, s=1))
    return out


def roast(objects):
    return [dict(node="marshmallow-stick", name="stick", p=Vector((0, 0, 0)), q=Quaternion(), s=1),
            dict(node="marshmallow", name="marshmallow", p=Vector((0, 0, MARSHMALLOW_AT)), q=Quaternion(), s=1)]


def to_three(item):
    """JSON for three.js: position (x, z, -y), quaternion (x, y, z, w)."""
    p, q = item["p"], item["q"]
    r = lambda v: round(float(v) + 0.0, 4)
    return {"node": item["node"], "name": item["name"], "position": [r(p.x), r(p.z), r(-p.y)],
            "quaternion": [r(q.x), r(q.z), r(-q.y), r(q.w)], "scale": item["s"]}


def place(items, objects, collection, at=(0, 0, 0), turn=0.0):
    """Copies that share the mesh. turn: degrees around the vertical axis."""
    base = Matrix.Translation(at) @ Matrix.Rotation(np.radians(turn), 4, "Z")
    made = []
    for i in items:
        o = objects[i["node"]].copy()
        collection.objects.link(o)
        o.rotation_mode = "QUATERNION"
        o.matrix_world = base @ Matrix.LocRotScale(i["p"], i["q"], Vector((i["s"],) * 3))
        o.hide_render = False
        made.append(o)
    return made
