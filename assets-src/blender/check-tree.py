"""Check tree-anchors.json against the exported foliage and the contract, and add the result to stats.json.

blender -b --factory-startup -P check-tree.py -- [--root DIR]
Exits with an error when a rule is broken.
"""
import argparse
import json
import os
import sys

import bpy
import numpy as np
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common


def opaque_points(ob, alpha):
    """Dense samples of the exported triangles where the texture passes the alpha cutoff."""
    me = ob.data
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    vi, li = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", vi)
    me.loop_triangles.foreach_get("loops", li)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[0].uv.foreach_get("vector", uv)
    mat = np.array(ob.matrix_world)
    co = co.reshape(-1, 3) @ mat[:3, :3].T + mat[:3, 3]
    T, W = co[vi.reshape(-1, 3)], uv.reshape(-1, 2)[li.reshape(-1, 3)]
    k = 12
    bc = np.array([[(i + 1 / 3) / k, (j + 1 / 3) / k] for i in range(k) for j in range(k - i)])
    bc = np.column_stack([bc, 1 - bc.sum(1)])
    P = np.einsum("bk,tkc->tbc", bc, T).reshape(-1, 3)
    Q = np.einsum("bk,tkc->tbc", bc, W).reshape(-1, 2)
    s = alpha.shape[0]
    px = np.clip((Q * s).astype(int), 0, s - 1)
    return P[alpha[px[:, 1], px[:, 0]] >= 0.5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    out = common.paths(ap.parse_args(common.script_args()).root)
    common.reset_scene()
    bpy.ops.import_scene.gltf(filepath=os.path.join(out["export"], "tree.glb"))
    alpha = common.read_image(os.path.join(out["textures"], "branch-color.png"))[..., 3]
    leaf = opaque_points(bpy.data.objects["tree-foliage"], alpha)
    kd = KDTree(len(leaf))
    for i, p in enumerate(leaf):
        kd.insert(p, i)
    kd.balance()
    with open(os.path.join(out["export"], "tree-anchors.json"), encoding="utf-8") as f:
        a = json.load(f)

    O = np.array([common.from_three(o["p"]) for o in a["ornaments"]])
    N = np.array([common.from_three(o["n"]) for o in a["ornaments"]])
    L = np.array([common.from_three(p) for p in a["lights"]])
    pair = np.linalg.norm(O[:, None] - O[None], axis=-1) + np.eye(len(O)) * 99
    near = lambda P: np.array([kd.find(p)[2] for p in P])
    q = lambda v: [round(float(x), 3) for x in np.quantile(v, [0, 0.5, 0.95, 1])]
    ball = O - [0, 0, 0.115]
    buried = np.array([len(kd.find_range(p, 0.095)) for p in ball])
    clear = np.array([sum(len(kd.find_range(p + n * d, 0.08)) for d in (0.2, 0.35, 0.5)) for p, n in zip(ball, N)])
    step = np.linalg.norm(np.diff(L, axis=0), axis=1)
    k = 60                                     # about one turn in the lower half
    trend = np.convolve(L[:, 2], np.ones(k) / k, "valid")
    sect = np.histogram(np.degrees(np.arctan2(O[:, 1], O[:, 0])) % 360, 8, (0, 360))[0]
    res = {
        "topper": a["topper"]["p"],
        "ornaments": {"count": len(O), "min_spacing": round(float(pair.min()), 3), "height": [round(float(O[:, 2].min()), 3), round(float(O[:, 2].max()), 3)],
                      "normal_length_error": float(np.round(np.abs(np.linalg.norm(N, axis=1) - 1).max(), 5)),
                      "outward_dot_min": round(float((N[:, :2] * O[:, :2] / np.linalg.norm(O[:, :2], axis=1)[:, None]).sum(1).min()), 3),
                      "leaf_distance_min_median_p95_max": q(near(O)),
                      "leaf_samples_inside_ball_median_max": [int(np.median(buried)), int(buried.max())],
                      "leaf_samples_in_front_median_max": [int(np.median(clear)), int(clear.max())],
                      "per_45_degree_sector": sect.tolist()},
        "lights": {"count": len(L), "height": [round(float(L[:, 2].min()), 3), round(float(L[:, 2].max()), 3)],
                   "step_min_median_p95_max": q(step), "leaf_distance_min_median_p95_max": q(near(L)),
                   "running_height_max_drop": round(float(max(0, -(np.diff(trend)).min())), 4),
                   "running_height_first_last": [round(float(trend[0]), 3), round(float(trend[-1]), 3)]},
    }
    rules = {
        "topper at 12": a["topper"]["p"] == [0, 12, 0],
        "ornaments >= 140": len(O) >= 140,
        "ornament spacing >= 0.45": pair.min() >= 0.45,
        "ornament height 1.4..10.5": O[:, 2].min() >= 1.4 and O[:, 2].max() <= 10.5,
        "ornament normals are unit and outward": res["ornaments"]["normal_length_error"] < 1e-3 and res["ornaments"]["outward_dot_min"] > 0.9,
        "ornament within 0.06 of a leaf": near(O).max() <= 0.06,
        "lights >= 700": len(L) >= 700,
        "light within 0.18 of a leaf": near(L).max() <= 0.18,
        "lights run bottom to top": res["lights"]["running_height_max_drop"] < 0.02 and trend[-1] > trend[0],
        "light step 0.08..0.6": step.min() >= 0.08 and step.max() <= 0.6,
        "ornament ball not buried": buried.max() <= 25,
    }
    res["rules"] = {k: bool(v) for k, v in rules.items()}
    target = os.path.join(out["export"], "stats.json")
    with open(target, encoding="utf-8") as f:
        stats = json.load(f)
    stats["tree_anchors"] = res
    common.write_json(target, stats)
    print(json.dumps(res, indent=1))
    limits = [n for n, v in stats["files"]["tree.glb"]["nodes"].items() if v.get("within_limit") is False]
    if limits or not all(rules.values()):
        raise SystemExit("CHECK FAILED: %s %s" % (limits, [k for k, v in rules.items() if not v]))
    print("CHECK PASSED")


main()
