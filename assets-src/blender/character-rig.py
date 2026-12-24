"""Shared skeleton and body dimensions for character-a and character-b.

    import sys, importlib
    sys.path.insert(0, "<repo>/assets-src/blender")
    rig = importlib.import_module("character-rig")
    arm_obj = rig.build_armature("a")            # object and armature data are named character-a
    rig.joints("b")["hand-l"]                    # bone head, metres, Blender axes
    rig.tails("b")["hand-l"]                     # bone tail (finger tip for the hand)
    rig.contacts("a")["heel-l"]                  # (bone, (x, y, z)) sole points
    rig.palms("a")["l"]                          # hand centre, palm surface, palm normal, thumb direction, finger tip
    rig.dims("a")["beanie"]                      # measured outfit dimensions

Only build_armature needs bpy. Everything else is plain data and also works in a normal Python.

Axes: Blender, metres, Z up, the character looks along -Y, its left side is +X.
Bind pose: A pose, arms 45 degrees down. The palms face the thighs and the thumbs point forward (-Y).
Character b keeps the head of a unchanged (moved down by 0.080) and scales everything below the neck by 0.9128.
"""

CHARACTERS = ("a", "b")
HEIGHT = {"a": 1.50, "b": 1.42}
BODY_SCALE = {"a": 1.0, "b": 0.9128}
HEAD_SHIFT = {"a": 0.0, "b": -0.080}

# name, parent, head of a, head of b. "-l" rows are mirrored to "-r".
_TABLE = (
    ("root", None, (0, 0, 0), (0, 0, 0)),
    ("hips", "root", (0, 0.005, 0.470), (0, 0.005, 0.429)),
    ("spine", "hips", (0, 0.005, 0.560), (0, 0.005, 0.511)),
    ("chest", "spine", (0, 0.005, 0.690), (0, 0.005, 0.630)),
    ("neck", "chest", (0, 0.005, 0.865), (0, 0.005, 0.790)),
    ("head", "neck", (0, 0, 0.930), (0, 0, 0.850)),
    ("pompom", "head", (0, 0, 1.395), (0, 0, 1.315)),
    ("shoulder-l", "chest", (0.045, 0.005, 0.835), (0.041, 0.005, 0.762)),
    ("upper-arm-l", "shoulder-l", (0.145, 0.005, 0.818), (0.132, 0.005, 0.747)),
    ("lower-arm-l", "upper-arm-l", (0.269, 0.017, 0.695), (0.246, 0.016, 0.634)),
    ("hand-l", "lower-arm-l", (0.393, 0.005, 0.572), (0.359, 0.005, 0.522)),
    ("upper-leg-l", "hips", (0.085, 0.005, 0.455), (0.078, 0.005, 0.415)),
    ("lower-leg-l", "upper-leg-l", (0.085, -0.005, 0.262), (0.078, -0.005, 0.239)),
    ("foot-l", "lower-leg-l", (0.085, 0.015, 0.075), (0.078, 0.014, 0.068)),
    ("toe-l", "foot-l", (0.085, -0.070, 0.025), (0.078, -0.064, 0.023)),
    ("scarf-1", "chest", (0.115, -0.150, 0.855), (0.105, -0.137, 0.780)),
    ("scarf-2", "scarf-1", (0.120, -0.168, 0.765), (0.110, -0.153, 0.698)),
    ("scarf-3", "scarf-2", (0.124, -0.172, 0.680), (0.113, -0.157, 0.621)),
    ("hem-front-l", "hips", (0.100, -0.135, 0.545), (0.091, -0.123, 0.497)),
    ("hem-side-l", "hips", (0.195, 0.005, 0.545), (0.178, 0.005, 0.497)),
    ("hem-back-l", "hips", (0.100, 0.145, 0.545), (0.091, 0.132, 0.497)),
    ("hair-back-1", "head", (0, 0.150, 1.030), (0, 0.150, 0.950)),
    ("hair-back-2", "hair-back-1", (0, 0.190, 0.845), (0, 0.190, 0.765)),
    ("hair-l-1", "head", (0.180, 0.020, 1.020), (0.180, 0.020, 0.940)),
    ("hair-l-2", "hair-l-1", (0.205, 0, 0.885), (0.205, 0, 0.805)),
)

# Tails of a. Spine, neck and head tails are exactly vertical, so those joints have an identity
# rest rotation in glTF. Every other tail is the next joint or the end point of the part.
_TAILS = {
    "root": (0, 0, 0.100),
    "hips": (0, 0.005, 0.560),
    "spine": (0, 0.005, 0.690),
    "chest": (0, 0.005, 0.865),
    "neck": (0, 0.005, 0.930),
    "head": (0, 0, 1.395),
    "pompom": (0, 0, 1.470),
    "shoulder-l": (0.145, 0.005, 0.818),
    "upper-arm-l": (0.269, 0.017, 0.695),
    "lower-arm-l": (0.393, 0.005, 0.572),
    "hand-l": (0.499, 0, 0.466),
    "upper-leg-l": (0.085, -0.005, 0.262),
    "lower-leg-l": (0.085, 0.015, 0.075),
    "foot-l": (0.085, -0.070, 0.025),
    "toe-l": (0.085, -0.135, 0.022),
    "scarf-1": (0.120, -0.168, 0.765),
    "scarf-2": (0.124, -0.172, 0.680),
    "scarf-3": (0.127, -0.172, 0.592),
    "hem-front-l": (0.100, -0.135, 0.385),
    "hem-side-l": (0.195, 0.005, 0.385),
    "hem-back-l": (0.100, 0.145, 0.385),
    "hair-back-1": (0, 0.190, 0.845),
    "hair-back-2": (0, 0.195, 0.645),
    "hair-l-1": (0.205, 0, 0.885),
    "hair-l-2": (0.195, -0.030, 0.795),
}

# Local Z of the bone points as close as possible to this direction. Default: forward.
_ROLL = {"foot-l": (0, 0, 1), "toe-l": (0, 0, 1)}

_HEAD_PARTS = ("head", "pompom", "hair-back-1", "hair-back-2", "hair-l-1", "hair-l-2")

# Sole points of a on the floor, bound to one bone. "ball" sits under the toe joint.
_CONTACTS = {
    "heel": ("foot", (0.085, 0.070, 0.0)),
    "heel-in": ("foot", (0.045, 0.055, 0.0)),
    "heel-out": ("foot", (0.125, 0.055, 0.0)),
    "ball": ("toe", (0.085, -0.070, 0.0)),
    "ball-in": ("toe", (0.018, -0.070, 0.0)),
    "ball-out": ("toe", (0.152, -0.070, 0.0)),
    "toe": ("toe", (0.085, -0.130, 0.0)),
    "toe-in": ("toe", (0.045, -0.115, 0.0)),
    "toe-out": ("toe", (0.125, -0.115, 0.0)),
}

# Bind pose hand of a: middle of the hand on the bone axis, centre of the palm surface
# (0.055 from the axis along the palm normal, the mitten gives by about 8 mm), palm normal, thumb direction, finger tip.
_PALM = {
    "center": (0.446, 0.0025, 0.519),
    "surface": (0.4071, 0.0025, 0.4801),
    "normal": (-0.7071, 0.0, -0.7071),
    "thumb": (0.0, -1.0, 0.0),
    "tip": (0.499, 0.0, 0.466),
}

# Front view measurements of the reference drawing. "rx" is half width, "ry" half depth.
# Depths of a are the recommended values; depths of b follow the same proportions.
DIMS = {
    "a": {
        "pompom": {"z": 1.434, "r": 0.066},
        "beanie": {"top": 1.406, "rx": 0.245, "ry": 0.240},
        "beanie-cuff": {"z0": 1.143, "z1": 1.246, "rx": 0.268, "ry": 0.262},
        "head": {"z": 1.129, "rx": 0.221, "ry": 0.200, "chin": 0.917},
        "ear": {"x": 0.221, "z": 1.096, "r": 0.038},
        "eye": {"x": 0.085, "z": 1.067, "rx": 0.022, "rz": 0.028},
        "nose": {"z": 1.034, "rx": 0.014},
        "blush": {"x": 0.141, "z": 1.016, "rx": 0.038, "rz": 0.024},
        "mouth": {"rx": 0.038, "z-end": 1.002, "z-mid": 0.985, "thickness": 0.011},
        "scarf-ring": {"z0": 0.846, "z1": 0.973, "rx": 0.197, "ry": 0.165},
        "scarf-tail": {"x0": 0.056, "x1": 0.183, "z-end": 0.590},
        "arm": {"r": 0.066, "cuff": 0.075},
        "glove": {"rx": 0.071, "length": 0.150},
        "leg": {"r": 0.056},
        "boot": {"rx": 0.075, "y0": -0.135, "y1": 0.075, "sole": 0.042},
        "boot-cuff": {"z0": 0.146, "z1": 0.207, "rx": 0.085},
        "torso-chest": {"z": 0.851, "rx": 0.179, "ry": 0.125},
        "torso-hem": {"rx": 0.202, "ry": 0.155, "z-side": 0.400, "z-front": 0.371, "rim": 0.0},
    },
    "b": {
        "pompom": {"z": 1.354, "r": 0.066},
        "beanie": {"top": 1.326, "rx": 0.245, "ry": 0.240},
        "beanie-cuff": {"z0": 1.063, "z1": 1.166, "rx": 0.268, "ry": 0.262},
        "head": {"z": 1.049, "rx": 0.221, "ry": 0.200, "chin": 0.837},
        "eye": {"x": 0.085, "z": 0.987, "rx": 0.022, "rz": 0.028},
        "nose": {"z": 0.954, "rx": 0.014},
        "blush": {"x": 0.141, "z": 0.936, "rx": 0.038, "rz": 0.024},
        "mouth": {"rx": 0.038, "z-end": 0.922, "z-mid": 0.905, "thickness": 0.011},
        "scarf-ring": {"z0": 0.773, "z1": 0.893, "rx": 0.180, "ry": 0.151},
        "scarf-tail": {"x0": 0.052, "x1": 0.167, "z-end": 0.539},
        "arm": {"r": 0.060, "cuff": 0.069},
        "glove": {"rx": 0.064, "length": 0.137},
        "leg": {"r": 0.052},
        "boot": {"rx": 0.069, "y0": -0.123, "y1": 0.068, "sole": 0.039},
        "boot-cuff": {"z0": 0.133, "z1": 0.189, "rx": 0.077},
        "torso-chest": {"z": 0.777, "rx": 0.150, "ry": 0.115},
        "torso-hem": {"rx": 0.249, "ry": 0.210, "z-side": 0.343, "z-front": 0.307, "rim": 0.030},
        "buttons": {"z": (0.659, 0.552, 0.444), "width": 0.103, "height": 0.030},
        "hair": {"back-z0": 0.554, "back-z1": 0.597, "rx": 0.240, "front-z": 0.717},
    },
}


def _mirror(p):
    return (-p[0], p[1], p[2])


def _other(name):
    """Name on the right side for a left name, None for a centre bone."""
    if name.endswith("-l"):
        return name[:-2] + "-r"
    if name.startswith("hair-l-"):
        return "hair-r-" + name[7:]
    return None


def _build_tables():
    order, parent, head = [], {}, {"a": {}, "b": {}}
    for name, par, a, b in _TABLE:
        order.append(name)
        parent[name] = par
        head["a"][name], head["b"][name] = tuple(map(float, a)), tuple(map(float, b))
    for name, par, a, b in _TABLE:
        right = _other(name)
        if right:
            order.append(right)
            parent[right] = _other(par) or par
            head["a"][right], head["b"][right] = _mirror(head["a"][name]), _mirror(head["b"][name])
    # parents before children
    done, queue = [], list(order)
    while queue:
        for n in queue:
            if parent[n] is None or parent[n] in done:
                done.append(n)
                queue.remove(n)
                break
    return tuple(done), parent, head


BONES, PARENT, _HEADS = _build_tables()
assert len(BONES) == 38


def to_character(char, p, head_part=False):
    """Converts a point of character a to the same place on `char`."""
    if head_part:
        return (p[0], p[1], p[2] + HEAD_SHIFT[char])
    s = BODY_SCALE[char]
    return (p[0] * s, p[1] * s, p[2] * s)


def joints(char):
    """Bone name -> head position."""
    return dict(_HEADS[char])


def tails(char):
    """Bone name -> tail position."""
    first_child = {
        "shoulder-l": "upper-arm-l", "upper-arm-l": "lower-arm-l", "lower-arm-l": "hand-l",
        "upper-leg-l": "lower-leg-l", "lower-leg-l": "foot-l", "foot-l": "toe-l",
        "scarf-1": "scarf-2", "scarf-2": "scarf-3",
        "hair-back-1": "hair-back-2", "hair-l-1": "hair-l-2",
    }
    heads = _HEADS[char]
    out = {}
    for name, p in _TAILS.items():
        if name in first_child:
            q = heads[first_child[name]]
        elif name in ("hips", "spine", "chest", "neck"):
            above = {"hips": "spine", "spine": "chest", "chest": "neck", "neck": "head"}[name]
            q = (heads[name][0], heads[name][1], heads[above][2])
        elif name == "root":
            q = p
        else:
            q = to_character(char, p, name in _HEAD_PARTS)
            if name.startswith("hem-"):
                q = (heads[name][0], heads[name][1], q[2])
        out[name] = tuple(q)
        right = _other(name)
        if right:
            out[right] = _mirror(q)
    return out


def contacts(char):
    """Sole points: name-l / name-r -> (bone, position)."""
    out = {}
    for name, (bone, p) in _CONTACTS.items():
        q = to_character(char, p)
        out[name + "-l"] = (bone + "-l", q)
        out[name + "-r"] = (bone + "-r", _mirror(q))
    return out


def palms(char):
    """"l" / "r" -> bone, center, surface, normal, thumb, tip in the bind pose."""
    c, t = to_character(char, _PALM["center"]), to_character(char, _PALM["tip"])
    left = {"bone": "hand-l", "center": c, "surface": to_character(char, _PALM["surface"]), "normal": _PALM["normal"], "thumb": _PALM["thumb"], "tip": t}
    right = {"bone": "hand-r"}
    right.update({k: _mirror(v) for k, v in left.items() if k != "bone"})
    return {"l": left, "r": right}


def dims(char):
    return DIMS[char]


def roll_axis(name):
    """Direction the local Z axis of the bone is turned towards."""
    left = name[:-2] + "-l" if name.endswith("-r") else name
    return _ROLL.get(left, (0, -1, 0))


def build_armature(char, collection=None):
    """Creates the armature object `character-<char>` in the bind pose and returns it."""
    import bpy
    from mathutils import Vector

    name = "character-" + char
    data = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, data)
    (collection or bpy.context.scene.collection).objects.link(obj)
    view = bpy.context.view_layer
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for o in list(view.objects.selected):
        o.select_set(False)
    view.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    heads, ends = joints(char), tails(char)
    for n in BONES:
        b = data.edit_bones.new(n)
        b.head, b.tail = Vector(heads[n]), Vector(ends[n])
        b.use_connect = False
        b.use_deform = n != "root"
        b.align_roll(Vector(roll_axis(n)))
    for n in BONES:
        if PARENT[n]:
            data.edit_bones[n].parent = data.edit_bones[PARENT[n]]
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
    data.display_type = "OCTAHEDRAL"
    return obj


if __name__ == "__main__":
    for c in CHARACTERS:
        h, t = joints(c), tails(c)
        print("character-" + c, len(BONES), "bones")
        for n in BONES:
            print("  %-14s %-12s %s %s" % (n, PARENT[n], tuple(round(v, 3) for v in h[n]), tuple(round(v, 3) for v in t[n])))
