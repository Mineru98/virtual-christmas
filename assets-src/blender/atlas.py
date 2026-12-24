"""Layout of the foliage atlas in texels, origin at the bottom left (Blender UV order).

Each cell is (x, y, width, height, inner margin). Branches grow from the left edge to the right.
"""
SIZE = 1024
CELLS = {
    "long-a": (0, 0, 512, 200, 9),
    "long-b": (512, 0, 512, 200, 9),
    "wide-a": (0, 200, 512, 312, 9),
    "wide-b": (512, 200, 512, 312, 9),
    "snowy-a": (0, 512, 512, 256, 9),
    "snowy-b": (512, 512, 512, 256, 9),
    "tip-a": (0, 768, 256, 256, 9),
    "tip-b": (256, 768, 256, 256, 9),
    "snow-a": (512, 768, 256, 256, 16),
    "snow-b": (768, 768, 256, 256, 16),
}
