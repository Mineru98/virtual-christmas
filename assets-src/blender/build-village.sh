#!/bin/bash
# Join buildings and ground, lay out the lightmap UVs, export village.glb and colliders.json, check and measure them.
# usage: build-village.sh [output-root] [--images DIR]
# The output root defaults to assets-src and must already hold the results of build-buildings.sh and build-ground.sh.
# Export files are built in a temporary root first and only moved into place when every check has passed.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
images=()
while [ $# -gt 0 ]; do
  case "$1" in
    --images) mkdir -p "$2"; images=(--image "$(cd "$2" && pwd)"); shift 2 ;;
    *) root="$(cd "$1" && pwd)"; shift ;;
  esac
done
blender="${BLENDER_EXE:-/Applications/Blender.app/Contents/MacOS/Blender}"
export PYTHONDONTWRITEBYTECODE=1
work="$(cd "$(mktemp -d)" && pwd -P)"         # a path through a symbolic link would break the texture paths
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/blender" "$work/export"
cp "$root"/blender/village-{buildings,ground}.blend "$root"/blender/colliders-{buildings,ground}.json "$work/blender/"

run() {
  local script="$1"; shift
  echo "== $script"
  "$blender" -b --factory-startup --python-exit-code 1 -P "$here/$script" -- "$@"
}

run assemble-village.py --root "$work"
run check-village.py --root "$work" ${images[@]+"${images[@]}"}
# saving again from Blender keeps the relative texture paths right
"$blender" -b --factory-startup --python-exit-code 1 "$work/blender/village.blend" --python-expr \
  "import bpy, sys; bpy.context.preferences.filepaths.save_version = 0; bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1], compress=True, relative_remap=True)" -- "$root/blender/village.blend"
for f in village.glb colliders.json; do
  cp "$work/export/$f" "$root/export/.$f.part"
  mv "$root/export/.$f.part" "$root/export/$f"
done
run measure-glb.py --root "$root" --files village.glb forest.glb
echo "== done: $root"
