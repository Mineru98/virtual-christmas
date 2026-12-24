#!/bin/bash
# Rebuild the tree from nothing: textures, meshes, anchors, tree.glb, stats, checks, previews.
# usage: build-tree.sh [output-root] [--no-previews]
# The output root defaults to assets-src. Any other folder receives the same layout.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
previews=1
for a in "$@"; do
  case "$a" in
    --no-previews) previews=0 ;;
    *) mkdir -p "$a"; root="$(cd "$a" && pwd)" ;;
  esac
done
blender="${BLENDER_EXE:-/Applications/Blender.app/Contents/MacOS/Blender}"
export PYTHONDONTWRITEBYTECODE=1

run() {
  local script="$1"; shift
  echo "== $script"
  "$blender" -b --factory-startup --python-exit-code 1 -P "$here/$script" -- --root "$root" "$@"
}

run build-textures.py
run build-tree.py
run measure-glb.py --files tree.glb
run check-tree.py
if [ "$previews" = 1 ]; then
  run render-tree.py --views full closeup
fi
echo "== done: $root"
