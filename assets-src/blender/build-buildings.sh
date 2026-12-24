#!/bin/bash
# Rebuild the village buildings from nothing: village-buildings.blend, colliders-buildings.json, checks.
# usage: build-buildings.sh [output-root] [--render DIR]
# The output root defaults to assets-src; files go to <output-root>/blender. Textures are read from this folder.
# --render writes the check renders (portrait from the spawn point, every building) to DIR.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
render=""
while [ $# -gt 0 ]; do
  case "$1" in
    --render) mkdir -p "$2"; render="$(cd "$2" && pwd)"; shift 2 ;;
    *) mkdir -p "$1"; root="$(cd "$1" && pwd)"; shift ;;
  esac
done
blender="${BLENDER_EXE:-/Applications/Blender.app/Contents/MacOS/Blender}"
export PYTHONDONTWRITEBYTECODE=1

run() {
  local script="$1"; shift
  echo "== $script"
  "$blender" -b --factory-startup --python-exit-code 1 -P "$here/$script" -- --root "$root" "$@"
}

run build-buildings.py
run check-buildings.py
if [ -n "$render" ]; then
  run render-buildings.py --out "$render" --samples 128 --views spawn wide \
    plaza:cottage-a plaza:cottage-c plaza:cottage-d plaza:shop-bakery plaza:church plaza:stall-a plaza:stall-b \
    near:cottage-a near:cottage-b near:cottage-c near:cottage-d near:shop-bakery near:shop-toy near:church
fi
echo "== done: $root"
