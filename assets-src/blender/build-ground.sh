#!/bin/bash
# Rebuild the village ground and the forest, then check them.
# usage: build-ground.sh [output-root] [--previews DIR]
# The output root defaults to assets-src. Any other folder receives the same layout.
# The shared textures, the branch atlas and tree.glb are always read from assets-src.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
previews=""
while [ $# -gt 0 ]; do
  case "$1" in
    --previews) mkdir -p "$2"; previews="$(cd "$2" && pwd)"; shift ;;
    *) mkdir -p "$1"; root="$(cd "$1" && pwd)" ;;
  esac
  shift
done
blender="${BLENDER_EXE:-/Applications/Blender.app/Contents/MacOS/Blender}"
export PYTHONDONTWRITEBYTECODE=1

run() {
  local script="$1"; shift
  echo "== $script"
  "$blender" -b --factory-startup --python-exit-code 1 -P "$here/$script" -- --root "$root" "$@"
}

run build-ground.py
run build-forest.py
run check-ground.py
if [ -n "$previews" ]; then
  run render-ground.py --buildings --out "$previews" --samples 128 --scale 1 --exposure 0.35 \
    --views spawn rink rink-back bonfire bonfire-close wall wall-behind north east south west forest-near
fi
echo "== done: $root"
