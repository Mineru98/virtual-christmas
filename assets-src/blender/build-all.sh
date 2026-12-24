#!/bin/bash
# Rebuild the tree and the village from the CC0 originals: materials, tree, buildings, ground and forest, village,
# lightmaps, measurements and previews. Characters and activity props have scripts of their own.
# usage: build-all.sh [output-root] [--quick]
# The output root defaults to assets-src, whose files are replaced. Any other folder first receives its own copy of the
# scripts and of textures/source and is then built without touching assets-src.
# --quick bakes at 1024 with 64 samples and renders small previews, to compare two runs or to try out a change.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source_root="$(dirname "$here")"
root="$source_root"
size=2048 samples=512 preview=()
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) size=1024 samples=64 preview=(--scale 0.5 --samples 64) ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) mkdir -p "$1"; root="$(cd "$1" && pwd -P)" ;;
  esac
  shift
done
blender="${BLENDER_EXE:-/Applications/Blender.app/Contents/MacOS/Blender}"
export PYTHONDONTWRITEBYTECODE=1
# colours of the web page, used by the previews only
export VILLAGE_WEB_SRC="${VILLAGE_WEB_SRC:-$(dirname "$source_root")/src}"

if [ ! -d "$here/textures/source" ]; then
  echo "textures/source is missing. credits.md lists the files to download." >&2
  exit 1
fi
if [ "$root" != "$source_root" ]; then
  mkdir -p "$root/blender/textures"
  for f in "$here"/*.py "$here"/*.sh; do
    case "$(basename "$f")" in
      character*|activity*|props*) ;;
      *) cp "$f" "$root/blender/" ;;
    esac
  done
  cp -R "$here/textures/source" "$root/blender/textures/"
fi
cd "$root/blender"

step() {
  local start=$SECONDS name="$1"; shift
  echo "==== $name"
  "$@"
  echo "==== $name took $((SECONDS - start)) s"
}
run() {
  local script="$1"; shift
  "$blender" -b --factory-startup --python-exit-code 1 -P "$root/blender/$script" -- --root "$root" "$@"
}

step materials ./build-materials.sh
step tree ./build-tree.sh "$root"
step buildings ./build-buildings.sh "$root"
step ground ./build-ground.sh "$root"
step village ./build-village.sh "$root"
step lightmaps run bake-lightmaps.py --size "$size" --samples "$samples"
step measure run measure-glb.py --files tree.glb village.glb forest.glb
step previews run render-village.py ${preview[@]+"${preview[@]}"}
echo "==== done in $SECONDS s: $root"
