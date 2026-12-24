#!/bin/zsh
# Rebuilds the activity props from nothing: textures, props-activity.blend, activity-props.glb, measurements, preview.
#   assets-src/blender/props-build.sh [ROOT]
# ROOT is a folder with the layout of assets-src (default: assets-src of this repository).
set -e
here=${0:A:h}
root=${1:-${here:h}}
blender=${BLENDER_EXE:-/Applications/Blender.app/Contents/MacOS/Blender}
mkdir -p "$root"
for step in props-build props-check props-render; do
  "$blender" -b --factory-startup --python-exit-code 1 -P "$here/$step.py" -- --root "$root"
done
