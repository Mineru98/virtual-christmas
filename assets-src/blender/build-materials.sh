#!/bin/bash
# Rebuild textures/<material>/*.png and textures/glow/* from the CC0 originals in textures/source.
# Options are passed on: --only snow,ice   --out DIR
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
blender="${BLENDER_EXE:-/Applications/Blender.app/Contents/MacOS/Blender}"
"$blender" -b --factory-startup --python-exit-code 1 -P "$here/materials.py" -- "$@"
