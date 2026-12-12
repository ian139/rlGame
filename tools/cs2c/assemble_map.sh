#!/usr/bin/env bash
# Arrange export_map.sh output into the two trees map_compiler reads and convert the lightmaps.
# Usage: assemble_map.sh <cs2.c dir> <map> <export_dir>
#   <export_dir>/world.glb, world_physics_physics.glb, *.png, maps/<map>/entities/   (map_compiler <exported_dir>)
#   <export_dir>/v2/lightmaps/<map>/{irradiance_2048.f16,direct_shadows_2048.rgba8}  (map_compiler <exported_v2_dir>)
#   <export_dir>/v2/navs/maps/<map>.nav
set -euo pipefail
CS2C="$1"; MAP="$2"; E="$3"
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -d "$E/w/maps/$MAP" ]; then
  # render world + its textures to the top level (image URIs are bare file names next to the .glb)
  find "$E/w/maps/$MAP" -maxdepth 1 -type f ! -name world_physics.glb -exec mv -t "$E" {} +
  mv "$E/p/maps/$MAP/world_physics_physics.glb" "$E/"
  rm -rf "$E/w" "$E/p"
fi
mkdir -p "$E/v2/lightmaps/$MAP" "$E/v2/navs/maps"
cp "$E/raw/maps/$MAP.nav" "$E/v2/navs/maps/$MAP.nav"
BIN="$E/../lightmaps_to_raw"
g++ -O2 -fopenmp -std=c++17 -I "$CS2C/third_party" "$HERE/lightmaps_to_raw.cpp" "$CS2C/out/obj/miniz.o" -o "$BIN"
"$BIN" "$E/raw/maps/$MAP/lightmaps/irradiance.exr" "$E/raw/maps/$MAP/lightmaps/direct_light_shadows.png" "$E/v2/lightmaps/$MAP"
