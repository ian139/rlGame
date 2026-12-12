#!/usr/bin/env bash
# Export one CS2 map from the game VPKs with Source2Viewer-CLI (ValveResourceFormat) into the layout
# cs2.c's map_compiler reads. Usage: export_map.sh <game_csgo_dir_with_gameinfo> <map> <out_dir>
#   out_dir/                world.glb, world_physics_physics.glb (+ textures), maps/<map>/entities/*
#   out_dir/raw/            maps/<map>.nav and lightmap images as VRF decodes them
# Then run lightmaps_to_raw.py to make the raw 2048^2 lightmaps (see tools/cs2c/EXPORT.md).
set -euo pipefail
GAME="$1"; MAP="$2"; OUT="$3"
VRF="${VRF:-$HOME/opt/vrf-21.2/Source2Viewer-CLI}"
VPK="$GAME/maps/$MAP.vpk"
mkdir -p "$OUT" "$OUT/raw"
G=(--game "$GAME/gameinfo.gi" --threads "${THREADS:-8}")
GLTF=(--gltf_export_format glb --gltf_export_materials --gltf_export_extras)
# 1. render world (world nodes + entity models), with materials/textures and vmat extras
"$VRF" -i "$VPK" "${G[@]}" -f "maps/$MAP/world.vwrld_c" "${GLTF[@]}" -o "$OUT/w" -q
# 2. collision model (written as world_physics.glb + world_physics_physics.glb)
"$VRF" -i "$VPK" "${G[@]}" -f "maps/$MAP/world_physics.vmdl_c" "${GLTF[@]}" -o "$OUT/p" -q
# 3. entity lump (.vents text) and entity models (bomb-site / brush hulls -> <model>_physics.glb)
"$VRF" -i "$VPK" "${G[@]}" -f "maps/$MAP/entities/" "${GLTF[@]}" -o "$OUT" -q
#    (the glTF flags turn the entity lump into a .glb too; decompile it again as text)
"$VRF" -i "$VPK" -f "maps/$MAP/entities/default_ents.vents_c" -d -o "$OUT" -q
# 4. raw nav (no -d: copied as stored) and decoded lightmaps (irradiance EXR, shadows PNG)
"$VRF" -i "$VPK" -f "maps/$MAP.nav" -o "$OUT/raw" -q
"$VRF" -i "$VPK" "${G[@]}" -f "maps/$MAP/lightmaps/irradiance.vtex_c,maps/$MAP/lightmaps/direct_light_shadows.vtex_c,maps/$MAP/lightmaps/directional_irradiance.vtex_c" -d -o "$OUT/raw" -q
# 5. sky: env_sky's material; decompiling the .vmat also writes its SkyTexture as an equirectangular EXR
SKY=$(grep -A8 'skyname' "$OUT/maps/$MAP/entities/default_ents.vents" | grep -o 'materials/skybox/[a-z0-9_]*\.vmat' | head -1)
"$VRF" -i "$GAME/pak01_dir.vpk" "${G[@]}" -f "${SKY}_c" -d -o "$OUT/raw" -q
find "$OUT/raw/materials/skybox" -name '*_SkyTexture.exr'
find "$OUT" -maxdepth 4 -name "*.glb" | wc -l
