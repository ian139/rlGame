#!/usr/bin/env bash
# Export the character, weapon and viewmodel sources cs2.c's model_compiler reads, with Source2Viewer-CLI.
# Usage: export_models.sh <game_csgo_dir_with_gameinfo> <out_dir>
#   out_dir/anims/ctm_sas/ctm_sas.glb, out_dir/anims/tm_phoenix/tm_phoenix.glb   (agent models: third-person body,
#       gloves, first-person arms + sleeves, skeleton, and the AnimGraph2 clips below, named by clip path)
#   out_dir/weapons/<dir>/<weapon>.glb                                          (weapons/models/*, 52 world models)
# model_compiler <out_dir>/anims <out_dir>/weapons <out.cs2mdl>
set -euo pipefail
GAME="$1"; OUT="$2"
VRF="${VRF:-$HOME/opt/vrf-21.2/Source2Viewer-CLI}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PAK="$GAME/pak01_dir.vpk"
G=(--game "$GAME/gameinfo.gi" --threads "${THREADS:-8}" -q)
GLTF=(--gltf_export_format glb --gltf_export_materials --gltf_export_extras)
# Clips model_compiler samples (it looks them up by full clip path; the list filter matches the clip's short name).
ANIMS=idle_rifle,run_n_rifle,run_e_rifle,run_w_rifle,run_s_rifle,idle_crouch_rifle,jump_stand_rifle,idle_pistol,run_n_pistol,idle_knife,run_n_knife
for s in glock hkp deagle ak m4a4 awp; do ANIMS+=",idle_$s,reload_$s,draw_$s,shoot1_$s"; done
for s in smoke knife default_t c4; do ANIMS+=",idle_$s,draw_$s"; done
mkdir -p "$OUT/tmp"
for c in ctm_sas tm_phoenix; do
  "$VRF" -i "$PAK" "${G[@]}" -f "agents/models/$c/$c.vmdl_c" "${GLTF[@]}" --gltf_animation_list "$ANIMS" -o "$OUT/tmp"
  mkdir -p "$OUT/anims/$c"
  # textures are written next to the .glb; move the whole folder so the relative URIs stay valid
  cp -a "$OUT/tmp/agents/models/$c/." "$OUT/anims/$c/"
done
# weapon world models: the 52 paths model_compiler lists (wpn_list.txt), under weapons/models/
FILTER=$(sed 's#^#weapons/models/#' "$HERE/wpn_list.txt" | paste -sd, -)
"$VRF" -i "$PAK" "${G[@]}" -f "$FILTER" "${GLTF[@]}" -o "$OUT/tmp"
rm -rf "$OUT/weapons"; mv "$OUT/tmp/weapons/models" "$OUT/weapons"
rm -rf "$OUT/tmp"
ls -R "$OUT/anims" | head; find "$OUT/weapons" -name '*.glb' | wc -l
