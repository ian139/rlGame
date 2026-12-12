# Baking cs2.c assets from real CS2 files (de_dust2 + model pack)

cs2.c's `docs/SETUP.md` says `map_compiler` and `model_compiler` read VPKs. They do not: both read a
Source 2 Viewer CLI (ValveResourceFormat, VRF) glTF export plus a few raw files from the author's private
`/scratch/cs2sim/assets/...` tree. These steps rebuild that tree from the game files with stock VRF and
two small converters here. Tested on Unity 2026-12-12 with cs2.c `f871e70` (+ `patches/cs2c`), VRF 21.2,
CS2 depot files from 2026-12-11.

Nothing in this tree is committed: exports and baked packs are Valve assets. Outputs live in
`$WS/cs2c_assets/` (`$WS=/scratch4/workspace/irapko_umass_edu-cs2rl`).

## 0. Tools (no root, no .NET install: the VRF CLI release is self-contained)

```bash
mkdir -p ~/opt/vrf-21.2 && cd ~/opt/vrf-21.2
curl -sL -o cli.zip https://github.com/ValveResourceFormat/ValveResourceFormat/releases/download/21.2/cli-linux-x64.zip
unzip -oq cli.zip && rm cli.zip && chmod +x Source2Viewer-CLI
```

cs2.c's own `map_compiler`/`model_compiler` are built with `-march=native` on a GPU node and die with
"Illegal instruction" on Unity CPU nodes; build portable copies (same source) on a CPU node:

```bash
cd $WS/cs2.c   # built tree (needs out/obj/miniz.o)
g++ -O3 -std=c++20 -fopenmp -march=x86-64-v2 -I src -I third_party src/tools/map_compiler.cpp out/obj/miniz.o -o $WS/cs2c_assets/bin/map_compiler
g++ -O3 -std=c++20 -fopenmp -march=x86-64-v2 -I src -I third_party src/tools/model_compiler.cpp -o $WS/cs2c_assets/bin/model_compiler
```

## 1. Game tree VRF can resolve dependencies in

The depot download has `game/csgo/{pak01_dir.vpk, pak01_*.vpk, maps/}` but no `gameinfo.gi`, so VRF cannot
find materials/textures referenced from the map. Make a symlinked tree with a minimal one (the original
files stay untouched):

```bash
G=$WS/cs2c_assets/gametree/game/csgo; mkdir -p $G && cd $G
for f in $WS/cs2_files/cs2/game/csgo/*.vpk; do ln -sf $f .; done
ln -sfn $WS/cs2_files/cs2/game/csgo/maps maps
printf '"GameInfo"\n{\n\tgame\t"Counter-Strike 2"\n\tFileSystem\n\t{\n\t\tSearchPaths\n\t\t{\n\t\t\tGame\tcsgo\n\t\t\tMod\tcsgo\n\t\t}\n\t}\n}\n' > gameinfo.gi
```

The depot has no shader VPKs, so VRF prints `Failed to find shader "csgo_*.vfx"`; it does not affect
the export (materials keep their vmat params and texture names).

## 2. Export (CPU job, ~2 min map + ~3 min models with 8-16 threads)

```bash
THREADS=16 tools/cs2c/export_map.sh $G de_dust2 $WS/cs2c_assets/export/de_dust2
THREADS=8  tools/cs2c/export_models.sh $G $WS/cs2c_assets/export/models     # needs wpn_list.txt next to it
```

`export_map.sh` writes (VRF keeps VPK paths under each output folder):

| VRF input | output | read by map_compiler as |
|---|---|---|
| `maps/de_dust2/world.vwrld_c` (glb + materials + extras) | `w/maps/de_dust2/world.glb` + 560 PNGs | `<exported>/world.glb`, `<uri>.png` |
| `maps/de_dust2/world_physics.vmdl_c` | `p/maps/de_dust2/world_physics_physics.glb` | `<exported>/world_physics_physics.glb` |
| `maps/de_dust2/entities/*` (glb) | `maps/de_dust2/entities/<model>_physics.glb` | bomb-site and brush hulls |
| `maps/de_dust2/entities/default_ents.vents_c` (plain `-d`, no glTF flags, or it becomes a .glb) | `maps/de_dust2/entities/default_ents.vents` | spawns, sun, bomb sites |
| `maps/de_dust2.nav` (no `-d`: copied raw; with `-d` VRF turns it into a .glb) | `raw/maps/de_dust2.nav` (v36) | `<v2>/navs/maps/de_dust2.nav` |
| `maps/de_dust2/lightmaps/irradiance.vtex_c` (BC6H 8192²) | `raw/.../irradiance.exr` | converted, below |
| `maps/de_dust2/lightmaps/direct_light_shadows.vtex_c` (BC7 8192²) | `raw/.../direct_light_shadows.png` | converted, below |
| env_sky material `materials/skybox/sky_de_dust2.vmat_c` (from pak01) | `raw/materials/skybox/sky_de_dust2_exr_908a35ba_SkyTexture.exr` (2048x1024 equirect) | `<skybox_exr>` |

`export_models.sh` writes `anims/{ctm_sas,tm_phoenix}/<name>.glb` from `agents/models/<name>/<name>.vmdl_c`
(not `characters/models/...`, which are one-mesh stubs) with `--gltf_animation_list` set to the 75 AnimGraph2
clips model_compiler samples. VRF names clips by their resource path
(`animation/anims/viewmodel/rifle/rifle_ak/reload_ak`), which is what model_compiler looks up, and the agent
models already carry the meshes it filters on (`.thirdperson_body`, `.thirdperson_default_gloves`,
`.firstperson_default_gloves_arms`, `.firstperson_sleeves`). Weapons: the 52 `weapons/models/<rel>.vmdl_c`
paths in `wpn_list.txt` (taken from `kWorldWpns` in model_compiler.cpp) to `weapons/<rel>.glb`.

## 3. Arrange + lightmaps (CPU)

```bash
tools/cs2c/assemble_map.sh $WS/cs2.c de_dust2 $WS/cs2c_assets/export/de_dust2
```

Moves `world.glb`, its PNGs and `world_physics_physics.glb` to the top of the export dir, copies the nav to
`v2/navs/maps/`, builds `lightmaps_to_raw.cpp` (tinyexr + stb from cs2.c's `third_party`) and writes
`v2/lightmaps/de_dust2/irradiance_2048.f16` (2048² RGBA16F, 32 MiB) and `direct_shadows_2048.rgba8`
(2048² RGBA8, 16 MiB). CS2 now ships these at 8192²; cs2.c's format is fixed at `CS2_LM_SIZE = 2048`, so each
output texel is the mean of a 4x4 block over the texels Valve wrote (irradiance RGB > 0), keeping chart edges
from darkening against the empty atlas. 99.1% of output texels are covered.

## 4. Bake

```bash
E=$WS/cs2c_assets/export/de_dust2
$WS/cs2c_assets/bin/map_compiler de_dust2 $E $WS/cs2c_assets/cache/de_dust2.cs2map $E/v2 \
    $E/raw/materials/skybox/sky_de_dust2_exr_908a35ba_SkyTexture.exr          # ~5 s, 1.08 GB
M=$WS/cs2c_assets/export/models
$WS/cs2c_assets/bin/model_compiler $M/anims $M/weapons $WS/cs2c_assets/cache/cs2_models.cs2mdl   # ~30 s, 2.0 GB
```

`cs2_wm_create` finds the model pack as `cs2_models.cs2mdl` next to the map. map_compiler receipts on this
export: 4.54 M visual tris, 693 materials, 243 albedo + 190 PBR layers, 433 k physics tris, 15 + 15 spawns,
bomb sites from the entity hulls (identical to cs2.c's built-in measured table), nav 2242 areas with 100% of
spawn/site paths reachable, lightmap orientation check 83.6% as stored vs 55.5% flipped (pass), sky yaw
102.4°. model_compiler: 492 models, all 589 attachment/pose checks PASS.

## 5. Verify on a GPU (L40S, `tools/cs2c/render_dust2.sbatch`, 43 s)

```bash
test_assets $WS/cs2c_assets/cache/de_dust2.cs2map
PYTHONPATH=src python scripts/cs2c_render_sample.py --lib <libcs2.so> --map $WS/cs2c_assets/cache/de_dust2.cs2map --out <dir>
```

`cs2c_render_sample.py` renders 448x252, FOV 106.26°, comp 5v5, after 24 zero-action decisions, and
diffs renders with players / viewmodel toggled off to count their pixels. Result: `test_assets` PASS (0 failures),
players in 13/16 envs, viewmodel in 16/16; `cs2_bench` on de_dust2 at 64x64 N=4096: native 78k fps, CUDA fast
215k fps (49 dB vs native), OptiX unavailable. The binaries used are the sm_89 build of `$WS/cs2.c` copied to
`$WS/cs2c_assets/bin/sm89/`. Sample frame: `docs/assets/cs2c_de_dust2_sample.png`.

## Not reproduced (optional inputs, not used by `CS2CVecEnv`)

- **3D skybox** (`/scratch/cs2sim/assets/exported_v4/skyboxes/<map>/skybox.glb`, hard-coded in
  map_compiler): skipped when absent. Dust2's distant buildings are not in the map then; the 2D sky is.
- **`all_maps_coll_attrs.json`** (hard-coded `/scratch/cs2sim/oracle/`): per-physics-node `exclude_player`
  flags; skipped when absent, so no group gets `PF_NO_PLAYER`.
- **`cs2_skel.bin`** (continuous GPU skinning): `scripts/export_skeleton.py` converts a `cs2_skel.npz` made by
  an unpublished script, with material ids hard-coded to the author's pack (CT 59..63, T 64..68; ours differ).
  Only loaded through `cs2_wm_load_visual_assets`, which our wrapper does not call; models then use the
  baked pose slots.
- **`.vpost` profiles / 32³ LUTs** (`parse_lighting.py`, `export_lighting.py`): hard-coded paths to the
  author's private export; optional in the renderer (`has_vprof`), not loaded by our wrapper.

## Fidelity guesses to keep in mind

- Lightmaps are 4x downsampled (8192² → 2048²), so baked GI and sun shadows are blurrier than in game,
  and small charts can bleed into neighbours within a 4x4 block.
- Irradiance is used as VRF decodes the BC6H texture (no extra scale); the sky EXR ignores the vmat's
  `g_flBrightnessExposureBias 0.765`. Whether the author applied either is unknown.
- `directional_irradiance` (Valve's directional lightmap) is exported but cs2.c has no slot for it.
- cs2.c draws a green crosshair even with no HUD; live frames have CS2's own crosshair, which may differ.
- In the sample, bots are often caught mid-jump: cs2.c's game logic, not the assets.
