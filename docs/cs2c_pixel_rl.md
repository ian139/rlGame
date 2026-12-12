# cs2.c pixel-RL harness (track stage 4, main thread)

Plumbing for training VisualActionPolicy on cs2.c (github.com/Infatoshi/cs2.c, MIT) on Unity GPUs.
Gate: no long training until the Data thread's transfer gate (stage 3) passes; until then only short
runs on the zero-VPK synthetic arena.

## Pieces

| Piece | Where |
|---|---|
| Real de_dust2 `.cs2map` + model pack (export + bake steps) | `tools/cs2c/EXPORT.md`; built files on Unity in `$WS/cs2c_assets/cache/`; render check `scripts/cs2c_render_sample.py` |
| Synthetic arena as files the C API loads (`.cs2map` + stub model pack) | `tools/cs2c/export_synthetic_arena.cpp`; built files on Unity in `$WS/cs2c_rl/arena/` |
| Batched env over `libcs2.so` (ctypes, torch CUDA buffers, current stream) | `src/cs2rl/cs2c/env.py` (`CS2CVecEnv`) |
| Policy action -> cs2.c `[N, 6]` rows | `src/cs2rl/cs2c/actions.py` (`ActionMapper`) |
| JPEG q50 round trip (nvJPEG) and visual randomisation (colour, blur, noise, recompression) | `src/cs2rl/cs2c/visual.py` |
| Smoke test: turn signs, frames/s (env, + JPEG, + v2 policy end to end) | `scripts/cs2c_smoke.py`, `$WS/scripts/cs2c_smoke.sbatch` |
| PPO from v2 (frozen DINOv2, 16-frame ring of frame features, privileged-obs critic) | `scripts/train_cs2c_ppo.py`, `$WS/scripts/cs2c_ppo_smoke.sbatch` |

Settings matched to live capture: 448 × 252, horizontal FOV 106.26° (CS2's 90° 4:3, Hor+ to 16:9),
no HUD (cs2.c draws none), viewmodel on when real models exist, 4 ticks per decision (16 Hz at 64 Hz),
JPEG q50 before the policy.

## API mismatches found (cs2.c `f871e70`)

1. **No zero-VPK path through the C API.** `cs2_wm_create` loads a `.cs2map` file and the ~1.1 GB model
   pack (`cs2_models.cs2mdl` next to the map); the synthetic arena exists only in memory in
   `src/tools/bench.cu`. Worked around with the exporter (arena map + a valid stub pack, every model one
   triangle). With the stub, players and the viewmodel must not be drawn; hitboxes/combat against
   players are not meaningful on it.
2. **Config yaml replaces the whole render config**, width and height included
   (`cs2_wm_load_config_yaml`). A yaml whose size differs from the create call would overrun the
   caller's buffers. The wrapper always writes the create size.
3. **Weapon selection does not map** (not patched: cs2.c players hold one weapon, with no inventory, so live slot semantics would need new per-player state for primary/pistol/knife and their ammo, not a small change). `weapon_req` is weapon id + 1 and *gives* that weapon
   (`cs2_give_weapon`) instead of selecting an owned slot; the continuous API clamps it to 0..7, so only
   ids 0..6 (knife .. AWP) are reachable (C4 is id 7, the roster has 43). The controlled player's team is
   not in the observation vectors. Our weapon class is therefore a no-op.
4. **`inspect` has no cs2.c button**; dropped. Grenades in cs2.c are direct throw buttons (bits 7..10),
   which our action space does not have.
5. **Mode numbering disagrees inside cs2.c**: `types.h` says 0 duel 1v1, 1 skirmish 2v2, 2 comp 5v5,
   3 free roam, 4 full-map 1v1; `config.yaml`'s comment says 0 arena, 1 flat, 2 aim, 3 duel,
   4 full-map 1v1. To check on the GPU.
6. **Bullet scale**: cs2.c 2.0, live fit 1.75 (`scripts/fit_recoil_scale.py`). Patched: `patches/cs2c/0001-bullet-recoil-scale-1.75.patch` makes bullets (and the bots' recoil compensation) use 1.75; the view kick keeps 2.0 × 0.45, which was never measured live. Apply with `tools/cs2c/apply_patches.sh <cs2.c dir>` before `make`.
7. **Observations**: legal obs is 16 floats (own state only), privileged obs 32 (adds nearest-enemy
   geometry); there is no per-player or team vector, so the critic uses the 32-dim privileged obs.

Patches (`patches/cs2c/`, applied in order by `tools/cs2c/apply_patches.sh` before `make`):
- `0001-bullet-recoil-scale-1.75.patch`: bullets and bot recoil compensation use aim punch × 1.75 (live fit).
- `0002-crosshair-off.patch`: no crosshair / hit-marker overlay (`CS2_DRAW_CROSSHAIR` 0), matching live
  captures (`cl_drawhud 0; crosshair 0`); the viewmodel and scope overlay stay. Upstream ties the
  crosshair to `draw_viewmodel`.
- `0003-scenario-mode.patch`: mode 5 "scenario": `cs2_wm_set_scenarios(handle, spawns, meta, n, max_players, seed, stream)`
  sets a spawn table (team, x, y, z, yaw, pitch per slot, agent in slot 0; players and round ticks per
  scenario), switches every env to mode 5 and resets. Elimination only; bots use the 1v1 rules
  (20-36-tick reactions, hand-shake aim noise) and hunt the nearest enemy over the nav mesh.
  `CS2CVecEnv.set_scenarios(list[CombatScenario])` builds the table from our live scenarios.

Mode choice (2026-12-12, v2 on de_dust2, A40, eval decoder, 256 episodes per mode,
`scripts/cs2c_episode_eval.py`): mode 0 duel ends in 0.75 s median with the enemy in sight at spawn every
time (v2 win 37.5%, damage 51); modes 4 (full-map 1v1) and 2 (5v5, agent T) time out at 115 s with v2
never finding the enemy (damage ~0). Live v2 vs easy bots on eval set v2.1: 7-9 s rounds, 17-22% wins,
30-52 damage. None matches, hence mode 5 with the v2.1 spawns.

Mode 5 bot calibration (v2.1 spawns, de_dust2, L40S, 384 episodes per setting; live = v2 vs easy bots, mean
of 5 Dec 11 evals: died 0.60, kills 0.24, damage 37, win 0.19, 119 steps). Upstream bots (20-36 ticks,
gain 0.35, grenades): died 0.82, kills 0.05, damage 14. The reaction counter is 7 bits (saturates at
127 ticks): longer draws make bots that never fire, so `cs2_wm_set_bot_skill` rejects react_max > 127.
Chosen (`LIVE_EASY_BOT_SKILL`): react 64-112, gain 0.15, noise x2.5, no grenades -> died 0.71, kills
0.31, damage 40, win 0.29, mean 58 steps. Known gaps: v2 kills with less damage in cs2.c, wins more (bot
teammates in the multi-player scenarios), and episodes are about half as long as live.

Visual check (2026-12-12, patched p0002 build on de_dust2): crosshair gone; map, players and viewmodel render; the orange arc seen in some frames is cs2.c's bullet tracer, which live also draws (`r_drawtracers_firstperson 1`), so it stays.

Build note: cs2.c's Makefile hardcodes `NVCC ?= /usr/local/cuda/bin/nvcc`; on Unity build with
`module load cuda/12.8` and `make NVCC=$(command -v nvcc)` on an A40/A100/L40S/H100 node
(`gpu-preempt-highvram,gpu-highvram`). The Data thread owns the build in `$WS/cs2.c`.
The Makefile builds for the detected GPU only (sm_86 on the A40 build): that `libcs2.so` runs on A40 and L40S (sm_89) but not A100 (sm_80, "no kernel image"), so harness jobs use `--constraint=a40|l40s`. OptiX does not initialise on Unity nodes (Data thread): use `native` or `cuda_fast`.
