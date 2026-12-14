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
That first calibration (react 64-112, gain 0.15, noise x2.5) was void: the evaluator then ran every policy
through a JPEG q50 round trip, which v2 never sees live, and handicapped it (v2 without JPEG died 0.45 and
won 56% against those bots). Recalibrated on v2's deploy path, no JPEG (384 episodes each): 20-36 / 0.35 /
x1 -> died 0.48, kills 0.30, damage 40; 12-24 / 0.45 / x0.7 -> 0.51 / 0.20 / 31; grenades on -> 0.46 / 0.41 /
58. Chosen (`LIVE_EASY_BOT_SKILL`): react 12-24 ticks, gain 0.35, noise x1, no grenades -> died 0.53, kills
0.26, damage 37, win 0.47, mean 32 steps. Known gaps: v2 wins far more than live (bot teammates in the
multi-player scenarios) and episodes are shorter than live.

Visual check (2026-12-12, patched p0002 build on de_dust2): crosshair gone; map, players and viewmodel render; the orange arc seen in some frames is cs2.c's bullet tracer, which live also draws (`r_drawtracers_firstperson 1`), so it stays.

## Plan for long training (not started: waits for the coordinator to confirm the transfer gate)

Why an anchor: the Data thread's transfer gate (preliminary, 2026-12-12) found that perception trained on
real + cs2.c frames beats real only (recall at 0.3: 0.37-0.40 -> 0.51-0.52 at the same false-positive
rate), but cs2.c-only training gives ~15x the false positives on real frames (0.24 per no-enemy frame,
0.52 per teammate-only frame). A pixel policy trained only in cs2.c would likely fire at non-enemies in
real CS2. So real frames constrain the policy from the first update.

1. **Real-frame anchor in every PPO update** (`scripts/train_cs2c_ppo.py`, to build):
   - Anchor set: our saved live chunks (`runs/dagger_store_fl1/chunks`, 158k frames, plus the overfit-gate
     store and future sessions' chunks), held-out split as in the offline retrains (updates >= 70 and
     the gate store never trained on). Each sample is a 16-frame window, as the policy reads it.
   - Loss 1, distillation: forward KL(pi_v2 || pi) on real windows, all heads, enemy-visible and no-enemy
     windows alike (v2 is sane on real frames: blind fire 0.015, zero-yaw on 93% of no-enemy steps).
     Weight lambda_kl starts at 0.5 x the PPO loss scale; tuned so the gates below hold.
   - Loss 2, no blind fire: BCE(fire, 0) on real windows whose last frame has no enemy in view
     (`aux_enemy_los` == 0; `gt_players` once chunks carry it) and on teammate-only frames
     (`aux_teammate_vis` == 1 and no enemy), weight lambda_nf.
   - Not the stored teacher labels: the fl1 labels come from the v2-rules teacher whose no-enemy sweeps
     made runs 2-3 spin live (2026-12-11).
   - Cost: the backbone is frozen, so DINOv2 frame features of the anchor set are computed once and cached
     (~158k x d_model fp16); the anchor adds only temporal-head passes, a few % of an update.
   - One frame path everywhere: the anchor windows, cs2.c frames and live use the same processing for
     the base checkpoint (JPEG q50 for human-data bases, none for v2), so the policy never sees a mix.
2. **cs2.c side**: mode 5 on eval set v2.1 spawns with the calibrated bots (`LIVE_EASY_BOT_SKILL`),
   visual randomisation on, PPO from v2 with the fixes above (eval-mode updates, fp32 head).
3. **Offline gates before any live test** (script to build, extending `scripts/dagger_student_diag.py`), on
   held-out real chunks, against v2 on the same frames:
   - fire rate on no-enemy frames <= 1.5x v2's (v2 ~0.015);
   - fire rate on teammate-only frames <= 1.5x v2's;
   - share of no-enemy steps with an expected turn > 5 deg <= v2's + 0.05 (the spin check);
   - enemy-visible aim error (p50) <= 1.1x v2's; fire rate on enemy-visible frames >= 0.85x v2's; on-target
     fire precision (share of those fires whose labelled turn is <= 1.3 deg, the `teacher:v2:fire73:ontarget`
     relabel rule) >= v2's - 0.02. (Changed 2026-12-12 with the coordinator: fire F1 vs the teacher was
     dropped because the v2-rules teacher's labels reward firing during turns up to 8 deg off; it stays
     logged. v2 on the held-out set: fire rate 0.123, on-target precision 0.44.)
   - cs2.c mode-5 eval (`scripts/cs2c_episode_eval.py`) better than v2's (died 0.71, damage 40).
   Checkpoints every N updates go through the first three; a run stops when they fail twice in a row.
4. **Live check** (stage 5, needs the user's budget): `eval_ab` of the best gated checkpoint vs v2.

Built (2026-12-12): `scripts/cs2c_anchor_cache.py` + `src/cs2rl/cs2c/anchor.py` (caches on the Mac in
`runs/cs2c_anchor/`, on Unity in `$WS/cs2c_rl/anchor/`: train 143,655 target steps from fl1 updates < 70;
held out 14,096 from updates >= 70 and the gate store; the corrupt u0074 chunk skipped), the anchor
losses in `scripts/train_cs2c_ppo.py` (`--anchor-cache --anchor-kl --anchor-nofire`), and
`scripts/cs2c_real_gate.py`. Short test (L40S, mode 5, de_dust2, lr 1e-4 to provoke drift, 30 updates of
4,096 frames; held-out real gates; v2: blind fire 0.007, teammate-only fire 0.050): without the anchor,
blind fire rose to 0.034 / 0.052 / 0.054 and teammate-only fire to 0.13 / 0.18 / 0.20 at updates
10 / 20 / 30 (all fail; aim also fails at 30); with KL 1.0 + no-fire 1.0, blind fire stayed at
0.001-0.002 and teammate-only fire at 0.025-0.039 with aim unchanged (all pass). Cost: the cs2.c return
rose more slowly with the anchor (episode return 0.94 vs 2.09 at update 30), so the long run tunes
the weights against the gates.

## Where the long run's cs2.c win comes from (2026-12-12, update 520 / 1040 vs v2)

`scripts/cs2c_episode_eval.py` with the behaviour block (`cs2rl.cs2c.episodes.Behaviour`), 384 episodes
per cell, Unity job 3102689, results in `runs/cs2c_overfit/` on the Mac. "Held out" = 8 bank scenarios
not in v2.1 and never trained on: older spawns of a long / B tunnels / B retake, mid doors, and four close
duels (three with the agent on T). Bots: calibrated 12-24 ticks (trained against), upstream 20-36 with
grenades, and 8-16 / gain 0.5 / noise x0.5 with grenades. The last two turned out easier than the
calibrated set for v2 as well (inferred: grenades cost the bots time), so neither is a harder test.

| win rate (v2 / u520 / u1040) | calibrated | upstream | 8-16 |
|---|---|---|---|
| v2.1 (trained spawns) | 0.47 / 0.90 / 0.89 | 0.54 / 0.96 / 0.94 | 0.55 / 0.97 / 0.94 |
| held out | 0.26 / 0.44 / 0.45 | 0.48 / 0.75 / 0.76 | 0.36 / 0.63 / 0.60 |

- On the trained spawns most of the gain is memorised openings: the first hit lands at step 3
  (0.19 s) at the distance of first sight, against step 11 for v2, and hits per shot with the enemy in
  view are 0.83-0.89 against 0.24. The clip shows it on A long: PPO kills in 3 steps, v2 dies at 11.
- On held-out spawns about half the gain remains (+18 to +27 points of win rate). It comes
  from engaging, not from per-shot accuracy at the calibrated bots (hits per shot in view 0.34 -> 0.35-0.38): PPO fires
  more when the enemy is in view (0.27 -> 0.50-0.54), keeps the crosshair nearer the enemy while in
  view (mean error 16.7 deg -> 10.3 at u520, 5.8 at u1040), lands a first hit more often (0.59 -> 0.74-0.77) and
  from farther (481 u -> 536-548 u), and fires slower and crouched more (speed when firing 43 -> 28-34 u/s, crouch
  0.14 -> 0.36). cs2.c models moving and standing inaccuracy as CS2 does, so stopping and crouching to shoot
  should transfer; the spawn openings will not, except on the same spawns.
- Peeks per round barely change (about 1.0-1.3 for all). Time to first sight is 0 for all (enemy in
  view at spawn or on the first step). The win is aim/fire behaviour, not movement or positioning.
- Consequence for the live check: the live eval set v2.1 uses the very spawns cs2.c trained on, so a
  live `eval_ab` on v2.1 alone would count memorised openings. Score held-out scenarios alongside.

## Fire-rate gate drift (2026-12-13)

Both broad-spawn runs (s1, s2) stopped on the visible-enemy fire-rate gate alone (0.098-0.103 vs the 0.105 floor).
`scripts/cs2c_fire_drift.py` on 12 checkpoints (`runs/cs2c_firediag/drift.json`): the fire logit falls everywhere
relative to v2, most on no-enemy frames (-2.4 to -2.9 at the late checkpoints) and teammate-only frames (-2.0 to
-2.5), less on enemy frames (-0.5 to -0.8; off target -0.9, on target -0.5), and the fall grows as the KL weight
decays. The no-fire BCE has no floor: no-enemy fire is already 0.000 and it keeps pushing.

Attribution from s2 u780 (fire rate 0.106), broad spawns, KL weight fixed 0.107, 130 updates, gate every 65 (Unity
jobs 3134827-29, 3134894; the maintenance cut A, B and D at their update-65 gate; results in `runs/cs2c_firediag/`):

| run | change | fire rate (u65) | gate | blind fire | teammate-only fire |
|---|---|---|---|---|---|
| A | anchor losses only (`--pg-coef 0`) | 0.112 | pass | 0.0003 | 0.018 |
| B | PPO + KL, no no-fire loss | 0.128 | pass | 0.0027 | 0.038 |
| C | control (as s2) | 0.096 (0.097 at u130) | fail | 0.0004 | 0.007 |
| D | control + fire-head KL to v2 on enemy-visible real windows, weight 1 (`--anchor-fire-kl 1`) | 0.113 | pass | 0.0006 | 0.030 |

Reading: neither loss alone lowers the visible-enemy fire rate (A and B raise it). PPO in cs2.c pushes the fire
logit up on every frame (B's blind fire rises), the no-fire loss pushes it down through the same output, and the
push lands on enemy frames too (C). The fire-head KL on enemy windows (D) holds the visible rate at v2's level while
the no-fire loss still holds blind fire; every gate passes with the floor unchanged. One gate of evidence (u65);
next long run uses `--anchor-fire-kl 1` and confirms it over many gates.

## Live check session (ready 2026-12-13; runs when the user's next budget starts)

Candidate: s2 u780 (held-out mode-5 win 0.49 vs v2 0.26 in cs2.c; every real-frame gate passes), exported as a
stage-2 checkpoint by `scripts/cs2c_export_policy.py` (`runs/cs2c_longrun_best/s2_u780_stage2.pt`, sha256
`61ac0104830d41d2`, loads to exactly the PPO weights). v2 = `runs/live_dagger_v2/best.pt` (sha256 `7e79eff8ec59f3d8`).

Commands (nothing in them rents; rent first, as in the fleet runbook):
1. Rent a KVM 2x RTX 4090 box (<= $1.5/h, not the Romanian host range), then at once
   `python3 scripts/vast_deadline_guard.py start --instance <ID> --dph <dph> --budget 3.5`.
2. `scripts/live_session_cs2c_eval.sh provision HOST PORT` (= `provision_vast_fleet.sh`). New boxes have refused
   the saved Steam session: the user must be reachable for the password and the email code (request_secret,
   typed over SSH stdin), then re-run provisioning with `SKIP_STEAM_AUTH_RESTORE=1`.
3. `scripts/live_session_cs2c_eval.sh run HOST PORT`: uploads both checkpoints, starts
   `scripts/live_cs2c_eval_box.sh` detached on the box, polls until it finishes, and copies everything except the
   checkpoints to `runs/cs2c_live_<date>/` on the Mac. The box runner: preflight (every worker has its client),
   timing check, `eval_ab` on v2.1 (256 episodes per arm, d0), `eval_ab` on the live held-out set (5 scenarios x 52 =
   260 per arm, d0), both with `--game-log-dir` (whole episodes, snapshots every step, video on), then a replay clip
   (both models on worker 0, 2 v2.1 + 2 held-out duels, stacked).
4. Destroy the box; confirm with `vastai show instances`; log the invoice in TODO.md.

Live held-out set: `dust2_mid_doors_duel_ct` and the four `dust2_close_*` duels. The other three held-out scenarios
(`a_long_duel_ct`, `b_tunnels_duel_ct`, `b_retake_3v3_ct`) are decided regardless of policy live (A/A run), so they
would only dilute the difference. The close duels have not been played live before: a bad spawn shows up as
dropped episodes in `ab_heldout.json`. Report v2.1 and held-out separately; the held-out difference is the result.

Expected box time (measured parts from the Dec 10-11 sessions; the rest estimated):
| step | minutes |
|---|---|
| rent + deadline guard | 5 |
| provision (measured 15-25) + Steam sign-in with the user | 30-40 |
| upload checkpoints (2 x 240 MB), preflight, timing (measured 30-40 s) | 5 |
| eval_ab v2.1, 256 per arm (measured 762-879 s on Dec 10-11) | 13-15 |
| eval_ab held-out, 260 per arm (shorter rounds: the close duels cap at 10 s; estimated) | 10-14 |
| replay clip (8 rounds, 2 models) | 5 |
| fetch game logs and results (~2-3 GB, estimated) | 5-10 |
| total | 75-95 |

Cost at $1.48/h (the Dec 10-11 rate): about $1.9-2.4; guard budget $3.5 leaves room for one provisioning retry.

### Cost options (2026-12-13; the user has $1.59 of Vast credit)

Inputs. Measured: 10 workers on 2x RTX 4090 played 512 episodes (256 per arm, v2.1, d0) in 762-879 s
(0.58-0.67 episodes/s, about 0.06 per worker); live per-arm spread win SE 0.024 and damage SE 2.9 at 256 episodes
(fl2 vs v2, Dec 11). From `vastai search offers` on 2026-12-13 (read only): no 2x RTX 4090 KVM box was offered; the
cheapest 1-GPU KVM box with >= 24 vCPU was an RTX 3090 (US, 32 vCPU, 47 GB RAM) at $0.388/h plus storage
($0.20/GB/month, ~$0.04/h for 150 GB), download $0.0008/GB; download prices on the 20 cheapest offers ranged
$0.0008-0.052/GB. The CS2 install (~60 GB) plus the venv (~6 GB) cost ~$0.60 of bandwidth last time (a ~$0.01/GB
host). Estimated: a one-GPU box runs 4 workers (4 clients + the policy on one 24 GB card; the launcher puts every
client on GPU 0 when there is one GPU) at about 0.23-0.27 episodes/s; not yet measured.

SE of the A-B difference (independent arms; win at p ~ 0.5 is the worst case, damage from the measured spread):

| episodes per arm | win difference SE | damage difference SE | smallest win gain seen at 2 SE |
|---|---|---|---|
| 64 | 0.088 | 8.2 | 0.18 |
| 130 | 0.062 | 5.8 | 0.12 |
| 260 | 0.044 | 4.1 | 0.09 |

(cs2.c's held-out gain was +0.23 win; the live gain will likely be smaller.)

| option | box | episodes | box time | box cost | bandwidth | total |
|---|---|---|---|---|---|---|
| (a) full test on 2x4090 | 2x RTX 4090 KVM, 10 workers ($1.48/h on Dec 10-11; none offered today) | v2.1 256 + held-out 260 per arm, clip | 75-95 min | $1.85-2.35 | ~$0.60 | **$2.45-2.95** |
| (a') full test on one GPU | RTX 3090 KVM, 4 workers (~$0.43/h) | same | 110-130 min | $0.79-0.93 | $0.05-0.60 | **$0.84-1.53** |
| (b) cheapest held-out answer | RTX 3090 KVM, 4 workers (~$0.43/h) | held-out only, 130 per arm (5 scenarios x 26), no clip | 51-69 min | $0.37-0.50 | $0.05-0.60 | **$0.42-1.10** |

(b)'s time: rent + guard 5, provisioning 20-30 (includes the ~11 min CS2 download at ~800 Mbps), Steam sign-in with
the user 5-10, preflight + timing 3, eval 16-19 (estimated), fetch 2. Command after provisioning:
`NUM_WORKERS=4 SETS=heldout HELDOUT_REPEATS=26 BLOCK_REPEATS=2 CLIP=0 scripts/live_session_cs2c_eval.sh run HOST PORT`
(provision with `scripts/live_session_cs2c_eval.sh provision HOST PORT` and `NUM_WORKERS=4`).

Does (b) fit under $1.59 with a margin? Yes, if the box is chosen for cheap bandwidth: on a host with download at
<= $0.002/GB, (b) costs about $0.45-0.65, leaving ~$0.95, enough for one failed provisioning attempt (~$0.25).
On a host like last time's (~$0.01/GB), (b) is up to ~$1.10 and a retry would exhaust the credit. Rules for the
session: filter offers with `inet_down_cost<=0.002`, start the deadline guard with `--budget 1.2`, destroy on
any failure that needs a new host. Unmeasured risks: 4 workers' throughput on one 3090 and 47 GB RAM for 4 clients
(the box has 32 GB of swap from provisioning); the timing step (step 2) shows the real rate within 3 minutes, and
`HELDOUT_REPEATS` can be cut to 16 (80 per arm, win SE 0.079) if it is slower.
Disk on the box: game logs about 4 GB per hour of eval for 10 workers (estimated); fine on the 220 GB disk.

Build note: cs2.c's Makefile hardcodes `NVCC ?= /usr/local/cuda/bin/nvcc`; on Unity build with
`module load cuda/12.8` and `make NVCC=$(command -v nvcc)` on an A40/A100/L40S/H100 node
(`gpu-preempt-highvram,gpu-highvram`). The Data thread owns the build in `$WS/cs2.c`.
The Makefile builds for the detected GPU only (sm_86 on the A40 build): that `libcs2.so` runs on A40 and L40S (sm_89) but not A100 (sm_80, "no kernel image"), so harness jobs use `--constraint=a40|l40s`. OptiX does not initialise on Unity nodes (Data thread): use `native` or `cuda_fast`.
