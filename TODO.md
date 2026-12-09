# rlGame TODO: shared goal tracker

The single list of goals for all agent threads. Read it at the start of every turn. Update it whenever an item changes state.

- **Main thread:** "CS2 Live RL Environment and PPO Setup". Live CS2 fleet, DAgger, eval. Works in `/Users/ian/Projects/rlGame` on `main`.
- **Sim thread:** "Fast headless CS2-style sim for state-based RL". Rust sim, sim teacher, live bridge. Works in `/Users/ian/.t3/worktrees/rlGame/fast-sim-900a4f10cae4a0d9` on `fast-sim`.
- **Data thread:** "Scale human-data pretraining with CounterStrike-10K (Dust II)". Dataset download, feature packing, large-scale BC pretraining on Unity. Works in its own worktree on branch `data-10k`.
- **Coordinator:** "RL Training Methods Audit". Audits results and sets priorities.

## How to use this file

- Always edit **this copy**: `/Users/ian/Projects/rlGame/TODO.md` on `main`. Never edit a copy in the fast-sim worktree.
- Commit only this file: `git -C /Users/ian/Projects/rlGame add TODO.md && git -C /Users/ian/Projects/rlGame commit -m "TODO: ..."`. Never `git add -A`, since the main checkout holds uncommitted work.
- Each thread edits only its own section. To ask the other thread for something, add a line under **Handoffs** and also message that thread.
- Status markers: `[ ]` todo, `[~]` in progress, `[x]` done (add commit or run name), `[!]` blocked (say on what), `[-]` dropped (say why).
- When you finish an item, write the result in one line: the number, the commit, or the run dir. Don't delete finished items.
- Priorities and order are set by the coordinator or the user. Don't reorder without them; add a note instead.

## North-star goal (set by the user, 2026-12-08)

- **Finish line:** a pixel-only agent that holds up against real human players and plays like a good player in its own right. Bots are only a stepping stone for measurement.
- **Side goal:** it should not look like a bot. Human-looking play matters, but strength comes first; it must be at least a decent player.
- **Method lean:** human data. Large-scale imitation of human play is the main engine; live DAgger/RL and the sim teacher refine it.
- **Maps:** all maps eventually. Dust II is the first target, so nothing new should be Dust II-only by design unless it is cheap and clearly marked (hand-written waypoints, the Dust II nav mesh and scenario spawns are Dust II-only today).
- **Near-term milestone:** a pretrained base that does real damage on the live fleet with no fine-tuning, then beats DAgger v2 under `eval_ab`.
- **Later measurement (not built yet):** harder bot difficulties, play against earlier checkpoints, human playtests, and a human-likeness measure against dataset statistics (turn-speed and reaction-time distributions).

## Compute cost policy (set by the user, 2026-12-08)

- Don't pay for idle boxes. Vast instance 64816197 (2× RTX 4090) costs about $1.22/hour running and about $0.10/hour stopped (220 GB disk). A fresh box takes about 20 minutes to set up (about $0.40 of box time).
- Main thread decides at each idle point: expected idle under ~30 minutes, keep running; ~30 minutes to ~4 hours, stop the instance; longer than ~4 hours, destroy it and rent a new one when needed. A stopped instance can lose its GPUs to another renter, so treat "stopped" as possibly gone.
- Before stopping or destroying: no job of any thread running on it (check `/root/fastsim_rec` and ask the Sim thread if unsure), every run directory and checkpoint worth keeping synced to the Mac and verified by size or checksum, and the result noted here.
- Keep a one-command provisioning path (CS2 install, repo, venv, Rust extension, collision mesh, Steam auth restore per the `vast-cs2-box` memory) so a new box is routine. Record the measured setup time here.
- Unity is free; pretraining and packing stay there.

## Audit 2026-12-08: findings and revised order (coordinator)

This section overrides the per-thread lists below wherever they conflict. Evidence is observed unless marked inferred.

Findings:
1. **Pretrained base does not play live.** `eval_ab`, 256 eps/arm: `stage2b_awr` 5.6 dmg vs v6c 34.4 at d0 (z = −8.2), zero damage in 6 of 8 scenarios.
2. **Why (pretraining copies the previous action).** `stage2b_awr` trained with teacher-forced previous action (`prev_action_dropout: 0.0`); live sets `disable_prev_action: true`. On the 1K test split with prev-action zeroed, wasd_f1 falls 0.867 → 0.177 and target_dir_acc 0.229 → 0.006; a no-vision persistence baseline beats the model on most button metrics. Val loss bottomed at step 5,000 of 10,000 and rose (overfit). The backbone was NOT frozen in pretraining (34.5M params trained); freezing exists only in live configs.
3. **Live frames do not look like dataset frames.** Live shows the full HUD (radar, kill feed, health/ammo, chat, money, crosshair) and renders natively at 448×252 on the lowest preset; the dataset is HUD-free 1280×720 downscaled. `launch_live_fleet.sh:112-133` sets no HUD cvars.
4. **No measurable DAgger gain since v2.** v2 vs v6c: d0 −2.2 ± 4.0, d1 −7.0 ± 4.4 (same). v5 vs v6c: same. DAgger did lift the base from 5.6 to ~33 (v2); v5, v6, v6b, v6c added nothing detectable.
5. **Why DAgger stalled (from code).** `best.pt` = max over 2–4 noisy 64-episode evals and each version starts from it; the replay buffer is a 512-chunk FIFO not saved across versions (v6c trained on 24.6k frames); imitation loss is flat at 2.1–2.5 nats from v5 on; some teacher labels are not inferable from pixels (burst phase runs on the teacher's own counter while the student acts, strafe direction clocked by `step_idx`, one-frame turn to an attacker's true position, absolute-position waypoints); the teacher's own score has never been measured and may be near the student's.
6. **Eval set problems.** In the A/A run, 3 of 8 scenarios are decided regardless of policy: `b_tunnels_duel_ct` (0 dmg, ego never meets the enemy), `b_retake_3v3_ct` (0–4 dmg), `a_long_duel_ct` (ego dead in ~35 steps 91% of the time). `eval_ab` win reads raw `won`, which is None on ego death and timeouts (win_n 99–117 of 256); it should use `win_score`. `tests/test_eval_ab.py` uses a `round_won` key the harness never emits.
7. **Label timing unverified.** Whether dataset `actions.npy[f]` is the input applied after frame f or the motion that produced it is unknown; view-angle deltas also include recoil, while live sends pure mouse counts.
8. **Sim legal teacher is not learning to win** (26.1–26.9% vs 24.8% untrained on full rounds).

Revised order:
- **Data thread first (critical path):** label-timing check → matched yardstick → pretraining recipe that matches deployment (prev-action off, BC, no HUD) → arms A/B/C → live zero-shot via `eval_ab`. Success test for pretraining is now live zero-shot damage, not held-out loss alone.
- **Main thread:** stop the remaining re-rank pairs; fix `eval_ab` win and the dead scenarios (eval set v2, re-baseline v2 and v6c once); measure the teacher alone (beta = 1) per scenario; HUD-off client config and its effect; visibility-gate fix. **No new DAgger version (v7, v8) until the teacher ceiling is known and a new pretrained base exists.** Long scenarios and memory move to the pretraining side (human data has the full rounds).
- **Sim thread:** continue, lower priority; aim first for a legal teacher on short duels that beats the scripted DAgger teacher's measured score, since that is the first thing live training can use.

## Rules (all threads)

1. One change per run. Keep a change only if `eval_ab` shows it beats the current best by > 2 SE on its target metric, with no other gate metric regressing beyond 1 SE.
2. Use `eval_ab` (≥256 episodes per arm, interleaved, same session) for every keep/kill decision. Never decide from 64-episode in-run evals. Reference: same weights scored 28.7 / 41.6 / 44.2.
3. Never edit the eval, gate thresholds, decoder or tests to make numbers pass.
4. Live PPO stays parked: it showed no measurable gain. Revisit only after a DAgger checkpoint wins under rule 1.
5. Live gate conditions: `human_players: 1` on every worker; discard drop-cut episodes and report the count.
6. Fleet workers belong to the main thread. The sim thread asks before using any worker and says when it's done.
7. Commit after each kept change, once its targeted tests pass.
8. No secrets in commits, logs or messages. Steam auth backup: see the `vast-cs2-box` memory.

## Main thread: priority order

1. [x] Eval lockdown: `scripts/eval_ab.py` + `tests/test_eval_ab.py` (`85e4eaa`, `0133ecb`).
2. [x] A/A noise check, v6c vs v6c. d0 dmg diff −1.82 ± 4.19; d1 +1.33 ± 3.78; all within 2 SE.
3. [x] Frozen-actor PPO control (`runs/online_ppo_v8_ctrl_frozen`). Eval did not fall without actor updates, so v8's "decline" was noise.
4. [x] Re-rank vs v6c (stopped after v5 per audit; skipped v6, v6b, ppo_v8; all 0 dropped, `runs/rerank_ab/`): `stage2b_awr` d0 `−28.81 ± 3.52` (z=−8.18, worse), d1 `−30.61 ± 3.33` (z=−9.20, worse); `live_dagger_v2` d0 `−2.23 ± 4.04` (z=−0.55, same), d1 `−7.02 ± 4.35` (z=−1.61, same); `live_dagger_v5` d0 `−4.62 ± 4.39` (z=−1.05, same), d1 `+6.04 ± 4.22` (z=+1.43, same).
5. [x] Confirm `eval_ab` actually applies bot difficulty: verified in `w0/server.log` that `_respawn_bots` kicks and respawns all 9 bots with Easy (`d0`) vs Normal (`d1`) profiles.
6. [x] Fix `scripts/eval_ab.py` + `tests/test_eval_ab.py` (`1382158`): `win` uses `win_score` with deaths/timeouts counted as 0 (`win_n == n`), tests use real `evaluate_fast_slice` keys, per-scenario tables logged with multiple-testing note.
7. [x] Eval set v2 + beta=1 teacher ceiling (`054a427`, `1e8cb42`, `runs/eval_v2_ab/`, 256 eps/arm, 0 dropped, `win_n=256`): `v2 vs v6c` d0 `+4.85 ± 4.46` (same), d1 `+7.71 ± 4.76` (same); `teacher_beta1 vs v6c` d0 **`83.0 ± 4.3` vs `36.7 ± 3.2` (`+46.31 ± 4.84, z=+9.56`), win `0.480` vs `0.199` (`+0.281, z=+7.27`)**, d1 **`83.4 ± 4.2` vs `39.4 ± 3.4` (`+44.03 ± 4.69, z=+9.40`), win `0.492` vs `0.211` (`+0.281, z=+7.27`)**. Note: `dust2_b_retake_3v3_ct_v2` is still dead even for the teacher (0–2.3 dmg); replace in v2.1.
8. [x] Student-capacity check, offline (`scripts/check_dagger_capacity.py`, `1c3e01b`, `bbcf878`, `runs/student_capacity_v6c.json`): 1927 train / 124 held-out frames; `fire_f1 = 0.708 / 0.756`; student aim NLL (pitch `2.37–3.21`, yaw `2.60–2.91` nats) barely beats teacher marginal entropy (`2.65–3.11` pitch, `3.19–3.32` yaw). Pointer only due to small sample.
9. [x] HUD-free clients (`205945a`, `b33caf8`, post-join VConsole2 `cl_drawhud 0; crosshair 0; r_drawviewmodel 1; r_fullscreen_gamma 2.0` + `cmaa=1`, `hdr=1`, verified mean luma `108.0` vs `85.3`, `runs/eval_v2_ab/ab_v2_vs_v6c_hud_off.json`, 0 dropped): `v2` HUD-off vs HUD-on `d0 39.3 vs 39.7 (−0.4)`, `d1 44.0 vs 41.3 (+2.7)` (zero drop); `v6c` HUD-off vs HUD-on `d0 29.7 vs 34.8 (−5.1, win 0.152 vs 0.215)`, `d1 26.4 vs 33.6 (−7.2, win 0.137 vs 0.199)`; on HUD-off `v2` beats `v6c` (`d0 +9.54 ± 4.48 z=+2.13`, `d1 +17.64 ± 4.58 z=+3.85`). Instance `64816197` synced (all eval JSONs, `live_dagger_v6/best.pt`, logs verified locally) and destroyed (`0` Vast instances running).
10. [x] Visibility label bug verified (`runs/spotted_lag_check/spotted_lag_summary.json`, 24 eps: `86/173 = 49.7%` unspotted in steps 0–8, `115/223 = 51.6%` in re-peeks, aux heatmap peaks up to `0.95` on unspotted visible enemies; also caught `step=0` pre-teleport capture lag); `rust/cs2sim_core` built on Linux/Vast (`tests/test_sim_nav.py` 4/4 passing); 9-pt geometric LOS fallback (`spotted OR sim-LOS`) committed in `2df7275` (63/63 tests passing).
11. [x] Pre-DAgger offline code fixes (`dc29617`, targeted unit tests + ruff passing; ready for next fleet session's fixed-loop DAgger run from `v2` once Data thread's first checkpoints arrive; v8 memory stays paused):
    - [x] Replace 64-ep `best.pt` selection with latest checkpoint (`select_best_by_in_run_eval=False`, `eval_ab` selects winners).
    - [x] Real aggregation: `DiskChunkStore` persists every labelled chunk as `.npz` across runs/versions (`replay_persist_dir`, `replay_load_dirs`) and samples balanced vis/novis batches (`test_dagger_disk_chunk_store_persists_and_balances`).
    - [x] Make teacher labels pixel-inferable: burst phase driven by actual executed shots, removed `step_idx`-clocked strafing and `player_hurt` 1-frame occluded turn (`test_dagger_pixel_inferable_teacher_labels`).
    - [x] Fix `step=0` pre-teleport frame (`reset_settle_sec=0.12` on real X11 bridges) + log `capture_wall_ts`, `server_wall_ts`, `capture_to_snapshot_ms`, `tick_delta` in `live_env.py` `info`.
    - [x] Fixed-set aim overfit test (`test_dagger_fixed_set_aim_overfit_beats_marginal_entropy`: drives post-update hard-target aim NLL `< 0.5 * marginal_entropy` with `4/4` exact bin accuracy).
    - [x] Replace `dust2_b_retake_3v3_ct_v2` with `dust2_b_retake_3v3_ct_v2_1` (`EVAL_SET_V2_1_SCENARIO_NAMES`, `--eval-set v2.1`) and wire `SimTeacherEvalRunner` (`--ckpt-a sim_teacher:<path>`) into `scripts/eval_ab.py`.
    - [x] Full sim tree (`src/cs2rl/sim`, `rust/cs2sim_core`, `tests/test_sim_*.py`) synced atomically from pinned `fast-sim` commit `72a0e8b` (rebuilt `cs2rl_sim_core`, 12/12 `test_sim_nav` + `test_sim_bridge` + `test_eval_ab` passing). Do not hand-edit `src/cs2rl/sim` or `rust/` on `main`; request changes from Sim thread.
    - [x] One-command provisioning script (`scripts/provision_vast_fleet.sh`, `205945a`; time on next fresh box).
    - [x] Walk-graph path finder wired into no-LOS teacher (`2239c7c`) + no-LOS occluded-fallback test (`28e0be8`) + 30–60 s long scenarios (`DUST2_LONG_SCENARIOS`, `28e0be8`, held for full-round eval).
12. [ ] Next fleet session (reference baseline: **`live_dagger_v2`, HUD-off, Eval Set v2.1**; wait for Data thread's first checkpoints):
    - [ ] Time `scripts/provision_vast_fleet.sh` on fresh box and record setup duration here.
    - [ ] First fleet minutes: measure and report `capture_to_snapshot_ms` and `tick_delta` distributions before any training.
    - [ ] Zero-shot `eval_ab` of Data thread's checkpoints vs `v2` (HUD-off, Eval Set v2.1), plus `sim_teacher` vs scripted `teacher`.
    - [ ] Real 5,000-frame live overfit gate: collect ~5,000 labeled frames into `DiskChunkStore`, train `v2`-init policy (backbone frozen) on that fixed set for a few hundred updates, report train & 10% held-out aim NLL vs marginal entropy, exact-bin and direction accuracy. Stop and diagnose if train NLL does not drop well below marginal before scaling up to the full fixed-loop DAgger run from `v2`.

## Main thread: backlog and open questions (not scheduled)

- [ ] Commit or discard the uncommitted changes in the main checkout (configs, ppo.py, policy.py, action_space.py, roadmap). Untracked: `body.gz`, `h.txt`, `scripts/preflight_fleet.py`.
- [ ] Root cause of the client stall at `/reset` (NETWORK_DISCONNECT_OVERFLOW from TerminateRound). Mitigated by core pinning and auto-rejoin; not fixed.
- [ ] Step-rate headroom: lower `fps_max` for clients, consider putting clients on one GPU, reserve trainer cores.
- [ ] The roadmap's "Verify before relying on" list (`docs/gamesense_roadmap.md`): recoil cvars, server-side player_footstep, smoke/flash spotted state, multi-client sv_lan join, DreamedCS2Env review.
- [ ] Roadmap stages 2–5 (game-sense features, utility, 2v2 retakes) after v7/v8.
- [ ] Candidate after v7 (coordinate with the Data thread): mix CounterStrike-1K human full-round chunks into DAgger as a small-weight BC term.
  - Today the 1K data only reaches live training indirectly: it pretrained the Stage 2b start checkpoint, and DAgger's replay buffer holds only live chunks.
  - Use Dust2 POVs to start.
  - It's real long-horizon play: positioning, rotations, holding angles.
  - Risks: render and HUD domain gap vs the live clients, and the earlier copycat / zero-damage imitation results on human data.
  - One change vs v7, judged with `eval_ab`, long-round scenarios reported separately.
- [ ] PPO, only if rule 4 is met. Suspects: critic quality (vf_loss ~0.35, negative-leaning advantages) and actor steps that are too small to matter (approx_kl ~0.001).

## Data thread: priority order (TOP PRIORITY for the project)

Why: the policy pretraining used very little data. Observed on Unity 2026-12-08: `$WS/stage2/shards/train` holds 32,000 one-second clips (16 frames @ 16 Hz, 448×252, single POV) = 8.9 POV-hours across 8 maps, 1.1 POV-hours of Dust II, mined by scenario (navigation, enemy_los, player_hurt, bomb events). Inferred: this is what `stage2b_awr` trained on (confirm from its sbatch/config). The 123 GB `$WS/data/1k_train` is world-model latents, not policy data. The 1K release itself has ~1,209 POV-hours (~150 Dust II), so most of it was never used for the policy either. Clips are 1 s long, so nothing in pretraining covered a full round. The `10k` release of `ArnieRamesh/CounterStrike-Dataset` is Dust II only: 9,823.97 POV-hours, 497,500 clips, all 10 POVs per round, 1280×720 @ 32 fps, no HUD, with actions, states, events, cameras, visibility boxes/LOS flags and masks (no poses, no depth). Licence CC BY-NC 4.0, research only. The `25k` release is not downloadable yet.

1. [x] Domain match audit (2026-12-08). Compared `10k` clips vs live `w9` captures; main gaps are full HUD + dynamic crosshair on live (`cl_drawhud 0; crosshair 0` removes both), native 448×252 lowest preset vs 1280×720 downscaled (`r_csgo_cmaa_enable 1` / `msaa_samples 2` or 896×504 render), and ~12–20 luma darker live frames (`videocfg_hdr_detail 1` / `r_fullscreen_gamma 2.0` if still dark after HUD off); FOV (106.26°×73.74° Hor+ 16:9) and viewmodel-on match. Handed off under Handoffs.
2. [x] Data pipeline for `10k` (`c455a5b` on `data-10k`). Added per-clip HTTP range fetch via `members.parquet` + LRU clip cache, 1-match visibility cache, and `PackedShardDataset(crop_steps=...)` for 8 s windows. Chose 448×252 @ 16 Hz H.264 CRF 24 over precomputed DINOv2-S tokens (tokens = 24.3 GiB/POV-hr vs video = 0.19 GiB/POV-hr, ~100× smaller, and preserves unfrozen backbone). Unity bench (`2916218`, real `10k` train): 8 s windows = **18.54 GiB / 100 POV-hr**, 38.5 CPU-worker-hr / 100 POV-hr (1 s windows = 20.90 GiB / 100 POV-hr, 190.9 CPU-worker-hr / 100 POV-hr); verified real `10k` forward + visibility-box `aux_heatmap_loss=0.7354`. Confirmed `stage2b_awr` trained on `$WS/stage2/shards/train` (`s2_train_awr.sbatch`, 10k steps, `freeze_backbone=False`) and zero match overlap across `1k`/`10k` Dust II splits (30/5/5 train/val/test all match).
2b. [x] Label timing & recoil check (2026-12-08, real `10k` train). Across 30 clips (44,847 alive 32 Hz frames), `actions.npy[f]` is **exact forward-looking** `state[f+1] - state[f]`: `|delta_yaw[f] - wrap(yaw[f+1]-yaw[f])|` mean `0.000000°` (100.00% < 1e-3) vs backward `0.523°`; `delta_pitch` identical (`0.000000°` forward vs `0.101°` backward). Across 2,182 rifle bursts (45,796 fire frames), ammo-drop frames shots #1–#8 all show positive `delta_pitch` (`+0.13°` to `+0.30°`/frame, human downward spray pull) and zero upward engine recoil kick (`m_angEyeAngles` is pure mouse input). No frame shift or recoil subtraction needed.
3. [~] Scaling test, one variable (revised per Audit 2026-12-08; recipe + yardstick committed `1c99f6d` on `data-10k`). Map-agnostic BC+aux recipe (`configs/action_bc_v2.yaml`: `disable_prev_action=true`, unfrozen backbone, strict `visibility_boxes` heatmap, GPU visual augmentation, `ring_shards=16`, `event_jitter` 1 s crops from 8 s windows) + fixed `10k` held-out Dust II yardstick (`scripts/eval_yardstick.py` with SE, persistence/unigram baselines, and human turn-speed/reaction-time reference). Unity jobs running: `pack_ys_val=2916545`, `pack_arm_a=2916546`, `pack_arm_b=2916547` -> `train_arm_a_10k=2916622`, `train_arm_b_10k=2916623`, `train_arm_b_40k=2916624` -> `eval_ab_ys=2916625`. Next after A vs B: Arm D (all 8 maps of 1K train, ~967 h) and Arm C (B + ~1,000 h `10k`).
4. [x] Aux targets from dataset labels (`c455a5b` on `data-10k`). `compute_policy_losses` rasterizes unoccluded enemy `visibility` boxes (`enemy_visible & box_valid`) onto the 18×32 heatmap grid when `enemy_mask` is absent; unit-tested and verified on real `10k` shards (`aux_heatmap_loss=0.7354`). Note: for Step 3 training, enforce strict visibility-box mode (error on missing visibility row, never mix masks and boxes).
5. [ ] Live check. Hand (A) and (B) to the main thread for `eval_ab` on the fleet, zero-shot and after one identical short DAgger round each. Keep the bigger data only if it wins by > 2 SE.
6. [ ] If 5 wins: scale to the full `10k`, then retest. Also the base for the long-range memory tokens (main step 12), since this data has the long rounds memory needs.

## Sim thread: priority order

1. [x] Path finder callable from Python: `cs2rl.sim.nav.get_navigator().waypoint(start, goal, lookahead=3)` (`0d24388`). 308 live positions snap; height median error 0.03 u.
2. [x] Live observation bridge: `cs2rl.sim.bridge.LiveObsBridge` (`36187fb`). Round trip has zero feature mismatch; `participants` is required on each episode's first snapshot (`5e1095d`).
3. [x] Visibility rule sees partly exposed enemies via sideways offsets (`5e1095d`). Game-visible / sim-not cases went from 97 to 16. Agreement is 94.7% excluding the first 8 steps; the rest is the game flag's lag.
4a. [x] Legal-observation teacher on the eight short duels (`obs_live_compat` on), `runs/sim_teacher_v4_legal_duel`, 430M env-steps, vs the scripted bot: sampled 84.7% ± 0.3% wins / 0.9% losses / 14.5% timeouts; greedy (argmax) 78.4% ± 0.3% / 13.4% / 8.3%; mean-of-distribution aim decode 82.8% ± 0.4% / 5.6% / 11.6%. Untrained: 0.1% wins. Reference: privileged `sim_teacher_v1` 99.0%. **Not fit to label yet**, see item 5.
4. [~] Legal-observation teacher on full rounds (`obs_live_compat` on, 7 scenarios, dead A retake dropped). One change per run, compared on the fixed ~12k-episode eval with SE. Reference: old v2 gets 22.6% ± 0.4% wins and 23.2% timeouts.
   - [x] Baseline redo on the corrected visibility rule (`runs/sim_teacher_v3_b0_shared`, 250M steps): 26.1% ± 0.3% wins, 11.4% timeouts. Untrained policy on the same eval (teammates-only baseline): 24.8% ± 0.3% wins, 4.4% timeouts.
   - [x] Asymmetric critic (`runs/sim_teacher_v3_b1_asym`, 250M steps): 26.9% ± 0.4% wins, 23.0% timeouts; +0.8 ± 0.5 points vs baseline (1.6 SE), so not kept under rule 1. Losses fell 62.5% -> 50.0% and mean return rose -1.30 -> -0.93, but by surviving to the time limit. Run 1 of 3 without a win-rate gain.
   - [x] Legal memory features: last-seen position and time per enemy were already in the legal observation; last-heard position and time added (`6e627ce`). `runs/sim_teacher_v3_b2_heard`, 250M steps: 26.5% ± 0.3% wins, 8.2% timeouts; +0.4 ± 0.45 points vs baseline (0.9 SE). No gain; the feature stays in the observation (it is in the code the later runs use). Run 2 of 3 without a win-rate gain.
   - [-] Nav-distance potential shaping plus timeout penalty on full rounds (`runs/sim_teacher_v3_b3_navshape`): stopped unfinished, because it was training against the bot that could not hit moving players. Rerun after 5a's base exists. Curriculum (`--curriculum`, `42f8910`) not run yet.
   - [ ] Recurrent policy (GRU), only if the above plateau.
   - **Done when:** legal full-round win rate is clearly above the teammates-only baseline and timeouts are under 10%. Report after that, or after 3 runs with no gain.
5. [x] Label check on the 96 recorded live A long duels through the bridge with the 4a teacher (`scripts/check_teacher_labels_live.py`, result in `runs/sim_teacher_v4_legal_duel/live_label_check.json`): labels are deterministic, but they are not a clean aimer's. With the enemy visible, the aim label raises the median aim error from 3.8 to 10.5 degrees, turns toward the enemy in 64% of steps, and fires more off target (43% beyond 10 degrees) than on target (29% within 2 degrees). The same policy behaves this way on its own sim states (median 31 degrees off a visible enemy), so it is the learned style, not a bridge fault.
5a. [~] Make the short-duel teacher label-worthy before any live trial: it must keep the crosshair on a visible enemy and fire on target under a greedy decoder, with turn sizes like a human's.
   - [x] Step 0, what the 4a teacher exploited (no training; its own rollouts on the A long duels): it ran at the bot at full speed (median 214 u/s) and killed at contact range (median 21 u, 12.7 shots per kill, run-and-gun). The scripted bot hit a running player with 2.5% of its shots vs 70% on a standing one, because it re-aimed once per step with no lead; and players could overlap. Fixed in `685470f` (one-step target lead, player-player collision). The same 4a policy then wins 32% of A long duels (was 98%); the standing scripted aimer is unchanged (94%). All teachers trained before `685470f` (v1-v4, v3 b0-b2) learned against the weak bot.
   - [x] Live `mover` recording (worker 9, 48 A long duels, `data/live_traces/mover/` in the fast-sim worktree): stock bots land 11-20% of shots on a strafing, crossing or rushing ego and 16% on a standing one (18.6 shots per episode); the ego died in 75-100% of episodes; a rushing ego got to a median 550-590 u (min 132 u) before dying. The sim bot hit 73% in short bursts. Refitted (`523e44a`: noise 2.0 deg, 20-step sprays, no lead, no recoil compensation): sim hit rate 13-15% standing/strafing/crossing (live 12-17%), 40% on a rusher (live 11-15%, still too high); time of death 36/38/51/25 steps vs live 30/35/66/27. The old rushing teacher wins 17-21% against it; a standing scripted aimer wins 87.5% (live 79%). Fitted on all the data, no held-out set.
   - [-] `runs/sim_teacher_v5_legal_duel`: stopped unfinished, trained against the pre-fit bot.
   - [x] Base on the live-fitted bot, plain PPO (`runs/sim_teacher_v6_legal_duel`, 300M env-steps): 0.0% wins, 38.8% losses, 61.2% timeouts sampled (greedy the same). It learned to avoid the fight.
   - [-] Timeout penalty -1.5, one change from v6 (`runs/sim_teacher_v7_timeout`): stopped by the sim thread at 88M of 300M steps with 0.0% wins, 98.6% losses, 1.4% timeouts in training. The penalty turned hiding into dying; no wins. Not run to completion.
   - [x] Scripted sim teacher (`cs2rl.sim.scripted_teacher`, `739da9c`): walks the nav graph to the enemy, then stands, aims at the head and fires when on target; stateless. On the eight duels vs the fitted bot: 87.3% ± 0.2% wins (chest aim 79.3%), no timeouts, 65-bin and continuous actions the same.
   - [~] Warm start (coordinator's option 3): imitate the scripted teacher in the sim (DAgger mixing), then PPO with a KL anchor to the imitated policy decaying to 0. A 3-minute smoke run (30 imitation updates + 150 PPO updates, 12M steps, 1,024 envs, `runs/smoke_warm`): imitation alone 67.3% wins greedy; after PPO 97.5% ± 0.1% greedy / 94.8% sampled, 0.03% timeouts. It wins by standing and shooting (median 0.2 degrees off a visible enemy, kills at 666 u in 2.8 shots, speed 0 when firing). Live label check on the 96 recorded duels: label reduces aim error in 96.9% of steps, turns toward the enemy 100%, fires on target 99.7%, never fires with no enemy visible. Full run `runs/sim_teacher_v8_warm` (100 imitation updates, KL 1.0 decaying over 500 updates, 300M steps) training.
   - [ ] Crosshair shaping and decoder/entropy change: only if the warm-started teacher still needs them. Turn-size check against `human_turn_size_16hz.json` still to do on v8.
5b. [~] Human prior for the sim teacher (`77007a5`, `ffab056` on fast-sim; built by a delegate, tests re-run by the sim thread: 24 pass).
   - [x] Converter and dataset: 40 Dust2 matches -> 8,811,178 samples at 16 Hz (train 5.72M / held-out 3.09M by match), 7.65M clean, in `data/human_prior/` (4.5 GB, fast-sim worktree). Flagged: flashed 349,733; smoke 450,084; plant/defuse 39,488; after round end 377,949.
   - [x] Label timing: max |label - wrap(state[t+4] - state[t])| = 0.0 degrees for yaw and pitch over 8,811,178 steps (a window one tick early gives 0.467 degrees mean yaw error). Agrees with the Data thread's forward-looking result.
   - [x] Visibility vs the dataset's per-frame flags (11 matches, 1,061,137 pairs): no smoke 99.81% agreement (annotation-yes/sim-no 324, annotation-no/sim-yes 1,393, of which 1,264 are the sim's edge points at a median 1,114 u); with smoke, 93.57% for "visible" (9,566 sim-visible through smoke), which is what the smoke mask removes. The annotations come from awpy's decimated mesh, so they are not ground truth.
   - [x] Human turn-size reference: `/Users/ian/.t3/worktrees/rlGame/fast-sim-900a4f10cae4a0d9/data/human_prior/human_turn_size_16hz.json` (yaw per 16 Hz step with an enemy in line of sight: p50 0.37, p90 4.16, p99 41.4 degrees).
   - [x] BC policy v0 (`runs/human_prior_bc_v0`, set encoder for up to 10 players, single-step input): does NOT beat repeat-previous. Held-out yaw MAE 1.95 vs 1.97 hold-W vs 1.71 repeat-previous; fire F1 0.40 (0.55 on combat steps) vs 0.86 repeat-previous. In the sim duels it wins 8.7% sampled / 3.3% greedy; sampled turn sizes match the human distribution (p50 0.36 vs 0.37, p90 3.97 vs 4.16), greedy never turns.
   - [ ] Decide the prior's input: a single state carries little about the next mouse movement; a short history of past observations (not past actions, which the audit showed gets copied) is the obvious next step. Then RL initialisation and the KL anchor.
6. [~] Live trial as an eval, not training: sim teacher vs the scripted live teacher (83 dmg, 0.48 win at d0) on eval set v2, 256 episodes per arm, next fleet session.
   - [x] `cs2rl.sim.live_teacher.SimTeacherPolicy` (`905ff77`): checkpoint + `LiveObsBridge`, greedy decode, returns the live env's action dict; scenario participants found from spawn points on the first snapshot. Dry test on 16 recorded live duels driven as 4 interleaved envs: turns toward the enemy 38/40, fires when within 2 degrees 331/331.
   - [x] Eval set v2 scenarios copied into the sim (`cs2rl.sim.scenarios.EVAL_V2_SCENARIOS`, `d419245`), retakes as elimination only. Scripted sim teacher on them vs the fitted bot: duels 98-100% wins, skirmishes 79% and 94%, A retake 88%, B retake 66%.
   - [~] Teacher for those scenarios (up to 6 players, observation 172 wide): `runs/sim_teacher_v9_evalv2`, warm start + KL anchor, 300M steps, training.
   - [ ] Before the trial: confirm fire at more than 10 degrees off is always paired with a turn that lands on target the same step; confirm it never fires with only a teammate in line of sight (2v2, 3v3); turn-size check vs the human reference.
   - [ ] Main thread wires `SimTeacherPolicy` into `eval_ab` (see Handoffs).
7. [ ] Self-play: the teacher against copies of itself via the controlled-opponent slot.

## Sim thread: open fidelity issues

- [ ] Long-range spray gap: at 515 and 780 u, live uncontrolled sprays kill 50–75% of the time vs 96–100% in the sim. Cause unknown; recoil scale and arm hitbox ruled out.
- [ ] Look at the 16 remaining game-visible / sim-not cases individually.
- [x] Frame check of the sim-visible / game-not cases: done by the main thread (`runs/spotted_lag_check`, 24 live episodes). About half of the frames where the sim rule says an in-view enemy is visible had `spotted=False` (86/173 in steps 0-8, 115/223 on re-peeks); main landed `spotted OR sim-LOS` in `protocol.py` (`2df7275`).
- [ ] Visibility and combat data exist only for A long (open ground, ~780 u). No live data for close corners, other areas, or full-round combat.
- [ ] Held-out human-data damage check: 97.3% vs the 99% bound.
- [ ] Footstep cue can differ when a real player shift-walks; the snapshot lacks held keys.
- [ ] The T spawn → B route (~4,700 u) hasn't been compared with the real route; path behaviour with a moving goal is untested.
- [x] Rerun the throughput benchmark after the recent changes: 466k env-steps/s at batch 16,384 and 487k at 4,096 for the env alone (after `5e1095d`); ~240k with the policy (measured before the visibility change).
- [~] Bot accuracy on moving players: validated against the `mover` recording and refitted (`523e44a`); the one-step lead from `685470f` was removed by the fit (lead 0). Remaining gaps: the sim bot hits a rushing ego 40% vs 11-15% live, and kills a crossing ego at step 51 vs 66 live. Player-player collision (32 u) is still unvalidated: no live ego got closer than 132 u to a bot.
- [ ] No bomb logic: rounds end on elimination only, so the two live retake scenarios are rejected and the sim's full rounds have no plant or defuse.
- [ ] Scripted bot limits after the live fit (`523e44a`): it wins 12.5% of A long duels against a standing scripted aimer vs 21% live; it does not jump, duck or strafe; it knows the nearest enemy's position when it has never seen one. All bot data is A long at about 780 u, difficulty 0 and 1.
- [ ] Step timing jitter is not modelled: live steps are exactly 4 ticks 93.3% of the time (3 or 5 otherwise); the sim always uses 4.
- [x] Linux build: `maturin develop --release` built cleanly on the Vast box and `tests/test_sim_nav.py` passed 4/4 there (main thread, 2026-12-08). The rest of the sim's tests have not been run on Linux.
- [ ] The teacher trainer's evals sample actions from the policy; no greedy-decoder eval exists yet.
- [ ] `sim_teacher_v1` and `v2` predate `obs_live_compat`, so neither can be used through the bridge.

## Handoffs (cross-thread requests)

- Main → Sim: none open.
- Data → Main: Domain-match client settings for live fleet (`scripts/launch_live_fleet.sh` `cs2rl_client.cfg` + `cs2_video.txt`) to match `10k` dataset renders: (1) add `cl_drawhud 0` and `crosshair 0` to `cs2rl_client.cfg` (removes radar, timer/avatars, killfeed stack, chat/money spam, health/ammo/weapons, and dynamic green crosshair; `sv_cheats 1` is already set); (2) keep `r_drawviewmodel 1`, 16:9 aspect, and default `fov_cs_debug 0` (matches `10k` 106.26°×73.74° Hor+ FOV); (3) to reduce native 448×252 aliasing vs `10k` 1280×720 downscale, enable `setting.r_csgo_cmaa_enable "1"` (or `setting.msaa_samples "2"` / render at 896×504 if GPU headroom allows); (4) check brightness after HUD-off (`10k` is ~12–20 luma brighter than current live `w9` captures; try `setting.videocfg_hdr_detail "1"` or `r_fullscreen_gamma 2.0` if still dark). Checkpoints A/B for zero-shot `eval_ab` coming next.
- Sim → Main: the visibility gate bug (main steps 7–8). Share the frame-check result back with the sim thread.
- Sim → Main: for main step 9 on the Vast box, the build is `cd rust/cs2sim_core && maturin develop --release` (needs rustup's cargo and `maturin` in the venv; untested on Linux), and the collision mesh is gitignored, so copy `data/cs2_extract/de_dust2_collision_v2.npz` and its `.json` sidecar (about 3 MB) from the fast-sim worktree or set `CS2RL_SIM_COLLISION`. Tell the sim thread if the Linux build fails.
- Sim → Main (done 2026-12-09 04:42 box time; worker 9 returned with `bot_stop 0; bot_dont_shoot 0; bot_difficulty 0; host_timescale 0.9`): one fleet worker for about 8 minutes tonight, before the box is destroyed, to record stock bots shooting at a moving ego (`scripts/record_sim_trace.py --worker N --blocks mover`: 48 A long duels, ego strafes / runs across / rushes and never fires, bot difficulty 0 and 1). It sets `bot_stop 0; bot_dont_shoot 0` and nothing else. Needed to validate the sim bot's target lead and player-player collision (`685470f`). Reply with a worker and a window.
- Sim → Main (open, 2026-12-09): add a sim-teacher arm to `scripts/eval_ab.py` next to `TeacherEvalRunner`. Interface, on fast-sim `905ff77`: `from cs2rl.sim.live_teacher import SimTeacherPolicy`; `policy = SimTeacherPolicy(ckpt_path, num_envs=len(vec_env.envs))`; after each env reset `policy.start_episode(w, scenario)`; each step `actions = policy.act_batch({w: (info_map[w]["snapshot"], info_map[w]["ego_slot"]) for w in active_workers})`, which returns `{w: {"pitch_bin", "yaw_bin", "buttons" (12 floats), "weapon_class": 0}}` ready for `apply_action_only`. It needs the Rust extension, the collision mesh and the checkpoint on the box; `start_episode` raises if the scenario has more players than the checkpoint handles. Checkpoint to use will be `runs/sim_teacher_v9_evalv2/latest.pt` (not finished).
- Sim → Main (answered 2026-12-09): the T spawn of `dust2_b_tunnels_duel_ct_v2` is valid live (bot at z 6.0 on the first snapshot). In the sim's mesh the floor there is at z 0 and the 32 u hull grazes a door frame and a player-clip plane by 2 u; the sim was lifting the player 73 u over it. Fixed in `72a0e8b` (spawns that overlap geometry are nudged sideways up to 24 u); it was the only affected spawn across all sim scenarios. `sim_teacher_v9_evalv2` restarted on the fix.
- Sim → Main: live scenario spawns showed armor 0 and no helmet on worker 9 although the launch script sets `mp_free_armor 2`; the sim now copies that. Confirm it is intended. **Confirmed (main):** `CS2RLBridgePlugin.cs:930-941` strips weapons and only gives knife/pistol/rifle/c4 without `item_assaultsuit`, so live scenario spawns intentionally keep `armor=0, helmet=False` for now to stay apples-to-apples with baselines and the sim; main will notify sim before changing it.

## Decisions log (why things are the way they are)

- 2026-12-07: host timescale and step rate are set so each step covers ~62.5 ms of game time. At 1.5×, ~186 ms per step gave 19.7 dmg/ep vs 56.2 at 0.5×. The current runs use 0.9× at ~14.6 Hz, about 61 ms.
- 2026-12-07: friendly fire stays on. Teamkilling is handled with a penalty plus `team_damage`/`teamkills` eval stats, not with `mp_friendlyfire 0`.
- 2026-12-08: live PPO parked. v8 showed no measurable gain, and the apparent decline was 64-episode eval noise (frozen control).
- 2026-12-08: longer data comes through DAgger on full rounds, not longer PPO runs. Memory (v8) is a separate single change after v7.
- 2026-12-08: the privileged sim teacher (`sim_teacher_v1`) is not used for live labels, because its wall pre-aims are unlearnable from pixels. Only legal-observation teachers label.
- 2026-12-08: human-data scale-up is the top priority. VPT-style recipe: imitate at scale, then fine-tune live. The current policy pretraining used ~8.9 POV-hours (1.1 of Dust II, 1-second clips; observed in the Unity shard manifests); `10k` offers ~9,824.
- 2026-12-08 (audit): DAgger versions paused; pretraining must match deployment (prev-action off, HUD-free frames) and is judged by live zero-shot `eval_ab`. See the audit section.
- 2026-12-08: user set the finish line (holds up against real players, human-looking as a side goal, human-data lean, all maps eventually) and the compute cost policy (no idle boxes).
