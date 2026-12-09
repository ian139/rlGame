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
4. [~] Re-rank every checkpoint vs v6c with `eval_ab` (256 d0 + 256 d1 each): stage2b_awr, live_dagger_v2, v5, v6, v6b, online_ppo_v8/latest. Output one table: diff ± SE, verdict better / same / worse.
5. [ ] Confirm `eval_ab` actually applies bot difficulty: read `bot_difficulty` back from the servers during a d1 block. In the A/A run, d0 and d1 looked the same (~34 dmg). If d1 isn't applied, mark the re-rank's d1 column invalid and fix it before step 9.
6. [~] Student-capacity check, offline (`scripts/check_dagger_capacity.py`, untracked). Hold out 10% of v6c's DAgger episodes and compare teacher-label agreement for aim, fire and move, held-out vs train. Low held-out agreement means the pixel model is the bottleneck.
7. [ ] Visibility label bug, verify on frames. The game's `spotted_by_slots` is never set before about step 6 of an episode and is slow after re-peeks. `project_visible_enemies(require_spotted=True)` feeds live_env.py:361/456 (heatmap targets, fire_p_vis/novis, blind-fire penalty), dagger.py:1528 (teacher) and ppo.py:1645.
   - Dump frames for steps 0–8 of ~20 episodes plus re-peek moments.
   - Count enemies clearly on screen while the flag is off, and show 3–4 example frames.
8. [ ] If step 7 confirms it, replace the spotted gate with geometric line of sight: the sim rule from `fast-sim` head `5e1095d` (centre line plus sideways head/chest/knee offsets), or at least spotted OR sim-LOS. Apply it to vis targets, teacher and reward/metrics together, as one change judged with `eval_ab`. Must land before v7 data collection.
9. [ ] Full-round teacher.
   - [x] The walk-graph path finder is wired into the no-LOS teacher (`2239c7c`).
   - [ ] Add the no-LOS teacher test: fail if any fallback moves straight toward an occluded enemy. No test for this was committed with `2239c7c`; only `tests/test_sim_nav.py`.
   - [ ] Confirm the Rust extension is built and the collision mesh is present on the Vast box, and that `tests/test_sim_nav.py` passes there.
10. [ ] Long scenarios.
    - 30–60 s retakes from spawn, mid control, site holds with the enemy arriving late. `max_steps` ≈ 900; `max_episode_steps` is 384 today.
    - No truncation of long episodes in the DAgger buffer (cf. `ppo.py:856`, `max_episode_tail=128`).
    - Mix about 50/50 with the existing short duels.
11. [ ] DAgger v7 from the best checkpoint per the re-rank (default v6c) on the long + short mix. Judge with `eval_ab` against that checkpoint, long-round and short-duel scenarios reported separately. Keep it if long improves > 2 SE and short d0 doesn't regress beyond 1 SE.
12. [ ] DAgger v8, long-range visual memory. Queued until v7 is judged.
    - Strided cached DINOv2 tokens at −2/−4/−8/−16 s with time-offset embeddings and a learned "empty" token at episode start.
    - Zero-init residual (test: identical logits at init) and train/act parity test. Visual tokens only, no past actions.
    - Judge vs v7 as in step 11. Also report inference ms/step and the memory-gate norm.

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
3. [ ] Scaling test, one variable (revised per Audit 2026-12-08). Build matched deployment recipe (prev-action disabled, BC+aux, unfrozen backbone, visibility-box heatmap, light augmentation, wider shard ring, event-balanced 1 s crops from 8 s windows) and fixed `10k` held-out Dust II yardstick. Run Arms A (~9 h Dust II) vs B (all 1K Dust II, ~123 h) first at matched and data-scaled steps, then Arm C (B + ~1,000 h `10k`).
4. [x] Aux targets from dataset labels (`c455a5b` on `data-10k`). `compute_policy_losses` rasterizes unoccluded enemy `visibility` boxes (`enemy_visible & box_valid`) onto the 18×32 heatmap grid when `enemy_mask` is absent; unit-tested and verified on real `10k` shards (`aux_heatmap_loss=0.7354`). Note: for Step 3 training, enforce strict visibility-box mode (error on missing visibility row, never mix masks and boxes).
5. [ ] Live check. Hand (A) and (B) to the main thread for `eval_ab` on the fleet, zero-shot and after one identical short DAgger round each. Keep the bigger data only if it wins by > 2 SE.
6. [ ] If 5 wins: scale to the full `10k`, then retest. Also the base for the long-range memory tokens (main step 12), since this data has the long rounds memory needs.

## Sim thread: priority order

1. [x] Path finder callable from Python: `cs2rl.sim.nav.get_navigator().waypoint(start, goal, lookahead=3)` (`0d24388`). 308 live positions snap; height median error 0.03 u.
2. [x] Live observation bridge: `cs2rl.sim.bridge.LiveObsBridge` (`36187fb`). Round trip has zero feature mismatch; `participants` is required on each episode's first snapshot (`5e1095d`).
3. [x] Visibility rule sees partly exposed enemies via sideways offsets (`5e1095d`). Game-visible / sim-not cases went from 97 to 16. Agreement is 94.7% excluding the first 8 steps; the rest is the game flag's lag.
4a. [~] Legal-observation teacher on the six short duels (`obs_live_compat` on), per the 2026-12-08 audit: the first thing live DAgger can use if it beats the scripted teacher's measured score. Training as `runs/sim_teacher_v4_legal_duel` (430M env-steps). Report win/loss/timeout vs the scripted bot with SE, sampled and greedy. Reference: privileged `sim_teacher_v1` reached 99.0% on these duels.
4. [~] Legal-observation teacher on full rounds (`obs_live_compat` on, 7 scenarios, dead A retake dropped). One change per run, compared on the fixed ~12k-episode eval with SE. Reference: old v2 gets 22.6% ± 0.4% wins and 23.2% timeouts.
   - [x] Baseline redo on the corrected visibility rule (`runs/sim_teacher_v3_b0_shared`, 250M steps): 26.1% ± 0.3% wins, 11.4% timeouts. Untrained policy on the same eval (teammates-only baseline): 24.8% ± 0.3% wins, 4.4% timeouts.
   - [x] Asymmetric critic (`runs/sim_teacher_v3_b1_asym`, 250M steps): 26.9% ± 0.4% wins, 23.0% timeouts; +0.8 ± 0.5 points vs baseline (1.6 SE), so not kept under rule 1. Losses fell 62.5% -> 50.0% and mean return rose -1.30 -> -0.93, but by surviving to the time limit. Run 1 of 3 without a win-rate gain.
   - [~] Legal memory features: last-seen position and time per enemy were already in the legal observation; last-heard position and time added (`6e627ce`), run `runs/sim_teacher_v3_b2_heard` training.
   - [ ] Curriculum from short duels to full rounds, plus potential-based shaping (Φ = −nav path distance to the nearest enemy) and a timeout penalty. Code is in (`42f8910`: `--curriculum`, `--nav-shaping-coef`, `--timeout-penalty`); no run yet.
   - [ ] Recurrent policy (GRU), only if the above plateau.
   - **Done when:** legal full-round win rate is clearly above the teammates-only baseline and timeouts are under 10%. Report after that, or after 3 runs with no gain.
5. [ ] Policy-label agreement on recorded live episodes through the bridge, using the short-duel teacher from 4a as soon as it exists (96 recorded A long duels).
6. [ ] Live labelling trial. Ask the main thread for workers first. The teacher labels live frames through the bridge, and the result is checked with `eval_ab` before any DAgger training uses those labels.
7. [ ] Self-play: the teacher against copies of itself via the controlled-opponent slot.

## Sim thread: open fidelity issues

- [ ] Long-range spray gap: at 515 and 780 u, live uncontrolled sprays kill 50–75% of the time vs 96–100% in the sim. Cause unknown; recoil scale and arm hitbox ruled out.
- [ ] Look at the 16 remaining game-visible / sim-not cases individually.
- [ ] Frame check of the sim-visible / game-not cases. Main step 7 covers this; share the result.
- [ ] Visibility and combat data exist only for A long (open ground, ~780 u). No live data for close corners, other areas, or full-round combat.
- [ ] Held-out human-data damage check: 97.3% vs the 99% bound.
- [ ] Footstep cue can differ when a real player shift-walks; the snapshot lacks held keys.
- [ ] The T spawn → B route (~4,700 u) hasn't been compared with the real route; path behaviour with a moving goal is untested.
- [x] Rerun the throughput benchmark after the recent changes: 466k env-steps/s at batch 16,384 and 487k at 4,096 for the env alone (after `5e1095d`); ~240k with the policy (measured before the visibility change).
- [ ] No bomb logic: rounds end on elimination only, so the two live retake scenarios are rejected and the sim's full rounds have no plant or defuse.
- [ ] Scripted bot is a rough fit to stock bots: with an active ego it kills 13% of the time vs 21% live (A long duels); bots do not jump or duck, and they know the nearest enemy's position when they have never seen one.
- [ ] Step timing jitter is not modelled: live steps are exactly 4 ticks 93.3% of the time (3 or 5 otherwise); the sim always uses 4.
- [ ] The Rust crate has only been built and tested on macOS; no Linux build has been tried (needed for main step 9).
- [ ] The teacher trainer's evals sample actions from the policy; no greedy-decoder eval exists yet.
- [ ] `sim_teacher_v1` and `v2` predate `obs_live_compat`, so neither can be used through the bridge.

## Handoffs (cross-thread requests)

- Main → Sim: none open.
- Data → Main: Domain-match client settings for live fleet (`scripts/launch_live_fleet.sh` `cs2rl_client.cfg` + `cs2_video.txt`) to match `10k` dataset renders: (1) add `cl_drawhud 0` and `crosshair 0` to `cs2rl_client.cfg` (removes radar, timer/avatars, killfeed stack, chat/money spam, health/ammo/weapons, and dynamic green crosshair; `sv_cheats 1` is already set); (2) keep `r_drawviewmodel 1`, 16:9 aspect, and default `fov_cs_debug 0` (matches `10k` 106.26°×73.74° Hor+ FOV); (3) to reduce native 448×252 aliasing vs `10k` 1280×720 downscale, enable `setting.r_csgo_cmaa_enable "1"` (or `setting.msaa_samples "2"` / render at 896×504 if GPU headroom allows); (4) check brightness after HUD-off (`10k` is ~12–20 luma brighter than current live `w9` captures; try `setting.videocfg_hdr_detail "1"` or `r_fullscreen_gamma 2.0` if still dark). Checkpoints A/B for zero-shot `eval_ab` coming next.
- Sim → Main: the visibility gate bug (main steps 7–8). Share the frame-check result back with the sim thread.
- Sim → Main: for main step 9 on the Vast box, the build is `cd rust/cs2sim_core && maturin develop --release` (needs rustup's cargo and `maturin` in the venv; untested on Linux), and the collision mesh is gitignored, so copy `data/cs2_extract/de_dust2_collision_v2.npz` and its `.json` sidecar (about 3 MB) from the fast-sim worktree or set `CS2RL_SIM_COLLISION`. Tell the sim thread if the Linux build fails.
- Sim → Main: live scenario spawns showed armor 0 and no helmet on worker 9 although the launch script sets `mp_free_armor 2`; the sim now copies that. Confirm it is intended.

## Decisions log (why things are the way they are)

- 2026-12-07: host timescale and step rate are set so each step covers ~62.5 ms of game time. At 1.5×, ~186 ms per step gave 19.7 dmg/ep vs 56.2 at 0.5×. The current runs use 0.9× at ~14.6 Hz, about 61 ms.
- 2026-12-07: friendly fire stays on. Teamkilling is handled with a penalty plus `team_damage`/`teamkills` eval stats, not with `mp_friendlyfire 0`.
- 2026-12-08: live PPO parked. v8 showed no measurable gain, and the apparent decline was 64-episode eval noise (frozen control).
- 2026-12-08: longer data comes through DAgger on full rounds, not longer PPO runs. Memory (v8) is a separate single change after v7.
- 2026-12-08: the privileged sim teacher (`sim_teacher_v1`) is not used for live labels, because its wall pre-aims are unlearnable from pixels. Only legal-observation teachers label.
- 2026-12-08: human-data scale-up is the top priority. VPT-style recipe: imitate at scale, then fine-tune live. The current policy pretraining used ~8.9 POV-hours (1.1 of Dust II, 1-second clips; observed in the Unity shard manifests); `10k` offers ~9,824.
- 2026-12-08 (audit): DAgger versions paused; pretraining must match deployment (prev-action off, HUD-free frames) and is judged by live zero-shot `eval_ab`. See the audit section.
- 2026-12-08: user set the finish line (holds up against real players, human-looking as a side goal, human-data lean, all maps eventually) and the compute cost policy (no idle boxes).
