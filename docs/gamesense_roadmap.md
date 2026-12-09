# CS2 RL Game-Sense & Tactical Progression Roadmap

This roadmap covers the post-1v1 stages once the policy reliably wins direct-sightline aim duels (`bot_difficulty=1..2`) via Phase A Live DAgger and patched Phase B Aux-Grounded PPO on the live 12-worker CS2 fleet.

The invariants and stage corrections below come from the 2026-12-07 RL methods audit and an independent code review of `ppo.py`, `live_env.py`, `dagger.py`, `policy.py`, `critic.py`, `record_eval_reel.py` and `CS2RLBridgePlugin.cs`. They describe the target behaviour; check the code and `configs/online_ppo.yaml` against them rather than assuming they have landed.

**Verify before relying on (unknown at review time):**
- Server recoil cvars (`weapon_recoil_scale 2.0`, view-punch `0.45`) match the defaults assumed in Stage 1 item 4.
- `player_footstep` fires server-side in CS2 (Stage 2 item 3).
- `EntitySpottedState` behaviour through smokes and flashes (Stage 2 item 2).
- Several headless clients on one Steam account can join one `sv_lan` server (Stage 5 item 1).
- The size of the banded-pass vs. acting hidden-state mismatch on trained weights (measured `0.15-0.29` on random init only).
- `DreamedCS2Env` (`docs/stage4_dreamed_rl_env.md`) was not reviewed; no claim here covers it.

## Prerequisite Gate & Core Invariants (Before Starting Game-Sense)

Do not expand to occluded multi-angle rounds until micro-combat and evaluation gates are bias-free (`live_dagger_v2` reached `53.94 dmg/ep` and `0.41 kills/ep` at `[EVAL u=120]` on `bot_difficulty=0`, and `48.4 dmg/ep` on the hybrid evaluation reel):
- **Step timing & fleet health invariants (measured 2026-12-07):**
  - **Game-time step must stay near `62.5 ms` (16 Hz).** Game time per step is `host_timescale / measured wall steps per second per worker`, not the configured `step_hz`. At `host_timescale: 1.5` the fleet reached only `~8.5` wall Hz per worker (`~190 ms` per step), and the same `live_dagger_v2/best` checkpoint with the same decoder scored `19.7 dmg/ep` there against `56.2 dmg/ep` at `host_timescale: 0.5` (64 episodes each). Raise `host_timescale` only after measured wall Hz supports it (`16` Hz for `1.0`, `24` Hz for `1.5`).
  - **Every gate number needs its timing and client state stated.** Check each bridge `/health` shows `human_players: 1` before trusting a live number; the env must raise, not fall back to a bot, when the client is gone. Episodes cut short by a client drop are discarded.
  - **Clean 128-episode baseline provenance (`runs/eval_baselines_blackwell.json`, measured 2026-12-08):** Re-measured `runs/live_dagger_v2/best.pt` (`repeats=16`, `seed=12345`, `0/256` dropped episodes, `human_players: 1`, `~66 ms` game-time/step, eager BF16): `bot_difficulty=0` scored `49.8 +/- 5.2 dmg/ep`, `0.320 kills/ep`, `35.7%` win rate (`52.2%` 1v1), `hm_loc_err = 0.703`, `fire_p_vis = 0.370`, `fire_p_novis = 0.0233` (`55.4 +/- 8.2 dmg/ep`, `0.391 kills/ep`, `58.3%` 1v1 on 64-ep 12-worker eager); `bot_difficulty=1` scored `37.1 +/- 5.2 dmg/ep`, `0.266 kills/ep`, `25.0%` unbiased win rate (`29.3%` 1v1), `hm_loc_err = 0.637`, `fire_p_vis = 0.386`, `fire_p_novis = 0.0228`.
  - **Friendly fire stays on** in 2v2/3v3 scenarios, with a reward penalty for ego team damage and teamkills and an eval stat for both, so the policy learns not to target teammates.
- **Permanent policy & PPO invariants:**
  - Keep `disable_prev_action: true` permanently across all BC, DAgger, and PPO configs to prevent autoregressive `prev_action` copycat collapse.
  - **Keep `compile_backbone: false` on Blackwell multi-worker fleets.** On RTX PRO 6000 Blackwell (`sm_120`, PyTorch 2.15 + CUDA 13.2), `torch.compile(..., mode="reduce-overhead")` CUDAGraphs corrupted 12-worker DINOv2-S spatial tokens (`hm_loc_err` degraded from `0.345` to `0.744` and `damage_per_ep` dropped from `55.4` to `28.3` on the same 64-episode `live_dagger_v2/best.pt` evaluation), whereas eager BF16 ran faster (`75.8s` vs `77.4s`) with uncorrupted representations.
  - **Exact train-acting context parity:** Pre-encode frames once and evaluate/train the temporal trunk on **unfolded 16-frame windows** (carrying a 15-frame non-target prefix across rollout boundaries), rather than a single 31-frame banded-mask pass over 4 transformer layers (which dilates the effective receptive field past 16 frames).
  - **Spatial grounding freeze during online PPO:** When `freeze_spatial_encoder: true`, also freeze `aux_heatmap_head`, `spatial_aim_proj`, and `crosshair_fovea_proj` (with conservative `actor_lr ~ 6e-6`, `ppo_epochs <= 2`, `weight_decay: 0.0`) so low-visibility PPO rollouts cannot degrade Phase A's grounded enemy detector.
  - **Critic, KL & anti-evasion discounting stability:** Separate `terminated` vs. `truncated` GAE bootstrapping, pair `s_{t+1}` bootstraps with `h_{t+1}`, disable `vf_clip_eps=0.2` on unnormalized returns (`-2..+6`) or normalize returns, use `critic_warmup_updates >= 20`, enable `per_group_ppo_clipping: true`, set `ent_coef: 0.0`, keep VPT `KL(pi_ref || pi_theta)` active across **all** heads (including masked weapon/button heads so unused logits do not drift while the shared trunk updates), and pair `stall_timeout_penalty = -1.60` with continuous `step_penalty: -0.005` (under `gamma = 0.995`, a terminal-only `-1.60` timeout at 320 steps discounts to `-0.32`, which otherwise rewards backing away over engaging).
  - **Unbiased eval, decoder & timescale parity:** Use one shared hybrid decoder across `ppo.py` fast-slice eval and `record_eval_reel.py` (`aim_temperature=0.25` or greedy aim, deterministic WASD/buttons at `p >= 0.50`, `fire_threshold ~ 0.35`, `combat_action_mask: true`), keep `host_timescale` matched when comparing gate numbers (`0.5x`/`1.0x` lowers game-time action latency relative to `1.5x`), and fix 2v2/3v3 `win_rate` survivorship bias by counting early ego-death episodes rather than dropping episodes where `won is None`.
  - **Regression tests (`tests/test_live_cs2.py`):** Maintain unit coverage for unfolded-window parity vs. `_act_batched`, cross-rollout 15-frame prefix carry-over, `terminated` vs. `truncated` GAE with `h_{t+1}`, unclipped critic updates, full-head VPT KL under `combat_action_mask`, and unbiased `win_rate`.
- **Gate metrics:**
  - `bot_difficulty=0` eval: `>= 50` dmg/round, `>= 0.5` kills/ep, low visible-enemy heatmap localization error (replace raw `hm_peak > 0.50`, which corresponds to `p = 1/13` under `pos_weight=12`), `fire_p_vis >= 0.30` with `fire_p_novis <= 0.01`.
  - `bot_difficulty=1` (and ideally `2`) eval: consistent `> 50%` unbiased win rate and clean selective firing.

---

## Stage 1: Aim Precision, Local Readout & Teacher Mechanics (If 1v1 Duels Plateau)
*Effort: ~2-3 hours (all model additions below can be wired as zero-init residuals to avoid scratch retraining)*

If 1v1 duel performance plateaus below the gate, apply these fixes in order:
1. **Zero-init residual `4x6` crosshair readout (`src/cs2rl/models/policy.py`):** Add a flattened `4x6` central token projection (`2x2` spans `~+-4.8 deg` at `fx=168`) as a zero-initialized residual branch into `frame_visual` so existing checkpoints load directly. Defer any `168x168` fovea crop until client render resolution in `scripts/launch_live_fleet.sh` is raised above native `448x252` (otherwise cropping adds zero pixels and requires a second fixed-size ViT pass).
2. **Local `5x5` soft-argmax & un-weighted Gaussian heatmap targets (`src/cs2rl/models/policy.py`):** Restrict `_compute_spatial_aim_residual` soft-argmax to a `5x5` window around `argmax(hm_logits)` so 575 background cells do not dilute peak mass. When switching `enemy_heatmap` targets to a 2D Gaussian (`sigma ~ 0.75` patch), drop `pos_weight=12` to `1.0` so soft Gaussian tails do not train toward `0.75` and flatten peaks.
3. **HL-Gauss 65-bin aim loss (`src/cs2rl/live/dagger.py` & `src/cs2rl/models/action_space.py`):** Compute Gaussian-smoothed targets in **bin-index space** (`sigma ~ 0.75` bins, since mu-law bin widths vary from `0.17 deg` near zero to `4.5 deg` at `30 deg`) directly from the teacher's continuous `dp, dy` deltas rather than quantized bin centers.
4. **Phase A privileged teacher upgrades (`src/cs2rl/live/dagger.py` & `CS2RLBridgePlugin.cs`):** While `VisualActionPolicy` is visual-only (`disable_prev_action: true`, no ego velocity scalar until Stage 2), do **not** gate teacher `FIRE=0` / `BACK=1` on unobservable server horizontal speed (`> 73 u/s`), which suppressed `fire_p_vis` from `0.38` to `0.247` (`< 0.35` eval fire threshold) in `live_dagger_v3`; instead use **visually observable Frame-0 crouch-braking** (`teacher_pre_brake_deg: 12.0`, `teacher_crouch_max_dist: 2000.0`, `WASD=0, DUCK=1` whenever a visible enemy is within `12 deg`) and key recoil phase off burst onset (`5`-on/`1`-off) rather than global `step_idx % cycle` (exporting `pawn.AimPunchAngle` if needed later). Replace straight-line no-LOS wall-walking with Dust2 peek waypoints (`b_tunnels`, `mid_cat`, `b_retake`, `a_retake`, `a_long`) plus 3D elevation pitch pre-aim/re-leveling and `player_hurt` turning, keep `btn_novis_move_weight: 1.0` once peek waypoints are active (setting `0.05` pulled `P(W | occluded)` below the `0.50` eval threshold and froze `mid_doors`), apply hard-negative teammate fire discrimination (`teammate_fire_neg_weight: 4.5` on `teammate_in_view & ~enemy_los`, teacher line-of-fire hold + sidestep when a teammate blocks the crosshair, and teammate chunk retention in replay) so `fire_p_teammate_only` does not lift `fire_p_novis` above `0.01`, and use 16-step (`1.0 s`) segment `beta` mixing. (Crouch eye-height is already handled in `src/cs2rl/live/protocol.py:443`.)
5. **Instant-respawn continuous duels & selective ViT unfreezing:** Extend duels to 15-30s instant-respawn engagements if combat density limits sample efficiency; unfreeze top 2-4 DINOv2-S blocks only if items 1-4 saturate.

---

## Stage 2: Game-Sense Observability (HUD Scalars, Legal Radar & Quantized Audio)
*Effort: ~2-3 hours across `CS2RLBridgePlugin.cs`, `protocol.py`, `policy.py`, and a token-conditioned DAgger pass*

Give the student observable tactical state **before** occluded multi-angle scenarios (`VisualActionPolicy` currently sees only `448x252` RGB):
1. **Ego & round state tokens:** Feed normalized observables from `src/cs2rl/live/protocol.py` (`health`, `armor_value`, `active_weapon_id`, `ammo_clip`, `is_reloading`, round time remaining, alive counts, `bomb_planted`, `time_since_plant_sec`, `bomb_site`; note `reload` is already unmasked in `ppo.py`, whereas pistol/rifle `weapon_class` slots stay masked until inventory tokens are active).
2. **Python-gated human-legal radar tokens:** Build radar blips strictly from `spotted_by_slots` intersected with **alive teammates** (freezing each enemy blip's coordinates at spot time so `/state` never leaks live post-spot movement), alongside ego map position/heading, alive teammate vectors, and bomb radar state. Test smoke/flashbang `EntitySpottedState` edge cases explicitly.
3. **Quantized sound & damage-direction cues:** Register `weapon_fire` in `CS2RLBridgePlugin.cs` and derive audible footsteps from server player velocity + grounded state if `player_footstep` does not fire server-side. Quantize cues into `8-12` ego-relative bearing sectors and `3` range bands within CS2 audible radii rather than exact through-wall 3D vectors.
4. **Zero-init wiring & token training:** Add a single zero-initialized linear projection directly into `fused` before `fuse_norm` (no LayerNorm on the zero branch, single zeroed layer, dedicated optimizer param group at `10-30x` `actor_lr`). Train these tokens via a **legal-token-conditioned DAgger pass** on occluded scenarios, because direct-sightline 1v1 duels provide near-zero gradient signal for non-visual inputs.

---

## Stage 3: Explicit Tactical Memory Tokens First, Recurrent State Only If Needed
*Effort: ~1 hour for explicit memory tokens; ~2-3 hours only if strided context or GRU is later required*

Do not jump straight to a GRU (a 15-frame burn-in does not refresh hidden states over a 10-30s horizon, and `disable_prev_action` removes motor proprioception). Follow this complexity ladder after exact unfolded-window PPO is verified:
1. **Explicit Python-computed legal memory tokens (default):** Persist the last `K` legal enemy sightings and audible sector/range events in the environment wrapper (with `time_since` decay and ego map pose/heading so ego rotation is accounted for geometrically) and feed them as Stage 2 tokens at `O(1)` cost with zero hidden-state drift.
2. **Strided multi-second transformer context:** If richer visual memory is needed, append a small set of strided historical frame tokens (`-1s, -2s, -4s, -8s, -16s`) to the 16-frame local window.
3. **GRU last:** Introduce a recurrent GRU (with full-episode or long-segment BPTT) only if explicit memory tokens and strided attention fall short on multi-angle retakes.

---

## Stage 4: Connected Tactical Zones, Randomized Anchors & Planted-C4 Plugin Support
*Effort: ~3-4 hours across `CS2RLBridgePlugin.cs`, `scenarios.py`, and per-step buffer action masking*

Once Stage 2 observables and Stage 3 memory tokens are trained, build the missing `CS2RLBridgePlugin.cs` primitives before training on 10-40s retake and entry zones:
1. **Per-bot hold/crouch control & randomized anchor pools (`CS2RLBridgePlugin.cs` & `src/cs2rl/live/scenarios.py`):** Extend `ScenarioSpawn` in C# with per-bot stationary/crouch hold behavior (global bot cvars affect all bots) and sample defenders from `10-12` realistic site anchors per reset so the policy learns systematic angle-clearing instead of memorizing the current 3 fixed retake coordinates.
2. **Real planted-C4 reset, defuse events & reward isolation (`CS2RLBridgePlugin.cs` & `protocol.py`):** Add C# support to spawn/plant an active `planted_c4` entity at valid A/B site coordinates on reset without emitting a synthetic `bomb_planted` penalty against CT (`opp_plant`), wire `bomb_defused` / `bomb_exploded` events cleanly into round termination and reward accounting, and raise retake `max_steps` from `384` (`24s`) to `672+` (`42s+`) so the `40s` C4 timer can actually run out.
3. **Latched defusal & per-step buffered action masks:** Kit defusal takes `~80` consecutive ticks (`5s` at `16 Hz`), where independent per-step Bernoulli `use` sampling almost always aborts mid-defuse. Add short action-hold latching (or a dedicated defuse macro state when on site) and store per-step action masks in the PPO buffer whenever `use` or weapon slots are conditionally unmasked.

---

## Stage 5: Multi-Client Server Coordinator & Symmetric 2v2 Neural Self-Play
*Effort: ~1-2 days for multi-ego C#/Python refactor, then ongoing league runs*

Keep tactical RL on the live CS2 fleet, and resolve `CS2RLBridge`'s single-ego assumptions before launching self-play:
1. **Smoke-test & multi-ego refactor (`CS2RLBridgePlugin.cs` & `src/cs2rl/live/live_env.py`):** First verify that multiple headless clients on the fleet can join one `sv_lan` server simultaneously. Then refactor the global `/reset` (which currently forces all human clients onto one team), stop `live_env.py` from taking the first human as ego, replace single-request destructive event-queue draining with per-tick event sequence IDs, and build a single per-server Python coordinator env that polls `/state` once per step for all connected neural clients.
2. **Symmetric zero-sum rewards & non-terminal death:** Set `terminate_on_ego_death: false` so dead agents still receive final team round-win/loss credit, and rebalance rewards to be symmetric zero-sum for self-play (current combat shaping pays roughly `+4.5` for damage+kill vs. `-0.2` for death, which biases self-play toward reckless trades).
3. **2v2 all-policy retakes/clutches before 5v5:** Run `2` servers x `4` neural clients (`2v2`, zero Valve bots) in 20-40s planted-bomb retakes, chokepoint entries, and clutches (keeping a separate opponent pool or training both sides symmetrically so half the fleet's steps are not wasted on frozen policies; eight clients yield eight streams either way, so any density gain comes from scenario length, not from self-play itself), and warm-start grenade utility from human demo BC priors rather than scratch PPO.
