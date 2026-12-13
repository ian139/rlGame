# Eyes + brain: live sources and the live glue (stages 1 and 5, main thread)

Draft, 2026-12-11. Stage 1 (the interface spec) is the Sim thread's document; section 1 here is the
live side's input to it. Section 2 is the stage-5 design. Numbers marked *measured* come from
`runs/session_dec11/timing.json` (10 workers, 2× RTX 4090, 64 vCPU, timescale 0.9); the rest are
budgets to verify.

## 1. What the live game can supply each step

Source today: the CS2RLBridge plugin snapshot (`GET /state`, built on every server tick) plus its
event queue. Legal class follows the user's rule: radar/HUD-level state may come from the game;
enemies must be perceived from pixels.

| Feature (sim `PF` / globals) | Plugin field | Class | Notes |
|---|---|---|---|
| Ego position | `pos_x/y/z` | (a) radar | Exact; the radar shows it to a human less precisely. |
| Ego velocity | `vel_x/y/z` | (a) derived | Not on the HUD; equivalent to position deltas, so treat as radar-derived. |
| Ego view angles | `pitch`, `yaw` | (a) | Eye angles; aim punch is not included (see "cannot supply"). |
| Ego grounded, duck | `grounded`, `duck_amount` | (a) | The player knows these. |
| Ego health, armour, helmet, defuser | `health`, `armor_value`, `has_helmet`, `has_defuser` | (a) HUD | |
| Ego weapon, clip, reserve, reloading | `active_weapon_id`, `ammo_clip`, `ammo_reserve`, `is_reloading` | (a) HUD | Shots fired per step: clip deltas (as the bridge does now). |
| Ego inventory, money | `inventory_ids`, `balance` | (a) HUD | |
| Ego scoped / zoom, flash | `is_scoped`, `zoom_level`, `flash_duration` | (a) | Flash is visible on screen anyway. |
| Teammate positions, alive, health | per player, same fields | (a) radar | The radar shows teammates always; health is on the team HUD. Teammate view angles are on the radar as a facing cone (coarse). |
| Enemy alive (kill feed) | `player_death` events | (a) HUD | Kill feed: who died, by whom. |
| Enemy spotted by a teammate | `spotted`, `spotted_by_slots` | (a) radar? **decision needed** | CS2's radar shows enemies spotted by any teammate. Legal for a human, but it gives enemy positions without pixels. Its known lag: 49.7% of visible enemies unspotted in a peek's first 8 steps (TODO item 10). Recommend: allow it as the radar does, behind a flag, and train the brain with it present and absent. |
| Enemy position, velocity, angles, weapon, health when in own view | (true values exist) | (b) pixels | Must come from perception; the true values are eval-only ground truth. |
| Enemy state when not in view | | (c) memory | The sim's last-seen rules over (a)+(b). |
| Round phase, time elapsed, scores | `round_phase`, `round_time_elapsed_sec`, `ct_score`, `t_score` | (a) HUD | |
| Bomb planted, time since plant | `bomb_planted`, `time_since_plant_sec` | (a) HUD | The announcer and HUD show the plant; CS2 shows no bomb countdown, but a player can time it from the plant. |
| Bomb site | `bomb_site` | (a)/(c) **decision needed** | T knows it; CT learns it from the radar once the bomb is seen. Recommend (a) for T, (c) for CT. |
| Bomb position (carried, dropped, planted) | `bomb_pos`, `has_bomb` | (a) for T | T radar shows the bomb; CT only when spotted. |
| Sound cues | none (clients run `-nosound`, `SDL_AUDIODRIVER=dummy`) | **decision needed** | Options: (1) drop sound features and retrain; (2) audio capture per client (PulseAudio null sink, a sound-localisation model: new work for the Data thread); (3) compute the sim's sound cues from server events (`weapon_fire`, footsteps) with the sim's own hearing rules: what a human hears, but derived from privileged positions. Recommend (1) first, (3) as the next step if the brain loses too much without sound. |

What the live side cannot supply (as of today):
- Ego aim punch, inaccuracy and tagging slowdown: not exposed by CounterStrikeSharp 1.0.381 in a
  usable form (`AimPunchAngle` is absent; checked 2026-12-11). The bridge already blanks these
  with `obs_live_compat`; keep that.
- Enemy anything beyond the kill feed and (if allowed) the radar spot, without perception.

Latency of the game vector relative to the frame (*measured*, eval settings): the snapshot is read
after the capture, `capture_to_snapshot` p50 9.3 ms, p90 20.5 ms, p99 31.8 ms, i.e. under half a step
(a step is 62.5 ms wall at 16 Hz, ~4.1 server ticks at timescale 0.9). So the HUD/radar vector is
from the same step as the frame, up to about two ticks newer. For self state this is harmless. For
projecting a perceived enemy into the world it matters only during fast turns (section 2.3).

## 1b. Review of the Sim thread's spec (`docs/sim_live_interface.md`), live side, 2026-12-11

The coordinator's decisions (TODO, eyes + brain section) supersede the open questions in section 1:
radar spots allowed behind a flag, bomb per the existing legality rule, sound dropped for now.

Game vector, field by field against the plugin snapshot:
- Present: own position, view angles, velocity, on-ground, duck, health, armour, helmet, clip,
  reserve, reloading, weapon; teammates' position, yaw (radar facing), health, alive; alive counts
  (from `player_alive`); round time used (`round_time_elapsed_sec` plus the scenario's limit);
  carrier (`has_bomb`, ego and teammates), kit (`has_defuser`), planted, site, time since plant,
  planted bomb position.
- **Missing: dropped-bomb position.** `bomb_pos` is set only once the bomb is planted. Needs a
  plugin addition: the `weapon_c4` entity with no owner -> position and a `bomb_dropped` flag.
- **Missing: own plant / defuse progress.** Not in the snapshot. Plugin addition: `CC4`
  arming state and arming start time for the planter, `CPlantedC4` defuse countdown and
  `being_defused` for the defuser, reported as progress 0-1 on the ego's row. Main thread adds both
  in the plugin as part of stage 5 (the plugin builds locally with the .NET 10 SDK).
- Clip size per weapon: a static table on the glue side (the sim already has one).

Conflicts and changes to agree:
1. **Radar spots.** The spec proposes own perception only in v1; the coordinator allowed
   teammate-spotted enemies behind a flag, with the brain trained under random dropout of them.
   Live supplies them from `spotted_by_slots` (note its first-contact lag). Suggest the sim exposes
   one param for it, trained with dropout, and the glue sets it per `eval_ab` arm.
2. **Association must be one implementation.** The spec's rule (nearest last-seen within 300 u,
   no motion model; leftovers to never-seen, else longest-unseen) replaces my draft's Hungarian +
   motion model. To keep sim and live identical it should live in the Rust core: the perceived
   mode of `observe_external` takes the raw detections per env (up to 5 × [yaw offset, pitch
   offset, distance, height, confidence]) plus the ego's eye position and view angles, and does
   projection, association and the "perceived this step" flags itself. The glue then only
   passes arrays; it never builds enemy rows in Python.
3. **Projection angles.** The detection is relative to the frame's view; the game vector is read
   ~9 ms later (p99 32 ms). The glue passes the view angles it believes the frame was rendered with
   (the previous snapshot's angles plus the commanded turn, when the turn exceeded ~2°); the core
   takes them as an input rather than reading the ego row's angles.
4. **Perception budget.** The spec budgets ~20 ms for perception; the eval step is already 71.5 ms
   median against 62.5. Ask for ≤ 15 ms for the batch of 9-10 frames on a 4090 (coordinator: hard
   requirement), so total glue compute stays near 25-30 ms.
5. **Planting.** Fits the live action path: the glue maps a planting `use` to weapon class 42 (C4,
   key 5, already in `weapon_class_to_key`) on the first step and holds `fire` every following
   step until the plant event, never moving (a planter cannot move; release restarts). At
   timescale 0.9 the 216-tick plant is ~60 agent steps. Defuse is the live `use` button (index 11).
6. Teammate facing: the radar shows it, and the snapshot has exact yaw; quantise it in sim and
   live alike if the radar cone is coarser than the sim's feature.

## 2. Stage 5: the live glue

### 2.1 Per-step pipeline (one fleet step, all workers batched)

```
apply previous action (XTest) ─┐
                               ├─ capture frame (per worker thread)      ┐
                               └─ GET /state (per worker thread)         ├─ parallel
perception (batched, GPU): per worker, per detection:                     ┘
    yaw/pitch offset from crosshair, distance, height, in-view, confidence
association + projection (CPU): detections -> enemy slots, world positions
sim observation (Rust core via the bridge): ego/team rows from the game vector,
    enemy rows from perception, the sim's memory rules
brain (option policy, batched): move / engage / target, at decision points
executor (scripted v4 on live): keys, view turn, fire gate -> action dict
```

### 2.2 Timing budget per step

| Component | Measured / budget | Basis |
|---|---|---|
| Capture (MIT-SHM, 448×252) | 2.2 ms p50, 9.7 p90, 24 p99 | *measured* |
| `GET /state` | 5.3 ms p50, 13.8 p90, 23 p99 | *measured*; runs in parallel with capture |
| Perception forward, batch 9–10 | ≤ 10 ms | budget: DINOv2-S at 448×252 in bf16 on a 4090; to measure on the Data thread's model |
| Association + projection | ≤ 1 ms | a few detections per worker |
| Bridge + Rust core `observe_external` | ≤ 2 ms | to measure (Python row fill dominates) |
| Brain forward | ≤ 1 ms | small MLP, batched |
| Executor (scripted v4, nav lookups) | ≤ 3 ms | to measure on the live path (`ScriptedSimTeacherPolicy`) |
| Apply action | < 1 ms | XTest |
| **Total compute** | **≈ 25 ms of 62.5 ms** | leaves room for p99 capture/state tails |

The fleet itself is slower than 16 Hz today: the median step interval was 71.5 ms in eval (*measured*),
and DAgger collection ran at about 114 ms per step (teacher + student + bookkeeping). Both arms of an
`eval_ab` run at the same pace, so this does not bias comparisons, but the glue must not add to it:
perception must run once per step for all workers in one batch, never per worker.

### 2.3 Projection and association

- A detection gives a direction (yaw/pitch offset from the crosshair) and a distance. World
  position = ego eye position + distance × direction(ego view angles + offset). The eye position
  and view angles come from the snapshot read ~9 ms after the capture; during a flick the view may
  have moved since the frame. Use the previous snapshot's angles plus the commanded delta when the
  last action turned more than ~2°, and measure the projection error against ground truth in
  stage 4 (recorded live chunks carry both).
- Height: use the perceived height to pick between standing/crouching eye heights, and snap the
  position to the nav mesh floor below it (the sim's own geometry).
- Association: Hungarian matching of detections to enemy slots on predicted positions (each slot's
  last perceived position, moved by its last velocity), gated at ~150 units. Unmatched detections
  open the lowest free unseen slot. Detections that project within ~40 units of a teammate's radar
  position are dropped (teammate confusions), as are those that land inside solid geometry.
- False positives: a new track becomes "visible" only after 2 of the last 3 steps; an existing
  track stays visible on 1. Missed detections leave the slot to the sim's last-seen memory.

Interface needs from the Sim thread (stage 1): `observe_external` must accept a per-enemy
"visible to ego" mask (and per-teammate spotting, if radar spots are allowed) instead of computing
line of sight from true positions, and must accept enemy rows whose position is an estimate.

### 2.4 Aim: two modes

1. **Brain aims through the world estimate (default).** The executor aims at the chosen target's
   projected position, as scripted v4 does in the sim.
2. **Pixel aim fallback.** If stage 2's angular error is too large for this (more than ~1° at
   engagement ranges, or the projection round trip adds error), the brain still chooses move /
   engage / target, but the executor's view turn and fire gate use the perception model's crosshair
   offset for the chosen target directly: turn = gain × offset (capped per step, the recoil table
   from 2026-12-11 added while firing), fire only when the offset is under the on-target threshold.
   No world round trip; the target is matched by association, so "the chosen slot" stays
   well-defined.

The mode is a flag on the live policy, so `eval_ab` can run both as arms.

### 2.4b Teammate suppression (2026-12-12, main `e56e971`)

Live perception false alarms on teammate-only frames run about 14x the dataset rate (Data thread:
0.13 at score 0.3, 0.09-0.10 at 0.4). Teammate positions are legal (radar / HUD), so the core's
shared detection pipeline (`ingest`, used by the sim's error model and `observe_detections` alike)
drops a detection that sits on a living teammate: its ray passes within max(`perc_mate_deg`,
atan(16 u / r)) of the teammate's body segment (feet + 8 u to eye height + 4 u) and its estimated
distance is within `perc_mate_dist_tol` x r of the teammate's (so an enemy well behind a teammate
survives). Core default off; the glue sets 1.5 deg, tolerance 0.5. The older 2D 40 u check on the
detection's estimated feet stays; it misses teammate false alarms whose distance is off by more
than 40 u (12-30% live distance error = 100-300 u at 1,000 u).

Offline check on real labelled frames (`scripts/dump_perception_geometry.py` with the gate model
`gate_mix_s0`, yardstick Dust2 val, 80,632 frames, 27,268 teammate-only; then
`scripts/eval_teammate_suppression.py`, which calls the core's own `on_teammate`; results
`runs/teammate_filter/yardstick_val.json` on the Mac):

| score threshold | teammate-only false alarms | no-enemy false alarms | enemy-frame hit rate | enemy detections dropped |
|---|---|---|---|---|
| 0.3 | 0.0126 -> 0.0079 | 0.0172 -> 0.0156 | 0.665 -> 0.665 | 0 of 929 |
| 0.4 | 0.0056 -> 0.0029 | 0.0075 -> 0.0066 | 0.560 -> 0.560 | 0 of 786 |

The angle setting barely matters (1.0-3.0 deg within 0.0005 of each other). The detections it drops
lie a median 0.5 deg from a teammate's labelled aim point with distance ratio 0.85-1.26 (p10-p90).
The teammate-only false alarms it keeps are not on teammates: median 19-20 deg away, only 6-8% within
3 deg (those are 1.5-2.3x the teammate's distance, outside the tolerance). So on these frames the
filter removes about 90% of the false alarms that are on a teammate (37-48% of all teammate-only
false alarms) and drops no enemy detection. Not yet measured live: the saved live chunks predate the
`gt_players` logging, so the share of live teammate-only false alarms that sit on a teammate is
unknown; the next live session's chunks answer it. In the sim (Sim thread, p0 vs v5 under live-like
errors with teammates reported as enemies at 0.08 per frame) the filter changes nothing measurable
(59.9 / 58.0 on vs 58.3 / 59.3 off); kept on as harmless.

### 2.5 Tests (before any rental)

- Projection round trip on recorded chunks: ground-truth enemy positions → screen offset → world
  position, error under 5 units at 1,000 units.
- Association on synthetic tracks with dropouts, false positives and crossings.
- The full glue on recorded live chunks (stage 4's input): run perception + bridge + brain +
  executor offline and compare actions with the live teacher's labels, on enemy-visible and
  no-enemy steps separately (the lesson of 2026-12-11).
- A timing test with a stub perception model at the real batch shape, on the Mac and on the box.

### 2.6 Live instrumentation (stage 6)

Every step logs perception outputs next to the privileged truth from the same snapshot (eval only,
never fed to the policy): detection recall/precision, angular and distance error, association
swaps, and the brain's option choices. `eval_ab` reports these with the usual damage and win paired
differences.
