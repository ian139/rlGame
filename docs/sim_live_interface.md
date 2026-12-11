# Sim agent ↔ live game interface (eyes + brain)

The sim-trained agent ("brain") reads the sim's observation (schema 6: schema 5 plus the bomb
block) and drives the scripted executor. Live, every feature of that observation must come from
somewhere a human player could get it. This file says where each one comes from, what the pixel
perception model ("eyes", Data thread) has to deliver, and what the sim changes so the brain is
trained on exactly what it will get live.

Sources:
- **(a) game vector**: read from the game like a radar or HUD (user decision, 2026-12-11): own
  map position, view angles and movement state, health, armour, ammo, weapon, round and bomb
  timers, teammates on the radar, alive counts.
- **(b) perceived**: estimated from the screen by the perception model each step.
- **(c) memory**: computed by the sim's own rules from (a) and (b) over time (last seen,
  last-seen age, track association, derived quantities). Live, the bridge runs the same Rust code
  (`observe_external`), so the rules cannot drift between sim and live.
- **(d) dropped**: zeroed, and the brain is retrained without it.

The observation layout itself is defined in `rust/cs2sim_core/src/env.rs` (`write_obs`,
`OBS_SELF`, `OBS_OTHER`, `OBS_SOUND`, `OBS_BOMB`). The table below follows it.

## Own features (`OBS_SELF` = 24; live-compatible mode, nav and aim hints on)

| idx | meaning | source | notes |
|---|---|---|---|
| 0 | present (1) | (a) | constant |
| 1 | health / 100 | (a) HUD | |
| 2 | armour / 100 | (a) HUD | |
| 3 | helmet | (a) HUD | |
| 4 | is CT | (a) | |
| 5-7 | map position x/4096, y/4096, z/512 | (a) radar | user decision: position comes from the game |
| 8-10 | velocity in the view frame (forward, left, up) / 250 | (c) from (a) | finite difference of the game position; the live snapshot also carries velocity, which is equivalent |
| 11-12 | sin, cos of own yaw | (a) | the client's own view |
| 13 | own pitch / 90 | (a) | |
| 14 | on ground | (a) | |
| 15 | duck amount | (a) | |
| 16 | clip / clip size | (a) HUD | |
| 17 | reloading | (a) HUD | |
| 18, 20 | sin, cos of the walk point's bearing (nav hint) | (c) | the sim's legal goal + nav route from own position and the memory below |
| 19 | pitch error to the nearest enemy in own view (aim hint) | (b) via (c) | the perceived pitch offset of that enemy's aim point, compressed as in the sim |
| 21 | look point's bearing / 180 (nav hint) | (c) | as 18/20 |
| 22 | round time used (step / limit) | (a) HUD round timer | the HUD shows whole seconds; quantise to 1 s live and in the sim (see changes) |
| 23 | weapon max speed / 250 | (a) | from the weapon in hand |

## Other-player blocks (`OBS_OTHER` = 20 per other slot)

Teammates are on the radar, so their whole block is (a) (position, facing, health, alive).
For **enemies**:

| idx | meaning | source | notes |
|---|---|---|---|
| 0 | slot present | (a) | the HUD's player counts |
| 1 | is enemy | (a) | |
| 2 | alive | (a) | kill feed / HUD alive counts; which slot died: (c) by the association below |
| 3 | in own view (aim hint) | (b) | a detection this step |
| 4-6 | position relative to the view (forward, left, up) / 2048, /512 | (b) when in view, else (c) last seen | from the perceived direction, distance and height plus own position and view |
| 7 | distance / 4096 | (b) / (c) | |
| 8-9 | sin, cos of bearing | (b) / (c) | |
| 10 | pitch to the enemy / 90 | (b) / (c) | |
| 11-12 | enemy's facing relative to ours | **(d)** | not reliably perceivable from pixels; zero for enemies (teammates keep it) |
| 13 | yaw error to the enemy's aim point (aim hint) | (b) | compressed sign·min(1, sqrt(\|e\|/16°)) |
| 14 | seconds since last seen / 10 | (c) | |
| 15 | never seen | (c) | |
| 16-17 | last heard position (forward, left) / 2048 | **sound, see below** | |
| 18 | seconds since last heard / 10 | **sound** | |
| 19 | never heard | **sound** | |

**Enemy identity (c).** Perception returns anonymous detections; the sim has fixed enemy slots.
The bridge assigns each detection to the enemy slot whose last-seen position is nearest (no
motion model: positions are not extrapolated between sightings), within 300 u; a detection left
over takes the slot of an enemy never seen, else the one seen longest ago. The
same rule runs in the sim under the perception-error model (stage 3), so the brain learns with
the swaps it will see live.

**Team knowledge.** In the sim's legal mode an enemy counts as known while any teammate spots it.
Live, a teammate's sighting reaches a human only through the radar's red dots, which is enemy
information from the game rather than from our pixels. Proposal for v1: **enemy knowledge comes
from the ego's own perception only** (team spotting dropped), which matches the user's rule that
enemies are perceived from pixels. Reading the radar's red dots from pixels can come later as a
second perception output.

## Sound (`OBS_SOUND` = 48: footsteps and gunfire, 8 bearing sectors × 3 range bands each)

Decision: **retrain the brain without sound for v1** (the sound block and features 16-19 of the
enemy blocks zeroed in training and live), and measure what it costs.

Why: the alternative is audio capture on the fleet (new capture path, CS2's HRTF mixing, a new
audio model to train, and the human dataset has no audio to train it on), which puts a second
perception project on the critical path. Retraining without sound costs one Mac run (about 3-4 h
per seed); the o3 ablation (o3 with and without sound, same seeds) says whether sound matters
enough to fund audio later. Sound carries search information (where an unseen enemy is), so the
expected cost shows up in the search sets rather than in duels.

## Bomb block (`OBS_BOMB` = 14, schema 6)

| idx | meaning | source | notes |
|---|---|---|---|
| 0 | carries the bomb | (a) | |
| 1 | has a defuse kit | (a) | |
| 2 | bomb planted | (a) HUD | |
| 3-4 | planted at A / B | (a) HUD | |
| 5 | whole seconds since the plant / 40 | (c) from (a) | the HUD shows the plant, not a countdown; counted from the plant event |
| 6 | round time left, whole seconds / 115 | (a) HUD | |
| 7 | own plant / defuse progress | (a) HUD bar | |
| 8 | bomb position known | (a) for Ts (radar); **(d) for CTs in v1** | a CT sees the bomb only by sight; a bomb detector can come later |
| 9 | bomb dropped (when known) | as 8 | |
| 10-13 | bomb position relative to the view, distance | as 8 | CTs go to the planted site's centre and look for it |

## Perception output (what the Data thread delivers, per frame)

A list of up to 5 enemy detections (enemies only; teammates and bodies are false positives),
each with:

| field | unit | needed precision (1σ) | used for |
|---|---|---|---|
| yaw offset of the aim point from the crosshair | degrees, signed | **≤ 0.5°** within 1,000 u (≤ 1° beyond) | executor aim and fire gate (fires within 1.5°; a head at 600 u is about 0.7° wide, a chest about 3°), features 13 and 19 |
| pitch offset of the aim point | degrees, signed | ≤ 0.5° | as above |
| distance to the enemy | units | ±10% | position memory (4-7), nav goal |
| height of the aim point relative to own eye | units | ±16 u | position memory, aim height |
| confidence | 0-1 | calibrated | detection threshold, chosen on held-out frames |

"Aim point" = the point the executor shoots at: the first of head, chest, pelvis in clear sight
(the sim's `visible_point`). An enemy is "in view" when that point is inside the rendered field
of view (±53.13° yaw, ±36.87° pitch) with a clear line; partly hidden enemies count when any of
the three points shows.

Timing: the estimate for frame t must be ready before the action of step t is sent (the step is
62.5 ms; budget about 20 ms for perception on the fleet GPU). A one-step delay is tolerable if
it is measured, because stage 3 trains with it.

Accuracy report (stage 2) on held-out live frames against the live teacher's ground truth: per
distance band, yaw/pitch error (median and 90th percentile), distance error, miss rate, false
positives per frame on no-enemy frames and on frames with only teammates. These numbers are the
error model of stage 3.

## The executor live

The scripted executor aims from the players buffer (true enemy positions and the sim's line of
sight). Live, its targets and aim points come from the same perceived detections, through the
same per-slot rows `observe_external` reads, so the executor and the brain see one picture.
Fallback if aim precision is the limit: the pixel model makes the final aim correction and the
brain and executor decide everything else (stage 5).

## What changes in the sim (stage 3)

1. Enemy knowledge from own sight only (a sim param; team spotting off for enemies).
2. Enemy facing (block features 11-12) zeroed; CT bomb position (bomb 8-13) never known.
3. Sound off (sound block and enemy features 16-19 zeroed).
4. Perception-error model on enemy detections, per step: miss probability (by distance and how
   much of the body shows), Gaussian yaw/pitch noise on the aim point, relative distance noise,
   height noise, false positives (a phantom detection at a random direction and distance), and a
   one-step delay; detections go through the identity association above. Placeholder magnitudes
   first, then the Data thread's measured ones.
5. The round timer quantised to whole seconds.

The brain (o3 recipe, later the bomb recipe) is retrained with 1-5 and compared with perfect
observation: the drop is the stage-3 result. Items 1-3 and 5 are a new observation schema (7),
so the fingerprint refuses older checkpoints.

## Live glue (stage 5, main thread) needs from the sim side

- `observe_external` takes the enemy rows from perception (position from detection + own
  position and view; a per-slot "perceived this step" flag that replaces the sim's line-of-sight
  spotting) and the bomb state from the game vector. Today it reads true enemy rows and computes
  line of sight itself; the sim thread adds the perceived mode.
- The live bridge maps a planting `use` from the executor to selecting the C4 (weapon class 42,
  key 5) and holding fire; defusing is `use` as in the game (checked live 2026-12-11: plant
  216 ticks, release restarts, a planter cannot move).
