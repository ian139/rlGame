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

**Enemy identity and tracking (c).** Perception returns anonymous detections; the sim has fixed
enemy slots. The Rust core does the projection and association, in one code path that the sim's
perception-error model (stage 3) and the live glue both call (see "Shared detection pipeline"):
world position = eye + distance × direction(view + offset), snapped to the floor below; each
detection goes to the enemy slot whose last-seen position is nearest, within 300 u (no motion
model: positions are not extrapolated between sightings); a detection left over takes the slot of
an enemy never seen, else the one seen longest ago; detections within 40 u of a teammate are
dropped as teammate confusions. No confirmation delay: a confident detection counts at once (a
k-of-n rule would delay every first sighting, which decides duels); false positives are handled
by the confidence threshold and trained against in stage 3. (Agreed with the main thread,
`docs/eyes_brain_live_glue.md` 1b.)

**Team knowledge (radar red dots) (a), behind a flag.** Coordinator decision 2026-12-11: CS2's
radar shows enemies a teammate spots; that is radar-level information, so it is legal and comes
from the game (`spotted_by_slots`). In the sim it is the existing legal-mode team spotting, made
switchable; the brain trains with it dropped out at random (per episode) so it works with and
without, and v1 is evaluated both ways.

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
| 8 | bomb position known | (a) for Ts (radar); **(d) for CTs in v1** | nothing perceives the bomb from pixels yet (coordinator, 2026-12-11); a bomb detector can come later |
| 9 | bomb dropped (when known) | as 8 | |
| 10-13 | bomb position relative to the view, distance | as 8 | CTs go to the planted site's centre and look for it |

## Perception output (what the Data thread delivers, per frame)

Up to 5 enemy detections per frame (enemies only; teammates and bodies are false positives).

Essential:

| field | unit | target precision (1σ) | used for |
|---|---|---|---|
| yaw offset of the aim point from the crosshair | degrees, signed | target ≤ 0.5° within 1,000 u (≤ 1° beyond); a target, not a pass line: the label noise floor is about 0.07° p50 / 0.6° p90, and stage 3 uses the measured error | executor aim and fire gate (fires within 1.5°; a head at 600 u is about 0.7° wide, a chest about 3°), features 13 and 19 |
| pitch offset of the aim point | degrees, signed | ≤ 0.5° | as above |
| distance to the enemy | units | ±10% (±20% still usable; a size cue, so expect more beyond ~1,500 u; reported per distance band) | projection to a world position: memory (4-7), nav goal, association |
| confidence | 0-1 | calibrated | detection threshold, chosen on held-out frames |

Inputs the perception model needs besides the frame: the zoom level (`is_scoped` /
`zoom_level`, game vector): offsets in degrees depend on the field of view, which narrows when
scoped. The sim's agents carry rifles that do not scope, so for them the field of view is fixed.

Nice to have (the core can do without them; add only if they fit the budget): height of the aim
point relative to the eye (else derived from pitch, distance and the floor below), which body
part the aim point is (head / chest / pelvis), the enemy's facing, radar red dots and the bomb
from pixels (both come from the game vector in v1).

"Aim point" = the point the executor shoots at: the first of head (feet + 61 − 17·duck u), chest
(+46 − 12·duck) and knees (+16) in clear sight, then points 8-12 u to either side of them at a
wall edge (the sim's `visible_point`). Labels use the core's own implementation, so eyes and brain
share one rule: `SimCore.visible_points(eyes [N,3], feet [N,3], duck [N], out [N,3])` gives the
aim point or NaN (tested against the executor's aim points, `tests/test_sim_interface.py`). An
enemy is "in view" when its aim point is inside the rendered field of view (±53.13° yaw, ±36.87°
pitch unscoped) with a clear line.

Timing: the main thread's budget is **≤ 15 ms for one batched forward pass over all workers**
(9-10 frames at 448×252), inside a 62.5 ms step that already runs at 71.5 ms median in eval. The
estimate for frame t must be ready before the action of step t; a measured one-step delay is
tolerable because stage 3 trains with it. If aim-grade precision does not fit 10 ms, the pixel-aim
fallback carries the precision (the pixel model's offset drives the executor's turn and fire gate
directly; the brain still decides), so precision and speed are traded in the review between the
Data and main threads, not assumed here.

Accuracy report (stage 2) on held-out live frames against the live teacher's ground truth (needs
per-player truth logged in the live chunks: aim-point offsets, distance, height, team, alive,
clear sight; the Data thread asked the main thread for it): per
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

1. Enemy knowledge from own perception, plus team spotting behind a flag with per-episode random
   dropout.
2. Enemy facing (block features 11-12) zeroed; a CT's bomb position (bomb 8-13) never known.
3. Sound off (sound block and enemy features 16-19 zeroed).
4. Perception-error model: from the true state, generate this step's detections as the eyes
   would (miss probability by distance and how much of the body shows; Gaussian yaw/pitch noise
   on the aim point; relative distance noise; false positives at a random direction and distance;
   a one-step delay) and feed them through the shared detection pipeline. Placeholder magnitudes
   first, then the Data thread's measured ones.
5. The round timer quantised to whole seconds.

The brain (o3 recipe, later the bomb recipe) is retrained with 1-5 and compared with perfect
observation: the drop is the stage-3 result, with the sound ablation alongside. Items 1-3 and 5
are a new observation schema (7), so the fingerprint refuses older checkpoints.

## Shared detection pipeline (the `observe_external` interface)

Proposal for the main thread (agree via Handoffs): a new core call, used by both the sim's error
model and the live glue,

    observe_detections(players, meta, detections, spotted, bomb, obs)

- `players` `[B, P, PLAYER_FEATS]`: the game vector for the ego and teammates (as
  `observe_external` reads today); enemy rows carry only team, alive (kill feed) and weapon.
- `meta` `[B, 3]`: episode step, step limit, new-episode flag (as today).
- `detections` `[B, 5, 5]`: per frame up to 5 rows of (yaw offset °, pitch offset °, distance u,
  height of the aim point relative to the eye u (NaN if not estimated), confidence), NaN rows for
  none; confidence below the threshold is ignored.
- The ego row's `pitch`/`yaw` must be the angles the frame was rendered with (the glue passes the
  previous snapshot's angles plus the commanded turn during flicks, since the game vector is read
  about 9 ms after the frame); projection uses them.
- `spotted` `[B, P]` uint32: per enemy slot the radar's spotted-by bit mask (0 when the flag is off).
- `bomb` `[B, 8]`: state code, carrier slot, position x, y, z, site, seconds since the plant, and
  whether the bomb shows on this player's radar.
- `obs` `[B, P, obs_dim]` out.

The core projects and associates the detections (rules above), sets each enemy slot's "seen by
the ego this step" from the confirmed tracks instead of its own line-of-sight test, fills the aim
hint from the detection's offsets (not from a re-projected position), updates the last-seen
memory, and writes the observation. The live glue then needs no association code of its own,
and stage 4 can replay recorded frames through exactly what the brain trained on.

## Live glue (stage 5, main thread) needs from the sim side

- `observe_detections` as above (the sim thread builds it with stage 3).
- Two game-vector fields the plugin does not send yet (main thread adds them in stage 5): the
  dropped bomb's position (`bomb_pos` is set only after the plant) and own plant/defuse progress.
  Clip size comes from a static table on the glue side.
- The live bridge maps a planting `use` from the executor to selecting the C4 (weapon class 42,
  key 5) once and then holding fire without moving until the plant event (about 60 agent steps
  at timescale 0.9); defusing is `use` as in the game (checked live 2026-12-11: plant
  216 ticks, release restarts, a planter cannot move).
