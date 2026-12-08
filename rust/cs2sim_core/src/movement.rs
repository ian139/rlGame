//! Per-player, per-tick movement on the collision world: a flat port of the Source SDK 2013
//! `CGameMovement::FullWalkMove` pipeline with CS2 constants.
//!
//! Conventions: f32 world units (Source units), seconds, z up, yaw in degrees
//! counter-clockwise from +X. `MoveState::pos` is the feet origin: the bottom centre of the
//! axis-aligned player hull. A resting player sits `DIST_EPSILON` above the floor.
//!
//! Constant tags: SDK = Source SDK 2013 gamemovement.cpp, CVAR = CS2 cvar default,
//! EXTRACT = data/cs2_extract/REPORT.md (section C3 "Ground movement" is read from the CS2
//! binary; items it marks INFERRED are CS:GO rules), GUESS = to be fitted to traces.
//!
//! Tick order (SDK `FullWalkMove`): duck update, StartGravity half step when airborne, jump
//! check, ground friction, velocity clamp, max speed (CheckParameters), WalkMove or AirMove,
//! CategorizePosition, velocity clamp, FinishGravity half step, `vz = 0` on ground.
//!
//! Ground speed and acceleration follow REPORT C3 (CS2 Accelerate at 0x158a450). With
//! weapon speed W, `r = min(1, W / 250)` and `basis = max(250, wishspeed)`, the
//! acceleration is `sv_accelerate * k` u/s^2 with k = r * basis running (215 for the AK),
//! 0.52 * basis shift-walking (130) and 0.34 * basis ducking (85).
//!
//! Not modelled: player-player collision, ladders, water, base velocity, per-material
//! surface friction, sub-tick input timing, the bunny-hop speed clamp, stamina, the
//! attack move-speed factor, and the duck-speed fatigue from repeated ducking (duck speed
//! is taken at its rest value 8.0, sv_timebetweenducks is ignored).
//!
//! World queries per tick (trace_box plus box_overlaps), worst case:
//! - grounded: 1 (un-duck) + 1 (forward) + 10 (StepMove: 4 + up + 4 + down) + 4 (StayOnGround:
//!   up + ground trace of up to 3) + 7 (ground trace of up to 3 + 4 quadrants) = 23;
//! - airborne: 1 + 4 + 7 = 12;
//! - player found inside solid: 18 unstick probes + a second ground trace of up to 3 on top.

use crate::math::{v3, V3};
use crate::world::{Trace, World, BLOCK_PLAYER, DIST_EPSILON};

/// Movement constants. Speeds in u/s, accelerations in u/s^2, times in s.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MoveParams {
    /// Downward acceleration, u/s^2.
    pub gravity: f32,
    /// Ground friction coefficient, 1/s.
    pub friction: f32,
    /// Friction treats speeds below this as this speed (linear stop), u/s.
    pub stop_speed: f32,
    /// Ground acceleration coefficient, 1/s.
    pub accelerate: f32,
    /// true: running acceleration is scaled by `min(1, cmd.max_speed / accel_speed_floor)`
    /// (walking and ducking are not). false: no weapon scaling.
    pub accel_use_weapon_speed: bool,
    /// Reference run speed, u/s: the ground acceleration basis is
    /// `max(accel_speed_floor, wishspeed)`.
    pub accel_speed_floor: f32,
    /// Air acceleration coefficient, 1/s.
    pub air_accelerate: f32,
    /// Cap on the wish speed used for the air "add speed" test, u/s.
    pub air_max_wishspeed: f32,
    /// Upper bound on any wish speed, u/s.
    pub max_speed: f32,
    /// Per-axis velocity clamp, u/s.
    pub max_velocity: f32,
    /// Highest step the player walks up or sticks down to, u.
    pub step_size: f32,
    /// Minimum normal z of a surface the player can stand on.
    pub walkable_normal: f32,
    /// Vertical speed set by a jump, u/s.
    pub jump_impulse: f32,
    /// Ticks of gravity taken off `jump_impulse` before the jump tick moves the player.
    /// 0.5: the jump tick moves at `impulse - g dt / 2`, apex 57.0 u (= impulse^2 / 2g).
    /// 1.0: SDK order (StartGravity and FinishGravity both run before the move), the jump
    /// tick moves at `impulse - g dt`, apex 54.65 u (the CS:GO 64 tick figure).
    pub jump_gravity_ticks: f32,
    /// Moving up faster than this is always airborne, u/s.
    pub non_jump_velocity: f32,
    /// Depth of the ground probe below the feet, u.
    pub ground_probe: f32,
    /// Surface friction while airborne and rising no faster than `non_jump_velocity`;
    /// scales air acceleration. This is what stops players climbing steep slopes.
    pub air_rising_friction: f32,
    /// Half width of the hull in x and y, u.
    pub hull_half_width: f32,
    /// Hull height standing, u.
    pub stand_height: f32,
    /// Hull height fully ducked, u.
    pub duck_height: f32,
    /// Eye height above the feet standing, u.
    pub stand_eye: f32,
    /// Eye height above the feet fully ducked, u.
    pub duck_eye: f32,
    /// Fraction of the hull height change by which the feet rise when ducking in the air
    /// (and drop when un-ducking in the air): 0.5 * (72 - 54) = 9 u at full duck.
    pub air_duck_lift: f32,
    /// Max speed and acceleration factor while `walk` is held; ignored while ducking.
    pub walk_speed_factor: f32,
    /// Max speed factor at full duck, interpolated linearly by `duck_amount`; also the cap
    /// on the acceleration factor while ducking at all.
    pub duck_speed_factor: f32,
    /// Rate at which `duck_amount` rises while duck is held, 1/s.
    pub duck_rate: f32,
    /// Rate at which `duck_amount` falls after duck is released, 1/s.
    pub unduck_rate: f32,
    /// Wish speed factor right after landing; ramps linearly back to 1.
    pub land_speed_factor: f32,
    /// Duration of the landing speed penalty, s.
    pub land_penalty_time: f32,
    /// A touchdown counts as a landing (resets `land_time`) only after at least this long
    /// in the air, s. Stepping off a kerb does not.
    pub land_min_air_time: f32,
    /// Linear recovery rate of `vel_modifier` toward 1 while on the ground, 1/s.
    pub vel_modifier_recovery: f32,
}

impl Default for MoveParams {
    fn default() -> MoveParams {
        MoveParams {
            gravity: 800.0,                // CVAR sv_gravity
            friction: 5.2,                 // CVAR sv_friction
            stop_speed: 80.0,              // CVAR sv_stopspeed
            accelerate: 5.5,               // CVAR sv_accelerate
            accel_use_weapon_speed: true,  // CVAR sv_accelerate_use_weapon_speed; semantics EXTRACT C3
            accel_speed_floor: 250.0,      // EXTRACT C3 Accelerate: basis = max(250, wishspeed)
            air_accelerate: 12.0,          // CVAR sv_airaccelerate
            air_max_wishspeed: 30.0,       // CVAR sv_air_max_wishspeed
            max_speed: 320.0,              // CVAR sv_maxspeed
            max_velocity: 3500.0,          // CVAR sv_maxvelocity
            step_size: 18.0,               // CVAR sv_stepsize
            walkable_normal: 0.7,          // CVAR sv_walkable_normal / sv_standable_normal
            jump_impulse: 301.993_38,      // CVAR sv_jump_impulse
            jump_gravity_ticks: 0.5,       // GUESS (EXTRACT C3 leaves the jump factor unresolved); fit to a jump trace
            non_jump_velocity: 140.0,      // SDK NON_JUMP_VELOCITY
            ground_probe: 2.0,             // SDK CategorizePosition flOffset
            air_rising_friction: 0.25,     // SDK CategorizePosition m_surfaceFriction
            hull_half_width: 16.0,         // SDK VEC_HULL_MIN/MAX
            stand_height: 72.0,            // SDK VEC_HULL_MAX
            duck_height: 54.0,             // EXTRACT (inferred CS:GO ducked hull)
            stand_eye: 64.0,               // SDK VEC_VIEW; matches live protocol.py
            duck_eye: 46.0,                // EXTRACT (inferred CS:GO ducked eye)
            air_duck_lift: 0.5,            // GUESS (CS:S FinishDuck; gives the survey's 65 u crouch-jump vs 54-57 u jump)
            walk_speed_factor: 0.52,       // EXTRACT C3 (binary)
            duck_speed_factor: 0.34,       // EXTRACT C3 (binary)
            duck_rate: 6.4,                // EXTRACT C3: 0.8 * m_flDuckSpeed, duck speed at its rest value 8.0
            unduck_rate: 8.0,              // EXTRACT C3: max(1.5, m_flDuckSpeed)
            land_speed_factor: 0.8,        // GUESS
            land_penalty_time: 0.3,        // GUESS
            land_min_air_time: 0.1,        // GUESS
            vel_modifier_recovery: 0.4,    // EXTRACT C5 (binary 0x15a7ec0): 0.4 /s, on the ground only
        }
    }
}

/// Movement state of one player.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MoveState {
    /// Feet origin (bottom centre of the hull), world units.
    pub pos: V3,
    /// Velocity, u/s.
    pub vel: V3,
    /// Standing on walkable ground as of the end of the last tick.
    pub on_ground: bool,
    /// 0 standing .. 1 fully ducked.
    pub duck_amount: f32,
    /// Jump button state last tick; a jump needs a fresh press (no pogo).
    pub jump_held: bool,
    /// Tagging slowdown, 0..1 where 1 is none. Set by the caller on a hit. It scales the
    /// max speed and recovers only while on the ground.
    pub vel_modifier: f32,
    /// Seconds since the last landing that followed at least `land_min_air_time` in the
    /// air (large after spawn).
    pub land_time: f32,
    /// Seconds spent airborne since leaving the ground; 0 on the ground.
    pub air_time: f32,
    /// SDK m_surfaceFriction, set at the end of each tick: 1, or
    /// `air_rising_friction` while airborne and rising no faster than `non_jump_velocity`.
    pub surface_friction: f32,
}

impl MoveState {
    /// A standing player at rest at `pos`. Call `settle` next to put it on the floor.
    pub fn spawn(pos: V3) -> MoveState {
        MoveState {
            pos,
            vel: V3::ZERO,
            on_ground: false,
            duck_amount: 0.0,
            jump_held: false,
            vel_modifier: 1.0,
            land_time: 1.0e6,
            air_time: 0.0,
            surface_friction: 1.0,
        }
    }
}

/// One tick of input.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MoveCmd {
    /// -1 (back) .. 1 (forward).
    pub forward: f32,
    /// -1 (left) .. 1 (right).
    pub side: f32,
    pub jump: bool,
    pub duck: bool,
    pub walk: bool,
    /// View yaw in degrees, counter-clockwise from +X.
    pub yaw_deg: f32,
    /// Max speed of the held weapon, u/s (215 for the AK-47).
    pub max_speed: f32,
}

/// Hull (mins, maxs) relative to the feet origin. Height is `stand_height` at duck 0 and
/// `duck_height` at duck 1. The hull always shrinks from the top; `tick` additionally moves
/// the feet origin up when the duck happens in the air.
pub fn hull(p: &MoveParams, duck_amount: f32) -> (V3, V3) {
    let w = p.hull_half_width;
    let h = p.stand_height + (p.duck_height - p.stand_height) * duck_amount.clamp(0.0, 1.0);
    (v3(-w, -w, 0.0), v3(w, w, h))
}

/// Eye height above the feet origin, u: 64 - 18 * duck_amount with the defaults.
pub fn eye_height(p: &MoveParams, duck_amount: f32) -> f32 {
    p.stand_eye + (p.duck_eye - p.stand_eye) * duck_amount.clamp(0.0, 1.0)
}

fn finite(v: V3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

fn num(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

fn trace(world: &World, a: V3, b: V3, mins: V3, maxs: V3) -> Trace {
    world.trace_box(a, b, mins, maxs, BLOCK_PLAYER)
}

/// SDK CheckVelocity: clamp each component to +-max_velocity; non-finite becomes 0.
fn check_velocity(p: &MoveParams, v: &mut V3) {
    let m = p.max_velocity;
    *v = v3(num(v.x).clamp(-m, m), num(v.y).clamp(-m, m), num(v.z).clamp(-m, m));
}

/// SDK ClipVelocity: remove the component of `v` into the plane with unit normal `n`.
fn clip_velocity(v: V3, n: V3, overbounce: f32) -> V3 {
    let mut out = v - n * (v.dot(n) * overbounce);
    let adjust = out.dot(n);
    if adjust < 0.0 {
        out -= n * adjust;
    }
    out
}

/// Walk engages only below `walk_speed_factor * maxspeed` plus this margin, u/s; a running
/// player who presses walk first coasts down on friction.
const WALK_ENGAGE_MARGIN: f32 = 25.0; // EXTRACT C3 CheckParameters
/// Walking acceleration fades to zero over the last this many u/s below the walk speed.
const WALK_TAPER: f32 = 5.0; // EXTRACT C3 Accelerate

/// Ground friction with surface friction 1 (SDK Friction; EXTRACT C3 0x1589fe0). Returns
/// the part of the speed drop that was left over when the player stopped, u/s; the same
/// tick's ground acceleration is reduced by it.
fn friction(p: &MoveParams, vel: &mut V3, dt: f32) -> f32 {
    let speed = vel.len();
    if speed < 0.1 {
        return 0.0;
    }
    let control = speed.max(p.stop_speed);
    let drop = control * p.friction * dt;
    *vel = *vel * ((speed - drop).max(0.0) / speed);
    (drop - speed).max(0.0)
}

/// CS2 ground Accelerate (EXTRACT C3 0x158a450). `weapon_speed` is the weapon max speed,
/// `ducking` is "duck held or not fully stood up", `walk_held` is "walk held and not
/// ducking", `excess` is what `friction` returned this tick. Speeds in u/s.
fn ground_accelerate(p: &MoveParams, vel: &mut V3, wishdir: V3, wishspeed: f32, weapon_speed: f32, ducking: bool, walk_held: bool, excess: f32, dt: f32) {
    let cur = vel.dot(wishdir);
    let addspeed = wishspeed - cur;
    if addspeed <= 0.0 {
        return;
    }
    let basis = wishspeed.max(p.accel_speed_floor);
    let r = if p.accel_use_weapon_speed && p.accel_speed_floor > 0.0 { (weapon_speed / p.accel_speed_floor).min(1.0) } else { 1.0 };
    let mut k = if ducking || walk_held { 1.0 } else { r };
    if ducking {
        k = k.min(p.duck_speed_factor);
    }
    k *= basis;
    let mut accel = p.accelerate;
    if walk_held {
        k *= p.walk_speed_factor;
        let cap = r * basis * p.walk_speed_factor;
        if cur > cap - WALK_TAPER {
            accel *= (1.0 - (cur - (cap - WALK_TAPER)) / WALK_TAPER).clamp(0.0, 1.0);
        }
    }
    let rate = k * accel - excess / dt;
    if rate > 0.0 {
        *vel += wishdir * (rate * dt).min(addspeed);
    }
}

/// SDK AirAccelerate. `add_cap` limits the speed along `wishdir` that may be reached
/// (min(wishspeed, 30)); `basis` is the speed multiplied into the acceleration step.
fn air_accelerate(vel: &mut V3, wishdir: V3, add_cap: f32, accel: f32, basis: f32, dt: f32) {
    let addspeed = add_cap - vel.dot(wishdir);
    if addspeed <= 0.0 {
        return;
    }
    let accelspeed = (accel * dt * basis).min(addspeed);
    *vel += wishdir * accelspeed;
}

/// SDK TryPlayerMove: slide `pos` along `vel * dt`, clipping the velocity against up to 5
/// planes over at most 4 traces.
///
/// A box resting DIST_EPSILON from a wall is blocked at fraction 0 by any motion with a
/// component into the wall, however small: float noise on a clipped velocity, or a fall
/// beside a wall that leans by a hair. When the plane just clipped against blocks again
/// without any progress, the velocity gets 1 u/s along its normal (Quake 3 PM_SlideMove
/// does the same), which frees the next trace.
fn try_player_move(world: &World, mins: V3, maxs: V3, pos: &mut V3, vel: &mut V3, dt: f32, airborne: bool) {
    let primal = *vel;
    let mut original = *vel;
    let mut planes = [V3::ZERO; 5];
    let mut numplanes = 0;
    let mut time_left = dt;
    let mut all_fraction = 0.0;
    for _ in 0..4 {
        if vel.len_sq() == 0.0 {
            break;
        }
        let tr = trace(world, *pos, *pos + *vel * time_left, mins, maxs);
        all_fraction += tr.fraction;
        if tr.fraction > 0.0 {
            *pos = tr.end;
            original = *vel;
            numplanes = 0;
        }
        if !tr.hit {
            break;
        }
        // A hit without a normal is the world's answer to non-finite input.
        if tr.normal.len_sq() == 0.0 || numplanes >= planes.len() {
            *vel = V3::ZERO;
            break;
        }
        if tr.fraction == 0.0 && planes[..numplanes].iter().any(|n| n.dot(tr.normal) > 0.99) {
            *vel += tr.normal;
            continue;
        }
        time_left -= time_left * tr.fraction;
        planes[numplanes] = tr.normal;
        numplanes += 1;

        if numplanes == 1 && airborne {
            // SDK: overbounce 1 on floors, 1 + sv_bounce * (1 - surfaceFriction) = 1 elsewhere.
            *vel = clip_velocity(original, planes[0], 1.0);
            original = *vel;
        } else {
            let mut found = false;
            for i in 0..numplanes {
                *vel = clip_velocity(original, planes[i], 1.0);
                if (0..numplanes).all(|j| j == i || vel.dot(planes[j]) >= 0.0) {
                    found = true;
                    break;
                }
            }
            if !found {
                if numplanes != 2 {
                    *vel = V3::ZERO;
                    break;
                }
                let dir = planes[0].cross(planes[1]).normalized();
                *vel = dir * dir.dot(*vel);
            }
            if vel.dot(primal) <= 0.0 {
                *vel = V3::ZERO;
                break;
            }
        }
    }
    if all_fraction == 0.0 {
        *vel = V3::ZERO;
    }
}

/// SDK StepMove: try the plain slide and the "up a step, slide, back down" path and keep
/// whichever went farther horizontally.
fn step_move(world: &World, p: &MoveParams, mins: V3, maxs: V3, pos: &mut V3, vel: &mut V3, dt: f32) {
    let (start_pos, start_vel) = (*pos, *vel);

    let (mut down_pos, mut down_vel) = (start_pos, start_vel);
    try_player_move(world, mins, maxs, &mut down_pos, &mut down_vel, dt, false);

    let lift = v3(0.0, 0.0, p.step_size + DIST_EPSILON);
    let (mut up_pos, mut up_vel) = (start_pos, start_vel);
    let up = trace(world, up_pos, up_pos + lift, mins, maxs);
    if !up.start_solid {
        up_pos = up.end;
    }
    try_player_move(world, mins, maxs, &mut up_pos, &mut up_vel, dt, false);
    let dn = trace(world, up_pos, up_pos - lift, mins, maxs);
    // No floor under the stepped path, or a floor too steep to stand on: keep the slide.
    if !dn.hit || dn.normal.z < p.walkable_normal {
        *pos = down_pos;
        *vel = down_vel;
        return;
    }
    if !dn.start_solid {
        up_pos = dn.end;
    }
    if (down_pos - start_pos).len2d() > (up_pos - start_pos).len2d() {
        *pos = down_pos;
        *vel = down_vel;
    } else {
        *pos = up_pos;
        *vel = v3(up_vel.x, up_vel.y, down_vel.z);
    }
}

/// Downward hull trace from `a` to `b` for ground detection. Only `end`, `normal`, `hit`
/// and `start_solid` of the result are meaningful; `end` is a free spot for the hull.
///
/// A hull resting DIST_EPSILON from a wall is stopped by that wall on the way down when the
/// wall leans into the path by any amount (real walls in the Dust2 mesh lean by 1e-5).
/// When the plain trace stops on something too steep to stand on, the hull steps
/// DIST_EPSILON off that surface and slides the rest of the way along it. The slide result
/// is used only if it found walkable ground within 4 * DIST_EPSILON horizontally of `a`,
/// so this follows near-vertical walls and never slides down a steep ramp.
fn ground_trace(world: &World, p: &MoveParams, a: V3, b: V3, mins: V3, maxs: V3) -> Trace {
    let tr = trace(world, a, b, mins, maxs);
    if !tr.hit || tr.start_solid || tr.normal.z >= p.walkable_normal || tr.normal.len_sq() == 0.0 {
        return tr;
    }
    let off = tr.end + tr.normal * DIST_EPSILON;
    if trace(world, tr.end, off, mins, maxs).hit {
        return tr;
    }
    let rest = b - tr.end;
    let slide = trace(world, off, off + rest - tr.normal * rest.dot(tr.normal), mins, maxs);
    if slide.hit && !slide.start_solid && slide.normal.z >= p.walkable_normal && (slide.end - a).len2d() <= 4.0 * DIST_EPSILON {
        return slide;
    }
    tr
}

/// SDK StayOnGround: after a ground move, snap down onto walkable ground within one step.
/// The reach is `step_size + 2 * DIST_EPSILON` below the feet: walking off an 18 u step
/// leaves the box bottom exactly 18 u above the lower floor plane, and the trace has to
/// reach that plane with a margin to report it.
fn stay_on_ground(world: &World, p: &MoveParams, mins: V3, maxs: V3, pos: &mut V3) {
    let up = trace(world, *pos, *pos + v3(0.0, 0.0, 2.0), mins, maxs);
    let end = *pos - v3(0.0, 0.0, p.step_size + 2.0 * DIST_EPSILON);
    let tr = ground_trace(world, p, up.end, end, mins, maxs);
    if tr.hit && tr.end != up.end && !tr.start_solid && tr.normal.z >= p.walkable_normal {
        // SDK moves only when the change exceeds half of COORD_RESOLUTION.
        if (pos.z - tr.end.z).abs() > 0.5 * DIST_EPSILON {
            *pos = tr.end;
        }
    }
}

/// SDK WalkMove after the acceleration step.
fn walk_move(world: &World, p: &MoveParams, mins: V3, maxs: V3, s: &mut MoveState, dt: f32) {
    s.vel.z = 0.0;
    if s.vel.len() < 1.0 {
        s.vel = V3::ZERO;
        return;
    }
    let dest = v3(s.pos.x + s.vel.x * dt, s.pos.y + s.vel.y * dt, s.pos.z);
    let tr = trace(world, s.pos, dest, mins, maxs);
    if tr.hit {
        step_move(world, p, mins, maxs, &mut s.pos, &mut s.vel, dt);
    } else {
        s.pos = tr.end;
    }
    stay_on_ground(world, p, mins, maxs, &mut s.pos);
}

/// Move a player that is inside solid straight up by whole units, at most one step size.
/// Returns false, leaving the position alone, when no free spot was found. "Solid" means
/// overlapping a triangle; the world is a surface soup with no notion of an interior.
fn unstick(world: &World, p: &MoveParams, mins: V3, maxs: V3, pos: &mut V3) -> bool {
    let mut k = 1.0;
    while k <= p.step_size {
        let q = *pos + v3(0.0, 0.0, k);
        if !world.box_overlaps(q, mins, maxs, BLOCK_PLAYER) {
            *pos = q;
            return true;
        }
        k += 1.0;
    }
    false
}

/// SDK CategorizePosition: decide `on_ground` and snap onto ground found below.
///
/// The probe reaches `ground_probe` below the feet; sticking to stairs and slopes is
/// `stay_on_ground`'s job, so a walking player is never moved down by more than a step.
/// Also the place where a player inside solid is detected and unstuck.
fn categorize(world: &World, p: &MoveParams, mins: V3, maxs: V3, s: &mut MoveState) {
    s.surface_friction = 1.0;
    if s.vel.z > p.non_jump_velocity {
        s.on_ground = false;
        return;
    }
    let down = v3(0.0, 0.0, p.ground_probe);
    let mut tr = ground_trace(world, p, s.pos, s.pos - down, mins, maxs);
    if tr.start_solid {
        if !unstick(world, p, mins, maxs, &mut s.pos) {
            s.vel = V3::ZERO;
            s.on_ground = true;
            return;
        }
        tr = ground_trace(world, p, s.pos, s.pos - down, mins, maxs);
    }
    if tr.hit && tr.normal.z >= p.walkable_normal {
        s.on_ground = true;
        if !tr.start_solid {
            s.pos = tr.end;
        }
        return;
    }
    s.on_ground = false;
    if !tr.hit {
        if s.vel.z > 0.0 {
            s.surface_friction = p.air_rising_friction;
        }
        return;
    }
    // SDK TryTouchGroundInQuadrants: the hull touched something too steep first; look for
    // walkable ground under each quarter of the hull. No snap: a quarter hull's end
    // position is not known to be free for the whole hull.
    let w = p.hull_half_width;
    for (x0, y0) in [(-w, -w), (0.0, 0.0), (-w, 0.0), (0.0, -w)] {
        let (qmins, qmaxs) = (v3(x0, y0, mins.z), v3(x0 + w, y0 + w, maxs.z));
        let q = trace(world, s.pos, s.pos - down, qmins, qmaxs);
        if q.hit && q.normal.z >= p.walkable_normal {
            s.on_ground = true;
            return;
        }
    }
    if s.vel.z > 0.0 {
        s.surface_friction = p.air_rising_friction;
    }
}

/// Advance one player by `dt` seconds (1/64 in the simulator).
///
/// Finite inputs give finite outputs; non-finite command fields count as 0 and a
/// non-finite velocity is reset to 0. A non-finite position or a non-positive `dt` leaves
/// the state untouched.
pub fn tick(world: &World, p: &MoveParams, s: &mut MoveState, cmd: &MoveCmd, dt: f32) {
    if !finite(s.pos) || !(dt > 0.0) || !dt.is_finite() {
        return;
    }
    if !finite(s.vel) {
        s.vel = V3::ZERO;
    }
    let was_ground = s.on_ground;
    let speed_in = s.vel.len();
    s.land_time += dt;
    s.vel_modifier = num(s.vel_modifier).clamp(0.0, 1.0);
    if s.on_ground {
        s.vel_modifier = (s.vel_modifier + p.vel_modifier_recovery * dt).min(1.0);
    }

    // Duck. The hull shrinks and grows at the top. In the air the feet also rise by `lift`
    // per unit of duck (the legs are pulled up, which is what makes a crouch-jump higher)
    // and drop again on un-duck. Un-ducking waits until the full standing hull is free
    // where it will end up.
    s.duck_amount = num(s.duck_amount).clamp(0.0, 1.0);
    let lift = if s.on_ground { 0.0 } else { p.air_duck_lift * (p.stand_height - p.duck_height) };
    if cmd.duck {
        let next = (s.duck_amount + p.duck_rate * dt).min(1.0);
        s.pos.z += lift * (next - s.duck_amount);
        s.duck_amount = next;
    } else if s.duck_amount > 0.0 {
        let (smins, smaxs) = hull(p, 0.0);
        let stood = v3(s.pos.x, s.pos.y, s.pos.z - lift * s.duck_amount);
        if !world.box_overlaps(stood, smins, smaxs, BLOCK_PLAYER) {
            let next = (s.duck_amount - p.unduck_rate * dt).max(0.0);
            s.pos.z -= lift * (s.duck_amount - next);
            s.duck_amount = next;
        }
    }
    let (mins, maxs) = hull(p, s.duck_amount);

    // StartGravity.
    if !s.on_ground {
        s.vel.z -= p.gravity * 0.5 * dt;
    }

    // CheckJumpButton: edge-triggered, ground only. See `jump_gravity_ticks`.
    if cmd.jump && !s.jump_held && s.on_ground {
        s.on_ground = false;
        s.surface_friction = 1.0;
        s.vel.z = p.jump_impulse - p.gravity * p.jump_gravity_ticks * dt;
    }
    s.jump_held = cmd.jump;

    let mut excess = 0.0;
    if s.on_ground {
        s.vel.z = 0.0;
        excess = friction(p, &mut s.vel, dt);
    }
    check_velocity(p, &mut s.vel);

    // Wish direction. Input is scaled so that diagonals are not faster.
    let (f, r) = (num(cmd.forward).clamp(-1.0, 1.0), num(cmd.side).clamp(-1.0, 1.0));
    let (sy, cy) = num(cmd.yaw_deg).to_radians().sin_cos();
    let wish = v3(cy * f + sy * r, sy * f - cy * r, 0.0);
    let amount = wish.len().min(1.0);
    let wishdir = wish.normalized();

    // Max speed (EXTRACT C3 CheckParameters): tagging counts on the ground only, walk is
    // ignored while ducking and engages only once the player is slow enough, duck scales
    // by `1 - 0.66 * duck_amount`. The landing factor is this file's GUESS.
    let weapon_speed = num(cmd.max_speed).max(0.0);
    let mut maxspeed = weapon_speed;
    if p.land_penalty_time > 0.0 && s.land_time < p.land_penalty_time {
        maxspeed *= p.land_speed_factor + (1.0 - p.land_speed_factor) * (s.land_time / p.land_penalty_time);
    }
    if s.on_ground {
        maxspeed *= s.vel_modifier;
    }
    let ducking = cmd.duck || s.duck_amount > 0.0;
    let walk_held = cmd.walk && !ducking;
    if walk_held && speed_in < p.walk_speed_factor * maxspeed + WALK_ENGAGE_MARGIN {
        maxspeed *= p.walk_speed_factor;
    }
    maxspeed *= 1.0 + (p.duck_speed_factor - 1.0) * s.duck_amount;
    let wishspeed = (amount * maxspeed).min(p.max_speed);

    if s.on_ground {
        ground_accelerate(p, &mut s.vel, wishdir, wishspeed, weapon_speed, ducking, walk_held, excess, dt);
        walk_move(world, p, mins, maxs, s, dt);
    } else {
        // SDK AirAccelerate: the add-speed test uses the capped wish speed, the step size
        // the uncapped one times the surface friction.
        let sf = num(s.surface_friction).clamp(0.0, 1.0);
        air_accelerate(&mut s.vel, wishdir, wishspeed.min(p.air_max_wishspeed), p.air_accelerate, wishspeed * sf, dt);
        try_player_move(world, mins, maxs, &mut s.pos, &mut s.vel, dt, true);
    }

    categorize(world, p, mins, maxs, s);
    check_velocity(p, &mut s.vel);
    // FinishGravity, then the ground zeroes vz.
    if s.on_ground {
        s.vel.z = 0.0;
        if !was_ground && s.air_time >= p.land_min_air_time {
            s.land_time = 0.0;
        }
        s.air_time = 0.0;
    } else {
        s.vel.z -= p.gravity * 0.5 * dt;
        s.air_time += dt;
    }
    check_velocity(p, &mut s.vel);
}

/// Put a freshly spawned player on the floor: lift it out of solid if needed (whole units,
/// up to 128), then drop it up to 128 u onto whatever is below. Zeroes the velocity and
/// sets `on_ground` (false when nothing walkable is within reach).
pub fn settle(world: &World, p: &MoveParams, s: &mut MoveState) {
    s.vel = V3::ZERO;
    s.on_ground = false;
    if !finite(s.pos) {
        return;
    }
    let (mins, maxs) = hull(p, s.duck_amount);
    if world.box_overlaps(s.pos, mins, maxs, BLOCK_PLAYER) {
        for k in 1..=128 {
            let q = s.pos + v3(0.0, 0.0, k as f32);
            if !world.box_overlaps(q, mins, maxs, BLOCK_PLAYER) {
                s.pos = q;
                break;
            }
        }
    }
    let tr = trace(world, s.pos, s.pos - v3(0.0, 0.0, 128.0), mins, maxs);
    if tr.hit && !tr.start_solid {
        s.pos = tr.end;
        s.on_ground = tr.normal.z >= p.walkable_normal;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 64.0;
    const AK: f32 = 215.0;

    /// Triangle soup builder; every solid is a closed shape.
    struct Mesh(Vec<f32>);

    impl Mesh {
        fn tri(&mut self, a: V3, b: V3, c: V3) {
            for v in [a, b, c] {
                self.0.extend_from_slice(&v.to_array());
            }
        }
        fn quad(&mut self, a: V3, b: V3, c: V3, d: V3) {
            self.tri(a, b, c);
            self.tri(a, c, d);
        }
        /// Axis-aligned solid box.
        fn bx(&mut self, lo: V3, hi: V3) {
            let c = |i: usize| v3(if i & 1 == 0 { lo.x } else { hi.x }, if i & 2 == 0 { lo.y } else { hi.y }, if i & 4 == 0 { lo.z } else { hi.z });
            for f in [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]] {
                self.quad(c(f[0]), c(f[1]), c(f[2]), c(f[3]));
            }
        }
        /// Solid ramp rising along +x from z = 0 at `x0` to z = `h` at `x1`, y in +-400.
        fn wedge(&mut self, x0: f32, x1: f32, h: f32) {
            let (y0, y1) = (-400.0, 400.0);
            let (a0, a1) = (v3(x0, y0, 0.0), v3(x0, y1, 0.0));
            let (b0, b1) = (v3(x1, y0, 0.0), v3(x1, y1, 0.0));
            let (t0, t1) = (v3(x1, y0, h), v3(x1, y1, h));
            self.quad(a0, a1, t1, t0);
            self.quad(b0, b1, t1, t0);
            self.quad(a0, a1, b1, b0);
            self.tri(a0, b0, t0);
            self.tri(a1, b1, t1);
        }
        /// Floor slab with its top at z = 0.
        fn floor(&mut self) {
            self.bx(v3(-1024.0, -1024.0, -16.0), v3(3072.0, 1024.0, 0.0));
        }
        fn build(self) -> World {
            let flags = vec![BLOCK_PLAYER; self.0.len() / 9];
            World::new(&self.0, &flags)
        }
    }

    fn flat() -> World {
        let mut m = Mesh(Vec::new());
        m.floor();
        m.build()
    }

    /// Test driver: every tick goes through `step`, which checks the invariants.
    struct Sim {
        w: World,
        p: MoveParams,
        s: MoveState,
        checks: usize,
    }

    impl Sim {
        fn new(w: World, at: V3) -> Sim {
            let p = MoveParams::default();
            let mut s = MoveState::spawn(at);
            settle(&w, &p, &mut s);
            assert!(s.on_ground, "settle did not find the floor at {at:?}");
            Sim { w, p, s, checks: 0 }
        }
        fn step(&mut self, cmd: &MoveCmd) {
            tick(&self.w, &self.p, &mut self.s, cmd, DT);
            let s = &self.s;
            assert!(finite(s.pos) && finite(s.vel) && s.duck_amount.is_finite(), "{s:?}");
            let (mins, maxs) = hull(&self.p, s.duck_amount);
            assert!(!self.w.box_overlaps(s.pos, mins, maxs, BLOCK_PLAYER), "inside geometry: {s:?}");
            self.checks += 1;
        }
        fn run(&mut self, cmd: &MoveCmd, n: usize) {
            for _ in 0..n {
                self.step(cmd);
            }
        }
        fn speed(&self) -> f32 {
            self.s.vel.len2d()
        }
    }

    fn cmd(forward: f32, side: f32, yaw_deg: f32) -> MoveCmd {
        MoveCmd { forward, side, jump: false, duck: false, walk: false, yaw_deg, max_speed: AK }
    }
    const IDLE: MoveCmd = MoveCmd { forward: 0.0, side: 0.0, jump: false, duck: false, walk: false, yaw_deg: 0.0, max_speed: AK };

    /// Scalar reference for one ground tick on a straight line, written out from REPORT C3
    /// with literal cvar values and independent of `MoveParams`: friction (sv_friction 5.2,
    /// sv_stopspeed 80), then an acceleration step of `5.5 * k / 64` toward `target`
    /// (negative accelerates against the motion; 0 means no keys). `k` is the REPORT's
    /// acceleration speed: 215 for the AK running, 130 shift-walking, 85 ducking. Valid
    /// while friction does not stop the player outright (no excess term).
    fn ref_tick(v: f32, target: f32, k: f32) -> f32 {
        let mut v = v;
        if v.abs() >= 0.1 {
            let drop = v.abs().max(80.0) * 5.2 / 64.0;
            v = v.signum() * (v.abs() - drop).max(0.0);
        }
        if target != 0.0 {
            let dir = target.signum();
            let add = target.abs() - v * dir;
            if add > 0.0 {
                v += dir * (5.5 / 64.0 * k).min(add);
            }
        }
        if v.abs() < 1.0 {
            0.0
        } else {
            v
        }
    }

    /// Ticks for `ref_tick` to take a player from rest to 95% of `target`.
    fn ref_ticks_to_95(target: f32, k: f32) -> usize {
        let (mut v, mut n) = (0.0f32, 0);
        while v < 0.95 * target {
            v = ref_tick(v, target, k);
            n += 1;
            assert!(n < 1000);
        }
        n
    }

    #[test]
    fn t01_accelerates_from_rest_like_the_recurrence() {
        let mut sim = Sim::new(flat(), v3(0.0, 0.0, 8.0));
        // REPORT C3: the AK accelerates at 5.5 * 215 u/s^2, 18.48 u/s per tick.
        let n = ref_ticks_to_95(AK, 215.0);
        assert_eq!(n, 28);
        let mut v = 0.0f32;
        for i in 0..n + 20 {
            sim.step(&cmd(1.0, 0.0, 30.0));
            v = ref_tick(v, AK, 215.0);
            assert!((sim.speed() - v).abs() < 1e-3, "tick {i}: sim {} ref {v}", sim.speed());
            if i == 0 {
                assert!((sim.speed() - 18.4766).abs() < 1e-3, "first tick {}", sim.speed());
            }
            if i + 1 == n {
                assert!(sim.speed() >= 0.95 * AK);
            } else if i + 1 < n {
                assert!(sim.speed() < 0.95 * AK);
            }
            assert!(sim.s.on_ground);
        }
        assert!((sim.speed() - AK).abs() < 1e-3, "plateau {}", sim.speed());
        assert_eq!(sim.checks, n + 20);
    }

    #[test]
    fn t02_release_follows_friction_and_stops() {
        let mut sim = Sim::new(flat(), v3(0.0, 0.0, 8.0));
        let p = sim.p;
        sim.run(&cmd(1.0, 0.0, 0.0), 64);
        let mut v = sim.speed();
        assert!((v - AK).abs() < 1e-3);
        let (mut geometric, mut linear, mut ticks) = (0, 0, 0);
        while sim.speed() > 0.0 {
            let before = v;
            sim.step(&IDLE);
            v = ref_tick(v, 0.0, 0.0);
            assert!((sim.speed() - v).abs() < 1e-3, "sim {} ref {v}", sim.speed());
            if before > p.stop_speed {
                assert!((v / before - 0.91875).abs() < 1e-5);
                geometric += 1;
            } else if v > 0.0 {
                assert!((before - v - 6.5).abs() < 1e-4);
                linear += 1;
            }
            ticks += 1;
            assert!(ticks < 200);
        }
        assert!(geometric >= 10 && linear >= 10, "{geometric} {linear}");
        assert_eq!(sim.s.vel, V3::ZERO);
        let rest = sim.s.pos;
        sim.run(&IDLE, 10);
        assert_eq!(sim.s.pos, rest);
    }

    #[test]
    fn t03_counter_strafe_beats_friction() {
        let threshold = 0.34 * AK;
        let ticks_to = |c: MoveCmd| {
            let mut sim = Sim::new(flat(), v3(0.0, 0.0, 8.0));
            sim.run(&cmd(0.0, 1.0, 0.0), 64);
            assert!((sim.speed() - AK).abs() < 1e-3);
            let mut n = 0;
            while sim.speed() >= threshold {
                sim.step(&c);
                n += 1;
                assert!(n < 100);
            }
            n
        };
        let coast = ticks_to(IDLE);
        let counter = ticks_to(cmd(0.0, -1.0, 0.0));
        // 215 * 0.91875^n drops under 80 at n = 12 and under 73.1 one linear tick later;
        // the opposite key adds 5.5/64 * 215 = 18.48 u/s per tick on top.
        assert_eq!(coast, 13);
        assert_eq!(counter, 5);
        // Same counts from the scalar recurrence.
        let count = |target: f32| {
            let (mut v, mut n) = (AK, 0);
            while v >= threshold {
                v = ref_tick(v, target, 215.0);
                n += 1;
            }
            n
        };
        assert_eq!((count(0.0), count(-AK)), (coast, counter));
    }

    #[test]
    fn t04_diagonal_walk_and_duck_speeds() {
        let plateau = |c: MoveCmd, warm: usize| {
            let mut sim = Sim::new(flat(), v3(0.0, 0.0, 8.0));
            sim.run(&MoveCmd { forward: 0.0, side: 0.0, ..c }, warm);
            let mut top = 0.0f32;
            for _ in 0..128 {
                sim.step(&c);
                top = top.max(sim.speed());
            }
            assert!(sim.s.pos.len2d() > 50.0, "did not move");
            (sim.speed(), top, sim.s.duck_amount)
        };
        let (straight, straight_top, _) = plateau(cmd(1.0, 0.0, 10.0), 0);
        let (diag, diag_top, _) = plateau(cmd(1.0, 1.0, 10.0), 0);
        assert!((straight - AK).abs() < 1e-3 && straight_top <= AK + 1e-3);
        assert!((diag - AK).abs() < 1e-3 && diag_top <= AK + 1e-3, "diagonal {diag} top {diag_top}");

        let (walk, walk_top, _) = plateau(MoveCmd { walk: true, ..cmd(1.0, 0.0, 10.0) }, 0);
        assert!((walk - 0.52 * AK).abs() < 1e-3 && walk_top <= 0.52 * AK + 1e-3, "walk {walk}");

        let (duck, duck_top, amount) = plateau(MoveCmd { duck: true, ..cmd(1.0, 0.0, 10.0) }, 32);
        assert_eq!(amount, 1.0);
        assert!((duck - 0.34 * AK).abs() < 1e-3 && duck_top <= 0.34 * AK + 1e-3, "duck {duck}");

        // Walk is ignored while ducking: walk + duck is exactly the duck speed.
        let (both, both_top, amount) = plateau(MoveCmd { duck: true, walk: true, ..cmd(1.0, 0.0, 10.0) }, 32);
        assert_eq!(amount, 1.0);
        assert!((both - 73.1).abs() < 1e-3 && both_top <= 73.1 + 1e-3, "walk + duck {both}");
    }

    #[test]
    fn t04b_walk_and_duck_ramps() {
        // REPORT C3 acceleration speeds: 130 shift-walking, 85 ducking (AK).
        let ramp = |c: MoveCmd, warm: usize, target: f32, k: f32| {
            let mut sim = Sim::new(flat(), v3(0.0, 0.0, 8.0));
            sim.run(&MoveCmd { forward: 0.0, side: 0.0, ..c }, warm);
            let n = ref_ticks_to_95(target, k);
            let (mut v, mut first) = (0.0f32, 0.0);
            for i in 0..n + 30 {
                sim.step(&c);
                v = ref_tick(v, target, k);
                assert!((sim.speed() - v).abs() < 1e-3, "tick {i}: sim {} ref {v}", sim.speed());
                assert_eq!(sim.speed() >= 0.95 * target, i + 1 >= n, "tick {i}: {}", sim.speed());
                if i == 0 {
                    first = sim.speed();
                }
            }
            assert!((sim.speed() - target).abs() < 1e-3);
            (first, n)
        };
        let (first, n) = ramp(MoveCmd { walk: true, ..cmd(1.0, 0.0, 10.0) }, 0, 111.8, 130.0);
        assert!((first - 11.1719).abs() < 1e-3 && n == 23, "walk: first {first}, n {n}");
        let (first, n) = ramp(MoveCmd { duck: true, ..cmd(1.0, 0.0, 10.0) }, 32, 73.1, 85.0);
        assert!((first - 7.3047).abs() < 1e-3 && n == 79, "duck: first {first}, n {n}");
        let (first, n) = ramp(MoveCmd { duck: true, walk: true, ..cmd(1.0, 0.0, 10.0) }, 32, 73.1, 85.0);
        assert!((first - 7.3047).abs() < 1e-3 && n == 79, "walk + duck: first {first}, n {n}");

        // Pressing walk at full speed: no acceleration and plain friction until the speed
        // is under 0.52 * 215 + 25 = 136.8, then it settles on 111.8 without undershoot.
        let mut sim = Sim::new(flat(), v3(0.0, 0.0, 8.0));
        sim.run(&cmd(1.0, 0.0, 0.0), 64);
        assert!((sim.speed() - AK).abs() < 1e-3);
        let (mut coasting, mut low) = (0, f32::MAX);
        for _ in 0..64 {
            let before = sim.speed();
            sim.step(&MoveCmd { walk: true, ..cmd(1.0, 0.0, 0.0) });
            if before > 136.8 {
                assert!((sim.speed() / before - 0.91875).abs() < 1e-5, "{before} -> {}", sim.speed());
                coasting += 1;
            }
            low = low.min(sim.speed());
        }
        assert_eq!(coasting, 6);
        assert!((low - 111.8).abs() < 1e-3 && (sim.speed() - 111.8).abs() < 1e-3, "low {low}, end {}", sim.speed());

        // The friction left over when a tick stops the player comes off that tick's
        // acceleration: 2 u/s meets a 6.5 u/s drop, so 18.48 - 4.5 = 13.98 u/s is added.
        let mut sim = Sim::new(flat(), v3(0.0, 0.0, 8.0));
        sim.s.vel = v3(2.0, 0.0, 0.0);
        sim.step(&cmd(1.0, 0.0, 0.0));
        assert!((sim.speed() - 13.9766).abs() < 1e-3, "{}", sim.speed());
    }

    #[test]
    fn t04c_tagging_scales_ground_speed_only() {
        // Ground: max speed is scaled (recovery switched off to hold the value).
        let mut sim = Sim::new(flat(), v3(0.0, 0.0, 8.0));
        sim.p.vel_modifier_recovery = 0.0;
        sim.s.vel_modifier = 0.5;
        sim.run(&cmd(1.0, 0.0, 0.0), 128);
        assert!((sim.speed() - 107.5).abs() < 1e-3, "tagged ground speed {}", sim.speed());

        // Air: one falling strafe tick from rest gains min(30, 12 * 215 / 64) = 30 u/s
        // whatever the modifier, and the modifier does not recover in the air.
        let w = flat();
        let p = MoveParams::default();
        let mut gains = Vec::new();
        for vm in [1.0f32, 0.3] {
            let mut s = MoveState::spawn(v3(0.0, 0.0, 200.0));
            s.vel_modifier = vm;
            for _ in 0..20 {
                tick(&w, &p, &mut s, &cmd(0.0, 1.0, 0.0), DT);
                assert!(!s.on_ground);
                gains.push(s.vel.len2d());
            }
            assert_eq!(s.vel_modifier, vm);
        }
        assert_eq!(gains.len(), 40);
        assert!(gains.iter().all(|g| (g - 30.0).abs() < 1e-3), "{gains:?}");
    }

    #[test]
    fn t05_jump_apex_no_pogo_and_rejump() {
        let mut sim = Sim::new(flat(), v3(0.0, 0.0, 8.0));
        let p = sim.p;
        // Analytic apex: the move velocity is J - g dt/2 on the jump tick and drops by
        // g dt per tick; the apex is the sum of the positive displacements.
        let (mut vz, mut apex) = (p.jump_impulse - p.gravity * 0.5 * DT, 0.0f32);
        while vz > 0.0 {
            apex += vz * DT;
            vz -= p.gravity * DT;
        }
        assert!((apex - 57.0).abs() < 0.1, "analytic apex {apex}");

        let z0 = sim.s.pos.z;
        let jump = MoveCmd { jump: true, ..IDLE };
        let (mut top, mut takeoffs, mut landings, mut was) = (0.0f32, 0, 0, true);
        for _ in 0..200 {
            sim.step(&jump);
            top = top.max(sim.s.pos.z - z0);
            takeoffs += (was && !sim.s.on_ground) as usize;
            if !was && sim.s.on_ground {
                landings += 1;
                assert_eq!(sim.s.land_time, 0.0);
            }
            was = sim.s.on_ground;
        }
        assert!((top - apex).abs() < 0.5, "apex {top} vs {apex}");
        // Held for 200 ticks: exactly one jump, and it came back down.
        assert_eq!((takeoffs, landings), (1, 1));
        assert!(sim.s.on_ground && (sim.s.pos.z - z0).abs() < 0.1 && sim.s.air_time == 0.0);

        sim.step(&IDLE);
        assert!(sim.s.on_ground);
        sim.step(&jump);
        assert!(!sim.s.on_ground && sim.s.vel.z > 250.0 && sim.s.air_time > 0.0);

        // SDK order (a full tick of gravity before the first move): apex 54.65 u.
        let mut sim = Sim::new(flat(), v3(0.0, 0.0, 8.0));
        sim.p.jump_gravity_ticks = 1.0;
        let (mut top, mut air) = (0.0f32, 0);
        for _ in 0..100 {
            sim.step(&jump);
            top = top.max(sim.s.pos.z - z0);
            air += !sim.s.on_ground as usize;
        }
        assert!((top - 54.65).abs() < 0.05 && air > 40 && sim.s.on_ground, "SDK-order apex {top}, air ticks {air}");
    }

    #[test]
    fn t06_air_control_is_capped() {
        let mut sim = Sim::new(flat(), v3(0.0, 0.0, 8.0));
        let cap = sim.p.air_max_wishspeed;
        sim.run(&cmd(1.0, 0.0, 0.0), 64);
        sim.step(&MoveCmd { jump: true, ..cmd(1.0, 0.0, 0.0) });
        assert!(!sim.s.on_ground);
        // Holding forward while already faster than the cap along the wish direction.
        let v0 = sim.s.vel;
        let mut air = 0;
        for _ in 0..10 {
            sim.step(&cmd(1.0, 0.0, 0.0));
            assert!(!sim.s.on_ground);
            assert!((sim.speed() - v0.len2d()).abs() < 1e-3, "forward changed speed to {}", sim.speed());
            air += 1;
        }
        // Strafing: the gain per tick is at most what a 30 u/s perpendicular add allows.
        let (mut gained, mut total) = (0, 0.0);
        for i in 0..20 {
            let before = sim.speed();
            sim.step(&cmd(0.0, if i % 2 == 0 { 1.0 } else { -1.0 }, 0.0));
            assert!(!sim.s.on_ground);
            let gain = sim.speed() - before;
            let bound = (before * before + cap * cap).sqrt() - before;
            assert!(gain <= bound + 1e-3, "gain {gain} > {bound}");
            gained += (gain > 0.01) as usize;
            total += gain;
            air += 1;
        }
        assert!(gained >= 1 && total < 20.0 * 2.1, "gained {gained} total {total}");
        assert_eq!(air, 30);
    }

    /// Stairs rising along +x from x = 200: five steps of height `h`, 48 u deep, then a
    /// plateau.
    fn stairs(h: f32) -> World {
        let mut m = Mesh(Vec::new());
        m.floor();
        for i in 0..5 {
            m.bx(v3(200.0 + 48.0 * i as f32, -200.0, 0.0), v3(900.0, 200.0, h * (i + 1) as f32));
        }
        m.build()
    }

    #[test]
    fn t07_stairs_and_ramps() {
        for h in [8.0f32, 18.0] {
            let mut sim = Sim::new(stairs(h), v3(0.0, 0.0, 8.0));
            let z0 = sim.s.pos.z;
            let (mut ups, mut prev_z) = (0, z0);
            for _ in 0..192 {
                sim.step(&cmd(1.0, 0.0, 0.0));
                assert!(sim.s.on_ground, "left the ground going up at {:?}", sim.s.pos);
                let dz = sim.s.pos.z - prev_z;
                if dz > 1.0 {
                    assert!((dz - h).abs() < 0.1, "step of {dz}");
                    assert!(sim.speed() > 0.9 * AK, "speed {} after a step", sim.speed());
                    ups += 1;
                }
                prev_z = sim.s.pos.z;
            }
            assert_eq!(ups, 5);
            assert!((sim.s.pos.z - z0 - 5.0 * h).abs() < 0.1 && sim.s.pos.x > 500.0);
            // Back down: stays on the ground the whole way.
            let (mut downs, mut prev_z) = (0, sim.s.pos.z);
            for _ in 0..192 {
                sim.step(&cmd(1.0, 0.0, 180.0));
                assert!(sim.s.on_ground, "went airborne going down at {:?}", sim.s.pos);
                let dz = sim.s.pos.z - prev_z;
                if dz < -1.0 {
                    assert!((dz + h).abs() < 0.1, "drop of {dz}");
                    downs += 1;
                }
                prev_z = sim.s.pos.z;
            }
            assert_eq!(downs, 5);
            assert!((sim.s.pos.z - z0).abs() < 0.1 && sim.s.pos.x < 180.0);
            assert_eq!(sim.checks, 384);
        }

        // A 20-unit step blocks.
        let mut sim = Sim::new(stairs(20.0), v3(0.0, 0.0, 8.0));
        let z0 = sim.s.pos.z;
        sim.run(&cmd(1.0, 0.0, 0.0), 192);
        assert!(sim.s.pos.x > 183.0 && sim.s.pos.x <= 184.0, "x {}", sim.s.pos.x);
        assert!((sim.s.pos.z - z0).abs() < 0.1 && sim.s.on_ground && sim.speed() < 1e-3);

        // 30 degree ramp: walkable, grounded, full horizontal speed.
        let tan30 = (30.0f32).to_radians().tan();
        let mut m = Mesh(Vec::new());
        m.floor();
        m.wedge(100.0, 700.0, 600.0 * tan30);
        let mut sim = Sim::new(m.build(), v3(0.0, 0.0, 8.0));
        let mut on_ramp = 0;
        for _ in 0..128 {
            sim.step(&cmd(1.0, 0.0, 0.0));
            assert!(sim.s.on_ground, "airborne on the 30 degree ramp at {:?}", sim.s.pos);
            // The leading bottom edge of the hull rides the slope.
            let lead = sim.s.pos.x + 16.0 - 100.0;
            if lead > 1.0 {
                assert!((sim.s.pos.z - lead * tan30).abs() < 0.5, "z {} at lead {lead}", sim.s.pos.z);
                on_ramp += 1;
            }
        }
        assert!(on_ramp > 80 && sim.s.pos.z > 150.0 && sim.speed() > 0.95 * AK, "{:?}", sim.s);

        // 60 degree ramp: not walkable.
        let tan60 = (60.0f32).to_radians().tan();
        let mut m = Mesh(Vec::new());
        m.floor();
        m.wedge(100.0, 300.0, 200.0 * tan60);
        let mut sim = Sim::new(m.build(), v3(0.0, 0.0, 8.0));
        let (mut top, mut far, mut airborne, mut run, mut longest) = (0.0f32, 0.0f32, 0, 0, 0);
        for _ in 0..640 {
            sim.step(&cmd(1.0, 0.0, 0.0));
            top = top.max(sim.s.pos.z);
            far = far.max(sim.s.pos.x);
            airborne += !sim.s.on_ground as usize;
            run = if sim.s.on_ground { 0 } else { run + 1 };
            longest = longest.max(run);
        }
        println!("t07: 60 degree ramp: top z {top:.2}, far x {far:.2}, airborne ticks {airborne}, longest airborne run {longest}");
        assert!(far > 84.0, "never reached the ramp");
        // It bumps a few units up the toe of the ramp, is airborne there (too steep to
        // stand on) and drops back; the ground probe still reaches the floor behind it.
        assert!(top < 12.0 && far < 100.0, "climbed to z {top}, x {far}");
        assert!(airborne > 100);
        // Short hops, not a hover; and on release it is at rest on the ground at once.
        assert!(longest <= 16, "airborne for {longest} ticks in a row");
        sim.run(&IDLE, 8);
        assert!(sim.s.on_ground && sim.s.pos.z < 2.5 && sim.s.vel == V3::ZERO, "{:?}", sim.s);
        sim.run(&IDLE, 120);
        assert!(sim.s.on_ground && sim.s.pos.z < 2.5 && sim.s.vel == V3::ZERO, "{:?}", sim.s);
    }

    #[test]
    fn t08_walls() {
        let wall = || {
            let mut m = Mesh(Vec::new());
            m.floor();
            m.bx(v3(200.0, -1000.0, 0.0), v3(216.0, 1000.0, 200.0));
            m.build()
        };
        // 45 degrees: slides along +y with no velocity into the wall.
        let mut sim = Sim::new(wall(), v3(0.0, 0.0, 8.0));
        let mut sliding = 0;
        for _ in 0..192 {
            let y = sim.s.pos.y;
            sim.step(&cmd(1.0, 0.0, 45.0));
            assert!(sim.s.pos.x <= 184.0);
            if sim.s.pos.x > 183.9 && sim.s.vel.x == 0.0 {
                assert!(sim.s.vel.y > 15.0 && sim.s.pos.y > y);
                sliding += 1;
            }
        }
        assert!(sliding > 50, "sliding ticks {sliding}");
        // Steady state along the wall: friction against the y part of the acceleration.
        // 5.5 / 64 * 215 * sin 45 = 13.065 u/s added per tick against 5.2 / 64 of the speed.
        assert!(sim.s.vel.x.abs() < 1e-4 && (sim.s.vel.y - 13.065 / 0.08125).abs() < 0.5, "{:?}", sim.s.vel);
        assert!(sim.s.on_ground && sim.s.pos.y > 300.0);

        // Head on: stops against it.
        let mut sim = Sim::new(wall(), v3(0.0, 0.0, 8.0));
        sim.run(&cmd(1.0, 0.0, 0.0), 192);
        assert!(sim.s.pos.x > 183.9 && sim.s.pos.x <= 184.0 && sim.s.pos.y.abs() < 1e-3, "{:?}", sim.s.pos);
        assert!(sim.speed() < 1e-3 && sim.s.on_ground);
        assert_eq!(sim.checks, 192);

        // Into an inside corner at an angle: ends up at rest in the corner.
        let mut m = Mesh(Vec::new());
        m.floor();
        m.bx(v3(200.0, -1000.0, 0.0), v3(216.0, 1000.0, 200.0));
        m.bx(v3(-200.0, 150.0, 0.0), v3(216.0, 166.0, 200.0));
        let mut sim = Sim::new(m.build(), v3(0.0, 0.0, 8.0));
        sim.run(&cmd(1.0, 0.0, 30.0), 256);
        assert!(sim.s.pos.x > 183.9 && sim.s.pos.y > 133.9 && sim.speed() < 1e-3, "{:?}", sim.s);
        assert_eq!(sim.checks, 256);
    }

    #[test]
    fn t09_ledge() {
        let mut m = Mesh(Vec::new());
        m.floor();
        m.bx(v3(-600.0, -300.0, 0.0), v3(0.0, 300.0, 100.0));
        let mut sim = Sim::new(m.build(), v3(-300.0, 0.0, 108.0));
        let g_dt = sim.p.gravity * DT;
        assert!((sim.s.pos.z - 100.0).abs() < 0.1);
        let (mut fall_ticks, mut landed, mut prev) = (0, false, sim.s);
        for _ in 0..256 {
            sim.step(&cmd(1.0, 0.0, 0.0));
            let s = sim.s;
            if !prev.on_ground && !s.on_ground {
                // Free fall: vz drops by g dt per tick, z moves with the mid-step velocity.
                assert!((prev.vel.z - s.vel.z - g_dt).abs() < 1e-3);
                assert!((s.pos.z - prev.pos.z - (prev.vel.z - 0.5 * g_dt) * DT).abs() < 1e-3);
                assert!(s.land_time > 1.0 && s.air_time > prev.air_time);
                fall_ticks += 1;
            }
            if !prev.on_ground && s.on_ground {
                assert!(!landed, "landed twice");
                landed = true;
                assert_eq!(s.land_time, 0.0);
                assert!(s.pos.x > 16.0 && s.pos.z < 0.1 && s.vel.z == 0.0);
            }
            prev = s;
        }
        // 100 u at 800 u/s^2 is 0.5 s = 32 ticks.
        assert!(landed && (28..=34).contains(&fall_ticks), "fall ticks {fall_ticks}");
        assert!(sim.s.on_ground && sim.s.land_time > 0.5 && (sim.s.pos.z - DIST_EPSILON).abs() < 0.01);
        // The landing penalty has worn off again.
        assert!((sim.speed() - AK).abs() < 1e-3);
    }

    #[test]
    fn t10_duck_under_low_ceiling() {
        let room = || {
            let mut m = Mesh(Vec::new());
            m.floor();
            m.bx(v3(100.0, -300.0, 60.0), v3(400.0, 300.0, 90.0));
            m.build()
        };
        // Standing: blocked at the edge of the ceiling slab.
        let mut sim = Sim::new(room(), v3(0.0, 0.0, 8.0));
        sim.run(&cmd(1.0, 0.0, 0.0), 128);
        assert!(sim.s.pos.x > 83.9 && sim.s.pos.x <= 84.0 && sim.speed() < 1e-3, "{:?}", sim.s);

        // Ducked: walks in.
        let mut sim = Sim::new(room(), v3(0.0, 0.0, 8.0));
        let duck = MoveCmd { duck: true, ..cmd(1.0, 0.0, 0.0) };
        sim.run(&MoveCmd { forward: 0.0, ..duck }, 16);
        assert_eq!(sim.s.duck_amount, 1.0);
        assert_eq!(hull(&sim.p, 1.0).1.z, 54.0);
        assert_eq!(eye_height(&sim.p, 1.0), 46.0);
        while sim.s.pos.x < 250.0 {
            sim.step(&duck);
            assert!(sim.checks < 1000);
        }
        // Underneath: releasing duck does nothing.
        let mut under = 0;
        for _ in 0..64 {
            sim.step(&IDLE);
            assert_eq!(sim.s.duck_amount, 1.0);
            assert!(sim.s.pos.x > 116.0 && sim.s.pos.x < 384.0);
            under += 1;
        }
        assert_eq!(under, 64);
        // Walk out with duck released: still ducked until clear, standing afterwards.
        let mut ducked_under = 0;
        for _ in 0..400 {
            sim.step(&cmd(1.0, 0.0, 0.0));
            if sim.s.pos.x < 416.0 {
                assert_eq!(sim.s.duck_amount, 1.0);
                ducked_under += 1;
            }
        }
        assert!(ducked_under > 20 && sim.s.pos.x > 500.0);
        assert_eq!(sim.s.duck_amount, 0.0);
        assert_eq!((hull(&sim.p, sim.s.duck_amount).1.z, eye_height(&sim.p, sim.s.duck_amount)), (72.0, 64.0));
    }

    #[test]
    fn t14_duck_timing_and_crouch_jump() {
        // 0.8 * 8 = 6.4 /s down (10 ticks), 8 /s up (8 ticks).
        let mut sim = Sim::new(flat(), v3(0.0, 0.0, 8.0));
        let z0 = sim.s.pos.z;
        let duck = MoveCmd { duck: true, ..IDLE };
        sim.run(&duck, 9);
        assert!(sim.s.duck_amount > 0.89 && sim.s.duck_amount < 1.0, "{}", sim.s.duck_amount);
        sim.step(&duck);
        assert_eq!(sim.s.duck_amount, 1.0);
        sim.run(&IDLE, 7);
        assert_eq!(sim.s.duck_amount, 0.125);
        sim.step(&IDLE);
        // Ducking on the ground leaves the feet where they are.
        assert_eq!((sim.s.duck_amount, sim.s.pos.z), (0.0, z0));

        // In the air the feet come up by 9 u at full duck: 57 + 9 = 66 u of clearance when
        // the duck starts after take-off.
        let (mut feet, mut air) = (0.0f32, 0);
        for t in 0..100 {
            sim.step(&MoveCmd { jump: true, duck: t > 0, ..IDLE });
            feet = feet.max(sim.s.pos.z - z0);
            air += !sim.s.on_ground as usize;
        }
        assert!((feet - 66.0).abs() < 0.2 && air > 40, "crouch-jump feet height {feet}, air ticks {air}");
        assert!(sim.s.on_ground && sim.s.duck_amount == 1.0 && (sim.s.pos.z - z0).abs() < 0.01, "{:?}", sim.s);
        // Releasing duck at the apex puts the feet back down; the jump ends where it began.
        sim.run(&IDLE, 16);
        let (mut apex_z, mut low) = (0.0f32, f32::MAX);
        for t in 0..100 {
            sim.step(&MoveCmd { jump: true, duck: t > 0 && t < 22, ..IDLE });
            if t == 21 {
                apex_z = sim.s.pos.z - z0;
            }
            if t == 30 {
                assert!(sim.s.duck_amount == 0.0 && !sim.s.on_ground);
                assert!(apex_z - (sim.s.pos.z - z0) > 8.0, "feet at {apex_z} then {}", sim.s.pos.z - z0);
            }
            low = low.min(sim.s.pos.z - z0);
        }
        assert!(apex_z > 64.0 && low > -0.01 && sim.s.on_ground && (sim.s.pos.z - z0).abs() < 0.01, "{:?}", sim.s);

        // A box in front of a running player: (height, duck) -> ends standing on it.
        let lands_on = |h: f32, duck: bool| {
            let mut m = Mesh(Vec::new());
            m.floor();
            m.bx(v3(60.0, -200.0, 0.0), v3(2000.0, 200.0, h));
            let mut sim = Sim::new(m.build(), v3(-120.0, 0.0, 8.0));
            let mut jumped = false;
            for _ in 0..200 {
                let go = sim.s.pos.x > -40.0;
                jumped |= go;
                sim.step(&MoveCmd { jump: go, duck: go && duck, ..cmd(1.0, 0.0, 0.0) });
            }
            assert!(jumped && sim.s.on_ground);
            let on_top = (sim.s.pos.z - h).abs() < 0.1 && sim.s.pos.x > 60.0;
            assert!(on_top || (sim.s.pos.z < 0.1 && sim.s.pos.x <= 44.0), "{:?}", sim.s);
            on_top
        };
        assert!(lands_on(50.0, false));
        assert!(!lands_on(62.0, false));
        assert!(lands_on(62.0, true));
        assert!(!lands_on(68.0, true));
    }

    /// Flat or sloping floor (dropping `slope` u per u of +y) and a wall whose face is at
    /// x = 200 + z * tilt: tilt 0 is vertical, a positive tilt leans away from a player
    /// on the -x side, so that moving straight down beside it runs into it.
    fn leaning_wall(tilt: f32, slope: f32) -> World {
        let mut m = Mesh(Vec::new());
        let (y0, y1, z0, z1) = (-1000.0f32, 1000.0f32, -500.0f32, 500.0f32);
        m.quad(v3(-500.0, y0, -y0 * slope), v3(500.0, y0, -y0 * slope), v3(500.0, y1, -y1 * slope), v3(-500.0, y1, -y1 * slope));
        m.quad(v3(200.0 + z0 * tilt, y0, z0), v3(200.0 + z0 * tilt, y1, z0), v3(200.0 + z1 * tilt, y1, z1), v3(200.0 + z1 * tilt, y0, z1));
        m.build()
    }

    #[test]
    fn t15_falls_past_a_leaning_wall() {
        // Run into the wall, jump while pressing into it, let go: the player must come
        // back down to the floor instead of hanging on the wall.
        let mut cases = 0;
        for tilt in [0.0f32, 1e-5, 2.6e-5, 1e-4, 1e-3, 1e-2, -1e-5, -1e-3] {
            let mut sim = Sim::new(leaning_wall(tilt, 0.0), v3(150.0, 0.0, 8.0));
            let z0 = sim.s.pos.z;
            sim.run(&cmd(1.0, 0.0, 20.0), 30);
            sim.run(&MoveCmd { jump: true, ..cmd(1.0, 0.0, 20.0) }, 20);
            assert!(!sim.s.on_ground && sim.s.pos.z > 50.0 && sim.s.pos.x > 183.8, "tilt {tilt}: not on the wall: {:?}", sim.s);
            let mut n = 0;
            while !sim.s.on_ground {
                sim.step(&IDLE);
                n += 1;
                assert!(n <= 40, "tilt {tilt}: still airborne after {n} ticks: {:?}", sim.s);
            }
            assert!((sim.s.pos.z - z0).abs() < 0.01, "tilt {tilt}: resting at z {}", sim.s.pos.z);
            cases += 1;
        }
        assert_eq!(cases, 8);
    }

    #[test]
    fn t16_keeps_the_ground_along_a_leaning_wall() {
        // Walk down a slope while pressed against the wall, then straight along it.
        let mut cases = 0;
        for tilt in [0.0f32, 1e-5, 1e-4, 1e-3, 1e-2, -1e-3] {
            for slope in [0.0f32, 0.2] {
                let mut sim = Sim::new(leaning_wall(tilt, slope), v3(150.0, -800.0, 800.0 * slope + 8.0));
                let mut touching = 0;
                for t in 0..400 {
                    sim.step(&cmd(1.0, 0.0, if t < 200 { 60.0 } else { 90.0 }));
                    assert!(sim.s.on_ground, "tilt {tilt} slope {slope} tick {t}: lost the ground at {:?}", sim.s.pos);
                    assert!(sim.s.land_time > 1.0);
                    touching += (sim.s.pos.x > 183.0) as usize;
                }
                assert!(touching > 300 && sim.s.pos.y > 300.0, "tilt {tilt} slope {slope}: {:?}", sim.s);
                // The uphill edge of the hull (y - 16) rides the floor.
                assert!((sim.s.pos.z + (sim.s.pos.y - 16.0) * slope).abs() < 0.2, "tilt {tilt} slope {slope}: off the floor at {:?}", sim.s.pos);
                assert!((sim.speed() - AK).abs() < 1e-3);
                cases += 1;
            }
        }
        assert_eq!(cases, 12);
    }

    #[test]
    fn t17_drops_higher_than_a_step_are_falls() {
        // (platform height, step size) -> (airborne ticks, biggest grounded-to-grounded
        // drop in one tick, landing recorded).
        let walk_off = |h: f32, step: f32| {
            let mut m = Mesh(Vec::new());
            m.floor();
            m.bx(v3(-600.0, -300.0, 0.0), v3(0.0, 300.0, h));
            let mut sim = Sim::new(m.build(), v3(-100.0, 0.0, h + 8.0));
            sim.p.step_size = step;
            let (mut air, mut snap, mut landed, mut prev) = (0, 0.0f32, false, sim.s);
            for _ in 0..128 {
                sim.step(&cmd(1.0, 0.0, 0.0));
                air += !sim.s.on_ground as usize;
                if prev.on_ground && sim.s.on_ground {
                    snap = snap.max(prev.pos.z - sim.s.pos.z);
                }
                landed |= sim.s.land_time == 0.0;
                prev = sim.s;
            }
            assert!(sim.s.on_ground && sim.s.pos.x > 100.0 && sim.s.pos.z < 0.1, "{:?}", sim.s);
            (air, snap, landed)
        };
        // 18 u: one step down, never airborne.
        let (air, snap, landed) = walk_off(18.0, 18.0);
        assert!(air == 0 && (snap - 18.0).abs() < 0.1 && !landed, "18 u: air {air}, snap {snap}");
        // 19.5 u: a fall of sqrt(2 * 19.5 / 800) s = 14 ticks, and a landing.
        let (air, snap, landed) = walk_off(19.5, 18.0);
        assert!((12..=15).contains(&air) && snap < 0.1 && landed, "19.5 u: air {air}, snap {snap}");
        // 3 u with a 2 u step size: airborne for under 0.1 s, which is not a landing.
        let (air, snap, landed) = walk_off(3.0, 2.0);
        assert!((3..=6).contains(&air) && snap < 0.1 && !landed, "3 u: air {air}, snap {snap}");
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn unit(&mut self) -> f32 {
            (self.next() % 10_000) as f32 / 10_000.0
        }
    }

    /// Scripted random walk: new keys and yaw every 32 ticks, occasional jump and duck.
    fn random_cmd(rng: &mut Lcg, t: usize, c: &mut MoveCmd) {
        if t % 32 == 0 {
            c.forward = (rng.next() % 3) as f32 - 1.0;
            c.side = (rng.next() % 3) as f32 - 1.0;
            if rng.next() % 4 != 0 {
                c.forward = 1.0;
            }
            c.yaw_deg = rng.unit() * 360.0 - 180.0;
            c.duck = rng.next() % 6 == 0;
            c.walk = rng.next() % 8 == 0;
        }
        c.jump = rng.next() % 160 == 0;
    }

    fn bits(s: &MoveState) -> [u32; 13] {
        [
            s.pos.x.to_bits(),
            s.pos.y.to_bits(),
            s.pos.z.to_bits(),
            s.vel.x.to_bits(),
            s.vel.y.to_bits(),
            s.vel.z.to_bits(),
            s.on_ground as u32,
            s.duck_amount.to_bits(),
            s.jump_held as u32,
            s.vel_modifier.to_bits(),
            s.land_time.to_bits(),
            s.air_time.to_bits(),
            s.surface_friction.to_bits(),
        ]
    }

    /// Floor with stairs, a ramp, pillars, a low ceiling and a raised platform.
    fn playground() -> World {
        let mut m = Mesh(Vec::new());
        m.floor();
        for i in 0..5 {
            m.bx(v3(200.0 + 48.0 * i as f32, -200.0, 0.0), v3(600.0, 200.0, 12.0 * (i + 1) as f32));
        }
        m.wedge(-700.0, -300.0, 180.0);
        m.bx(v3(-100.0, 300.0, 0.0), v3(-60.0, 340.0, 200.0));
        m.bx(v3(60.0, -420.0, 0.0), v3(160.0, -380.0, 40.0));
        m.bx(v3(-200.0, -700.0, 58.0), v3(200.0, -500.0, 80.0));
        m.bx(v3(-1024.0, 600.0, 0.0), v3(3072.0, 1024.0, 300.0));
        m.build()
    }

    #[test]
    fn t11_deterministic() {
        let run = || {
            let mut sim = Sim::new(playground(), v3(0.0, 0.0, 8.0));
            sim.s.vel_modifier = 0.5;
            let mut rng = Lcg(2024);
            let mut c = IDLE;
            let (mut out, mut air, mut ducked) = (Vec::new(), 0, 0);
            for t in 0..6000 {
                random_cmd(&mut rng, t, &mut c);
                sim.step(&c);
                out.push(bits(&sim.s));
                air += !sim.s.on_ground as usize;
                ducked += (sim.s.duck_amount > 0.0) as usize;
            }
            assert_eq!(sim.s.vel_modifier, 1.0);
            (out, air, ducked, sim.checks)
        };
        let (a, air, ducked, checks) = run();
        let (b, ..) = run();
        assert_eq!(a.len(), 6000);
        assert_eq!(checks, 6000);
        assert!(air > 100 && ducked > 100, "air {air} ducked {ducked}");
        assert!(a.iter().any(|s| s != &a[0]));
        assert!(a == b, "state sequences differ");
    }

    #[test]
    fn t13_stuck_and_bad_input() {
        // Embedded 5 u in a 10 u block: unstuck upward at the end of the first tick.
        let mut m = Mesh(Vec::new());
        m.floor();
        m.bx(v3(-50.0, -50.0, 0.0), v3(50.0, 50.0, 10.0));
        let w = m.build();
        let p = MoveParams::default();
        let (mins, maxs) = hull(&p, 0.0);
        let mut s = MoveState::spawn(v3(0.0, 0.0, 5.0));
        s.on_ground = true;
        assert!(w.box_overlaps(s.pos, mins, maxs, BLOCK_PLAYER));
        tick(&w, &p, &mut s, &IDLE, DT);
        assert!(!w.box_overlaps(s.pos, mins, maxs, BLOCK_PLAYER) && s.pos.z >= 10.0 && s.pos.z < 12.0, "{s:?}");
        // settle does the same from deep inside.
        let mut s = MoveState::spawn(v3(0.0, 0.0, 1.0));
        settle(&w, &p, &mut s);
        assert!(s.on_ground && s.pos.z >= 10.0 && s.pos.z <= 10.0 + 2.0 * DIST_EPSILON, "{s:?}");

        // 6 u into the face of a tall wall, so lifting cannot free it: stays put at zero
        // velocity. The world lets a box in solid move away from the surface it
        // penetrates least, so walking back out works.
        let mut m = Mesh(Vec::new());
        m.floor();
        m.bx(v3(0.0, -500.0, 0.0), v3(200.0, 500.0, 500.0));
        let w = m.build();
        let start = v3(-10.0, 0.0, DIST_EPSILON);
        let mut s = MoveState::spawn(start);
        s.on_ground = true;
        s.vel = v3(0.0, 0.0, -50.0);
        for _ in 0..10 {
            tick(&w, &p, &mut s, &IDLE, DT);
            assert!(w.box_overlaps(s.pos, mins, maxs, BLOCK_PLAYER));
            assert!(s.pos == start && s.vel == V3::ZERO && s.on_ground, "{s:?}");
        }
        let mut out = 0;
        for _ in 0..64 {
            tick(&w, &p, &mut s, &cmd(1.0, 0.0, 180.0), DT);
            assert!(finite(s.pos) && finite(s.vel) && s.pos.x <= -10.0);
            out += !w.box_overlaps(s.pos, mins, maxs, BLOCK_PLAYER) as usize;
        }
        assert!(out > 30 && s.pos.x < -50.0 && s.on_ground, "out {out}: {s:?}");

        // Non-finite command fields and velocity never reach the state.
        let w = flat();
        let mut s = MoveState::spawn(v3(0.0, 0.0, 8.0));
        settle(&w, &p, &mut s);
        let bad = MoveCmd { forward: f32::NAN, side: f32::INFINITY, yaw_deg: f32::NAN, max_speed: f32::NAN, ..IDLE };
        s.vel = v3(f32::NAN, 1.0, 0.0);
        s.duck_amount = f32::NAN;
        s.vel_modifier = f32::NAN;
        let mut n = 0;
        for _ in 0..20 {
            tick(&w, &p, &mut s, &bad, DT);
            assert!(finite(s.pos) && finite(s.vel) && s.duck_amount.is_finite() && s.vel_modifier.is_finite());
            n += 1;
        }
        assert_eq!(n, 20);
        let before = s;
        tick(&w, &p, &mut s, &IDLE, f32::NAN);
        tick(&w, &p, &mut s, &IDLE, 0.0);
        assert_eq!(s, before);
    }

    /// AWMH: magic "AWMH", u32 version, u32 n_verts, u32 n_tris, n_verts*3 f32, n_tris*3 u32 (LE).
    fn load_awmh(path: &str) -> Option<Vec<f32>> {
        let b = std::fs::read(path).ok()?;
        assert_eq!(&b[0..4], b"AWMH");
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let (nv, nt) = (u(8) as usize, u(12) as usize);
        assert_eq!(b.len(), 16 + nv * 12 + nt * 12, "unexpected AWMH size");
        let mut out = Vec::with_capacity(nt * 9);
        for t in 0..nt * 3 {
            let o = 16 + u(16 + nv * 12 + t * 4) as usize * 12;
            for k in 0..3 {
                out.push(f32::from_le_bytes(b[o + k * 4..o + k * 4 + 4].try_into().unwrap()));
            }
        }
        Some(out)
    }

    /// LSB-first bit reader for `inflate`.
    struct BitReader<'a> {
        src: &'a [u8],
        pos: usize,
        acc: u32,
        cnt: u32,
    }

    impl BitReader<'_> {
        fn bits(&mut self, n: u32) -> u32 {
            while self.cnt < n {
                self.acc |= (self.src[self.pos] as u32) << self.cnt;
                self.pos += 1;
                self.cnt += 8;
            }
            let v = self.acc & ((1u32 << n) - 1);
            self.acc >>= n;
            self.cnt -= n;
            v
        }
    }

    /// Canonical Huffman table: number of codes per length, symbols in code order.
    struct Huff {
        count: [u16; 16],
        symbol: Vec<u16>,
    }

    fn huff(lengths: &[u8]) -> Huff {
        let mut count = [0u16; 16];
        for &l in lengths {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut offs = [0u16; 16];
        for l in 1..15 {
            offs[l + 1] = offs[l] + count[l];
        }
        let mut symbol = vec![0u16; lengths.len()];
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbol[offs[l as usize] as usize] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Huff { count, symbol }
    }

    fn huff_decode(br: &mut BitReader, h: &Huff) -> usize {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= br.bits(1) as i32;
            let count = h.count[len] as i32;
            if code - count < first {
                return h.symbol[(index + code - first) as usize] as usize;
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        panic!("bad Huffman code");
    }

    /// DEFLATE (RFC 1951) decoder, test-only: numpy writes the extracted map mesh as a
    /// compressed .npz and the crate has no zip dependency.
    fn inflate(src: &[u8], size: usize) -> Vec<u8> {
        const LBASE: [usize; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
        const LEXT: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
        const DBASE: [usize; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
        const DEXT: [u32; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
        const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
        let mut br = BitReader { src, pos: 0, acc: 0, cnt: 0 };
        let mut out = Vec::with_capacity(size);
        loop {
            let last = br.bits(1);
            let kind = br.bits(2);
            if kind == 0 {
                br.acc = 0;
                br.cnt = 0;
                let n = u16::from_le_bytes([src[br.pos], src[br.pos + 1]]) as usize;
                out.extend_from_slice(&src[br.pos + 4..br.pos + 4 + n]);
                br.pos += 4 + n;
            } else {
                assert!(kind < 3, "bad DEFLATE block type");
                let (lit, dist) = if kind == 1 {
                    let mut l = [8u8; 288];
                    l[144..256].fill(9);
                    l[256..280].fill(7);
                    (huff(&l), huff(&[5u8; 30]))
                } else {
                    let (hlit, hdist, hclen) = (br.bits(5) as usize + 257, br.bits(5) as usize + 1, br.bits(4) as usize + 4);
                    let mut cl = [0u8; 19];
                    for &o in &ORDER[..hclen] {
                        cl[o] = br.bits(3) as u8;
                    }
                    let clh = huff(&cl);
                    let mut lens: Vec<u8> = Vec::with_capacity(hlit + hdist);
                    while lens.len() < hlit + hdist {
                        let (value, repeat) = match huff_decode(&mut br, &clh) {
                            16 => (*lens.last().unwrap(), 3 + br.bits(2)),
                            17 => (0, 3 + br.bits(3)),
                            18 => (0, 11 + br.bits(7)),
                            sym => (sym as u8, 1),
                        };
                        for _ in 0..repeat {
                            lens.push(value);
                        }
                    }
                    (huff(&lens[..hlit]), huff(&lens[hlit..hlit + hdist]))
                };
                loop {
                    let sym = huff_decode(&mut br, &lit);
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let len = LBASE[sym - 257] + br.bits(LEXT[sym - 257]) as usize;
                        let d = huff_decode(&mut br, &dist);
                        let from = out.len() - (DBASE[d] + br.bits(DEXT[d]) as usize);
                        for k in 0..len {
                            out.push(out[from + k]);
                        }
                    }
                }
            }
            if last == 1 {
                break;
            }
        }
        assert_eq!(out.len(), size);
        out
    }

    /// Raw little-endian data of array `name` in a numpy .npz; `dtype` is checked against
    /// the .npy header (for example "<f4").
    fn npz_array(zip: &[u8], name: &str, dtype: &str) -> Vec<u8> {
        let u16at = |o: usize| u16::from_le_bytes([zip[o], zip[o + 1]]) as usize;
        let u32at = |o: usize| u32::from_le_bytes(zip[o..o + 4].try_into().unwrap()) as usize;
        let end = (0..=zip.len() - 22).rev().find(|&o| u32at(o) == 0x0605_4b50).expect("zip end record");
        let mut o = u32at(end + 16);
        for _ in 0..u16at(end + 10) {
            assert_eq!(u32at(o), 0x0201_4b50, "zip central directory");
            let (method, csize, size, nlen, local) = (u16at(o + 10), u32at(o + 20), u32at(o + 24), u16at(o + 28), u32at(o + 42));
            if &zip[o + 46..o + 46 + nlen] == format!("{name}.npy").as_bytes() {
                let data = local + 30 + u16at(local + 26) + u16at(local + 28);
                let npy = match method {
                    0 => zip[data..data + size].to_vec(),
                    8 => inflate(&zip[data..data + csize], size),
                    m => panic!("zip method {m}"),
                };
                assert!(&npy[..6] == b"\x93NUMPY" && npy[6] == 1, "npy version");
                let body = 10 + u16::from_le_bytes([npy[8], npy[9]]) as usize;
                let header = String::from_utf8_lossy(&npy[10..body]).into_owned();
                assert!(header.contains(&format!("'{dtype}'")) && header.contains("'fortran_order': False"), "{header}");
                return npy[body..].to_vec();
            }
            o += 46 + nlen + u16at(o + 30) + u16at(o + 32);
        }
        panic!("{name} not in npz");
    }

    #[test]
    fn t18_inflate() {
        // "hello hello hello hello\n" from zlib: fixed-Huffman block with a back reference.
        let fixed = [0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x27, 0xb9, 0x00];
        assert_eq!(inflate(&fixed, 24), b"hello hello hello hello\n");
        // Stored block.
        let stored = [0x01, 0x03, 0x00, 0xfc, 0xff, b'a', b'b', b'c'];
        assert_eq!(inflate(&stored, 3), b"abc");
    }

    /// The Dust2 physics mesh extracted from the game (data/cs2_extract), with its
    /// per-triangle flag bits. Panics when the file is missing: these tests are `#[ignore]`
    /// and only run on request, so a silent skip would pass for no reason.
    fn dust2_v2() -> World {
        let path = std::env::var("CS2SIM_DUST2_NPZ").unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/cs2_extract/de_dust2_collision_v2.npz").to_string());
        let zip = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let verts: Vec<f32> = npz_array(&zip, "triangles", "<f4").chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let flags = npz_array(&zip, "flags", "|u1");
        assert_eq!(verts.len(), flags.len() * 9);
        let w = World::new(&verts, &flags);
        assert!(w.num_tris() > 100_000);
        w
    }

    const DUST2_SPAWNS: [(f32, f32, f32); 10] = [
        (1420.0, 1280.0, -4.0),
        (1120.0, 560.0, 14.0),
        (460.0, 2100.0, 102.0),
        (325.0, 1630.0, 22.0),
        (-430.0, 1980.0, -118.0),
        (-450.0, 950.0, -28.0),
        (-1634.0, 2600.0, 12.0),
        (-1896.0, 1375.0, 44.0),
        (-360.0, 1320.0, -116.0),
        (-1559.0, 2054.0, 6.0),
    ];

    #[test]
    #[ignore]
    fn t12_dust2_walks() {
        let w = dust2_v2();
        let (lo, hi) = w.bounds();
        let p = MoveParams::default();
        const TICKS: usize = 10_000;
        const SEEDS: u64 = 3;
        for jumps in [false, true] {
            let (mut ticks, mut overlaps, mut air, mut nanos, mut total_dist) = (0usize, 0usize, 0usize, 0u128, 0.0f64);
            // Ground losses without a jump, split by what followed.
            let (mut losses, mut flips, mut hovers, mut snaps, mut resets) = (0usize, 0usize, 0usize, 0usize, 0usize);
            for (i, &(x, y, z)) in DUST2_SPAWNS.iter().enumerate() {
                for seed in 0..SEEDS {
                    let mut s = MoveState::spawn(v3(x, y, z));
                    settle(&w, &p, &mut s);
                    assert!(s.on_ground, "spawn {i} did not settle on ground: {s:?}");
                    let mut rng = Lcg(1000 + 10 * i as u64 + seed);
                    let mut c = IDLE;
                    // Airborne run: length, where it began, whether a jump began it, and
                    // the position 64 airborne ticks ago.
                    let (mut run, mut run_from, mut run_jumped, mut mark) = (0usize, s.pos, false, s.pos);
                    for t in 0..TICKS {
                        random_cmd(&mut rng, t, &mut c);
                        if !jumps {
                            c.jump = false;
                            c.forward = 1.0;
                        }
                        let before = s;
                        let t0 = std::time::Instant::now();
                        tick(&w, &p, &mut s, &c, DT);
                        nanos += t0.elapsed().as_nanos();
                        assert!(finite(s.pos) && finite(s.vel), "spawn {i} tick {t}: {s:?}");
                        assert!(s.pos.x >= lo.x && s.pos.x <= hi.x && s.pos.y >= lo.y && s.pos.y <= hi.y, "spawn {i} left the map: {s:?}");
                        assert!(s.pos.z >= lo.z && s.pos.z <= hi.z, "spawn {i} tick {t} fell out: {s:?}");
                        let (mins, maxs) = hull(&p, s.duck_amount);
                        overlaps += w.box_overlaps(s.pos, mins, maxs, BLOCK_PLAYER) as usize;
                        total_dist += (s.pos - before.pos).len2d() as f64;
                        ticks += 1;
                        if s.on_ground {
                            if before.on_ground {
                                snaps += (before.pos.z - s.pos.z > p.step_size + 0.2) as usize;
                            } else if !run_jumped {
                                flips += (run <= 3 && (s.pos.z - run_from.z).abs() < 4.0) as usize;
                            }
                            resets += (s.land_time == 0.0 && run <= 3) as usize;
                            run = 0;
                        } else {
                            if before.on_ground {
                                run_from = before.pos;
                                run_jumped = c.jump && !before.jump_held;
                                losses += !run_jumped as usize;
                                mark = s.pos;
                            }
                            run += 1;
                            air += 1;
                            if run % 64 == 0 {
                                if (s.pos - mark).len() < 2.0 {
                                    hovers += 1;
                                    println!("hover: spawn {i} seed {seed} tick {t}: {s:?}");
                                }
                                mark = s.pos;
                            }
                        }
                    }
                }
            }
            let n = DUST2_SPAWNS.len() * SEEDS as usize;
            assert_eq!(ticks, n * TICKS);
            let mean = total_dist / n as f64;
            println!(
                "t12 jumps={jumps}: {ticks} ticks, overlaps {overlaps}, airborne {:.1}%, mean distance {mean:.0} u, {:.0} ns/tick; \
                 ground losses without a jump {losses}, of which back within 3 ticks and 4 u {flips}; hovers {hovers}, drops over a step while grounded {snaps}, landings after 3 ticks or fewer {resets}",
                100.0 * air as f64 / ticks as f64,
                nanos as f64 / ticks as f64
            );
            assert!(mean > 5000.0, "mean distance {mean}");
            assert_eq!(overlaps, 0);
            // No 64 airborne ticks in a row within 2 u, no grounded drop beyond a step, no
            // landing penalty from a blip, and blips are a minority of real ledges.
            assert_eq!((hovers, snaps, resets), (0, 0, 0));
            assert!(losses >= 5, "walks met only {losses} ledges");
            assert!(flips * 4 <= losses, "{flips} of {losses} ground losses were blips");
        }
    }

    #[test]
    #[ignore]
    fn t13b_dust2_wall_hover_points() {
        // Points beside walls on the awpy Dust2 mesh where an idle airborne player used to
        // hang forever: a 0.05 u downward trace there is blocked by the wall at fraction 0.
        let path = "/Users/ian/.awpy/2000951/geometry/de_dust2.mesh";
        let verts = load_awmh(path).unwrap_or_else(|| panic!("{path} not found"));
        let flags = vec![BLOCK_PLAYER; verts.len() / 9];
        let w = World::new(&verts, &flags);
        let p = MoveParams::default();
        let (mins, maxs) = hull(&p, 0.0);
        let mut blocked = 0;
        for at in [v3(1576.0005, 220.2186, -125.66162), v3(-496.00006, 1560.2329, -105.20579), v3(1288.0006, 399.36194, -78.21808)] {
            let tr = w.trace_box(at, at - v3(0.0, 0.0, 0.05), mins, maxs, BLOCK_PLAYER);
            blocked += (tr.hit && tr.fraction == 0.0 && !tr.start_solid && tr.normal.z.abs() < 0.01) as usize;
            let mut s = MoveState::spawn(at);
            let mut n = 0;
            while !s.on_ground {
                tick(&w, &p, &mut s, &IDLE, DT);
                n += 1;
                assert!(n <= 128, "still airborne after {n} ticks: {s:?}");
            }
            // The slide nudge leaves at most 1 u/s of horizontal speed for friction to remove.
            assert!(s.pos.z < at.z - 1.0 && s.vel.len() < 1.5 && !w.box_overlaps(s.pos, mins, maxs, BLOCK_PLAYER), "{s:?}");
            println!("t13b: {at:?} landed after {n} ticks at {:?}", s.pos);
        }
        assert_eq!(blocked, 3);
    }
}
