//! Scripted sim teacher (versions 1-5) as used to drive players in training rollouts: a port
//! of `scripted_action_arrays` and `enemies_in_view` in `src/cs2rl/sim/scripted_teacher.py`.
//!
//! The Python code stays the reference (tests compare the two). It mixes float32 and
//! float64 per expression under NumPy 2 promotion rules; every expression here keeps the
//! precision NumPy uses for it, so the actions match bit for bit. Comments name the
//! Python variable each value stands for.
//!
//! Inputs are rows of the `players` buffer (`[P, PLAYER_FEATS]` of one env, the same f32
//! values Python reads) plus the walk and look points (`BatchEnv::slot_routes`) and aim
//! points (`BatchEnv::slot_aim_points`) for the acting slot.

use crate::env::{
    BTN_BACK, BTN_FIRE, BTN_FORWARD, BTN_LEFT, BTN_RIGHT, NUM_BUTTONS, PF_ACTIVE, PF_ALIVE, PF_DUCK, PF_LOS_MASK, PF_PITCH, PF_POS,
    PF_RELOADING, PF_TEAM, PF_VEL, PF_YAW, PLAYER_FEATS,
};
use crate::math::V3;

// `ScriptedTeacherConfig` (scripted_teacher.py) with `aim_height=61.0`, the only configuration
// the training rollouts use; the Python wrapper refuses any other.
const AIM_GAIN: f64 = 0.85;
const MAX_YAW_STEP: f64 = 12.0;
const MAX_PITCH_STEP: f64 = 6.0;
const FIRE_WITHIN_DEG: f64 = 1.5;
const WALK_TURN_STEP: f32 = 30.0;
const WALK_FACING_DEG: f32 = 45.0;
const AIM_HEIGHT: f32 = 61.0;
const FIRE_MAX_SPEED: f32 = 30.0;
const FIRE_MAX_SPEED_V4: f32 = 73.0;
const COUNTER_STRAFE_MIN_SPEED: f32 = 40.0;
const FIRE_MAX_TURN_DEG: f64 = 8.0;
const FOV_HALF_YAW: f64 = 53.13;
const FOV_HALF_PITCH: f64 = 36.87;
const WALK_DEADBAND_DEG: f32 = 4.0;
/// `walk_full_deg - walk_deadband_deg` (25 - 4), computed in Python before it meets the f32 array.
const WALK_SHARE_SPAN: f32 = 21.0;
const WALK_TURN_CAP: f32 = 45.0;
const WALK_OBSTRUCTED_SPEED: f32 = 100.0;
const WALK_PITCH_CAP: f32 = 15.0;
const FLICK_YAW_STEP: f64 = 45.0;
const FLICK_PITCH_STEP: f64 = 30.0;

/// `MOVE_*` in scripted_teacher.py.
pub const MOVE_SCRIPT: i64 = 0;
pub const MOVE_STOP: i64 = 1;
pub const MOVE_LEFT: i64 = 2;
pub const MOVE_RIGHT: i64 = 3;
pub const MOVE_BACK: i64 = 4;

/// Choices made elsewhere (`options` in scripted_teacher.py); `Opts::default()` is "none".
#[derive(Clone, Copy, Default)]
pub struct Opts {
    pub mv: i64,
    pub hold_fire: bool,
    pub target_rank: i64,
}

/// Non-negative action-space bin centres, ascending, as float64 (`_snap`'s `mags`).
pub struct Bins {
    pub yaw: Vec<f64>,
    pub pitch: Vec<f64>,
}

impl Bins {
    /// From the full centre lists (`ActionSpace.yaw_centers`, `pitch_centers`, float32 ascending).
    pub fn new(yaw: &[f32], pitch: &[f32]) -> Bins {
        let mags = |c: &[f32]| c.iter().map(|&x| x as f64).filter(|&x| x >= 0.0).collect();
        Bins { yaw: mags(yaw), pitch: mags(pitch) }
    }
}

/// One player's action: (delta pitch, delta yaw, buttons).
pub type Action = (f32, f32, [bool; NUM_BUTTONS]);

/// NumPy's float remainder (`%`): the sign of the divisor.
fn pymod64(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) {
            m + b
        } else {
            m
        }
    } else {
        0.0f64.copysign(b)
    }
}

fn pymod32(a: f32, b: f32) -> f32 {
    let m = a % b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) {
            m + b
        } else {
            m
        }
    } else {
        0.0f32.copysign(b)
    }
}

/// `(deg - view + 180) % 360 - 180` in float64.
fn wrap64(deg: f64, view: f64) -> f64 {
    pymod64(deg - view + 180.0, 360.0) - 180.0
}

fn wrap32(deg: f32, view: f32) -> f32 {
    pymod32(deg - view + 180.0, 360.0) - 180.0
}

/// NumPy's float32 `degrees`: times `180f / pi_f32` (57.295776), not Rust's `to_degrees` constant (57.29578).
fn deg32(x: f32) -> f32 {
    x * (180.0f32 / std::f32::consts::PI)
}

fn clip64(x: f64, lo: f64, hi: f64) -> f64 {
    x.max(lo).min(hi)
}

fn clip32(x: f32, lo: f32, hi: f32) -> f32 {
    x.max(lo).min(hi)
}

/// `np.sign`.
fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else if x == 0.0 {
        0.0
    } else {
        x
    }
}

/// `_snap`: `x` moved to a bin centre, the nearest or (`toward_zero`) the nearest not beyond it.
fn snap(x: f64, mags: &[f64], toward_zero: bool) -> f64 {
    let n = mags.len();
    let mag = x.abs().min(mags[n - 1]);
    let hi = mags.partition_point(|&m| m <= mag).clamp(1, n - 1);
    let lo = hi - 1;
    let take_hi = if toward_zero { mags[hi] <= mag } else { mags[hi] - mag < mag - mags[lo] };
    sign(x) * if take_hi { mags[hi] } else { mags[lo] }
}

fn row(players: &[f32], k: usize) -> &[f32] {
    &players[k * PLAYER_FEATS..(k + 1) * PLAYER_FEATS]
}

/// The ego's eye, float64: feet plus `64 - 18 * duck` computed in float32.
fn eye(me: &[f32]) -> [f64; 3] {
    let h = 64.0f32 - 18.0f32 * me[PF_DUCK];
    [me[PF_POS] as f64, me[PF_POS + 1] as f64, me[PF_POS + 2] as f64 + h as f64]
}

/// `_inside_view` for one offset from the eye.
fn inside_view(to: [f64; 3], me: &[f32]) -> bool {
    let yaw = wrap64(to[1].atan2(to[0]).to_degrees(), me[PF_YAW] as f64);
    let pitch = -(to[2].atan2(to[0].hypot(to[1]))).to_degrees() - me[PF_PITCH] as f64;
    yaw.abs() <= FOV_HALF_YAW && pitch.abs() <= FOV_HALF_PITCH
}

fn is_enemy(q: &[f32], me: &[f32]) -> bool {
    q[PF_ALIVE] > 0.0 && q[PF_TEAM] != me[PF_TEAM] && q[PF_ACTIVE] > 0.0
}

/// `enemies_in_view(...).sum()` for the player in `slot`: living enemies it has a clear line to
/// whose chest is inside its field of view.
pub fn in_view_count(players: &[f32], pmax: usize, slot: usize) -> i64 {
    let me = row(players, slot);
    if me[PF_ALIVE] <= 0.0 {
        return 0;
    }
    let los = me[PF_LOS_MASK] as i64;
    let e = eye(me);
    (0..pmax)
        .filter(|&q| {
            let p = row(players, q);
            let chest = [p[PF_POS] as f64 + 0.0, p[PF_POS + 1] as f64 + 0.0, p[PF_POS + 2] as f64 + 46.0];
            is_enemy(p, me) && (los >> q) & 1 > 0 && inside_view([chest[0] - e[0], chest[1] - e[1], chest[2] - e[2]], me)
        })
        .count() as i64
}

/// `scripted_action_arrays` for the player in `slot` of one env (`scripted_action_for_slot`):
/// `walk` and `look` from `slot_routes`, `aim` (`[pmax * 3]`, by slot, NaN = not in sight) from
/// `slot_aim_points` (versions 2 on). `opts` apply from version 2 on.
#[allow(clippy::too_many_arguments)]
pub fn act(players: &[f32], pmax: usize, slot: usize, version: u8, walk: V3, look: V3, aim: &[f32], opts: Opts, bins: &Bins) -> Action {
    let v2 = version >= 2;
    let me = row(players, slot);
    let los = me[PF_LOS_MASK] as i64;
    // Slot order with the acting player first (`order` in scripted_action_for_slot).
    let order = std::iter::once(slot).chain((0..pmax).filter(|&k| k != slot));
    let e = eye(me);
    let (my, mp) = (me[PF_YAW] as f64, me[PF_PITCH] as f64);

    // Target: the nearest (or `target_rank`-th) visible enemy by distance to its aim point.
    let mut vis: Vec<(f64, usize)> = Vec::with_capacity(pmax); // (dist_vis, original slot), in `order`
    for q in order {
        let p = row(players, q);
        let mut t = [p[PF_POS], p[PF_POS + 1], p[PF_POS + 2] + (AIM_HEIGHT - 12.0f32 * p[PF_DUCK])];
        if v2 {
            for c in 0..3 {
                if aim[q * 3 + c].is_finite() {
                    t[c] = aim[q * 3 + c];
                }
            }
        }
        let to = [t[0] as f64 - e[0], t[1] as f64 - e[1], t[2] as f64 - e[2]];
        let mut visible = is_enemy(p, me) && (los >> q) & 1 > 0;
        if v2 {
            visible &= inside_view(to, me);
        }
        // np.linalg.norm reduces the last axis as x^2 + (y^2 + z^2).
        let dist = (to[0] * to[0] + (to[1] * to[1] + to[2] * to[2])).sqrt();
        vis.push((if visible { dist } else { f64::INFINITY }, q));
    }
    let mut j = 0; // argmin: first minimum
    for k in 1..vis.len() {
        if vis[k].0 < vis[j].0 {
            j = k;
        }
    }
    if v2 {
        let mut ranked: Vec<usize> = (0..vis.len()).collect();
        ranked.sort_by(|&a, &b| vis[a].0.total_cmp(&vis[b].0)); // stable, as NumPy's argsort on short rows
        let r = ranked[opts.target_rank.clamp(0, pmax as i64 - 1) as usize];
        if vis[r].0.is_finite() {
            j = r;
        }
    }
    let has_target = vis[j].0.is_finite();
    let tq = vis[j].1;
    let tp = row(players, tq);
    let mut t = [tp[PF_POS], tp[PF_POS + 1], tp[PF_POS + 2] + (AIM_HEIGHT - 12.0f32 * tp[PF_DUCK])];
    if v2 {
        for c in 0..3 {
            if aim[tq * 3 + c].is_finite() {
                t[c] = aim[tq * 3 + c];
            }
        }
    }
    let t = [t[0] as f64 - e[0], t[1] as f64 - e[1], t[2] as f64 - e[2]];
    let err_yaw = wrap64(t[1].atan2(t[0]).to_degrees(), my);
    let err_pitch = -(t[2].atan2(t[0].hypot(t[1]))).to_degrees() - mp;
    let (aim_dy, aim_dp) = if v2 {
        (
            snap(clip64(AIM_GAIN * err_yaw, -FLICK_YAW_STEP, FLICK_YAW_STEP), &bins.yaw, false),
            snap(clip64(AIM_GAIN * err_pitch, -FLICK_PITCH_STEP, FLICK_PITCH_STEP), &bins.pitch, false),
        )
    } else {
        (clip64(AIM_GAIN * err_yaw, -MAX_YAW_STEP, MAX_YAW_STEP), clip64(AIM_GAIN * err_pitch, -MAX_PITCH_STEP, MAX_PITCH_STEP))
    };
    let on_target = (err_yaw - aim_dy).hypot(err_pitch - aim_dp) <= FIRE_WITHIN_DEG;
    let mut fire = has_target && on_target && me[PF_RELOADING] == 0.0;
    let speed = me[PF_VEL].hypot(me[PF_VEL + 1]);
    if v2 {
        fire &= speed <= if version >= 4 { FIRE_MAX_SPEED_V4 } else { FIRE_MAX_SPEED };
        fire &= err_yaw.hypot(err_pitch) <= FIRE_MAX_TURN_DEG;
        // The same test against the body (nearer of head and chest).
        let feet = [tp[PF_POS] as f64 - e[0], tp[PF_POS + 1] as f64 - e[1], tp[PF_POS + 2] as f64 - e[2]];
        let flat = feet[0].hypot(feet[1]);
        let off_yaw = wrap64(feet[1].atan2(feet[0]).to_degrees(), my);
        let off = |h: f64| off_yaw.hypot(-((feet[2] + h).atan2(flat)).to_degrees() - mp);
        fire &= off(61.0).min(off(46.0)) <= FIRE_MAX_TURN_DEG;
    }

    // Walking (float32 where the Python arrays are float32).
    let (px, py, pz) = (me[PF_POS], me[PF_POS + 1], me[PF_POS + 2]);
    let w = [walk.x - px, walk.y - py];
    let walk_err = wrap32(deg32(w[1].atan2(w[0])), me[PF_YAW]);
    let moving = !has_target && w[0].hypot(w[1]) > 8.0;
    let mut buttons = [false; NUM_BUTTONS];
    buttons[BTN_FIRE] = fire;
    let (walk_dy, walk_dp): (f64, f64);
    if v2 {
        let v = [look.x - px, look.y - py, look.z - pz];
        let flat = v[0].hypot(v[1]);
        let far = flat > 48.0;
        let look_yaw = wrap32(deg32(v[1].atan2(v[0])), me[PF_YAW]);
        let look_pitch = -deg32((v[2] + 18.0f32 * me[PF_DUCK]).atan2(flat.max(1.0)));
        let look_pitch = clip32(look_pitch, -WALK_PITCH_CAP, WALK_PITCH_CAP) - me[PF_PITCH];
        let rest = |err: f32, mags: &[f64]| {
            let share = clip32((err.abs() - WALK_DEADBAND_DEG) / WALK_SHARE_SPAN, 0.0, 1.0);
            let turn = clip32(share * err, -WALK_TURN_CAP, WALK_TURN_CAP);
            if far {
                snap(turn as f64, mags, true)
            } else {
                0.0
            }
        };
        walk_dy = rest(look_yaw, &bins.yaw);
        walk_dp = rest(look_pitch, &bins.pitch);
        // Feet: the nearest of the eight key directions, or the next one over while held up.
        let rel = (walk_err as f64 - walk_dy) / 45.0;
        let near = rel.round_ties_even();
        let other = if rel >= near { near + 1.0 } else { near - 1.0 };
        let held = speed < WALK_OBSTRUCTED_SPEED;
        let key = (45.0 * if held { other } else { near }).to_radians();
        buttons[BTN_FORWARD] = moving && key.cos() > 0.38;
        buttons[BTN_BACK] = moving && key.cos() < -0.38;
        buttons[BTN_LEFT] = moving && key.sin() > 0.38;
        buttons[BTN_RIGHT] = moving && key.sin() < -0.38;
    } else {
        let dy = clip32(walk_err, -WALK_TURN_STEP, WALK_TURN_STEP);
        walk_dy = dy as f64;
        walk_dp = clip32(-me[PF_PITCH], -MAX_PITCH_STEP as f32, MAX_PITCH_STEP as f32) as f64;
        buttons[BTN_FORWARD] = moving && (walk_err - dy).abs() <= WALK_FACING_DEG;
    }
    if v2 {
        if opts.mv != MOVE_SCRIPT {
            buttons[..4].fill(false);
        }
        if opts.mv == MOVE_LEFT {
            buttons[BTN_LEFT] = true;
        }
        if opts.mv == MOVE_RIGHT {
            buttons[BTN_RIGHT] = true;
        }
        if opts.mv == MOVE_BACK {
            // Straight back in a fight, else the key direction away from the walk point.
            if has_target {
                buttons[BTN_BACK] = true;
            } else {
                let away = (45.0 * ((walk_err as f64 - walk_dy + 180.0) / 45.0).round_ties_even()).to_radians();
                for (b, on) in [(BTN_FORWARD, away.cos() > 0.38), (BTN_BACK, away.cos() < -0.38), (BTN_LEFT, away.sin() > 0.38), (BTN_RIGHT, away.sin() < -0.38)] {
                    if on {
                        buttons[b] = true;
                    }
                }
            }
        }
        if opts.hold_fire {
            buttons[BTN_FIRE] = false;
        }
        if version >= 5 && has_target && opts.mv == MOVE_SCRIPT && speed > FIRE_MAX_SPEED_V4 {
            // Counter-strafe: the keys opposite to the horizontal velocity in the view frame (as
            // the Python script computes it, in float32).
            let yaw = me[PF_YAW].to_radians();
            let (vx, vy) = (me[PF_VEL], me[PF_VEL + 1]);
            let fwd = vx * yaw.cos() + vy * yaw.sin();
            let left = -vx * yaw.sin() + vy * yaw.cos();
            buttons[..4].fill(false);
            buttons[BTN_BACK] = fwd > COUNTER_STRAFE_MIN_SPEED;
            buttons[BTN_FORWARD] = fwd < -COUNTER_STRAFE_MIN_SPEED;
            buttons[BTN_RIGHT] = left > COUNTER_STRAFE_MIN_SPEED;
            buttons[BTN_LEFT] = left < -COUNTER_STRAFE_MIN_SPEED;
        }
    }
    if me[PF_ALIVE] == 0.0 {
        return (0.0, 0.0, [false; NUM_BUTTONS]);
    }
    let (dy, dp) = if has_target { (aim_dy, aim_dp) } else { (walk_dy, walk_dp) };
    (dp as f32, dy as f32, buttons)
}
