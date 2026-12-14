//! Batched environment: scenario reset, 64 Hz ticks inside each env step, hitscan combat,
//! round rules, scripted opponents, rewards, events and observations.
//!
//! Each `Env` is independent, so `BatchEnv::step` runs them in parallel with rayon and the
//! result never depends on thread count or batch size (all randomness is counter-based,
//! keyed by the env id).
//!
//! Conventions match the live bridge (`cs2rl.live.protocol`): teams 2 = T, 3 = CT; slot =
//! index of the spawn in the scenario, so slot 0 is the ego; positions are feet origins;
//! yaw counter-clockwise from +X, positive pitch looks down; view deltas are degrees with
//! positive yaw turning left and positive pitch looking down.

use rayon::prelude::*;
use std::sync::{Arc, OnceLock};

use crate::bomb::{self, Bomb};
use crate::combat::{self, CombatParams, Hitboxes, RecoilTable, ShooterCtx, WeaponDef, WeaponState};
use crate::math::{angle_vectors, v3, wrap_deg, V3};
use crate::movement::{self, MoveCmd, MoveParams, MoveState};
use crate::nav::Nav;
use crate::rng;
use crate::script;
use crate::world::{World, BLOCK_BULLET, BLOCK_VISION};

pub const MAXP: usize = 10;
pub const NUM_BUTTONS: usize = 12;
// Button order = cs2rl.data.schema.BUTTON_NAMES.
pub const BTN_FORWARD: usize = 0;
pub const BTN_BACK: usize = 1;
pub const BTN_LEFT: usize = 2;
pub const BTN_RIGHT: usize = 3;
pub const BTN_JUMP: usize = 4;
pub const BTN_DUCK: usize = 5;
pub const BTN_WALK: usize = 6;
pub const BTN_FIRE: usize = 7;
pub const BTN_RELOAD: usize = 9;
pub const BTN_USE: usize = 11;

pub const TEAM_T: u8 = 2;
pub const TEAM_CT: u8 = 3;

/// Per-player state row written to the `players` buffer (`[B, P, PLAYER_FEATS]`).
pub const PLAYER_FEATS: usize = 32;
pub const PF_ACTIVE: usize = 0;
pub const PF_TEAM: usize = 1;
pub const PF_ALIVE: usize = 2;
pub const PF_HEALTH: usize = 3;
pub const PF_ARMOR: usize = 4;
pub const PF_HELMET: usize = 5;
pub const PF_POS: usize = 6; // 6,7,8
pub const PF_VEL: usize = 9; // 9,10,11
pub const PF_PITCH: usize = 12;
pub const PF_YAW: usize = 13;
pub const PF_GROUNDED: usize = 14;
pub const PF_DUCK: usize = 15;
pub const PF_WEAPON: usize = 16;
pub const PF_CLIP: usize = 17;
pub const PF_RESERVE: usize = 18;
pub const PF_RELOADING: usize = 19;
pub const PF_SPOTTED_MASK: usize = 20; // bit i set: slot i spots this player
pub const PF_PUNCH_PITCH: usize = 21;
pub const PF_PUNCH_YAW: usize = 22;
pub const PF_INACCURACY: usize = 23;
pub const PF_VEL_MODIFIER: usize = 24;
pub const PF_KILLS: usize = 25;
pub const PF_IS_BOT: usize = 26;
pub const PF_LOS_MASK: usize = 27; // bit j set: this player has line of sight to slot j
pub const PF_SHOTS_FIRED: usize = 28; // shots fired this step
pub const PF_FLINCH: usize = 29;
/// Input only (`observe_external`): 1 = the player holds the walk key, so its footsteps
/// are silent. `step` never writes it.
pub const PF_WALK_HELD: usize = 30;
/// Seconds of the plant or defuse this player has in progress (0 when none): written by `step`,
/// read by `observe_external` / `observe_detections` (live: the plugin's own progress field).
pub const PF_BOMB_PROGRESS: usize = 31;

/// Per-env row written to the `globals` buffer (`[B, GLOBAL_FEATS]`).
pub const GLOBAL_FEATS: usize = 18;
pub const GF_SCENARIO: usize = 0;
pub const GF_STEP: usize = 1;
pub const GF_TICK: usize = 2;
pub const GF_ROUND_OVER: usize = 3;
pub const GF_WINNER: usize = 4; // 0 none, 2 T, 3 CT
pub const GF_EGO_TEAM: usize = 5;
pub const GF_MAX_STEPS: usize = 6;
pub const GF_NUM_PLAYERS: usize = 7;
pub const GF_EPISODE: usize = 8;
pub const GF_TIME: usize = 9; // seconds since episode start
pub const GF_EVENTS_DROPPED: usize = 10;
/// Bomb (`SimParams::bomb`): state code (`Bomb::code`), carrier slot (-1 if none), position
/// (dropped or planted; 0 otherwise), planted site (0 none, 1 A, 2 B), seconds since the plant.
pub const GF_BOMB_STATE: usize = 11;
pub const GF_BOMB_CARRIER: usize = 12;
pub const GF_BOMB_POS: usize = 13; // 13,14,15
pub const GF_BOMB_SITE: usize = 16;
pub const GF_BOMB_TIME: usize = 17;

/// Event rows (`[B, MAX_EVENTS, EVENT_FIELDS]`): type, tick, victim slot, attacker slot,
/// dmg_health, hitgroup, weapon item id, aux (headshot for deaths, winner team for
/// round_end), assister slot (deaths, -1 if none).
pub const EVENT_FIELDS: usize = 9;
pub const MAX_EVENTS: usize = 32;
pub const EV_HURT: f32 = 1.0;
pub const EV_DEATH: f32 = 2.0;
pub const EV_ROUND_END: f32 = 3.0;
/// Bomb events: victim slot = the planter / defuser (-1 for the explosion), aux = the site.
pub const EV_PLANT: f32 = 4.0;
pub const EV_DEFUSE: f32 = 5.0;
pub const EV_EXPLODE: f32 = 6.0;

pub const OBS_SELF: usize = 24;
pub const OBS_OTHER: usize = 20;
pub const SOUND_SECTORS: usize = 8;
pub const SOUND_RANGES: usize = 3;
pub const OBS_SOUND: usize = SOUND_SECTORS * SOUND_RANGES * 2;

/// Half the rendered field of view, degrees (live: 106.26 x 73.74).
const VIEW_HALF_YAW: f32 = 53.13;
const VIEW_HALF_PITCH: f32 = 36.87;
/// A goal counts as reached within this distance (u, horizontal).
const GOAL_REACHED: f32 = 160.0;
/// Dust2 places a player checks once the enemy's spawn points turned out empty (feet
/// positions): A site, B site, mid, CT spawn, T spawn. The only map the sim has.
const MAP_POINTS: [V3; 5] = [
    V3 { x: 1112.0, y: 2480.0, z: 97.0 },
    V3 { x: -1536.0, y: 2680.0, z: 1.0 },
    V3 { x: -360.0, y: 1320.0, z: -116.0 },
    V3 { x: 382.0, y: 2102.0, z: -109.0 },
    V3 { x: -822.0, y: -796.0, z: 151.0 },
];

pub fn obs_dim(pmax: usize) -> usize {
    OBS_SELF + (pmax - 1) * OBS_OTHER + OBS_SOUND
}

/// Objective block of observation schema 6 (`SimParams::obs_bomb`), after the sound block:
/// 0 carries the bomb, 1 has a defuse kit, 2 bomb planted, 3/4 planted at site A/B, 5 seconds
/// since the plant (whole seconds) / 40, 6 round time left (whole seconds, 0 after the plant)
/// / 115, 7 own plant or defuse progress (0-1), 8 bomb position known, 9 bomb dropped (when
/// known), 10/11 bomb position in the view frame (forward, left) / 2048, 12 height / 512,
/// 13 distance / 4096 (10-13 only when known). Legal mode: the site and the timers are on
/// every HUD; the position is known to the Ts always (radar) and to the CTs once one of them
/// has seen the dropped or planted bomb. Each maps onto a dataset state column: has_bomb,
/// has_defuser, bomb_planted, bomb_site_a/b, time_since_plant_sec, round_time_elapsed_sec
/// (1:55 minus the time left), bomb_pos_* (here relative to the player).
pub const OBS_BOMB: usize = 14;

#[derive(Clone, Copy, Debug)]
pub struct Spawn {
    pub team: u8,
    pub pos: V3,
    pub yaw: f32,
    pub pitch: f32,
    pub weapon_id: u16,
    pub health: f32,
}

#[derive(Clone, Debug)]
pub struct Scenario {
    pub ego_team: u8,
    pub max_steps: u32,
    pub spawns: Vec<Spawn>,
    /// Slot that carries the bomb at the start (-1: none); used only with `SimParams::bomb`.
    pub bomb_carrier: i32,
    /// Bit i set: slot i spawns with a defuse kit.
    pub defusers: u32,
}

/// Simulator-level constants (timing, bridge semantics, round rules, observation).
#[derive(Clone, Copy, Debug)]
pub struct SimParams {
    /// Server ticks per env step: 4 = 16 Hz steps over 64 Hz ticks (roadmap invariant).
    pub ticks_per_step: u32,
    /// Seconds per tick. CVAR/EXTRACT: 1/64.
    pub tick_dt: f32,
    /// Degrees per mouse count: sensitivity 1.0 * m_yaw 0.022 (live x11_bridge.py).
    pub mouse_count_deg: f32,
    /// Tick within the step at which the step's mouse delta lands. GUESS 0; fit to traces.
    pub mouse_delay_ticks: u32,
    /// Tick within the step from which the step's keys apply. GUESS 0; fit to traces.
    pub key_delay_ticks: u32,
    /// Armor given at spawn (mp_free_armor 2 = kevlar + helmet on the fleet).
    pub spawn_armor: i32,
    pub spawn_helmet: bool,
    /// Damage scale for bullets hitting teammates. CVAR ff_damage_reduction_bullets is
    /// 0.33 in casual configs; the fleet value is unverified. GUESS.
    pub ff_damage_scale: f32,
    /// Half angle of the cone inside which line of sight counts as "spotted". GUESS.
    pub spot_fov_half_deg: f32,
    /// Max distance for spotting, u (project_visible_enemies uses 5000).
    pub spot_max_dist: f32,
    pub terminate_on_ego_death: bool,
    /// Uniform spawn jitter (off by default so scenarios match live exactly).
    pub spawn_jitter_pos: f32,
    pub spawn_jitter_yaw: f32,
    /// 0 = privileged (true state of everyone), 1 = legal (human-observable only).
    pub obs_mode: u32,
    /// Audible radii, u. GUESS (community figures: footsteps ~1100, rifle fire far).
    pub hear_step_radius: f32,
    pub hear_shot_radius: f32,
    /// Damage needed for an assist. SDK/CS rule: more than 40.
    pub assist_damage: f32,
    /// Reset finished envs inside `step` and return the new episode's first state.
    pub auto_reset: bool,
    /// Weapons are drawn at spawn: no shot before the weapon's deploy time. Live duels show
    /// no shot from either side in the first second (2026-12-09 recording).
    pub spawn_deploy: bool,
    /// Radius multiplier for the arm hitbox capsules. The extracted idle rifle pose holds
    /// the arms in front of the chest; live hits land on arms far less often. FIT.
    pub arm_radius_scale: f32,
    /// Blank the observation features a live snapshot cannot supply (own inaccuracy, aim
    /// punch, tagging slowdown). A teacher meant to label live states must be trained with
    /// this on, so its inputs are the same in the sim and on the fleet.
    pub obs_live_compat: bool,
    /// Observation schema 4 (needs `obs_live_compat`): own features 18, 20 and 21, which
    /// live-compatible mode leaves at zero, carry a walking hint toward the player's legal
    /// goal (`legal_goal`): sin and cos of the walk point's bearing from the view, and the
    /// look point's bearing from the view / 180. 1 = for slot 0 only, 2 = for every player.
    pub obs_nav_hint: u32,
    /// Observation schema 5 (needs `obs_live_compat`; 1 = slot 0 only, 2 = every player):
    /// what is on the player's own screen, fine enough to aim by. For each enemy, feature 3
    /// of its block becomes "in this player's own view" (a clear line to a body point,
    /// `visible_point`, inside the rendered field of view) instead of "spotted by the team",
    /// and feature 13 (enemy health, always zero in legal mode) carries the yaw error from
    /// the view to that visible point. Own feature 19 (a constant 1 in live-compatible mode)
    /// carries the pitch error to the nearest such enemy, 0 when none is in view. Errors are
    /// compressed as sign(e) * min(1, sqrt(|e| / 16 deg)), so 0.25 degrees reads 0.125.
    pub obs_aim_hint: u32,
    /// Reuse each player's last A* path while its start and goal nodes are unchanged. Exact
    /// (A* is deterministic given its end nodes); only saves the search. Off by default.
    pub route_cache: bool,
    /// Potential-based shaping for the ego: reward += coef * (gamma * phi' - phi) with
    /// phi = -(walking distance to the nearest living enemy, capped at `nav_shaping_cap`) and
    /// phi = 0 after termination. 0 disables it. It uses true enemy positions (privileged),
    /// which is fine for a reward; being potential-based it leaves the optimal policy unchanged.
    pub nav_shaping_coef: f32,
    pub nav_shaping_gamma: f32,
    pub nav_shaping_cap: f32,
    /// Added to the ego's reward when the episode hits its step limit (the live env's
    /// `stall_timeout_penalty`): running out the clock is never a win. 0 disables it.
    pub timeout_penalty: f32,
    /// Bomb rules (see `crate::bomb`). Off: elimination only.
    pub bomb: bool,
    /// Seconds of holding `use` to plant. Live (fleet w0, 2026-12-11, `analyze_bomb_trace.py`):
    /// 213-216 ticks from the end of the first step with fire held to `bomb_planted` in 5 full
    /// plants, so about 216 from when the key lands (demo traces: planters stand 199-200 ticks).
    pub plant_time: f32,
    /// Seconds to defuse without / with a kit. Traces: defusers stand exactly 640 / 320 ticks.
    pub defuse_time: f32,
    pub defuse_time_kit: f32,
    /// Seconds from plant to explosion (CS2 mp_c4timer 40).
    pub bomb_timer: f32,
    /// Horizontal reach, u, within which a CT can defuse. GUESS (use distance about 64-72 u).
    pub defuse_range: f32,
    /// Horizontal distance, u, at which a T walking by picks up a dropped bomb. GUESS.
    pub pickup_range: f32,
    /// Observation schema 6: append the `OBS_BOMB` objective block.
    pub obs_bomb: bool,
    /// Observation schema 7 (eyes + brain, `docs/sim_live_interface.md`): enemies are known
    /// only through perceived detections (generated from the true state with the `perc_*`
    /// errors and passed through the shared projection and association) and, when the radar
    /// is on this episode, through team spotting; no sound; no enemy facing; no CT bomb
    /// position; the round timer in whole seconds. Scripted players act on the same picture.
    pub perceive: bool,
    /// Radar red dots (team spotting) in schema 7, and the share of episodes it is off.
    pub radar_spots: bool,
    pub radar_dropout: f32,
    /// Perception errors: miss probability (base, plus per 1,000 u of distance), Gaussian
    /// yaw / pitch noise on the aim point (degrees), relative distance noise, false positives
    /// per observer and step, and the delay in steps (0 or 1).
    pub perc_miss: f32,
    pub perc_miss_per_km: f32,
    pub perc_yaw_sd: f32,
    pub perc_pitch_sd: f32,
    pub perc_dist_sd: f32,
    pub perc_fp_rate: f32,
    pub perc_delay: u32,
    /// Keep sound in schema 7 (the sound ablation only: live has no sound).
    pub perc_sound: bool,
    /// Misses come in runs (Data thread, v0 on 4 s crops): with `perc_miss_run` > 0 an enemy
    /// missed last step is missed again with this probability (`perc_miss` and its distance
    /// term then apply after a detection), and an enemy that just came into view starts from
    /// the chain's long-run miss rate. 0 = independent draws.
    pub perc_miss_run: f32,
    /// Chance a false positive persists to the next step at the same spot (0 = one-step blips).
    pub perc_fp_keep: f32,
    /// Plausibility check in the shared detection pipeline: drop a detection whose line from
    /// the eye is blocked before `perc_los_frac` x its estimated distance (a real enemy's aim
    /// point is in clear sight; the fraction leaves room for distance error). 0 = off.
    /// Without it, false positives become phantom memories that the legal goal chases.
    pub perc_los_frac: f32,
    /// Seconds an enemy stays "tracked" after its last perceived detection: the scripted
    /// executor keeps it as a target (at its last perceived spot) and the option layer's
    /// re-decision trigger counts it, so a one-frame miss does not drop the target or force
    /// a new decision. The observation still shows per-step detections. 0 = per-step only.
    pub perc_track_hold: f32,
    /// Chance per step that a teammate in this player's own view is reported as an enemy (a
    /// false detection at the teammate's aim point, with the usual angle and distance noise).
    /// Live frames (Data thread, 2026-12-12): about 0.08 per frame on teammate-only frames
    /// above the no-enemy rate. Teammate suppression in `ingest` is the main thread's
    /// `perc_mate_deg` (off by default).
    pub perc_fp_mate: f32,
    /// Perception errors for the ego (slot 0) only; everyone else perceives perfectly (still
    /// schema 7). For evaluation against opponents that see the true state, as live bots do.
    pub perc_ego_only: bool,
    /// Teammate suppression in the shared detection pipeline (`on_teammate`): drop a detection
    /// within this many degrees (at least the body's half-width) of a living teammate's body
    /// whose estimated distance agrees within `perc_mate_dist_tol`. Teammate positions are
    /// legal (radar / HUD). Live perception false alarms on teammates run ~14x the dataset
    /// rate (Data thread, 2026-12-12). 0 = off.
    pub perc_mate_deg: f32,
    /// Relative distance tolerance of the teammate suppression (|dist - r| <= tol * r).
    pub perc_mate_dist_tol: f32,
}

impl Default for SimParams {
    fn default() -> Self {
        SimParams {
            ticks_per_step: 4,
            tick_dt: 1.0 / 64.0,
            mouse_count_deg: 0.022,
            mouse_delay_ticks: 0,
            key_delay_ticks: 0,
            spawn_armor: 100,
            spawn_helmet: true,
            ff_damage_scale: 0.33,
            spot_fov_half_deg: 60.0,
            spot_max_dist: 5000.0,
            terminate_on_ego_death: true,
            spawn_jitter_pos: 0.0,
            spawn_jitter_yaw: 0.0,
            obs_mode: 0,
            hear_step_radius: 1100.0,
            hear_shot_radius: 3000.0,
            assist_damage: 41.0,
            auto_reset: true,
            spawn_deploy: true,
            arm_radius_scale: 1.0,
            obs_live_compat: false,
            obs_nav_hint: 0,
            obs_aim_hint: 0,
            route_cache: false,
            nav_shaping_coef: 0.0,
            nav_shaping_gamma: 0.995,
            nav_shaping_cap: 4000.0,
            timeout_penalty: 0.0,
            bomb: false,
            plant_time: 216.0 / 64.0,
            defuse_time: 10.0,
            defuse_time_kit: 5.0,
            bomb_timer: 40.0,
            defuse_range: 64.0,
            pickup_range: 48.0,
            obs_bomb: false,
            perceive: false,
            radar_spots: true,
            radar_dropout: 0.5,
            perc_miss: 0.0,
            perc_miss_per_km: 0.0,
            perc_yaw_sd: 0.0,
            perc_pitch_sd: 0.0,
            perc_dist_sd: 0.0,
            perc_fp_rate: 0.0,
            perc_delay: 0,
            perc_sound: false,
            perc_miss_run: 0.0,
            perc_fp_keep: 0.0,
            perc_los_frac: 0.0,
            perc_track_hold: 0.0,
            perc_fp_mate: 0.0,
            perc_mate_deg: 0.0,
            perc_mate_dist_tol: 0.5,
            perc_ego_only: false,
        }
    }
}

/// Coefficients of `cs2rl.live.protocol.compute_live_step_reward` (bomb terms excluded:
/// there is no bomb in this milestone).
#[derive(Clone, Copy, Debug)]
pub struct RewardCoef {
    pub ego_damage: f32,
    pub ego_damage_taken: f32,
    pub team_damage: f32,
    pub team_damage_taken: f32,
    pub ego_kill: f32,
    pub ego_assist: f32,
    pub ego_death: f32,
    pub team_kill: f32,
    pub team_death: f32,
    pub round_win: f32,
    pub round_loss: f32,
    pub step_penalty: f32,
    pub ego_team_damage: f32,
    pub ego_teamkill: f32,
    /// Bomb events (live `compute_live_step_reward` terms): the player itself, a teammate,
    /// or an enemy planted / defused.
    pub ego_plant: f32,
    pub team_plant: f32,
    pub opp_plant: f32,
    pub ego_defuse: f32,
    pub team_defuse: f32,
    pub opp_defuse: f32,
}

impl Default for RewardCoef {
    fn default() -> Self {
        // Defaults of RewardConfig (data/parquet_trajectory.py) and LiveCS2EnvConfig.
        RewardCoef {
            ego_damage: 0.005,
            ego_damage_taken: -0.0025,
            team_damage: 0.001,
            team_damage_taken: -0.0005,
            ego_kill: 1.0,
            ego_assist: 0.3,
            ego_death: -1.0,
            team_kill: 0.25,
            team_death: -0.25,
            round_win: 1.5,
            round_loss: -1.5,
            step_penalty: 0.0,
            ego_team_damage: -0.005,
            ego_teamkill: -1.0,
            ego_plant: 0.75,
            team_plant: 0.25,
            opp_plant: -0.25,
            ego_defuse: 1.0,
            team_defuse: 0.35,
            opp_defuse: -0.35,
        }
    }
}

/// Scripted opponent. All GUESS until fitted to live bot traces.
#[derive(Clone, Copy, Debug)]
pub struct BotParams {
    /// Seconds a target must stay visible before the bot reacts (botprofile: 0.6 easy).
    pub reaction_time: f32,
    /// Max turn speed, deg/s.
    pub turn_rate: f32,
    /// Fraction of the aim error closed per step.
    pub aim_gain: f32,
    /// Uniform aim noise amplitude, deg.
    pub aim_noise: f32,
    /// Fires when the aim error is inside this cone, deg.
    pub fire_cone: f32,
    /// Shots per burst and pause between bursts, s.
    pub burst_shots: u32,
    pub burst_pause: f32,
    /// 0 hold position, 1 strafe left/right, 2 push toward the last known enemy.
    pub move_mode: u32,
    pub strafe_period: f32,
    /// 0 aim at chest, 1 aim at head.
    pub aim_head: bool,
    /// Half angle of the bot's attention cone, deg.
    pub fov_half_deg: f32,
    /// Fraction of its own aim punch the bot compensates.
    pub recoil_comp: f32,
    /// Height above the target's feet the bot aims at when not aiming at the head, u.
    /// 46 is the chest; live stock bots (difficulty 0-1) land mostly stomach and leg hits.
    pub aim_z: f32,
    /// Steps of target motion the bot leads by: it aims where the target will be after
    /// `aim_lead` steps at its current velocity. Without a lead a bot that re-aims once per
    /// step trails any strafing target and almost never hits it (2% of shots on a running
    /// player, against 70% on a standing one), which a learning agent exploits by rushing.
    pub aim_lead: f32,
}

impl Default for BotParams {
    fn default() -> Self {
        BotParams {
            reaction_time: 0.6,
            turn_rate: 240.0,
            aim_gain: 0.6,
            aim_noise: 1.5,
            fire_cone: 3.0,
            burst_shots: 4,
            burst_pause: 0.35,
            move_mode: 2,
            strafe_period: 0.8,
            aim_head: false,
            fov_half_deg: 60.0,
            recoil_comp: 0.5,
            aim_z: 46.0,
            aim_lead: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct BotState {
    seen_time: f32,
    burst_left: u32,
    pause_until: f32,
    strafe_dir: f32,
    strafe_until: f32,
    waypoint: V3,
    replan_at: f32,
    has_waypoint: bool,
}

#[derive(Clone, Copy, Debug)]
struct Player {
    active: bool,
    team: u8,
    alive: bool,
    health: f32,
    armor: i32,
    helmet: bool,
    mv: MoveState,
    pitch: f32,
    yaw: f32,
    mouse_rem: [f32; 2],
    wtab: usize,
    ws: WeaponState,
    flinch_stack: f32,
    buttons: [bool; NUM_BUTTONS],
    kills: u32,
    spotted_by: u32,
    los: u32,
    shots_step: u32,
    is_bot: bool,
    bot: BotState,
    inaccuracy: f32,
    has_defuser: bool,
    /// Seconds of the plant or defuse in progress (0 when not pinned).
    bomb_progress: f32,
}

struct WeaponEntry {
    def: &'static WeaponDef,
    table: RecoilTable,
}

pub struct Env {
    /// Last A* chain per (player slot, goal kind) for `Nav::route_cached` (`route_cache`):
    /// index slot * 2 + 1 for the legal goal, slot * 2 for the nearest enemy's position.
    route_cache: std::sync::Mutex<Vec<crate::nav::ChainCache>>,
    id: u64,
    episode: u64,
    scenario: usize,
    n: usize,
    step: u32,
    tick: u64,
    players: [Player; MAXP],
    round_over: bool,
    winner: u8,
    events: Vec<[f32; EVENT_FIELDS]>,
    events_dropped: u32,
    /// Damage dealt this episode, [attacker][victim], for assists.
    dmg: [[f32; MAXP]; MAXP],
    /// Legal-mode team memory: last time/position an enemy slot was spotted by team t (0 = T, 1 = CT).
    seen_time: [[f32; MAXP]; 2],
    seen_pos: [[V3; MAXP]; 2],
    /// Per listener: last time each enemy slot was heard (-1 never) and where the cue
    /// placed it (listener position + sector centre direction * range band centre).
    heard_time: [[f32; MAXP]; MAXP],
    heard_pos: [[V3; MAXP]; MAXP],
    /// Legal goal state per player (`legal_goal`): sightings and sounds up to this time have
    /// been walked to and found empty, and how many fallback points have been visited.
    goal_cutoff: [f32; MAXP],
    goal_stage: [u8; MAXP],
    rng_ctr: u64,
    /// Shaping potential of the current state (see `SimParams::nav_shaping_coef`).
    phi: f32,
    /// Step limit used for the observation's time feature when state is supplied from
    /// outside (`observe_external`); 0 = use the scenario's.
    ext_max_steps: u32,
    bomb: Bomb,
    /// A CT has seen the bomb where it now lies (dropped or planted); reset when it moves.
    bomb_seen_ct: bool,
    /// With the bomb: the site each team plays for this round (index `team_idx`): the Ts
    /// attack it, the CTs hold it. Drawn at reset; the Ts take the site the carrier spawns in.
    team_site: [u8; 2],
    /// Schema 7 perception, per observer k and enemy slot j: the detection assigned to j this
    /// step, the last perceived feet position and when; detections generated last step (for
    /// the one-step delay); whether the radar is on this episode.
    pnow: [[Option<Det>; MAXP]; MAXP],
    pseen_time: [[f32; MAXP]; MAXP],
    pseen_pos: [[V3; MAXP]; MAXP],
    pending: [[Option<Det>; MAX_DETS]; MAXP],
    radar_on: bool,
    /// Miss chain state per (observer, enemy): in view last step, missed last step; and the
    /// observer's false positive of last step.
    pinview: [[bool; MAXP]; MAXP],
    pmissed: [[bool; MAXP]; MAXP],
    pfp: [Option<Det>; MAXP],
}

/// One perceived enemy detection: where its aim point is (world, projected with the view of
/// the frame it came from) and the distance the eyes estimated.
#[derive(Clone, Copy, Debug, Default)]
pub struct Det {
    pub aim: V3,
    pub dist: f32,
}

/// Most detections per observer and step (`docs/sim_live_interface.md`).
pub const MAX_DETS: usize = 5;
/// Association gate (u) and the teammate-confusion radius (u).
const ASSOC_GATE: f32 = 300.0;
/// Half-width of a player's body for the teammate suppression's angular radius at close range.
const MATE_HALF_WIDTH: f32 = 16.0;

/// Teammate suppression (the shared detection pipeline: sim error model and live glue): whether
/// a detection with aim point `aim` and estimated distance `dist` seen from `eye` sits on a body
/// given as the vertical segment `lo`..`hi`. The segment point nearest the detection's ray (at
/// the body's horizontal range) at distance r must lie within max(`deg`, atan(half-width / r))
/// of the ray, and `dist` within r * (1 +- `tol`).
pub fn on_teammate(eye: V3, aim: V3, dist: f32, lo: V3, hi: V3, deg: f32, tol: f32) -> bool {
    let ray = aim - eye;
    let h_ray = ray.len2d();
    let mid = (lo + hi) * 0.5;
    let h = (mid - eye).len2d();
    let z = if h_ray > 1e-6 { eye.z + ray.z / h_ray * h } else { mid.z };
    let p = v3(mid.x, mid.y, z.clamp(lo.z.min(hi.z), lo.z.max(hi.z)));
    let to = p - eye;
    let r = to.len();
    if r < 1e-3 || ray.len() < 1e-3 || (dist - r).abs() > tol * r {
        return false;
    }
    let cos = (ray.normalized().dot(to * (1.0 / r))).clamp(-1.0, 1.0);
    let radius = deg.max((MATE_HALF_WIDTH / r).atan().to_degrees());
    cos.acos().to_degrees() <= radius
}
const TEAMMATE_RADIUS: f32 = 40.0;

/// Action inputs for one `step`, flat row-major `[B, P, ..]`.
pub struct Actions<'a> {
    pub d_pitch: &'a [f32],
    pub d_yaw: &'a [f32],
    pub buttons: &'a [u8],
    /// 1 = use the provided action for this slot, 0 = scripted bot.
    pub controlled: &'a [u8],
}

/// Output buffers for `reset`/`step`, flat row-major, written in place.
pub struct StepOut<'a> {
    pub players: &'a mut [f32],  // [B, P, PLAYER_FEATS]
    pub globals: &'a mut [f32],  // [B, GLOBAL_FEATS]
    pub events: &'a mut [f32],   // [B, MAX_EVENTS, EVENT_FIELDS]
    pub n_events: &'a mut [i32], // [B]
    pub reward: &'a mut [f32],   // [B, P]
    pub terminated: &'a mut [u8], // [B]
    pub truncated: &'a mut [u8], // [B]
    pub obs: &'a mut [f32],      // [B, P, obs_dim(P)]
}

pub struct BatchEnv {
    pub world: Arc<World>,
    pub mp: MoveParams,
    pub cp: CombatParams,
    pub hb: Hitboxes,
    pub sp: SimParams,
    pub rc: RewardCoef,
    pub bp: BotParams,
    scenarios: Vec<Scenario>,
    /// Scenario indices each env may draw on reset.
    pub allowed: Vec<usize>,
    weapons: Vec<WeaponEntry>,
    weapon_ids: Vec<u16>,
    envs: Vec<Env>,
    pub seed: u64,
    pub pmax: usize,
    /// Walk graph for pushing bots, built on first use from the scenario spawns.
    nav: OnceLock<Nav>,
    /// Per env, the scenario slot `set_episode_scenario` gave it (live episodes).
    ext_slot: Vec<Option<usize>>,
}

const STREAM_RESET: u64 = 1;
const STREAM_SHOT: u64 = 2;
const STREAM_BOT: u64 = 3;
const STREAM_PERC: u64 = 4;

fn blank_player() -> Player {
    Player {
        active: false,
        team: 0,
        alive: false,
        health: 0.0,
        armor: 0,
        helmet: false,
        mv: MoveState::spawn(V3::ZERO),
        pitch: 0.0,
        yaw: 0.0,
        mouse_rem: [0.0; 2],
        wtab: 0,
        ws: WeaponState::new(combat::weapon_def(7).expect("AK-47 def")),
        flinch_stack: 1.0,
        buttons: [false; NUM_BUTTONS],
        kills: 0,
        spotted_by: 0,
        los: 0,
        shots_step: 0,
        is_bot: true,
        bot: BotState::default(),
        inaccuracy: 0.0,
        has_defuser: false,
        bomb_progress: 0.0,
    }
}

/// A player's aim points from its feet and duck amount: head, chest (the live protocol.py aim
/// points), knees.
fn body_points_at(pos: V3, d: f32) -> [V3; 3] {
    [pos + v3(0.0, 0.0, 61.0 - 17.0 * d), pos + v3(0.0, 0.0, 46.0 - 12.0 * d), pos + v3(0.0, 0.0, 16.0)]
}

fn team_idx(team: u8) -> usize {
    if team == TEAM_CT {
        1
    } else {
        0
    }
}

impl BatchEnv {
    pub fn new(
        world: Arc<World>,
        scenarios: Vec<Scenario>,
        num_envs: usize,
        pmax: usize,
        seed: u64,
    ) -> Result<BatchEnv, String> {
        if scenarios.is_empty() {
            return Err("at least one scenario is required".into());
        }
        if pmax < 2 || pmax > MAXP {
            return Err(format!("max players must be in 2..={MAXP}, got {pmax}"));
        }
        let mut weapon_ids: Vec<u16> = Vec::new();
        let mut weapons: Vec<WeaponEntry> = Vec::new();
        for (si, s) in scenarios.iter().enumerate() {
            if s.spawns.len() < 2 || s.spawns.len() > pmax {
                return Err(format!("scenario {si} has {} spawns; need 2..={pmax}", s.spawns.len()));
            }
            if s.spawns[0].team != s.ego_team {
                return Err(format!("scenario {si}: first spawn must be on the ego team"));
            }
            for sp in &s.spawns {
                if sp.team != TEAM_T && sp.team != TEAM_CT {
                    return Err(format!("scenario {si}: team must be 2 or 3"));
                }
                if !weapon_ids.contains(&sp.weapon_id) {
                    let def = combat::weapon_def(sp.weapon_id)
                        .ok_or_else(|| format!("scenario {si}: no weapon definition for item id {}", sp.weapon_id))?;
                    weapon_ids.push(sp.weapon_id);
                    weapons.push(WeaponEntry { def, table: combat::recoil_table(def) });
                }
            }
        }
        let envs = (0..num_envs)
            .map(|i| Env {
                id: i as u64,
                episode: 0,
                scenario: 0,
                n: 0,
                step: 0,
                tick: 0,
                players: [blank_player(); MAXP],
                round_over: false,
                winner: 0,
                events: Vec::with_capacity(MAX_EVENTS),
                events_dropped: 0,
                dmg: [[0.0; MAXP]; MAXP],
                seen_time: [[-1.0; MAXP]; 2],
                seen_pos: [[V3::ZERO; MAXP]; 2],
                heard_time: [[-1.0; MAXP]; MAXP],
                heard_pos: [[V3::ZERO; MAXP]; MAXP],
                route_cache: std::sync::Mutex::new(vec![None; MAXP * 2]),
                goal_cutoff: [-1.0; MAXP],
                goal_stage: [0; MAXP],
                rng_ctr: 0,
                phi: 0.0,
                ext_max_steps: 0,
                bomb: Bomb::Absent,
                bomb_seen_ct: false,
                team_site: [bomb::SITE_A; 2],
                pnow: [[None; MAXP]; MAXP],
                pseen_time: [[-1.0; MAXP]; MAXP],
                pseen_pos: [[V3::ZERO; MAXP]; MAXP],
                pending: [[None; MAX_DETS]; MAXP],
                radar_on: true,
                pinview: [[false; MAXP]; MAXP],
                pmissed: [[false; MAXP]; MAXP],
                pfp: [None; MAXP],
            })
            .collect();
        let allowed = (0..scenarios.len()).collect();
        Ok(BatchEnv {
            world,
            mp: MoveParams::default(),
            cp: CombatParams::default(),
            hb: combat::default_hitboxes(),
            sp: SimParams::default(),
            rc: RewardCoef::default(),
            bp: BotParams::default(),
            scenarios,
            allowed,
            weapons,
            weapon_ids,
            envs,
            seed,
            pmax,
            nav: OnceLock::new(),
            ext_slot: vec![None; num_envs],
        })
    }

    /// For each env: the point the ego should walk toward to reach its nearest living enemy
    /// along the walk graph (`lookahead` edges ahead), written as `[B, 3]`. Falls back to the
    /// enemy's position when either is off the graph, and to the ego's own position when no
    /// enemy is alive. Uses true enemy positions: for scripted teachers and shaping only.
    pub fn ego_waypoints(&self, lookahead: usize, out: &mut [f32]) {
        let nav = self.nav();
        self.envs.par_iter().zip(out.par_chunks_mut(3)).for_each(|(e, o)| {
            let ego = &e.players[0];
            let mut goal: Option<V3> = None;
            let mut best = f32::MAX;
            for j in 1..e.n {
                let q = &e.players[j];
                if q.alive && q.team != ego.team {
                    let d = (q.mv.pos - ego.mv.pos).len();
                    if d < best {
                        best = d;
                        goal = Some(q.mv.pos);
                    }
                }
            }
            let w = match goal {
                Some(g) => nav.waypoint(ego.mv.pos, g, lookahead).unwrap_or(g),
                None => ego.mv.pos,
            };
            o.copy_from_slice(&w.to_array());
        });
    }

    /// Walk point and look point (`Nav::route`) from the player in `slot` of each env toward
    /// its nearest living enemy (or, with `legal`, toward its `legal_goal`), `[B, 3]` each.
    /// With no path both are the goal's position;
    /// with no enemy (or an empty or dead slot), the player's own.
    pub fn slot_routes(&self, slot: usize, legal: bool, lookahead: usize, look_nodes: usize, walk: &mut [f32], look: &mut [f32]) {
        self.envs.par_iter().zip(walk.par_chunks_mut(3)).zip(look.par_chunks_mut(3)).for_each(|((e, w), l)| {
            let (wp, lp) = self.route_of(e, slot, legal, lookahead, look_nodes);
            w.copy_from_slice(&wp.to_array());
            l.copy_from_slice(&lp.to_array());
        });
    }

    /// `slot_routes` for one env (through the chain cache when `route_cache` is on).
    fn route_of(&self, e: &Env, slot: usize, legal: bool, lookahead: usize, look_nodes: usize) -> (V3, V3) {
        let me = &e.players[slot.min(e.players.len() - 1)];
        let goal = if legal {
            self.legal_goal(e, slot)
        } else {
            (0..e.n)
                .map(|j| &e.players[j])
                .filter(|q| slot < e.n && me.alive && q.alive && q.team != me.team)
                .map(|q| q.mv.pos)
                .min_by(|a, b| (*a - me.mv.pos).len().total_cmp(&(*b - me.mv.pos).len()))
        };
        match goal {
            Some(g) => self.route_for(e, slot.min(MAXP - 1), legal, me.mv.pos, g, lookahead, look_nodes).unwrap_or((g, g)),
            None => (me.mv.pos, me.mv.pos),
        }
    }

    /// Scripted teacher actions (`script::act`, versions 1-4) for every (env, slot) whose
    /// `version` (`[B, P]`) is above 0, from the `players` buffer this env last wrote, with
    /// routes and aim points as `scripted_action_for_slot` gets them (`slot_routes` with 3
    /// edges of lookahead, 48 look nodes, `legal` from version 3; `slot_aim_points` from the
    /// head). `moves`, `hold_fire` and `target_rank` (`[B, P]`) are the options. Writes
    /// `d_pitch`, `d_yaw` (`[B, P]`) and `buttons` (`[B, P, NUM_BUTTONS]`, 0/1) for those
    /// entries only.
    #[allow(clippy::too_many_arguments)]
    pub fn scripted_actions(
        &self, players: &[f32], version: &[u8], moves: &[i64], hold_fire: &[u8], target_rank: &[i64], bins: &script::Bins,
        d_pitch: &mut [f32], d_yaw: &mut [f32], buttons: &mut [u8],
    ) {
        let p = self.pmax;
        let rows = players.par_chunks(p * PLAYER_FEATS).zip(d_pitch.par_chunks_mut(p)).zip(d_yaw.par_chunks_mut(p)).zip(buttons.par_chunks_mut(p * NUM_BUTTONS));
        self.envs.par_iter().zip(rows).enumerate().for_each(|(b, (e, (((pl_true, dp), dy), bt)))| {
            let mut aim = [f32::NAN; MAXP * 3];
            let mut seen = [0.0f32; MAXP * PLAYER_FEATS];
            for s in 0..p {
                let v = version[b * p + s];
                if v == 0 {
                    continue;
                }
                let (walk, look) = self.route_of(e, s, v >= 3, 3, 48);
                // Schema 7: the executor acts on what this player perceives.
                let pl: &[f32] = if self.sp.perceive {
                    seen[..p * PLAYER_FEATS].copy_from_slice(pl_true);
                    self.perceived_picture(e, s, &mut seen[..p * PLAYER_FEATS], &mut aim[..p * 3]);
                    &seen[..p * PLAYER_FEATS]
                } else {
                    if v >= 2 {
                        self.aim_points_of(e, s, 0, &mut aim[..p * 3]);
                    }
                    pl_true
                };
                let opts = script::Opts { mv: moves[b * p + s], hold_fire: hold_fire[b * p + s] != 0, target_rank: target_rank[b * p + s] };
                let (pitch, yaw, mut keys) = script::act(pl, p, s, v, walk, look, &aim[..p * 3], opts, bins);
                if self.bomb_can_use(e, s) && opts.mv <= script::MOVE_STOP && script::in_view_count(pl, p, s) == 0 {
                    // Plant or defuse: stand still and hold `use` (`scripted_action_for_slot`).
                    keys[..4].fill(false);
                    keys[BTN_FIRE] = false;
                    keys[BTN_USE] = true;
                }
                dp[s] = pitch;
                dy[s] = yaw;
                for (o, k) in bt[s * NUM_BUTTONS..(s + 1) * NUM_BUTTONS].iter_mut().zip(keys) {
                    *o = k as u8;
                }
            }
        });
    }

    /// Rebuild the hitbox set from the extracted pose and the current `arm_radius_scale`.
    pub fn refresh_hitboxes(&mut self) {
        let mut hb = combat::default_hitboxes();
        for set in [&mut hb.stand, &mut hb.crouch] {
            for c in set.iter_mut() {
                if c.hitgroup == 4 || c.hitgroup == 5 {
                    c.radius *= self.sp.arm_radius_scale;
                }
            }
        }
        self.hb = hb;
    }

    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }
    /// Give env `b` the scenario of a live episode (`observe_external` / `observe_detections`
    /// only; `reset` never draws it): the spawns feed the legal goal's fallbacks, and the
    /// sites each team plays for (0 = the rule `reset` uses: the Ts take the site the carrier
    /// spawns in, else A; CTs A).
    pub fn set_episode_scenario(&mut self, b: usize, sc: Scenario, t_site: u8, ct_site: u8) -> Result<(), String> {
        if b >= self.envs.len() {
            return Err(format!("env {b} out of range"));
        }
        if sc.spawns.is_empty() || sc.spawns.len() > self.pmax {
            return Err(format!("need 1 to {} spawns", self.pmax));
        }
        let carrier_site = (sc.bomb_carrier >= 0)
            .then(|| sc.spawns.get(sc.bomb_carrier as usize).map(|s| bomb::site_at(s.pos)))
            .flatten()
            .filter(|&s| s != bomb::SITE_NONE);
        let idx = match self.ext_slot[b] {
            Some(i) => {
                self.scenarios[i] = sc;
                i
            }
            None => {
                self.scenarios.push(sc);
                self.ext_slot[b] = Some(self.scenarios.len() - 1);
                self.scenarios.len() - 1
            }
        };
        let e = &mut self.envs[b];
        e.scenario = idx;
        e.team_site = [
            if t_site != 0 { t_site } else { carrier_site.unwrap_or(bomb::SITE_A) },
            if ct_site != 0 { ct_site } else { bomb::SITE_A },
        ];
        Ok(())
    }

    pub fn num_scenarios(&self) -> usize {
        self.scenarios.len()
    }
    pub fn obs_dim(&self) -> usize {
        obs_dim(self.pmax) + if self.sp.obs_bomb { OBS_BOMB } else { 0 }
    }

    /// Build observations for externally supplied state (a live game snapshot) instead of
    /// simulated state. `players` is `[B, P, PLAYER_FEATS]` in the same layout `step` writes
    /// (slot 0 = ego; active, team, alive, health, armor, helmet, pos, vel, pitch, yaw,
    /// grounded, duck, weapon, clip, reserve, reloading and shots-fired are read; the rest
    /// is ignored). `meta` is `[B, 3]` = (episode step, step limit, 1 to start a new episode
    /// and clear the team's last-seen memory). Line of sight, spotting and the last-seen
    /// memory are computed with the simulator's own rules on its own map geometry.
    pub fn observe_external(&mut self, players: &[f32], meta: &[f32], obs: &mut [f32]) {
        let pmax = self.pmax;
        let od = self.obs_dim();
        let mut envs = std::mem::take(&mut self.envs);
        {
            let this = &*self;
            (
                envs.par_iter_mut(),
                players.par_chunks(pmax * PLAYER_FEATS),
                meta.par_chunks(3),
                obs.par_chunks_mut(pmax * od),
            )
                .into_par_iter()
                .with_min_len(8)
                .for_each(|(e, rows, m, o)| {
                    this.load_external(e, rows, m);
                    this.update_visibility(e);
                    this.update_heard(e);
                    this.write_obs(e, o);
                });
        }
        self.envs = envs;
    }

    /// Externally supplied state into env `e` (`observe_external` / `observe_detections`).
    fn load_external(&self, e: &mut Env, rows: &[f32], m: &[f32]) {
        if m[2] != 0.0 {
            e.seen_time = [[-1.0; MAXP]; 2];
            e.seen_pos = [[V3::ZERO; MAXP]; 2];
            e.heard_time = [[-1.0; MAXP]; MAXP];
            e.goal_cutoff = [-1.0; MAXP];
            e.goal_stage = [0; MAXP];
            e.pseen_time = [[-1.0; MAXP]; MAXP];
            e.pnow = [[None; MAXP]; MAXP];
        }
        e.step = m[0].max(0.0) as u32;
        e.tick = e.step as u64 * self.sp.ticks_per_step as u64;
        e.ext_max_steps = m[1].max(1.0) as u32;
        let mut n = 0;
        for i in 0..self.pmax {
            let r = &rows[i * PLAYER_FEATS..(i + 1) * PLAYER_FEATS];
            let p = &mut e.players[i];
            *p = blank_player();
            if r[PF_ACTIVE] == 0.0 {
                continue;
            }
            n = i + 1;
            p.active = true;
            p.team = r[PF_TEAM] as u8;
            p.alive = r[PF_ALIVE] != 0.0;
            p.health = r[PF_HEALTH];
            p.armor = r[PF_ARMOR] as i32;
            p.helmet = r[PF_HELMET] != 0.0;
            p.mv.pos = v3(r[PF_POS], r[PF_POS + 1], r[PF_POS + 2]);
            p.mv.vel = v3(r[PF_VEL], r[PF_VEL + 1], r[PF_VEL + 2]);
            p.pitch = r[PF_PITCH];
            p.yaw = r[PF_YAW];
            p.mv.on_ground = r[PF_GROUNDED] != 0.0;
            p.mv.duck_amount = r[PF_DUCK].clamp(0.0, 1.0);
            // Unknown weapons fall back to the first registered rifle.
            p.wtab = self.weapon_ids.iter().position(|&w| w == r[PF_WEAPON] as u16).unwrap_or(0);
            p.ws.clip = r[PF_CLIP] as i32;
            p.ws.reserve = r[PF_RESERVE] as i32;
            p.ws.reloading = r[PF_RELOADING] != 0.0;
            p.shots_step = r[PF_SHOTS_FIRED] as u32;
            p.buttons[BTN_WALK] = r[PF_WALK_HELD] != 0.0;
            p.bomb_progress = r[PF_BOMB_PROGRESS].max(0.0);
            p.is_bot = i != 0;
        }
        e.n = n;
    }

    /// The live entry point of schema 7 (`docs/sim_live_interface.md`, needs `perceive`):
    /// observations from the game vector plus the ego's perceived detections, through the
    /// same projection, association and memory the sim's error model uses.
    /// - `players` `[B, P, PLAYER_FEATS]` as for `observe_external`: the ego (slot 0, its
    ///   pitch/yaw = the angles the frame was rendered with) and teammates from the game;
    ///   enemy rows need team and alive, and their position only where `spotted` is set.
    /// - `meta` `[B, 3]` as for `observe_external`.
    /// - `dets` `[B, MAX_DETS, 5]`: (yaw offset °, pitch offset ° of the aim point from the
    ///   crosshair, distance u, height u (unused), confidence); rows with a NaN yaw or a
    ///   confidence below `conf_min` are ignored.
    /// - `spotted` `[B, P]`: the radar's spotted-by mask per enemy slot (0 = not on the radar).
    /// - `bomb` `[B, 8]`: state code (`Bomb::code`), carrier slot, x, y, z, site, seconds since
    ///   the plant, 1 if this player's radar shows the bomb.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_detections(&mut self, players: &[f32], meta: &[f32], dets: &[f32], spotted: &[u32], bomb_in: &[f32], conf_min: f32, obs: &mut [f32]) {
        let pmax = self.pmax;
        let od = self.obs_dim();
        let mut envs = std::mem::take(&mut self.envs);
        {
            let this = &*self;
            (
                envs.par_iter_mut(),
                players.par_chunks(pmax * PLAYER_FEATS),
                meta.par_chunks(3),
                dets.par_chunks(MAX_DETS * 5),
                spotted.par_chunks(pmax),
                bomb_in.par_chunks(8),
                obs.par_chunks_mut(pmax * od),
            )
                .into_par_iter()
                .for_each(|(e, rows, m, d, sp, bm, o)| {
                    this.load_external(e, rows, m);
                    let now = e.tick as f32 * this.sp.tick_dt;
                    // The radar: spotted enemies at the position the game reports.
                    e.radar_on = true;
                    for j in 0..e.n {
                        e.players[j].spotted_by = sp[j];
                        if sp[j] != 0 && e.players[j].alive {
                            let t = team_idx(e.players[0].team);
                            e.seen_time[t][j] = now;
                            e.seen_pos[t][j] = e.players[j].mv.pos;
                        }
                    }
                    e.bomb = match bm[0] as i32 {
                        1 => Bomb::Carried((bm[1].max(0.0) as usize).min(pmax - 1)),
                        2 => Bomb::Dropped(v3(bm[2], bm[3], bm[4])),
                        3 => Bomb::Planted { pos: v3(bm[2], bm[3], bm[4]), site: bm[5] as u8, at: now - bm[6].max(0.0) },
                        4 => Bomb::Defused,
                        5 => Bomb::Exploded,
                        _ => Bomb::Absent,
                    };
                    e.bomb_seen_ct = bm[7] != 0.0;
                    // The ego's detections: offsets from its view to a world aim point.
                    let me = e.players[0];
                    let eye = this.eye(&me);
                    let mut list = [None; MAX_DETS];
                    for (i, row) in d.chunks(5).enumerate() {
                        if row[0].is_finite() && row[4] >= conf_min && row[2].is_finite() {
                            let (dir, _, _) = angle_vectors(me.pitch + row[1], me.yaw + row[0]);
                            list[i] = Some(Det { aim: eye + dir * row[2], dist: row[2] });
                        }
                    }
                    e.pnow = [[None; MAXP]; MAXP];
                    if me.alive {
                        this.ingest(e, 0, &list, now);
                    }
                    this.write_obs(e, o);
                });
        }
        self.envs = envs;
    }

    /// Make `observe_external` resolve every standard item id to its own max speed and clip
    /// size instead of the first scenario rifle. Appends to the weapon table, so the indices
    /// of the scenario weapons do not move; nothing changes until this is called.
    pub fn register_obs_weapons(&mut self) {
        for def in combat::WEAPONS.iter().chain(combat::OBS_ONLY_WEAPONS.iter()) {
            if !self.weapon_ids.contains(&def.item_id) {
                self.weapon_ids.push(def.item_id);
                self.weapons.push(WeaponEntry { def, table: combat::recoil_table(def) });
            }
        }
    }

    /// Item ids `observe_external` resolves exactly (others fall back to the first one).
    pub fn weapon_ids(&self) -> &[u16] {
        &self.weapon_ids
    }

    /// Per env and slot, the masks the last `step`/`observe_external` computed, flat
    /// `[B, P, 2]`: (line-of-sight mask: bit j = this player has line of sight to slot j,
    /// no view cone; spotted-by mask: bit i = slot i has this player in sight and in its cone).
    pub fn visibility_masks(&self, out: &mut [i32]) {
        for (e, o) in self.envs.iter().zip(out.chunks_mut(self.pmax * 2)) {
            for i in 0..self.pmax {
                o[i * 2] = e.players[i].los as i32;
                o[i * 2 + 1] = e.players[i].spotted_by as i32;
            }
        }
    }

    /// Restart every env's episode counter from `seed` and reset all envs.
    pub fn reset_all(&mut self, seed: u64, out: &mut StepOut) {
        self.seed = seed;
        for e in self.envs.iter_mut() {
            e.episode = 0;
            e.rng_ctr = 0;
        }
        let pmax = self.pmax;
        let od = self.obs_dim();
        let mut envs = std::mem::take(&mut self.envs);
        {
            let this = &*self;
            (
                envs.par_iter_mut(),
                out.players.par_chunks_mut(pmax * PLAYER_FEATS),
                out.globals.par_chunks_mut(GLOBAL_FEATS),
                out.events.par_chunks_mut(MAX_EVENTS * EVENT_FIELDS),
                out.n_events.par_iter_mut(),
                out.reward.par_chunks_mut(pmax),
                out.terminated.par_iter_mut(),
                out.truncated.par_iter_mut(),
                out.obs.par_chunks_mut(pmax * od),
            )
                .into_par_iter()
                .with_min_len(8)
                .for_each(|(e, players, globals, events, n_events, reward, term, trunc, obs)| {
                    this.reset_env(e);
                    e.phi = if this.sp.nav_shaping_coef != 0.0 { this.potential(e) } else { 0.0 };
                    events.fill(0.0);
                    *n_events = 0;
                    reward.fill(0.0);
                    *term = 0;
                    *trunc = 0;
                    this.write_state(e, players, globals, obs);
                });
        }
        self.envs = envs;
    }

    pub fn step(&mut self, act: &Actions, out: &mut StepOut) {
        let pmax = self.pmax;
        let od = self.obs_dim();
        let mut envs = std::mem::take(&mut self.envs);
        {
            let this = &*self;
            (
                envs.par_iter_mut(),
                act.d_pitch.par_chunks(pmax),
                act.d_yaw.par_chunks(pmax),
                act.buttons.par_chunks(pmax * NUM_BUTTONS),
                act.controlled.par_chunks(pmax),
                out.players.par_chunks_mut(pmax * PLAYER_FEATS),
                out.globals.par_chunks_mut(GLOBAL_FEATS),
                out.events.par_chunks_mut(MAX_EVENTS * EVENT_FIELDS),
                out.n_events.par_iter_mut(),
                out.reward.par_chunks_mut(pmax),
                (out.terminated.par_iter_mut(), out.truncated.par_iter_mut()),
                out.obs.par_chunks_mut(pmax * od),
            )
                .into_par_iter()
                .with_min_len(8)
                .for_each(
                    |(e, d_pitch, d_yaw, buttons, controlled, players, globals, events, n_events, reward, (term, trunc), obs)| {
                        this.step_env(e, d_pitch, d_yaw, buttons, controlled);
                        // Events, rewards and done flags describe the step just taken.
                        events.fill(0.0);
                        let ne = e.events.len().min(MAX_EVENTS);
                        for (k, ev) in e.events.iter().take(ne).enumerate() {
                            events[k * EVENT_FIELDS..(k + 1) * EVENT_FIELDS].copy_from_slice(ev);
                        }
                        *n_events = ne as i32;
                        this.rewards(e, reward);
                        let ego = &e.players[0];
                        let ego_died = this.sp.terminate_on_ego_death && !ego.alive;
                        let terminated = e.round_over || ego_died;
                        let truncated = !terminated && e.step >= this.scenarios[e.scenario].max_steps && !e.bomb.is_planted();
                        *term = terminated as u8;
                        *trunc = truncated as u8;
                        if truncated {
                            reward[0] += this.sp.timeout_penalty;
                        }
                        if this.sp.nav_shaping_coef != 0.0 {
                            // Terminal states have potential 0; a time-limit cut is not terminal.
                            let phi_next = if terminated { 0.0 } else { this.potential(e) };
                            reward[0] += this.sp.nav_shaping_coef * (this.sp.nav_shaping_gamma * phi_next - e.phi);
                            e.phi = phi_next;
                        }
                        if (terminated || truncated) && this.sp.auto_reset {
                            let dropped = e.events_dropped;
                            this.reset_env(e);
                            if this.sp.nav_shaping_coef != 0.0 {
                                e.phi = this.potential(e);
                            }
                            this.write_state(e, players, globals, obs);
                            globals[GF_EVENTS_DROPPED] = dropped as f32;
                        } else {
                            this.write_state(e, players, globals, obs);
                        }
                    },
                );
        }
        self.envs = envs;
    }

    fn nav(&self) -> &Nav {
        self.nav.get_or_init(|| {
            let seeds: Vec<V3> = self.scenarios.iter().flat_map(|s| s.spawns.iter().map(|sp| sp.pos)).collect();
            Nav::build(&self.world, &seeds)
        })
    }

    /// Shaping potential for the ego: minus the capped walking distance to the nearest living enemy.
    fn potential(&self, e: &Env) -> f32 {
        let ego = &e.players[0];
        if !ego.alive {
            return 0.0;
        }
        let cap = self.sp.nav_shaping_cap;
        let mut best = cap;
        let nav = self.nav();
        for j in 1..e.n {
            let q = &e.players[j];
            if q.alive && q.team != ego.team {
                // Off the graph (mid-jump, on a box): fall back to the straight-line distance.
                let d = nav.distance(ego.mv.pos, q.mv.pos).unwrap_or_else(|| (q.mv.pos - ego.mv.pos).len());
                best = best.min(d);
            }
        }
        -best
    }

    fn uniform(&self, e: &mut Env, stream: u64) -> f32 {
        let c = e.rng_ctr;
        e.rng_ctr += 1;
        rng::uniform(self.seed, e.id, stream, c)
    }

    fn reset_env(&self, e: &mut Env) {
        e.episode += 1;
        let pick = self.uniform(e, STREAM_RESET);
        let k = ((pick * self.allowed.len() as f32) as usize).min(self.allowed.len() - 1);
        e.scenario = self.allowed[k];
        let sc = &self.scenarios[e.scenario];
        e.n = sc.spawns.len();
        e.step = 0;
        e.tick = 0;
        e.round_over = false;
        e.winner = 0;
        e.events.clear();
        e.events_dropped = 0;
        e.ext_max_steps = 0;
        e.dmg = [[0.0; MAXP]; MAXP];
        e.seen_time = [[-1.0; MAXP]; 2];
        e.seen_pos = [[V3::ZERO; MAXP]; 2];
        e.heard_time = [[-1.0; MAXP]; MAXP];
        e.goal_cutoff = [-1.0; MAXP];
        e.goal_stage = [0; MAXP];
        for i in 0..MAXP {
            e.players[i] = blank_player();
        }
        for (i, s) in sc.spawns.iter().enumerate() {
            let mut pos = s.pos;
            let mut yaw = s.yaw;
            if self.sp.spawn_jitter_pos > 0.0 {
                pos.x += (self.uniform(e, STREAM_RESET) * 2.0 - 1.0) * self.sp.spawn_jitter_pos;
                pos.y += (self.uniform(e, STREAM_RESET) * 2.0 - 1.0) * self.sp.spawn_jitter_pos;
            }
            if self.sp.spawn_jitter_yaw > 0.0 {
                yaw += (self.uniform(e, STREAM_RESET) * 2.0 - 1.0) * self.sp.spawn_jitter_yaw;
            }
            let wtab = self.weapon_ids.iter().position(|&w| w == s.weapon_id).expect("weapon registered in new()");
            let p = &mut e.players[i];
            p.active = true;
            p.team = s.team;
            p.alive = true;
            p.health = s.health;
            p.armor = self.sp.spawn_armor;
            p.helmet = self.sp.spawn_helmet;
            // A spawn point may graze a wall or clip brush (the hull is 32 wide). The game pushes
            // the player out sideways; do the same rather than letting `settle` lift it over the
            // obstacle: take the nearest free spot within 24 u horizontally.
            let (mins, maxs) = movement::hull(&self.mp, 0.0);
            let lift = v3(0.0, 0.0, 0.5);
            if self.world.box_overlaps(pos + lift, mins, maxs, crate::world::BLOCK_PLAYER) {
                'nudge: for r in [2.0f32, 4.0, 8.0, 12.0, 16.0, 24.0] {
                    for k in 0..8 {
                        let a = k as f32 * std::f32::consts::FRAC_PI_4;
                        let cand = pos + v3(a.cos() * r, a.sin() * r, 0.0);
                        if !self.world.box_overlaps(cand + lift, mins, maxs, crate::world::BLOCK_PLAYER) {
                            pos = cand;
                            break 'nudge;
                        }
                    }
                }
            }
            p.mv = MoveState::spawn(pos);
            movement::settle(&self.world, &self.mp, &mut p.mv);
            p.pitch = s.pitch.clamp(-89.0, 89.0);
            p.yaw = wrap_deg(yaw);
            p.wtab = wtab;
            p.ws = WeaponState::new(self.weapons[wtab].def);
            if self.sp.spawn_deploy {
                // The scenario hands out the weapon at reset, so it is still being drawn.
                combat::deploy(self.weapons[wtab].def, &mut p.ws, 0.0);
            }
            p.is_bot = i != 0;
            p.has_defuser = sc.defusers & (1 << i) != 0;
        }
        e.bomb_seen_ct = false;
        if self.sp.bomb {
            for t in 0..2 {
                e.team_site[t] = if self.uniform(e, STREAM_RESET) < 0.5 { bomb::SITE_A } else { bomb::SITE_B };
            }
            if sc.bomb_carrier >= 0 && (sc.bomb_carrier as usize) < e.n {
                let here = bomb::site_at(e.players[sc.bomb_carrier as usize].mv.pos);
                if here != bomb::SITE_NONE {
                    e.team_site[0] = here;
                }
            }
        }
        e.bomb = if self.sp.bomb && sc.bomb_carrier >= 0 && (sc.bomb_carrier as usize) < e.n {
            Bomb::Carried(sc.bomb_carrier as usize)
        } else {
            Bomb::Absent
        };
        e.pnow = [[None; MAXP]; MAXP];
        e.pseen_time = [[-1.0; MAXP]; MAXP];
        e.pending = [[None; MAX_DETS]; MAXP];
        e.pinview = [[false; MAXP]; MAXP];
        e.pmissed = [[false; MAXP]; MAXP];
        e.pfp = [None; MAXP];
        e.radar_on = self.sp.radar_spots;
        if self.sp.perceive && self.sp.radar_spots && self.sp.radar_dropout > 0.0 {
            e.radar_on = self.uniform(e, STREAM_PERC) >= self.sp.radar_dropout;
        }
        self.update_visibility(e);
        if self.sp.perceive {
            self.perceive_step(e);
        }
    }

    fn eye(&self, p: &Player) -> V3 {
        p.mv.pos + v3(0.0, 0.0, movement::eye_height(&self.mp, p.mv.duck_amount))
    }

    fn push_event(e: &mut Env, ev: [f32; EVENT_FIELDS]) {
        if e.events.len() < MAX_EVENTS {
            e.events.push(ev);
        } else {
            e.events_dropped += 1;
        }
    }

    fn step_env(&self, e: &mut Env, d_pitch: &[f32], d_yaw: &[f32], buttons: &[u8], controlled: &[u8]) {
        e.events.clear();
        let n = e.n;
        let dt = self.sp.tick_dt;
        let step_dt = dt * self.sp.ticks_per_step as f32;

        // Decide every slot's action for this step: provided, or scripted.
        let mut act_pitch = [0.0f32; MAXP];
        let mut act_yaw = [0.0f32; MAXP];
        let mut act_btn = [[false; NUM_BUTTONS]; MAXP];
        for i in 0..n {
            e.players[i].shots_step = 0;
            if !e.players[i].alive {
                continue;
            }
            if controlled[i] != 0 {
                e.players[i].is_bot = false;
                act_pitch[i] = if d_pitch[i].is_finite() { d_pitch[i] } else { 0.0 };
                act_yaw[i] = if d_yaw[i].is_finite() { d_yaw[i] } else { 0.0 };
                for b in 0..NUM_BUTTONS {
                    act_btn[i][b] = buttons[i * NUM_BUTTONS + b] != 0;
                }
            } else {
                e.players[i].is_bot = true;
                let (dp, dy, btn) = self.bot_act(e, i, step_dt);
                act_pitch[i] = dp;
                act_yaw[i] = dy;
                act_btn[i] = btn;
            }
        }

        for t in 0..self.sp.ticks_per_step {
            let now = e.tick as f32 * dt;
            // Inputs and movement.
            for i in 0..n {
                if t == self.sp.key_delay_ticks.min(self.sp.ticks_per_step - 1) && e.players[i].alive {
                    e.players[i].buttons = act_btn[i];
                }
            }
            // Planting or defusing pins a player: no movement, no fire (see `crate::bomb`).
            let mut pinned = [false; MAXP];
            if self.sp.bomb {
                for (i, pin) in pinned.iter_mut().enumerate().take(n) {
                    *pin = self.bomb_pinned(e, i);
                }
            }
            for i in 0..n {
                let p = &mut e.players[i];
                if !p.alive {
                    continue;
                }
                if t == self.sp.mouse_delay_ticks.min(self.sp.ticks_per_step - 1) {
                    // The bridge sends whole mouse counts and carries the remainder.
                    let c = self.sp.mouse_count_deg;
                    let fy = act_yaw[i] / c + p.mouse_rem[0];
                    let fp = act_pitch[i] / c + p.mouse_rem[1];
                    let (ry, rp) = (fy.round(), fp.round());
                    p.mouse_rem = [fy - ry, fp - rp];
                    p.yaw = wrap_deg(p.yaw + ry * c);
                    p.pitch = (p.pitch + rp * c).clamp(-89.0, 89.0);
                }
                let b = &p.buttons;
                let free = !pinned[i] as i32;
                let cmd = MoveCmd {
                    forward: (free * (b[BTN_FORWARD] as i32 - b[BTN_BACK] as i32)) as f32,
                    side: (free * (b[BTN_RIGHT] as i32 - b[BTN_LEFT] as i32)) as f32,
                    jump: b[BTN_JUMP] && !pinned[i],
                    duck: b[BTN_DUCK],
                    walk: b[BTN_WALK],
                    yaw_deg: p.yaw,
                    max_speed: self.weapons[p.wtab].def.max_speed,
                };
                movement::tick(&self.world, &self.mp, &mut p.mv, &cmd, dt);
            }

            // Players block each other: push overlapping hulls apart horizontally (each moves
            // half the overlap, and only if its new spot is free of map geometry).
            for i in 0..n {
                for j in (i + 1)..n {
                    if !e.players[i].alive || !e.players[j].alive {
                        continue;
                    }
                    let (pi, pj) = (e.players[i].mv.pos, e.players[j].mv.pos);
                    let hi = 72.0 - 18.0 * e.players[i].mv.duck_amount;
                    let hj = 72.0 - 18.0 * e.players[j].mv.duck_amount;
                    if pi.z >= pj.z + hj || pj.z >= pi.z + hi {
                        continue;
                    }
                    let d = v3(pj.x - pi.x, pj.y - pi.y, 0.0);
                    let dist = d.len2d();
                    const MIN_SEP: f32 = 32.0;
                    if dist >= MIN_SEP {
                        continue;
                    }
                    let dir = if dist > 1e-3 { d * (1.0 / dist) } else { v3(1.0, 0.0, 0.0) };
                    let push = dir * (0.5 * (MIN_SEP - dist));
                    for (k, delta) in [(i, -push), (j, push)] {
                        let p = &mut e.players[k];
                        let (mins, maxs) = movement::hull(&self.mp, p.mv.duck_amount);
                        let to = p.mv.pos + delta;
                        if !self.world.box_overlaps(to, mins, maxs, crate::world::BLOCK_PLAYER) {
                            p.mv.pos = to;
                        }
                        // Lose the velocity component that drives into the other player.
                        let toward = if k == i { dir } else { -dir };
                        let vn = p.mv.vel.dot(toward);
                        if vn > 0.0 {
                            p.mv.vel -= toward * vn;
                        }
                    }
                }
            }

            // Weapons: everyone fires on the same tick state, then hits are applied.
            let mut hits: [(usize, usize, u8, f32); MAXP] = [(0, 0, 0, 0.0); MAXP];
            let mut n_hits = 0;
            for i in 0..n {
                if !e.players[i].alive {
                    continue;
                }
                let (shot, def) = {
                    let p = &mut e.players[i];
                    let w = &self.weapons[p.wtab];
                    let ctx = ShooterCtx {
                        now,
                        dt,
                        want_fire: p.buttons[BTN_FIRE] && !pinned[i],
                        want_reload: p.buttons[BTN_RELOAD],
                        on_ground: p.mv.on_ground,
                        ducking: p.mv.duck_amount >= 0.999,
                        walking: p.buttons[BTN_WALK] && !p.buttons[BTN_DUCK] && p.mv.on_ground,
                        speed_2d: p.mv.vel.len2d(),
                        vel_z: p.mv.vel.z,
                    };
                    let shot = combat::weapon_tick(w.def, &self.cp, &w.table, &mut p.ws, &ctx);
                    p.inaccuracy = combat::current_inaccuracy(w.def, &self.cp, &p.ws, &ctx);
                    (shot, w.def)
                };
                let Some(shot) = shot else { continue };
                e.players[i].shots_step += 1;
                let u = [
                    self.uniform(e, STREAM_SHOT),
                    self.uniform(e, STREAM_SHOT),
                    self.uniform(e, STREAM_SHOT),
                    self.uniform(e, STREAM_SHOT),
                ];
                let p = &e.players[i];
                let origin = self.eye(p);
                let dir = combat::shot_direction(
                    &self.cp, p.pitch, p.yaw, shot.punch_pitch, shot.punch_yaw, shot.inaccuracy, shot.spread, u,
                );
                let range = def.range;
                let wall = match self.world.ray(origin, origin + dir * range, BLOCK_BULLET) {
                    Some(h) => h.t * range,
                    None => range,
                };
                let mut best: Option<(usize, f32, u8)> = None;
                for j in 0..n {
                    let q = &e.players[j];
                    if j == i || !q.alive {
                        continue;
                    }
                    if let Some((d, hg)) =
                        combat::ray_vs_player(origin, dir, wall, q.mv.pos, q.yaw, q.mv.duck_amount, &self.hb)
                    {
                        if best.map_or(true, |(_, bd, _)| d < bd) {
                            best = Some((j, d, hg));
                        }
                    }
                }
                if let Some((j, d, hg)) = best {
                    hits[n_hits] = (i, j, hg, d);
                    n_hits += 1;
                }
            }
            for &(i, j, hg, dist) in hits.iter().take(n_hits) {
                self.apply_hit(e, i, j, hg, dist);
            }
            for i in 0..n {
                let p = &mut e.players[i];
                if p.alive {
                    p.flinch_stack = combat::recover_flinch(&self.cp, p.flinch_stack, dt);
                }
            }
            e.tick += 1;
            if self.sp.bomb {
                self.bomb_tick(e, dt);
                if e.round_over {
                    break;
                }
            }

            // Round end: a team with nobody left loses; with the bomb planted, the CTs must
            // still defuse after eliminating the Ts.
            let mut alive = [0u32; 2];
            for i in 0..n {
                if e.players[i].alive {
                    alive[team_idx(e.players[i].team)] += 1;
                }
            }
            let planted = e.bomb.is_planted();
            if alive[1] == 0 || (alive[0] == 0 && !planted) {
                e.round_over = true;
                e.winner = if alive[0] == 0 && alive[1] == 0 && !planted {
                    0
                } else if alive[1] == 0 {
                    TEAM_T
                } else if alive[0] == 0 {
                    TEAM_CT
                } else {
                    TEAM_T
                };
                let tick = e.tick as f32;
                Self::push_event(e, [EV_ROUND_END, tick, -1.0, -1.0, 0.0, 0.0, 0.0, e.winner as f32, -1.0]);
                break;
            }
        }
        e.step += 1;
        let has_bomb = !matches!(e.bomb, Bomb::Absent);
        if has_bomb && !e.round_over && !e.bomb.is_planted() && e.step >= self.scenarios[e.scenario].max_steps {
            // Round time ran out with no bomb planted: the CTs win.
            e.round_over = true;
            e.winner = TEAM_CT;
            let tick = e.tick as f32;
            Self::push_event(e, [EV_ROUND_END, tick, -1.0, -1.0, 0.0, 0.0, 0.0, TEAM_CT as f32, -1.0]);
        }
        self.update_visibility(e);
        if self.sp.perceive {
            self.perceive_step(e);
        }
        self.update_heard(e);
        self.update_goals(e);
        if self.sp.bomb && !e.bomb_seen_ct {
            if let Bomb::Dropped(pos) | Bomb::Planted { pos, .. } = e.bomb {
                e.bomb_seen_ct = (0..e.n).any(|i| e.players[i].alive && e.players[i].team == TEAM_CT && self.sees_point(&e.players[i], pos + v3(0.0, 0.0, 4.0)));
            }
        }
    }

    /// Can player `p` see world point `x`: a clear line from its eye, inside its rendered
    /// field of view and within the spotting distance?
    fn sees_point(&self, p: &Player, x: V3) -> bool {
        let eye = self.eye(p);
        let to = x - eye;
        if to.len() > self.sp.spot_max_dist {
            return false;
        }
        let yaw_err = wrap_deg(to.y.atan2(to.x).to_degrees() - p.yaw);
        let pitch_err = -(to.z.atan2(to.len2d())).to_degrees() - p.pitch;
        yaw_err.abs() <= VIEW_HALF_YAW && pitch_err.abs() <= VIEW_HALF_PITCH && self.world.ray(eye, x, BLOCK_VISION).is_none()
    }

    /// Is the player in slot `i` planting or defusing this tick (holding `use` on the ground
    /// where it counts)?
    fn bomb_pinned(&self, e: &Env, i: usize) -> bool {
        e.players[i].buttons[BTN_USE] && self.bomb_can_use(e, i)
    }

    /// One tick of the bomb: drop and pickup, plant and defuse progress, the explosion.
    fn bomb_tick(&self, e: &mut Env, dt: f32) {
        let n = e.n;
        let now = e.tick as f32 * dt;
        let tick = e.tick as f32;
        match e.bomb {
            Bomb::Carried(k) if !e.players[k].alive => {
                e.bomb = Bomb::Dropped(e.players[k].mv.pos);
                e.bomb_seen_ct = false;
            }
            Bomb::Dropped(at) => {
                let r = self.sp.pickup_range;
                if let Some(j) = (0..n).find(|&j| {
                    let q = &e.players[j];
                    q.alive && q.team == TEAM_T && v3(q.mv.pos.x - at.x, q.mv.pos.y - at.y, 0.0).len2d() <= r && (q.mv.pos.z - at.z).abs() <= 72.0
                }) {
                    e.bomb = Bomb::Carried(j);
                }
            }
            _ => {}
        }
        for i in 0..n {
            if !self.bomb_pinned(e, i) {
                e.players[i].bomb_progress = 0.0;
                continue;
            }
            e.players[i].bomb_progress += dt;
            let prog = e.players[i].bomb_progress;
            match e.bomb {
                Bomb::Carried(_) if prog >= self.sp.plant_time - 1e-4 => {
                    let pos = e.players[i].mv.pos;
                    let site = bomb::site_at(pos);
                    e.bomb = Bomb::Planted { pos, site, at: now };
                    e.bomb_seen_ct = false;
                    e.players[i].bomb_progress = 0.0;
                    Self::push_event(e, [EV_PLANT, tick, i as f32, -1.0, 0.0, 0.0, 0.0, site as f32, -1.0]);
                }
                Bomb::Planted { site, .. } => {
                    let need = if e.players[i].has_defuser { self.sp.defuse_time_kit } else { self.sp.defuse_time };
                    if prog >= need - 1e-4 {
                        e.bomb = Bomb::Defused;
                        e.round_over = true;
                        e.winner = TEAM_CT;
                        Self::push_event(e, [EV_DEFUSE, tick, i as f32, -1.0, 0.0, 0.0, 0.0, site as f32, -1.0]);
                        Self::push_event(e, [EV_ROUND_END, tick, -1.0, -1.0, 0.0, 0.0, 0.0, TEAM_CT as f32, -1.0]);
                        return;
                    }
                }
                _ => {}
            }
        }
        if let Bomb::Planted { site, at, .. } = e.bomb {
            if now - at >= self.sp.bomb_timer - 1e-4 {
                e.bomb = Bomb::Exploded;
                e.round_over = true;
                e.winner = TEAM_T;
                Self::push_event(e, [EV_EXPLODE, tick, -1.0, -1.0, 0.0, 0.0, 0.0, site as f32, -1.0]);
                Self::push_event(e, [EV_ROUND_END, tick, -1.0, -1.0, 0.0, 0.0, 0.0, TEAM_T as f32, -1.0]);
            }
        }
    }

    /// Set each scenario's bomb carrier slot (-1 none) and defuse-kit slots (bit mask).
    pub fn set_scenario_bomb(&mut self, carriers: &[i32], defusers: &[u32]) -> Result<(), String> {
        if carriers.len() != self.scenarios.len() || defusers.len() != self.scenarios.len() {
            return Err(format!("need one carrier and one kit mask per scenario ({})", self.scenarios.len()));
        }
        for (i, sc) in self.scenarios.iter_mut().enumerate() {
            let c = carriers[i];
            if c >= 0 && (c as usize >= sc.spawns.len() || sc.spawns[c as usize].team != TEAM_T) {
                return Err(format!("scenario {i}: bomb carrier slot {c} is not a T spawn"));
            }
            sc.bomb_carrier = c;
            sc.defusers = defusers[i];
        }
        Ok(())
    }

    fn apply_hit(&self, e: &mut Env, i: usize, j: usize, hitgroup: u8, dist: f32) {
        if !e.players[j].alive {
            return; // already killed by another bullet this tick
        }
        let att_def = self.weapons[e.players[i].wtab].def;
        let friendly = e.players[i].team == e.players[j].team;
        let victim_max_speed = self.weapons[e.players[j].wtab].def.max_speed;
        let tick = e.tick as f32;
        let v = &mut e.players[j];
        let (mut hp, armor_lost) = combat::compute_damage(att_def, &self.cp, dist, hitgroup, v.armor, v.helmet);
        if friendly {
            hp = (hp as f32 * self.sp.ff_damage_scale) as i32;
        }
        v.armor = (v.armor - armor_lost).max(0);
        if hp <= 0 {
            return;
        }
        v.health -= hp as f32;
        let ff = if friendly { self.sp.ff_damage_scale } else { 1.0 };
        combat::apply_tag(att_def, &self.cp, victim_max_speed, ff, &mut v.flinch_stack, &mut v.mv.vel_modifier);
        let died = v.health <= 0.0;
        if died {
            v.health = 0.0;
            v.alive = false;
            v.mv.vel = V3::ZERO;
            v.buttons = [false; NUM_BUTTONS];
        }
        e.dmg[i][j] += hp as f32;
        Self::push_event(
            e,
            [EV_HURT, tick, j as f32, i as f32, hp as f32, hitgroup as f32, att_def.item_id as f32, 0.0, -1.0],
        );
        if died {
            e.players[i].kills += if friendly { 0 } else { 1 };
            // Assist: the non-killer on the killer's side of the fight with the most damage on the victim.
            let mut assister = -1.0f32;
            let mut best = self.sp.assist_damage;
            for k in 0..e.n {
                if k != i && k != j && e.players[k].team != e.players[j].team && e.dmg[k][j] >= best {
                    best = e.dmg[k][j];
                    assister = k as f32;
                }
            }
            let headshot = (hitgroup == combat::HITGROUP_HEAD) as u8 as f32;
            Self::push_event(
                e,
                [EV_DEATH, tick, j as f32, i as f32, 0.0, hitgroup as f32, att_def.item_id as f32, headshot, assister],
            );
        }
    }

    /// Body points of `p` that a viewer can see: head, chest, knees.
    fn body_points(&self, p: &Player) -> [V3; 3] {
        body_points_at(p.mv.pos, p.mv.duck_amount)
    }

    /// `visible_point` for a batch of (eye, player) pairs: `eyes` and `feet` are flat `[N, 3]`,
    /// `duck` is `[N]`; writes the aim point (head, chest, knees, then the edge points) or NaN
    /// to `out` `[N, 3]`. For the perception model's labels, so eyes and brain share one rule.
    pub fn visible_points(&self, eyes: &[f32], feet: &[f32], duck: &[f32], out: &mut [f32]) {
        out.par_chunks_mut(3).enumerate().for_each(|(i, o)| {
            let eye = v3(eyes[3 * i], eyes[3 * i + 1], eyes[3 * i + 2]);
            let pts = body_points_at(v3(feet[3 * i], feet[3 * i + 1], feet[3 * i + 2]), duck[i]);
            let p = self.visible_point(eye, &pts);
            o.copy_from_slice(&p.map_or([f32::NAN; 3], |p| [p.x, p.y, p.z]));
        });
    }

    /// The first of a player's body points (`body_points`) in clear sight from `eye`: head,
    /// chest, knees, then points on the body's edge. None = not in line of sight.
    fn visible_point(&self, eye: V3, pts: &[V3; 3]) -> Option<V3> {
        if let Some(&pt) = pts.iter().find(|&&pt| !self.world.occluded(eye, pt, BLOCK_VISION)) {
            return Some(pt);
        }
        let to = pts[1] - eye;
        if to.len() <= 1.0 {
            return None;
        }
        // Partial exposure at a wall edge: a shoulder or the side of the head shows although
        // the body's centre line is hidden. In live duels 97% of the cases the game called
        // visible and the centre line missed had such a point clear.
        let side = v3(-to.y, to.x, 0.0).normalized();
        [(1usize, 12.0f32), (1, -12.0), (0, 8.0), (0, -8.0), (2, 12.0), (2, -12.0)]
            .iter()
            .map(|&(k, off)| pts[k] + side * off)
            .find(|&pt| !self.world.occluded(eye, pt, BLOCK_VISION))
    }

    /// Where the player in `slot` can aim at each other player: body point `first` (0 head,
    /// 1 chest, 2 knees) when it is in clear sight, else the first one that is
    /// (`visible_point`), flat `[B, P, 3]`; NaN for a slot that is not a living enemy in sight.
    pub fn slot_aim_points(&self, slot: usize, first: usize, out: &mut [f32]) {
        self.envs.par_iter().zip(out.par_chunks_mut(self.pmax * 3)).for_each(|(e, o)| self.aim_points_of(e, slot, first, o));
    }

    /// `slot_aim_points` for one env.
    fn aim_points_of(&self, e: &Env, slot: usize, first: usize, o: &mut [f32]) {
        o.fill(f32::NAN);
        if slot >= e.n || !e.players[slot].alive {
            return;
        }
        if self.sp.perceive {
            for j in 0..e.n {
                if let Some(d) = e.pnow[slot][j] {
                    o[j * 3..j * 3 + 3].copy_from_slice(&d.aim.to_array());
                }
            }
            return;
        }
        let me = &e.players[slot];
        let eye = self.eye(me);
        for j in 0..e.n {
            let q = &e.players[j];
            if j != slot && q.alive && q.team != me.team && (self.body_points(q)[1] - eye).len() <= self.sp.spot_max_dist {
                let pts = self.body_points(q);
                let want = pts[first.min(2)];
                let seen = if self.world.occluded(eye, want, BLOCK_VISION) { self.visible_point(eye, &pts) } else { Some(want) };
                if let Some(pt) = seen {
                    o[j * 3..j * 3 + 3].copy_from_slice(&pt.to_array());
                }
            }
        }
    }

    /// Recompute line of sight between enemies, the `spotted_by` masks and team memory.
    fn update_visibility(&self, e: &mut Env) {
        let n = e.n;
        let now = e.tick as f32 * self.sp.tick_dt;
        let cos_fov = self.sp.spot_fov_half_deg.to_radians().cos();
        for i in 0..n {
            e.players[i].los = 0;
            e.players[i].spotted_by = 0;
        }
        for i in 0..n {
            if !e.players[i].alive {
                continue;
            }
            let eye = self.eye(&e.players[i]);
            let (fwd, _, _) = angle_vectors(e.players[i].pitch, e.players[i].yaw);
            for j in 0..n {
                if j == i || !e.players[j].alive || e.players[j].team == e.players[i].team {
                    continue;
                }
                let pts = self.body_points(&e.players[j]);
                let to = pts[1] - eye;
                let dist = to.len();
                if dist > self.sp.spot_max_dist {
                    continue;
                }
                if self.visible_point(eye, &pts).is_none() {
                    continue;
                }
                e.players[i].los |= 1 << j;
                if dist < 1.0 || fwd.dot(to) / dist >= cos_fov {
                    e.players[j].spotted_by |= 1 << i;
                    let t = team_idx(e.players[i].team);
                    e.seen_time[t][j] = now;
                    e.seen_pos[t][j] = e.players[j].mv.pos;
                }
            }
        }
    }

    /// Sound cue from enemy `q` as heard by `me`: (bearing sector, footsteps range band,
    /// gunfire range band). Footsteps need a running player on the ground inside the step
    /// radius; gunfire needs a shot this step inside the shot radius.
    fn sound_cue(&self, me: &Player, q: &Player) -> (usize, Option<usize>, Option<usize>) {
        let to = q.mv.pos - me.mv.pos;
        let d = to.len();
        let b = wrap_deg(to.y.atan2(to.x).to_degrees() - me.yaw) + 180.0;
        let sector = ((b / (360.0 / SOUND_SECTORS as f32)) as usize).min(SOUND_SECTORS - 1);
        let qw = self.weapons[q.wtab].def;
        let running = q.mv.on_ground && q.mv.vel.len2d() > 0.52 * qw.max_speed + 1.0 && !q.buttons[BTN_WALK];
        let band = |r: f32| ((d / r * SOUND_RANGES as f32) as usize).min(SOUND_RANGES - 1);
        let steps = (running && d <= self.sp.hear_step_radius).then(|| band(self.sp.hear_step_radius));
        let shots = (q.shots_step > 0 && d <= self.sp.hear_shot_radius).then(|| band(self.sp.hear_shot_radius));
        (sector, steps, shots)
    }

    /// Record where each living player last heard each enemy, from this step's cues. The
    /// stored position is what the quantised cue says (sector centre, range band centre),
    /// not the enemy's true position.
    /// `Nav::route` for player `slot` toward a goal of the given kind (`legal`: its legal goal,
    /// else the nearest enemy's position), through the env's chain cache when `route_cache` is on.
    #[allow(clippy::too_many_arguments)]
    fn route_for(&self, e: &Env, slot: usize, legal: bool, from: V3, to: V3, lookahead: usize, look_nodes: usize) -> Option<(V3, V3)> {
        if !self.sp.route_cache {
            return self.nav().route(&self.world, from, to, lookahead, look_nodes);
        }
        let mut cache = e.route_cache.lock().unwrap_or_else(|p| p.into_inner());
        self.nav().route_cached(&self.world, from, to, lookahead, look_nodes, &mut cache[slot * 2 + legal as usize])
    }

    /// Enemy `q` as it is on `me`'s own screen: (yaw error, pitch error, distance) from the
    /// view to the first body point of `q` in clear sight (`visible_point`), or None when no
    /// point is in sight or that point is outside the rendered field of view. The same test
    /// the scripted teacher (version 2 on) uses to call an enemy in view.
    fn own_view_aim(&self, me: &Player, q: &Player) -> Option<(f32, f32, f32)> {
        let eye = self.eye(me);
        let pts = self.body_points(q);
        if (pts[1] - eye).len() > self.sp.spot_max_dist {
            return None;
        }
        let to = self.visible_point(eye, &pts)? - eye;
        let yaw_err = wrap_deg(to.y.atan2(to.x).to_degrees() - me.yaw);
        let pitch_err = -(to.z.atan2(to.len2d())).to_degrees() - me.pitch;
        (yaw_err.abs() <= VIEW_HALF_YAW && pitch_err.abs() <= VIEW_HALF_PITCH).then_some((yaw_err, pitch_err, to.len()))
    }

    /// Where player `k` is heading, from what a player knows: the most recent position at
    /// which its team saw, or it heard, a living enemy (unless that spot was already walked
    /// to and found empty); else the scenario's enemy spawn points in slot order and then
    /// `MAP_POINTS`, moving on each time one is reached. None for a dead or empty slot.
    fn legal_goal(&self, e: &Env, k: usize) -> Option<V3> {
        self.legal_goal_kind(e, k).map(|(pos, _)| pos)
    }

    /// `legal_goal` with where it came from: 1 a remembered sighting or sound, 2 an enemy
    /// spawn point of the scenario, 3 one of `MAP_POINTS`.
    fn legal_goal_kind(&self, e: &Env, k: usize) -> Option<(V3, u8)> {
        if k >= e.n || !e.players[k].alive {
            return None;
        }
        let me = &e.players[k];
        let t = team_idx(me.team);
        // With the bomb, the objective comes first for the carrier and for CTs once it is
        // planted; everyone else chases fresh sightings and sounds and otherwise plays for it.
        let objective = if self.sp.bomb { self.objective_goal(e, k) } else { None };
        if let Some((pos, true)) = objective {
            return Some((pos, 4));
        }
        let mut best: Option<(f32, V3)> = None;
        for j in 0..e.n {
            if !e.players[j].alive || e.players[j].team == me.team {
                continue;
            }
            let sources = if self.sp.perceive {
                // Schema 7: own perception and the radar; no sound.
                let (time, pos) = self.known_enemy(e, k, j).unwrap_or((-1.0, V3::ZERO));
                let heard = if self.sp.perc_sound { (e.heard_time[k][j], e.heard_pos[k][j]) } else { (-1.0, V3::ZERO) };
                [(time, pos), heard]
            } else {
                [(e.seen_time[t][j], e.seen_pos[t][j]), (e.heard_time[k][j], e.heard_pos[k][j])]
            };
            for (time, pos) in sources {
                if time > e.goal_cutoff[k] && time >= 0.0 && best.map_or(true, |(bt, _)| time > bt) {
                    best = Some((time, pos));
                }
            }
        }
        if let Some((_, pos)) = best {
            return Some((pos, 1));
        }
        if let Some((pos, _)) = objective {
            return Some((pos, 4));
        }
        let sc = &self.scenarios[e.scenario];
        let spawns: Vec<V3> = sc.spawns.iter().filter(|sp| sp.team != me.team).map(|sp| sp.pos).collect();
        let stage = e.goal_stage[k] as usize % (spawns.len() + MAP_POINTS.len());
        Some(if stage < spawns.len() { (spawns[stage], 2) } else { (MAP_POINTS[stage - spawns.len()], 3) })
    }

    /// The bomb objective for player `k` from what it knows, and whether it overrides fresh
    /// sightings: the carrier walks to its team's site; other Ts go to a dropped bomb, else
    /// the site, and after the plant stay by the bomb; CTs hold their site, and after the plant
    /// go to the bomb if a CT has seen it, else to the planted site (overriding).
    fn objective_goal(&self, e: &Env, k: usize) -> Option<(V3, bool)> {
        let me = &e.players[k];
        let site = |t: usize| bomb::site_centre(e.team_site[t]);
        if me.team == TEAM_T {
            match e.bomb {
                Bomb::Carried(c) if c == k => site(0).map(|p| (p, true)),
                Bomb::Carried(_) => site(0).map(|p| (p, false)),
                Bomb::Dropped(p) => Some((p, false)),
                Bomb::Planted { pos, .. } => Some((pos, false)),
                _ => None,
            }
        } else {
            match e.bomb {
                Bomb::Planted { pos, site: s, .. } => {
                    if e.bomb_seen_ct { Some((pos, true)) } else { bomb::site_centre(s).map(|p| (p, true)) }
                }
                Bomb::Carried(_) | Bomb::Dropped(_) => site(1).map(|p| (p, false)),
                _ => None,
            }
        }
    }

    /// Can the player in slot `i` plant or defuse right now if it holds `use` (alive, on the
    /// ground, the carrier inside a plant zone or a CT within reach of the planted bomb)?
    fn bomb_can_use(&self, e: &Env, i: usize) -> bool {
        let p = &e.players[i];
        if !self.sp.bomb || i >= e.n || !p.alive || !p.mv.on_ground {
            return false;
        }
        match e.bomb {
            Bomb::Carried(k) => k == i && bomb::site_at(p.mv.pos) != bomb::SITE_NONE,
            Bomb::Planted { pos, .. } => p.team == TEAM_CT && bomb::in_defuse_reach(p.mv.pos, pos, self.sp.defuse_range),
            _ => false,
        }
    }

    /// Per env: can the player in `slot` plant or defuse right now (`bomb_can_use`)?
    pub fn slot_bomb_ready(&self, slot: usize, out: &mut [u8]) {
        for (e, o) in self.envs.iter().zip(out.iter_mut()) {
            *o = self.bomb_can_use(e, slot) as u8;
        }
    }

    /// Per env, where the ego's legal goal comes from (`legal_goal_kind`; 0 = no goal).
    pub fn ego_goal_kinds(&self, out: &mut [u8]) {
        for (e, o) in self.envs.iter().zip(out.iter_mut()) {
            *o = self.legal_goal_kind(e, 0).map_or(0, |(_, kind)| kind);
        }
    }

    /// Advance each player's goal state: a goal that has been reached and looked at is
    /// spent (a remembered position is forgotten, a fallback point gives way to the next).
    /// A standard normal draw from the perception stream.
    fn normal(&self, e: &mut Env) -> f32 {
        let u1 = self.uniform(e, STREAM_PERC).max(1e-7);
        let u2 = self.uniform(e, STREAM_PERC);
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    /// Schema 7, once per step: every living player's eyes produce this step's detections from
    /// the true state (with the `perc_*` errors), and the detections (this step's, or last
    /// step's with `perc_delay` 1) go through the shared projection and association.
    fn perceive_step(&self, e: &mut Env) {
        let now = e.tick as f32 * self.sp.tick_dt;
        for k in 0..MAXP {
            e.pnow[k] = [None; MAXP];
        }
        let perfect = SimParams {
            perc_miss: 0.0, perc_miss_per_km: 0.0, perc_yaw_sd: 0.0, perc_pitch_sd: 0.0, perc_dist_sd: 0.0, perc_fp_rate: 0.0,
            perc_delay: 0, perc_miss_run: 0.0, perc_fp_keep: 0.0, perc_fp_mate: 0.0, ..self.sp
        };
        for k in 0..e.n {
            if !e.players[k].alive {
                e.pending[k] = [None; MAX_DETS];
                continue;
            }
            let sp = if self.sp.perc_ego_only && k != 0 { &perfect } else { &self.sp };
            let mut dets = [None; MAX_DETS];
            let mut nd = 0;
            let me = e.players[k];
            let eye = self.eye(&me);
            for j in 0..e.n {
                let q = e.players[j];
                if j == k || !q.alive || q.team == me.team || nd == MAX_DETS {
                    e.pinview[k][j] = false;
                    continue;
                }
                let Some((yaw_err, pitch_err, dist)) = self.own_view_aim(&me, &q) else {
                    e.pinview[k][j] = false;
                    continue;
                };
                let base = (sp.perc_miss + sp.perc_miss_per_km * dist / 1000.0).clamp(0.0, 1.0);
                let miss = if sp.perc_miss_run > 0.0 {
                    let missed_before = if e.pinview[k][j] {
                        e.pmissed[k][j]
                    } else {
                        // Newly in view: start from the chain's long-run miss rate.
                        let stationary = base / (base + 1.0 - sp.perc_miss_run).max(1e-6);
                        self.uniform(e, STREAM_PERC) < stationary
                    };
                    if missed_before { sp.perc_miss_run } else { base }
                } else {
                    base
                };
                e.pinview[k][j] = true;
                let missed = miss > 0.0 && self.uniform(e, STREAM_PERC) < miss;
                e.pmissed[k][j] = missed;
                if missed {
                    continue;
                }
                let yaw = yaw_err + sp.perc_yaw_sd * self.normal(e);
                let pitch = pitch_err + sp.perc_pitch_sd * self.normal(e);
                let d = (dist * (1.0 + sp.perc_dist_sd * self.normal(e))).max(16.0);
                let (dir, _, _) = angle_vectors(me.pitch + pitch, me.yaw + yaw);
                dets[nd] = Some(Det { aim: eye + dir * d, dist: d });
                nd += 1;
            }
            if sp.perc_fp_mate > 0.0 {
                for m in 0..e.n {
                    let mate = e.players[m];
                    if m == k || !mate.alive || mate.team != me.team || nd == MAX_DETS {
                        continue;
                    }
                    // own_view_aim takes any player: in view with a clear line.
                    let Some((yaw_err, pitch_err, dist)) = self.own_view_aim(&me, &mate) else { continue };
                    if self.uniform(e, STREAM_PERC) >= sp.perc_fp_mate {
                        continue;
                    }
                    let yaw = yaw_err + sp.perc_yaw_sd * self.normal(e);
                    let pitch = pitch_err + sp.perc_pitch_sd * self.normal(e);
                    let d = (dist * (1.0 + sp.perc_dist_sd * self.normal(e))).max(16.0);
                    let (dir, _, _) = angle_vectors(me.pitch + pitch, me.yaw + yaw);
                    dets[nd] = Some(Det { aim: eye + dir * d, dist: d });
                    nd += 1;
                }
            }
            let last_fp = e.pfp[k];
            let kept = match last_fp {
                Some(fp) if sp.perc_fp_keep > 0.0 && self.uniform(e, STREAM_PERC) < sp.perc_fp_keep => Some(fp),
                _ => None,
            };
            e.pfp[k] = None;
            if nd < MAX_DETS {
                if let Some(fp) = kept {
                    // A persisting false positive: the same world spot, re-ranged from here.
                    dets[nd] = Some(Det { aim: fp.aim, dist: (fp.aim - eye).len() });
                    e.pfp[k] = dets[nd];
                } else if sp.perc_fp_rate > 0.0 && self.uniform(e, STREAM_PERC) < sp.perc_fp_rate {
                    let yaw = (self.uniform(e, STREAM_PERC) * 2.0 - 1.0) * VIEW_HALF_YAW;
                    let pitch = (self.uniform(e, STREAM_PERC) * 2.0 - 1.0) * 15.0;
                    let d = 200.0 + 2300.0 * self.uniform(e, STREAM_PERC);
                    let (dir, _, _) = angle_vectors(me.pitch + pitch, me.yaw + yaw);
                    dets[nd] = Some(Det { aim: eye + dir * d, dist: d });
                    e.pfp[k] = dets[nd];
                }
            }
            let used = if sp.perc_delay > 0 { std::mem::replace(&mut e.pending[k], dets) } else { dets };
            self.ingest(e, k, &used, now);
        }
    }

    /// The shared detection pipeline for observer `k` (sim error model and live glue alike):
    /// drop detections near a teammate, assign each to the enemy slot whose last perceived
    /// position is nearest within `ASSOC_GATE` (no motion model), give leftovers the slot of
    /// an enemy never perceived, else the one perceived longest ago, and record them.
    fn ingest(&self, e: &mut Env, k: usize, dets: &[Option<Det>], now: f32) {
        let me = e.players[k];
        let mut taken = [false; MAXP];
        let enemy = |e: &Env, j: usize| j != k && j < e.n && e.players[j].alive && e.players[j].team != me.team;
        let mut left: Vec<(Det, V3)> = Vec::with_capacity(MAX_DETS);
        let eye = self.eye(&me);
        for d in dets.iter().flatten() {
            if self.sp.perc_los_frac > 0.0 && self.world.occluded(eye, eye + (d.aim - eye) * self.sp.perc_los_frac, BLOCK_VISION) {
                continue; // implausible: behind a wall
            }
            if self.sp.perc_mate_deg > 0.0
                && (0..e.n).any(|m| {
                    let q = &e.players[m];
                    if m == k || !q.alive || q.team != me.team {
                        return false;
                    }
                    let lo = q.mv.pos + v3(0.0, 0.0, 8.0);
                    let hi = q.mv.pos + v3(0.0, 0.0, movement::eye_height(&self.mp, q.mv.duck_amount) + 4.0);
                    on_teammate(eye, d.aim, d.dist, lo, hi, self.sp.perc_mate_deg, self.sp.perc_mate_dist_tol)
                })
            {
                continue; // on a teammate
            }
            let feet = d.aim - v3(0.0, 0.0, 46.0);
            let near_mate = (0..e.n).any(|m| {
                m != k && e.players[m].alive && e.players[m].team == me.team && (e.players[m].mv.pos - feet).len2d() <= TEAMMATE_RADIUS
            });
            if !near_mate {
                left.push((*d, feet));
            }
        }
        let mut rest: Vec<(Det, V3)> = Vec::new();
        for (d, feet) in left {
            let best = (0..MAXP)
                .filter(|&j| enemy(e, j) && !taken[j] && e.pseen_time[k][j] >= 0.0)
                .map(|j| (j, (e.pseen_pos[k][j] - feet).len2d()))
                .filter(|&(_, dd)| dd <= ASSOC_GATE)
                .min_by(|a, b| a.1.total_cmp(&b.1));
            match best {
                Some((j, _)) => {
                    taken[j] = true;
                    e.pnow[k][j] = Some(d);
                    e.pseen_pos[k][j] = feet;
                    e.pseen_time[k][j] = now;
                }
                None => rest.push((d, feet)),
            }
        }
        for (d, feet) in rest {
            let free = (0..MAXP).filter(|&j| enemy(e, j) && !taken[j]).min_by(|&a, &b| {
                let (ta, tb) = (e.pseen_time[k][a], e.pseen_time[k][b]);
                // never perceived (-1) first, then the longest ago; ties by slot
                ta.total_cmp(&tb).then(a.cmp(&b))
            });
            if let Some(j) = free {
                taken[j] = true;
                e.pnow[k][j] = Some(d);
                e.pseen_pos[k][j] = feet;
                e.pseen_time[k][j] = now;
            }
        }
    }

    /// Schema 7: what player `k` knows of enemy `j` right now and most recently: Some((time,
    /// position)) from its perception or, with the radar on, from team spotting.
    fn known_enemy(&self, e: &Env, k: usize, j: usize) -> Option<(f32, V3)> {
        let t = team_idx(e.players[k].team);
        let mut best: Option<(f32, V3)> = (e.pseen_time[k][j] >= 0.0).then(|| (e.pseen_time[k][j], e.pseen_pos[k][j]));
        if e.radar_on && e.seen_time[t][j] >= 0.0 && best.map_or(true, |(bt, _)| e.seen_time[t][j] > bt) {
            best = Some((e.seen_time[t][j], e.seen_pos[t][j]));
        }
        best
    }

    /// Schema 7: the players rows and aim points as observer `slot` perceives them, for the
    /// scripted executor: perceived enemies at their estimated position with line of sight,
    /// every other enemy out of sight. `rows` is this env's `[P, PLAYER_FEATS]` (modified in
    /// place), `aim` `[P * 3]`.
    fn perceived_picture(&self, e: &Env, slot: usize, rows: &mut [f32], aim: &mut [f32]) {
        aim.fill(f32::NAN);
        if slot >= e.n {
            return;
        }
        let mut los = 0u32;
        for j in 0..e.n {
            if let Some(aim_pt) = self.tracked_aim(e, slot, j) {
                let d = Det { aim: aim_pt, dist: 0.0 };
                los |= 1 << j;
                let r = &mut rows[j * PLAYER_FEATS..(j + 1) * PLAYER_FEATS];
                let feet = d.aim - v3(0.0, 0.0, 46.0);
                r[PF_POS] = feet.x;
                r[PF_POS + 1] = feet.y;
                r[PF_POS + 2] = feet.z;
                r[PF_DUCK] = 0.0;
                aim[j * 3..j * 3 + 3].copy_from_slice(&d.aim.to_array());
            }
        }
        rows[slot * PLAYER_FEATS + PF_LOS_MASK] = los as f32;
    }

    /// Schema 7: the aim point player `k` acts on for enemy `j`: this step's detection, else
    /// (within `perc_track_hold` of the last one) its last perceived spot.
    fn tracked_aim(&self, e: &Env, k: usize, j: usize) -> Option<V3> {
        if let Some(d) = e.pnow[k][j] {
            return Some(d.aim);
        }
        let now = e.tick as f32 * self.sp.tick_dt;
        let t = e.pseen_time[k][j];
        (self.sp.perc_track_hold > 0.0 && t >= 0.0 && now - t <= self.sp.perc_track_hold && j < e.n && e.players[j].alive)
            .then(|| e.pseen_pos[k][j] + v3(0.0, 0.0, 46.0))
    }

    /// Schema 7: tracked enemies of each player, `[B, P]` (the decision-point input
    /// `in_view_counts` gives the trainer).
    pub fn perceived_in_view_counts(&self, out: &mut [i64]) {
        let p = self.pmax;
        for (e, o) in self.envs.iter().zip(out.chunks_mut(p)) {
            for (s, c) in o.iter_mut().enumerate() {
                *c = if s < e.n && e.players[s].alive { (0..e.n).filter(|&j| self.tracked_aim(e, s, j).is_some()).count() as i64 } else { 0 };
            }
        }
    }

    fn update_goals(&self, e: &mut Env) {
        let now = e.tick as f32 * self.sp.tick_dt;
        for k in 0..e.n {
            let Some((goal, kind)) = self.legal_goal_kind(e, k) else { continue };
            if kind == 4 {
                continue; // the objective is held, not ticked off
            }
            let me = &e.players[k];
            // Reached: close to it and with a clear line to the spot at standing eye height (or
            // standing on it), so a goal round a corner is not ticked off through the wall.
            let dist = (goal - me.mv.pos).len2d();
            let up = v3(0.0, 0.0, 64.0);
            if dist > GOAL_REACHED || (dist > 48.0 && self.world.occluded(self.eye(me), goal + up, BLOCK_VISION)) {
                continue;
            }
            let t = team_idx(me.team);
            let remembered = (0..e.n).any(|j| {
                e.players[j].alive
                    && e.players[j].team != me.team
                    && if self.sp.perceive {
                        self.known_enemy(e, k, j).is_some_and(|(time, _)| time > e.goal_cutoff[k])
                            || (self.sp.perc_sound && e.heard_time[k][j] > e.goal_cutoff[k])
                    } else {
                        e.seen_time[t][j] > e.goal_cutoff[k] || e.heard_time[k][j] > e.goal_cutoff[k]
                    }
            });
            if remembered {
                e.goal_cutoff[k] = now;
            } else {
                e.goal_stage[k] = e.goal_stage[k].wrapping_add(1);
            }
        }
    }

    fn update_heard(&self, e: &mut Env) {
        let now = e.tick as f32 * self.sp.tick_dt;
        for k in 0..e.n {
            if !e.players[k].alive {
                continue;
            }
            for j in 0..e.n {
                let (me, q) = (&e.players[k], &e.players[j]);
                if j == k || !q.alive || q.team == me.team {
                    continue;
                }
                let (sector, steps, shots) = self.sound_cue(me, q);
                // Prefer the footstep cue: its range bands are finer.
                let range = match (steps, shots) {
                    (Some(b), _) => (b as f32 + 0.5) / SOUND_RANGES as f32 * self.sp.hear_step_radius,
                    (None, Some(b)) => (b as f32 + 0.5) / SOUND_RANGES as f32 * self.sp.hear_shot_radius,
                    (None, None) => continue,
                };
                let bearing = (sector as f32 + 0.5) * (360.0 / SOUND_SECTORS as f32) - 180.0 + me.yaw;
                let (sb, cb) = bearing.to_radians().sin_cos();
                let pos = me.mv.pos + v3(cb * range, sb * range, 0.0);
                e.heard_time[k][j] = now;
                e.heard_pos[k][j] = pos;
            }
        }
    }

    /// Scripted opponent: returns (delta pitch, delta yaw, buttons) for this step.
    fn bot_act(&self, e: &mut Env, i: usize, step_dt: f32) -> (f32, f32, [bool; NUM_BUTTONS]) {
        let bp = &self.bp;
        let mut btn = [false; NUM_BUTTONS];
        let now = e.tick as f32 * self.sp.tick_dt;
        let me = e.players[i];
        let eye = self.eye(&me);
        let (fwd, _, _) = angle_vectors(me.pitch, me.yaw);
        let cos_fov = bp.fov_half_deg.to_radians().cos();

        // Nearest enemy in line of sight and inside the attention cone.
        let mut target: Option<(usize, f32)> = None;
        for j in 0..e.n {
            if me.los & (1 << j) == 0 || !e.players[j].alive {
                continue;
            }
            let to = e.players[j].mv.pos + v3(0.0, 0.0, 46.0) - eye;
            let d = to.len();
            let tracked = me.bot.seen_time > 0.0;
            if d > 1.0 && (tracked || fwd.dot(to) / d >= cos_fov) && target.map_or(true, |(_, bd)| d < bd) {
                target = Some((j, d));
            }
        }

        let mut dp = 0.0;
        let mut dy = 0.0;
        let mut engaged = false;
        if let Some((j, _)) = target {
            e.players[i].bot.seen_time += step_dt;
            if e.players[i].bot.seen_time >= bp.reaction_time {
                engaged = true;
                let q = &e.players[j];
                let d = q.mv.duck_amount;
                let pref = if bp.aim_head { 61.0 - 17.0 * d } else { bp.aim_z * (1.0 - 12.0 / 46.0 * d) };
                // Aim at the preferred height unless cover hides it; then chest, then head.
                let mut h = pref;
                for cand in [pref, 46.0 - 12.0 * d, 61.0 - 17.0 * d] {
                    if !self.world.occluded(eye, q.mv.pos + v3(0.0, 0.0, cand), BLOCK_BULLET) {
                        h = cand;
                        break;
                    }
                }
                // Lead the target and allow for the bot's own motion over the coming step.
                let lead = (q.mv.vel - me.mv.vel) * (bp.aim_lead * step_dt);
                let to = q.mv.pos + lead + v3(0.0, 0.0, h) - eye;
                let want_yaw = to.y.atan2(to.x).to_degrees();
                let want_pitch = -(to.z.atan2(to.len2d())).to_degrees();
                let nz = [self.uniform(e, STREAM_BOT) * 2.0 - 1.0, self.uniform(e, STREAM_BOT) * 2.0 - 1.0];
                let err_yaw = wrap_deg(want_yaw - me.yaw - me.ws.punch_yaw * bp.recoil_comp);
                let err_pitch = want_pitch - me.pitch - me.ws.punch_pitch * bp.recoil_comp;
                let cap = bp.turn_rate * step_dt;
                dy = (err_yaw * bp.aim_gain).clamp(-cap, cap) + nz[0] * bp.aim_noise;
                dp = (err_pitch * bp.aim_gain).clamp(-cap, cap) + nz[1] * bp.aim_noise;
                let rem = ((err_yaw - dy).powi(2) + (err_pitch - dp).powi(2)).sqrt();
                let b = &mut e.players[i].bot;
                if rem <= bp.fire_cone && now >= b.pause_until && !me.ws.reloading {
                    btn[BTN_FIRE] = true;
                    if b.burst_left == 0 {
                        b.burst_left = bp.burst_shots.max(1);
                    }
                    // Roughly one shot per 1.6 steps at rifle fire rates; count steps held.
                    b.burst_left -= 1;
                    if b.burst_left == 0 {
                        b.pause_until = now + bp.burst_pause;
                    }
                }
            }
        } else {
            e.players[i].bot.seen_time = 0.0;
        }

        if me.ws.clip == 0 && !me.ws.reloading {
            btn[BTN_RELOAD] = true;
        }

        if !engaged {
            match bp.move_mode {
                1 => {
                    if now >= me.bot.strafe_until {
                        let b = &mut e.players[i].bot;
                        b.strafe_dir = if b.strafe_dir > 0.0 { -1.0 } else { 1.0 };
                        b.strafe_until = now + bp.strafe_period;
                    }
                    if e.players[i].bot.strafe_dir > 0.0 {
                        btn[BTN_RIGHT] = true;
                    } else {
                        btn[BTN_LEFT] = true;
                    }
                }
                2 => {
                    // Walk toward the last place the team saw an enemy; face it.
                    let t = team_idx(me.team);
                    let mut goal: Option<V3> = None;
                    let mut best_t = -1.0;
                    for j in 0..e.n {
                        if e.players[j].alive && e.players[j].team != me.team && e.seen_time[t][j] > best_t {
                            best_t = e.seen_time[t][j];
                            goal = Some(e.seen_pos[t][j]);
                        }
                    }
                    // Never spotted anyone: head for the nearest enemy (GUESS: stands in for the
                    // stock bots' map knowledge; no pathfinding, so cover can stop it).
                    if best_t < 0.0 {
                        let mut best_d = f32::MAX;
                        for j in 0..e.n {
                            let d = (e.players[j].mv.pos - me.mv.pos).len();
                            if e.players[j].alive && e.players[j].team != me.team && d < best_d {
                                best_d = d;
                                goal = Some(e.players[j].mv.pos);
                            }
                        }
                    }
                    if let Some(g) = goal {
                        // Follow the walk graph around cover; replan twice a second. Off the
                        // graph (or no path), fall back to walking straight at the goal.
                        if !me.bot.has_waypoint || now >= me.bot.replan_at || (me.bot.waypoint - me.mv.pos).len2d() < 24.0 {
                            let w = self.nav().waypoint(me.mv.pos, g, 3).unwrap_or(g);
                            let b = &mut e.players[i].bot;
                            b.waypoint = w;
                            b.has_waypoint = true;
                            b.replan_at = now + 0.5;
                        }
                        let to = e.players[i].bot.waypoint - me.mv.pos;
                        if (g - me.mv.pos).len2d() > 64.0 && to.len2d() > 1.0 {
                            let cap = bp.turn_rate * step_dt;
                            dy = wrap_deg(to.y.atan2(to.x).to_degrees() - me.yaw).clamp(-cap, cap);
                            // Only walk once roughly facing the waypoint, so turns do not swing wide.
                            if wrap_deg(to.y.atan2(to.x).to_degrees() - me.yaw).abs() < 45.0 {
                                btn[BTN_FORWARD] = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        (dp, dy, btn)
    }

    /// Per-slot reward for the step's events, each slot treated as the ego: the tensor
    /// form of `compute_live_step_reward` without bomb terms.
    fn rewards(&self, e: &Env, reward: &mut [f32]) {
        let rc = &self.rc;
        for k in 0..self.pmax {
            if k >= e.n {
                reward[k] = 0.0;
                continue;
            }
            let my_team = e.players[k].team;
            let mut r = rc.step_penalty;
            for ev in e.events.iter() {
                let ty = ev[0];
                if ty == EV_HURT {
                    let dmg = ev[4].clamp(0.0, 100.0);
                    if dmg <= 0.0 {
                        continue;
                    }
                    let (v, a) = (ev[2] as usize, ev[3] as usize);
                    let (vt, at) = (e.players[v].team, e.players[a].team);
                    if v == k {
                        r += rc.ego_damage_taken * dmg;
                    } else if vt == my_team {
                        r += rc.team_damage_taken * dmg;
                    }
                    if at == my_team && vt != at {
                        r += if a == k { rc.ego_damage } else { rc.team_damage } * dmg;
                    } else if a == k && v != k && vt == my_team {
                        r += rc.ego_team_damage * dmg;
                    }
                } else if ty == EV_DEATH {
                    let (v, a) = (ev[2] as usize, ev[3] as usize);
                    let (vt, at) = (e.players[v].team, e.players[a].team);
                    if v == k {
                        r += rc.ego_death;
                    } else if vt == my_team {
                        r += rc.team_death;
                    }
                    if at == my_team && vt != at {
                        r += if a == k { rc.ego_kill } else { rc.team_kill };
                    } else if a == k && v != k && vt == my_team {
                        r += rc.ego_teamkill;
                    }
                    let asst = ev[8];
                    if asst >= 0.0 && asst as usize == k && vt != my_team {
                        r += rc.ego_assist;
                    }
                } else if ty == EV_PLANT || ty == EV_DEFUSE {
                    let actor = ev[2] as usize;
                    let (own, team, opp) = if ty == EV_PLANT { (rc.ego_plant, rc.team_plant, rc.opp_plant) } else { (rc.ego_defuse, rc.team_defuse, rc.opp_defuse) };
                    r += if actor == k { own } else if e.players[actor].team == my_team { team } else { opp };
                } else if ty == EV_ROUND_END {
                    let w = ev[7] as u8;
                    if w == TEAM_T || w == TEAM_CT {
                        r += if w == my_team { rc.round_win } else { rc.round_loss };
                    }
                }
            }
            reward[k] = r;
        }
    }

    fn write_state(&self, e: &Env, players: &mut [f32], globals: &mut [f32], obs: &mut [f32]) {
        players.fill(0.0);
        for i in 0..e.n {
            let p = &e.players[i];
            let w = self.weapons[p.wtab].def;
            let row = &mut players[i * PLAYER_FEATS..(i + 1) * PLAYER_FEATS];
            row[PF_ACTIVE] = 1.0;
            row[PF_TEAM] = p.team as f32;
            row[PF_ALIVE] = p.alive as u8 as f32;
            row[PF_HEALTH] = p.health;
            row[PF_ARMOR] = p.armor as f32;
            row[PF_HELMET] = p.helmet as u8 as f32;
            row[PF_POS] = p.mv.pos.x;
            row[PF_POS + 1] = p.mv.pos.y;
            row[PF_POS + 2] = p.mv.pos.z;
            row[PF_VEL] = p.mv.vel.x;
            row[PF_VEL + 1] = p.mv.vel.y;
            row[PF_VEL + 2] = p.mv.vel.z;
            row[PF_PITCH] = p.pitch;
            row[PF_YAW] = p.yaw;
            row[PF_GROUNDED] = p.mv.on_ground as u8 as f32;
            row[PF_DUCK] = p.mv.duck_amount;
            row[PF_WEAPON] = w.item_id as f32;
            row[PF_CLIP] = p.ws.clip as f32;
            row[PF_RESERVE] = p.ws.reserve as f32;
            row[PF_RELOADING] = p.ws.reloading as u8 as f32;
            row[PF_SPOTTED_MASK] = p.spotted_by as f32;
            row[PF_PUNCH_PITCH] = p.ws.punch_pitch;
            row[PF_PUNCH_YAW] = p.ws.punch_yaw;
            row[PF_INACCURACY] = p.inaccuracy;
            row[PF_VEL_MODIFIER] = p.mv.vel_modifier;
            row[PF_KILLS] = p.kills as f32;
            row[PF_IS_BOT] = p.is_bot as u8 as f32;
            row[PF_LOS_MASK] = p.los as f32;
            row[PF_SHOTS_FIRED] = p.shots_step as f32;
            row[PF_FLINCH] = p.flinch_stack;
            row[PF_BOMB_PROGRESS] = p.bomb_progress;
        }
        let sc = &self.scenarios[e.scenario];
        globals.fill(0.0);
        globals[GF_SCENARIO] = e.scenario as f32;
        globals[GF_STEP] = e.step as f32;
        globals[GF_TICK] = e.tick as f32;
        globals[GF_ROUND_OVER] = e.round_over as u8 as f32;
        globals[GF_WINNER] = e.winner as f32;
        globals[GF_EGO_TEAM] = sc.ego_team as f32;
        globals[GF_MAX_STEPS] = sc.max_steps as f32;
        globals[GF_NUM_PLAYERS] = e.n as f32;
        globals[GF_EPISODE] = e.episode as f32;
        globals[GF_TIME] = e.tick as f32 * self.sp.tick_dt;
        globals[GF_EVENTS_DROPPED] = e.events_dropped as f32;
        globals[GF_BOMB_CARRIER] = -1.0;
        globals[GF_BOMB_STATE] = e.bomb.code();
        match e.bomb {
            Bomb::Carried(k) => globals[GF_BOMB_CARRIER] = k as f32,
            Bomb::Dropped(p) | Bomb::Planted { pos: p, .. } => {
                globals[GF_BOMB_POS] = p.x;
                globals[GF_BOMB_POS + 1] = p.y;
                globals[GF_BOMB_POS + 2] = p.z;
            }
            _ => {}
        }
        if let Bomb::Planted { site, at, .. } = e.bomb {
            globals[GF_BOMB_SITE] = site as f32;
            globals[GF_BOMB_TIME] = e.tick as f32 * self.sp.tick_dt - at;
        }
        self.write_obs(e, obs);
    }

    /// Egocentric observation per slot. Mode 0 (privileged) exposes true enemy state.
    /// Mode 1 (legal) shows an enemy's position only while a living teammate (or the
    /// player) spots it, otherwise the position frozen at the last spot with its age;
    /// never its health; plus quantised sound cues (8 bearing sectors x 3 range bands).
    fn write_obs(&self, e: &Env, obs: &mut [f32]) {
        let od = self.obs_dim();
        obs.fill(0.0);
        let legal = self.sp.obs_mode == 1;
        let now = e.tick as f32 * self.sp.tick_dt;
        let sc = &self.scenarios[e.scenario];
        for k in 0..e.n {
            let me = &e.players[k];
            if !me.alive {
                continue;
            }
            let o = &mut obs[k * od..(k + 1) * od];
            let w = self.weapons[me.wtab].def;
            let (sy, cy) = me.yaw.to_radians().sin_cos();
            o[0] = 1.0;
            o[1] = me.health / 100.0;
            o[2] = me.armor as f32 / 100.0;
            o[3] = me.helmet as u8 as f32;
            o[4] = (me.team == TEAM_CT) as u8 as f32;
            o[5] = me.mv.pos.x / 4096.0;
            o[6] = me.mv.pos.y / 4096.0;
            o[7] = me.mv.pos.z / 512.0;
            // Velocity in the view frame: forward, left, up.
            o[8] = (me.mv.vel.x * cy + me.mv.vel.y * sy) / 250.0;
            o[9] = (-me.mv.vel.x * sy + me.mv.vel.y * cy) / 250.0;
            o[10] = me.mv.vel.z / 250.0;
            o[11] = sy;
            o[12] = cy;
            o[13] = me.pitch / 90.0;
            o[14] = me.mv.on_ground as u8 as f32;
            o[15] = me.mv.duck_amount;
            o[16] = me.ws.clip as f32 / w.clip_size.max(1) as f32;
            o[17] = me.ws.reloading as u8 as f32;
            if self.sp.obs_live_compat {
                o[19] = 1.0;
                if self.sp.obs_nav_hint >= 2 || (self.sp.obs_nav_hint == 1 && k == 0) {
                    if let Some((walk, look)) = self.legal_goal(e, k).and_then(|g| self.route_for(e, k, true, me.mv.pos, g, 3, 48)) {
                        let rel = |p: V3| ((p.y - me.mv.pos.y).atan2(p.x - me.mv.pos.x).to_degrees() - me.yaw).to_radians();
                        if (walk - me.mv.pos).len2d() > 8.0 {
                            o[18] = rel(walk).sin();
                            o[20] = rel(walk).cos();
                        }
                        if (look - me.mv.pos).len2d() > 48.0 {
                            o[21] = wrap_deg(rel(look).to_degrees()) / 180.0;
                        }
                    }
                }
            } else {
                o[18] = (me.inaccuracy * 20.0).min(1.0);
                o[19] = me.mv.vel_modifier;
                o[20] = me.ws.punch_pitch / 5.0;
                o[21] = me.ws.punch_yaw / 5.0;
            }
            let max_steps = if e.ext_max_steps > 0 { e.ext_max_steps } else { sc.max_steps };
            o[22] = e.step as f32 / max_steps.max(1) as f32;
            if self.sp.perceive {
                // The HUD clock: whole seconds used of the round.
                let step_s = self.sp.tick_dt * self.sp.ticks_per_step as f32;
                o[22] = (e.step as f32 * step_s).floor() / (max_steps.max(1) as f32 * step_s);
            }
            o[23] = w.max_speed / 250.0;

            let eye = self.eye(me);
            let t = team_idx(me.team);
            let aim_hint = self.sp.obs_live_compat && (self.sp.obs_aim_hint >= 2 || (self.sp.obs_aim_hint == 1 && k == 0));
            let fine = |deg: f32| deg.signum() * (deg.abs() / 16.0).sqrt().min(1.0);
            let mut nearest_in_view = f32::MAX;
            if aim_hint {
                o[19] = 0.0;
            }
            let mut slot = 0;
            for j in 0..e.n {
                if j == k {
                    continue;
                }
                let q = &e.players[j];
                let own_view = if self.sp.perceive {
                    // Schema 7: the perceived detection assigned to this slot, seen from the
                    // current view.
                    e.pnow[k][j].filter(|_| q.alive && q.team != me.team).map(|d| {
                        let to = d.aim - eye;
                        (wrap_deg(to.y.atan2(to.x).to_degrees() - me.yaw), -(to.z.atan2(to.len2d())).to_degrees() - me.pitch, d.dist)
                    })
                } else if aim_hint && q.alive && q.team != me.team {
                    self.own_view_aim(me, q)
                } else {
                    None
                };
                if let Some((_, pitch_err, dist)) = own_view {
                    if dist < nearest_in_view {
                        nearest_in_view = dist;
                        o[19] = fine(pitch_err);
                    }
                }
                let r = &mut o[OBS_SELF + slot * OBS_OTHER..OBS_SELF + (slot + 1) * OBS_OTHER];
                slot += 1;
                let enemy = q.team != me.team;
                r[0] = 1.0;
                r[1] = enemy as u8 as f32;
                r[2] = q.alive as u8 as f32; // the kill feed makes deaths public
                if !q.alive {
                    continue;
                }
                let team_spots = enemy && (0..e.n).any(|m| e.players[m].team == me.team && q.spotted_by & (1 << m) != 0);
                let visible = if enemy { if legal { team_spots } else { me.los & (1 << j) != 0 } } else { true };
                let known = !legal || !enemy || visible;
                let (pos, age) = if self.sp.perceive && enemy {
                    // Schema 7: the radar (exact) if it shows the enemy, else this step's
                    // perceived estimate, else memory of either.
                    if e.radar_on && team_spots {
                        (q.mv.pos, 0.0)
                    } else if e.pnow[k][j].is_some() {
                        (e.pseen_pos[k][j], 0.0)
                    } else if let Some((time, pos)) = self.known_enemy(e, k, j) {
                        (pos, now - time)
                    } else {
                        r[15] = 1.0;
                        continue;
                    }
                } else if known {
                    (q.mv.pos, 0.0)
                } else if e.seen_time[t][j] >= 0.0 {
                    (e.seen_pos[t][j], now - e.seen_time[t][j])
                } else {
                    r[15] = 1.0; // never seen
                    continue;
                };
                r[3] = visible as u8 as f32;
                if (aim_hint || self.sp.perceive) && enemy {
                    r[3] = own_view.is_some() as u8 as f32;
                    r[13] = own_view.map_or(0.0, |(yaw_err, _, _)| fine(yaw_err));
                }
                let to = pos + v3(0.0, 0.0, 46.0) - eye;
                let d2 = to.len2d();
                r[4] = (to.x * cy + to.y * sy) / 2048.0;
                r[5] = (-to.x * sy + to.y * cy) / 2048.0;
                r[6] = to.z / 512.0;
                r[7] = to.len() / 4096.0;
                let bearing = wrap_deg(to.y.atan2(to.x).to_degrees() - me.yaw).to_radians();
                r[8] = bearing.sin();
                r[9] = bearing.cos();
                r[10] = (-(to.z.atan2(d2)).to_degrees() - me.pitch) / 90.0;
                if known && !(self.sp.perceive && enemy) {
                    let rel = wrap_deg(q.yaw - me.yaw).to_radians();
                    r[11] = rel.sin();
                    r[12] = rel.cos();
                    if !legal || !enemy {
                        r[13] = q.health / 100.0;
                    }
                }
                r[14] = (age / 10.0).min(1.0);
            }
            // Last-heard memory of each enemy (both modes): where the cue placed it, in the
            // view frame, and how long ago. Schema 7 has no sound.
            let mut slot = 0;
            for j in 0..if self.sp.perceive && !self.sp.perc_sound { 0 } else { e.n } {
                if j == k {
                    continue;
                }
                let q = &e.players[j];
                let r = &mut o[OBS_SELF + slot * OBS_OTHER..OBS_SELF + (slot + 1) * OBS_OTHER];
                slot += 1;
                if q.team == me.team || !q.alive {
                    continue;
                }
                if e.heard_time[k][j] < 0.0 {
                    r[19] = 1.0;
                    continue;
                }
                let to = e.heard_pos[k][j] - me.mv.pos;
                r[16] = (to.x * cy + to.y * sy) / 2048.0;
                r[17] = (-to.x * sy + to.y * cy) / 2048.0;
                r[18] = ((now - e.heard_time[k][j]) / 10.0).min(1.0);
            }

            // Sound cues from enemies: footsteps (running on the ground) and gunfire.
            let base = OBS_SELF + (self.pmax - 1) * OBS_OTHER;
            for j in 0..if self.sp.perceive && !self.sp.perc_sound { 0 } else { e.n } {
                let q = &e.players[j];
                if j == k || !q.alive || q.team == me.team {
                    continue;
                }
                let (sector, steps, shots) = self.sound_cue(me, q);
                if let Some(band) = steps {
                    o[base + sector * SOUND_RANGES + band] = 1.0;
                }
                if let Some(band) = shots {
                    o[base + SOUND_SECTORS * SOUND_RANGES + sector * SOUND_RANGES + band] = 1.0;
                }
            }
            if self.sp.obs_bomb {
                let b = &mut o[base + OBS_SOUND..base + OBS_SOUND + OBS_BOMB];
                b[0] = matches!(e.bomb, Bomb::Carried(c) if c == k) as u8 as f32;
                b[1] = me.has_defuser as u8 as f32;
                if let Bomb::Planted { site, at, .. } = e.bomb {
                    b[2] = 1.0;
                    b[3] = (site == bomb::SITE_A) as u8 as f32;
                    b[4] = (site == bomb::SITE_B) as u8 as f32;
                    b[5] = (now - at).max(0.0).floor() / 40.0;
                } else {
                    let limit = if e.ext_max_steps > 0 { e.ext_max_steps } else { sc.max_steps };
                    let left = limit.saturating_sub(e.step) as f32 * self.sp.tick_dt * self.sp.ticks_per_step as f32;
                    b[6] = left.floor() / 115.0;
                }
                let need = match e.bomb {
                    Bomb::Planted { .. } => if me.has_defuser { self.sp.defuse_time_kit } else { self.sp.defuse_time },
                    _ => self.sp.plant_time,
                };
                b[7] = (me.bomb_progress / need.max(1e-3)).min(1.0);
                let (pos, dropped) = match e.bomb {
                    Bomb::Carried(c) => (Some(e.players[c].mv.pos), false),
                    Bomb::Dropped(p) => (Some(p), true),
                    Bomb::Planted { pos, .. } => (Some(pos), false),
                    _ => (None, false),
                };
                let known = match e.bomb {
                    _ if !legal => true,
                    Bomb::Carried(c) => me.team == TEAM_T || c == k,
                    // Schema 7: nothing perceives the bomb yet, so a CT never knows where it lies.
                    Bomb::Dropped(_) | Bomb::Planted { .. } => me.team == TEAM_T || (e.bomb_seen_ct && !self.sp.perceive),
                    _ => false,
                };
                if let (Some(p), true) = (pos, known) {
                    let to = p - me.mv.pos;
                    b[8] = 1.0;
                    b[9] = dropped as u8 as f32;
                    b[10] = (to.x * cy + to.y * sy) / 2048.0;
                    b[11] = (-to.x * sy + to.y * cy) / 2048.0;
                    b[12] = to.z / 512.0;
                    b[13] = to.len() / 4096.0;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Open-loop movement replay for validation against recorded traces.
// ---------------------------------------------------------------------------------------

/// Replay `t` ticks of recorded inputs for each of `s` segments, in parallel.
///
/// Inputs (flat, row-major): `pos0`/`vel0` `[S,3]`, `duck0`/`max_speed` `[S]`, `yaw`
/// `[S,T]` degrees, `buttons` `[S,T,12]`. Tick `i` applies `yaw[i]` and `buttons[i]` and
/// writes the resulting state to row `i`. `jump_held0[s]` is the jump button on the tick
/// before the segment. Outputs `pos`/`vel` `[S,T,3]`, `grounded`/`duck` `[S,T]`.
#[allow(clippy::too_many_arguments)]
pub fn replay_movement(
    world: &World,
    mp: &MoveParams,
    dt: f32,
    t: usize,
    pos0: &[f32],
    vel0: &[f32],
    duck0: &[f32],
    grounded0: &[u8],
    jump_held0: &[u8],
    max_speed: &[f32],
    yaw: &[f32],
    buttons: &[u8],
    out_pos: &mut [f32],
    out_vel: &mut [f32],
    out_grounded: &mut [u8],
    out_duck: &mut [f32],
) {
    (
        out_pos.par_chunks_mut(t * 3),
        out_vel.par_chunks_mut(t * 3),
        out_grounded.par_chunks_mut(t),
        out_duck.par_chunks_mut(t),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(s, (op, ov, og, od))| {
            let mut st = MoveState::spawn(v3(pos0[s * 3], pos0[s * 3 + 1], pos0[s * 3 + 2]));
            st.vel = v3(vel0[s * 3], vel0[s * 3 + 1], vel0[s * 3 + 2]);
            st.duck_amount = duck0[s];
            st.on_ground = grounded0[s] != 0;
            st.jump_held = jump_held0[s] != 0;
            for i in 0..t {
                let b = &buttons[(s * t + i) * NUM_BUTTONS..(s * t + i + 1) * NUM_BUTTONS];
                let cmd = MoveCmd {
                    forward: (b[BTN_FORWARD] != 0) as i32 as f32 - (b[BTN_BACK] != 0) as i32 as f32,
                    side: (b[BTN_RIGHT] != 0) as i32 as f32 - (b[BTN_LEFT] != 0) as i32 as f32,
                    jump: b[BTN_JUMP] != 0,
                    duck: b[BTN_DUCK] != 0,
                    walk: b[BTN_WALK] != 0,
                    yaw_deg: yaw[s * t + i],
                    max_speed: max_speed[s],
                };
                movement::tick(world, mp, &mut st, &cmd, dt);
                op[i * 3] = st.pos.x;
                op[i * 3 + 1] = st.pos.y;
                op[i * 3 + 2] = st.pos.z;
                ov[i * 3] = st.vel.x;
                ov[i * 3 + 1] = st.vel.y;
                ov[i * 3 + 2] = st.vel.z;
                og[i] = st.on_ground as u8;
                od[i] = st.duck_amount;
            }
        });
}

// ---------------------------------------------------------------------------------------
// Named parameter access (used by the Python bindings for fitting).
// ---------------------------------------------------------------------------------------

pub trait ParamValue: Copy {
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
}
impl ParamValue for f32 {
    fn from_f64(v: f64) -> f32 {
        v as f32
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
}
impl ParamValue for u32 {
    fn from_f64(v: f64) -> u32 {
        v.max(0.0) as u32
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
}
impl ParamValue for i32 {
    fn from_f64(v: f64) -> i32 {
        v as i32
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
}
impl ParamValue for bool {
    fn from_f64(v: f64) -> bool {
        v != 0.0
    }
    fn to_f64(self) -> f64 {
        self as u8 as f64
    }
}

macro_rules! named_params {
    ($set:ident, $get:ident, $names:ident, $ty:ty, [$($f:ident),* $(,)?]) => {
        pub fn $set(p: &mut $ty, name: &str, v: f64) -> bool {
            match name {
                $(stringify!($f) => { p.$f = ParamValue::from_f64(v); true })*
                _ => false,
            }
        }
        pub fn $get(p: &$ty, name: &str) -> Option<f64> {
            match name {
                $(stringify!($f) => Some(ParamValue::to_f64(p.$f)),)*
                _ => None,
            }
        }
        pub fn $names() -> &'static [&'static str] {
            &[$(stringify!($f)),*]
        }
    };
}

named_params!(set_move_param, get_move_param, move_param_names, MoveParams, [
    gravity, friction, stop_speed, accelerate, accel_use_weapon_speed, accel_speed_floor,
    air_accelerate, air_max_wishspeed, max_speed, max_velocity, step_size, walkable_normal,
    jump_impulse, jump_gravity_ticks, non_jump_velocity, ground_probe, air_rising_friction,
    hull_half_width, stand_height, duck_height, stand_eye, duck_eye, air_duck_lift,
    walk_speed_factor, duck_speed_factor, duck_rate, unduck_rate, land_speed_factor,
    land_penalty_time, land_min_air_time, vel_modifier_recovery,
]);

named_params!(set_sim_param, get_sim_param, sim_param_names, SimParams, [
    ticks_per_step, tick_dt, mouse_count_deg, mouse_delay_ticks, key_delay_ticks, spawn_armor,
    spawn_helmet, ff_damage_scale, spot_fov_half_deg, spot_max_dist, terminate_on_ego_death,
    spawn_jitter_pos, spawn_jitter_yaw, obs_mode, hear_step_radius, hear_shot_radius,
    assist_damage, auto_reset, spawn_deploy, arm_radius_scale, obs_live_compat, obs_nav_hint, obs_aim_hint, route_cache,
    nav_shaping_coef, nav_shaping_gamma, nav_shaping_cap, timeout_penalty, bomb, plant_time, defuse_time,
    defuse_time_kit, bomb_timer, defuse_range, pickup_range, obs_bomb, perceive, radar_spots, radar_dropout,
    perc_miss, perc_miss_per_km, perc_yaw_sd, perc_pitch_sd, perc_dist_sd, perc_fp_rate, perc_delay, perc_sound,
    perc_miss_run, perc_fp_keep, perc_los_frac, perc_track_hold, perc_fp_mate, perc_ego_only, perc_mate_deg, perc_mate_dist_tol,
]);

named_params!(set_reward_param, get_reward_param, reward_param_names, RewardCoef, [
    ego_damage, ego_damage_taken, team_damage, team_damage_taken, ego_kill, ego_assist,
    ego_death, team_kill, team_death, round_win, round_loss, step_penalty, ego_team_damage,
    ego_teamkill, ego_plant, team_plant, opp_plant, ego_defuse, team_defuse, opp_defuse,
]);

named_params!(set_bot_param, get_bot_param, bot_param_names, BotParams, [
    reaction_time, turn_rate, aim_gain, aim_noise, fire_cone, burst_shots, burst_pause,
    move_mode, strafe_period, aim_head, fov_half_deg, recoil_comp, aim_z, aim_lead,
]);

named_params!(set_combat_param, get_combat_param, combat_param_names, CombatParams, [
    arms_armored, neck_needs_helmet, damage_round_bias, air_spread_scale, jump_impulse,
    recoil_scale, tagging_scale, flinch_recovery_rate, fire_subtick_lead,
]);

#[cfg(test)]
mod mate_tests {
    use super::*;

    #[test]
    fn on_teammate_hits_the_body_at_a_consistent_distance_only() {
        let eye = v3(0.0, 0.0, 64.0);
        let (lo, hi) = (v3(1000.0, 0.0, 8.0), v3(1000.0, 0.0, 68.0));
        let chest = v3(1000.0, 0.0, 46.0);
        assert!(on_teammate(eye, chest, 1000.0, lo, hi, 1.5, 0.5));
        assert!(on_teammate(eye, chest, 1300.0, lo, hi, 1.5, 0.5)); // 30% distance error
        assert!(!on_teammate(eye, chest, 2500.0, lo, hi, 1.5, 0.5)); // an enemy far behind the mate
        // 1.2 deg to the side: inside 1.5 deg; 3 deg: outside (half-width at 1000 u is 0.9 deg)
        let side = |deg: f32| v3(1000.0, 1000.0 * deg.to_radians().tan(), 46.0);
        assert!(on_teammate(eye, side(1.2), 1000.0, lo, hi, 1.5, 0.5));
        assert!(!on_teammate(eye, side(3.0), 1000.0, lo, hi, 1.5, 0.5));
        // close range: the body's own width sets the radius (atan(16 / 100) = 9.1 deg)
        let (lo2, hi2) = (v3(100.0, 0.0, 8.0), v3(100.0, 0.0, 68.0));
        assert!(on_teammate(eye, v3(100.0, 12.0, 46.0), 100.0, lo2, hi2, 1.5, 0.5));
        // above the head: clamped to the segment top, 20 deg off
        assert!(!on_teammate(eye, v3(100.0, 0.0, 110.0), 110.0, lo2, hi2, 1.5, 0.5));
    }
}
