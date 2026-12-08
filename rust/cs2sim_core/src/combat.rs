//! Weapon, damage, accuracy and hitbox model as pure functions over small plain structs.
//! No world access and no batching: the env loop calls these per player per 64 Hz tick.
//!
//! Conventions: world units (Source units), seconds, degrees for view/punch angles (yaw
//! counter-clockwise from +X, positive pitch looks down), radians for inaccuracy/spread
//! cone half-angles, z up. Player position is the feet origin.
//!
//! Source tags on constants: SDK (Source SDK 2013), CVAR (CS2 cvar default), VDATA
//! (weapons.vdata), EXTRACT (data/cs2_extract/weapons.json, which is the resolved
//! weapons.vdata at PatchVersion 1.42.0.1), GUESS (to be fitted to traces).
//!
//! Per-tick call order expected by this module (now = tick start time in ROUND-RELATIVE
//! seconds, i.e. a clock restarted every round and kept under ~1000 s; dt = 1/64):
//!   1. `update_reload(def, state, now)`
//!   2. read `inaccuracy(..)` and `state.punch_pitch/yaw` FIRST (the bullet uses the
//!      pre-shot values), then call `try_fire(.., want_fire)` EVERY tick for the held
//!      weapon with the current fire input, including false: it tracks the trigger edge
//!      for semi-auto weapons and starts the empty-clip reload. When it returns true build
//!      the ray with `shot_direction(..)` from the pre-shot values.
//!   3. `decay(def, params, state, now, dt, duck_amount)`

use crate::math::{angle_vectors, v3, V3};

// ---------------------------------------------------------------------------------------
// Hitgroups (SDK shareddefs.h)
// ---------------------------------------------------------------------------------------

pub const HITGROUP_GENERIC: u8 = 0;
pub const HITGROUP_HEAD: u8 = 1;
pub const HITGROUP_CHEST: u8 = 2;
pub const HITGROUP_STOMACH: u8 = 3;
pub const HITGROUP_LEFT_ARM: u8 = 4;
pub const HITGROUP_RIGHT_ARM: u8 = 5;
pub const HITGROUP_LEFT_LEG: u8 = 6;
pub const HITGROUP_RIGHT_LEG: u8 = 7;

// ---------------------------------------------------------------------------------------
// Weapon definitions
// ---------------------------------------------------------------------------------------

/// Static per-weapon data. Where the game data has a `[mode0, mode1]` pair: Glock uses
/// mode 0 (semi-auto); M4A1-S / USP-S use mode 1, which is silencer ON in CS2 (mode 1 is
/// the tracerless one, m_nTracerFrequency [3, 0] / [1, 0], and has the longer
/// m_vecMuzzlePos1). data/cs2_extract REPORT.md and weapons.json `_meta` say the
/// opposite without evidence; this table deliberately disagrees with them.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WeaponDef {
    /// Item definition index (the id the live snapshot reports).
    pub item_id: u16,
    pub name: &'static str,
    /// Melee weapons never fire in v1; they only matter for `max_speed`.
    pub melee: bool,
    /// False = one shot per trigger press.
    pub full_auto: bool,
    /// Base damage per bullet (hp).
    pub damage: f32,
    /// Armored hits deal `damage * armor_ratio / 2` to health.
    pub armor_ratio: f32,
    /// Max bullet range (units).
    pub range: f32,
    /// Damage multiplier per 500 units travelled.
    pub range_modifier: f32,
    pub headshot_multiplier: f32,
    /// Seconds between shots.
    pub cycle_time: f32,
    pub clip_size: i32,
    /// Starting reserve in ROUNDS (game data counts clips; pre-multiplied here).
    pub reserve_ammo: i32,
    /// Seconds from reload start until attacks are allowed again
    /// (m_flDisallowAttackAfterReloadStartDuration); ammo is credited at this time too.
    pub reload_time: f32,
    /// Seconds after deploy before the weapon can fire.
    pub deploy_time: f32,
    /// Player max ground speed while holding this weapon (units/s).
    pub max_speed: f32,
    /// Cone half-angles in radians.
    pub spread: f32,
    pub inacc_crouch: f32,
    pub inacc_stand: f32,
    pub inacc_jump: f32,
    /// Stored for later fitting; not used by the v1 model.
    pub inacc_land: f32,
    /// Added to the fire accumulator per shot.
    pub inacc_fire: f32,
    pub inacc_move: f32,
    /// Fire-accumulator recovery times (seconds per factor-of-10 decay).
    pub recovery_crouch: f32,
    pub recovery_stand: f32,
    pub recovery_crouch_final: f32,
    pub recovery_stand_final: f32,
    /// Recovery time blends initial -> final between these recoil indices.
    pub recovery_start_bullet: i32,
    pub recovery_end_bullet: i32,
    /// Scales the default recoil table. Variances/angle are stored for later fitting and
    /// not used by the v1 model.
    pub recoil_magnitude: f32,
    pub recoil_magnitude_variance: f32,
    pub recoil_angle: f32,
    pub recoil_angle_variance: f32,
    /// Victim velocity modifiers on hit (see `tag_velocity_modifier`).
    pub flinch_large: f32,
    pub flinch_small: f32,
}

/// All values EXTRACT (data/cs2_extract/weapons.json; they agree with the survey's VDATA
/// table for AK-47 / M4A4 / M4A1-S). Item ids are the standard item definition indices.
pub static WEAPONS: [WeaponDef; 7] = [
    WeaponDef {
        item_id: 7,
        name: "weapon_ak47",
        melee: false,
        full_auto: true,
        damage: 36.0,
        armor_ratio: 1.55,
        range: 8192.0,
        range_modifier: 0.98,
        headshot_multiplier: 4.0,
        cycle_time: 0.1,
        clip_size: 30,
        reserve_ammo: 90, // 3 clips
        reload_time: 2.466667,
        deploy_time: 1.0,
        max_speed: 215.0,
        spread: 0.0006,
        inacc_crouch: 0.00481,
        inacc_stand: 0.00641,
        inacc_jump: 0.14076,
        inacc_land: 0.000242,
        inacc_fire: 0.0078,
        inacc_move: 0.17506,
        recovery_crouch: 0.305257,
        recovery_stand: 0.368,
        recovery_crouch_final: 0.419728,
        recovery_stand_final: 0.506,
        recovery_start_bullet: 2,
        recovery_end_bullet: 5,
        recoil_magnitude: 30.0,
        recoil_magnitude_variance: 0.0,
        recoil_angle: 0.0,
        recoil_angle_variance: 70.0,
        flinch_large: 0.4,
        flinch_small: 0.55,
    },
    // The project's "weapon_m4a1" is the M4A4.
    WeaponDef {
        item_id: 16,
        name: "weapon_m4a1",
        melee: false,
        full_auto: true,
        damage: 33.0,
        armor_ratio: 1.4,
        range: 8192.0,
        range_modifier: 0.97,
        headshot_multiplier: 4.0,
        cycle_time: 0.09,
        clip_size: 30,
        reserve_ammo: 120, // 4 clips
        reload_time: 3.066667,
        deploy_time: 1.133333,
        max_speed: 225.0,
        spread: 0.0006,
        inacc_crouch: 0.0041,
        inacc_stand: 0.0049,
        inacc_jump: 0.09727,
        inacc_land: 0.000192,
        inacc_fire: 0.007,
        inacc_move: 0.13788,
        recovery_crouch: 0.2421,
        recovery_stand: 0.338941,
        recovery_crouch_final: 0.332888,
        recovery_stand_final: 0.466044,
        recovery_start_bullet: 2,
        recovery_end_bullet: 5,
        recoil_magnitude: 23.0,
        recoil_magnitude_variance: 0.0,
        recoil_angle: 0.0,
        recoil_angle_variance: 70.0,
        flinch_large: 0.4,
        flinch_small: 0.55,
    },
    WeaponDef {
        item_id: 60,
        name: "weapon_m4a1_silencer",
        melee: false,
        full_auto: true,
        damage: 38.0,
        armor_ratio: 1.4,
        range: 8192.0,
        range_modifier: 0.94,
        headshot_multiplier: 3.475,
        cycle_time: 0.1,
        clip_size: 20,
        reserve_ammo: 60, // 3 clips
        reload_time: 3.066667,
        deploy_time: 1.133333,
        max_speed: 225.0,
        spread: 0.0005, // mode 1 (silencer on); mode 0 is 0.0006
        inacc_crouch: 0.0041,
        inacc_stand: 0.0049,
        inacc_jump: 0.0997,
        inacc_land: 0.000197,
        inacc_fire: 0.007, // mode 1; mode 0 is 0.012
        inacc_move: 0.122, // mode 1; mode 0 is 0.09288
        recovery_crouch: 0.2421,
        recovery_stand: 0.338941,
        recovery_crouch_final: 0.332888,
        recovery_stand_final: 0.466044,
        recovery_start_bullet: 2,
        recovery_end_bullet: 5,
        recoil_magnitude: 21.0,         // mode 1; mode 0 is 25
        recoil_magnitude_variance: 0.0, // mode 1; mode 0 is 3
        recoil_angle: 0.0,
        recoil_angle_variance: 65.0,
        flinch_large: 0.4,
        flinch_small: 0.4,
    },
    WeaponDef {
        item_id: 4,
        name: "weapon_glock",
        melee: false,
        full_auto: false,
        damage: 30.0,
        armor_ratio: 0.94,
        range: 4096.0,
        range_modifier: 0.85,
        headshot_multiplier: 4.0,
        cycle_time: 0.15,
        clip_size: 20,
        reserve_ammo: 60, // 3 clips
        reload_time: 2.266667,
        deploy_time: 1.0,
        max_speed: 240.0,
        spread: 0.002,
        inacc_crouch: 0.0042,
        inacc_stand: 0.0056,
        inacc_jump: 0.08787,
        inacc_land: 0.000185,
        inacc_fire: 0.056,
        inacc_move: 0.01,
        recovery_crouch: 0.2,
        recovery_stand: 0.2,
        recovery_crouch_final: 0.33,
        recovery_stand_final: 0.33,
        recovery_start_bullet: 0,
        recovery_end_bullet: 5,
        recoil_magnitude: 18.0,
        recoil_magnitude_variance: 0.0,
        recoil_angle: 0.0,
        recoil_angle_variance: 20.0,
        flinch_large: 0.5,
        flinch_small: 0.65,
    },
    WeaponDef {
        item_id: 61,
        name: "weapon_usp_silencer",
        melee: false,
        full_auto: false,
        damage: 35.0,
        armor_ratio: 1.01,
        range: 4096.0,
        range_modifier: 0.91,
        headshot_multiplier: 4.0,
        cycle_time: 0.17,
        clip_size: 12,
        reserve_ammo: 24, // 2 clips
        reload_time: 2.2,
        deploy_time: 1.0,
        max_speed: 240.0,
        spread: 0.0015, // mode 1 (silencer on); mode 0 is 0.0025
        inacc_crouch: 0.00368,
        inacc_stand: 0.0049,
        inacc_jump: 0.09448,
        inacc_land: 0.000198, // mode 1; mode 0 is 0.000191
        inacc_fire: 0.052,    // mode 1; mode 0 is 0.071
        inacc_move: 0.01387,
        recovery_crouch: 0.291277,
        recovery_stand: 0.349532,
        recovery_crouch_final: 0.291277,
        recovery_stand_final: 0.349532,
        recovery_start_bullet: 3,
        recovery_end_bullet: 10,
        recoil_magnitude: 23.0, // mode 1; mode 0 is 29
        recoil_magnitude_variance: 0.0,
        recoil_angle: 0.0,
        recoil_angle_variance: 0.0,
        flinch_large: 0.5,
        flinch_small: 0.65,
    },
    KNIFE_CT,
    WeaponDef { item_id: 59, name: "weapon_knife_t", ..KNIFE_CT },
];

/// Knife: damage fields are the game's but unused (melee never fires in v1).
const KNIFE_CT: WeaponDef = WeaponDef {
    item_id: 42,
    name: "weapon_knife",
    melee: true,
    full_auto: false,
    damage: 50.0,
    armor_ratio: 1.7,
    range: 4096.0,
    range_modifier: 0.99,
    headshot_multiplier: 4.0,
    cycle_time: 0.15,
    clip_size: 0,
    reserve_ammo: 0,
    reload_time: 5.0,
    deploy_time: 1.0,
    max_speed: 250.0,
    spread: 0.0,
    inacc_crouch: 0.0,
    inacc_stand: 0.0,
    inacc_jump: 0.0,
    inacc_land: 0.0,
    inacc_fire: 0.0,
    inacc_move: 0.0,
    recovery_crouch: 1.0,
    recovery_stand: 1.0,
    recovery_crouch_final: 1.0, // game data has -1 (unset); initial value reused
    recovery_stand_final: 1.0,
    recovery_start_bullet: 0,
    recovery_end_bullet: 0,
    recoil_magnitude: 0.0,
    recoil_magnitude_variance: 0.0,
    recoil_angle: 0.0,
    recoil_angle_variance: 0.0,
    flinch_large: 0.3,
    flinch_small: 0.3,
};

/// Look up a weapon by item definition index: 7 AK-47, 16 M4A4, 60 M4A1-S, 4 Glock,
/// 61 USP-S, 42 knife (CT), 59 knife (T).
pub fn weapon_def(item_id: u16) -> Option<&'static WeaponDef> {
    WEAPONS.iter().find(|w| w.item_id == item_id)
}

// ---------------------------------------------------------------------------------------
// Tunable model constants
// ---------------------------------------------------------------------------------------

/// One hitbox capsule in player-local coordinates: +x forward (along yaw), +y left, +z up,
/// origin at the feet. `a`/`b` are the segment end points, `radius` in units.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Capsule {
    pub a: V3,
    pub b: V3,
    pub radius: f32,
    pub hitgroup: u8,
}

pub const NUM_HITBOXES: usize = 7;
pub const RECOIL_TABLE_LEN: usize = 30;

/// Every free constant of the combat model. These get fitted to live traces later.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CombatParams {
    // --- damage ---
    /// Hitgroup damage multipliers; head comes from `WeaponDef::headshot_multiplier`.
    pub mult_generic: f32,
    pub mult_chest: f32,
    pub mult_stomach: f32,
    pub mult_arm: f32,
    pub mult_leg: f32,
    /// Armor points lost per point of damage the armor absorbed.
    pub armor_bonus: f32,
    /// Whether arm hits are reduced by kevlar.
    pub arms_armored: bool,

    // --- inaccuracy ---
    /// Fraction of weapon max speed below which movement adds no inaccuracy.
    pub move_inacc_threshold: f32,
    /// Fraction of weapon max speed at which the full `inacc_move` applies.
    pub move_inacc_full: f32,
    /// Exponent of the movement inaccuracy curve.
    pub move_inacc_exponent: f32,
    /// Multiplier on `inacc_jump` while airborne.
    pub air_inacc_scale: f32,

    // --- recoil ---
    /// Bullet direction offset = aim punch * recoil_scale (degrees).
    pub recoil_scale: f32,
    /// Recoil index, burst count and aim punch only start decaying once
    /// `now - last_shot_time > cycle_time * recoil_reset_delay_cycles`.
    pub recoil_reset_delay_cycles: f32,
    /// Recoil index exponential decay rate (1/s) once decaying.
    pub recoil_index_decay: f32,
    /// Aim punch decay once decaying: exponential rate (1/s) then linear (deg/s).
    pub punch_decay_exp: f32,
    pub punch_decay_lin: f32,
    /// Default recoil table shape (see `default_recoil_table`).
    pub recoil_climb_shots: f32,
    pub recoil_pitch_per_magnitude: f32,
    pub recoil_yaw_per_magnitude: f32,
    pub recoil_yaw_period_shots: f32,

    // --- tagging ---
    /// mp_tagging_scale: 0 disables tagging, 1 applies the weapon flinch modifier as is.
    pub tagging_scale: f32,
    /// Floor for the victim's velocity modifier under repeated hits.
    pub tag_min_velocity_modifier: f32,
    /// Velocity modifier recovered per second (on ground, towards 1).
    pub tag_recovery_rate: f32,

    // --- hitboxes ---
    /// Standing (duck_amount 0) and fully crouched (duck_amount 1) capsule layouts; the
    /// pose is the per-capsule linear blend by duck_amount.
    pub hitbox_stand: [Capsule; NUM_HITBOXES],
    pub hitbox_crouch: [Capsule; NUM_HITBOXES],
}

const fn cap(a: V3, b: V3, radius: f32, hitgroup: u8) -> Capsule {
    Capsule { a, b, radius, hitgroup }
}

impl Default for CombatParams {
    fn default() -> Self {
        CombatParams {
            mult_generic: 1.0,  // SDK
            mult_chest: 1.0,    // SDK
            mult_stomach: 1.25, // SDK
            mult_arm: 1.0,      // SDK
            mult_leg: 0.75,     // SDK
            armor_bonus: 0.5,   // SDK (CS ARMOR_BONUS); CS2 value unverified -> fit
            arms_armored: true, // GUESS

            move_inacc_threshold: 0.34, // GUESS (community figure)
            move_inacc_full: 0.95,      // GUESS
            move_inacc_exponent: 0.25,  // GUESS
            air_inacc_scale: 1.0,       // CVAR weapon_air_spread_scale

            recoil_scale: 2.0,              // CVAR weapon_recoil_scale (CS:GO-era default)
            recoil_reset_delay_cycles: 1.1, // GUESS
            recoil_index_decay: 2.0,        // GUESS
            punch_decay_exp: 8.0,           // GUESS
            punch_decay_lin: 18.0,          // GUESS
            recoil_climb_shots: 8.0,        // GUESS
            recoil_pitch_per_magnitude: 0.125, // GUESS (AK: 3.75 deg punch = 7.5 deg bullet climb)
            recoil_yaw_per_magnitude: 0.04, // GUESS (AK: +-1.2 deg punch = +-2.4 deg bullet)
            recoil_yaw_period_shots: 14.0,  // GUESS

            tagging_scale: 1.0,             // CVAR mp_tagging_scale
            tag_min_velocity_modifier: 0.2, // GUESS
            tag_recovery_rate: 0.4,         // GUESS

            // All hitbox dimensions GUESS (no data/cs2_extract/hitboxes.json yet). They
            // contain the live aim points: head z = 61 - 17*duck, chest z = 46 - 12*duck.
            // Hull for reference (SDK/CS): 32x32x72 standing, 54 crouched; eye 64 / 46.
            hitbox_stand: [
                cap(v3(0.0, 0.0, 60.5), v3(0.0, 0.0, 64.5), 4.2, HITGROUP_HEAD),
                cap(v3(0.0, 0.0, 44.0), v3(0.0, 0.0, 53.0), 6.5, HITGROUP_CHEST),
                cap(v3(0.0, 0.0, 34.0), v3(0.0, 0.0, 39.0), 6.0, HITGROUP_STOMACH),
                cap(v3(0.0, 9.5, 52.0), v3(2.0, 10.5, 34.0), 2.6, HITGROUP_LEFT_ARM),
                cap(v3(0.0, -9.5, 52.0), v3(2.0, -10.5, 34.0), 2.6, HITGROUP_RIGHT_ARM),
                cap(v3(0.0, 4.5, 30.0), v3(0.0, 5.0, 4.0), 3.8, HITGROUP_LEFT_LEG),
                cap(v3(0.0, -4.5, 30.0), v3(0.0, -5.0, 4.0), 3.8, HITGROUP_RIGHT_LEG),
            ],
            hitbox_crouch: [
                cap(v3(1.0, 0.0, 43.5), v3(1.0, 0.0, 47.5), 4.2, HITGROUP_HEAD),
                cap(v3(0.0, 0.0, 29.0), v3(0.0, 0.0, 36.0), 6.5, HITGROUP_CHEST),
                cap(v3(0.0, 0.0, 21.0), v3(0.0, 0.0, 25.0), 6.0, HITGROUP_STOMACH),
                cap(v3(2.0, 9.5, 38.0), v3(6.0, 10.5, 24.0), 2.6, HITGROUP_LEFT_ARM),
                cap(v3(2.0, -9.5, 38.0), v3(6.0, -10.5, 24.0), 2.6, HITGROUP_RIGHT_ARM),
                cap(v3(2.0, 5.0, 19.0), v3(7.0, 5.5, 4.0), 3.8, HITGROUP_LEFT_LEG),
                cap(v3(2.0, -5.0, 19.0), v3(7.0, -5.5, 4.0), 3.8, HITGROUP_RIGHT_LEG),
            ],
        }
    }
}

#[inline(always)]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

// ---------------------------------------------------------------------------------------
// Damage
// ---------------------------------------------------------------------------------------

/// Damage of one bullet hit. Returns `(hp_damage, armor_damage)`, both >= 0.
///
/// `distance` is the bullet travel distance in units; beyond `def.range` the result is
/// `(0, 0)`. Hitgroup ids follow Source (0 generic .. 7 right leg).
///
/// Formula (classic CS `OnTakeDamage`, SDK-era; CS2 details unverified):
///   dmg   = damage * range_modifier^(distance/500) * hitgroup_multiplier      (float)
///   armored = head: helmet AND armor > 0; generic/chest/stomach: armor > 0;
///             arms: armor > 0 if `params.arms_armored`; legs: never
///   if armored:
///     hp    = dmg * armor_ratio/2
///     spent = (dmg - hp) * armor_bonus
///     if spent > armor:            // armor absorbs only what it has left
///         spent = armor; hp = dmg - armor / armor_bonus
///   else: hp = dmg, spent = 0
/// Everything stays in f32 until the end; hp and armor loss are then truncated toward
/// zero independently (GUESS: truncation point is not sourced). The alternative is that
/// the game truncates the REMAINING armor (100 - 4.05 -> 95, loss 5 instead of 4); one
/// live AK body shot on 100 armor tells 96 from 95. Not changed until that is measured.
pub fn compute_damage(
    def: &WeaponDef,
    params: &CombatParams,
    distance: f32,
    hitgroup: u8,
    victim_armor: i32,
    victim_has_helmet: bool,
) -> (i32, i32) {
    if distance > def.range {
        return (0, 0);
    }
    let has_armor = victim_armor > 0;
    let (mult, armored) = match hitgroup {
        HITGROUP_HEAD => (def.headshot_multiplier, has_armor && victim_has_helmet),
        HITGROUP_CHEST => (params.mult_chest, has_armor),
        HITGROUP_STOMACH => (params.mult_stomach, has_armor),
        HITGROUP_LEFT_ARM | HITGROUP_RIGHT_ARM => (params.mult_arm, has_armor && params.arms_armored),
        HITGROUP_LEFT_LEG | HITGROUP_RIGHT_LEG => (params.mult_leg, false),
        _ => (params.mult_generic, has_armor),
    };
    let dmg = def.damage * def.range_modifier.powf(distance / 500.0) * mult;
    if !armored {
        return (dmg as i32, 0);
    }
    let armor = victim_armor as f32;
    let mut hp = dmg * def.armor_ratio * 0.5;
    let mut spent = (dmg - hp) * params.armor_bonus;
    if spent > armor {
        spent = armor;
        hp = dmg - armor / params.armor_bonus;
    }
    ((hp.max(0.0)) as i32, (spent.max(0.0)) as i32)
}

// ---------------------------------------------------------------------------------------
// Recoil table
// ---------------------------------------------------------------------------------------

/// Per-weapon recoil pattern: entry `i` is the aim punch delta in degrees (before
/// `recoil_scale`) added AFTER the shot fired at recoil index `i` (so the first bullet of
/// a spray is unaffected). Negative pitch = up, positive yaw = left. Indices past the end
/// reuse the last entry. Replaceable at runtime with extracted/fitted data.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RecoilTable {
    pub d_pitch: [f32; RECOIL_TABLE_LEN],
    pub d_yaw: [f32; RECOIL_TABLE_LEN],
}

/// GUESS placeholder pattern, NOT the game's: a monotone upward climb that decelerates
/// and saturates after `recoil_climb_shots` shots at `recoil_magnitude *
/// recoil_pitch_per_magnitude` degrees of punch, followed by a sinusoidal left/right
/// drift of amplitude `recoil_magnitude * recoil_yaw_per_magnitude` and period
/// `recoil_yaw_period_shots`.
pub fn default_recoil_table(def: &WeaponDef, params: &CombatParams) -> RecoilTable {
    let total_pitch = -def.recoil_magnitude * params.recoil_pitch_per_magnitude;
    let yaw_amp = def.recoil_magnitude * params.recoil_yaw_per_magnitude;
    let climb = params.recoil_climb_shots.max(1.0);
    // Cumulative punch after n shots.
    let cum_pitch = |n: f32| {
        let x = (n / climb).min(1.0);
        total_pitch * x * (2.0 - x)
    };
    let cum_yaw = |n: f32| {
        let k = (n - climb).max(0.0);
        yaw_amp * (std::f32::consts::TAU * k / params.recoil_yaw_period_shots).sin()
    };
    let mut t = RecoilTable { d_pitch: [0.0; RECOIL_TABLE_LEN], d_yaw: [0.0; RECOIL_TABLE_LEN] };
    for i in 0..RECOIL_TABLE_LEN {
        let n = i as f32;
        t.d_pitch[i] = cum_pitch(n + 1.0) - cum_pitch(n);
        t.d_yaw[i] = cum_yaw(n + 1.0) - cum_yaw(n);
    }
    t
}

// ---------------------------------------------------------------------------------------
// Per-player weapon state
// ---------------------------------------------------------------------------------------

/// Mutable state of the weapon a player holds. Times are absolute seconds on the same
/// clock as the `now` arguments.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WeaponState {
    /// Rounds in the magazine / in reserve.
    pub clip: i32,
    pub reserve: i32,
    /// Earliest time the next shot may fire.
    pub next_attack_time: f32,
    pub reloading: bool,
    /// Valid while `reloading`: ammo is credited and firing unlocks at this time.
    pub reload_end_time: f32,
    /// Cannot fire before this time.
    pub deploy_end_time: f32,
    /// Accumulated fire inaccuracy (radians).
    pub fire_inaccuracy: f32,
    /// Position in the recoil table; +1 per shot, decays when not firing.
    pub recoil_index: f32,
    /// Shots since the trigger discipline last lapsed (reset when not firing).
    pub shots_in_burst: i32,
    pub last_shot_time: f32,
    /// Aim punch in degrees (before `recoil_scale`); negative pitch = up.
    pub punch_pitch: f32,
    pub punch_yaw: f32,
    /// Fire input on the previous `try_fire` call (semi-auto edge detection).
    pub fire_held: bool,
    /// Time-carry chain of the current run of back-to-back shots: tick time of its first
    /// shot and the number of shots since. `next_attack_time = carry_anchor_time +
    /// carry_shots * cycle_time`, one multiply instead of a running f32 sum, so the due
    /// times do not drift with the clock value.
    pub carry_anchor_time: f32,
    pub carry_shots: i32,
}

impl WeaponState {
    /// Full clip, full reserve, ready to fire immediately.
    pub fn new(def: &WeaponDef) -> WeaponState {
        WeaponState {
            clip: def.clip_size,
            reserve: def.reserve_ammo,
            next_attack_time: 0.0,
            reloading: false,
            reload_end_time: 0.0,
            deploy_end_time: 0.0,
            fire_inaccuracy: 0.0,
            recoil_index: 0.0,
            shots_in_burst: 0,
            last_shot_time: -1000.0,
            punch_pitch: 0.0,
            punch_yaw: 0.0,
            fire_held: false,
            carry_anchor_time: 0.0,
            carry_shots: 0,
        }
    }
}

/// Start the draw animation at `now` (weapon switch): cancels a reload and blocks firing
/// for `def.deploy_time`.
pub fn deploy(def: &WeaponDef, state: &mut WeaponState, now: f32) {
    state.reloading = false;
    state.deploy_end_time = now + def.deploy_time;
}

/// Begin a reload at `now`. Returns false (and does nothing) when already reloading, the
/// clip is full, the reserve is empty or the weapon is melee.
pub fn start_reload(def: &WeaponDef, state: &mut WeaponState, now: f32) -> bool {
    if def.melee || state.reloading || state.clip >= def.clip_size || state.reserve <= 0 {
        return false;
    }
    state.reloading = true;
    state.reload_end_time = now + def.reload_time;
    true
}

/// Finish a pending reload once `now >= reload_end_time`: tops the clip up from the
/// reserve (rounds). Returns true on the call that credits the ammo.
/// GUESS: the game credits ammo somewhat before the attack lockout ends; v1 uses one time.
pub fn update_reload(def: &WeaponDef, state: &mut WeaponState, now: f32) -> bool {
    if !state.reloading || now + time_eps(now) < state.reload_end_time {
        return false;
    }
    let take = (def.clip_size - state.clip).min(state.reserve).max(0);
    state.clip += take;
    state.reserve -= take;
    state.reloading = false;
    true
}

/// Slack for time comparisons so f32 rounding of a due time cannot delay a shot by a
/// whole tick when the due time coincides with a tick time. Numerical, not a model value:
/// about 4 f32 ulps of `now`, floored at 1e-5 s. It must stay well under the smallest gap
/// between a due time and the previous tick (0.6 ms for the M4A4), which holds for
/// `now` < ~1000 s; hence the round-relative clock requirement.
#[inline(always)]
fn time_eps(now: f32) -> f32 {
    (now.abs() * 4e-7).max(1e-5)
}

/// Attempt to fire at tick time `now` (tick length `dt`, seconds). Returns true when a
/// bullet leaves the barrel this tick (at most one per call; all v1 cycle times exceed
/// 1/64 s).
///
/// Must be called every tick for the held weapon with the current `want_fire`, including
/// false: the semi-auto trigger edge is tracked here, so a caller that only calls it on
/// fire ticks never sees the release and a semi-auto weapon fires once ever.
///
/// Refuses while reloading, deploying, cycling, for melee, and for semi-auto weapons
/// unless `want_fire` rose since the previous call. An empty clip starts a reload instead,
/// whatever `want_fire` is, on the first call at or after `next_attack_time`: so the
/// auto-reload begins one fire cycle after the last round, not on the tick of that shot
/// (INFERRED from the Source ItemPostFrame order; to be checked against a live trace).
///
/// `now` must be round-relative seconds (see the module doc): absolute f32 timestamps
/// lose the resolution the fire timing needs once they reach thousands of seconds.
///
/// Fire rate uses time-carry: when the shot was due within this tick the next due time is
/// one more `cycle_time` along the chain anchored at the chain's first shot, otherwise
/// (idle) the chain restarts at `now`, so the average rate is exact and not quantised to
/// ticks.
///
/// On a shot: clip -= 1, `fire_inaccuracy += def.inacc_fire`, aim punch += the table
/// entry at the current recoil index, then recoil index += 1. The bullet itself must use
/// the inaccuracy and punch read BEFORE this call.
pub fn try_fire(
    def: &WeaponDef,
    table: &RecoilTable,
    state: &mut WeaponState,
    now: f32,
    dt: f32,
    want_fire: bool,
) -> bool {
    let pressed = want_fire && !state.fire_held;
    state.fire_held = want_fire;
    let eps = time_eps(now);
    if def.melee || state.reloading || now + eps < state.deploy_end_time || now + eps < state.next_attack_time {
        return false;
    }
    if state.clip <= 0 {
        start_reload(def, state, now);
        return false;
    }
    if !want_fire || (!def.full_auto && !pressed) {
        return false;
    }
    let due_this_tick = state.next_attack_time > now - dt;
    if !due_this_tick {
        state.carry_anchor_time = now;
        state.carry_shots = 0;
    }
    state.carry_shots += 1;
    state.next_attack_time = state.carry_anchor_time + state.carry_shots as f32 * def.cycle_time;

    state.clip -= 1;
    state.fire_inaccuracy += def.inacc_fire;
    let idx = (state.recoil_index.max(0.0) as usize).min(RECOIL_TABLE_LEN - 1);
    state.punch_pitch += table.d_pitch[idx];
    state.punch_yaw += table.d_yaw[idx];
    state.recoil_index += 1.0;
    state.shots_in_burst += 1;
    state.last_shot_time = now;
    true
}

/// Fire-accumulator recovery time (seconds per factor-of-10 decay) for the current stance
/// and recoil index. Stand/crouch are blended linearly by `duck_amount`; initial -> final
/// linearly in recoil index between the transition bullets (GUESS: blend shapes).
pub fn recovery_time(def: &WeaponDef, state: &WeaponState, duck_amount: f32) -> f32 {
    let duck = duck_amount.clamp(0.0, 1.0);
    let initial = lerp(def.recovery_stand, def.recovery_crouch, duck);
    let fin = lerp(def.recovery_stand_final, def.recovery_crouch_final, duck);
    let span = (def.recovery_end_bullet - def.recovery_start_bullet) as f32;
    let t = if span > 0.0 {
        ((state.recoil_index - def.recovery_start_bullet as f32) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    lerp(initial, fin, t)
}

/// Advance the passive recovery by `dt` seconds; call once per tick after `try_fire`.
///   - fire accumulator *= 10^(-dt / recovery_time)   (always)
///   - once `now - last_shot_time > cycle_time * recoil_reset_delay_cycles` (not firing):
///     burst count resets, recoil index *= exp(-recoil_index_decay * dt), aim punch
///     magnitude *= exp(-punch_decay_exp * dt) then -= punch_decay_lin * dt (floored at 0).
/// GUESS: during a continuous spray the punch does not decay, so the recoil table's
/// running sum is exactly the per-shot bullet offset / recoil_scale.
pub fn decay(
    def: &WeaponDef,
    params: &CombatParams,
    state: &mut WeaponState,
    now: f32,
    dt: f32,
    duck_amount: f32,
) {
    let rt = recovery_time(def, state, duck_amount).max(1e-4);
    state.fire_inaccuracy *= 10f32.powf(-dt / rt);

    if now - state.last_shot_time > def.cycle_time * params.recoil_reset_delay_cycles {
        state.shots_in_burst = 0;
        state.recoil_index *= (-params.recoil_index_decay * dt).exp();
        let mag = (state.punch_pitch * state.punch_pitch + state.punch_yaw * state.punch_yaw).sqrt();
        if mag > 0.0 {
            let new_mag = (mag * (-params.punch_decay_exp * dt).exp() - params.punch_decay_lin * dt).max(0.0);
            let k = new_mag / mag;
            state.punch_pitch *= k;
            state.punch_yaw *= k;
        }
    }
}

/// Total inaccuracy cone half-angle in radians (excluding `def.spread`, which
/// `shot_direction` samples separately).
///
///   base = lerp(inacc_stand, inacc_crouch, duck_amount)
///   on ground: + inacc_move * clamp((speed_2d/max_speed - threshold) / (full - threshold), 0, 1)^exponent
///   airborne:  + inacc_jump * air_inacc_scale   (v1: constant while airborne, no move term)
///   + state.fire_inaccuracy
///
/// `speed_2d` in units/s, `duck_amount` in [0, 1].
pub fn inaccuracy(
    def: &WeaponDef,
    params: &CombatParams,
    state: &WeaponState,
    speed_2d: f32,
    on_ground: bool,
    duck_amount: f32,
) -> f32 {
    let base = lerp(def.inacc_stand, def.inacc_crouch, duck_amount.clamp(0.0, 1.0));
    let motion = if !on_ground {
        def.inacc_jump * params.air_inacc_scale
    } else if def.max_speed > 0.0 {
        let span = (params.move_inacc_full - params.move_inacc_threshold).max(1e-6);
        let x = ((speed_2d / def.max_speed - params.move_inacc_threshold) / span).clamp(0.0, 1.0);
        if x > 0.0 {
            def.inacc_move * x.powf(params.move_inacc_exponent)
        } else {
            0.0
        }
    } else {
        0.0
    };
    base + motion + state.fire_inaccuracy
}

/// Unit bullet direction.
///
/// The aim direction is the forward vector of `(view_pitch + punch_pitch * recoil_scale,
/// view_yaw + punch_yaw * recoil_scale)` (degrees). It is perturbed by two independent
/// radial samples, one of radius `inaccuracy * u[0]` at angle `2*pi*u[1]` and one of
/// radius `spread * u[2]` at angle `2*pi*u[3]` (radians, small-angle tangent offsets):
///   dir = normalize(fwd + right * x + up * y)
/// `u` are four independent uniforms in [0, 1).
/// GUESS: radius uniform in [0, r] (centre-weighted, as classic CS); the CS2 radial
/// distribution is not sourced.
pub fn shot_direction(
    params: &CombatParams,
    view_pitch: f32,
    view_yaw: f32,
    punch_pitch: f32,
    punch_yaw: f32,
    inaccuracy: f32,
    spread: f32,
    u: [f32; 4],
) -> V3 {
    let (fwd, right, up) = angle_vectors(
        view_pitch + punch_pitch * params.recoil_scale,
        view_yaw + punch_yaw * params.recoil_scale,
    );
    let (s1, c1) = (std::f32::consts::TAU * u[1]).sin_cos();
    let (s2, c2) = (std::f32::consts::TAU * u[3]).sin_cos();
    let r1 = inaccuracy * u[0];
    let r2 = spread * u[2];
    let x = r1 * c1 + r2 * c2;
    let y = r1 * s1 + r2 * s2;
    (fwd + right * x + up * y).normalized()
}

// ---------------------------------------------------------------------------------------
// Hitboxes
// ---------------------------------------------------------------------------------------

/// World-space capsules of a player at feet position `player_pos`, facing `player_yaw_deg`,
/// with `duck_amount` in [0, 1] blending the standing and crouching layouts.
pub fn player_capsules(
    player_pos: V3,
    player_yaw_deg: f32,
    duck_amount: f32,
    params: &CombatParams,
) -> [Capsule; NUM_HITBOXES] {
    let duck = duck_amount.clamp(0.0, 1.0);
    let (sy, cy) = player_yaw_deg.to_radians().sin_cos();
    // Local +x -> forward (cy, sy), local +y -> left (-sy, cy).
    let to_world = |p: V3| player_pos + v3(p.x * cy - p.y * sy, p.x * sy + p.y * cy, p.z);
    let mut out = params.hitbox_stand;
    for i in 0..NUM_HITBOXES {
        let (s, c) = (&params.hitbox_stand[i], &params.hitbox_crouch[i]);
        out[i].a = to_world(s.a + (c.a - s.a) * duck);
        out[i].b = to_world(s.b + (c.b - s.b) * duck);
        out[i].radius = lerp(s.radius, c.radius, duck);
    }
    out
}

/// Nearest intersection of the ray `o + t*d` (d unit, t >= 0) with a sphere; t = 0 when
/// `o` is inside.
fn ray_sphere(o: V3, d: V3, c: V3, r: f32) -> Option<f32> {
    let oc = o - c;
    let b = oc.dot(d);
    let cc = oc.len_sq() - r * r;
    if cc <= 0.0 {
        return Some(0.0);
    }
    let h = b * b - cc;
    if h < 0.0 {
        return None;
    }
    let t = -b - h.sqrt();
    (t >= 0.0).then_some(t)
}

/// Exact nearest intersection of the ray `o + t*d` (d unit, t >= 0) with a capsule;
/// t = 0 when `o` is inside the capsule.
fn ray_capsule(o: V3, d: V3, a: V3, b: V3, r: f32) -> Option<f32> {
    let ba = b - a;
    let oa = o - a;
    let baba = ba.dot(ba);
    let bard = ba.dot(d);
    let baoa = ba.dot(oa);
    let rdoa = d.dot(oa);
    let oaoa = oa.dot(oa);

    // Inside test: distance from o to the segment.
    let s = if baba > 0.0 { (baoa / baba).clamp(0.0, 1.0) } else { 0.0 };
    if (oa - ba * s).len_sq() <= r * r {
        return Some(0.0);
    }

    let qa = baba - bard * bard;
    if qa > 1e-6 * baba.max(1e-12) {
        // Infinite cylinder around the axis.
        let qb = baba * rdoa - baoa * bard;
        let qc = baba * oaoa - baoa * baoa - r * r * baba;
        let h = qb * qb - qa * qc;
        if h < 0.0 {
            return None; // misses the cylinder, so it misses the caps too
        }
        let t = (-qb - h.sqrt()) / qa;
        let y = baoa + t * bard;
        if y > 0.0 && y < baba {
            return (t >= 0.0).then_some(t);
        }
        // Entry is beyond one end: only that end's sphere can be hit first.
        return ray_sphere(o, d, if y <= 0.0 { a } else { b }, r);
    }
    // Ray parallel to the axis (or degenerate capsule): nearest of the two end spheres.
    match (ray_sphere(o, d, a, r), ray_sphere(o, d, b, r)) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, y) => x.or(y),
    }
}

/// Closest hitbox hit of a bullet ray against one player.
///
/// `origin`/`dir` (unit) in world space, `max_dist` in units, `player_pos` = feet origin.
/// Returns `(distance along the ray, hitgroup)` of the nearest capsule hit within
/// `max_dist`, or None. Ties between overlapping capsules go to the nearer surface.
pub fn ray_vs_player(
    origin: V3,
    dir: V3,
    max_dist: f32,
    player_pos: V3,
    player_yaw_deg: f32,
    duck_amount: f32,
    params: &CombatParams,
) -> Option<(f32, u8)> {
    // Advance the origin to the point of closest approach to the player's middle so the
    // intersection math runs on small numbers (f32 precision at long range), and reject
    // rays that pass farther than any capsule can reach.
    let centre = player_pos + v3(0.0, 0.0, 36.0);
    let t0 = (centre - origin).dot(dir).max(0.0);
    let near = origin + dir * t0;
    const BOUND_RADIUS: f32 = 48.0; // > half hull height 36 + any capsule offset/radius
    if (near - centre).len_sq() > BOUND_RADIUS * BOUND_RADIUS {
        return None;
    }
    // Start the local ray just outside the bound so entry points stay at t >= 0.
    let back = t0.min(2.0 * BOUND_RADIUS);
    let start = near - dir * back;
    let base_t = t0 - back;

    let caps = player_capsules(player_pos, player_yaw_deg, duck_amount, params);
    let mut best: Option<(f32, u8)> = None;
    for c in caps.iter() {
        if let Some(t) = ray_capsule(start, dir, c.a, c.b, c.radius) {
            let t = base_t + t;
            if t <= max_dist && best.map_or(true, |(bt, _)| t < bt) {
                best = Some((t, c.hitgroup));
            }
        }
    }
    best
}

// ---------------------------------------------------------------------------------------
// Tagging
// ---------------------------------------------------------------------------------------

/// Multiplier applied to the victim's velocity modifier when hit by `attacker_def`.
///
/// GUESS selection rule: the weapon's "large flinch" modifier applies to unarmored hits
/// (`armored` = the armor actually reduced this hit) and to all head hits, the "small
/// flinch" modifier to armored body hits. `tagging_scale` blends towards 1 (no slow).
/// The caller applies `vm = max(vm * m, params.tag_min_velocity_modifier)` and recovers
/// with `tag_recover`.
pub fn tag_velocity_modifier(attacker_def: &WeaponDef, params: &CombatParams, hitgroup: u8, armored: bool) -> f32 {
    let m = if hitgroup == HITGROUP_HEAD || !armored {
        attacker_def.flinch_large // VDATA
    } else {
        attacker_def.flinch_small // VDATA
    };
    (1.0 - (1.0 - m) * params.tagging_scale).clamp(0.0, 1.0)
}

/// Velocity modifier after `dt` seconds of recovery (linear towards 1; apply only while
/// on the ground).
pub fn tag_recover(params: &CombatParams, velocity_modifier: f32, dt: f32) -> f32 {
    (velocity_modifier + params.tag_recovery_rate * dt).min(1.0)
}

// ---------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng;

    const DT: f32 = 1.0 / 64.0;
    const AK: u16 = 7;
    const M4A4: u16 = 16;

    fn ak() -> &'static WeaponDef {
        weapon_def(AK).unwrap()
    }

    #[test]
    fn weapon_table_lookup() {
        for (id, name, speed) in [
            (7u16, "weapon_ak47", 215.0f32),
            (16, "weapon_m4a1", 225.0),
            (60, "weapon_m4a1_silencer", 225.0),
            (4, "weapon_glock", 240.0),
            (61, "weapon_usp_silencer", 240.0),
            (42, "weapon_knife", 250.0),
            (59, "weapon_knife_t", 250.0),
        ] {
            let d = weapon_def(id).unwrap_or_else(|| panic!("missing {id}"));
            assert_eq!(d.name, name);
            assert_eq!(d.max_speed, speed);
            assert_eq!(d.item_id, id);
        }
        assert!(weapon_def(9999).is_none());
        assert!(weapon_def(42).unwrap().melee && weapon_def(59).unwrap().melee);
        assert_eq!(weapon_def(60).unwrap().headshot_multiplier, 3.475);
        assert_eq!(weapon_def(60).unwrap().clip_size, 20);
    }

    #[test]
    fn damage_spot_checks() {
        let p = CombatParams::default();
        let m4 = weapon_def(M4A4).unwrap();
        // AK chest.
        assert_eq!(compute_damage(ak(), &p, 0.0, HITGROUP_CHEST, 0, false), (36, 0));
        // 36 * 0.775 = 27.9 -> 27; absorbed 8.1 * 0.5 = 4.05 -> 4 armor.
        assert_eq!(compute_damage(ak(), &p, 0.0, HITGROUP_CHEST, 100, false), (27, 4));
        // AK head: 144 unarmored / no helmet, 111.6 -> 111 with helmet.
        assert_eq!(compute_damage(ak(), &p, 0.0, HITGROUP_HEAD, 0, false), (144, 0));
        assert_eq!(compute_damage(ak(), &p, 0.0, HITGROUP_HEAD, 100, false), (144, 0));
        assert_eq!(compute_damage(ak(), &p, 0.0, HITGROUP_HEAD, 100, true), (111, 16));
        // M4A4 chest armored: 33 * 0.7 = 23.1 -> 23.
        assert_eq!(compute_damage(m4, &p, 0.0, HITGROUP_CHEST, 100, true), (23, 4));
        // Stomach 1.25x, legs 0.75x and never armored.
        assert_eq!(compute_damage(ak(), &p, 0.0, HITGROUP_STOMACH, 0, false), (45, 0));
        assert_eq!(compute_damage(ak(), &p, 0.0, HITGROUP_STOMACH, 100, true), (34, 5));
        for hg in [HITGROUP_LEFT_LEG, HITGROUP_RIGHT_LEG] {
            assert_eq!(compute_damage(ak(), &p, 0.0, hg, 0, false), (27, 0));
            assert_eq!(compute_damage(ak(), &p, 0.0, hg, 100, true), (27, 0));
        }
        // Arms are armored like the chest by default.
        assert_eq!(compute_damage(ak(), &p, 0.0, HITGROUP_LEFT_ARM, 100, false), (27, 4));
        assert_eq!(compute_damage(ak(), &p, 0.0, HITGROUP_RIGHT_ARM, 0, false), (36, 0));
        // M4A1-S head uses its own 3.475 multiplier: 38 * 3.475 = 132.05.
        assert_eq!(compute_damage(weapon_def(60).unwrap(), &p, 0.0, HITGROUP_HEAD, 0, false), (132, 0));
    }

    #[test]
    fn damage_range_falloff() {
        let p = CombatParams::default();
        // 36 * 0.98^(d/500): 35.28, 34.57, 33.21.
        assert_eq!(compute_damage(ak(), &p, 500.0, HITGROUP_CHEST, 0, false).0, 35);
        assert_eq!(compute_damage(ak(), &p, 1000.0, HITGROUP_CHEST, 0, false).0, 34);
        assert_eq!(compute_damage(ak(), &p, 2000.0, HITGROUP_CHEST, 0, false).0, 33);
        // M4A1-S falls off faster: 38 * 0.94^4 = 29.67.
        assert_eq!(compute_damage(weapon_def(60).unwrap(), &p, 2000.0, HITGROUP_CHEST, 0, false).0, 29);
        // Beyond weapon range nothing.
        assert_eq!(compute_damage(ak(), &p, 9000.0, HITGROUP_CHEST, 0, false), (0, 0));
    }

    #[test]
    fn damage_low_armor_fallback() {
        let p = CombatParams::default();
        // AK chest wants to spend 4.05 armor; with 2 left the armor absorbs only 2/0.5 = 4
        // damage: hp = 36 - 4 = 32, armor loss 2.
        assert_eq!(compute_damage(ak(), &p, 0.0, HITGROUP_CHEST, 2, false), (32, 2));
        // Monotone: less armor never means less hp damage.
        let mut last = 0;
        for armor in (0..=100).rev() {
            let (hp, spent) = compute_damage(ak(), &p, 0.0, HITGROUP_CHEST, armor, false);
            assert!(hp >= last && spent <= armor && hp <= 36);
            last = hp;
        }
        assert_eq!(last, 36);
    }

    /// Hold fire from t=0 for `ticks` 64 Hz ticks; returns the shot tick indices.
    fn hold_fire(def: &WeaponDef, state: &mut WeaponState, ticks: usize) -> Vec<usize> {
        let p = CombatParams::default();
        let table = default_recoil_table(def, &p);
        let mut shots = Vec::new();
        for i in 0..ticks {
            let now = i as f32 * DT;
            update_reload(def, state, now);
            if try_fire(def, &table, state, now, DT, true) {
                shots.push(i);
            }
            decay(def, &p, state, now, DT, 0.0);
        }
        shots
    }

    #[test]
    fn fire_rate_ak() {
        let mut s = WeaponState::new(ak());
        let shots = hold_fire(ak(), &mut s, 192); // 3.0 s
        assert_eq!(shots.len(), 30, "shots {shots:?}");
        assert_eq!(shots.iter().filter(|&&i| i < 64).count(), 10);
        assert_eq!(shots.iter().filter(|&&i| (64..128).contains(&i)).count(), 10);
        // Time-carry: shot k fires on the first tick at or after k * 0.1 s.
        for (k, &i) in shots.iter().enumerate() {
            assert_eq!(i, (k as f64 * 0.1 * 64.0 - 1e-6).ceil() as usize, "shot {k}");
        }
        assert_eq!(s.clip, 0);
        assert_eq!(s.shots_in_burst, 30);
        assert!(s.punch_pitch < 0.0, "spray must kick up");
        // The auto reload starts one cycle after the last shot (tick 186 -> due 3.0 s =
        // tick 192), not with it.
        assert!(!s.reloading);
        let table = default_recoil_table(ak(), &CombatParams::default());
        assert!(!try_fire(ak(), &table, &mut s, 192.0 * DT, DT, true));
        assert!(s.reloading, "auto reload must start once the last shot's cycle is over");
    }

    #[test]
    fn fire_rate_m4a4() {
        let def = weapon_def(M4A4).unwrap();
        let mut s = WeaponState::new(def);
        // Due times 0, 0.09, ..., 0.90 fall inside ticks 0..63 (t <= 0.984): 11 shots.
        assert_eq!(hold_fire(def, &mut s, 64).len(), 11);
        // Long-run rate: 2.6 s -> due times up to 2.59375 -> floor(2.59375/0.09)+1 = 29.
        let mut s = WeaponState::new(def);
        assert_eq!(hold_fire(def, &mut s, 167).len(), 29);
    }

    #[test]
    fn idle_resets_time_carry_and_semi_auto_needs_press() {
        let p = CombatParams::default();
        let table = default_recoil_table(ak(), &p);
        let mut s = WeaponState::new(ak());
        assert!(try_fire(ak(), &table, &mut s, 0.0, DT, true));
        // Idle for a long time: next due time is measured from the new shot, not the old.
        assert!(!try_fire(ak(), &table, &mut s, 1.0, DT, false));
        assert!(try_fire(ak(), &table, &mut s, 5.0, DT, true));
        assert!((s.next_attack_time - 5.1).abs() < 1e-4);
        assert!(!try_fire(ak(), &table, &mut s, 5.0 + DT, DT, true));

        let glock = weapon_def(4).unwrap();
        let gt = default_recoil_table(glock, &p);
        let mut s = WeaponState::new(glock);
        let mut shots = 0;
        for i in 0..64 {
            shots += try_fire(glock, &gt, &mut s, i as f32 * DT, DT, true) as i32;
        }
        assert_eq!(shots, 1, "held trigger fires a semi-auto once");
        // Tapping every 16 ticks (0.25 s > cycle 0.15) fires each press.
        let mut s = WeaponState::new(glock);
        let mut shots = 0;
        for i in 0..64 {
            shots += try_fire(glock, &gt, &mut s, i as f32 * DT, DT, i % 16 == 0) as i32;
        }
        assert_eq!(shots, 4);

        // Knife never fires; deploy blocks firing.
        let knife = weapon_def(42).unwrap();
        let mut s = WeaponState::new(knife);
        assert!(!try_fire(knife, &table, &mut s, 0.0, DT, true));
        let mut s = WeaponState::new(ak());
        deploy(ak(), &mut s, 10.0);
        assert!(!try_fire(ak(), &table, &mut s, 10.5, DT, true));
        assert!(try_fire(ak(), &table, &mut s, 11.0, DT, true));
    }

    #[test]
    fn reload_timing_and_reserve() {
        let p = CombatParams::default();
        let table = default_recoil_table(ak(), &p);
        let mut s = WeaponState::new(ak());
        assert!(!start_reload(ak(), &mut s, 0.0), "full clip cannot reload");
        // 193 ticks: the 30th shot is on tick 186 and its cycle ends at 3.0 s = tick 192,
        // which is where the auto reload starts.
        let shots = hold_fire(ak(), &mut s, 193);
        assert_eq!((shots.len(), shots[29]), (30, 186));
        let t_start = 192.0 * DT;
        assert!(s.reloading);
        assert!((s.reload_end_time - (t_start + 2.466667)).abs() < 1e-4);
        // Just before the end: nothing credited, cannot fire.
        let before = s.reload_end_time - 0.01;
        assert!(!update_reload(ak(), &mut s, before));
        assert!(!try_fire(ak(), &table, &mut s, before, DT, true));
        assert_eq!((s.clip, s.reserve), (0, 90));
        // At the end: credited once, can fire again.
        let end = s.reload_end_time;
        assert!(update_reload(ak(), &mut s, end));
        assert!(!update_reload(ak(), &mut s, end));
        assert_eq!((s.clip, s.reserve), (30, 60));
        assert!(try_fire(ak(), &table, &mut s, end, DT, true));
        // Manual partial reload takes only what is missing.
        assert!(start_reload(ak(), &mut s, end + 1.0));
        assert!(update_reload(ak(), &mut s, end + 1.0 + 2.466667));
        assert_eq!((s.clip, s.reserve), (30, 59));
        // Reserve is finite: partial fill, then no reload at all.
        s.clip = 0;
        s.reserve = 7;
        assert!(start_reload(ak(), &mut s, 100.0));
        assert!(update_reload(ak(), &mut s, 103.0));
        assert_eq!((s.clip, s.reserve), (7, 0));
        s.clip = 0;
        assert!(!start_reload(ak(), &mut s, 200.0));
        assert!(!try_fire(ak(), &table, &mut s, 200.0, DT, true));
        assert!(!s.reloading);
    }

    #[test]
    fn full_cycle_30_shots_then_30_more_after_reload() {
        let mut s = WeaponState::new(ak());
        // 3.0 s of fire cycles + 2.467 s reload + 3.0 s of fire cycles fits in 8.5 s; then
        // reloading again.
        let shots = hold_fire(ak(), &mut s, (8.5 * 64.0) as usize);
        assert_eq!(shots.len(), 60);
        assert_eq!(s.reserve, 60);
        assert!(s.reloading);
        // The reload starts when the 30th shot's cycle is over (3.0 s); the first shot
        // after it comes on the first tick at/after reload end.
        let reload_end = 3.0 + 2.466667;
        assert_eq!(shots[30], (reload_end / DT).ceil() as usize);
        assert_eq!(shots[30], 350);
    }

    #[test]
    fn inaccuracy_speed_curve() {
        let p = CombatParams::default();
        let s = WeaponState::new(ak());
        let base = inaccuracy(ak(), &p, &s, 0.0, true, 0.0);
        assert_eq!(base, 0.00641);
        // At or below 34% of max speed: exactly the base.
        for speed in [0.0, 20.0, 50.0, 0.34 * 215.0 - 0.01] {
            assert_eq!(inaccuracy(ak(), &p, &s, speed, true, 0.0), base, "speed {speed}");
        }
        // Strictly increasing above the threshold up to the full-speed fraction.
        let mut last = base;
        let mut n = 0;
        let mut speed = 0.34 * 215.0 + 1.0;
        while speed < 0.95 * 215.0 {
            let v = inaccuracy(ak(), &p, &s, speed, true, 0.0);
            assert!(v > last, "not increasing at {speed}");
            last = v;
            speed += 5.0;
            n += 1;
        }
        assert!(n > 20);
        let full = inaccuracy(ak(), &p, &s, 215.0, true, 0.0);
        assert!((full - (0.00641 + 0.17506)).abs() < 1e-6);
        assert!(full >= last);
        // Crouch blend, air term, fire accumulator.
        assert_eq!(inaccuracy(ak(), &p, &s, 0.0, true, 1.0), 0.00481);
        let half = inaccuracy(ak(), &p, &s, 0.0, true, 0.5);
        assert!((half - 0.00561).abs() < 1e-6);
        let air = inaccuracy(ak(), &p, &s, 0.0, false, 0.0);
        assert!((air - (0.00641 + 0.14076)).abs() < 1e-6);
        let mut fired = s;
        fired.fire_inaccuracy = 0.01;
        assert!((inaccuracy(ak(), &p, &fired, 0.0, true, 0.0) - 0.01641).abs() < 1e-6);
    }

    #[test]
    fn fire_accumulator_decay_matches_power_of_ten() {
        let p = CombatParams::default();
        let table = default_recoil_table(ak(), &p);
        for (duck, rt) in [(0.0f32, 0.368f32), (1.0, 0.305257)] {
            let mut s = WeaponState::new(ak());
            assert!(try_fire(ak(), &table, &mut s, 0.0, DT, true));
            assert_eq!(s.fire_inaccuracy, 0.0078);
            // One shot keeps the recoil index below the transition start, so the initial
            // recovery time applies: after rt seconds the accumulator is 10x smaller,
            // after rt*log10(2) it is halved.
            let ticks = 4000;
            let dt = rt / ticks as f32;
            let half_tick = (rt * 2f32.log10() / dt).round() as usize;
            for i in 0..ticks {
                decay(ak(), &p, &mut s, (i + 1) as f32 * dt, dt, duck);
                if i + 1 == half_tick {
                    assert!((s.fire_inaccuracy / 0.0078 - 0.5).abs() < 0.005, "half-life {}", s.fire_inaccuracy);
                }
            }
            assert!((s.fire_inaccuracy / 0.0078 - 0.1).abs() < 0.002, "duck {duck}: {}", s.fire_inaccuracy);
        }
        // Deep in a spray the final (slower) recovery time applies.
        let mut s = WeaponState::new(ak());
        s.recoil_index = 10.0;
        assert_eq!(recovery_time(ak(), &s, 0.0), 0.506);
        s.recoil_index = 3.5;
        assert!((recovery_time(ak(), &s, 0.0) - 0.437).abs() < 1e-4);
        s.recoil_index = 1.0;
        assert_eq!(recovery_time(ak(), &s, 1.0), 0.305257);
    }

    #[test]
    fn recoil_table_and_punch_decay() {
        let p = CombatParams::default();
        let t = default_recoil_table(ak(), &p);
        // Monotone climb (negative pitch) that saturates after 8 shots at 3.75 deg punch.
        let mut cum = 0.0;
        for i in 0..RECOIL_TABLE_LEN {
            assert!(t.d_pitch[i] <= 0.0);
            if i < 8 {
                assert!(t.d_pitch[i] < 0.0);
                assert_eq!(t.d_yaw[i], 0.0);
            } else {
                assert_eq!(t.d_pitch[i], 0.0);
            }
            cum += t.d_pitch[i];
        }
        assert!((cum + 3.75).abs() < 1e-4, "total climb {cum}");
        // Horizontal drift goes both ways.
        assert!(t.d_yaw.iter().any(|&y| y > 0.01) && t.d_yaw.iter().any(|&y| y < -0.01));
        // Scales with magnitude.
        let m4 = default_recoil_table(weapon_def(M4A4).unwrap(), &p);
        assert!((m4.d_pitch[0] / t.d_pitch[0] - 23.0 / 30.0).abs() < 1e-4);

        // A replaced table is what try_fire applies.
        let mut custom = RecoilTable { d_pitch: [0.0; 30], d_yaw: [0.0; 30] };
        custom.d_pitch[0] = -1.0;
        custom.d_pitch[1] = -2.0;
        custom.d_yaw[1] = 0.5;
        let mut s = WeaponState::new(ak());
        let mut shots = 0;
        for i in 0..8 {
            // 2 shots: t=0 and first tick >= 0.1
            shots += try_fire(ak(), &custom, &mut s, i as f32 * DT, DT, true) as i32;
            decay(ak(), &p, &mut s, i as f32 * DT, DT, 0.0);
        }
        assert_eq!(shots, 2);
        assert_eq!((s.punch_pitch, s.punch_yaw), (-3.0, 0.5));
        assert_eq!(s.recoil_index, 2.0);
        // After release everything relaxes to zero.
        let mut now = 8.0 * DT;
        let before = s.punch_pitch.abs();
        for _ in 0..64 {
            decay(ak(), &p, &mut s, now, DT, 0.0);
            now += DT;
        }
        assert!(before > 0.0 && s.punch_pitch == 0.0 && s.punch_yaw == 0.0);
        assert_eq!(s.shots_in_burst, 0);
        assert!(s.recoil_index < 0.4 && s.recoil_index > 0.0);
    }

    #[test]
    fn shot_direction_unit_and_forward() {
        let p = CombatParams::default();
        let mut n = 0;
        for i in 0..2000u64 {
            let u = |k| rng::uniform(1, 0, k, i);
            let pitch = u(0) * 160.0 - 80.0;
            let yaw = u(1) * 360.0 - 180.0;
            let (fwd, _, _) = angle_vectors(pitch, yaw);
            // Zero inaccuracy, spread and punch: exactly forward whatever the uniforms.
            let d0 = shot_direction(&p, pitch, yaw, 0.0, 0.0, 0.0, 0.0, [u(2), u(3), u(4), u(5)]);
            assert!((d0 - fwd).len() < 1e-6);
            // With inaccuracy: unit, and within inaccuracy + spread of forward.
            let d = shot_direction(&p, pitch, yaw, 0.0, 0.0, 0.05, 0.01, [u(2), u(3), u(4), u(5)]);
            assert!((d.len() - 1.0).abs() < 1e-5);
            let ang = d.dot(fwd).clamp(-1.0, 1.0).acos();
            assert!(ang <= 0.0601, "angle {ang}");
            n += 1;
        }
        assert_eq!(n, 2000);
        // Offsets follow right (x) and up (y): angle 0 -> to the right, quarter turn -> up.
        let d = shot_direction(&p, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, [0.999, 0.0, 0.0, 0.0]);
        assert!(d.y < -0.09 && d.z.abs() < 1e-6, "{d:?}"); // right of +X is -Y
        let d = shot_direction(&p, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, [0.999, 0.25, 0.0, 0.0]);
        assert!(d.z > 0.09 && d.y.abs() < 1e-6, "{d:?}");
        // Upward punch (negative pitch) raises the bullet by punch * recoil_scale.
        let d = shot_direction(&p, 0.0, 0.0, -1.5, 0.0, 0.0, 0.0, [0.0; 4]);
        assert!((d.z - 3f32.to_radians().sin()).abs() < 1e-6);
        // Positive punch yaw turns left (+Y).
        let d = shot_direction(&p, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, [0.0; 4]);
        assert!((d.y - 2f32.to_radians().sin()).abs() < 1e-6);
    }

    /// (pitch, yaw) in degrees that look from `from` at `to`.
    fn aim_at(from: V3, to: V3) -> (f32, f32) {
        let d = to - from;
        ((-d.z).atan2(d.len2d()).to_degrees(), d.y.atan2(d.x).to_degrees())
    }

    fn fwd_to(from: V3, to: V3) -> V3 {
        (to - from).normalized()
    }

    #[test]
    fn ray_hits_head_and_chest_aim_points() {
        let p = CombatParams::default();
        let eye = v3(0.0, 0.0, 64.0);
        let mut cases = 0;
        for yaw in [0.0f32, 45.0, 90.0, 180.0, -135.0] {
            for pos in [v3(1000.0, 0.0, 0.0), v3(-600.0, 800.0, 30.0), v3(300.0, -400.0, -120.0)] {
                for duck in [0.0f32, 0.5, 1.0] {
                    let head = pos + v3(0.0, 0.0, 61.0 - 17.0 * duck);
                    let chest = pos + v3(0.0, 0.0, 46.0 - 12.0 * duck);
                    let (t, hg) = ray_vs_player(eye, fwd_to(eye, head), 8192.0, pos, yaw, duck, &p)
                        .expect("head aim point must hit");
                    assert_eq!(hg, HITGROUP_HEAD, "yaw {yaw} duck {duck}");
                    let dist = (head - eye).len();
                    assert!(t < dist && t > dist - 6.0, "t {t} dist {dist}");
                    let (_, hg) = ray_vs_player(eye, fwd_to(eye, chest), 8192.0, pos, yaw, duck, &p)
                        .expect("chest aim point must hit");
                    // From the side an arm legitimately covers the chest point.
                    assert!(
                        hg == HITGROUP_CHEST || hg == HITGROUP_LEFT_ARM || hg == HITGROUP_RIGHT_ARM,
                        "yaw {yaw} duck {duck} hitgroup {hg}"
                    );
                    // Facing the shooter it is the chest itself.
                    let facing = aim_at(pos, eye).1;
                    let hit = ray_vs_player(eye, fwd_to(eye, chest), 8192.0, pos, facing, duck, &p);
                    assert_eq!(hit.map(|h| h.1), Some(HITGROUP_CHEST), "facing, duck {duck}");
                    // The aim points lie inside the head / chest capsules themselves.
                    let caps = player_capsules(pos, yaw, duck, &p);
                    for (c, pt) in [(&caps[0], head), (&caps[1], chest)] {
                        let ba = c.b - c.a;
                        let s = ((pt - c.a).dot(ba) / ba.len_sq()).clamp(0.0, 1.0);
                        assert!((pt - c.a - ba * s).len() < c.radius - 1.0, "aim point outside capsule");
                    }
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 45);
    }

    #[test]
    fn ray_misses_to_the_side_and_respects_crouch_and_range() {
        let p = CombatParams::default();
        let eye = v3(0.0, 0.0, 64.0);
        let pos = v3(1000.0, 0.0, 0.0);
        let head = pos + v3(0.0, 0.0, 61.0);
        // Sanity: the head is hit, at about 1000 - radius.
        let (t, hg) = ray_vs_player(eye, fwd_to(eye, head), 8192.0, pos, 180.0, 0.0, &p).unwrap();
        assert_eq!(hg, HITGROUP_HEAD);
        assert!((t - (1000.0 - 4.2)).abs() < 0.1, "t {t}");
        // 40 units to either side misses everything.
        for side in [-40.0f32, 40.0] {
            let target = head + v3(0.0, side, 0.0);
            assert!(ray_vs_player(eye, fwd_to(eye, target), 8192.0, pos, 180.0, 0.0, &p).is_none());
            let target = pos + v3(0.0, side, 46.0);
            assert!(ray_vs_player(eye, fwd_to(eye, target), 8192.0, pos, 180.0, 0.0, &p).is_none());
        }
        // Just outside / inside the head radius sideways.
        assert!(ray_vs_player(eye, fwd_to(eye, head + v3(0.0, 4.4, 2.0)), 8192.0, pos, 180.0, 0.0, &p).is_none());
        assert_eq!(
            ray_vs_player(eye, fwd_to(eye, head + v3(0.0, 4.0, 2.0)), 8192.0, pos, 180.0, 0.0, &p).unwrap().1,
            HITGROUP_HEAD
        );
        // Crouching moves the head down: the standing head line now misses, the crouched
        // head point (z 44) hits.
        assert!(ray_vs_player(eye, fwd_to(eye, head), 8192.0, pos, 180.0, 1.0, &p).is_none());
        let low = pos + v3(0.0, 0.0, 44.0);
        assert_eq!(ray_vs_player(eye, fwd_to(eye, low), 8192.0, pos, 180.0, 1.0, &p).unwrap().1, HITGROUP_HEAD);
        // The same low line on a standing player is the chest.
        assert_eq!(ray_vs_player(eye, fwd_to(eye, low), 8192.0, pos, 180.0, 0.0, &p).unwrap().1, HITGROUP_CHEST);
        // max_dist cuts the ray; a player behind the shooter is not hit.
        assert!(ray_vs_player(eye, fwd_to(eye, head), 900.0, pos, 180.0, 0.0, &p).is_none());
        assert!(ray_vs_player(eye, -fwd_to(eye, head), 8192.0, pos, 180.0, 0.0, &p).is_none());
        // Legs, stomach, arms are reachable; yaw rotates left/right.
        let hit = |target: V3, yaw: f32| ray_vs_player(eye, fwd_to(eye, target), 8192.0, pos, yaw, 0.0, &p).map(|h| h.1);
        assert_eq!(hit(pos + v3(0.0, 0.0, 33.0), 180.0), Some(HITGROUP_STOMACH));
        // Victim faces -X (yaw 180), so its left is world -Y.
        assert_eq!(hit(pos + v3(0.0, -5.0, 15.0), 180.0), Some(HITGROUP_LEFT_LEG));
        assert_eq!(hit(pos + v3(0.0, 5.0, 15.0), 180.0), Some(HITGROUP_RIGHT_LEG));
        assert_eq!(hit(pos + v3(0.0, -11.5, 40.0), 180.0), Some(HITGROUP_LEFT_ARM));
        assert_eq!(hit(pos + v3(0.0, -11.5, 40.0), 0.0), Some(HITGROUP_RIGHT_ARM));
        // Point-blank from inside the chest reports distance 0.
        let inside = pos + v3(0.0, 0.0, 48.0);
        assert_eq!(ray_vs_player(inside, v3(1.0, 0.0, 0.0), 100.0, pos, 0.0, 0.0, &p), Some((0.0, HITGROUP_CHEST)));
    }

    /// Brute-force reference: march along the ray and report the first sample inside any
    /// capsule.
    fn march(origin: V3, dir: V3, caps: &[Capsule; NUM_HITBOXES], t0: f32, t1: f32) -> Option<(f32, u8)> {
        let step = 0.01;
        let mut t = t0;
        while t < t1 {
            let pt = origin + dir * t;
            let mut best: Option<(f32, u8)> = None;
            for c in caps {
                let ba = c.b - c.a;
                let s = ((pt - c.a).dot(ba) / ba.len_sq()).clamp(0.0, 1.0);
                let depth = c.radius - (pt - c.a - ba * s).len();
                if depth >= 0.0 && best.map_or(true, |(d, _)| depth > d) {
                    best = Some((depth, c.hitgroup));
                }
            }
            if let Some((_, hg)) = best {
                return Some((t, hg));
            }
            t += step;
        }
        None
    }

    #[test]
    fn ray_capsule_matches_brute_force() {
        let p = CombatParams::default();
        let (mut hits, mut misses, mut n) = (0, 0, 0);
        for i in 0..3000u64 {
            let u = |k| rng::uniform(77, 0, k, i);
            let pos = v3(u(0) * 400.0 - 200.0, u(1) * 400.0 - 200.0, u(2) * 100.0);
            let yaw = u(3) * 360.0;
            let duck = if i % 3 == 0 { 0.0 } else { u(4) };
            let ang = u(5) * std::f32::consts::TAU;
            let r = 150.0 + u(6) * 300.0;
            let origin = pos + v3(r * ang.cos(), r * ang.sin(), u(7) * 120.0 - 20.0);
            // Aim at a random point in a box slightly larger than the player.
            let target = pos + v3(u(8) * 36.0 - 18.0, u(9) * 36.0 - 18.0, u(10) * 76.0 - 2.0);
            let dir = fwd_to(origin, target);
            let got = ray_vs_player(origin, dir, 8192.0, pos, yaw, duck, &p);
            let caps = player_capsules(pos, yaw, duck, &p);
            let want = march(origin, dir, &caps, r - 80.0, r + 180.0);
            match (got, want) {
                (Some((t, hg)), Some((tw, hgw))) => {
                    assert!(tw >= t - 1e-2 && tw - t < 0.2, "case {i}: t {t} vs marched {tw}");
                    // Hitgroup may differ only where two capsules' surfaces nearly coincide.
                    if hg != hgw {
                        let pt = origin + dir * (t + 0.05);
                        let near = caps.iter().filter(|c| {
                            let ba = c.b - c.a;
                            let s = ((pt - c.a).dot(ba) / ba.len_sq()).clamp(0.0, 1.0);
                            (pt - c.a - ba * s).len() <= c.radius + 0.1
                        });
                        assert!(near.count() >= 2, "case {i}: hitgroup {hg} vs {hgw}");
                    }
                    hits += 1;
                }
                (None, None) => misses += 1,
                // Grazing rays can fall between march samples; allow only those.
                (Some((t, _)), None) => {
                    let pt = origin + dir * (t + 0.02);
                    let deep = caps.iter().any(|c| {
                        let ba = c.b - c.a;
                        let s = ((pt - c.a).dot(ba) / ba.len_sq()).clamp(0.0, 1.0);
                        c.radius - (pt - c.a - ba * s).len() > 0.02
                    });
                    assert!(!deep, "case {i}: exact hit at {t} but march missed");
                }
                (None, Some((tw, hg))) => panic!("case {i}: march hit {hg} at {tw}, exact missed"),
            }
            n += 1;
        }
        assert_eq!(n, 3000);
        assert!(hits > 500 && misses > 500, "hits {hits} misses {misses}");
    }

    #[test]
    fn first_shot_accuracy_standing_vs_running() {
        let p = CombatParams::default();
        let def = ak();
        let state = WeaponState::new(def);
        let eye = v3(0.0, 0.0, 64.0);
        let pos = v3(1000.0, 0.0, 0.0);
        let (pitch, yaw) = aim_at(eye, pos + v3(0.0, 0.0, 46.0));
        let n = 20_000u64;
        let rate = |speed: f32, stream: u64| {
            let inacc = inaccuracy(def, &p, &state, speed, true, 0.0);
            let (mut hits, mut chest) = (0u64, 0u64);
            for i in 0..n {
                let u = [0u64, 1, 2, 3].map(|k| rng::uniform(2024, i, stream, k));
                let dir = shot_direction(&p, pitch, yaw, state.punch_pitch, state.punch_yaw, inacc, def.spread, u);
                if let Some((_, hg)) = ray_vs_player(eye, dir, def.range, pos, 180.0, 0.0, &p) {
                    hits += 1;
                    chest += (hg == HITGROUP_CHEST) as u64;
                }
            }
            (hits as f32 / n as f32, chest as f32 / n as f32)
        };
        let (still, still_chest) = rate(0.0, 0);
        let (run, _) = rate(215.0, 1);
        println!("first-shot hit rate at 1000u: standing {still:.4} (chest {still_chest:.4}), running {run:.4}");
        assert!(still >= 0.90, "standing hit rate {still}");
        assert!(still_chest > 0.5, "standing chest rate {still_chest}");
        assert!(run < 0.40, "running hit rate {run}");
        assert!(run > 0.0, "running should still hit sometimes");
    }

    // --- regression tests for review findings ---

    /// Run `ticks` 64 Hz ticks from clock offset `t0` in the documented per-tick order,
    /// with `want(i)` as the fire input of tick i. Returns the shot tick indices.
    fn run_ticks(def: &WeaponDef, state: &mut WeaponState, t0: f32, ticks: usize, want: impl Fn(usize) -> bool) -> Vec<usize> {
        let p = CombatParams::default();
        let table = default_recoil_table(def, &p);
        let mut shots = Vec::new();
        for i in 0..ticks {
            let now = t0 + i as f32 * DT;
            update_reload(def, state, now);
            if try_fire(def, &table, state, now, DT, want(i)) {
                shots.push(i);
            }
            decay(def, &p, state, now, DT, 0.0);
        }
        shots
    }

    #[test]
    fn silenced_weapons_use_silencer_on_mode() {
        // EXTRACT pairs are [silencer off, silencer on]: index 1 is the tracerless mode
        // (m_nTracerFrequency [3, 0] / [1, 0]) with the longer muzzle (m_vecMuzzlePos1).
        let m = weapon_def(60).unwrap();
        assert_eq!(
            (m.spread, m.inacc_fire, m.inacc_move, m.recoil_magnitude, m.recoil_magnitude_variance),
            (0.0005, 0.007, 0.122, 21.0, 0.0)
        );
        let u = weapon_def(61).unwrap();
        assert_eq!(
            (u.spread, u.inacc_fire, u.inacc_land, u.inacc_move, u.recoil_magnitude),
            (0.0015, 0.052, 0.000198, 0.01387, 23.0)
        );
        // Silencer on is the more accurate mode: one shot adds less than the M4A4 does.
        let p = CombatParams::default();
        let mut s = WeaponState::new(m);
        assert!(try_fire(m, &default_recoil_table(m, &p), &mut s, 0.0, DT, true));
        assert_eq!(s.fire_inaccuracy, 0.007);
    }

    #[test]
    fn semi_auto_taps_in_documented_order() {
        // The documented loop calls try_fire every tick with the current input, so each
        // release is seen and each of 20 taps (one per 32 ticks) fires.
        let glock = weapon_def(4).unwrap();
        let mut s = WeaponState::new(glock);
        let shots = run_ticks(glock, &mut s, 0.0, 640, |i| i % 32 == 0);
        assert_eq!(shots.len(), 20, "shots {shots:?}");
        assert_eq!(shots, (0..20).map(|k| k * 32).collect::<Vec<_>>());
        // Holding the trigger for 3 ticks per tap is still one shot per tap.
        let mut s = WeaponState::new(glock);
        assert_eq!(run_ticks(glock, &mut s, 0.0, 320, |i| i % 32 < 3).len(), 10);
    }

    #[test]
    fn auto_reload_starts_after_the_last_shots_cycle() {
        // AK, one round left, trigger held: the reload starts on the first tick at or
        // after next_attack_time (0.1 s -> tick 7), not on the tick of the shot.
        let mut s = WeaponState::new(ak());
        s.clip = 1;
        assert_eq!(run_ticks(ak(), &mut s, 0.0, 1, |_| true), vec![0]);
        assert!(!s.reloading, "reload must wait for the fire cycle");
        assert!(run_ticks(ak(), &mut s, DT, 5, |_| true).is_empty());
        assert!(!s.reloading); // tick 6 = 0.09375 s < 0.1 s
        run_ticks(ak(), &mut s, 6.0 * DT, 2, |_| true);
        assert!(s.reloading);
        assert!((s.reload_end_time - (7.0 * DT + 2.466667)).abs() < 1e-5, "{}", s.reload_end_time);

        // Semi-auto, trigger released after the last shot: the empty clip still reloads
        // by itself once the cycle (0.17 s -> tick 11) has elapsed.
        let usp = weapon_def(61).unwrap();
        let mut s = WeaponState::new(usp);
        s.clip = 1;
        assert_eq!(run_ticks(usp, &mut s, 0.0, 11, |i| i == 0), vec![0]);
        assert!(!s.reloading);
        run_ticks(usp, &mut s, 11.0 * DT, 1, |_| false);
        assert!(s.reloading);
        assert!((s.reload_end_time - (11.0 * DT + 2.2)).abs() < 1e-5);
        // Credited at the end, and a new press fires.
        let end_tick = (s.reload_end_time / DT).ceil() as usize;
        let shots = run_ticks(usp, &mut s, end_tick as f32 * DT, 2, |i| i == 1);
        assert_eq!(shots, vec![1]);
        assert_eq!((s.clip, s.reserve), (11, 12));
    }

    #[test]
    fn shot_ticks_do_not_depend_on_round_relative_clock_offset() {
        // `now` is documented as round-relative seconds; within that range (checked up to
        // 1000 s) a held AK fires on the same ticks whatever the clock offset.
        // 640 ticks = 10 s spans two magazines and the reload between them.
        let mut cases = 0;
        for (id, n) in [(AK, 60), (M4A4, 60), (60u16, 40)] {
            let def = weapon_def(id).unwrap();
            let mut s = WeaponState::new(def);
            let want = run_ticks(def, &mut s, 0.0, 640, |_| true);
            assert_eq!(want.len(), n, "{}", def.name);
            for t0 in [1.0f32, 50.0, 100.0, 155.0, 300.0, 640.0, 1000.0] {
                let mut s = WeaponState::new(def);
                assert_eq!(run_ticks(def, &mut s, t0, 640, |_| true), want, "{} t0 {t0}", def.name);
                cases += 1;
            }
        }
        assert_eq!(cases, 21);
    }

    #[test]
    fn tagging() {
        let p = CombatParams::default();
        assert!((tag_velocity_modifier(ak(), &p, HITGROUP_CHEST, false) - 0.4).abs() < 1e-6);
        assert!((tag_velocity_modifier(ak(), &p, HITGROUP_CHEST, true) - 0.55).abs() < 1e-6);
        assert!((tag_velocity_modifier(ak(), &p, HITGROUP_HEAD, true) - 0.4).abs() < 1e-6);
        let off = CombatParams { tagging_scale: 0.0, ..p };
        assert_eq!(tag_velocity_modifier(ak(), &off, HITGROUP_CHEST, false), 1.0);
        // Recovery is linear and capped at 1.
        let mut vm = 0.4;
        let mut ticks = 0;
        while vm < 1.0 {
            vm = tag_recover(&p, vm, DT);
            ticks += 1;
        }
        assert_eq!(vm, 1.0);
        assert!((ticks as f32 * DT - 1.5).abs() < 0.05, "recovery took {ticks} ticks");
    }
}
