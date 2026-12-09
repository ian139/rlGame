//! Weapon, damage, accuracy, recoil, tagging and hitbox model as pure functions over small
//! plain structs. No world access and no batching: the env loop calls these per player per
//! 64 Hz tick.
//!
//! Conventions: world units (Source units), seconds, degrees for view/punch angles (yaw
//! counter-clockwise from +X, positive pitch looks down), radians for inaccuracy/spread
//! cone half-angles, z up. Player position is the feet origin.
//!
//! Source tags on constants: SDK (Source SDK 2013), CVAR (CS2 cvar default), VDATA
//! (weapons.vdata), EXTRACT (data/cs2_extract: weapons.json / hitboxes.json /
//! recoil_patterns.json and the formulas REPORT.md "ROUND 2" decoded from libserver.so
//! build 2000952), GUESS (to be fitted to traces).
//!
//! Per tick the env calls `weapon_tick` once for every alive player's held weapon (with
//! `now` = tick start time in ROUND-RELATIVE seconds, a clock restarted every round and
//! kept under ~1000 s; dt = 1/64). When it returns a `Shot`, the bullet ray is
//! `shot_direction(..)` built from that shot's values, tested with `ray_vs_player`, and
//! the hit is resolved with `compute_damage` and `apply_tag`.

use crate::math::{angle_vectors, v3, V3};

// ---------------------------------------------------------------------------------------
// Hitgroups (SDK shareddefs.h; neck EXTRACT)
// ---------------------------------------------------------------------------------------

pub const HITGROUP_GENERIC: u8 = 0;
pub const HITGROUP_HEAD: u8 = 1;
pub const HITGROUP_CHEST: u8 = 2;
pub const HITGROUP_STOMACH: u8 = 3;
pub const HITGROUP_LEFT_ARM: u8 = 4;
pub const HITGROUP_RIGHT_ARM: u8 = 5;
pub const HITGROUP_LEFT_LEG: u8 = 6;
pub const HITGROUP_RIGHT_LEG: u8 = 7;
/// EXTRACT: the neck_0 capsule's m_nGroupId.
pub const HITGROUP_NECK: u8 = 8;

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
    /// (m_flDisallowAttackAfterReloadStartDuration).
    pub reload_time: f32,
    /// Seconds from reload start until the clip is refilled; earlier than `reload_time`.
    /// FIT: ticks from `is_reloading` rising to the clip refill in the human demo train
    /// split (AK 70, M4s 87, Glock 60, USP-S 58 ticks at 64 Hz).
    pub reload_clip_time: f32,
    /// Seconds after deploy before the weapon can fire.
    pub deploy_time: f32,
    /// Player max ground speed while holding this weapon (units/s).
    pub max_speed: f32,
    /// Cone half-angles in radians.
    pub spread: f32,
    pub inacc_crouch: f32,
    pub inacc_stand: f32,
    /// Added to the stand baseline of the accuracy penalty while airborne.
    pub inacc_jump: f32,
    /// Air term of GetInaccuracy at |vel_z| = sv_jump_impulse and at the jump apex.
    pub inacc_jump_initial: f32,
    pub inacc_jump_apex: f32,
    /// Added to the accuracy-penalty target while reloading.
    pub inacc_reload: f32,
    /// Stored; the landing term was not decoded (REPORT C3), so it is unused.
    pub inacc_land: f32,
    /// Added to the accuracy penalty per shot.
    pub inacc_fire: f32,
    pub inacc_move: f32,
    /// Accuracy-penalty recovery times (seconds per factor-of-10 decay). A final value of
    /// -1 means unset: the initial value is used for every bullet.
    pub recovery_crouch: f32,
    pub recovery_stand: f32,
    pub recovery_crouch_final: f32,
    pub recovery_stand_final: f32,
    /// Recovery time blends initial -> final between these recoil indices.
    pub recovery_start_bullet: i32,
    pub recovery_end_bullet: i32,
    /// Inputs of the recoil table generator (`recoil_table`): kick magnitude in deg/s of
    /// punch velocity, kick angle in degrees, each with a uniform +-variance.
    pub recoil_seed: i32,
    pub recoil_magnitude: f32,
    pub recoil_magnitude_variance: f32,
    pub recoil_angle: f32,
    pub recoil_angle_variance: f32,
    /// Stored; the game scales max speed by this while attacking (1.0 for every weapon
    /// here, so the env can ignore it).
    pub attack_movespeed_factor: f32,
    /// Victim flinch modifiers on hit (see `apply_tag`).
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
        reload_clip_time: 70.0 / 64.0,
        deploy_time: 1.0,
        max_speed: 215.0,
        spread: 0.0006,
        inacc_crouch: 0.00481,
        inacc_stand: 0.00641,
        inacc_jump: 0.14076,
        inacc_jump_initial: 0.10094,
        inacc_jump_apex: 0.0,
        inacc_reload: 0.0,
        inacc_land: 0.000242,
        inacc_fire: 0.0078,
        inacc_move: 0.17506,
        recovery_crouch: 0.305257,
        recovery_stand: 0.368,
        recovery_crouch_final: 0.419728,
        recovery_stand_final: 0.506,
        recovery_start_bullet: 2,
        recovery_end_bullet: 5,
        recoil_seed: 223,
        recoil_magnitude: 30.0,
        recoil_magnitude_variance: 0.0,
        recoil_angle: 0.0,
        recoil_angle_variance: 70.0,
        attack_movespeed_factor: 1.0,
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
        reload_clip_time: 87.0 / 64.0,
        deploy_time: 1.133333,
        max_speed: 225.0,
        spread: 0.0006,
        inacc_crouch: 0.0041,
        inacc_stand: 0.0049,
        inacc_jump: 0.09727,
        inacc_jump_initial: 0.09441,
        inacc_jump_apex: 0.0,
        inacc_reload: 0.0,
        inacc_land: 0.000192,
        inacc_fire: 0.007,
        inacc_move: 0.13788,
        recovery_crouch: 0.2421,
        recovery_stand: 0.338941,
        recovery_crouch_final: 0.332888,
        recovery_stand_final: 0.466044,
        recovery_start_bullet: 2,
        recovery_end_bullet: 5,
        recoil_seed: 38965,
        recoil_magnitude: 23.0,
        recoil_magnitude_variance: 0.0,
        recoil_angle: 0.0,
        recoil_angle_variance: 70.0,
        attack_movespeed_factor: 1.0,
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
        reload_clip_time: 87.0 / 64.0,
        deploy_time: 1.133333,
        max_speed: 225.0,
        spread: 0.0005, // mode 1 (silencer on); mode 0 is 0.0006
        inacc_crouch: 0.0041,
        inacc_stand: 0.0049,
        inacc_jump: 0.0997,
        inacc_jump_initial: 0.09677,
        inacc_jump_apex: 0.0,
        inacc_reload: 0.0,
        inacc_land: 0.000197,
        inacc_fire: 0.007, // mode 1; mode 0 is 0.012
        inacc_move: 0.122, // mode 1; mode 0 is 0.09288
        recovery_crouch: 0.2421,
        recovery_stand: 0.338941,
        recovery_crouch_final: 0.332888,
        recovery_stand_final: 0.466044,
        recovery_start_bullet: 2,
        recovery_end_bullet: 5,
        recoil_seed: 38965,
        recoil_magnitude: 21.0,         // mode 1; mode 0 is 25
        recoil_magnitude_variance: 0.0, // mode 1; mode 0 is 3
        recoil_angle: 0.0,
        recoil_angle_variance: 65.0,
        attack_movespeed_factor: 1.0,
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
        reload_clip_time: 60.0 / 64.0,
        deploy_time: 1.0,
        max_speed: 240.0,
        spread: 0.002,
        inacc_crouch: 0.0042,
        inacc_stand: 0.0056,
        inacc_jump: 0.08787,
        inacc_jump_initial: 0.09662,
        inacc_jump_apex: 0.0,
        inacc_reload: 0.0,
        inacc_land: 0.000185,
        inacc_fire: 0.056,
        inacc_move: 0.01,
        recovery_crouch: 0.2,
        recovery_stand: 0.2,
        recovery_crouch_final: 0.33,
        recovery_stand_final: 0.33,
        recovery_start_bullet: 0,
        recovery_end_bullet: 5,
        recoil_seed: 4484,
        recoil_magnitude: 18.0,
        recoil_magnitude_variance: 0.0,
        recoil_angle: 0.0,
        recoil_angle_variance: 20.0,
        attack_movespeed_factor: 1.0,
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
        reload_clip_time: 58.0 / 64.0,
        deploy_time: 1.0,
        max_speed: 240.0,
        spread: 0.0015, // mode 1 (silencer on); mode 0 is 0.0025
        inacc_crouch: 0.00368,
        inacc_stand: 0.0049,
        inacc_jump: 0.09448,
        inacc_jump_initial: 0.0966,
        inacc_jump_apex: 0.0,
        inacc_reload: 0.0,
        inacc_land: 0.000198, // mode 1; mode 0 is 0.000191
        inacc_fire: 0.052,    // mode 1; mode 0 is 0.071
        inacc_move: 0.01387,
        recovery_crouch: 0.291277,
        recovery_stand: 0.349532,
        recovery_crouch_final: 0.291277,
        recovery_stand_final: 0.349532,
        recovery_start_bullet: 3,
        recovery_end_bullet: 10,
        recoil_seed: 5426,
        recoil_magnitude: 23.0, // mode 1; mode 0 is 29
        recoil_magnitude_variance: 0.0,
        recoil_angle: 0.0,
        recoil_angle_variance: 0.0,
        attack_movespeed_factor: 1.0,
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
    reload_clip_time: 5.0,
    deploy_time: 1.0,
    max_speed: 250.0,
    spread: 0.0,
    inacc_crouch: 0.0,
    inacc_stand: 0.0,
    inacc_jump: 0.0,
    inacc_jump_initial: 0.0,
    inacc_jump_apex: 0.0,
    inacc_reload: 0.0,
    inacc_land: 0.0,
    inacc_fire: 0.0,
    inacc_move: 0.0,
    recovery_crouch: 1.0,
    recovery_stand: 1.0,
    recovery_crouch_final: -1.0, // unset
    recovery_stand_final: -1.0,
    recovery_start_bullet: 0,
    recovery_end_bullet: 0,
    recoil_seed: 26701,
    recoil_magnitude: 0.0,
    recoil_magnitude_variance: 0.0,
    recoil_angle: 0.0,
    recoil_angle_variance: 0.0,
    attack_movespeed_factor: 1.0,
    flinch_large: 0.3,
    flinch_small: 0.3,
};

/// Look up a weapon by item definition index: 7 AK-47, 16 M4A4, 60 M4A1-S, 4 Glock,
/// 61 USP-S, 42 knife (CT), 59 knife (T).
pub fn weapon_def(item_id: u16) -> Option<&'static WeaponDef> {
    WEAPONS.iter().find(|w| w.item_id == item_id)
}


/// A weapon known only to observations of externally supplied state (`observe_external`):
/// just the item id, the unscoped max speed and the clip size are real (EXTRACT,
/// data/cs2_extract/weapons.json `m_flMaxSpeed[0]`, `m_iMaxClip1`). Everything else is the
/// knife's and the weapon is flagged melee, so it can never fire in the simulator.
const fn obs_only(item_id: u16, name: &'static str, max_speed: f32, clip_size: i32) -> WeaponDef {
    WeaponDef { item_id, name, max_speed, clip_size, ..KNIFE_CT }
}

/// Every other standard item a human demo can hold. Not reachable through `weapon_def`,
/// so scenarios and the damage query still accept only the fully modelled weapons.
pub static OBS_ONLY_WEAPONS: [WeaponDef; 37] = [
    obs_only(1, "weapon_deagle", 230.0, 7),
    obs_only(2, "weapon_elite", 240.0, 30),
    obs_only(3, "weapon_fiveseven", 240.0, 20),
    obs_only(8, "weapon_aug", 220.0, 30),
    obs_only(9, "weapon_awp", 200.0, 5),
    obs_only(10, "weapon_famas", 220.0, 25),
    obs_only(11, "weapon_g3sg1", 215.0, 20),
    obs_only(13, "weapon_galilar", 215.0, 35),
    obs_only(14, "weapon_m249", 195.0, 100),
    obs_only(17, "weapon_mac10", 240.0, 30),
    obs_only(19, "weapon_p90", 230.0, 50),
    obs_only(23, "weapon_mp5sd", 235.0, 30),
    obs_only(24, "weapon_ump45", 230.0, 25),
    obs_only(25, "weapon_xm1014", 215.0, 7),
    obs_only(26, "weapon_bizon", 240.0, 64),
    obs_only(27, "weapon_mag7", 225.0, 5),
    obs_only(28, "weapon_negev", 150.0, 150),
    obs_only(29, "weapon_sawedoff", 210.0, 7),
    obs_only(30, "weapon_tec9", 240.0, 18),
    obs_only(31, "weapon_taser", 230.0, 1),
    obs_only(32, "weapon_hkp2000", 240.0, 13),
    obs_only(33, "weapon_mp7", 220.0, 30),
    obs_only(34, "weapon_mp9", 240.0, 30),
    obs_only(35, "weapon_nova", 220.0, 8),
    obs_only(36, "weapon_p250", 240.0, 13),
    obs_only(38, "weapon_scar20", 215.0, 20),
    obs_only(39, "weapon_sg556", 210.0, 30),
    obs_only(40, "weapon_ssg08", 230.0, 10),
    obs_only(43, "weapon_flashbang", 245.0, 0),
    obs_only(44, "weapon_hegrenade", 245.0, 0),
    obs_only(45, "weapon_smokegrenade", 245.0, 0),
    obs_only(46, "weapon_molotov", 245.0, 0),
    obs_only(47, "weapon_decoy", 245.0, 0),
    obs_only(48, "weapon_incgrenade", 245.0, 0),
    obs_only(49, "weapon_c4", 250.0, 0),
    obs_only(63, "weapon_cz75a", 240.0, 12),
    obs_only(64, "weapon_revolver", 180.0, 8),
];

// ---------------------------------------------------------------------------------------
// Tunable model constants
// ---------------------------------------------------------------------------------------

/// Every free or uncertain constant of the combat model. Values the binary fixes
/// (EXTRACT) are module constants next to the code that uses them; what is here is a
/// cvar, a guess, or a choice the report could not settle.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CombatParams {
    // --- damage ---
    /// ShouldArmorApply was not decoded (REPORT C4). Fixed part of the rule used here:
    /// head only with a helmet, generic/chest/stomach with armor > 0, legs never.
    /// Whether arm hits are reduced by kevlar.
    pub arms_armored: bool,
    /// Whether a neck hit needs the helmet (like the head) instead of just kevlar.
    pub neck_needs_helmet: bool,
    /// Health damage float -> int: `(damage + damage_round_bias) as i32`. 0 truncates,
    /// 0.5 rounds to nearest. The game's conversion was not traced.
    pub damage_round_bias: f32,

    // --- inaccuracy ---
    /// weapon_air_spread_scale.
    pub air_spread_scale: f32,
    /// sv_jump_impulse (units/s); normalises the air inaccuracy term.
    pub jump_impulse: f32,

    // --- recoil ---
    /// Bullet angles = view angles + aim punch * recoil_scale. The binary adds the punch
    /// at x1.0 (no weapon_recoil_scale in CS2); that the summed struct is the one fed to
    /// FireBullets is INFERRED in the report, hence a parameter.
    pub recoil_scale: f32,

    // --- tagging ---
    /// mp_tagging_scale.
    pub tagging_scale: f32,
    /// Flinch stack recovery toward 1 (1/s).
    pub flinch_recovery_rate: f32,
    /// A shot fires on the tick whose interval contains its due time when this is 1
    /// (the game times shots within a tick), or on the first tick at or after the due
    /// time when 0. FIT: 1.0 matches live burst and spray kill timing (set from Python).
    pub fire_subtick_lead: f32,
}

impl Default for CombatParams {
    fn default() -> Self {
        CombatParams {
            arms_armored: true,       // GUESS
            neck_needs_helmet: false, // GUESS
            damage_round_bias: 0.0,   // GUESS (truncate)

            air_spread_scale: 1.0,    // CVAR weapon_air_spread_scale
            jump_impulse: 301.993377, // CVAR sv_jump_impulse

            recoil_scale: 1.0, // EXTRACT (x1.0 add at 0x1493dd0; feeding FireBullets INFERRED)

            tagging_scale: 1.0,         // CVAR mp_tagging_scale
            flinch_recovery_rate: 0.35, // EXTRACT (0x15a21b0; its 0.1 threshold branch not decoded)
            fire_subtick_lead: 0.0,     // GUESS default; see the field doc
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

/// Hitgroup damage multipliers, EXTRACT (0x1541a50; mp_damage_scale_* left at 1). Head is
/// `WeaponDef::headshot_multiplier`; generic, chest, neck and arms are 1.
const DAMAGE_MULT_STOMACH: f32 = 1.25;
const DAMAGE_MULT_LEG: f32 = 0.75;
/// EXTRACT (0x1577da0): armor points lost per point of damage the armor absorbed.
const ARMOR_BONUS: f32 = 0.5;

/// Damage of one bullet hit. Returns `(hp_damage, armor_lost)`, both >= 0.
///
/// `distance` is the bullet travel distance in units; beyond `def.range` the result is
/// `(0, 0)`. Formula (REPORT C4):
///   dmg = damage * range_modifier^(distance/500) * hitgroup_multiplier       (float)
///   if armor > 0 and the armor covers the hitgroup (see `CombatParams`):
///     new   = dmg * 0.5 * armor_ratio
///     taken = (dmg - new) * 0.5
///     if taken > armor: armor_lost = armor ; new = dmg - armor / 0.5
///     else:             armor_lost = (int)taken
///     dmg = new
///   hp = (int)(dmg + damage_round_bias)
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
        HITGROUP_NECK => (1.0, has_armor && (victim_has_helmet || !params.neck_needs_helmet)),
        HITGROUP_STOMACH => (DAMAGE_MULT_STOMACH, has_armor),
        HITGROUP_LEFT_ARM | HITGROUP_RIGHT_ARM => (1.0, has_armor && params.arms_armored),
        HITGROUP_LEFT_LEG | HITGROUP_RIGHT_LEG => (DAMAGE_MULT_LEG, false),
        _ => (1.0, has_armor), // generic, chest
    };
    let mut dmg = def.damage * def.range_modifier.powf(distance / 500.0) * mult;
    let mut armor_lost = 0;
    if armored {
        let armor = victim_armor as f32;
        let new = dmg * (0.5 * def.armor_ratio);
        let taken = (dmg - new) * ARMOR_BONUS;
        if taken > armor {
            armor_lost = victim_armor;
            dmg -= armor / ARMOR_BONUS;
        } else {
            armor_lost = taken.max(0.0) as i32;
            dmg = new;
        }
    }
    (((dmg + params.damage_round_bias).max(0.0)) as i32, armor_lost)
}

// ---------------------------------------------------------------------------------------
// Recoil table
// ---------------------------------------------------------------------------------------

pub const RECOIL_TABLE_LEN: usize = 64;

/// Per-weapon recoil kicks: entry `i` is the kick direction (degrees; 0 = straight up,
/// positive = towards negative yaw) and magnitude (deg/s of aim-punch velocity) applied
/// by the shot fired at recoil index `i`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RecoilTable {
    pub angle_deg: [f32; RECOIL_TABLE_LEN],
    pub magnitude: [f32; RECOIL_TABLE_LEN],
}

/// tier0 CUniformRandomStream (Numerical Recipes ran1), EXTRACT (libtier0.so 0x23f8a0,
/// 0x23f8c0, 0x23fb70; ported from data/cs2_extract/tools2/valve_rng.py).
struct UniformStream {
    idum: i32,
    iy: i32,
    iv: [i32; 32],
}

impl UniformStream {
    const IA: i32 = 16807;
    const IM: i32 = 2147483647;
    const IQ: i32 = 127773;
    const IR: i32 = 2836;
    const NTAB: usize = 32;
    const NDIV: i32 = 1 + (Self::IM - 1) / Self::NTAB as i32;

    fn new(seed: i32) -> UniformStream {
        UniformStream { idum: if seed < 0 { seed } else { -seed }, iy: 0, iv: [0; 32] }
    }

    /// Schrage step of the minimal-standard generator; never overflows i32.
    fn step(idum: i32) -> i32 {
        let k = idum / Self::IQ;
        let r = Self::IA * (idum - k * Self::IQ) - Self::IR * k;
        if r < 0 {
            r + Self::IM
        } else {
            r
        }
    }

    fn next_int(&mut self) -> i32 {
        if self.idum <= 0 || self.iy == 0 {
            self.idum = if -self.idum < 1 { 1 } else { -self.idum };
            for j in (0..Self::NTAB + 8).rev() {
                self.idum = Self::step(self.idum);
                if j < Self::NTAB {
                    self.iv[j] = self.idum;
                }
            }
            self.iy = self.iv[0];
        }
        self.idum = Self::step(self.idum);
        let j = (self.iy / Self::NDIV) as usize;
        self.iy = self.iv[j];
        self.iv[j] = self.idum;
        self.iy
    }

    fn random_float(&mut self, lo: f32, hi: f32) -> f32 {
        let fl = (self.next_int() as f32 * 4.656_612_873_077_393e-10).min(0.999_999_88);
        (hi - lo) * fl + lo
    }
}

/// The game's recoil table for `def` (EXTRACT, generator at 0x14424c0, REPORT C2): each
/// entry draws angle then magnitude from the weapon's seeded stream; full-auto weapons
/// smooth each entry 55% of the way from the previous one and scale the first four
/// magnitudes by 0.75, 0.8125, 0.875, 0.9375. `def` already holds the active mode's
/// values, so this is the table of that mode.
pub fn recoil_table(def: &WeaponDef) -> RecoilTable {
    let mut s = UniformStream::new(def.recoil_seed);
    let mut t = RecoilTable { angle_deg: [0.0; RECOIL_TABLE_LEN], magnitude: [0.0; RECOIL_TABLE_LEN] };
    let (av, mv) = (def.recoil_angle_variance, def.recoil_magnitude_variance);
    let (mut pa, mut pm) = (0.0f32, 0.0f32);
    for j in 0..RECOIL_TABLE_LEN {
        let mut a = def.recoil_angle + s.random_float(-av, av);
        let mut m = def.recoil_magnitude + s.random_float(-mv, mv);
        if def.full_auto {
            if j > 0 {
                a = pa + (a - pa) * 0.55;
                m = pm + (m - pm) * 0.55;
            }
            if j < 4 {
                m *= (j as f32 * 0.25) * 0.25 + 0.75;
            }
        }
        t.angle_deg[j] = a;
        t.magnitude[j] = m;
        pa = a;
        pm = m;
    }
    t
}

// ---------------------------------------------------------------------------------------
// Per-player weapon state
// ---------------------------------------------------------------------------------------

/// Mutable state of the weapon a player holds. Times are seconds on the same
/// round-relative clock as `ShooterCtx::now`.
///
/// The aim punch is per player in the game (CCSPlayer_AimPunchServices); it lives here
/// because v1 players do not switch weapons mid-spray.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WeaponState {
    /// Rounds in the magazine / in reserve.
    pub clip: i32,
    pub reserve: i32,
    pub reloading: bool,
    /// m_fAccuracyPenalty (radians): the stance/air baseline plus the decaying fire part.
    pub accuracy_penalty: f32,
    /// m_flRecoilIndex: +1 per shot, decays when not firing.
    pub recoil_index: f32,
    /// Aim punch angle in degrees (negative pitch = up) and its velocity in deg/s, both
    /// as of the last `weapon_tick` (after that tick's kick, if it fired).
    pub punch_pitch: f32,
    pub punch_yaw: f32,
    pub punch_vel_pitch: f32,
    pub punch_vel_yaw: f32,
    pub last_shot_time: f32,
    /// m_iShotsFired: shots since the trigger was last released.
    pub shots_fired: i32,
    /// Earliest time the next shot may fire.
    pub next_attack_time: f32,
    /// Valid while `reloading`: firing unlocks at this time.
    pub reload_end_time: f32,
    /// The current reload has already refilled the clip.
    pub reload_credited: bool,
    /// Cannot fire before this time.
    pub deploy_end_time: f32,
    /// Fire input on the previous tick (semi-auto edge detection).
    pub fire_held: bool,
    /// Time-carry chain of the current run of back-to-back shots: tick time of its first
    /// shot and the number of shots since. `next_attack_time = carry_anchor_time +
    /// carry_shots * cycle_time`, one multiply instead of a running f32 sum, so the due
    /// times do not drift with the clock value.
    pub carry_anchor_time: f32,
    pub carry_shots: i32,
}

impl WeaponState {
    /// Full clip, full reserve, ready to fire immediately, standing accuracy.
    pub fn new(def: &WeaponDef) -> WeaponState {
        WeaponState {
            clip: def.clip_size,
            reserve: def.reserve_ammo,
            reloading: false,
            accuracy_penalty: def.inacc_stand,
            recoil_index: 0.0,
            punch_pitch: 0.0,
            punch_yaw: 0.0,
            punch_vel_pitch: 0.0,
            punch_vel_yaw: 0.0,
            last_shot_time: -1000.0,
            shots_fired: 0,
            next_attack_time: 0.0,
            reload_end_time: 0.0,
            reload_credited: false,
            deploy_end_time: 0.0,
            fire_held: false,
            carry_anchor_time: 0.0,
            carry_shots: 0,
        }
    }
}

/// Start the draw animation at `now` (weapon switch): cancels a reload and blocks firing
/// for `def.deploy_time`.
pub fn deploy(def: &WeaponDef, st: &mut WeaponState, now: f32) {
    st.reloading = false;
    st.deploy_end_time = now + def.deploy_time;
}

/// Per-tick shooter context. `now` = tick start time in round-relative seconds, `dt` =
/// 1/64.
#[derive(Copy, Clone, Debug)]
pub struct ShooterCtx {
    pub now: f32,
    pub dt: f32,
    pub want_fire: bool,
    pub want_reload: bool,
    pub on_ground: bool,
    /// FL_DUCKING: fully ducked.
    pub ducking: bool,
    /// m_bIsWalking (shift-walk).
    pub walking: bool,
    pub speed_2d: f32,
    pub vel_z: f32,
}

/// Values the bullet fired this tick must use.
#[derive(Copy, Clone, Debug)]
pub struct Shot {
    /// Radians, min(1, GetInaccuracy) before this shot's own penalty increment.
    pub inaccuracy: f32,
    /// Radians.
    pub spread: f32,
    /// Degrees, total aim punch at the shot (before this shot's kick).
    pub punch_pitch: f32,
    pub punch_yaw: f32,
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

// --- aim punch dynamics (EXTRACT, REPORT C2; the old CS:GO punch cvars, now hard-coded) ---

/// Sub-step length of the punch integration (128 Hz).
const PUNCH_SUBSTEP: f32 = 1.0 / 128.0;
/// Velocity decay per sub-step: exp(-4.5 / 128).
const PUNCH_VEL_DECAY: f32 = 0.965_454_55;
/// Velocity magnitudes below this are zero (deg/s).
const PUNCH_VEL_CUTOFF: f32 = 1.0 / 32.0;
/// Angle exponential decay per sub-step: exp(-8 / 128).
const PUNCH_ANGLE_DECAY: f32 = 0.939_413_07;
/// Angle linear decay per sub-step: 18 deg/s / 128.
const PUNCH_ANGLE_LINEAR: f32 = 0.140625;
const PUNCH_CLAMP: f32 = 89.0;

/// One 128 Hz sub-step of the aim punch (0x1511d60 velocity, 0x15176e0 angle):
///   v' = v * exp(-4.5/128), zero below 1/32
///   a *= exp(-0.0625); a shrinks by 0.140625 in length (to zero if shorter)
///   a += (v + v') / 256                                       (trapezoid)
/// The game evaluates this in closed form from the last kick; stepping it is the same
/// because the kicks here land on tick boundaries, which are sub-step boundaries. The
/// +-89 clamp is applied to the state where the game applies it to the read-out; they
/// only differ once the punch has saturated.
fn punch_substep(st: &mut WeaponState) {
    let cut = |p: f32, y: f32| if p * p + y * y < PUNCH_VEL_CUTOFF * PUNCH_VEL_CUTOFF { (0.0, 0.0) } else { (p, y) };
    let (v0p, v0y) = cut(st.punch_vel_pitch, st.punch_vel_yaw);
    let (v1p, v1y) = cut(v0p * PUNCH_VEL_DECAY, v0y * PUNCH_VEL_DECAY);
    let mut ap = st.punch_pitch * PUNCH_ANGLE_DECAY;
    let mut ay = st.punch_yaw * PUNCH_ANGLE_DECAY;
    let len = (ap * ap + ay * ay).sqrt();
    let k = if len > PUNCH_ANGLE_LINEAR { 1.0 - PUNCH_ANGLE_LINEAR / len } else { 0.0 };
    ap = ap * k + (v0p + v1p) * (1.0 / 256.0);
    ay = ay * k + (v0y + v1y) * (1.0 / 256.0);
    st.punch_pitch = ap.clamp(-PUNCH_CLAMP, PUNCH_CLAMP);
    st.punch_yaw = ay.clamp(-PUNCH_CLAMP, PUNCH_CLAMP);
    st.punch_vel_pitch = v1p;
    st.punch_vel_yaw = v1y;
}

// --- inaccuracy (EXTRACT, REPORT C1) ---

/// Movement inaccuracy band as fractions of the weapon max speed, and the exponent of
/// the running (not shift-walking) curve.
const MOVE_INACC_LO: f32 = 0.34;
const MOVE_INACC_HI: f32 = 0.95;
const MOVE_INACC_EXPONENT: f32 = 0.25;
/// Airborne recovery time = this * crouch recovery time.
const AIR_RECOVERY_FACTOR: f32 = 4.0;
/// Recoil index decay once the weapon rests: x0.01 per second, snapping to 0 below 0.1.
const RECOIL_INDEX_DECAY_PER_S: f32 = 0.01;
const RECOIL_INDEX_SNAP: f32 = 0.1;
/// The decay starts this long after `last_shot_time + cycle_time`.
const RECOIL_INDEX_DECAY_DELAY: f32 = 1.0 / 64.0;

/// GetRecoveryTime (0x1495850): seconds per factor-of-10 decay of the accuracy penalty.
/// Airborne: 4x the crouch time. Otherwise stand or crouch, blended initial -> final by
/// the integer recoil index between the transition bullets.
pub fn recovery_time(def: &WeaponDef, st: &WeaponState, ctx: &ShooterCtx) -> f32 {
    if !ctx.on_ground {
        return AIR_RECOVERY_FACTOR * def.recovery_crouch;
    }
    let (init, fin) = if ctx.ducking {
        (def.recovery_crouch, def.recovery_crouch_final)
    } else {
        (def.recovery_stand, def.recovery_stand_final)
    };
    if fin == -1.0 {
        return init;
    }
    let i = (st.recoil_index as i32) as f32;
    let (a, b) = (def.recovery_start_bullet as f32, def.recovery_end_bullet as f32);
    if a == b {
        return if i <= b { init } else { fin };
    }
    init + ((i - a) / (b - a)).clamp(0.0, 1.0) * (fin - init)
}

/// UpdateAccuracyPenalty (0x14a24e0) without the ladder branch: the penalty rises to the
/// stance/air target instantly and recovers towards it exponentially; then the
/// recoil-index decay rule.
fn update_accuracy_penalty(def: &WeaponDef, params: &CombatParams, st: &mut WeaponState, ctx: &ShooterCtx) {
    let mut target = if !ctx.on_ground {
        def.inacc_stand + def.inacc_jump * params.air_spread_scale
    } else if ctx.ducking {
        def.inacc_crouch
    } else {
        def.inacc_stand
    };
    if st.reloading {
        target += def.inacc_reload;
    }
    if target > st.accuracy_penalty {
        st.accuracy_penalty = target;
    } else {
        let rt = recovery_time(def, st, ctx);
        st.accuracy_penalty = if rt == 0.0 {
            target
        } else {
            target + (st.accuracy_penalty - target) * (-(std::f32::consts::LN_10 / rt) * ctx.dt).exp()
        };
    }

    if st.recoil_index > 0.0 && ctx.now > st.last_shot_time + def.cycle_time + RECOIL_INDEX_DECAY_DELAY {
        st.recoil_index *= RECOIL_INDEX_DECAY_PER_S.powf(ctx.dt);
        if st.recoil_index < RECOIL_INDEX_SNAP {
            st.recoil_index = 0.0;
        }
    }
}

/// Inaccuracy the weapon would have right now (radians), GetInaccuracy (0x1492b10):
///   penalty + move + air, capped at 1
///   move = f * inacc_move, f = clamp((speed - 0.34 max) / (0.95 max - 0.34 max), 0, 1),
///          raised to 0.25 unless shift-walking
///   air  = apex + (sqrt|vel_z| - 0.25 r) * (initial - apex) / (0.75 r), r = sqrt(jump
///          impulse), clamped to [0, 2 * initial]; only without a ground entity
/// Left out: m_flTurningInaccuracy (not decoded) and the strafing term (off by default).
pub fn current_inaccuracy(def: &WeaponDef, params: &CombatParams, st: &WeaponState, ctx: &ShooterCtx) -> f32 {
    let (lo, hi) = (MOVE_INACC_LO * def.max_speed, MOVE_INACC_HI * def.max_speed);
    let f = if hi > lo {
        ((ctx.speed_2d - lo) / (hi - lo)).clamp(0.0, 1.0)
    } else if ctx.speed_2d >= hi {
        1.0
    } else {
        0.0
    };
    let mut mv = 0.0;
    if f > 0.0 {
        mv = (if ctx.walking { f } else { f.powf(MOVE_INACC_EXPONENT) }) * def.inacc_move;
    }
    let mut air = 0.0;
    if !ctx.on_ground {
        let s = ctx.vel_z.abs().sqrt();
        let j_init = def.inacc_jump_initial * params.air_spread_scale;
        let j_apex = def.inacc_jump_apex * params.air_spread_scale;
        let r = params.jump_impulse.sqrt();
        air = j_apex + (s - 0.25 * r) * (j_init - j_apex) / (r - 0.25 * r);
        air = if air < 0.0 { 0.0 } else { air.min(2.0 * j_init) };
    }
    (st.accuracy_penalty + mv + air).min(1.0)
}

/// The ONLY per-tick entry point for a player's held weapon; call it every tick for every
/// alive player, also with `want_fire` false (the semi-auto trigger edge and all decays
/// live here). Returns the shot fired this tick, if any (at most one; every cycle time
/// exceeds 1/64 s).
///
/// Order inside:
///   1. Reload: credit ammo once `reload_end_time` is reached. Start a reload when the
///      weapon is idle (not deploying, cycling or reloading), the reserve is not empty
///      and either the clip is empty (auto reload, so it begins one fire cycle after the
///      last round; INFERRED from the Source ItemPostFrame order) or `want_reload` with a
///      non-full clip. Ammo credit and attack unlock share
///      m_flDisallowAttackAfterReloadStartDuration (GUESS: the game may credit earlier).
///   2. Aim punch advances by `dt` (two 128 Hz sub-steps per 64 Hz tick).
///   3. UpdateAccuracyPenalty and the recoil-index decay.
///   4. Fire if allowed: `want_fire`, clip > 0, no lockout, and a fresh press for
///      semi-auto weapons. Fire rate uses time-carry: when the shot was due within this
///      tick the next due time is one more `cycle_time` along the chain anchored at the
///      chain's first shot, otherwise (idle) the chain restarts at `now`, so the average
///      rate is exact and not quantised to ticks.
///      The returned `Shot` holds the inaccuracy and punch BEFORE the shot's own effects,
///      then (Fire, 0x14afe50): accuracy_penalty += inacc_fire; the recoil kick from
///      `table[(int)recoil_index & 63]` (entry 63 for semi-auto) goes into the punch
///      velocity; shots_fired += 1; recoil_index += 1.
///
/// GUESS: the kick is anchored at the tick time the shot fires (`now`). The binary builds
/// the anchor from sub-tick GameTime helpers the report could not resolve; a fractional
/// anchor would need the closed-form evaluation, so it is not a parameter.
pub fn weapon_tick(
    def: &WeaponDef,
    params: &CombatParams,
    table: &RecoilTable,
    st: &mut WeaponState,
    ctx: &ShooterCtx,
) -> Option<Shot> {
    let now = ctx.now;
    let eps = time_eps(now);
    let pressed = ctx.want_fire && !st.fire_held;
    st.fire_held = ctx.want_fire;
    if !ctx.want_fire {
        st.shots_fired = 0; // SDK: reset on trigger release
    }

    // 1. Reload.
    if st.reloading {
        let credit_time = st.reload_end_time - def.reload_time + def.reload_clip_time.min(def.reload_time);
        if !st.reload_credited && now + eps >= credit_time {
            let take = (def.clip_size - st.clip).min(st.reserve).max(0);
            st.clip += take;
            st.reserve -= take;
            st.reload_credited = true;
        }
        if now + eps >= st.reload_end_time {
            st.reloading = false;
        }
    }
    let idle = !def.melee && !st.reloading && now + eps >= st.deploy_end_time && now + eps >= st.next_attack_time;
    if idle && st.reserve > 0 && (st.clip <= 0 || (ctx.want_reload && st.clip < def.clip_size)) {
        st.reloading = true;
        st.reload_credited = false;
        st.reload_end_time = now + def.reload_time;
    }

    // 2. Aim punch.
    let substeps = (ctx.dt / PUNCH_SUBSTEP).round() as i32;
    for _ in 0..substeps {
        punch_substep(st);
    }

    // 3. Accuracy penalty and recoil index.
    update_accuracy_penalty(def, params, st, ctx);

    // 4. Fire.
    let lead = params.fire_subtick_lead * ctx.dt;
    let can_fire = !def.melee
        && !st.reloading
        && now + eps >= st.deploy_end_time
        && now + lead + eps >= st.next_attack_time;
    if !can_fire || st.clip <= 0 || !ctx.want_fire || (!def.full_auto && !pressed) {
        return None;
    }
    let shot = Shot {
        inaccuracy: current_inaccuracy(def, params, st, ctx),
        spread: def.spread,
        punch_pitch: st.punch_pitch,
        punch_yaw: st.punch_yaw,
    };

    let due_this_tick = st.next_attack_time > now - ctx.dt;
    if !due_this_tick {
        st.carry_anchor_time = now;
        st.carry_shots = 0;
    }
    st.carry_shots += 1;
    st.next_attack_time = st.carry_anchor_time + st.carry_shots as f32 * def.cycle_time;
    st.clip -= 1;
    st.last_shot_time = now;

    st.accuracy_penalty += def.inacc_fire;
    let idx = if def.full_auto { (st.recoil_index as i32 & 63) as usize } else { 63 };
    let (sin_a, cos_a) = table.angle_deg[idx].to_radians().sin_cos();
    st.punch_vel_pitch -= cos_a * table.magnitude[idx];
    st.punch_vel_yaw -= sin_a * table.magnitude[idx];
    st.shots_fired += 1;
    st.recoil_index += 1.0;
    Some(shot)
}

/// Unit bullet direction (REPORT C1 "Spread to direction", 1-bullet weapon).
///
/// The aim direction is the forward vector of `(view_pitch + punch_pitch * recoil_scale,
/// view_yaw + punch_yaw * recoil_scale)` (degrees). It is offset in tangent space by two
/// independent radial samples, radius uniform in r (EXTRACT, not sqrt):
///   R1 = inaccuracy * u[0], a1 = 2 pi u[1] ; R2 = spread * u[2], a2 = 2 pi u[3]
///   x = cos(a1) R1 + cos(a2) R2 ; y = sin(a1) R1 + sin(a2) R2
///   dir = normalize(fwd + right * x + up * y)     (this composition is INFERRED)
/// `u` are four independent uniforms in [0, 1). The game draws them from its ran1 stream
/// with a per-shot seed whose derivation is not resolved; any uniform source is
/// equivalent in distribution.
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
    let x = c1 * r1 + c2 * r2;
    let y = s1 * r1 + s2 * r2;
    (fwd + right * x + up * y).normalized()
}

// ---------------------------------------------------------------------------------------
// Hitboxes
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

pub const NUM_HITBOXES: usize = 19;

/// Standing (duck_amount 0) and fully crouched (duck_amount 1) capsule layouts.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Hitboxes {
    pub stand: [Capsule; NUM_HITBOXES],
    pub crouch: [Capsule; NUM_HITBOXES],
}

const fn cap(a: V3, b: V3, radius: f32, hitgroup: u8) -> Capsule {
    Capsule { a, b, radius, hitgroup }
}

/// EXTRACT (data/cs2_extract/hitboxes.json): the shared T/CT "cstrike" hitbox set posed
/// by the rifle idle clips. The live animgraph's aim-pitch, lean and movement layers are
/// not applied, so the torso keeps the authored ~30 degree rifle-stance turn.
const DEFAULT_HITBOXES: Hitboxes = Hitboxes {
    stand: [
        cap(v3(5.837, -0.539, 62.437), v3(5.58, -1.773, 67.044), 4.3, HITGROUP_HEAD), // head_0
        cap(v3(1.183, 2.77, 60.524), v3(2.024, 1.925, 61.285), 3.5, HITGROUP_NECK), // neck_0
        cap(v3(-4.497, 2.098, 35.928), v3(-0.731, 7.268, 36.151), 6.0, HITGROUP_STOMACH), // pelvis
        cap(v3(-0.964, 7.107, 40.795), v3(-5.029, 2.43, 41.017), 6.0, HITGROUP_STOMACH), // spine_0
        cap(v3(-3.423, 2.522, 47.323), v3(-0.496, 6.328, 46.939), 6.5, HITGROUP_CHEST), // spine_1
        cap(v3(-4.016, 1.306, 53.152), v3(1.531, 7.322, 52.632), 6.2, HITGROUP_CHEST), // spine_2
        cap(v3(-4.717, -0.225, 57.425), v3(3.674, 8.297, 56.437), 5.0, HITGROUP_CHEST), // spine_3
        cap(v3(0.431, 7.593, 34.175), v3(10.039, 6.391, 22.448), 5.0, HITGROUP_LEFT_LEG), // leg_upper_l
        cap(v3(-5.357, 0.88, 33.847), v3(-5.73, -6.167, 20.384), 5.0, HITGROUP_RIGHT_LEG), // leg_upper_r
        cap(v3(10.845, 6.643, 20.853), v3(11.333, 10.585, 4.419), 4.0, HITGROUP_LEFT_LEG), // leg_lower_l
        cap(v3(-5.401, -6.529, 18.91), v3(-13.387, -3.2, 4.378), 4.0, HITGROUP_RIGHT_LEG), // leg_lower_r
        cap(v3(9.101, 10.746, 1.364), v3(17.801, 8.231, 1.052), 2.6, HITGROUP_LEFT_LEG), // ankle_l
        cap(v3(-9.515, -8.957, 1.067), v3(-14.084, -1.168, 1.393), 2.6, HITGROUP_RIGHT_LEG), // ankle_r
        cap(v3(21.508, -1.862, 58.032), v3(24.437, -3.902, 58.971), 2.3, HITGROUP_LEFT_ARM), // hand_l
        cap(v3(7.992, -5.027, 55.833), v3(11.333, -3.993, 55.226), 2.3, HITGROUP_RIGHT_ARM), // hand_r
        cap(v3(6.965, 7.759, 56.165), v3(17.211, 6.638, 51.781), 3.3, HITGROUP_LEFT_ARM), // arm_upper_l
        cap(v3(17.747, 6.58, 51.552), v3(21.2, -0.954, 57.148), 3.0, HITGROUP_LEFT_ARM), // arm_lower_l
        cap(v3(-3.985, -3.412, 58.672), v3(-0.152, -10.62, 51.005), 3.3, HITGROUP_RIGHT_ARM), // arm_upper_r
        cap(v3(0.049, -10.998, 50.603), v3(7.204, -5.524, 54.972), 3.0, HITGROUP_RIGHT_ARM), // arm_lower_r
    ],
    crouch: [
        cap(v3(9.189, -0.041, 45.32), v3(9.569, -0.908, 50.001), 4.3, HITGROUP_HEAD), // head_0
        cap(v3(3.168, 2.636, 45.248), v3(4.374, 1.974, 45.578), 3.5, HITGROUP_NECK), // neck_0
        cap(v3(-10.065, 5.574, 25.334), v3(-6.149, 10.626, 25.028), 6.0, HITGROUP_STOMACH), // pelvis
        cap(v3(-6.319, 11.018, 29.859), v3(-9.454, 5.669, 29.875), 6.0, HITGROUP_STOMACH), // spine_0
        cap(v3(-6.249, 4.988, 35.311), v3(-4.312, 9.397, 35.236), 6.5, HITGROUP_CHEST), // spine_1
        cap(v3(-4.063, 1.957, 39.716), v3(-0.004, 9.079, 39.528), 6.2, HITGROUP_CHEST), // spine_2
        cap(v3(-2.802, -0.882, 42.988), v3(3.28, 9.458, 42.687), 5.0, HITGROUP_CHEST), // spine_3
        cap(v3(-4.699, 10.834, 23.875), v3(10.154, 8.589, 21.499), 5.0, HITGROUP_LEFT_LEG), // leg_upper_l
        cap(v3(-10.644, 3.838, 23.982), v3(-6.206, -9.606, 18.449), 5.0, HITGROUP_RIGHT_LEG), // leg_upper_r
        cap(v3(11.823, 8.726, 20.439), v3(9.404, 13.373, 4.364), 4.0, HITGROUP_LEFT_LEG), // leg_lower_l
        cap(v3(-5.404, -10.596, 17.71), v3(-13.579, -4.264, 4.327), 4.0, HITGROUP_RIGHT_LEG), // leg_lower_r
        cap(v3(7.283, 13.37, 1.34), v3(15.999, 10.907, 1.049), 2.6, HITGROUP_LEFT_LEG), // ankle_l
        cap(v3(-9.618, -10.128, 1.066), v3(-14.125, -2.303, 1.373), 2.6, HITGROUP_RIGHT_LEG), // ankle_r
        cap(v3(16.752, -0.954, 36.132), v3(19.675, -3.01, 37.055), 2.3, HITGROUP_LEFT_ARM), // hand_l
        cap(v3(3.263, -4.092, 33.736), v3(6.608, -3.039, 33.184), 2.3, HITGROUP_RIGHT_ARM), // hand_r
        cap(v3(6.524, 9.698, 42.307), v3(12.462, 8.889, 32.845), 3.3, HITGROUP_LEFT_ARM), // arm_upper_l
        cap(v3(12.774, 8.847, 32.35), v3(16.425, 0.092, 35.515), 3.0, HITGROUP_LEFT_ARM), // arm_lower_l
        cap(v3(-2.464, -2.956, 42.25), v3(-6.946, -7.643, 33.119), 3.3, HITGROUP_RIGHT_ARM), // arm_upper_r
        cap(v3(-7.181, -7.889, 32.64), v3(2.123, -4.281, 33.456), 3.0, HITGROUP_RIGHT_ARM), // arm_lower_r
    ],
};

pub fn default_hitboxes() -> Hitboxes {
    DEFAULT_HITBOXES
}

/// World-space capsules of a player at feet position `player_pos`, facing `player_yaw_deg`:
/// each capsule is the linear blend stand -> crouch by `duck_amount` in [0, 1] (GUESS: the
/// game blends animation poses, not capsule end points), rotated by yaw about z.
pub fn player_capsules(player_pos: V3, player_yaw_deg: f32, duck_amount: f32, hb: &Hitboxes) -> [Capsule; NUM_HITBOXES] {
    let duck = duck_amount.clamp(0.0, 1.0);
    let (sy, cy) = player_yaw_deg.to_radians().sin_cos();
    // Local +x -> forward (cy, sy), local +y -> left (-sy, cy).
    let to_world = |p: V3| player_pos + v3(p.x * cy - p.y * sy, p.x * sy + p.y * cy, p.z);
    let mut out = hb.stand;
    for i in 0..NUM_HITBOXES {
        let (s, c) = (&hb.stand[i], &hb.crouch[i]);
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

/// Centre height and radius of a sphere around the feet origin that contains every
/// default capsule in both poses at any yaw (farthest surface point: 42.7 units).
const BOUND_CENTRE_Z: f32 = 36.0;
const BOUND_RADIUS: f32 = 48.0;

/// Closest hitbox hit of a bullet ray against one player.
///
/// `origin`/`dir` (unit) in world space, `max_dist` in units, `player_pos` = feet origin.
/// Returns `(distance along the ray, hitgroup)` of the nearest capsule hit within
/// `max_dist`, or None. Where capsules overlap the nearer surface wins. Capsules reaching
/// more than `BOUND_RADIUS` from the hull middle would be culled; the default set fits.
pub fn ray_vs_player(
    origin: V3,
    dir: V3,
    max_dist: f32,
    player_pos: V3,
    player_yaw_deg: f32,
    duck_amount: f32,
    hb: &Hitboxes,
) -> Option<(f32, u8)> {
    // Advance the origin to the point of closest approach to the player's middle so the
    // intersection math runs on small numbers (f32 precision at long range), and reject
    // rays that pass farther than any capsule can reach.
    let centre = player_pos + v3(0.0, 0.0, BOUND_CENTRE_Z);
    let t0 = (centre - origin).dot(dir).max(0.0);
    let near = origin + dir * t0;
    if (near - centre).len_sq() > BOUND_RADIUS * BOUND_RADIUS {
        return None;
    }
    // Start the local ray just outside the bound so entry points stay at t >= 0.
    let back = t0.min(2.0 * BOUND_RADIUS);
    let start = near - dir * back;
    let base_t = t0 - back;

    let caps = player_capsules(player_pos, player_yaw_deg, duck_amount, hb);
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

/// Flinch-stack tagging of a victim hit by `attacker_def` (EXTRACT, 0x15a3f00, REPORT C5;
/// independent of armor and hitgroup). With L/S the attacker weapon's large/small flinch
/// modifiers and m the victim weapon's max speed (<= 0: no weapon):
///   stack = min(stack, L - (1 - stack) * S)
///   tag = stack * mp_tagging_scale
///   a = min(1, (m - 80) / 170) ; b = max(0.15, (m - 120) / 130)      (no weapon: a = b = 1)
///   t = (0.8 b + 0.08) * tag ; lo = max(0.2, (1.2 a - 0.08) * 0.25)
///   res = lo if lo > t else min(t, max(L, 0.65))
///   vel_modifier = min(vel_modifier, 1 + (res - 1) * ff)
/// `ff` is the friendly-fire damage reduction ratio, 1 for enemies. Returns the stamina
/// the game adds, `(1 - res) * 8` (the caller clamps to sv_staminamax or ignores it).
pub fn apply_tag(
    attacker_def: &WeaponDef,
    params: &CombatParams,
    victim_weapon_max_speed: f32,
    ff: f32,
    flinch_stack: &mut f32,
    vel_modifier: &mut f32,
) -> f32 {
    let (large, small) = (attacker_def.flinch_large, attacker_def.flinch_small);
    let stack = flinch_stack.min(large - (1.0 - *flinch_stack) * small);
    *flinch_stack = stack;
    let tag = stack * params.tagging_scale;
    let m = victim_weapon_max_speed;
    let (a, b) = if m > 0.0 { (((m - 80.0) / 170.0).min(1.0), ((m - 120.0) / 130.0).max(0.15)) } else { (1.0, 1.0) };
    let t = (0.8 * b + 0.08) * tag;
    let lo = ((1.2 * a - 0.08) * 0.25).max(0.2);
    let res = if lo > t { lo } else { t.min(large.max(0.65)) };
    *vel_modifier = vel_modifier.min(1.0 + (res - 1.0) * ff);
    (1.0 - res) * 8.0
}

/// Flinch stack after `dt` seconds of recovery toward 1. (The velocity modifier's own
/// 0.4/s on-ground recovery lives in movement.rs.)
pub fn recover_flinch(params: &CombatParams, flinch_stack: f32, dt: f32) -> f32 {
    (flinch_stack + params.flinch_recovery_rate * dt).min(1.0)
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
    const M4A1S: u16 = 60;
    const GLOCK: u16 = 4;

    fn ak() -> &'static WeaponDef {
        weapon_def(AK).unwrap()
    }

    /// Standing still on the ground at tick `tick`.
    fn ctx(tick: i32, want_fire: bool) -> ShooterCtx {
        ShooterCtx {
            now: tick as f32 * DT,
            dt: DT,
            want_fire,
            want_reload: false,
            on_ground: true,
            ducking: false,
            walking: false,
            speed_2d: 0.0,
            vel_z: 0.0,
        }
    }

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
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
            assert_eq!(d.attack_movespeed_factor, 1.0);
        }
        assert!(weapon_def(9999).is_none());
        assert!(weapon_def(42).unwrap().melee && weapon_def(59).unwrap().melee);
        assert_eq!(weapon_def(60).unwrap().headshot_multiplier, 3.475);
        assert_eq!(weapon_def(60).unwrap().clip_size, 20);
        assert_eq!((ak().recoil_seed, ak().inacc_jump_initial), (223, 0.10094));
        assert_eq!(weapon_def(60).unwrap().recoil_magnitude, 21.0); // silencer-on mode
    }

    // --- 1. recoil tables ---------------------------------------------------------------

    /// Expected values from recoil_patterns.json: first 8 and last 2 (angle, magnitude)
    /// entries, then sum(angle), sum(magnitude), sum((i+1)*angle), sum((i+1)*magnitude)
    /// over all 64.
    struct TableExpect {
        first8: [(f32, f32); 8],
        last2: [(f32, f32); 2],
        sums: [f64; 4],
    }

    const AK_TABLE: TableExpect = TableExpect {
        first8: [
            (27.33032, 22.5),
            (-17.83039, 21.63281),
            (5.80078, 22.95542),
            (1.6354, 25.15307),
            (-15.53862, 27.81888),
            (-9.26207, 29.0185),
            (-18.04768, 29.55832),
            (12.5035, 29.80124),
        ],
        last2: [(-19.58721, 30.0), (20.377, 30.0)],
        sums: [-194.28922, 1888.27563, -8945.90297, 62312.17127],
    };
    const M4A4_TABLE: TableExpect = TableExpect {
        first8: [
            (-12.32443, 17.25),
            (-0.56322, 16.58516),
            (19.90497, 17.59916),
            (-13.72473, 19.28402),
            (15.36991, 21.32781),
            (7.5159, 22.24751),
            (-24.04101, 22.66138),
            (-13.20392, 22.84762),
        ],
        last2: [(-45.37904, 23.0), (-21.72126, 23.0)],
        sums: [290.20398, 1447.678, 5340.85253, 47772.66486],
    };
    /// table_mode1 (silencer on), the mode `weapon_def(60)` holds.
    const M4A1S_TABLE: TableExpect = TableExpect {
        first8: [
            (-11.44411, 15.75),
            (-0.52299, 15.14297),
            (18.48319, 16.06879),
            (-12.74438, 17.60715),
            (14.27206, 19.47322),
            (6.97905, 20.31295),
            (-22.3238, 20.69083),
            (-12.26078, 20.86087),
        ],
        last2: [(-42.13768, 21.0), (-20.16974, 21.0)],
        sums: [269.47518, 1321.79296, 4959.36484, 43618.5201],
    };
    /// table_mode0 (silencer off): the mode recoil_patterns.json's spray uses.
    const M4A1S_MODE0_TABLE: TableExpect = TableExpect {
        first8: [
            (-11.44411, 20.4158),
            (-0.52299, 17.56051),
            (18.48319, 19.71965),
            (-12.74438, 21.06994),
            (14.27206, 23.71588),
            (6.97905, 24.2836),
            (-22.3238, 25.16147),
            (-12.26078, 26.36919),
        ],
        last2: [(-42.13768, 23.9028), (-20.16974, 25.19862)],
        sums: [269.47518, 1566.68427, 4959.36484, 51407.38013],
    };

    fn m4a1s_mode0() -> WeaponDef {
        WeaponDef { recoil_magnitude: 25.0, recoil_magnitude_variance: 3.0, ..*weapon_def(M4A1S).unwrap() }
    }

    fn check_table(def: &WeaponDef, e: &TableExpect) {
        let t = recoil_table(def);
        let mut checked = 0;
        for (i, &(a, m)) in e.first8.iter().enumerate().chain(e.last2.iter().enumerate().map(|(i, v)| (62 + i, v))) {
            assert!(close(t.angle_deg[i], a, 1e-4), "{} angle[{i}] {} vs {a}", def.name, t.angle_deg[i]);
            assert!(close(t.magnitude[i], m, 1e-4), "{} magnitude[{i}] {} vs {m}", def.name, t.magnitude[i]);
            checked += 1;
        }
        assert_eq!(checked, 10);
        // Checksums cover the other 54 entries. The JSON is rounded to 5 decimals: the
        // plain sums can be off by 64 * 5e-6, the weighted ones by 2080 * 5e-6 = 0.0104;
        // a single entry off by 1e-4 * 64 would not hide in both.
        let mut s = [0.0f64; 4];
        for i in 0..RECOIL_TABLE_LEN {
            let (a, m, w) = (t.angle_deg[i] as f64, t.magnitude[i] as f64, (i + 1) as f64);
            s[0] += a;
            s[1] += m;
            s[2] += w * a;
            s[3] += w * m;
        }
        for k in 0..4 {
            let tol = if k < 2 { 1e-3 } else { 0.02 };
            assert!((s[k] - e.sums[k]).abs() < tol, "{} checksum {k}: {} vs {}", def.name, s[k], e.sums[k]);
        }
    }

    #[test]
    fn recoil_tables_match_extract() {
        check_table(ak(), &AK_TABLE);
        check_table(weapon_def(M4A4).unwrap(), &M4A4_TABLE);
        check_table(weapon_def(M4A1S).unwrap(), &M4A1S_TABLE);
        check_table(&m4a1s_mode0(), &M4A1S_MODE0_TABLE);
        // Semi-auto tables skip the smoothing and the first-four scaling: with no
        // magnitude variance every entry is the base magnitude.
        let g = recoil_table(weapon_def(GLOCK).unwrap());
        assert!(g.magnitude.iter().all(|&m| m == 18.0));
        assert!(g.angle_deg.iter().all(|&a| a.abs() <= 20.0) && g.angle_deg.iter().any(|&a| a.abs() > 10.0));
    }

    // --- 2. spray punch -----------------------------------------------------------------

    /// recoil_patterns.json `spray_first_30`: (punch_pitch_at_shot, punch_yaw_at_shot).
    const AK_SPRAY: [(f32, f32); 30] = [(0.0, 0.0), (-0.1014, -0.0524), (-0.6395, 0.0007), (-1.4578, -0.0735), (-2.3341, -0.098), (-3.1449, 0.2378), (-3.8818, 0.4489), (-4.4272, 0.8086), (-4.8497, 0.3794), (-4.7358, -0.7792), (-4.8635, -1.3572), (-5.1328, -1.0171), (-5.1719, -1.4362), (-4.9984, -2.1173), (-5.1131, -2.2159), (-5.2196, -1.1998), (-5.39, -0.6377), (-5.5515, -0.237), (-5.5609, 0.4653), (-5.3189, 1.3937), (-5.3398, 0.8596), (-5.3987, 1.0019), (-5.5435, 0.7985), (-5.6792, 0.581), (-5.5934, 1.0921), (-5.6324, 1.2459), (-5.6919, 0.7076), (-5.6069, -0.1979), (-5.1688, -1.3794), (-5.1442, -1.8097)];
    const M4A4_SPRAY: [(f32, f32); 30] = [(0.0, 0.0), (-0.0894, 0.0195), (-0.3644, 0.0343), (-0.8571, -0.1018), (-1.4655, 0.0454), (-2.1092, -0.1604), (-2.7366, -0.2798), (-3.1726, 0.1472), (-3.5615, 0.4241), (-3.6435, 1.0357), (-3.8839, 0.885), (-4.0815, 0.4283), (-4.0355, -0.3666), (-3.9584, -1.0439), (-3.7732, -1.6954), (-3.9035, -1.7234), (-4.1029, -1.5187), (-4.0546, -1.7961), (-3.936, -2.1507), (-4.0333, -2.1043), (-4.098, -1.2258), (-4.213, -0.9028), (-4.2288, -0.1962), (-4.3295, 0.0538), (-4.4071, 0.3679), (-4.4616, 0.0845), (-4.5129, 0.2288), (-4.5778, 0.3243), (-4.6333, 0.4125), (-4.6677, 0.5345)];
    /// Mode 0 (silencer off): build_recoil.py simulates every weapon with table_mode0.
    const M4A1S_MODE0_SPRAY: [(f32, f32); 30] = [(0.0, 0.0), (-0.1015, 0.0205), (-0.4768, 0.0431), (-1.0533, -0.1211), (-1.6827, 0.0479), (-2.3412, -0.1778), (-2.9415, -0.2925), (-3.353, 0.1799), (-3.7749, 0.4664), (-3.8847, 1.1318), (-4.0787, 0.9134), (-4.2498, 0.3929), (-4.1075, -0.417), (-3.9399, -1.0507), (-3.6623, -1.6136), (-3.6699, -1.5376), (-3.8034, -1.2883), (-3.7275, -1.5581), (-3.5854, -1.8651), (-3.7511, -1.8031), (-3.8943, -0.9104), (-4.1222, -0.6751), (-4.1616, -0.013), (-4.2309, 0.1641), (-4.3663, 0.4519), (-4.4104, 0.1101), (-4.4332, 0.251), (-4.4371, 0.3276), (-4.522, 0.4072), (-4.5999, 0.5263)];

    /// Hold fire standing still; returns (tick, punch pitch, punch yaw) of each shot.
    fn sim_spray(def: &WeaponDef, shots: usize) -> Vec<(i32, f32, f32)> {
        let p = CombatParams::default();
        let table = recoil_table(def);
        let mut st = WeaponState::new(def);
        st.clip = shots as i32; // the JSON spray ignores the clip size (M4A1-S holds 20)
        let mut out = Vec::new();
        let mut tick = 0;
        while out.len() < shots && tick < 2000 {
            if let Some(s) = weapon_tick(def, &p, &table, &mut st, &ctx(tick, true)) {
                out.push((tick, s.punch_pitch, s.punch_yaw));
            }
            tick += 1;
        }
        out
    }

    /// Independent f64 port of the report's closed-form punch evaluation (the method of
    /// tools2/build_recoil.py): punch at each shot time, kicks anchored at the shot times.
    fn reference_spray(table: &RecoilTable, times: &[f64]) -> Vec<(f64, f64)> {
        fn vel(v0: (f64, f64), t: f64) -> (f64, f64) {
            let k = if t > 0.0 { (-4.5 * t).exp() } else { 1.0 };
            let v = (v0.0 * k, v0.1 * k);
            if (v.0 * v.0 + v.1 * v.1).sqrt() >= 0.03125 {
                v
            } else {
                (0.0, 0.0)
            }
        }
        fn angle_at(a0: (f64, f64), v0: (f64, f64), t: f64) -> (f64, f64) {
            let x = t * 128.0;
            // Tick-aligned times are exact multiples of 1/128 up to f64 rounding.
            let n = (x + 1e-9).floor();
            let f = (x - n).max(0.0);
            let mut a = a0;
            let mut states = vec![a];
            for i in 1..=(n as usize + 1) {
                let d = (-0.0625f64).exp();
                a = (a.0 * d, a.1 * d);
                let len = (a.0 * a.0 + a.1 * a.1).sqrt();
                let k = if len > 0.140625 { 1.0 - 0.140625 / len } else { 0.0 };
                let (va, vb) = (vel(v0, (i - 1) as f64 / 128.0), vel(v0, i as f64 / 128.0));
                a = (a.0 * k + (va.0 + vb.0) / 256.0, a.1 * k + (va.1 + vb.1) / 256.0);
                states.push(a);
            }
            let (s0, s1) = (states[n as usize], states[n as usize + 1]);
            ((s0.0 + (s1.0 - s0.0) * f).clamp(-89.0, 89.0), (s0.1 + (s1.1 - s0.1) * f).clamp(-89.0, 89.0))
        }
        let (mut base_t, mut base_a, mut base_v) = (0.0, (0.0, 0.0), (0.0, 0.0));
        let mut out = Vec::new();
        for (k, &t) in times.iter().enumerate() {
            let a = angle_at(base_a, base_v, t - base_t);
            let v = vel(base_v, t - base_t);
            let (ang, mag) = ((table.angle_deg[k] as f64).to_radians(), table.magnitude[k] as f64);
            out.push(a);
            base_t = t;
            base_a = a;
            base_v = (v.0 - ang.cos() * mag, v.1 - ang.sin() * mag);
        }
        out
    }

    /// Worst (pitch, yaw) absolute difference over shots `range` (0-based).
    fn worst(sim: &[(f64, f64)], want: &[(f32, f32)], range: std::ops::Range<usize>) -> f64 {
        range.map(|k| (sim[k].0 - want[k].0 as f64).abs().max((sim[k].1 - want[k].1 as f64).abs())).fold(0.0, f64::max)
    }

    /// Runs the three comparisons for one weapon and returns the worst deviation of the
    /// tick-quantised spray from the JSON over (shots 2-6, all 30 shots, shot 30).
    fn check_spray(def: &WeaponDef, json: &[(f32, f32); 30]) -> (f64, f64, f64) {
        let table = recoil_table(def);
        let sim = sim_spray(def, 30);
        assert_eq!(sim.len(), 30, "{}", def.name);
        assert!(sim[29].1 < -4.0, "{}: spray did not climb ({})", def.name, sim[29].1);

        // (a) The reference at exact cycle multiples reproduces the JSON, which validates
        // the reference (and the generated table over 30 entries).
        let exact: Vec<f64> = (0..30).map(|k| k as f64 * def.cycle_time as f64).collect();
        let ref_exact = reference_spray(&table, &exact);
        let e = worst(&ref_exact, json, 0..30);
        assert!(e < 2e-3, "{}: reference vs JSON off by {e}", def.name);

        // (b) The per-tick implementation equals the closed form evaluated at the ticks it
        // actually fired on: the incremental dynamics are the game's.
        let tick_times: Vec<f64> = sim.iter().map(|s| s.0 as f64 / 64.0).collect();
        let ref_ticks = reference_spray(&table, &tick_times);
        let sim64: Vec<(f64, f64)> = sim.iter().map(|s| (s.1 as f64, s.2 as f64)).collect();
        let want: Vec<(f32, f32)> = ref_ticks.iter().map(|a| (a.0 as f32, a.1 as f32)).collect();
        let e = worst(&sim64, &want, 0..30);
        assert!(e < 2e-3, "{}: weapon_tick vs closed form at its own shot ticks off by {e}", def.name);

        // Shots fire on the first tick at or after k * cycle_time (time-carry).
        for (k, s) in sim.iter().enumerate() {
            assert_eq!(s.0, (k as f64 * def.cycle_time as f64 * 64.0 - 1e-4).ceil() as i32, "{} shot {k}", def.name);
        }
        (worst(&sim64, json, 1..6), worst(&sim64, json, 0..30), worst(&sim64, json, 29..30))
    }

    /// Tolerances against the JSON, which fires every shot exactly at k * cycle_time: here
    /// a shot fires on the first 64 Hz tick at or after that time, up to one tick
    /// (15.6 ms) late, while the punch moves at up to ~8 deg/s early in a spray, so
    /// 0.1 deg for shots 2-6 and 0.15 deg for all 30 (measured worst case: AK 0.047 /
    /// 0.079, M4A4 0.063 / 0.119, M4A1-S mode 0 0.040 / 0.060). The dynamics themselves are
    /// checked to 2e-3 inside `check_spray`.
    #[test]
    fn spray_matches_extract() {
        let mut weapons = 0;
        for (def, json) in [(*ak(), &AK_SPRAY), (*weapon_def(M4A4).unwrap(), &M4A4_SPRAY), (m4a1s_mode0(), &M4A1S_MODE0_SPRAY)] {
            let (early, all, last) = check_spray(&def, json);
            println!("{}: worst deviation from JSON: shots 2-6 {early:.4}, all 30 {all:.4}, shot 30 {last:.4} deg", def.name);
            assert!(early < 0.1, "{}: shots 2-6 off by {early}", def.name);
            assert!(all < 0.15, "{}: off by {all}", def.name);
            weapons += 1;
        }
        assert_eq!(weapons, 3);
        // The report's headline numbers for the AK.
        let sim = sim_spray(ak(), 30);
        assert!(close(sim[29].1, -5.14, 0.15) && close(sim[29].2, -1.81, 0.15), "{:?}", sim[29]);
        for (k, want) in [(1, (-0.10, -0.05)), (2, (-0.64, 0.00)), (3, (-1.46, -0.07)), (4, (-2.33, -0.10)), (5, (-3.14, 0.24))] {
            assert!(close(sim[k].1, want.0, 0.1) && close(sim[k].2, want.1, 0.1), "shot {}: {:?}", k + 1, sim[k]);
        }
    }

    #[test]
    fn punch_constants_and_decay() {
        assert!(close(PUNCH_VEL_DECAY, (-4.5f32 / 128.0).exp(), 1e-7));
        assert!(close(PUNCH_ANGLE_DECAY, (-0.0625f32).exp(), 1e-7));
        // After a spray the punch returns to exactly zero and the velocity cuts off.
        let def = ak();
        let p = CombatParams::default();
        let table = recoil_table(def);
        let mut st = WeaponState::new(def);
        for tick in 0..64 {
            weapon_tick(def, &p, &table, &mut st, &ctx(tick, true));
        }
        assert!(st.punch_pitch < -3.0 && st.punch_vel_pitch < -10.0);
        for tick in 64..64 * 6 {
            weapon_tick(def, &p, &table, &mut st, &ctx(tick, false));
        }
        assert_eq!((st.punch_pitch, st.punch_yaw, st.punch_vel_pitch, st.punch_vel_yaw), (0.0, 0.0, 0.0, 0.0));
        // Clamp.
        st.punch_pitch = -500.0;
        punch_substep(&mut st);
        assert_eq!(st.punch_pitch, -89.0);
    }

    // --- 3. damage ----------------------------------------------------------------------

    #[test]
    fn damage_spot_checks() {
        let p = CombatParams::default();
        let m4 = weapon_def(M4A4).unwrap();
        // AK chest.
        assert_eq!(compute_damage(ak(), &p, 0.0, HITGROUP_CHEST, 0, false), (36, 0));
        // 36 * 0.775 = 27.9 -> 27; absorbed (36 - 27.9) * 0.5 = 4.05 -> 4 armor.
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
        // Arms and neck are x1 and armored like the chest by default; generic too.
        for hg in [HITGROUP_LEFT_ARM, HITGROUP_RIGHT_ARM, HITGROUP_NECK, HITGROUP_GENERIC] {
            assert_eq!(compute_damage(ak(), &p, 0.0, hg, 100, false), (27, 4), "hitgroup {hg}");
            assert_eq!(compute_damage(ak(), &p, 0.0, hg, 0, true), (36, 0), "hitgroup {hg}");
        }
        // The two ShouldArmorApply choices.
        let no_arms = CombatParams { arms_armored: false, ..p };
        assert_eq!(compute_damage(ak(), &no_arms, 0.0, HITGROUP_LEFT_ARM, 100, true), (36, 0));
        let neck_helmet = CombatParams { neck_needs_helmet: true, ..p };
        assert_eq!(compute_damage(ak(), &neck_helmet, 0.0, HITGROUP_NECK, 100, false), (36, 0));
        assert_eq!(compute_damage(ak(), &neck_helmet, 0.0, HITGROUP_NECK, 100, true), (27, 4));
        // M4A1-S head uses its own 3.475 multiplier: 38 * 3.475 = 132.05.
        assert_eq!(compute_damage(weapon_def(M4A1S).unwrap(), &p, 0.0, HITGROUP_HEAD, 0, false), (132, 0));
        // taken > armor: 4.05 > 1, so the armor is spent and hp = 36 - 1/0.5 = 34.
        assert_eq!(compute_damage(ak(), &p, 0.0, HITGROUP_CHEST, 1, false), (34, 1));
        // 4.05 > 4 as well (hp = 36 - 8 = 28), but 5 armor absorbs the full 4.05.
        assert_eq!(compute_damage(ak(), &p, 0.0, HITGROUP_CHEST, 4, false), (28, 4));
        assert_eq!(compute_damage(ak(), &p, 0.0, HITGROUP_CHEST, 5, false), (27, 4));
        // Range falloff: 36 * 0.98^(d/500) = 35.28, 34.57, 33.21.
        assert_eq!(compute_damage(ak(), &p, 500.0, HITGROUP_CHEST, 0, false), (35, 0));
        assert_eq!(compute_damage(ak(), &p, 1000.0, HITGROUP_CHEST, 0, false), (34, 0));
        assert_eq!(compute_damage(ak(), &p, 2000.0, HITGROUP_CHEST, 0, false), (33, 0));
        // M4A4 at 2000: 33 * 0.97^4 = 29.21; armored 20.45.
        assert_eq!(compute_damage(m4, &p, 2000.0, HITGROUP_CHEST, 0, false), (29, 0));
        assert_eq!(compute_damage(m4, &p, 2000.0, HITGROUP_CHEST, 100, false), (20, 4));
        // Beyond the weapon range nothing.
        assert_eq!(compute_damage(ak(), &p, 8193.0, HITGROUP_HEAD, 0, false), (0, 0));
        // Rounding bias: 27.9 rounds to 28 with bias 0.5.
        let nearest = CombatParams { damage_round_bias: 0.5, ..p };
        assert_eq!(compute_damage(ak(), &nearest, 0.0, HITGROUP_CHEST, 100, false), (28, 4));
    }

    // --- 4. fire rate and reload --------------------------------------------------------

    fn count_shots(def: &WeaponDef, st: &mut WeaponState, ticks: std::ops::Range<i32>, fire: impl Fn(i32) -> bool) -> i32 {
        let p = CombatParams::default();
        let table = recoil_table(def);
        let mut n = 0;
        for tick in ticks {
            if weapon_tick(def, &p, &table, st, &ctx(tick, fire(tick))).is_some() {
                n += 1;
            }
        }
        n
    }

    #[test]
    fn fire_rate() {
        // AK: shots due at 0.0, 0.1, .. 0.9 within the 64 ticks of [0, 1).
        let mut st = WeaponState::new(ak());
        assert_eq!(count_shots(ak(), &mut st, 0..64, |_| true), 10);
        assert_eq!((st.clip, st.shots_fired, st.recoil_index), (20, 10, 10.0));
        // M4A4: due at k * 0.09 for k = 0..=10 (0.90 <= 63/64 < 0.99): 11 shots.
        let m4 = weapon_def(M4A4).unwrap();
        let mut st = WeaponState::new(m4);
        assert_eq!(count_shots(m4, &mut st, 0..64, |_| true), 11);
        // Over 10 s the average rate is exact, not tick-quantised: 100 AK shots need the
        // reloads out of the way, so give a big clip.
        let mut st = WeaponState::new(ak());
        st.clip = 1000;
        assert_eq!(count_shots(ak(), &mut st, 0..640, |_| true), 100);
        // Releasing the trigger resets shots_fired; knives never fire.
        count_shots(ak(), &mut st, 640..641, |_| false);
        assert_eq!(st.shots_fired, 0);
        let knife = weapon_def(42).unwrap();
        let mut st = WeaponState::new(knife);
        assert_eq!(count_shots(knife, &mut st, 0..64, |_| true), 0);
        // Deploy lockout: AK deploy 1.0 s, first shot at tick 64.
        let mut st = WeaponState::new(ak());
        deploy(ak(), &mut st, 0.0);
        assert_eq!(count_shots(ak(), &mut st, 0..64, |_| true), 0);
        assert_eq!(count_shots(ak(), &mut st, 64..65, |_| true), 1);
    }

    #[test]
    fn auto_reload_after_30_shots() {
        let def = ak();
        let mut st = WeaponState::new(def);
        // 30th shot is due at 2.9 s = tick 185.6 -> tick 186.
        assert_eq!(count_shots(def, &mut st, 0..186, |_| true), 29);
        assert_eq!(count_shots(def, &mut st, 186..187, |_| true), 1);
        assert_eq!((st.clip, st.reloading), (0, false));
        // The reload starts when the next shot would be due (3.0 s = tick 192).
        assert_eq!(count_shots(def, &mut st, 187..192, |_| true), 0);
        assert!(!st.reloading);
        assert_eq!(count_shots(def, &mut st, 192..193, |_| true), 0);
        assert!(st.reloading);
        // Lockout 2.466667 s: ends at 5.466667 s = tick 349.87 -> tick 350.
        // The clip refills 70 ticks into the reload (tick 262) while the lockout continues.
        assert_eq!(count_shots(def, &mut st, 193..262, |_| true), 0);
        assert_eq!((st.clip, st.reserve, st.reloading), (0, 90, true));
        assert_eq!(count_shots(def, &mut st, 262..350, |_| true), 0);
        assert_eq!((st.clip, st.reserve, st.reloading), (30, 60, true));
        // The lockout ends on tick 350 and the held trigger fires on the same tick.
        assert_eq!(count_shots(def, &mut st, 350..351, |_| true), 1);
        assert_eq!((st.clip, st.reserve, st.reloading), (29, 60, false));
    }

    #[test]
    fn manual_reload() {
        let def = ak();
        let p = CombatParams::default();
        let table = recoil_table(def);
        let mut st = WeaponState::new(def);
        let reload = |tick: i32| ShooterCtx { want_reload: true, ..ctx(tick, false) };
        // Full clip: nothing to reload.
        assert!(weapon_tick(def, &p, &table, &mut st, &reload(0)).is_none());
        assert!(!st.reloading);
        assert_eq!(count_shots(def, &mut st, 1..33, |_| true), 5); // due at ticks 1, 8, 14, 21, 27
        assert_eq!(st.clip, 25);
        // Reload wins over fire on the same tick, and locks firing.
        let both = ShooterCtx { want_reload: true, ..ctx(40, true) };
        assert!(weapon_tick(def, &p, &table, &mut st, &both).is_none());
        assert!(st.reloading);
        let end_tick = ((40.0 * DT + def.reload_time) * 64.0).ceil() as i32; // 198
        assert_eq!(end_tick, 198);
        assert_eq!(count_shots(def, &mut st, 41..110, |_| true), 0);
        assert_eq!((st.clip, st.reserve), (25, 90));
        assert_eq!(count_shots(def, &mut st, 110..end_tick, |_| true), 0);
        assert_eq!((st.clip, st.reserve, st.reloading), (30, 85, true));
        assert_eq!(count_shots(def, &mut st, end_tick..end_tick + 1, |_| false), 0);
        assert_eq!((st.clip, st.reserve, st.reloading), (30, 85, false));
        // Empty reserve: no reload, the partial clip stays.
        st.clip = 3;
        st.reserve = 0;
        assert!(weapon_tick(def, &p, &table, &mut st, &reload(end_tick + 1)).is_none());
        assert!(!st.reloading);
        // A reload tops up with what the reserve has.
        st.reserve = 4;
        weapon_tick(def, &p, &table, &mut st, &reload(end_tick + 2));
        assert!(st.reloading);
        count_shots(def, &mut st, end_tick + 3..end_tick + 3 + 160, |_| false);
        assert_eq!((st.clip, st.reserve, st.reloading), (7, 0, false));
    }

    #[test]
    fn semi_auto_needs_release() {
        let g = weapon_def(GLOCK).unwrap();
        let mut st = WeaponState::new(g);
        assert_eq!(count_shots(g, &mut st, 0..64, |_| true), 1);
        // Press on even ticks, release on odd ones: the 0.15 s cycle limits it to the
        // presses on ticks 0, 10, 20, 30, 40, 50, 60.
        let mut st = WeaponState::new(g);
        assert_eq!(count_shots(g, &mut st, 0..64, |t| t % 2 == 0), 7);
        // Semi-auto always kicks with table entry 63 (index -1 & 63).
        let p = CombatParams::default();
        let mut table = recoil_table(g);
        table.angle_deg = [90.0; RECOIL_TABLE_LEN];
        table.angle_deg[63] = 0.0;
        let mut st = WeaponState::new(g);
        assert!(weapon_tick(g, &p, &table, &mut st, &ctx(0, true)).is_some());
        assert!(close(st.punch_vel_pitch, -18.0, 1e-4) && st.punch_vel_yaw.abs() < 1e-4);
        assert_eq!(st.recoil_index, 1.0);
    }

    // --- 5. accuracy --------------------------------------------------------------------

    #[test]
    fn accuracy_baseline_and_recovery() {
        let def = ak();
        let p = CombatParams::default();
        let table = recoil_table(def);

        // Standing baseline, also from a zeroed penalty (instant rise).
        let mut st = WeaponState::new(def);
        st.accuracy_penalty = 0.0;
        weapon_tick(def, &p, &table, &mut st, &ctx(0, false));
        assert_eq!(st.accuracy_penalty, def.inacc_stand);
        assert_eq!(current_inaccuracy(def, &p, &st, &ctx(0, false)), def.inacc_stand);

        // Ducking: instant rise from zero, exponential fall from the standing value.
        let duck = |tick: i32| ShooterCtx { ducking: true, ..ctx(tick, false) };
        let mut st = WeaponState::new(def);
        st.accuracy_penalty = 0.0;
        weapon_tick(def, &p, &table, &mut st, &duck(0));
        assert_eq!(st.accuracy_penalty, def.inacc_crouch);
        let mut st = WeaponState::new(def);
        weapon_tick(def, &p, &table, &mut st, &duck(0));
        let want = def.inacc_crouch + (def.inacc_stand - def.inacc_crouch) * 10f32.powf(-DT / def.recovery_crouch);
        assert!(close(st.accuracy_penalty, want, 1e-8), "{} vs {want}", st.accuracy_penalty);
        assert!(st.accuracy_penalty > def.inacc_crouch && st.accuracy_penalty < def.inacc_stand);

        // One shot: the bullet uses the baseline, the penalty then exceeds it by inacc_fire
        // and the excess decays by a factor 10 per recovery time (0.368 s standing, recoil
        // index 1 is before the transition bullets).
        let mut st = WeaponState::new(def);
        let shot = weapon_tick(def, &p, &table, &mut st, &ctx(0, true)).expect("first shot");
        assert_eq!(shot.inaccuracy, def.inacc_stand);
        assert_eq!(shot.spread, def.spread);
        assert!(close(st.accuracy_penalty, def.inacc_stand + def.inacc_fire, 1e-9));
        for tick in 1..=24 {
            assert!(weapon_tick(def, &p, &table, &mut st, &ctx(tick, false)).is_none());
        }
        let excess = st.accuracy_penalty - def.inacc_stand;
        let want = def.inacc_fire * 10f32.powf(-(24.0 * DT) / def.recovery_stand);
        assert!((excess / want - 1.0).abs() < 1e-3, "excess {excess} vs {want}");
        assert!(excess < def.inacc_fire * 0.11 && excess > def.inacc_fire * 0.09); // 0.375 s ~ one recovery time

        // The second bullet of a spray sees the remaining fire penalty.
        let mut st = WeaponState::new(def);
        let mut shots = Vec::new();
        for tick in 0..8 {
            if let Some(s) = weapon_tick(def, &p, &table, &mut st, &ctx(tick, true)) {
                shots.push(s.inaccuracy);
            }
        }
        assert_eq!(shots.len(), 2);
        let want = def.inacc_stand + def.inacc_fire * 10f32.powf(-(7.0 * DT) / def.recovery_stand);
        assert!(close(shots[1], want, 1e-6), "{} vs {want}", shots[1]);

        // Airborne: target = stand + jump, recovery time = 4 x crouch.
        let air = |tick: i32| ShooterCtx { on_ground: false, vel_z: 100.0, ..ctx(tick, false) };
        let mut st = WeaponState::new(def);
        weapon_tick(def, &p, &table, &mut st, &air(0));
        let target = def.inacc_stand + def.inacc_jump;
        assert_eq!(st.accuracy_penalty, target);
        st.accuracy_penalty = 0.5;
        weapon_tick(def, &p, &table, &mut st, &air(1));
        let want = target + (0.5 - target) * 10f32.powf(-DT / (4.0 * def.recovery_crouch));
        assert!(close(st.accuracy_penalty, want, 1e-6), "{} vs {want}", st.accuracy_penalty);
        assert_eq!(recovery_time(def, &st, &air(1)), 4.0 * def.recovery_crouch);

        // Recovery-time transition: bullets 2..5, integer recoil index.
        let mut st = WeaponState::new(def);
        let (stand, duckc) = (ctx(0, false), duck(0));
        for (idx, f) in [(0.0f32, 0.0f32), (2.0, 0.0), (3.0, 1.0 / 3.0), (3.9, 1.0 / 3.0), (5.0, 1.0), (20.0, 1.0)] {
            st.recoil_index = idx;
            let want = def.recovery_stand + f * (def.recovery_stand_final - def.recovery_stand);
            assert!(close(recovery_time(def, &st, &stand), want, 1e-6), "index {idx}");
            let want = def.recovery_crouch + f * (def.recovery_crouch_final - def.recovery_crouch);
            assert!(close(recovery_time(def, &st, &duckc), want, 1e-6), "index {idx}");
        }
        // Unset final (-1): initial value.
        let knife = weapon_def(42).unwrap();
        assert_eq!(recovery_time(knife, &WeaponState::new(knife), &stand), 1.0);
    }

    #[test]
    fn movement_and_air_inaccuracy() {
        let def = ak();
        let p = CombatParams::default();
        let st = WeaponState::new(def); // penalty = inacc_stand
        let base = def.inacc_stand;
        let run = |frac: f32| ShooterCtx { speed_2d: frac * def.max_speed, ..ctx(0, false) };
        let walk = |frac: f32| ShooterCtx { walking: true, ..run(frac) };

        for frac in [0.0, 0.2, 0.33, 0.34] {
            assert_eq!(current_inaccuracy(def, &p, &st, &run(frac)), base, "frac {frac}");
            assert_eq!(current_inaccuracy(def, &p, &st, &walk(frac)), base, "frac {frac}");
        }
        for frac in [0.95, 1.0, 1.3] {
            assert!(close(current_inaccuracy(def, &p, &st, &run(frac)), base + def.inacc_move, 1e-7), "frac {frac}");
            assert!(close(current_inaccuracy(def, &p, &st, &walk(frac)), base + def.inacc_move, 1e-7), "frac {frac}");
        }
        // Inside the band at f = 0.5 and f = 0.1: running f^0.25, walking linear.
        for f in [0.5f32, 0.1] {
            let frac = 0.34 + f * (0.95 - 0.34);
            let got_run = current_inaccuracy(def, &p, &st, &run(frac)) - base;
            let got_walk = current_inaccuracy(def, &p, &st, &walk(frac)) - base;
            assert!(close(got_run, f.powf(0.25) * def.inacc_move, 2e-5), "run f {f}: {got_run}");
            assert!(close(got_walk, f * def.inacc_move, 2e-5), "walk f {f}: {got_walk}");
            assert!(got_run > 1.15 * got_walk);
        }

        // Air term. AK: initial 0.10094, apex 0.
        let air = |vz: f32| ShooterCtx { on_ground: false, vel_z: vz, ..ctx(0, false) };
        for vz in [p.jump_impulse, -p.jump_impulse] {
            assert!(close(current_inaccuracy(def, &p, &st, &air(vz)), base + def.inacc_jump_initial, 1e-6));
        }
        // vel_z = 0: apex - (initial - apex)/3 = negative -> 0.
        assert_eq!(current_inaccuracy(def, &p, &st, &air(0.0)), base);
        // Zero at sqrt|vz| = 0.25 r, i.e. |vz| = impulse / 16; half way in sqrt space at
        // sqrt|vz| = 0.625 r.
        assert!(close(current_inaccuracy(def, &p, &st, &air(p.jump_impulse * 0.625 * 0.625)), base + 0.5 * def.inacc_jump_initial, 1e-6));
        // Capped at 2 x initial for a fast fall.
        assert!(close(current_inaccuracy(def, &p, &st, &air(-3000.0)), base + 2.0 * def.inacc_jump_initial, 1e-7));
        // Non-zero apex: at vel_z = 0 the term is apex - (initial - apex)/3.
        let apex = WeaponDef { inacc_jump_initial: 0.1, inacc_jump_apex: 0.05, ..*def };
        assert!(close(current_inaccuracy(&apex, &p, &st, &air(0.0)), base + 0.05 - 0.05 / 3.0, 1e-6));
        assert!(close(current_inaccuracy(&apex, &p, &st, &air(p.jump_impulse)), base + 0.1, 1e-6));
        // weapon_air_spread_scale scales it; the move term adds in the air too.
        let half = CombatParams { air_spread_scale: 0.5, ..p };
        assert!(close(current_inaccuracy(def, &half, &st, &air(p.jump_impulse)), base + 0.5 * def.inacc_jump_initial, 1e-6));
        let air_run = ShooterCtx { speed_2d: def.max_speed, ..air(p.jump_impulse) };
        assert!(close(current_inaccuracy(def, &p, &st, &air_run), base + def.inacc_move + def.inacc_jump_initial, 1e-6));
        // Total is capped at 1 rad.
        let mut big = st;
        big.accuracy_penalty = 3.0;
        assert_eq!(current_inaccuracy(def, &p, &big, &run(0.0)), 1.0);
    }

    // --- 6. recoil index decay ----------------------------------------------------------

    #[test]
    fn recoil_index_decay_rule() {
        let def = ak();
        let p = CombatParams::default();
        let table = recoil_table(def);
        let mut st = WeaponState::new(def);
        st.recoil_index = 3.0;
        st.last_shot_time = 0.0;
        // No decay until now > 0 + 0.1 + 1/64 = 0.115625: ticks 1..=7 (7/64 = 0.109) hold.
        for tick in 1..=7 {
            weapon_tick(def, &p, &table, &mut st, &ctx(tick, false));
            assert_eq!(st.recoil_index, 3.0, "tick {tick}");
        }
        // From tick 8 on: x 0.01^(1/64) per tick.
        weapon_tick(def, &p, &table, &mut st, &ctx(8, false));
        assert!(close(st.recoil_index, 3.0 * 0.01f32.powf(1.0 / 64.0), 1e-5));
        for tick in 9..=8 + 31 {
            weapon_tick(def, &p, &table, &mut st, &ctx(tick, false));
        }
        // 32 decay ticks = half a second: x 0.1.
        assert!(close(st.recoil_index, 0.3, 1e-4), "{}", st.recoil_index);
        // 3 * 0.01^(k/64) < 0.1 first at k = 48: 47 ticks keep it, the 48th snaps to 0.
        for tick in 8 + 32..8 + 47 {
            weapon_tick(def, &p, &table, &mut st, &ctx(tick, false));
        }
        assert!(st.recoil_index > 0.1 && st.recoil_index < 0.11, "{}", st.recoil_index);
        weapon_tick(def, &p, &table, &mut st, &ctx(8 + 47, false));
        assert_eq!(st.recoil_index, 0.0);

        // During a held spray the index never decays (gaps are at most 7 ticks).
        let mut st = WeaponState::new(def);
        assert_eq!(count_shots(def, &mut st, 0..128, |_| true), 20);
        assert_eq!(st.recoil_index, 20.0);
        // A tap pattern slower than the delay loses index between shots.
        let mut st = WeaponState::new(def);
        assert_eq!(count_shots(def, &mut st, 0..64, |t| t % 16 == 0), 4);
        assert!(st.recoil_index > 1.0 && st.recoil_index < 3.0, "{}", st.recoil_index);
    }

    // --- 7. hitboxes --------------------------------------------------------------------

    fn centre(c: &Capsule) -> V3 {
        (c.a + c.b) * 0.5
    }

    /// Indices into the baked capsule lists (hitboxes.json order).
    const HEAD: usize = 0;
    const PELVIS: usize = 2;
    const SPINE_1: usize = 4;
    const SPINE_2: usize = 5;
    const ARM_UPPER_R: usize = 17;

    /// Ray from `from` towards `target`.
    fn aim(from: V3, target: V3) -> V3 {
        (target - from).normalized()
    }

    #[test]
    fn hitbox_layout() {
        let hb = default_hitboxes();
        assert_eq!(hb.stand.len(), 19);
        assert_eq!(hb.crouch.len(), 19);
        let mut per_group = [0; 9];
        for i in 0..NUM_HITBOXES {
            assert_eq!(hb.stand[i].hitgroup, hb.crouch[i].hitgroup);
            assert_eq!(hb.stand[i].radius, hb.crouch[i].radius);
            per_group[hb.stand[i].hitgroup as usize] += 1;
            // Everything fits the cull sphere of ray_vs_player and a 72-unit hull height.
            for c in [&hb.stand[i], &hb.crouch[i]] {
                for p in [c.a, c.b] {
                    assert!((p - v3(0.0, 0.0, BOUND_CENTRE_Z)).len() + c.radius < BOUND_RADIUS - 4.0);
                    assert!(p.z - c.radius > -2.0 && p.z + c.radius < 72.0);
                }
            }
        }
        // generic 0, head 1, chest 3, stomach 2, arms 3 + 3, legs 3 + 3, neck 1.
        assert_eq!(per_group, [0, 1, 3, 2, 3, 3, 3, 3, 1]);
        assert_eq!(hb.stand[HEAD].hitgroup, HITGROUP_HEAD);
        assert_eq!(hb.stand[PELVIS].hitgroup, HITGROUP_STOMACH);
        assert_eq!(hb.stand[SPINE_2].hitgroup, HITGROUP_CHEST);
        assert_eq!(hb.stand[ARM_UPPER_R].hitgroup, HITGROUP_RIGHT_ARM);
        // Crouch lowers the head by ~17 units; standing head top is ~71.3.
        let drop = centre(&hb.stand[HEAD]).z - centre(&hb.crouch[HEAD]).z;
        assert!((drop - 17.0).abs() < 1.0, "head drop {drop}");
        assert!(close(hb.stand[HEAD].b.z + hb.stand[HEAD].radius, 71.3, 0.1));
    }

    #[test]
    fn hitbox_rays() {
        let hb = default_hitboxes();
        let pos = v3(100.0, -50.0, 10.0);
        // 1000 units in front of a player facing +X, at eye height.
        let eye = pos + v3(1000.0, 0.0, 64.0);
        let at = |i: usize| pos + centre(&hb.stand[i]);
        let shoot = |target: V3, yaw: f32, duck: f32| ray_vs_player(eye, aim(eye, target), 8192.0, pos, yaw, duck, &hb);

        // Head.
        let (d, hg) = shoot(at(HEAD), 0.0, 0.0).expect("head ray");
        assert_eq!(hg, HITGROUP_HEAD);
        let surface = 1000.0 - centre(&hb.stand[HEAD]).x - hb.stand[HEAD].radius;
        assert!((d - surface).abs() < 0.5, "distance {d} vs {surface}");
        // Pelvis -> stomach, spine_1 -> chest.
        assert_eq!(shoot(at(PELVIS), 0.0, 0.0).map(|h| h.1), Some(HITGROUP_STOMACH));
        assert_eq!(shoot(at(SPINE_1), 0.0, 0.0).map(|h| h.1), Some(HITGROUP_CHEST));
        // From the front the rifle-holding left arm covers the upper chest (spine_2).
        assert_eq!(shoot(at(SPINE_2), 0.0, 0.0).map(|h| h.1), Some(HITGROUP_LEFT_ARM));
        // 30 units to either side of the head: not a head hit.
        for side in [-30.0, 30.0] {
            let r = shoot(at(HEAD) + v3(0.0, side, 0.0), 0.0, 0.0);
            assert!(r.map_or(true, |h| h.1 != HITGROUP_HEAD), "side {side}: {r:?}");
        }
        assert_eq!(shoot(at(HEAD) + v3(0.0, 0.0, 30.0), 0.0, 0.0), None);
        // max_dist cuts the hit off.
        assert_eq!(ray_vs_player(eye, aim(eye, at(HEAD)), 900.0, pos, 0.0, 0.0, &hb), None);
        // Pointing away misses.
        assert_eq!(ray_vs_player(eye, aim(eye, at(HEAD)) * -1.0, 8192.0, pos, 0.0, 0.0, &hb), None);

        // Crouched: the standing head point is empty air, the crouch head centre is head.
        assert_eq!(shoot(at(HEAD), 0.0, 1.0), None);
        assert_eq!(shoot(pos + centre(&hb.crouch[HEAD]), 0.0, 1.0).map(|h| h.1), Some(HITGROUP_HEAD));
        // Half ducked: the blend of the two head centres.
        let mid = pos + (centre(&hb.stand[HEAD]) + centre(&hb.crouch[HEAD])) * 0.5;
        assert_eq!(shoot(mid, 0.0, 0.5).map(|h| h.1), Some(HITGROUP_HEAD));

        // Yaw: local point p of a player facing `yaw` is at pos + Rz(yaw) p.
        let world = |i: usize, yaw: f32| {
            let c = centre(&hb.stand[i]);
            let (s, co) = yaw.to_radians().sin_cos();
            pos + v3(c.x * co - c.y * s, c.x * s + c.y * co, c.z)
        };
        let mut yaw_cases = 0;
        for yaw in [90.0f32, 180.0, 270.0, 45.0] {
            // The head centre moves with the yaw and stays a head hit from every side.
            assert_eq!(shoot(world(HEAD, yaw), yaw, 0.0).map(|h| h.1), Some(HITGROUP_HEAD), "yaw {yaw}");
            // Aiming where the head was at yaw 0 is not this pose's head centre any more.
            assert!((world(HEAD, yaw) - at(HEAD)).len() > 4.0);
            yaw_cases += 1;
        }
        assert_eq!(yaw_cases, 4);
        // From behind (player faces away, yaw 180) the upper chest is exposed: chest.
        assert_eq!(shoot(world(SPINE_2, 180.0), 180.0, 0.0).map(|h| h.1), Some(HITGROUP_CHEST));
        // From the player's right side (yaw 90 turns its right side to +X): right arm.
        assert_eq!(shoot(world(ARM_UPPER_R, 90.0), 90.0, 0.0).map(|h| h.1), Some(HITGROUP_RIGHT_ARM));
        // From its left side the same arm is hidden behind the torso.
        let r = shoot(world(ARM_UPPER_R, 270.0), 270.0, 0.0);
        assert!(r.is_some() && r.unwrap().1 != HITGROUP_RIGHT_ARM, "{r:?}");
    }

    /// Independent reference: f64 sphere tracing of the union-of-capsules distance field
    /// (no quadratic solving, own pose transform). Returns the hit (distance, hitgroup,
    /// ambiguous) and the smallest clearance seen along the ray.
    fn reference_ray(o: [f64; 3], d: [f64; 3], pos: [f64; 3], yaw_deg: f64, duck: f64, hb: &Hitboxes) -> (Option<(f64, u8, bool)>, f64) {
        let (s, c) = yaw_deg.to_radians().sin_cos();
        let pose = |st: V3, cr: V3| {
            let l = [
                st.x as f64 + (cr.x as f64 - st.x as f64) * duck,
                st.y as f64 + (cr.y as f64 - st.y as f64) * duck,
                st.z as f64 + (cr.z as f64 - st.z as f64) * duck,
            ];
            [pos[0] + l[0] * c - l[1] * s, pos[1] + l[0] * s + l[1] * c, pos[2] + l[2]]
        };
        let caps: Vec<([f64; 3], [f64; 3], f64, u8)> = (0..NUM_HITBOXES)
            .map(|i| (pose(hb.stand[i].a, hb.crouch[i].a), pose(hb.stand[i].b, hb.crouch[i].b), hb.stand[i].radius as f64, hb.stand[i].hitgroup))
            .collect();
        let sd = |p: [f64; 3], cap: &([f64; 3], [f64; 3], f64, u8)| {
            let (a, b) = (cap.0, cap.1);
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
            let h = ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2])).clamp(0.0, 1.0);
            let q = [ap[0] - ab[0] * h, ap[1] - ab[1] * h, ap[2] - ab[2] * h];
            (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt() - cap.2
        };
        let mut t = 0.0;
        let mut min_clear = f64::INFINITY;
        for _ in 0..20000 {
            let p = [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
            let mut ds: Vec<(f64, u8)> = caps.iter().map(|cap| (sd(p, cap), cap.3)).collect();
            ds.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
            let (best, group) = ds[0];
            min_clear = min_clear.min(best);
            if best < 1e-6 {
                // Ambiguous when a capsule of another hitgroup is about as close.
                let ambiguous = ds.iter().any(|x| x.1 != group && x.0 < 0.05);
                return (Some((t, group, ambiguous)), min_clear);
            }
            t += best;
            if t > 1000.0 {
                break;
            }
        }
        (None, min_clear)
    }

    #[test]
    fn hitbox_random_rays_match_reference() {
        let hb = default_hitboxes();
        let mut s = rng::Stream::new(77, 0, 3);
        let (mut hits, mut misses, mut skipped, mut ambiguous) = (0, 0, 0, 0);
        let mut per_group = [0u32; 9];
        const N: usize = 10_000;
        for _ in 0..N {
            let pos = v3(s.next_f32() * 2000.0 - 1000.0, s.next_f32() * 2000.0 - 1000.0, s.next_f32() * 200.0);
            let yaw = s.next_f32() * 360.0 - 180.0;
            // A third standing, a third crouched, a third in between.
            let duck = match (s.next_f32() * 3.0) as i32 {
                0 => 0.0,
                1 => 1.0,
                _ => s.next_f32(),
            };
            // Origin on a 300-unit sphere around the hull middle, target a point of the
            // 32 x 32 x 72 hull (widened a little so the arms and feet get rays too).
            let z = s.next_f32() * 2.0 - 1.0;
            let phi = s.next_f32() * std::f32::consts::TAU;
            let r = (1.0 - z * z).sqrt();
            let origin = pos + v3(0.0, 0.0, 36.0) + v3(r * phi.cos(), r * phi.sin(), z) * 300.0;
            let target = pos + v3(s.next_f32() * 56.0 - 28.0, s.next_f32() * 56.0 - 28.0, s.next_f32() * 76.0 - 2.0);
            let dir = aim(origin, target);

            let got = ray_vs_player(origin, dir, 8192.0, pos, yaw, duck, &hb);
            let o64 = [origin.x as f64, origin.y as f64, origin.z as f64];
            let d64 = [dir.x as f64, dir.y as f64, dir.z as f64];
            let p64 = [pos.x as f64, pos.y as f64, pos.z as f64];
            let (want, clear) = reference_ray(o64, d64, p64, yaw as f64, duck as f64, &hb);
            // Grazing rays (within 0.02 units of a surface without a clear hit, or a hit
            // that barely dips in) can legitimately differ between f32 and f64.
            match (got, want) {
                (None, None) if clear > 0.02 => misses += 1,
                (Some((t, hg)), Some((tw, hgw, amb))) => {
                    if amb {
                        ambiguous += 1;
                        continue;
                    }
                    assert!((t as f64 - tw).abs() < 0.05, "distance {t} vs {tw}");
                    assert_eq!(hg, hgw, "hitgroup at t {t}");
                    hits += 1;
                    per_group[hg as usize] += 1;
                }
                (None, None) => skipped += 1,
                (g, w) => {
                    // One side hit, the other missed: only acceptable when grazing.
                    assert!(clear.abs() < 0.02, "disagreement {g:?} vs {w:?}, clearance {clear}");
                    skipped += 1;
                }
            }
        }
        println!("random rays: hits {hits} misses {misses} grazing-skipped {skipped} ambiguous {ambiguous} per hitgroup {per_group:?}");
        assert_eq!(hits + misses + skipped + ambiguous, N);
        assert!(hits > 2500 && misses > 2500, "hits {hits} misses {misses}");
        assert!(skipped + ambiguous < N / 20, "skipped {skipped} ambiguous {ambiguous}");
        assert_eq!(per_group[0], 0);
        for hg in 1..=8 {
            assert!(per_group[hg] >= 10, "hitgroup {hg}: {} hits ({per_group:?})", per_group[hg]);
        }
    }

    // --- 8. tagging ---------------------------------------------------------------------

    #[test]
    fn tagging_worked_examples() {
        let p = CombatParams::default();
        // AK (L 0.4, S 0.55) hits a victim holding an M4A4 (max speed 225).
        let (mut stack, mut vm) = (1.0f32, 1.0f32);
        let stamina = apply_tag(ak(), &p, 225.0, 1.0, &mut stack, &mut vm);
        // stack = min(1, 0.4 - 0 * 0.55) = 0.4 ; tag = 0.4
        // a = 145/170 = 0.852941 ; b = 105/130 = 0.807692
        // t = (0.8 * 0.807692 + 0.08) * 0.4 = 0.290462
        // lo = max(0.2, (1.2 * 0.852941 - 0.08) * 0.25) = 0.235882 ; lo < t
        // res = min(t, max(0.4, 0.65)) = 0.290462
        assert!(close(stack, 0.4, 1e-6));
        assert!(close(vm, 0.290462, 1e-5), "{vm}");
        assert!(close(stamina, (1.0 - 0.290462) * 8.0, 1e-4));
        // Second consecutive hit: stack = min(0.4, 0.4 - 0.6 * 0.55) = 0.07 ; tag = 0.07
        // t = 0.726154 * 0.07 = 0.050831 < lo, so res = lo = 0.235882.
        let stamina = apply_tag(ak(), &p, 225.0, 1.0, &mut stack, &mut vm);
        assert!(close(stack, 0.07, 1e-6));
        assert!(close(vm, 0.235882, 1e-5), "{vm}");
        assert!(close(stamina, (1.0 - 0.235882) * 8.0, 1e-4));
        // A weaker result never raises the modifier.
        let mut fresh_stack = 1.0;
        apply_tag(ak(), &p, 225.0, 1.0, &mut fresh_stack, &mut vm);
        assert!(close(vm, 0.235882, 1e-5));

        // Knife victim (max 250): a = 1, b = 1 -> t = 0.88 * 0.4 = 0.352 ; lo = 0.28.
        let (mut stack, mut vm) = (1.0f32, 1.0f32);
        apply_tag(ak(), &p, 250.0, 1.0, &mut stack, &mut vm);
        assert!(close(vm, 0.352, 1e-5), "{vm}");
        // No weapon behaves like a = b = 1.
        let (mut stack, mut vm2) = (1.0f32, 1.0f32);
        apply_tag(ak(), &p, 0.0, 1.0, &mut stack, &mut vm2);
        assert_eq!(vm, vm2);
        // Friendly-fire ratio scales the slow: 1 + (0.352 - 1) * 0.25 = 0.838.
        let (mut stack, mut vm) = (1.0f32, 1.0f32);
        apply_tag(ak(), &p, 250.0, 0.25, &mut stack, &mut vm);
        assert!(close(vm, 0.838, 1e-5), "{vm}");
        // mp_tagging_scale 0: t = 0, res = lo = 0.28 (the floor still applies, as decoded).
        let off = CombatParams { tagging_scale: 0.0, ..p };
        let (mut stack, mut vm) = (1.0f32, 1.0f32);
        apply_tag(ak(), &off, 250.0, 1.0, &mut stack, &mut vm);
        assert!(close(vm, 0.28, 1e-5), "{vm}");

        // Flinch recovery: 0.35/s toward 1.
        let mut f = 0.07f32;
        for _ in 0..64 {
            f = recover_flinch(&p, f, DT);
        }
        assert!(close(f, 0.42, 1e-5), "{f}");
        for _ in 0..128 {
            f = recover_flinch(&p, f, DT);
        }
        assert_eq!(f, 1.0);
    }

    // --- 9. statistical -----------------------------------------------------------------

    #[test]
    fn first_shot_hit_rates() {
        let def = ak();
        let p = CombatParams::default();
        let hb = default_hitboxes();
        let table = recoil_table(def);
        let eye = v3(1000.0, 0.0, 64.0);
        let target = centre(&hb.stand[SPINE_2]);
        let to = aim(eye, target);
        let (pitch, yaw) = (-to.z.asin().to_degrees(), to.y.atan2(to.x).to_degrees());
        // No inaccuracy: the aim ray itself hits the player.
        let centre_dir = shot_direction(&p, pitch, yaw, 0.0, 0.0, 0.0, 0.0, [0.0; 4]);
        assert!((centre_dir - to).len() < 1e-5);
        assert!(ray_vs_player(eye, centre_dir, def.range, V3::ZERO, 0.0, 0.0, &hb).is_some());

        const TRIALS: u64 = 4000;
        let rate = |speed: f32, stream: u64| {
            let mut hits = 0;
            for i in 0..TRIALS {
                let mut st = WeaponState::new(def);
                let c = ShooterCtx { speed_2d: speed, ..ctx(0, true) };
                let shot = weapon_tick(def, &p, &table, &mut st, &c).expect("first shot");
                let u = [0, 1, 2, 3].map(|k| rng::uniform(2024, i, stream, k));
                let dir = shot_direction(&p, pitch, yaw, shot.punch_pitch, shot.punch_yaw, shot.inaccuracy, shot.spread, u);
                assert!((dir.len() - 1.0).abs() < 1e-5);
                if ray_vs_player(eye, dir, def.range, V3::ZERO, 0.0, 0.0, &hb).is_some() {
                    hits += 1;
                }
            }
            hits as f32 / TRIALS as f32
        };
        let still = rate(0.0, 1);
        let running = rate(215.0, 2);
        println!("AK first-shot hit rate at 1000 units: standing {still}, running {running} ({TRIALS} trials each)");
        assert!(still >= 0.9, "standing hit rate {still}");
        assert!(running < 0.4, "running hit rate {running}");
        assert!(running > 0.0, "running never hit: the test would not see a broken spread");
    }

    #[test]
    fn shot_direction_offsets() {
        let p = CombatParams::default();
        // Looking along +X: right = -Y, up = +Z. u[1] = 0 puts the inaccuracy sample on
        // +right, u[1] = 0.25 on +up; radius is linear in u[0].
        let d = shot_direction(&p, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, [0.5, 0.0, 0.0, 0.0]);
        assert!(close(d.y / d.x, -0.05, 1e-6) && d.z.abs() < 1e-6);
        let d = shot_direction(&p, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, [1.0, 0.25, 0.0, 0.0]);
        assert!(close(d.z / d.x, 0.1, 1e-6) && d.y.abs() < 1e-6);
        // The spread sample adds independently.
        let d = shot_direction(&p, 0.0, 0.0, 0.0, 0.0, 0.1, 0.02, [1.0, 0.25, 1.0, 0.0]);
        assert!(close(d.z / d.x, 0.1, 1e-6) && close(d.y / d.x, -0.02, 1e-6));
        // Punch is added to the view at recoil_scale (1.0): -2 deg pitch looks up.
        let d = shot_direction(&p, 0.0, 0.0, -2.0, 1.0, 0.0, 0.0, [0.0; 4]);
        assert!(close(d.z, 2f32.to_radians().sin(), 1e-6) && close(d.y.atan2(d.x).to_degrees(), 1.0, 1e-4));
        let double = CombatParams { recoil_scale: 2.0, ..p };
        let d = shot_direction(&double, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, [0.0; 4]);
        assert!(close(d.z, 4f32.to_radians().sin(), 1e-6));
    }
}
