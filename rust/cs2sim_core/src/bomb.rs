//! Bomb rules (opt-in with `SimParams::bomb`; off, rounds are elimination only as before).
//!
//! One bomb per round, carried from the start by the scenario's carrier slot (a T). Holding
//! `use` (E) on the ground pins a player: the carrier inside a plant zone plants after
//! `plant_time`, a CT within reach of the planted bomb defuses after `defuse_time` (with a kit
//! `defuse_time_kit`). Releasing `use`, leaving reach or dying resets the progress. A pinned
//! player does not move or fire. The carrier's death drops the bomb where it died; a living T
//! within `pickup_range` picks it up. The planted bomb explodes `bomb_timer` seconds later.
//!
//! In the game the carrier plants by switching to the C4 and holding fire; the action space
//! has no weapon-slot keys, so the sim takes `use` for both, and the live bridge has to turn
//! a planting `use` into slot 5 + fire.
//!
//! Round end with the bomb: T win by eliminating every CT or by the explosion; CT win by
//! eliminating every T before the plant, by the defuse, or when the round time (the
//! scenario's step limit) runs out with no plant. After the plant the round time no longer
//! applies and eliminating the Ts is not enough: the CTs still have to defuse.

use crate::math::{v3, V3};

pub const SITE_NONE: u8 = 0;
pub const SITE_A: u8 = 1;
pub const SITE_B: u8 = 2;

/// Dust2 plant zones, feet positions: (site, min, max). Fitted by `scripts/fit_bomb_sites.py`
/// from the 436 plants in the 40 human matches (extent + 32 u horizontally, -32 / +64 u
/// vertically). They under-cover the game's trigger zones where no human planted.
const ZONES: [(u8, [f32; 3], [f32; 3]); 2] = [
    (SITE_A, [938.0, 2316.0, 64.0], [1268.0, 2659.0, 236.0]),
    (SITE_B, [-1771.0, 2456.0, -32.0], [-1332.0, 2834.0, 130.0]),
];

/// The site whose plant zone contains feet position `p`, or `SITE_NONE`.
pub fn site_at(p: V3) -> u8 {
    for (site, lo, hi) in ZONES {
        if p.x >= lo[0] && p.x <= hi[0] && p.y >= lo[1] && p.y <= hi[1] && p.z >= lo[2] && p.z <= hi[2] {
            return site;
        }
    }
    SITE_NONE
}

/// Centre of a site's plant zone (feet height at the zone's floor + 32 u).
pub fn site_centre(site: u8) -> Option<V3> {
    ZONES
        .iter()
        .find(|z| z.0 == site)
        .map(|(_, lo, hi)| v3(0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2] + 32.0))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bomb {
    /// No bomb this round (bomb rules off, or the scenario has no T).
    Absent,
    Carried(usize),
    Dropped(V3),
    Planted { pos: V3, site: u8, at: f32 },
    Defused,
    Exploded,
}

impl Bomb {
    /// Code for the `globals` buffer: 0 absent, 1 carried, 2 dropped, 3 planted, 4 defused, 5 exploded.
    pub fn code(self) -> f32 {
        match self {
            Bomb::Absent => 0.0,
            Bomb::Carried(_) => 1.0,
            Bomb::Dropped(_) => 2.0,
            Bomb::Planted { .. } => 3.0,
            Bomb::Defused => 4.0,
            Bomb::Exploded => 5.0,
        }
    }

    pub fn is_planted(self) -> bool {
        matches!(self, Bomb::Planted { .. })
    }
}

/// Is a CT at feet position `p` within reach of the bomb planted at `bomb`?
pub fn in_defuse_reach(p: V3, bomb: V3, range: f32) -> bool {
    v3(p.x - bomb.x, p.y - bomb.y, 0.0).len2d() <= range && (p.z - bomb.z).abs() <= 72.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zones_contain_the_map_points_and_the_fitted_medians() {
        assert_eq!(site_at(v3(1112.0, 2480.0, 97.0)), SITE_A);
        assert_eq!(site_at(v3(1090.0, 2510.0, 97.0)), SITE_A);
        assert_eq!(site_at(v3(-1536.0, 2680.0, 1.0)), SITE_B);
        assert_eq!(site_at(v3(-1579.0, 2550.0, 5.0)), SITE_B);
        assert_eq!(site_at(v3(-360.0, 1320.0, -116.0)), SITE_NONE); // mid
        assert_eq!(site_at(v3(1112.0, 2480.0, 400.0)), SITE_NONE); // above A
    }
}
