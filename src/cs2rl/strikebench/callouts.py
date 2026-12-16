"""Dust II coordinate-to-callout map with navmesh-verified anchor coordinates.

Every anchor coordinate below is snapped to the Dust II walk graph (`cs2rl.sim.nav.Navigator`)
so that any pair of callouts has a valid on-foot walking route in both directions, and the
`a_site` / `b_site` anchors sit inside the Rust simulator's bomb plant zones
(`rust/cs2sim_core/src/bomb.rs`).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from cs2rl.sim.nav import Navigator, Point


@dataclass(frozen=True)
class CalloutZone:
    """One named tactical zone on de_dust2."""

    name: str
    display_name: str
    anchor: Point
    aliases: tuple[str, ...] = ()
    is_bomb_site: str | None = None  # "A", "B", or None
    neighbors: tuple[str, ...] = ()


# 24 standard Dust II zones with anchors verified on the collision navmesh.
DUST2_CALLOUTS: tuple[CalloutZone, ...] = (
    CalloutZone(
        "t_spawn",
        "T Spawn",
        (-816.0, -752.0, 120.2),
        aliases=("tspawn", "t base", "t"),
        neighbors=("outside_long", "top_mid", "outside_tunnels"),
    ),
    CalloutZone(
        "outside_long",
        "Outside Long",
        (624.0, -208.0, -1.9),
        aliases=("t side long", "before long doors", "bedroom"),
        neighbors=("t_spawn", "long_doors", "top_mid"),
    ),
    CalloutZone(
        "long_doors",
        "Long Doors",
        (1136.0, 560.0, 6.7),
        aliases=("a long doors", "long house", "doors"),
        neighbors=("outside_long", "pit", "a_long"),
    ),
    CalloutZone(
        "pit",
        "Pit",
        (1456.0, 560.0, -81.9),
        aliases=("a pit", "long pit"),
        neighbors=("long_doors", "a_long"),
    ),
    CalloutZone(
        "a_long",
        "A Long",
        (1392.0, 1520.0, -6.8),
        aliases=("long", "long a", "car", "a car"),
        neighbors=("long_doors", "pit", "a_ramp"),
    ),
    CalloutZone(
        "a_ramp",
        "A Ramp",
        (1328.0, 2160.0, 0.5),
        aliases=("ramp", "a cross", "long cross", "ct ramp"),
        neighbors=("a_long", "a_site", "ct_spawn"),
    ),
    CalloutZone(
        "a_site",
        "A Site",
        (1104.0, 2480.0, 95.5),
        aliases=("a", "bombsite a", "site a", "default a"),
        is_bomb_site="A",
        neighbors=("a_ramp", "a_plat", "a_short"),
    ),
    CalloutZone(
        "a_plat",
        "A Plat",
        (1168.0, 2896.0, 127.9),
        aliases=("goose", "a goose", "a back", "a platform"),
        neighbors=("a_site", "a_ramp"),
    ),
    CalloutZone(
        "a_short",
        "A Short",
        (464.0, 2096.0, 96.0),
        aliases=("short", "short a", "a cat", "a short boost"),
        neighbors=("a_site", "cat_stairs", "ct_spawn"),
    ),
    CalloutZone(
        "cat_stairs",
        "Cat Stairs",
        (336.0, 1648.0, 24.7),
        aliases=("short stairs", "catwalk stairs", "stairs"),
        neighbors=("a_short", "catwalk"),
    ),
    CalloutZone(
        "catwalk",
        "Catwalk",
        (-176.0, 1456.0, 0.0),
        aliases=("cat", "mid cat", "short mid"),
        neighbors=("cat_stairs", "xbox", "top_mid"),
    ),
    CalloutZone(
        "top_mid",
        "Top Mid",
        (-464.0, 208.0, -1.9),
        aliases=("suicide", "t mid", "upper mid", "mid"),
        neighbors=("t_spawn", "outside_long", "xbox", "catwalk", "outside_tunnels"),
    ),
    CalloutZone(
        "xbox",
        "Xbox",
        (-368.0, 1328.0, -124.5),
        aliases=("mid xbox", "lower mid", "mid"),
        neighbors=("top_mid", "catwalk", "mid_doors", "lower_tunnels"),
    ),
    CalloutZone(
        "mid_doors",
        "Mid Doors",
        (-432.0, 1968.0, -126.0),
        aliases=("double doors", "mid dd", "ct mid doors"),
        neighbors=("xbox", "ct_mid", "b_doors"),
    ),
    CalloutZone(
        "ct_mid",
        "CT Mid",
        (112.0, 2160.0, -124.2),
        aliases=("ct mid cross", "mid to ct"),
        neighbors=("mid_doors", "ct_spawn", "b_doors"),
    ),
    CalloutZone(
        "ct_spawn",
        "CT Spawn",
        (368.0, 2096.0, -125.2),
        aliases=("ctspawn", "ct base", "ct"),
        neighbors=("ct_mid", "a_ramp", "a_short"),
    ),
    CalloutZone(
        "outside_tunnels",
        "Outside Tunnels",
        (-1584.0, 304.0, 1.8),
        aliases=("t side b", "t tunnels", "outside b"),
        neighbors=("t_spawn", "top_mid", "upper_tunnels"),
    ),
    CalloutZone(
        "upper_tunnels",
        "Upper Tunnels",
        (-1808.0, 1360.0, 40.1),
        aliases=("upper b", "upper tuns", "b tunnels", "tunnels", "tuns"),
        neighbors=("outside_tunnels", "lower_tunnels", "b_tunnels_exit"),
    ),
    CalloutZone(
        "lower_tunnels",
        "Lower Tunnels",
        (-944.0, 1360.0, -110.7),
        aliases=("lower b", "lower tuns", "lower"),
        neighbors=("upper_tunnels", "xbox"),
    ),
    CalloutZone(
        "b_tunnels_exit",
        "B Tunnels Exit",
        (-1712.0, 1968.0, -4.5),
        aliases=("b tunnel", "b entrance", "upper b exit"),
        neighbors=("upper_tunnels", "b_site", "b_window"),
    ),
    CalloutZone(
        "b_site",
        "B Site",
        (-1552.0, 2672.0, 5.8),
        aliases=("b", "bombsite b", "site b", "default b"),
        is_bomb_site="B",
        neighbors=("b_tunnels_exit", "b_back", "b_doors", "b_window"),
    ),
    CalloutZone(
        "b_back",
        "B Back Site",
        (-1968.0, 2928.0, 31.3),
        aliases=("back site", "b plat", "big box", "b car", "b closet"),
        neighbors=("b_site", "b_tunnels_exit"),
    ),
    CalloutZone(
        "b_doors",
        "B Doors",
        (-1040.0, 2384.0, -11.5),
        aliases=("b double doors", "outside b doors"),
        neighbors=("b_site", "b_window", "mid_doors", "ct_mid"),
    ),
    CalloutZone(
        "b_window",
        "B Window",
        (-1264.0, 2288.0, 6.4),
        aliases=("window", "hole", "b hole"),
        neighbors=("b_site", "b_doors", "b_tunnels_exit"),
    ),
)

CALLOUT_BY_NAME: dict[str, CalloutZone] = {z.name: z for z in DUST2_CALLOUTS}
CALLOUT_NAMES: tuple[str, ...] = tuple(z.name for z in DUST2_CALLOUTS)


def _normalize(text: str) -> str:
    return re.sub(r"[\s\-_/]+", " ", text.strip().lower()).strip()


_ALIAS_MAP: dict[str, CalloutZone] = {}
for _zone in DUST2_CALLOUTS:
    _ALIAS_MAP[_normalize(_zone.name)] = _zone
    _ALIAS_MAP[_normalize(_zone.display_name)] = _zone
    for _alias in _zone.aliases:
        _ALIAS_MAP.setdefault(_normalize(_alias), _zone)


def resolve_callout(name: str) -> CalloutZone:
    """Resolve a canonical callout name, display name, or common alias to its `CalloutZone`."""
    if not name or not isinstance(name, str):
        raise ValueError(f"Invalid callout name: {name!r}")
    norm = _normalize(name)
    if norm in _ALIAS_MAP:
        return _ALIAS_MAP[norm]
    slug = norm.replace(" ", "_")
    if slug in CALLOUT_BY_NAME:
        return CALLOUT_BY_NAME[slug]
    raise ValueError(f"Unknown Dust II callout: {name!r}. Valid callouts: {', '.join(CALLOUT_NAMES)}")


def try_resolve_callout(name: str | None) -> CalloutZone | None:
    """Resolve a callout name or return None if unrecognized."""
    if not name:
        return None
    try:
        return resolve_callout(name)
    except ValueError:
        return None


def callout_anchor(name: str) -> Point:
    """Return the verified `(x, y, z)` feet anchor for a Dust II callout."""
    return resolve_callout(name).anchor


def site_callout(site: str) -> CalloutZone:
    """Return the `CalloutZone` for bomb site `'A'` or `'B'`."""
    s = site.strip().upper()
    if s in ("A", "A_SITE", "SITE_A"):
        return CALLOUT_BY_NAME["a_site"]
    if s in ("B", "B_SITE", "SITE_B"):
        return CALLOUT_BY_NAME["b_site"]
    raise ValueError(f"Unknown bomb site: {site!r} (expected 'A' or 'B')")


def position_to_callout(pos: Point, *, z_weight: float = 3.0) -> str:
    """Map a 3D world feet coordinate `(x, y, z)` to its nearest Dust II callout slug.

    `z_weight` weights vertical separation more heavily than horizontal distance so stacked
    areas (e.g., `a_short` at z=96 vs `ct_spawn` at z=-125 right underneath) map cleanly.
    """
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    best_name = DUST2_CALLOUTS[0].name
    best_d2 = float("inf")
    for z in DUST2_CALLOUTS:
        ax, ay, az = z.anchor
        dx, dy, dz = px - ax, py - ay, (pz - az) * z_weight
        d2 = dx * dx + dy * dy + dz * dz
        if d2 < best_d2:
            best_d2 = d2
            best_name = z.name
    return best_name


def distance_3d(a: Point, b: Point) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def distance_2d(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def verify_callouts_on_navmesh(nav: Navigator) -> dict[str, bool]:
    """Verify every callout anchor is on the navmesh and mutually reachable from `a_site`."""
    ref = nav.nearest(CALLOUT_BY_NAME["a_site"].anchor)
    results: dict[str, bool] = {}
    for zone in DUST2_CALLOUTS:
        snapped = nav.nearest(zone.anchor)
        if snapped is None or ref is None:
            results[zone.name] = False
            continue
        if zone.name == "a_site":
            results[zone.name] = True
        else:
            results[zone.name] = (
                nav.route(ref, snapped) is not None and nav.route(snapped, ref) is not None
            )
    return results


def callout_reference_text() -> str:
    """Compact reference list of Dust II callouts for LLM system prompts."""
    lines = ["Dust II Callouts (canonical slug: connected zones):"]
    for z in DUST2_CALLOUTS:
        tag = f" [BOMB SITE {z.is_bomb_site}]" if z.is_bomb_site else ""
        nbrs = ", ".join(z.neighbors)
        lines.append(f"- {z.name}{tag}: connects to {nbrs}")
    return "\n".join(lines)
