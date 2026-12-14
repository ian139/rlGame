"""Batched fast simulator env with the live env's action space, scenarios and reward terms.

`FastSimVecEnv` steps thousands of Dust2 duel/skirmish episodes in the Rust core
(`cs2rl_sim_core`, built from `rust/cs2sim_core` with `maturin develop --release`). All
state lives in contiguous NumPy buffers that the core overwrites in place each step; wrap
them with `torch.from_numpy` for zero-copy tensors.

Slot convention: slot = index of the spawn in the scenario, so slot 0 is the ego (the live
plugin gives the ego its team's first spawn). Other slots are scripted bots unless marked
controlled (self-play).

Two observation modes, kept separate by name:
- `"privileged"`: true state of every player, for a teacher.
- `"legal"`: what a human could know: enemies only while spotted by the team (else the
  position frozen at the last spot and its age), never enemy health, plus quantised sound.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cs2rl.data.parquet_trajectory import RewardConfig
from cs2rl.data.schema import NUM_BUTTONS
from cs2rl.live.protocol import LivePlayerState, LiveServerSnapshot
from cs2rl.live.scenarios import CombatScenario, resolve_scenarios
from cs2rl.models.action_space import ActionSpace
from cs2rl.sim.assets import CollisionMesh, load_collision_mesh

try:
    import cs2rl_sim_core as _core
except ImportError as exc:  # pragma: no cover - build instruction only
    raise ImportError(
        "cs2rl_sim_core is not built; run `maturin develop --release` in rust/cs2sim_core"
    ) from exc

OBS_MODES = ("privileged", "legal")
WEAPON_ITEM_IDS: dict[str, int] = {
    "weapon_ak47": 7,
    "weapon_m4a1": 16,  # M4A4 in CS2 item naming
    "weapon_m4a1_silencer": 60,
    "weapon_glock": 4,
    "weapon_usp_silencer": 61,
}
TEAM_NUM = {"T": 2, "CT": 3}
TEAM_NAME = {2: "T", 3: "CT"}
EVENT_NAMES = {1: "player_hurt", 2: "player_death", 3: "round_end", 4: "bomb_planted", 5: "bomb_defused", 6: "bomb_exploded"}

# Column indices of the `players` buffer (mirrors rust/cs2sim_core/src/env.rs PF_*).
PF = {
    "active": 0, "team": 1, "alive": 2, "health": 3, "armor": 4, "helmet": 5,
    "pos": 6, "vel": 9, "pitch": 12, "yaw": 13, "grounded": 14, "duck": 15, "weapon": 16,
    "clip": 17, "reserve": 18, "reloading": 19, "spotted_mask": 20, "punch_pitch": 21,
    "punch_yaw": 22, "inaccuracy": 23, "vel_modifier": 24, "kills": 25, "is_bot": 26,
    "los_mask": 27, "shots_fired": 28, "flinch": 29, "bomb_progress": 31,
}  # fmt: skip
GF = {
    "scenario": 0, "step": 1, "tick": 2, "round_over": 3, "winner": 4, "ego_team": 5,
    "max_steps": 6, "num_players": 7, "episode": 8, "time": 9, "events_dropped": 10,
    "bomb_state": 11, "bomb_carrier": 12, "bomb_pos": 13, "bomb_site": 16, "bomb_time": 17,
}  # fmt: skip
# `GF["bomb_state"]` codes (rust/cs2sim_core/src/bomb.rs `Bomb::code`).
BOMB_STATES = {0: "absent", 1: "carried", 2: "dropped", 3: "planted", 4: "defused", 5: "exploded"}


# Constants fitted to recorded traces; the Rust defaults they replace are tagged GUESS.
# Movement: 64 Hz human demo train split (`cs2rl.sim.validate.fit_movement`, 2026-12-08).
FITTED_PARAMS: dict[tuple[str, str], float] = {
    # Bullets follow 1.75 x the aim punch (live recoil check 2026-12-11, `runs/session_dec11/recoil2.json`
    # regressed on the sim's own per-shot punch: AK-47 1.76, M4A4 1.71, R^2 0.97; the core's 1.0 was inferred).
    ("combat", "recoil_scale"): 1.75,
    ("move", "duck_rate"): 6.0,
    ("move", "unduck_rate"): 5.5,
    ("move", "jump_gravity_ticks"): 0.75,
    ("move", "land_speed_factor"): 0.6,
    ("move", "land_min_air_time"): 0.05,
    # Observed on the live fleet (worker 9, 2026-12-08, `cs2rl.sim.validate_live`): keys take
    # effect 2 ticks into the step, and scenario spawns carry no armor or helmet.
    ("sim", "key_delay_ticks"): 2.0,
    ("sim", "spawn_armor"): 0.0,
    ("sim", "spawn_helmet"): 0.0,
    # Live sprays and bursts on frozen bots (2026-12-09): shots fire on the tick containing
    # their due time; with this the M4A4 kill timing matches (see validate_live.sim_spray).
    ("combat", "fire_subtick_lead"): 1.0,
    # Stock bots (difficulty 0-1) in live duels land ~78% stomach and ~20% leg hits; a lower,
    # tighter aim moves the scripted bot toward that and improved held-out duel agreement.
    ("bot", "aim_z"): 36.0,
    # Live recording of stock bots (difficulty 0 and 1) shooting a standing, strafing, crossing
    # and rushing ego on A long (2026-12-09, 96 + 48 episodes): they spray long bursts and land
    # 11-20% of shots (18.6 shots per episode on a standing ego). Fitted to hit rate, time of
    # death and death rate across those four cases; no separate held-out set (8 episodes per case).
    ("bot", "aim_noise"): 2.0,
    ("bot", "burst_shots"): 20.0,
    ("bot", "burst_pause"): 0.1,
    ("bot", "aim_lead"): 0.0,
    ("bot", "recoil_comp"): 0.0,
}


# The simulator's default training set: the short live duels and skirmishes, named explicitly so
# it does not change (and silently change the observation width) when the live bank grows.
DEFAULT_SIM_SCENARIO_NAMES: tuple[str, ...] = (
    "dust2_a_long_duel_ct", "dust2_a_short_duel_ct", "dust2_mid_doors_duel_ct", "dust2_b_tunnels_duel_ct",
    "dust2_a_long_skirmish_2v2_t", "dust2_mid_cat_skirmish_2v2_t",
    "dust2_close_a_long_duel_t", "dust2_close_a_short_duel_t", "dust2_close_mid_xbox_duel_ct", "dust2_close_b_site_duel_t",
)  # fmt: skip


def default_sim_scenarios() -> tuple[CombatScenario, ...]:
    """The short live duels and skirmishes (retakes need the bomb; long rounds are opt-in by name)."""
    return resolve_scenarios(list(DEFAULT_SIM_SCENARIO_NAMES))


@dataclass(frozen=True)
class FastSimConfig:
    num_envs: int = 1024
    scenario_names: tuple[str, ...] | None = None  # None = all duels and skirmishes
    # Explicit scenario objects (e.g. recorded spawns); takes precedence over `scenario_names`.
    scenarios: tuple[CombatScenario, ...] | None = None
    seed: int = 0
    obs_mode: str = "privileged"
    collision_path: str | None = None
    rewards: RewardConfig = field(default_factory=RewardConfig)
    # Same friendly-fire weights as LiveCS2EnvConfig.
    ego_team_damage: float = -0.005
    ego_teamkill: float = -1.0
    terminate_on_ego_death: bool = True
    auto_reset: bool = True
    # Play retake scenarios as elimination only (the simulator has no bomb). Off by default so a
    # caller cannot mistake a retake here for the live one.
    retakes_as_elimination: bool = False
    # Apply FITTED_PARAMS on top of the core defaults (off only to measure the unfitted core).
    use_fitted: bool = True
    # Extra core parameters as {(group, name): value}, groups move/sim/reward/bot/combat.
    params: Mapping[tuple[str, str], float] = field(default_factory=dict)


class FastSimVecEnv:
    """Vectorised simulator env. `step` returns the ego (slot 0) view; buffers hold all slots."""

    def __init__(self, cfg: FastSimConfig | None = None, *, mesh: CollisionMesh | None = None) -> None:
        self.cfg = cfg or FastSimConfig()
        if self.cfg.obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {self.cfg.obs_mode!r}")
        self.scenarios: tuple[CombatScenario, ...] = (
            tuple(self.cfg.scenarios)
            if self.cfg.scenarios
            else resolve_scenarios(list(self.cfg.scenario_names))
            if self.cfg.scenario_names
            else default_sim_scenarios()
        )
        bomb_rules = bool(self.cfg.params.get(("sim", "bomb"), 0.0))
        unsupported = [s.name for s in self.scenarios if s.kind == "retake"]
        if unsupported and not (self.cfg.retakes_as_elimination or bomb_rules):
            raise ValueError(f"retake scenarios need bomb rules, which the simulator lacks: {unsupported}")
        self.action_space = ActionSpace()
        self.num_envs = int(self.cfg.num_envs)
        self.max_players = max(len(s.spawns) for s in self.scenarios)
        mesh = mesh or load_collision_mesh(self.cfg.collision_path)
        self.mesh_source = mesh.source

        meta = np.zeros((len(self.scenarios), 3), dtype=np.int32)
        spawns = np.zeros((len(self.scenarios), self.max_players, 8), dtype=np.float32)
        for i, sc in enumerate(self.scenarios):
            ordered = self._slot_order(sc)
            meta[i] = (TEAM_NUM[sc.ego_team], sc.max_steps, len(ordered))
            for k, sp in enumerate(ordered):
                if sp.weapon not in WEAPON_ITEM_IDS:
                    raise ValueError(f"{sc.name}: unsupported weapon {sp.weapon!r}")
                spawns[i, k] = (TEAM_NUM[sp.team], *sp.pos, sp.yaw, sp.pitch, WEAPON_ITEM_IDS[sp.weapon], sp.health)
        self.core = _core.SimCore(
            mesh.triangles, mesh.flags, meta, spawns, self.num_envs, self.max_players, int(self.cfg.seed)
        )
        # Bomb carrier per scenario (used with the ("sim", "bomb") param): the spawn marked
        # `has_bomb`, else the first T in slot order. Only retakes, scenarios with a marked
        # spawn and rounds of 40 s or more get a bomb; shorter duels and skirmishes stay
        # elimination only (too short to reach a site), and so does a scenario with no T.
        carriers = []
        for sc in self.scenarios:
            ordered = self._slot_order(sc)
            marked = [k for k, sp in enumerate(ordered) if getattr(sp, "has_bomb", False)]
            ts = [k for k, sp in enumerate(ordered) if sp.team == "T"]
            bomb_round = bool(marked) or sc.kind == "retake" or sc.max_steps >= 640
            carriers.append(-1 if not bomb_round else marked[0] if marked else ts[0] if ts else -1)
        self.core.set_scenario_bomb(carriers, [0] * len(self.scenarios))

        r = self.cfg.rewards
        for name in (
            "ego_damage", "ego_damage_taken", "team_damage", "team_damage_taken", "ego_kill",
            "ego_assist", "ego_death", "team_kill", "team_death", "round_win", "round_loss",
            "step_penalty", "ego_plant", "team_plant", "opp_plant", "ego_defuse", "team_defuse", "opp_defuse",
        ):  # fmt: skip
            self.core.set_param("reward", name, float(getattr(r, name)))
        self.core.set_param("reward", "ego_team_damage", float(self.cfg.ego_team_damage))
        self.core.set_param("reward", "ego_teamkill", float(self.cfg.ego_teamkill))
        self.core.set_param("sim", "obs_mode", float(OBS_MODES.index(self.cfg.obs_mode)))
        self.core.set_param("sim", "terminate_on_ego_death", float(self.cfg.terminate_on_ego_death))
        self.core.set_param("sim", "auto_reset", float(self.cfg.auto_reset))
        fitted = FITTED_PARAMS if self.cfg.use_fitted else {}
        for (group, name), value in {**fitted, **self.cfg.params}.items():
            self.core.set_param(group, name, float(value))

        b, p = self.num_envs, self.max_players
        self.obs_dim = int(self.core.obs_dim)
        self.players = np.zeros((b, p, _core.PLAYER_FEATS), dtype=np.float32)
        self.globals = np.zeros((b, _core.GLOBAL_FEATS), dtype=np.float32)
        self.events = np.zeros((b, _core.MAX_EVENTS, _core.EVENT_FIELDS), dtype=np.float32)
        self.n_events = np.zeros(b, dtype=np.int32)
        self.reward_all = np.zeros((b, p), dtype=np.float32)
        self.terminated = np.zeros(b, dtype=np.uint8)
        self.truncated = np.zeros(b, dtype=np.uint8)
        self.obs_all = np.zeros((b, p, self.obs_dim), dtype=np.float32)
        self._d_pitch = np.zeros((b, p), dtype=np.float32)
        self._d_yaw = np.zeros((b, p), dtype=np.float32)
        self._buttons = np.zeros((b, p, NUM_BUTTONS), dtype=np.uint8)
        self.controlled = np.zeros((b, p), dtype=np.uint8)
        self.controlled[:, 0] = 1
        self._out = (
            self.players, self.globals, self.events, self.n_events, self.reward_all,
            self.terminated, self.truncated, self.obs_all,
        )  # fmt: skip

    @staticmethod
    def _slot_order(sc: CombatScenario) -> list[Any]:
        """Ego first (its team's first spawn), then the remaining spawns in listed order."""
        ego_idx = next(i for i, s in enumerate(sc.spawns) if s.team == sc.ego_team)
        return [sc.spawns[ego_idx], *(s for i, s in enumerate(sc.spawns) if i != ego_idx)]

    # ------------------------------------------------------------------ control

    def set_controlled_slots(self, slots: Sequence[int]) -> None:
        """Slots whose actions come from `step` (others are scripted bots). Slot 0 = ego."""
        self.controlled[:] = 0
        self.controlled[:, list(slots)] = 1

    def set_scenarios(self, names: Sequence[str]) -> None:
        index = {s.name: i for i, s in enumerate(self.scenarios)}
        self.core.set_allowed_scenarios([index[n] for n in names])

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        self.core.reset(int(self.cfg.seed if seed is None else seed), *self._out)
        return self.obs_all[:, 0], self._info()

    def step(
        self, action: Mapping[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Apply one 16 Hz step. Action arrays are `[B]`/`[B,12]` (ego only) or `[B,P]`/`[B,P,12]`.

        Accepts `pitch_bin`/`yaw_bin` (65 mu-law bins) or `delta_pitch`/`delta_yaw` (degrees),
        plus `buttons`, as the live env does. `weapon_class` is accepted and ignored: each
        player keeps the scenario's rifle.
        """
        if "delta_pitch" in action and "delta_yaw" in action:
            dp = np.asarray(action["delta_pitch"], dtype=np.float32)
            dy = np.asarray(action["delta_yaw"], dtype=np.float32)
        elif "pitch_bin" in action and "yaw_bin" in action:
            dp = self.action_space.dequantize_pitch(np.asarray(action["pitch_bin"]))
            dy = self.action_space.dequantize_yaw(np.asarray(action["yaw_bin"]))
        else:
            raise KeyError("Action dict must provide ('pitch_bin', 'yaw_bin') or ('delta_pitch', 'delta_yaw')")
        buttons = np.asarray(action["buttons"])
        if dp.ndim == 1:
            self._d_pitch[:, 0] = dp
            self._d_yaw[:, 0] = dy
            self._buttons[:, 0] = buttons >= 0.5
        else:
            self._d_pitch[:] = dp
            self._d_yaw[:] = dy
            self._buttons[:] = buttons >= 0.5
        self.core.step(self._d_pitch, self._d_yaw, self._buttons, self.controlled, *self._out)
        return self.obs_all[:, 0], self.reward_all[:, 0], self.terminated, self.truncated, self._info()

    def _info(self) -> dict[str, Any]:
        return {
            "players": self.players,
            "globals": self.globals,
            "events": self.events,
            "n_events": self.n_events,
            "reward_all": self.reward_all,
            "obs_all": self.obs_all,
        }

    # ------------------------------------------------------------- live format

    def events_as_dicts(self, b: int) -> tuple[dict[str, Any], ...]:
        """This step's events for env `b` in the live bridge's event dict format."""
        out: list[dict[str, Any]] = []
        teams = self.players[b, :, PF["team"]].astype(int)
        episode = int(self.globals[b, GF["episode"]])
        for row in self.events[b, : int(self.n_events[b])]:
            kind = EVENT_NAMES[int(row[0])]
            ev: dict[str, Any] = {"event": kind, "tick": int(row[1]), "round_idx": episode}
            if kind == "round_end":
                ev["winner"] = TEAM_NAME.get(int(row[7]), "")
                ev["reason"] = "elimination"
            else:
                victim, attacker = int(row[2]), int(row[3])
                ev.update(
                    player_slot=victim,
                    attacker_slot=attacker,
                    victim_team=int(teams[victim]),
                    attacker_team=int(teams[attacker]),
                    weapon=int(row[6]),
                )
                if kind == "player_hurt":
                    ev.update(dmg_health=int(row[4]), hitgroup=int(row[5]))
                else:
                    assister = int(row[8])
                    ev.update(
                        assister_slot=assister,
                        assister_team=int(teams[assister]) if assister >= 0 else 0,
                        headshot=bool(row[7]),
                    )
            out.append(ev)
        return tuple(out)

    def to_live_snapshot(self, b: int) -> LiveServerSnapshot:
        """Env `b`'s current state as a `LiveServerSnapshot` (events = this step's events).

        With `auto_reset` on, a finished env already shows its next episode's state while the
        events still describe the finished step; turn `auto_reset` off to inspect terminal states.
        """
        g = self.globals[b]
        n = int(g[GF["num_players"]])
        scenario = self.scenarios[int(g[GF["scenario"]])]
        players = []
        for i in range(n):
            r = self.players[b, i]
            mask = int(r[PF["spotted_mask"]])
            spotted_by = tuple(k for k in range(self.max_players) if mask >> k & 1)
            weapon = int(r[PF["weapon"]])
            alive = bool(r[PF["alive"]])
            players.append(
                LivePlayerState(
                    slot=i,
                    user_id=i,
                    name=f"sim_{i}",
                    is_bot=bool(r[PF["is_bot"]]),
                    team_num=int(r[PF["team"]]),
                    player_alive=alive,
                    health=float(r[PF["health"]]) if alive else 0.0,
                    armor_value=float(r[PF["armor"]]) if alive else 0.0,
                    has_helmet=bool(r[PF["helmet"]]),
                    kills=float(r[PF["kills"]]),
                    pitch=float(r[PF["pitch"]]),
                    yaw=float(r[PF["yaw"]]),
                    pos_x=float(r[PF["pos"]]),
                    pos_y=float(r[PF["pos"] + 1]),
                    pos_z=float(r[PF["pos"] + 2]),
                    vel_x=float(r[PF["vel"]]),
                    vel_y=float(r[PF["vel"] + 1]),
                    vel_z=float(r[PF["vel"] + 2]),
                    grounded=bool(r[PF["grounded"]]),
                    duck_amount=float(r[PF["duck"]]),
                    is_reloading=bool(r[PF["reloading"]]),
                    ammo_clip=float(r[PF["clip"]]),
                    ammo_reserve=float(r[PF["reserve"]]),
                    ammo_reserve_present=True,
                    active_weapon_id=weapon,
                    inventory_ids=(weapon,),
                    spotted=bool(spotted_by),
                    spotted_by_slots=spotted_by if alive else (),
                )
            )
        over = bool(g[GF["round_over"]])
        return LiveServerSnapshot(
            tick=int(g[GF["tick"]]),
            server_time=float(g[GF["time"]]),
            map_name=scenario.map_name,
            round_idx=int(g[GF["episode"]]),
            round_phase="over" if over else "live",
            round_time_elapsed_sec=float(g[GF["time"]]),
            round_winner=TEAM_NAME.get(int(g[GF["winner"]]), ""),
            round_end_reason="elimination" if over else "",
            scenario_applied=True,
            scenario_name=scenario.name,
            players=tuple(players),
            events=self.events_as_dicts(b),
        )
