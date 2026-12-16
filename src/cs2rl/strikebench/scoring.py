"""Deterministic 3-pillar ground-truth scoring for StrikeBench v2 (Aim + Perception + Game-Sense).

All telemetry is extracted directly from the 3D physics simulator (`FastSimVecEnv`) so there is
zero world-model drift and every agent type (LLM, VLM, CounterStrike-10K Visual RL, scripted)
is evaluated on identical physical metrics.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from cs2rl.data.schema import BUTTON_INDEX
from cs2rl.sim.env import PF, TEAM_NAME, FastSimVecEnv

_IDX_FIRE = BUTTON_INDEX["fire"]
_STILL_SPEED_UPS = 80.0
_STEP_MS = 1000.0 / 16.0  # 62.5 ms per 16 Hz step


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _angle_error_deg(
    src_pos: tuple[float, float, float],
    src_yaw: float,
    src_pitch: float,
    dst_pos: tuple[float, float, float],
) -> float:
    """Angular error in degrees between `(src_yaw, src_pitch)` and the vector to `dst_pos` chest."""
    dx = dst_pos[0] - src_pos[0]
    dy = dst_pos[1] - src_pos[1]
    dz = (dst_pos[2] + 48.0) - (src_pos[2] + 64.0)
    horiz = math.hypot(dx, dy)
    if horiz < 1e-4 and abs(dz) < 1e-4:
        return 0.0
    target_yaw = math.degrees(math.atan2(dy, dx))
    target_pitch = math.degrees(-math.atan2(dz, max(horiz, 1e-4)))
    dyaw = _wrap_deg(target_yaw - src_yaw)
    dpitch = target_pitch - src_pitch
    return math.hypot(dyaw, dpitch)


def _clamp100(x: float) -> float:
    return round(max(0.0, min(100.0, x)), 1)


@dataclass(frozen=True)
class PillarScores:
    """Per-team 3-pillar benchmark scores (0..100) plus raw physical telemetry."""

    perception_score: float
    aim_score: float
    gamesense_score: float
    overall_score: float

    # Raw perception telemetry
    los_steps: int = 0
    first_los_reaction_ms: float | None = None
    oriented_on_los_frac: float = 0.0

    # Raw aim & micro-control telemetry
    aim_err_los_deg: float | None = None
    aim_err_fire_deg: float | None = None
    fire_steps: int = 0
    fire_los_steps: int = 0
    hits: int = 0
    hits_per_los_shot: float = 0.0
    still_fire_frac: float = 0.0
    fire_discipline: float = 0.0
    view_smoothness: float = 1.0

    # Raw game-sense telemetry
    won: bool = False
    damage_dealt: float = 0.0
    damage_taken: float = 0.0
    survivors: int = 0
    team_size: int = 1
    objective_done: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _TeamAccumulator:
    def __init__(self, team: str, slots: list[int]) -> None:
        self.team = team
        self.slots = list(slots)
        self.los_steps = 0
        self.oriented_los_steps = 0
        self.aim_err_los_sum = 0.0
        self.aim_err_fire_sum = 0.0
        self.fire_steps = 0
        self.fire_los_steps = 0
        self.still_fire_steps = 0
        self.hits = 0
        self.damage_dealt = 0.0
        self.damage_taken = 0.0
        self.first_los_step: dict[int, int] = {}
        self.reaction_steps: list[int] = []
        self._prev_delta: dict[int, tuple[float, float]] = {}
        self.jerk_sum = 0.0
        self.motion_steps = 0


class PillarScoreTracker:
    """Accumulates per-step 3D physics telemetry for both teams (T and CT)."""

    def __init__(self, slot_teams: list[str]) -> None:
        self.slot_teams = list(slot_teams)
        t_slots = [i for i, tm in enumerate(slot_teams) if tm == "T"]
        ct_slots = [i for i, tm in enumerate(slot_teams) if tm == "CT"]
        self.teams = {
            "T": _TeamAccumulator("T", t_slots),
            "CT": _TeamAccumulator("CT", ct_slots),
        }

    def record_pre_step(
        self,
        env: FastSimVecEnv,
        b: int,
        step: int,
        d_pitch: np.ndarray,
        d_yaw: np.ndarray,
        buttons: np.ndarray,
    ) -> None:
        """Record pre-step LOS, aim error, firing discipline, counter-strafing, and view smoothness."""
        n = len(self.slot_teams)
        for slot in range(n):
            r = env.players[b, slot]
            if r[PF["alive"]] <= 0.5:
                continue
            team = self.slot_teams[slot]
            acc = self.teams[team]
            los_mask = int(r[PF["los_mask"]])
            pos = (float(r[PF["pos"]]), float(r[PF["pos"] + 1]), float(r[PF["pos"] + 2]))
            yaw = float(r[PF["yaw"]])
            pitch = float(r[PF["pitch"]])
            speed = math.hypot(float(r[PF["vel"]]), float(r[PF["vel"] + 1]))

            # View smoothness (angular jerk between consecutive 16 Hz commands).
            dp = float(d_pitch[slot])
            dy = float(d_yaw[slot])
            if slot in acc._prev_delta:
                p_dp, p_dy = acc._prev_delta[slot]
                acc.jerk_sum += math.hypot(dp - p_dp, dy - p_dy)
                acc.motion_steps += 1
            acc._prev_delta[slot] = (dp, dy)

            # Find nearest visible enemy in line of sight.
            best_err: float | None = None
            for other in range(n):
                if other == slot or self.slot_teams[other] == team:
                    continue
                if not ((los_mask >> other) & 1):
                    continue
                orow = env.players[b, other]
                if orow[PF["alive"]] <= 0.5:
                    continue
                opos = (float(orow[PF["pos"]]), float(orow[PF["pos"] + 1]), float(orow[PF["pos"] + 2]))
                err = _angle_error_deg(pos, yaw, pitch, opos)
                if best_err is None or err < best_err:
                    best_err = err

            has_los = best_err is not None
            firing = float(buttons[slot, _IDX_FIRE]) >= 0.5

            if has_los:
                assert best_err is not None
                acc.los_steps += 1
                acc.aim_err_los_sum += best_err
                if best_err <= 25.0:
                    acc.oriented_los_steps += 1
                if slot not in acc.first_los_step:
                    acc.first_los_step[slot] = step
                elif firing and slot in acc.first_los_step:
                    # Record reaction time once per slot on first LOS shot.
                    first_s = acc.first_los_step.pop(slot)
                    acc.reaction_steps.append(max(0, step - first_s))
                    # Sentinel so we don't re-record for same slot
                    acc.first_los_step[slot] = -1

            if firing:
                acc.fire_steps += 1
                if speed <= _STILL_SPEED_UPS:
                    acc.still_fire_steps += 1
                if has_los and best_err is not None:
                    acc.fire_los_steps += 1
                    acc.aim_err_fire_sum += best_err

    def record_events(self, events: list[dict[str, Any]]) -> None:
        """Record hit / damage events emitted by the physics step."""
        for ev in events:
            if ev.get("event") == "player_hurt":
                dmg = float(ev.get("dmg_health", 0.0))
                atk_team = TEAM_NAME.get(int(ev.get("attacker_team", 0)), "")
                vic_team = TEAM_NAME.get(int(ev.get("victim_team", 0)), "")
                if atk_team in self.teams and atk_team != vic_team:
                    self.teams[atk_team].hits += 1
                    self.teams[atk_team].damage_dealt += dmg
                if vic_team in self.teams and vic_team != atk_team:
                    self.teams[vic_team].damage_taken += dmg

    def finalize(
        self,
        env: FastSimVecEnv,
        b: int,
        *,
        winner: str,
        bomb_planted: bool,
        bomb_defused: bool,
        bomb_exploded: bool,
    ) -> dict[str, PillarScores]:
        """Compute final 0..100 PillarScores for both `'T'` and `'CT'`."""
        out: dict[str, PillarScores] = {}
        for team, acc in self.teams.items():
            team_size = max(len(acc.slots), 1)
            survivors = sum(1 for s in acc.slots if env.players[b, s, PF["alive"]] > 0.5)
            won = winner == team
            objective_done = (
                (bomb_planted or bomb_exploded) if team == "T" else bomb_defused
            )

            # 1. Perception Score (0..100)
            oriented_frac = acc.oriented_los_steps / max(acc.los_steps, 1) if acc.los_steps > 0 else 0.5
            reaction_ms: float | None = None
            if acc.reaction_steps:
                reaction_ms = round(float(np.median(acc.reaction_steps)) * _STEP_MS, 1)
                # 125ms -> 100, 1000ms -> 20
                react_score = max(0.0, min(100.0, 100.0 - max(0.0, reaction_ms - 125.0) * 0.09))
            else:
                react_score = 50.0 if acc.los_steps == 0 else 20.0
            los_engage_frac = (acc.fire_los_steps / max(acc.los_steps, 1)) if acc.los_steps > 0 else 0.3
            perception_score = _clamp100(
                0.50 * (oriented_frac * 100.0)
                + 0.35 * react_score
                + 0.15 * min(100.0, los_engage_frac * 200.0)
            )

            # 2. Aim & Micro-Control Score (0..100)
            aim_err_los = (acc.aim_err_los_sum / acc.los_steps) if acc.los_steps > 0 else None
            aim_err_fire = (acc.aim_err_fire_sum / acc.fire_los_steps) if acc.fire_los_steps > 0 else None
            hits_per_los = acc.hits / max(acc.fire_los_steps, 1) if acc.fire_los_steps > 0 else 0.0
            still_fire = acc.still_fire_steps / max(acc.fire_steps, 1) if acc.fire_steps > 0 else 0.5
            fire_disc = acc.fire_los_steps / max(acc.fire_steps, 1) if acc.fire_steps > 0 else 0.5
            mean_jerk = acc.jerk_sum / max(acc.motion_steps, 1)
            smoothness = max(0.0, min(1.0, math.exp(-mean_jerk / 18.0)))

            err_ref = aim_err_fire if aim_err_fire is not None else (aim_err_los if aim_err_los is not None else 25.0)
            # 2 deg -> 96, 10 deg -> 68, 30 deg -> 0
            precision_pts = max(0.0, min(100.0, 100.0 - max(0.0, err_ref - 1.5) * 3.5))
            hit_pts = min(100.0, hits_per_los * 125.0)
            aim_score = _clamp100(
                0.40 * precision_pts
                + 0.25 * hit_pts
                + 0.15 * (still_fire * 100.0)
                + 0.10 * (fire_disc * 100.0)
                + 0.10 * (smoothness * 100.0)
            )

            # 3. Game-Sense Score (0..100)
            dmg_diff = acc.damage_dealt - acc.damage_taken
            dmg_pts = 50.0 + max(-50.0, min(50.0, dmg_diff / (2.0 * team_size)))
            surv_pts = (survivors / team_size) * 100.0
            win_pts = 100.0 if won else 0.0
            obj_pts = 100.0 if objective_done else (50.0 if won else 15.0)
            gamesense_score = _clamp100(
                0.50 * win_pts + 0.20 * dmg_pts + 0.15 * surv_pts + 0.15 * obj_pts
            )

            overall = _clamp100(
                0.30 * perception_score + 0.35 * aim_score + 0.35 * gamesense_score
            )

            out[team] = PillarScores(
                perception_score=perception_score,
                aim_score=aim_score,
                gamesense_score=gamesense_score,
                overall_score=overall,
                los_steps=acc.los_steps,
                first_los_reaction_ms=reaction_ms,
                oriented_on_los_frac=round(oriented_frac, 3),
                aim_err_los_deg=round(aim_err_los, 2) if aim_err_los is not None else None,
                aim_err_fire_deg=round(aim_err_fire, 2) if aim_err_fire is not None else None,
                fire_steps=acc.fire_steps,
                fire_los_steps=acc.fire_los_steps,
                hits=acc.hits,
                hits_per_los_shot=round(hits_per_los, 3),
                still_fire_frac=round(still_fire, 3),
                fire_discipline=round(fire_disc, 3),
                view_smoothness=round(smoothness, 3),
                won=won,
                damage_dealt=round(acc.damage_dealt, 1),
                damage_taken=round(acc.damage_taken, 1),
                survivors=survivors,
                team_size=team_size,
                objective_done=objective_done,
            )
        return out


def aggregate_pillar_scores(scores: list[PillarScores]) -> dict[str, float]:
    """Mean 3-pillar summary across a list of rounds."""
    if not scores:
        return {
            "perception_score": 0.0,
            "aim_score": 0.0,
            "gamesense_score": 0.0,
            "overall_score": 0.0,
        }
    n = float(len(scores))
    return {
        "perception_score": round(sum(s.perception_score for s in scores) / n, 1),
        "aim_score": round(sum(s.aim_score for s in scores) / n, 1),
        "gamesense_score": round(sum(s.gamesense_score for s in scores) / n, 1),
        "overall_score": round(sum(s.overall_score for s in scores) / n, 1),
    }
