"""Record a live-server trace on ONE fleet worker for validating the fast simulator.

Drives the worker's existing server and client through the normal `LiveCS2Env` path (same
bridge, same 16 Hz pacing) with scripted ego inputs, and logs for every step the action
sent, the server tick, the full snapshot of every player and the drained events.

Blocks:
- `move`:   open-loop runs, counter-strafes, jumps, crouches, shift-walks, view sweeps and
            key toggles with the bots frozen (`bot_stop 1`).
- `spray`:  aim at a frozen bot with privileged state, then hold fire with no mouse input
            (full sprays, bursts and taps) at three distances.
- `duel`:   normal direct-sight duels against live stock bots with a passive ego and with
            a simple aim-and-fire ego, at two bot difficulties.
- `mover`:  the same duels with an ego that never fires but strafes, runs across the bot's
            view or rushes it, to measure how well stock bots hit a moving player.
- `bomb`:   the ego T spawns with the bomb (bots frozen, not shooting), selects the C4 (slot
            5, weapon class 42) and holds fire: full plants on A and B, fire released for half a
            second mid-plant, forward pressed mid-plant, and a plant attempt outside the sites.
            Measures the deploy delay, the plant time and what interrupts it, for the sim's
            bomb rules (`rust/cs2sim_core/src/bomb.rs`). About 3 minutes.

It starts and stops no processes. It sets `bot_stop`/`bot_dont_shoot` on this worker's
server during the scripted blocks and restores both to 0 on exit.

Usage (on the fleet box): python record_sim_trace.py --worker 9 --out /root/fastsim_rec/trace
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from cs2rl.live.live_env import LiveCS2Env, LiveCS2EnvConfig
from cs2rl.live.scenarios import SCENARIO_BY_NAME, CombatScenario, SpawnPoint
from cs2rl.live.x11_bridge import X11BridgeConfig, X11ClientBridge

BTN = {n: i for i, n in enumerate(("forward", "back", "left", "right", "jump", "duck", "walk", "fire", "rightclick", "reload", "inspect", "use"))}
EGO_SPAWN = SpawnPoint("CT", (1420.0, 1280.0, -4.0), yaw=-105.0, weapon="weapon_m4a1")
BOT_FAR = (1120.0, 560.0, 14.0)
C4_CLASS = 42  # `ActionSpace` weapon class of item 49 (C4); the bridge presses "5"
def scripted_scenario(name: str, ego_weapon: str, bot_frac: float, max_steps: int = 288) -> CombatScenario:
    """Ego on A long facing a bot placed `bot_frac` of the way to the far duel spawn."""
    ex, ey, ez = EGO_SPAWN.pos
    bx, by, bz = (ex + (BOT_FAR[0] - ex) * bot_frac, ey + (BOT_FAR[1] - ey) * bot_frac, ez + (BOT_FAR[2] - ez) * bot_frac + 8.0)
    ego_team = "CT" if ego_weapon == "weapon_m4a1" else "T"
    bot_team = "T" if ego_team == "CT" else "CT"
    return CombatScenario(
        name=name,
        kind="duel",
        map_name="de_dust2",
        ego_team=ego_team,
        max_steps=max_steps,
        spawns=(
            SpawnPoint(ego_team, EGO_SPAWN.pos, yaw=EGO_SPAWN.yaw, weapon=ego_weapon),
            SpawnPoint(bot_team, (bx, by, bz), yaw=75.0, weapon="weapon_ak47" if bot_team == "T" else "weapon_m4a1"),
        ),
    )


def seq(*parts: tuple[str, int] | tuple[str, int, float, float]) -> list[tuple[list[str], float, float]]:
    """Expand ("forward+jump", n_steps[, dyaw, dpitch]) parts into per-step actions."""
    out = []
    for part in parts:
        keys = [k for k in part[0].split("+") if k]
        dyaw = float(part[2]) if len(part) > 2 else 0.0
        dpitch = float(part[3]) if len(part) > 3 else 0.0
        out += [(keys, dyaw, dpitch)] * int(part[1])
    return out


MOVE_PATTERNS: dict[str, list[tuple[list[str], float, float]]] = {
    "straight": seq(("", 8), ("forward", 32), ("", 24), ("back", 32), ("", 24), ("left", 24), ("", 16), ("right", 24), ("", 16)),
    "counter_strafe": seq(
        ("", 8),
        *[p for k in (1, 2, 3, 4) for p in (("left", 24), ("right", k), ("", 12), ("right", 24), ("left", k), ("", 12))],
    ),
    "walk_duck": seq(
        ("", 8), ("walk+forward", 32), ("", 12), ("walk+back", 32), ("", 12), ("duck", 16), ("", 16),
        ("duck+forward", 32), ("duck", 8), ("", 16), ("duck+back", 32), ("", 16),
    ),
    "jump": seq(
        ("", 8), ("jump", 1), ("", 20), ("jump", 1), ("", 20), ("forward", 20), ("forward+jump", 1), ("forward", 24),
        ("", 16), ("back", 20), ("back+jump", 1), ("back", 24), ("", 16), ("jump+duck", 1), ("duck", 12), ("", 20),
        ("forward", 16), ("forward+jump+duck", 1), ("forward+duck", 12), ("forward", 12), ("", 16),
    ),
    "view": seq(
        ("", 8),
        *[("", 1, d, 0.0) if i % 2 == 0 else ("", 3) for d in (0.5, -0.5, 2.0, -2.0, 10.0, -10.0, 45.0, -45.0, 90.0, -90.0) for i in range(2)],
        *[("", 1, 0.0, d) if i % 2 == 0 else ("", 3) for d in (0.5, -0.5, 2.0, -2.0, 10.0, -10.0, 30.0, -30.0) for i in range(2)],
        ("", 20, 0.03, 0.0), ("", 8), ("", 20, -0.03, 0.0), ("", 8), ("", 20, 0.0, 0.007), ("", 8),
        ("", 5, 0.0, 30.0), ("", 6), ("", 10, 0.0, -30.0), ("", 6), ("", 5, 0.0, 30.0), ("", 8),
    ),
    "key_toggle": seq(("", 8), *[p for _ in range(8) for p in (("forward", 8), ("", 8))], *[p for _ in range(6) for p in (("forward", 2), ("", 6))]),
    "turn_run": seq(("", 8), ("forward", 16), ("forward", 24, 6.0, 0.0), ("forward", 24, -6.0, 0.0), ("forward+left", 24), ("forward+right", 24, 3.0, 0.0), ("", 16)),
}

# Bomb block: carrier spawns from the live retakes (A site, B site) and one outside any site.
BOMB_SPOTS = {"a": ((1120.0, 2600.0, 102.0), -135.0), "b": ((-1634.0, 2600.0, 12.0), -20.0), "outside": (BOT_FAR, 68.0)}
BOMB_PATTERNS: dict[str, list[tuple[list[str], float, float]]] = {
    # Select the C4, wait for the draw, then hold fire.
    "plant_full": seq(("c4", 1), ("", 15), ("fire", 80), ("", 8)),
    "plant_release": seq(("c4", 1), ("", 15), ("fire", 24), ("", 8), ("fire", 80), ("", 8)),
    "plant_move": seq(("c4", 1), ("", 15), ("fire", 16), ("fire+forward", 48), ("", 8)),
}


def bomb_scenario(spot: str) -> CombatScenario:
    """The ego T with the bomb at `spot`; a frozen CT bot on A long (out of the way)."""
    pos, yaw = BOMB_SPOTS[spot]
    return CombatScenario(
        name=f"rec_bomb_{spot}", kind="duel", map_name="de_dust2", ego_team="T", max_steps=200,
        spawns=(SpawnPoint("T", pos, yaw=yaw, weapon="weapon_ak47", has_bomb=True), SpawnPoint("CT", EGO_SPAWN.pos, yaw=EGO_SPAWN.yaw, weapon="weapon_m4a1")),
    )  # fmt: skip



def snapshot_row(snap: Any) -> dict[str, Any]:
    return {
        "tick": snap.tick,
        "server_time": snap.server_time,
        "round_idx": snap.round_idx,
        "round_phase": snap.round_phase,
        "round_time_elapsed_sec": snap.round_time_elapsed_sec,
        "round_winner": snap.round_winner,
        "scenario_name": snap.scenario_name,
        "players": [dataclasses.asdict(p) for p in snap.players],
        "events": [dict(e) for e in snap.events],
    }


def aim_at_enemy(snap: Any, ego_slot: int, height: float) -> tuple[float, float, float] | None:
    """(delta pitch, delta yaw, distance) from the ego's view to the nearest living enemy."""
    ego = next((p for p in snap.players if p.slot == ego_slot), None)
    if ego is None or not ego.player_alive:
        return None
    best = None
    for p in snap.players:
        if not p.player_alive or p.team_num == ego.team_num or p.team_num not in (2, 3):
            continue
        dx, dy = p.pos_x - ego.pos_x, p.pos_y - ego.pos_y
        dz = (p.pos_z + height - 12.0 * p.duck_amount) - (ego.pos_z + 64.0 - 18.0 * ego.duck_amount)
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if best is None or dist < best[2]:
            want_yaw = math.degrees(math.atan2(dy, dx))
            want_pitch = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
            dyaw = (want_yaw - ego.yaw + 180.0) % 360.0 - 180.0
            best = (want_pitch - ego.pitch, dyaw, dist)
    return best


class Recorder:
    def __init__(self, env: LiveCS2Env, out: Path) -> None:
        self.env = env
        self.out = out
        self.episodes = 0
        self.steps = 0

    def action(self, keys: list[str], dyaw: float, dpitch: float) -> dict[str, Any]:
        buttons = np.zeros(12, dtype=np.float32)
        weapon_class = 0
        for k in keys:
            if k == "c4":  # select the C4 (slot 5) this step
                weapon_class = C4_CLASS
            else:
                buttons[BTN[k]] = 1.0
        return {"delta_pitch": float(dpitch), "delta_yaw": float(dyaw), "buttons": buttons, "weapon_class": weapon_class}

    def episode(self, block: str, label: str, scenario: CombatScenario, policy: Any, bot_difficulty: int, max_steps: int) -> None:
        _, info = self.env.reset(options={"scenario": scenario, "bot_difficulty": bot_difficulty, "host_timescale": 1.0})
        snap = self.env._last_snapshot
        ego_slot = int(info.get("ego_slot", self.env._ego_slot))
        rows: list[dict[str, Any]] = []
        meta = {
            "block": block, "label": label, "scenario": scenario.name, "bot_difficulty": bot_difficulty,
            "ego_slot": ego_slot, "host_timescale": 1.0, "wall_time": time.time(),
            "spawns": [s.to_payload() for s in scenario.spawns], "reset_snapshot": snapshot_row(snap),
        }  # fmt: skip
        state: dict[str, Any] = {}
        for step in range(max_steps):
            keys, dyaw, dpitch = policy(step, snap, ego_slot, state)
            if keys is None:
                break
            act = self.action(keys, dyaw, dpitch)
            _, reward, terminated, truncated, info = self.env.step(act)
            snap = info["snapshot"]
            rows.append(
                {
                    "step": step, "keys": keys, "delta_yaw": dyaw, "delta_pitch": dpitch, "reward": reward,
                    "terminated": terminated, "truncated": truncated, "step_ms": info["step_ms"],
                    "server_ms": info["server_ms"], "capture_ms": info["capture_ms"],
                    "client_dropped": info["client_dropped"], "snapshot": snapshot_row(snap),
                }  # fmt: skip
            )
            if terminated or truncated:
                break
        self.env.bridge.release_all_inputs()
        path = self.out / f"{block}_{self.episodes:04d}_{label}.json.gz"
        with gzip.open(path, "wt") as f:
            json.dump({"meta": meta, "steps": rows}, f)
        self.episodes += 1
        self.steps += len(rows)
        print(f"[{block}] {label}: {len(rows)} steps -> {path.name}", flush=True)


def open_loop(pattern: list[tuple[list[str], float, float]]) -> Any:
    def policy(step: int, snap: Any, ego_slot: int, state: dict[str, Any]) -> tuple[Any, float, float]:
        if step >= len(pattern):
            return None, 0.0, 0.0
        return pattern[step]

    return policy


def spray_policy(mode: str) -> Any:
    """Aim at the frozen bot's chest for 20 steps, settle 8, then fire with no mouse input."""

    def policy(step: int, snap: Any, ego_slot: int, state: dict[str, Any]) -> tuple[Any, float, float]:
        if step < 20:
            aim = aim_at_enemy(snap, ego_slot, 46.0)
            if aim is None:
                return [], 0.0, 0.0
            return [], aim[1], aim[0]
        t = step - 28
        if t < 0:
            return [], 0.0, 0.0
        if mode == "spray":  # one full magazine, then idle while it reloads
            return (["fire"] if t < 64 else []), 0.0, 0.0
        if mode == "burst":  # 3-step bursts with 12-step gaps
            return (["fire"] if t % 15 < 3 and t < 150 else []), 0.0, 0.0
        return (["fire"] if t % 12 == 0 and t < 150 else []), 0.0, 0.0  # taps

    return policy


def duel_policy(active: bool) -> Any:
    def policy(step: int, snap: Any, ego_slot: int, state: dict[str, Any]) -> tuple[Any, float, float]:
        if not active:
            return [], 0.0, 0.0
        aim = aim_at_enemy(snap, ego_slot, 46.0)
        if aim is None:
            return [], 0.0, 0.0
        dp = max(-6.0, min(6.0, 0.85 * aim[0]))
        dy = max(-12.0, min(12.0, 0.85 * aim[1]))
        on_target = abs(aim[1] - dy) < 1.5 and abs(aim[0] - dp) < 1.5
        fire = on_target and (step % 5) < 3
        return (["fire"] if fire else []), dy, dp

    return policy


def mover_policy(mode: str) -> Any:
    """A moving target for live stock bots; the ego never fires, so the bot's accuracy is all that is measured.

    `strafe`: face the bot and alternate left/right every 6 steps. `rush`: face the bot and
    run at it. `wide`: run left for 2 s, then right, at full speed across the bot's view.
    """

    def policy(step: int, snap: Any, ego_slot: int, state: dict[str, Any]) -> tuple[Any, float, float]:
        aim = aim_at_enemy(snap, ego_slot, 46.0)
        dy = 0.0 if aim is None else max(-12.0, min(12.0, 0.85 * aim[1]))
        dp = 0.0 if aim is None else max(-6.0, min(6.0, 0.85 * aim[0]))
        if step < 6:  # settle first, as in the other blocks
            return [], dy, dp
        if mode == "strafe":
            return (["left"] if ((step - 6) // 6) % 2 == 0 else ["right"]), dy, dp
        if mode == "wide":
            return (["left"] if ((step - 6) // 32) % 2 == 0 else ["right"]), dy, dp
        return ["forward"], dy, dp

    return policy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--blocks", nargs="+", default=["move", "spray", "duel"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--duel-episodes", type=int, default=12)
    ap.add_argument("--mover-episodes", type=int, default=8, help="episodes per mode and difficulty in the mover block")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = LiveCS2EnvConfig(
        server_url=f"http://127.0.0.1:{27099 + args.worker}",
        game_server_port=27015 + args.worker,
        client_vcon_port=29000 + args.worker,
        step_hz=16.0,
        host_timescale=1.0,
        pace_realtime=True,
        terminate_on_ego_death=True,
    )
    env = LiveCS2Env(cfg, client_bridge=X11ClientBridge(X11BridgeConfig(display=f":{10 + args.worker}")))
    health = env.server.health()
    print(f"worker {args.worker} health: {health}", flush=True)
    if int(health.get("human_players", 0)) != 1:
        raise RuntimeError(f"worker {args.worker} has no connected client: {health}")
    rec = Recorder(env, out)
    t0 = time.time()
    try:
        if "move" in args.blocks:
            env.server.send_command("bot_stop 1; bot_dont_shoot 1")
            for weapon in ("weapon_m4a1", "weapon_ak47"):
                sc = scripted_scenario(f"rec_move_{weapon}", weapon, 1.0)
                for name, pattern in MOVE_PATTERNS.items():
                    for r in range(args.repeats if weapon == "weapon_m4a1" else 1):
                        rec.episode("move", f"{name}_{weapon}_{r}", sc, open_loop(pattern), 0, len(pattern))
        if "spray" in args.blocks:
            env.server.send_command("bot_stop 1; bot_dont_shoot 1")
            for weapon in ("weapon_ak47", "weapon_m4a1"):
                for frac in (0.33, 0.66, 1.0):
                    sc = scripted_scenario(f"rec_spray_{weapon}_{frac}", weapon, frac)
                    for mode, n in (("spray", args.repeats + 1), ("burst", 2), ("tap", 2)):
                        for r in range(n):
                            rec.episode("spray", f"{mode}_{weapon}_f{frac}_{r}", sc, spray_policy(mode), 0, 220)
        if "duel" in args.blocks:
            env.server.send_command("bot_stop 0; bot_dont_shoot 0")
            names = ("dust2_close_a_long_duel_t", "dust2_a_long_duel_ct")
            for difficulty in (0, 1):
                for active in (False, True):
                    for r in range(args.duel_episodes):
                        sc = SCENARIO_BY_NAME[names[r % 2]]
                        label = f"{'active' if active else 'passive'}_d{difficulty}_{sc.name}_{r}"
                        rec.episode("duel", label, sc, duel_policy(active), difficulty, sc.max_steps)
        if "bomb" in args.blocks:
            env.server.send_command("bot_stop 1; bot_dont_shoot 1")
            plan = [("a", "plant_full", 3), ("b", "plant_full", 2), ("a", "plant_release", 2), ("a", "plant_move", 2), ("outside", "plant_full", 1)]
            for spot, name, n in plan:
                for r in range(n):
                    pattern = BOMB_PATTERNS[name]
                    rec.episode("bomb", f"{name}_{spot}_{r}", bomb_scenario(spot), open_loop(pattern), 0, len(pattern))
        if "mover" in args.blocks:
            env.server.send_command("bot_stop 0; bot_dont_shoot 0")
            names = ("dust2_close_a_long_duel_t", "dust2_a_long_duel_ct")
            for difficulty in (0, 1):
                for mode in ("strafe", "wide", "rush"):
                    for r in range(args.mover_episodes):
                        sc = SCENARIO_BY_NAME[names[r % 2]]
                        rec.episode("mover", f"{mode}_d{difficulty}_{sc.name}_{r}", sc, mover_policy(mode), difficulty, sc.max_steps)
    finally:
        env.bridge.release_all_inputs()
        env.server.send_command("bot_stop 0; bot_dont_shoot 0")
        print(f"restored bot cvars; {rec.episodes} episodes, {rec.steps} steps, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
