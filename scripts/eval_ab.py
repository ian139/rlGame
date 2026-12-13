#!/usr/bin/env python3
"""Interleaved A/B evaluation harness for live CS2 policies with paired SE math.

Evaluates two checkpoints (`--ckpt-a` and `--ckpt-b`) interleaved in alternating blocks
across the same live CS2 worker fleet and per-block seeds so session drift cancels out.
Verifies `human_players == 1` on every worker, discards drop-cut episodes, and reports
overall and per-scenario metrics with SE and paired `A - B` differences in SE units.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("eval_ab")


def mean_and_se(values: Sequence[float]) -> tuple[float, float, int]:
    """Return `(mean, se, n)` using sample std (`ddof=1`)."""
    n = len(values)
    if n == 0:
        return (float("nan"), float("nan"), 0)
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if n == 1:
        return (mean, 0.0, 1)
    se = float(np.std(arr, ddof=1) / math.sqrt(n))
    return (mean, se, n)


def filter_valid_episodes(
    episodes: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Discard drop-cut episodes and return `(valid_episodes, num_discarded)`."""
    valid: list[dict[str, Any]] = []
    discarded = 0
    for ep in episodes:
        if bool(ep.get("dropped", False)) or bool(ep.get("drop_cut", False)):
            discarded += 1
            continue
        valid.append(dict(ep))
    return valid, discarded


def _extract_win(ep: Mapping[str, Any]) -> float:
    """Return 1.0 if the episode was won, else 0.0 (deaths and timeouts count as not-won)."""
    ws = ep.get("win_score")
    if ws is not None:
        return 1.0 if float(ws) >= 0.5 else 0.0
    won = ep.get("won")
    if won is not None:
        return 1.0 if bool(won) else 0.0
    return 0.0


def _is_decided(ep: Mapping[str, Any]) -> bool:
    return ep.get("win_score") is not None or ep.get("won") is not None


def summarize_episodes(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute overall and per-scenario means + SEs from valid episode records."""
    valid, discarded = filter_valid_episodes(episodes)

    def _agg(eps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        dmg_m, dmg_se, n = mean_and_se([float(e.get("damage", 0.0)) for e in eps])
        k_m, k_se, _ = mean_and_se([float(e.get("kills", 0.0)) for e in eps])
        d_m, d_se, _ = mean_and_se([float(e.get("deaths", 0.0)) for e in eps])
        tk_m, tk_se, _ = mean_and_se([float(e.get("teamkills", 0.0)) for e in eps])
        td_m, td_se, _ = mean_and_se([float(e.get("team_damage", 0.0)) for e in eps])
        st_m, st_se, _ = mean_and_se([float(e.get("steps", 0.0)) for e in eps])

        wins = [_extract_win(e) for e in eps]
        win_m, win_se, win_n = mean_and_se(wins)
        win_decided_n = sum(1 for e in eps if _is_decided(e))

        duel_wins = [
            _extract_win(e)
            for e in eps
            if str(e.get("kind", "")).lower() == "duel"
        ]
        w1_m, w1_se, w1_n = mean_and_se(duel_wins)

        return {
            "n": n,
            "damage": dmg_m,
            "damage_se": dmg_se,
            "kills": k_m,
            "kills_se": k_se,
            "deaths": d_m,
            "deaths_se": d_se,
            "win": win_m,
            "win_se": win_se,
            "win_n": win_n,
            "win_decided_n": win_decided_n,
            "win_1v1": w1_m,
            "win_1v1_se": w1_se,
            "win_1v1_n": w1_n,
            "teamkills": tk_m,
            "teamkills_se": tk_se,
            "team_damage": td_m,
            "team_damage_se": td_se,
            "steps": st_m,
            "steps_se": st_se,
        }

    by_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in valid:
        by_sc[str(ep.get("scenario", "unknown"))].append(ep)

    return {
        "overall": _agg(valid),
        "discarded_drop_cut": discarded,
        "per_scenario": {sc: _agg(eps) for sc, eps in sorted(by_sc.items())},
    }


def _pair_key(ep: Mapping[str, Any], slot_idx: int) -> tuple[int, str, int]:
    return (int(ep.get("block_idx", 0)), str(ep.get("scenario", "unknown")), int(slot_idx))


def _index_episodes_for_pairing(
    episodes: Sequence[Mapping[str, Any]],
) -> dict[tuple[int, str, int], dict[str, Any]]:
    counts: dict[tuple[int, str], int] = defaultdict(int)
    indexed: dict[tuple[int, str, int], dict[str, Any]] = {}
    for ep in episodes:
        b = int(ep.get("block_idx", 0))
        sc = str(ep.get("scenario", "unknown"))
        slot = counts[(b, sc)]
        counts[(b, sc)] += 1
        indexed[_pair_key(ep, slot)] = dict(ep)
    return indexed


def _paired_diff_stat(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    extractor: Any,
    *,
    n_cells_tested: int = 1,
) -> dict[str, Any]:
    diffs: list[float] = []
    for ea, eb in pairs:
        va = extractor(ea)
        vb = extractor(eb)
        if va is None or vb is None:
            continue
        diffs.append(float(va) - float(vb))
    dm, dse, n = mean_and_se(diffs)
    z = (dm / dse) if (n > 1 and dse > 0.0 and not math.isnan(dm)) else 0.0
    out: dict[str, Any] = {"diff": dm, "se": dse, "z": z, "n_pairs": n}
    if n_cells_tested <= 1:
        out["verdict"] = "better" if z > 2.0 else ("worse" if z < -2.0 else "same")
    else:
        out["n_cells_tested"] = int(n_cells_tested)
        out["nominal_flag"] = (
            f"nominal_z>2 (unadjusted, {n_cells_tested} cells tested)"
            if abs(z) > 2.0
            else "within_2se"
        )
    return out


def compute_paired_ab(
    episodes_a: Sequence[Mapping[str, Any]],
    episodes_b: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute paired `A - B` differences and SEs overall and per scenario.

    Pairs episodes by `(block_idx, scenario, repeat_slot)` after discarding drop-cut episodes.
    Win rate is defined over all valid episodes (`win_score`, with deaths and timeouts counted as
    not-won, so `win_n == n`).
    """
    valid_a, disc_a = filter_valid_episodes(episodes_a)
    valid_b, disc_b = filter_valid_episodes(episodes_b)

    idx_a = _index_episodes_for_pairing(valid_a)
    idx_b = _index_episodes_for_pairing(valid_b)
    common_keys = sorted(set(idx_a.keys()) & set(idx_b.keys()))
    all_pairs = [(idx_a[k], idx_b[k]) for k in common_keys]

    pairs_by_sc: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for k in common_keys:
        pairs_by_sc[k[1]].append((idx_a[k], idx_b[k]))
    n_sc = max(1, len(pairs_by_sc))

    def _pair_block(
        pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
        *,
        n_cells_tested: int = 1,
    ) -> dict[str, Any]:
        return {
            "n_pairs": len(pairs),
            "damage": _paired_diff_stat(
                pairs, lambda e: float(e.get("damage", 0.0)), n_cells_tested=n_cells_tested
            ),
            "kills": _paired_diff_stat(
                pairs, lambda e: float(e.get("kills", 0.0)), n_cells_tested=n_cells_tested
            ),
            "deaths": _paired_diff_stat(
                pairs, lambda e: float(e.get("deaths", 0.0)), n_cells_tested=n_cells_tested
            ),
            "win_paired": _paired_diff_stat(
                pairs, _extract_win, n_cells_tested=n_cells_tested
            ),
            "teamkills": _paired_diff_stat(
                pairs, lambda e: float(e.get("teamkills", 0.0)), n_cells_tested=n_cells_tested
            ),
            "team_damage": _paired_diff_stat(
                pairs, lambda e: float(e.get("team_damage", 0.0)), n_cells_tested=n_cells_tested
            ),
        }

    sum_a = summarize_episodes(valid_a)
    sum_b = summarize_episodes(valid_b)

    # Unpaired Welch win diff over all valid episodes (n_a, n_b)
    oa, ob = sum_a["overall"], sum_b["overall"]
    win_diff = oa["win"] - ob["win"] if not (math.isnan(oa["win"]) or math.isnan(ob["win"])) else float("nan")
    win_se = (
        math.hypot(oa["win_se"], ob["win_se"])
        if not (math.isnan(oa["win_se"]) or math.isnan(ob["win_se"]))
        else float("nan")
    )
    win_z = (win_diff / win_se) if (win_se and win_se > 0.0 and not math.isnan(win_diff)) else 0.0
    win_verdict = "better" if win_z > 2.0 else ("worse" if win_z < -2.0 else "same")

    overall_paired = _pair_block(all_pairs, n_cells_tested=1)
    overall_paired["win_welch"] = {
        "diff": win_diff,
        "se": win_se,
        "z": win_z,
        "n_a": int(oa["win_n"]),
        "n_b": int(ob["win_n"]),
        "verdict": win_verdict,
    }

    return {
        "a": sum_a,
        "b": sum_b,
        "discarded_a": disc_a,
        "discarded_b": disc_b,
        "paired_overall": overall_paired,
        "paired_per_scenario": {
            sc: _pair_block(ps, n_cells_tested=n_sc) for sc, ps in sorted(pairs_by_sc.items())
        },
    }


def build_interleaved_schedule(
    total_repeats: int,
    block_repeats: int,
    base_seed: int,
) -> list[dict[str, Any]]:
    """Build deterministic alternating A/B block schedule with matched per-block seeds."""
    if total_repeats <= 0 or block_repeats <= 0:
        raise ValueError("total_repeats and block_repeats must be positive")
    schedule: list[dict[str, Any]] = []
    rem = int(total_repeats)
    block_idx = 0
    while rem > 0:
        reps = min(rem, int(block_repeats))
        block_seed = int(base_seed) + block_idx * 1009
        order = ("A", "B") if (block_idx % 2 == 0) else ("B", "A")
        schedule.append(
            {
                "block_idx": block_idx,
                "repeats": reps,
                "seed": block_seed,
                "order": order,
            }
        )
        rem -= reps
        block_idx += 1
    return schedule


def _verify_all_workers_healthy(vec_env: Any) -> None:
    bad: list[str] = []
    for idx, env in enumerate(vec_env.envs):
        health = env.server.health()
        hp = int(health.get("human_players", 0))
        if not health.get("ok", False) or hp != 1:
            bad.append(f"w{idx} ({env.cfg.server_url}): ok={health.get('ok')} human_players={hp}")
    if bad:
        raise RuntimeError(
            "Pre-eval health check failed (every worker must have human_players == 1):\n  "
            + "\n  ".join(bad)
        )


def _respawn_bots(vec_env: Any, diff: int) -> None:
    cmd = f"bot_difficulty {int(diff)}; custom_bot_difficulty {int(diff)}; bot_kick; bot_quota 9"
    for env in vec_env.envs:
        env.server.send_command(cmd)
    time.sleep(3.0)


class TeacherEvalRunner:
    """Beta=1 scripted DAgger teacher runner with the same `evaluate_fast_slice` API as PPO."""

    def __init__(
        self,
        vec_env: Any,
        *,
        preset: str = "v1",
        allow_occluded_oracle: bool = False,
    ) -> None:
        from cs2rl.live.dagger import TEACHER_PRESETS, LiveDAggerConfig
        from cs2rl.models.action_space import ActionSpace

        self.vec_env = vec_env
        self.num_envs = len(vec_env.envs)
        self.action_space = ActionSpace()
        self.cfg = LiveDAggerConfig(
            teacher_allow_occluded_oracle=bool(allow_occluded_oracle),
            **TEACHER_PRESETS[preset],
        )

    def evaluate_fast_slice(
        self,
        scenarios: Sequence[Any],
        *,
        repeats: int = 4,
        host_timescale: float = 0.9,
        bot_difficulty: int | None = None,
        seed: int = 12345,
    ) -> dict[str, Any]:
        from cs2rl.live.dagger import compute_privileged_teacher_action
        from cs2rl.live.live_env import episode_win_score

        rng = np.random.default_rng(int(seed))
        queue = [sc for _ in range(int(repeats)) for sc in scenarios]
        rng.shuffle(queue)
        q_idx = 0

        pending_resets: dict[int, tuple[Any, Any]] = {}
        active_sc: dict[int, Any] = {}
        info_map: dict[int, dict[str, Any]] = {}
        step_counts: dict[int, int] = {}
        burst_counters: dict[int, int] = {}

        for w in range(self.num_envs):
            if q_idx >= len(queue):
                break
            sc = queue[q_idx]
            q_idx += 1
            opts: dict[str, Any] = {"scenario": sc, "host_timescale": float(host_timescale)}
            if bot_difficulty is not None:
                opts["bot_difficulty"] = int(bot_difficulty)
            pending_resets[w] = (
                sc,
                self.vec_env._reset_pool.submit(self.vec_env.envs[w].reset, options=opts),
            )

        episodes: list[dict[str, Any]] = []
        dropped_episodes = 0
        total_steps = 0
        vis_steps = 0
        novis_steps = 0
        fire_vis = 0
        fire_novis = 0
        vis_abs_dy: list[float] = []
        novis_abs_dy: list[float] = []
        t0 = time.perf_counter()

        while active_sc or pending_resets:
            wait_for_any = not active_sc
            for w in list(pending_resets.keys()):
                sc_w, fut = pending_resets[w]
                if not wait_for_any and not fut.done():
                    continue
                pending_resets.pop(w)
                _, info_w = fut.result()
                active_sc[w] = sc_w
                info_map[w] = info_w
                step_counts[w] = 0
                burst_counters[w] = 0

            if not active_sc:
                continue

            active_workers = sorted(active_sc.keys())
            actions: list[dict[str, Any]] = []
            for w in active_workers:
                inf = info_map[w]
                snap = inf.get("snapshot")
                vis = inf.get("live_vis_targets")
                act = compute_privileged_teacher_action(
                    snap,
                    vis,
                    self.action_space,
                    self.cfg,
                    ego_slot=inf.get("ego_slot"),
                    step_idx=step_counts[w],
                    burst_counter=burst_counters[w],
                )
                burst_counters[w] = int(act.get("next_burst_counter", 0))
                fired = bool(act["buttons"][7] >= 0.5)
                abs_dy = abs(float(act.get("delta_yaw", 0.0)))
                if vis is not None and bool(vis.enemy_los):
                    vis_steps += 1
                    vis_abs_dy.append(abs_dy)
                    if fired:
                        fire_vis += 1
                else:
                    novis_steps += 1
                    novis_abs_dy.append(abs_dy)
                    if fired:
                        fire_novis += 1
                actions.append(act)

            # Apply actions, wait for step pacing, and observe
            t_step0 = time.perf_counter()
            for w, act in zip(active_workers, actions, strict=True):
                self.vec_env.envs[w].apply_action_only(act)
            step_dt = float(self.vec_env.envs[active_workers[0]]._step_dt)
            rem = step_dt - (time.perf_counter() - t_step0)
            if rem > 0.0:
                time.sleep(rem)

            futs = [
                (w, self.vec_env._step_pool.submit(self.vec_env.envs[w].observe_after_action, t_step0))
                for w in active_workers
            ]
            for w, fut in futs:
                _obs, _rew, term, trunc, info = fut.result()
                total_steps += 1
                step_counts[w] += 1
                if term or trunc:
                    sc_done = active_sc.pop(w)
                    info_map.pop(w, None)
                    step_counts.pop(w, None)
                    burst_counters.pop(w, None)
                    if bool(info.get("client_dropped", False)):
                        dropped_episodes += 1
                    else:
                        episodes.append(
                            {
                                "scenario": sc_done.name,
                                "kind": sc_done.kind,
                                "ego_team": sc_done.ego_team,
                                "steps": int(info.get("episode_step", 0)),
                                "reward": float(info.get("episode_reward", 0.0)),
                                "damage": float(info.get("episode_damage", 0.0)),
                                "damage_taken": float(info.get("episode_damage_taken", 0.0)),
                                "kills": int(info.get("episode_kills", 0)),
                                "team_damage": float(info.get("episode_team_damage", 0.0)),
                                "teamkills": int(info.get("episode_teamkills", 0)),
                                "deaths": int(info.get("episode_deaths", 0)),
                                "won": info.get("ego_won_round"),
                                "win_score": episode_win_score(
                                    info.get("ego_won_round"), int(info.get("episode_deaths", 0))
                                ),
                            }
                        )
                    if q_idx < len(queue):
                        next_sc = queue[q_idx]
                        q_idx += 1
                        opts = {"scenario": next_sc, "host_timescale": float(host_timescale)}
                        if bot_difficulty is not None:
                            opts["bot_difficulty"] = int(bot_difficulty)
                        pending_resets[w] = (
                            next_sc,
                            self.vec_env._reset_pool.submit(
                                self.vec_env.envs[w].reset, options=opts
                            ),
                        )
                else:
                    info_map[w] = info

        elapsed = max(1e-6, time.perf_counter() - t0)
        return {
            "host_timescale": float(host_timescale),
            "num_episodes": len(episodes),
            "dropped_episodes": dropped_episodes,
            "total_steps": total_steps,
            "elapsed_sec": elapsed,
            "fire_p_vis": (fire_vis / vis_steps) if vis_steps else float("nan"),
            "fire_p_novis": (fire_novis / novis_steps) if novis_steps else float("nan"),
            "hm_loc_err_patches": float("nan"),
            "fire_p_teammate_only": float("nan"),
            "vis_abs_dy": vis_abs_dy,
            "novis_abs_dy": novis_abs_dy,
            "episodes": episodes,
        }


class SimTeacherEvalRunner:
    """Sim-bridge teacher runner (`sim_teacher:<path>`, `sim_scripted`, `sim_scripted:v2`)."""

    def __init__(self, vec_env: Any, ckpt_path: str | None, *, scripted_version: int = 1) -> None:
        from cs2rl.models.action_space import ActionSpace
        from cs2rl.sim.live_teacher import ScriptedSimTeacherPolicy, SimTeacherPolicy

        self.vec_env = vec_env
        self.num_envs = len(vec_env.envs)
        self._yaw_centers = np.asarray(ActionSpace().yaw_centers, dtype=np.float64)
        if ckpt_path is None:
            self.policy: Any = ScriptedSimTeacherPolicy(
                num_envs=self.num_envs, max_players=6, version=int(scripted_version)
            )
        else:
            self.policy = SimTeacherPolicy(ckpt_path, num_envs=self.num_envs)

    def evaluate_fast_slice(
        self,
        scenarios: Sequence[Any],
        *,
        repeats: int = 4,
        host_timescale: float = 0.9,
        bot_difficulty: int | None = None,
        seed: int = 12345,
    ) -> dict[str, Any]:
        from cs2rl.live.live_env import episode_win_score

        rng = np.random.default_rng(int(seed))
        queue = [sc for _ in range(int(repeats)) for sc in scenarios]
        rng.shuffle(queue)
        q_idx = 0

        pending_resets: dict[int, tuple[Any, Any]] = {}
        active_sc: dict[int, Any] = {}
        info_map: dict[int, dict[str, Any]] = {}

        for w in range(self.num_envs):
            if q_idx >= len(queue):
                break
            sc = queue[q_idx]
            q_idx += 1
            opts: dict[str, Any] = {"scenario": sc, "host_timescale": float(host_timescale)}
            if bot_difficulty is not None:
                opts["bot_difficulty"] = int(bot_difficulty)
            pending_resets[w] = (
                sc,
                self.vec_env._reset_pool.submit(self.vec_env.envs[w].reset, options=opts),
            )

        episodes: list[dict[str, Any]] = []
        dropped_episodes = 0
        total_steps = 0
        vis_steps = 0
        novis_steps = 0
        fire_vis = 0
        fire_novis = 0
        vis_abs_dy: list[float] = []
        novis_abs_dy: list[float] = []
        t0 = time.perf_counter()

        while active_sc or pending_resets:
            wait_for_any = not active_sc
            for w in list(pending_resets.keys()):
                sc_w, fut = pending_resets[w]
                if not wait_for_any and not fut.done():
                    continue
                pending_resets.pop(w)
                _, info_w = fut.result()
                active_sc[w] = sc_w
                info_map[w] = info_w
                self.policy.start_episode(w, sc_w)

            if not active_sc:
                continue

            active_workers = sorted(active_sc.keys())
            act_map = self.policy.act_batch(
                {w: (info_map[w]["snapshot"], info_map[w]["ego_slot"]) for w in active_workers}
            )
            actions = [act_map[w] for w in active_workers]
            for w, act in zip(active_workers, actions, strict=True):
                vis = info_map[w].get("live_vis_targets")
                fired = bool(act["buttons"][7] >= 0.5)
                if "delta_yaw" in act:
                    abs_dy = abs(float(act["delta_yaw"]))
                else:
                    abs_dy = abs(float(self._yaw_centers[int(act["yaw_bin"])]))
                if vis is not None and bool(vis.enemy_los):
                    vis_steps += 1
                    vis_abs_dy.append(abs_dy)
                    if fired:
                        fire_vis += 1
                else:
                    novis_steps += 1
                    novis_abs_dy.append(abs_dy)
                    if fired:
                        fire_novis += 1

            t_step0 = time.perf_counter()
            for w, act in zip(active_workers, actions, strict=True):
                self.vec_env.envs[w].apply_action_only(act)
            step_dt = float(self.vec_env.envs[active_workers[0]]._step_dt)
            rem = step_dt - (time.perf_counter() - t_step0)
            if rem > 0.0:
                time.sleep(rem)

            futs = [
                (w, self.vec_env._step_pool.submit(self.vec_env.envs[w].observe_after_action, t_step0))
                for w in active_workers
            ]
            for w, fut in futs:
                _obs, _rew, term, trunc, info = fut.result()
                total_steps += 1
                if term or trunc:
                    sc_done = active_sc.pop(w)
                    info_map.pop(w, None)
                    if bool(info.get("client_dropped", False)):
                        dropped_episodes += 1
                    else:
                        episodes.append(
                            {
                                "scenario": sc_done.name,
                                "kind": sc_done.kind,
                                "ego_team": sc_done.ego_team,
                                "steps": int(info.get("episode_step", 0)),
                                "reward": float(info.get("episode_reward", 0.0)),
                                "damage": float(info.get("episode_damage", 0.0)),
                                "damage_taken": float(info.get("episode_damage_taken", 0.0)),
                                "kills": int(info.get("episode_kills", 0)),
                                "team_damage": float(info.get("episode_team_damage", 0.0)),
                                "teamkills": int(info.get("episode_teamkills", 0)),
                                "deaths": int(info.get("episode_deaths", 0)),
                                "won": info.get("ego_won_round"),
                                "win_score": episode_win_score(
                                    info.get("ego_won_round"), int(info.get("episode_deaths", 0))
                                ),
                            }
                        )
                    if q_idx < len(queue):
                        next_sc = queue[q_idx]
                        q_idx += 1
                        opts = {"scenario": next_sc, "host_timescale": float(host_timescale)}
                        if bot_difficulty is not None:
                            opts["bot_difficulty"] = int(bot_difficulty)
                        pending_resets[w] = (
                            next_sc,
                            self.vec_env._reset_pool.submit(
                                self.vec_env.envs[w].reset, options=opts
                            ),
                        )
                else:
                    info_map[w] = info

        elapsed = max(1e-6, time.perf_counter() - t0)
        return {
            "host_timescale": float(host_timescale),
            "num_episodes": len(episodes),
            "dropped_episodes": dropped_episodes,
            "total_steps": total_steps,
            "elapsed_sec": elapsed,
            "fire_p_vis": (fire_vis / vis_steps) if vis_steps else float("nan"),
            "fire_p_novis": (fire_novis / novis_steps) if novis_steps else float("nan"),
            "hm_loc_err_patches": float("nan"),
            "fire_p_teammate_only": float("nan"),
            "vis_abs_dy": vis_abs_dy,
            "novis_abs_dy": novis_abs_dy,
            "episodes": episodes,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Interleaved A/B live CS2 policy evaluation")
    ap.add_argument(
        "--ckpt-a",
        required=True,
        help="Checkpoint A path, 'teacher', 'teacher:occluded', 'teacher:v2', 'teacher:v2:occluded', 'teacher:v2:fire73', 'teacher:v2:fire73:ontarget', 'sim_scripted', 'sim_scripted:v2', or 'sim_teacher:<path>'",
    )
    ap.add_argument(
        "--ckpt-b",
        required=True,
        help="Checkpoint B path, 'teacher', 'teacher:occluded', 'teacher:v2', 'teacher:v2:occluded', 'teacher:v2:fire73', 'teacher:v2:fire73:ontarget', 'sim_scripted', 'sim_scripted:v2', or 'sim_teacher:<path>'",
    )
    for arm in ("a", "b"):
        ap.add_argument(
            f"--aim-mode-{arm}",
            choices=["argmax", "expected"],
            default="argmax",
            help=f"Aim decoder for checkpoint arm {arm.upper()} (expected: nearest bin to the expected angle)",
        )
        ap.add_argument(
            f"--jpeg-quality-{arm}",
            type=int,
            default=None,
            help=f"JPEG round trip of arm {arm.upper()}'s RGB input at this quality (default: raw frames)",
        )
        ap.add_argument(
            f"--fire-threshold-{arm}",
            type=float,
            default=0.35,
            help=f"Fire probability threshold for checkpoint arm {arm.upper()}",
        )
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--num-workers", type=int, default=10)
    ap.add_argument("--base-bridge-port", type=int, default=27099)
    ap.add_argument("--base-display", type=int, default=10)
    ap.add_argument("--difficulties", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--repeats", type=int, default=32, help="Repeats per scenario (32*8=256 eps)")
    ap.add_argument("--block-repeats", type=int, default=4, help="Repeats per interleaved block")
    ap.add_argument("--host-timescale", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument(
        "--eval-set",
        choices=["v1", "v2", "v2.1", "long"],
        default="v1",
        help="Versioned eval scenario set (v1=FAST_EVAL, v2=EVAL_SET_V2, v2.1=EVAL_SET_V2_1, long=LONG_EVAL)",
    )
    ap.add_argument("--long", action="store_true", help="Alias for --eval-set long")
    ap.add_argument("--scenarios", nargs="*", default=None)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--game-log-dir", default=None,
                    help="log whole episodes (snapshot every step + frames) for the offline closed loop (cs2rl.live.game_log)")
    ap.add_argument("--no-game-log-video", action="store_true", help="with --game-log-dir: snapshots only, no frames")
    args = ap.parse_args()

    import torch

    from cs2rl.live.live_env import LiveCS2EnvConfig
    from cs2rl.live.ppo import OnlinePPOConfig, OnlinePPOTrainer
    from cs2rl.live.scenarios import (
        EVAL_SET_V2_1_SCENARIO_NAMES,
        EVAL_SET_V2_SCENARIO_NAMES,
        FAST_EVAL_SCENARIO_NAMES,
        LONG_EVAL_SCENARIO_NAMES,
        resolve_scenarios,
    )
    from cs2rl.live.vec_live_env import VectorizedLiveCS2Env, default_worker_specs
    from cs2rl.live.x11_bridge import X11BridgeConfig

    eval_set = "long" if args.long else str(args.eval_set)
    if args.scenarios:
        sc_names = list(args.scenarios)
        eval_set = "custom"
    elif eval_set == "v2.1":
        sc_names = list(EVAL_SET_V2_1_SCENARIO_NAMES)
    elif eval_set == "v2":
        sc_names = list(EVAL_SET_V2_SCENARIO_NAMES)
    elif eval_set == "long":
        sc_names = list(LONG_EVAL_SCENARIO_NAMES)
    else:
        sc_names = list(FAST_EVAL_SCENARIO_NAMES)
    scenarios = resolve_scenarios(sc_names)
    schedule = build_interleaved_schedule(args.repeats, args.block_repeats, args.seed)
    logger.info(
        "A/B eval [%s]: %s (%s) vs %s (%s) | %d scenarios x %d repeats (%d eps/ckpt/diff) in %d interleaved blocks | diffs=%s",
        eval_set,
        args.label_a,
        args.ckpt_a,
        args.label_b,
        args.ckpt_b,
        len(scenarios),
        args.repeats,
        len(scenarios) * args.repeats,
        len(schedule),
        args.difficulties,
    )

    specs = default_worker_specs(
        num_workers=args.num_workers,
        base_bridge_port=args.base_bridge_port,
        base_display_num=args.base_display,
    )
    env_cfg = LiveCS2EnvConfig(
        step_hz=16.0,
        host_timescale=float(args.host_timescale),
        freezetime=0,
        round_time_min=1.25 if eval_set == "long" else 0.45,
        round_restart_delay=0.35,
        terminate_on_ego_death=True,
        use_combat_scenarios=True,
        bot_difficulty=int(args.difficulties[0]),
        game_log_dir=args.game_log_dir,
        game_log_video=not args.no_game_log_video,
    )
    bridge_cfg = X11BridgeConfig(target_width=448, target_height=252, focus_window_on_reset=True)
    vec_env = VectorizedLiveCS2Env.from_worker_specs(
        specs,
        env_cfg_template=env_cfg,
        bridge_cfg_template=bridge_cfg,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _make_trainer(
        ckpt: str,
        aim_mode: str = "argmax",
        fire_threshold: float = 0.35,
        jpeg_quality: int | None = None,
    ) -> Any:
        if ckpt == "teacher":
            return TeacherEvalRunner(vec_env, preset="v1")
        if ckpt == "teacher:occluded":
            return TeacherEvalRunner(vec_env, preset="v1", allow_occluded_oracle=True)
        if ckpt == "teacher:v2":
            return TeacherEvalRunner(vec_env, preset="v2")
        if ckpt == "teacher:v2:occluded":
            return TeacherEvalRunner(vec_env, preset="v2", allow_occluded_oracle=True)
        if ckpt == "teacher:v2:fire73":
            return TeacherEvalRunner(vec_env, preset="v2-fire73")
        if ckpt == "teacher:v2:fire73:ontarget":
            return TeacherEvalRunner(vec_env, preset="v2-fire73-ontarget")
        if ckpt == "sim_scripted":
            return SimTeacherEvalRunner(vec_env, None, scripted_version=1)
        if ckpt == "sim_scripted:v2":
            return SimTeacherEvalRunner(vec_env, None, scripted_version=2)
        if ckpt == "sim_scripted:v4":
            return SimTeacherEvalRunner(vec_env, None, scripted_version=4)
        if ckpt.startswith("sim_teacher:"):
            return SimTeacherEvalRunner(vec_env, ckpt.split(":", 1)[1])
        ppo_cfg = OnlinePPOConfig(
            policy_checkpoint=ckpt,
            output_dir="runs/eval_ab_tmp",
            freeze_backbone=True,
            compile_backbone=False,
            combat_action_mask=True,
            eval_aim_deterministic=True,
            eval_fire_threshold=float(fire_threshold),
            eval_aim_mode=str(aim_mode),
            eval_jpeg_quality=jpeg_quality,
            eval_seed=int(args.seed),
        )
        return OnlinePPOTrainer(vec_env, ppo_cfg, device=device)

    trainers = {
        "A": _make_trainer(args.ckpt_a, args.aim_mode_a, args.fire_threshold_a, args.jpeg_quality_a),
        "B": _make_trainer(args.ckpt_b, args.aim_mode_b, args.fire_threshold_b, args.jpeg_quality_b),
    }

    report: dict[str, Any] = {
        "eval_set": eval_set,
        "label_a": args.label_a,
        "label_b": args.label_b,
        "ckpt_a": args.ckpt_a,
        "ckpt_b": args.ckpt_b,
        "num_workers": args.num_workers,
        "host_timescale": float(args.host_timescale),
        "seed": int(args.seed),
        "repeats": int(args.repeats),
        "block_repeats": int(args.block_repeats),
        "scenarios": [s.name for s in scenarios],
        "decoder": {
            "A": {
                "aim_mode": args.aim_mode_a,
                "fire_threshold": float(args.fire_threshold_a),
                "jpeg_quality": args.jpeg_quality_a,
            },
            "B": {
                "aim_mode": args.aim_mode_b,
                "fire_threshold": float(args.fire_threshold_b),
                "jpeg_quality": args.jpeg_quality_b,
            },
        },
        "eval_config": {
            "combat_action_mask": True,
            "eval_aim_deterministic": True,
            "eval_fire_threshold": 0.35,
            "compile_backbone": False,
        },
        "difficulties": {},
    }

    try:
        _verify_all_workers_healthy(vec_env)
        for diff in args.difficulties:
            _respawn_bots(vec_env, int(diff))
            _verify_all_workers_healthy(vec_env)

            raw_eps: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
            aux_stats: dict[str, list[dict[str, float]]] = {"A": [], "B": []}
            turn_samples: dict[str, dict[str, list[float]]] = {
                "A": {"vis": [], "novis": []},
                "B": {"vis": [], "novis": []},
            }
            total_dropped: dict[str, int] = {"A": 0, "B": 0}
            # Aim behaviour on enemy-visible frames (policy arms): weighted by frame/episode counts.
            aim_stats: dict[str, dict[str, list[float]]] = {
                arm: {"turn_toward": [], "ang_red": [], "ttfs": [], "no_shot": []} for arm in ("A", "B")
            }

            t0 = time.monotonic()
            for blk in schedule:
                b_idx = int(blk["block_idx"])
                b_reps = int(blk["repeats"])
                b_seed = int(blk["seed"])
                for arm in blk["order"]:
                    for env in vec_env.envs:
                        if env.game_log is not None:
                            env.game_log.tag = f"{arm}:{args.ckpt_a if arm == 'A' else args.ckpt_b}"
                    res = trainers[arm].evaluate_fast_slice(
                        scenarios=scenarios,
                        repeats=b_reps,
                        host_timescale=float(args.host_timescale),
                        bot_difficulty=int(diff),
                        seed=b_seed,
                    )
                    total_dropped[arm] += int(res.get("dropped_episodes", 0))
                    if "vis_abs_dy" in res:
                        turn_samples[arm]["vis"].extend(res["vis_abs_dy"])
                    if "novis_abs_dy" in res:
                        turn_samples[arm]["novis"].extend(res["novis_abs_dy"])
                    aux_stats[arm].append(
                        {
                            "fire_p_vis": float(res.get("fire_p_vis", float("nan"))),
                            "fire_p_novis": float(res.get("fire_p_novis", float("nan"))),
                            "hm_loc_err_patches": float(
                                res.get("hm_loc_err_patches", float("nan"))
                            ),
                            "fire_p_teammate_only": float(
                                res.get("fire_p_teammate_only", float("nan"))
                            ),
                            "fire_rate_vis": float(res.get("fire_rate_vis", float("nan"))),
                            "fire_rate_novis": float(res.get("fire_rate_novis", float("nan"))),
                        }
                    )
                    if "ttfs_steps" in res:
                        aim_stats[arm]["ttfs"].extend(float(x) for x in res["ttfs_steps"])
                        aim_stats[arm]["no_shot"].append(float(res.get("vis_episodes_no_shot", 0)))
                        n_vis = len(res.get("vis_abs_dy", []))
                        for key, src in (("turn_toward", "turn_toward_enemy_frac"), ("ang_red", "ang_red_vis")):
                            val = float(res.get(src, float("nan")))
                            if val == val and n_vis > 0:
                                aim_stats[arm][key].extend([val] * n_vis)
                    for ep in res.get("episodes", []):
                        ep_copy = dict(ep)
                        ep_copy["block_idx"] = b_idx
                        raw_eps[arm].append(ep_copy)
                logger.info(
                    "[d%d block %d/%d] completed %d eps/arm (elapsed=%.0fs)",
                    diff,
                    b_idx + 1,
                    len(schedule),
                    len(raw_eps["A"]),
                    time.monotonic() - t0,
                )

            ab = compute_paired_ab(raw_eps["A"], raw_eps["B"])
            ab["dropped_episodes_reported"] = dict(total_dropped)
            ab["aux_means"] = {
                arm: {
                    k: float(np.nanmean([row[k] for row in aux_stats[arm]]))
                    for k in (
                        "fire_p_vis",
                        "fire_p_novis",
                        "hm_loc_err_patches",
                        "fire_p_teammate_only",
                        "fire_rate_vis",
                        "fire_rate_novis",
                    )
                }
                for arm in ("A", "B")
            }

            def _quantiles(vals: list[float]) -> dict[str, float] | None:
                if not vals:
                    return None
                arr = np.asarray(vals, dtype=np.float64)
                p50, p75, p90, p99 = np.percentile(arr, [50, 75, 90, 99])
                return {
                    "n": int(arr.size),
                    "p50": float(p50),
                    "p75": float(p75),
                    "p90": float(p90),
                    "p99": float(p99),
                }

            turn_q = {
                arm: {
                    "vis": _quantiles(turn_samples[arm]["vis"]),
                    "novis": _quantiles(turn_samples[arm]["novis"]),
                }
                for arm in ("A", "B")
            }
            if any(turn_q[arm]["vis"] or turn_q[arm]["novis"] for arm in ("A", "B")):
                ab["turn_yaw_quantiles"] = turn_q
            aim_report: dict[str, Any] = {}
            for arm in ("A", "B"):
                st = aim_stats[arm]
                if not st["ttfs"] and not st["no_shot"]:
                    continue
                n_shot = len(st["ttfs"])
                n_vis_eps = n_shot + int(sum(st["no_shot"]))
                aim_report[arm] = {
                    "turn_toward_enemy_frac": float(np.mean(st["turn_toward"])) if st["turn_toward"] else None,
                    "ang_red_vis": float(np.mean(st["ang_red"])) if st["ang_red"] else None,
                    # Game seconds assume the nominal 16 steps per game second; check the timing report.
                    "ttfs_sec_quantiles": _quantiles([x / 16.0 for x in st["ttfs"]]),
                    "episodes_enemy_seen": n_vis_eps,
                    "frac_enemy_seen_without_shot": (
                        float(sum(st["no_shot"])) / n_vis_eps if n_vis_eps else None
                    ),
                    # Share of steps whose sent yaw turn is exactly zero (the zero-yaw bin).
                    "zero_yaw_frac_vis": (
                        float(np.mean(np.asarray(turn_samples[arm]["vis"]) == 0.0))
                        if turn_samples[arm]["vis"]
                        else None
                    ),
                    "zero_yaw_frac_novis": (
                        float(np.mean(np.asarray(turn_samples[arm]["novis"]) == 0.0))
                        if turn_samples[arm]["novis"]
                        else None
                    ),
                }
            if aim_report:
                ab["aim_behaviour"] = aim_report
            report["difficulties"][f"d{diff}"] = ab

            oa = ab["a"]["overall"]
            ob = ab["b"]["overall"]
            po = ab["paired_overall"]
            logger.info(
                "[A/B d%d] %s: dmg=%.1f+/-%.1f k=%.3f win=%.3f+/-%.3f (n=%d) tk=%.3f tdmg=%.2f fv=%.3f fn=%.4f hm=%.3f | "
                "%s: dmg=%.1f+/-%.1f k=%.3f win=%.3f+/-%.3f (n=%d) tk=%.3f tdmg=%.2f fv=%.3f fn=%.4f hm=%.3f",
                diff,
                args.label_a,
                oa["damage"],
                oa["damage_se"],
                oa["kills"],
                oa["win"],
                oa["win_se"],
                oa["win_n"],
                oa["teamkills"],
                oa["team_damage"],
                ab["aux_means"]["A"]["fire_p_vis"],
                ab["aux_means"]["A"]["fire_p_novis"],
                ab["aux_means"]["A"]["hm_loc_err_patches"],
                args.label_b,
                ob["damage"],
                ob["damage_se"],
                ob["kills"],
                ob["win"],
                ob["win_se"],
                ob["win_n"],
                ob["teamkills"],
                ob["team_damage"],
                ab["aux_means"]["B"]["fire_p_vis"],
                ab["aux_means"]["B"]["fire_p_novis"],
                ab["aux_means"]["B"]["hm_loc_err_patches"],
            )
            logger.info(
                "[A-B d%d] dmg_diff=%+.2f+/-%.2f (z=%+.2f, %s, n=%d) | win_diff=%+.3f+/-%.3f (z=%+.2f, %s, n=%d) | dropped=(A:%d, B:%d)",
                diff,
                po["damage"]["diff"],
                po["damage"]["se"],
                po["damage"]["z"],
                po["damage"]["verdict"],
                po["damage"]["n_pairs"],
                po["win_paired"]["diff"],
                po["win_paired"]["se"],
                po["win_paired"]["z"],
                po["win_paired"]["verdict"],
                po["win_paired"]["n_pairs"],
                total_dropped["A"] + ab["discarded_a"],
                total_dropped["B"] + ab["discarded_b"],
            )
            pps = ab["paired_per_scenario"]
            n_sc = len(pps)
            logger.info(
                "[Per-scenario d%d] (%d scenarios tested; per-scenario z is nominal, not multiple-testing adjusted)",
                diff,
                n_sc,
            )
            for sc_name, sc_pair in pps.items():
                sa = ab["a"]["per_scenario"].get(sc_name, {})
                sb = ab["b"]["per_scenario"].get(sc_name, {})
                logger.info(
                    "  %-28s | A: dmg=%5.1f win=%.2f dth=%.2f st=%4.0f | B: dmg=%5.1f win=%.2f dth=%.2f st=%4.0f | "
                    "dmg_diff=%+6.1f+/-%4.1f (z=%+5.2f) | win_diff=%+.2f+/-%.2f (z=%+5.2f) [n=%d]",
                    sc_name,
                    sa.get("damage", float("nan")),
                    sa.get("win", float("nan")),
                    sa.get("deaths", float("nan")),
                    sa.get("steps", float("nan")),
                    sb.get("damage", float("nan")),
                    sb.get("win", float("nan")),
                    sb.get("deaths", float("nan")),
                    sb.get("steps", float("nan")),
                    sc_pair["damage"]["diff"],
                    sc_pair["damage"]["se"],
                    sc_pair["damage"]["z"],
                    sc_pair["win_paired"]["diff"],
                    sc_pair["win_paired"]["se"],
                    sc_pair["win_paired"]["z"],
                    sc_pair["n_pairs"],
                )
    finally:
        vec_env.close()

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved A/B report to %s", out_path)


if __name__ == "__main__":
    main()
