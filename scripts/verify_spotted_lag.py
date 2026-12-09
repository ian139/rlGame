#!/usr/bin/env python3
"""Verify CS2 spotted_by_slots lag against 9-point geometric sim-LOS and aux heatmap predictions.

Runs a short live rollout across the CS2 worker fleet, checks steps 0..8 and post-step-8
re-peek transitions where an enemy is in the 16:9 view frustum with clear 9-point collision-mesh
line of sight while `spotted_by_slots` is still False, evaluates the policy's aux enemy heatmap
on those frames, and saves annotated PNG examples.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from cs2rl.live.live_env import LiveCS2EnvConfig
from cs2rl.live.ppo import OnlinePPOConfig, OnlinePPOTrainer
from cs2rl.live.protocol import (
    LivePlayerState,
    project_visible_enemies,
    select_ego_player,
)
from cs2rl.live.scenarios import FAST_EVAL_SCENARIO_NAMES, resolve_scenarios
from cs2rl.live.vec_live_env import VectorizedLiveCS2Env, default_worker_specs
from cs2rl.live.x11_bridge import X11BridgeConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("verify_spotted_lag")

_CS2_EYE_STAND = 64.0
_CS2_EYE_DUCK_DELTA = 18.0
_EDGE_OFFSETS: tuple[tuple[int, float], ...] = (
    (1, 12.0),
    (1, -12.0),
    (0, 8.0),
    (0, -8.0),
    (2, 12.0),
    (2, -12.0),
)


class SimLOSChecker:
    """9-point geometric line-of-sight checker matching fast-sim (5e1095d)."""

    def __init__(self, collision_path: str | None = None) -> None:
        import cs2rl_sim_core as core

        from cs2rl.sim.assets import load_collision_mesh

        mesh = load_collision_mesh(collision_path)
        scen_meta = np.array([[3, 100, 2]], dtype=np.int32)
        spawns = np.zeros((1, 2, 8), dtype=np.float32)
        spawns[0, 0] = [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0, 100.0]
        spawns[0, 1] = [2.0, 100.0, 0.0, 0.0, 180.0, 0.0, 7.0, 100.0]
        self._core = core.SimCore(
            np.ascontiguousarray(mesh.triangles, dtype=np.float32),
            np.ascontiguousarray(mesh.flags, dtype=np.uint8),
            scen_meta,
            spawns,
            1,
            2,
            0,
        )
        self._mask = int(core.BLOCK_VISION)
        self._a = np.empty((9, 3), dtype=np.float32)
        self._b = np.empty((9, 3), dtype=np.float32)
        self._out = np.empty(9, dtype=np.uint8)

    def has_los(self, ego: LivePlayerState, enemy: LivePlayerState) -> tuple[bool, int]:
        """Return `(clear, num_clear_pts)` across the 9 body points (head/chest/knee + edges)."""
        ego_dk = max(0.0, min(1.0, float(ego.duck_amount)))
        eye_x = float(ego.pos_x)
        eye_y = float(ego.pos_y)
        eye_z = float(ego.pos_z) + _CS2_EYE_STAND - _CS2_EYE_DUCK_DELTA * ego_dk

        dk = max(0.0, min(1.0, float(enemy.duck_amount)))
        ex = float(enemy.pos_x)
        ey = float(enemy.pos_y)
        ez = float(enemy.pos_z)
        pts = [
            (ex, ey, ez + 62.0 - 18.0 * dk),  # head
            (ex, ey, ez + 44.0 - 12.0 * dk),  # chest
            (ex, ey, ez + 20.0 - 4.0 * dk),   # knee
        ]

        dx = ex - eye_x
        dy = ey - eye_y
        horiz = math.hypot(dx, dy)
        if horiz > 1.0:
            sx, sy = -dy / horiz, dx / horiz
        else:
            sx, sy = 0.0, 1.0

        self._a[:, 0] = eye_x
        self._a[:, 1] = eye_y
        self._a[:, 2] = eye_z
        for i, p in enumerate(pts):
            self._b[i] = p
        for j, (k, off) in enumerate(_EDGE_OFFSETS, start=3):
            px, py, pz = pts[k]
            self._b[j] = (px + sx * off, py + sy * off, pz)

        self._core.occluded(self._a, self._b, self._mask, self._out)
        clear_pts = int(np.sum(self._out == 0))
        return (clear_pts > 0, clear_pts)


def _save_annotated_example(
    rgb: np.ndarray,
    hm_probs: np.ndarray,
    gt_cell: tuple[int, int],
    pred_cell: tuple[int, int],
    caption: str,
    out_path: Path,
) -> None:
    """Save side-by-side raw RGB + aux heatmap overlay with enemy/peak markers."""
    h, w, _ = rgb.shape
    raw_img = Image.fromarray(rgb.astype(np.uint8))

    # Build red-yellow heatmap overlay upsampled to (w, h)
    hm_norm = np.clip(hm_probs, 0.0, 1.0)
    hm_img = Image.fromarray((hm_norm * 255.0).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    hm_arr = np.asarray(hm_img, dtype=np.float32) / 255.0
    overlay = rgb.astype(np.float32).copy()
    alpha = 0.55 * hm_arr[..., None]
    heat_rgb = np.zeros_like(overlay)
    heat_rgb[..., 0] = 255.0
    heat_rgb[..., 1] = 220.0 * hm_arr
    overlay = overlay * (1.0 - alpha) + heat_rgb * alpha
    over_img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))

    banner_h = 26
    canvas = Image.new("RGB", (w * 2 + 4, h + banner_h), (18, 18, 22))
    canvas.paste(raw_img, (0, banner_h))
    canvas.paste(over_img, (w + 4, banner_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), caption, fill=(240, 240, 240))

    gh, gw = hm_probs.shape
    gx = (gt_cell[1] + 0.5) * (w / gw)
    gy = (gt_cell[0] + 0.5) * (h / gh) + banner_h
    px = (pred_cell[1] + 0.5) * (w / gw) + w + 4
    py = (pred_cell[0] + 0.5) * (h / gh) + banner_h

    # Green box on raw frame around projected enemy cell
    r = 10
    draw.rectangle([gx - r, gy - r, gx + r, gy + r], outline=(0, 255, 80), width=2)
    # Green box + cyan circle on overlay frame (gt vs aux heatmap peak)
    draw.rectangle([gx + w + 4 - r, gy - r, gx + w + 4 + r, gy + r], outline=(0, 255, 80), width=2)
    draw.ellipse([px - 8, py - 8, px + 8, py + 8], outline=(0, 220, 255), width=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify spotted_by_slots lag vs 9-pt sim-LOS")
    ap.add_argument("--ckpt", required=True, help="Policy checkpoint (e.g. runs/live_dagger_v6c/best.pt)")
    ap.add_argument("--num-workers", type=int, default=10)
    ap.add_argument("--base-bridge-port", type=int, default=27099)
    ap.add_argument("--base-display", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--host-timescale", type=float, default=0.9)
    ap.add_argument("--output-dir", default="runs/spotted_lag_check")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    los_checker = SimLOSChecker()
    scenarios = resolve_scenarios(list(FAST_EVAL_SCENARIO_NAMES))
    specs = default_worker_specs(
        num_workers=args.num_workers,
        base_bridge_port=args.base_bridge_port,
        base_display_num=args.base_display,
    )
    env_cfg = LiveCS2EnvConfig(
        step_hz=16.0,
        host_timescale=float(args.host_timescale),
        freezetime=0,
        round_time_min=0.45,
        round_restart_delay=0.35,
        terminate_on_ego_death=True,
        use_combat_scenarios=True,
        bot_difficulty=0,
    )
    bridge_cfg = X11BridgeConfig(target_width=448, target_height=252, focus_window_on_reset=True)
    vec_env = VectorizedLiveCS2Env.from_worker_specs(
        specs,
        env_cfg_template=env_cfg,
        bridge_cfg_template=bridge_cfg,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ppo_cfg = OnlinePPOConfig(
        policy_checkpoint=args.ckpt,
        output_dir=str(out_dir / "tmp_ppo"),
        freeze_backbone=True,
        compile_backbone=False,
        combat_action_mask=True,
        eval_aim_deterministic=True,
        eval_fire_threshold=0.35,
    )
    trainer = OnlinePPOTrainer(vec_env, ppo_cfg, device=device)
    trainer.policy.eval()

    n_envs = len(vec_env.envs)
    sc_queue = [scenarios[i % len(scenarios)] for i in range(args.episodes)]
    next_sc_idx = 0

    def _next_sc():
        nonlocal next_sc_idx
        sc = sc_queue[next_sc_idx % len(sc_queue)]
        next_sc_idx += 1
        return sc

    # Stats
    early_by_step: dict[int, dict[str, int]] = {
        s: {"sim_los_in_frustum": 0, "spotted_false": 0, "spotted_true": 0, "hm_peaks_on_enemy": 0}
        for s in range(9)
    }
    repeek_stats = {
        "sim_los_in_frustum": 0,
        "spotted_false": 0,
        "spotted_true": 0,
        "hm_peaks_on_enemy": 0,
    }
    all_lagged_hm_max: list[float] = []
    all_lagged_hm_at_enemy: list[float] = []
    all_lagged_cell_err: list[float] = []

    saved_early: list[dict[str, Any]] = []
    saved_repeek: list[dict[str, Any]] = []

    obs_list: list[dict[str, Any]] = []
    info_list: list[dict[str, Any]] = []
    futs = [
        vec_env._reset_pool.submit(
            vec_env.envs[i].reset,
            options={"scenario": _next_sc(), "host_timescale": float(args.host_timescale)},
        )
        for i in range(n_envs)
    ]
    for f in futs:
        o_i, inf_i = f.result()
        obs_list.append(o_i)
        info_list.append(inf_i)
    for i in range(n_envs):
        trainer._reset_stream_context(i)
    ep_steps = [0] * n_envs
    ep_id = list(range(n_envs))
    next_ep_id = n_envs
    completed_eps = 0
    # Per-env per-enemy-slot tracking for re-peeks:
    # prev_sim_los[env_idx][slot] = bool, repeek_window[env_idx][slot] = steps since False->True
    prev_sim_los: list[dict[int, bool]] = [{} for _ in range(n_envs)]
    repeek_window: list[dict[int, int]] = [{} for _ in range(n_envs)]
    saved_for_ep: set[int] = set()

    try:
        while completed_eps < args.episodes:
            # Run policy forward via trainer._act_batched to get exact eval actions + aux heatmap
            with torch.no_grad():
                actions, _, _, _ = trainer._act_batched(
                    list(range(n_envs)), obs_list, eval_mode=True
                )
                hm_logits_batch = trainer._last_hm_logits
                assert hm_logits_batch is not None, "Policy did not produce aux heatmap logits"

            # Inspect current step (before stepping)
            for i in range(n_envs):
                info = info_list[i]
                snap = info.get("snapshot")
                if snap is None:
                    continue
                ego = select_ego_player(snap, ego_slot=info.get("ego_slot"))
                if ego is None or not ego.player_alive:
                    continue

                step = ep_steps[i]
                hm_probs = torch.sigmoid(hm_logits_batch[i].float()).cpu().numpy()  # [18, 32]
                hm_max = float(hm_probs.max())
                pred_idx = int(np.argmax(hm_probs))
                pred_cell = (pred_idx // hm_probs.shape[1], pred_idx % hm_probs.shape[1])

                # Check every alive enemy
                best_lag_enemy = None
                for p in snap.players:
                    if not p.player_alive or p.team_num not in (2, 3) or p.team_num == ego.team_num:
                        continue
                    sim_ok, clear_pts = los_checker.has_los(ego, p)
                    was_ok = prev_sim_los[i].get(p.slot, False)
                    prev_sim_los[i][p.slot] = sim_ok
                    if step > 8:
                        if sim_ok and not was_ok:
                            repeek_window[i][p.slot] = 0
                        elif sim_ok and p.slot in repeek_window[i]:
                            repeek_window[i][p.slot] += 1
                        else:
                            repeek_window[i].pop(p.slot, None)

                    if not sim_ok:
                        continue

                    # Verify this specific enemy projects onto the 16:9 screen
                    single_snap = type(snap)(
                        tick=snap.tick,
                        map_name=snap.map_name,
                        round_idx=snap.round_idx,
                        round_phase=snap.round_phase,
                        ct_score=snap.ct_score,
                        t_score=snap.t_score,
                        scenario_name=snap.scenario_name,
                        players=[ego, p],
                        events=[],
                    )
                    pv = project_visible_enemies(
                        single_snap, ego_player=ego, require_spotted=False, aim_height="chest"
                    )
                    if not pv.enemy_los:
                        continue

                    is_spotted = ego.slot >= 0 and (ego.slot in p.spotted_by_slots)
                    gt_idx = int(np.argmax(pv.heatmap))
                    gt_cell = (gt_idx // pv.heatmap.shape[1], gt_idx % pv.heatmap.shape[1])
                    cell_err = math.hypot(pred_cell[0] - gt_cell[0], pred_cell[1] - gt_cell[1])
                    hm_at_enemy = float(hm_probs[gt_cell[0], gt_cell[1]])
                    hm_peak_hit = bool(hm_max >= 0.25 and cell_err <= 2.5)
                    ang = math.hypot(pv.target_delta_pitch, pv.target_delta_yaw)
                    dist = float(pv.nearest_visible_dist)

                    is_repeek = step > 8 and p.slot in repeek_window[i] and repeek_window[i][p.slot] <= 8
                    if step <= 8:
                        bucket = early_by_step[step]
                        bucket["sim_los_in_frustum"] += 1
                        if is_spotted:
                            bucket["spotted_true"] += 1
                        else:
                            bucket["spotted_false"] += 1
                            if hm_peak_hit:
                                bucket["hm_peaks_on_enemy"] += 1
                            all_lagged_hm_max.append(hm_max)
                            all_lagged_hm_at_enemy.append(hm_at_enemy)
                            all_lagged_cell_err.append(cell_err)
                            if best_lag_enemy is None or ang < best_lag_enemy["ang"]:
                                best_lag_enemy = {
                                    "kind": "early",
                                    "step": step,
                                    "scenario": str(info.get("scenario_name", "")),
                                    "dist": dist,
                                    "ang": ang,
                                    "clear_pts": clear_pts,
                                    "gt_cell": gt_cell,
                                    "pred_cell": pred_cell,
                                    "hm_max": hm_max,
                                    "hm_at_enemy": hm_at_enemy,
                                    "cell_err": cell_err,
                                    "hm_peak_hit": hm_peak_hit,
                                }
                    elif is_repeek:
                        repeek_stats["sim_los_in_frustum"] += 1
                        if is_spotted:
                            repeek_stats["spotted_true"] += 1
                        else:
                            repeek_stats["spotted_false"] += 1
                            if hm_peak_hit:
                                repeek_stats["hm_peaks_on_enemy"] += 1
                            all_lagged_hm_max.append(hm_max)
                            all_lagged_hm_at_enemy.append(hm_at_enemy)
                            all_lagged_cell_err.append(cell_err)
                            if best_lag_enemy is None or ang < best_lag_enemy["ang"]:
                                best_lag_enemy = {
                                    "kind": "repeek",
                                    "step": step,
                                    "scenario": str(info.get("scenario_name", "")),
                                    "dist": dist,
                                    "ang": ang,
                                    "clear_pts": clear_pts,
                                    "gt_cell": gt_cell,
                                    "pred_cell": pred_cell,
                                    "hm_max": hm_max,
                                    "hm_at_enemy": hm_at_enemy,
                                    "cell_err": cell_err,
                                    "hm_peak_hit": hm_peak_hit,
                                }

                if best_lag_enemy is not None and ep_id[i] not in saved_for_ep:
                    target_list = saved_early if best_lag_enemy["kind"] == "early" else saved_repeek
                    if len(target_list) < 4 and best_lag_enemy["clear_pts"] >= 4 and best_lag_enemy["ang"] <= 25.0:
                        rgb = obs_list[i]["rgb"]
                        fname = f"{best_lag_enemy['kind']}_{len(target_list)+1}_{best_lag_enemy['scenario']}_s{best_lag_enemy['step']}.png"
                        fpath = out_dir / fname
                        cap = (
                            f"{best_lag_enemy['kind'].upper()} | {best_lag_enemy['scenario']} | "
                            f"step={best_lag_enemy['step']} | spotted=0 sim_los=1 ({best_lag_enemy['clear_pts']}/9) | "
                            f"dist={best_lag_enemy['dist']:.0f}u ang={best_lag_enemy['ang']:.1f}deg | "
                            f"hm_max={best_lag_enemy['hm_max']:.2f} err={best_lag_enemy['cell_err']:.1f}c"
                        )
                        _save_annotated_example(
                            rgb,
                            hm_probs,
                            best_lag_enemy["gt_cell"],
                            best_lag_enemy["pred_cell"],
                            cap,
                            fpath,
                        )
                        best_lag_enemy["path"] = str(fpath)
                        target_list.append(best_lag_enemy)
                        saved_for_ep.add(ep_id[i])

            t_step0 = time.perf_counter()
            for i in range(n_envs):
                vec_env.envs[i].apply_action_only(actions[i])
            rem = float(vec_env.envs[0]._step_dt) - (time.perf_counter() - t_step0)
            if rem > 0.0:
                time.sleep(rem)
            step_futs = [
                vec_env._step_pool.submit(vec_env.envs[i].observe_after_action, t_step0)
                for i in range(n_envs)
            ]
            next_obs = []
            next_infos = []
            terms = []
            truncs = []
            for f in step_futs:
                o_i, _r_i, te_i, tr_i, inf_i = f.result()
                next_obs.append(o_i)
                terms.append(te_i)
                truncs.append(tr_i)
                next_infos.append(inf_i)
            obs_list = next_obs
            info_list = next_infos
            for i in range(n_envs):
                ep_steps[i] += 1
                if terms[i] or truncs[i]:
                    completed_eps += 1
                    ep_steps[i] = 0
                    ep_id[i] = next_ep_id
                    next_ep_id += 1
                    prev_sim_los[i].clear()
                    repeek_window[i].clear()
                    trainer._reset_stream_context(i)
                    if completed_eps < args.episodes:
                        o_i, inf_i = vec_env.envs[i].reset(
                            options={"scenario": _next_sc(), "host_timescale": float(args.host_timescale)}
                        )
                        obs_list[i] = o_i
                        info_list[i] = inf_i
    finally:
        vec_env.close()

    early_tot = sum(v["sim_los_in_frustum"] for v in early_by_step.values())
    early_unspotted = sum(v["spotted_false"] for v in early_by_step.values())
    early_hm_hits = sum(v["hm_peaks_on_enemy"] for v in early_by_step.values())

    summary = {
        "episodes_completed": completed_eps,
        "early_steps_0_to_8": {
            "total_sim_los_in_frustum": early_tot,
            "spotted_false": early_unspotted,
            "spotted_false_rate": (early_unspotted / early_tot) if early_tot else 0.0,
            "hm_peaks_on_enemy_when_unspotted": early_hm_hits,
            "hm_peak_rate_when_unspotted": (early_hm_hits / early_unspotted) if early_unspotted else 0.0,
            "by_step": early_by_step,
        },
        "repeek_after_step_8": {
            **repeek_stats,
            "spotted_false_rate": (
                repeek_stats["spotted_false"] / repeek_stats["sim_los_in_frustum"]
                if repeek_stats["sim_los_in_frustum"]
                else 0.0
            ),
            "hm_peak_rate_when_unspotted": (
                repeek_stats["hm_peaks_on_enemy"] / repeek_stats["spotted_false"]
                if repeek_stats["spotted_false"]
                else 0.0
            ),
        },
        "all_lagged_frames_aux_heatmap": {
            "count": len(all_lagged_hm_max),
            "mean_hm_max": float(np.mean(all_lagged_hm_max)) if all_lagged_hm_max else 0.0,
            "mean_hm_at_enemy": float(np.mean(all_lagged_hm_at_enemy)) if all_lagged_hm_at_enemy else 0.0,
            "mean_cell_err": float(np.mean(all_lagged_cell_err)) if all_lagged_cell_err else 0.0,
        },
        "saved_early_examples": saved_early,
        "saved_repeek_examples": saved_repeek,
    }
    json_path = out_dir / "spotted_lag_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))
    logger.info(
        "Early steps 0..8: %d/%d (%.1f%%) sim-LOS in-frustum frames had spotted=False; aux heatmap peaked on enemy in %d/%d (%.1f%%).",
        early_unspotted,
        early_tot,
        100.0 * summary["early_steps_0_to_8"]["spotted_false_rate"],
        early_hm_hits,
        early_unspotted,
        100.0 * summary["early_steps_0_to_8"]["hm_peak_rate_when_unspotted"],
    )
    logger.info(
        "Re-peek (step > 8): %d/%d (%.1f%%) sim-LOS in-frustum frames had spotted=False; aux heatmap peaked on enemy in %d/%d (%.1f%%).",
        repeek_stats["spotted_false"],
        repeek_stats["sim_los_in_frustum"],
        100.0 * summary["repeek_after_step_8"]["spotted_false_rate"],
        repeek_stats["hm_peaks_on_enemy"],
        repeek_stats["spotted_false"],
        100.0 * summary["repeek_after_step_8"]["hm_peak_rate_when_unspotted"],
    )
    logger.info("Saved summary to %s and %d+%d example PNGs.", json_path, len(saved_early), len(saved_repeek))


if __name__ == "__main__":
    main()
