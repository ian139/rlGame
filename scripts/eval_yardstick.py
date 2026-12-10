"""Common held-out yardstick evaluator for Stage 2 visual policies (prev-action disabled).

Map-agnostic: scores any checkpoint (plus persistence and unigram baselines) on a fixed
packed shard directory, reporting aim, fire/duel skill, movement, and human-likeness
turn-speed / reaction-time reference distributions with per-window SE.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cs2rl.data.pack import PackedShardDataset, scenario_to_category
from cs2rl.data.schema import BUTTON_INDEX
from cs2rl.models.action_space import ActionSpace
from cs2rl.train.train_policy import load_policy_checkpoint

WASD_INDICES = (
    BUTTON_INDEX["forward"],
    BUTTON_INDEX["back"],
    BUTTON_INDEX["left"],
    BUTTON_INDEX["right"],
)
MOD_INDICES = (
    BUTTON_INDEX["jump"],
    BUTTON_INDEX["duck"],
    BUTTON_INDEX["walk"],
)
FIRE_IDX = BUTTON_INDEX["fire"]

# Standard CS2 16:9 Hor+ FOV (verified on 10k cameras.parquet: fx=0.75, fy=1.3333).
HFOV_DEG = 106.2602047
VFOV_DEG = 73.7397953


def _mean_se(values: list[float]) -> tuple[float | None, float | None, int]:
    arr = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=np.float64)
    n = int(len(arr))
    if n == 0:
        return None, None, 0
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return mean, se, n


def _f1_from_counts(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def _bootstrap_ratio_se(
    num_per_win: list[float],
    den_per_win: list[float],
    *,
    n_boot: int = 400,
    seed: int = 0,
) -> tuple[float | None, float | None, float]:
    nums = np.asarray(num_per_win, dtype=np.float64)
    dens = np.asarray(den_per_win, dtype=np.float64)
    total_den = float(dens.sum())
    if len(nums) == 0 or total_den <= 0.0:
        return None, None, 0.0
    point = float(nums.sum() / total_den)
    if len(nums) < 2:
        return point, 0.0, total_den
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(nums), size=(n_boot, len(nums)))
    b_den = dens[idx].sum(axis=1)
    valid = b_den > 0.0
    if not valid.any():
        return point, 0.0, total_den
    b_est = nums[idx].sum(axis=1)[valid] / b_den[valid]
    return point, float(b_est.std(ddof=1)), total_den


def _bootstrap_f1_se(
    tp_per_win: list[float],
    fp_per_win: list[float],
    fn_per_win: list[float],
    *,
    n_boot: int = 400,
    seed: int = 0,
) -> dict[str, Any]:
    tps = np.asarray(tp_per_win, dtype=np.float64)
    fps = np.asarray(fp_per_win, dtype=np.float64)
    fns = np.asarray(fn_per_win, dtype=np.float64)
    prec, rec, f1 = _f1_from_counts(float(tps.sum()), float(fps.sum()), float(fns.sum()))
    if len(tps) < 2:
        return {"precision": prec, "recall": rec, "f1": f1, "f1_se": 0.0, "support": float((tps + fns).sum())}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tps), size=(n_boot, len(tps)))
    btp = tps[idx].sum(axis=1)
    bfp = fps[idx].sum(axis=1)
    bfn = fns[idx].sum(axis=1)
    denom = 2.0 * btp + bfp + bfn
    bf1 = np.where(denom > 0.0, 2.0 * btp / np.maximum(denom, 1e-12), 0.0)
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "f1_se": float(bf1.std(ddof=1)),
        "support": float((tps + fns).sum()),
    }


def _score_window(
    *,
    pred_dp: np.ndarray,
    pred_dy: np.ndarray,
    pred_btn: np.ndarray,
    gt_dp: np.ndarray,
    gt_dy: np.ndarray,
    gt_btn: np.ndarray,
    valid: np.ndarray,
    vis_boxes: np.ndarray,
    vis_box_valid: np.ndarray,
    vis_enemy_visible: np.ndarray,
    vis_annotated: np.ndarray,
    is_duel_scenario: bool,
    fps: float = 16.0,
) -> dict[str, Any]:
    """Compute per-window sufficient statistics for all yardstick metrics."""
    t_len = len(valid)
    v = valid.astype(bool)
    v_cnt = float(v.sum())

    # Mouse MAE
    pitch_ae_sum = float(np.abs(pred_dp[v] - gt_dp[v]).sum()) if v_cnt > 0 else 0.0
    yaw_ae_sum = float(np.abs(pred_dy[v] - gt_dy[v]).sum()) if v_cnt > 0 else 0.0

    # WASD and modifier button counts
    wasd_p = pred_btn[v][:, WASD_INDICES] >= 0.5
    wasd_g = gt_btn[v][:, WASD_INDICES] >= 0.5
    wasd_tp = float((wasd_p & wasd_g).sum())
    wasd_fp = float((wasd_p & ~wasd_g).sum())
    wasd_fn = float((~wasd_p & wasd_g).sum())

    mod_p = pred_btn[v][:, MOD_INDICES] >= 0.5
    mod_g = gt_btn[v][:, MOD_INDICES] >= 0.5
    mod_tp = float((mod_p & mod_g).sum())
    mod_fp = float((mod_p & ~mod_g).sum())
    mod_fn = float((~mod_p & mod_g).sum())

    # Visibility-gated aim & duel fire metrics
    active_enemy = vis_box_valid & vis_enemy_visible & (vis_boxes[..., 2] > vis_boxes[..., 0]) & (vis_boxes[..., 3] > vis_boxes[..., 1])
    any_enemy_vis = active_enemy.any(axis=-1) & vis_annotated & v

    # Crosshair on visible enemy box at (0.5, 0.5)
    on_ch = (
        active_enemy
        & (vis_boxes[..., 0] <= 0.5)
        & (0.5 <= vis_boxes[..., 2])
        & (vis_boxes[..., 1] <= 0.5)
        & (0.5 <= vis_boxes[..., 3])
    ).any(axis=-1) & vis_annotated & v

    # Duel fire F1 (on duel scenario OR enemy visible frames)
    duel_mask = v & (any_enemy_vis | is_duel_scenario)
    fire_p = pred_btn[:, FIRE_IDX] >= 0.5
    fire_g = gt_btn[:, FIRE_IDX] >= 0.5
    df_tp = float((fire_p[duel_mask] & fire_g[duel_mask]).sum())
    df_fp = float((fire_p[duel_mask] & ~fire_g[duel_mask]).sum())
    df_fn = float((~fire_p[duel_mask] & fire_g[duel_mask]).sum())

    # Fire-on-visible-enemy precision: among frames where model predicts fire (and annotated), how often crosshair is on visible enemy
    fire_ann = fire_p & vis_annotated & v
    fire_on_vis_num = float((fire_ann & on_ch).sum())
    fire_on_vis_den = float(fire_ann.sum())

    # Aim: target_dir_acc, aim_on_bbox, and angle_reduce_rate (> 1 deg off) on enemy-visible frames
    tdir_num = 0.0
    tdir_den = 0.0
    aob_num = 0.0
    aob_den = 0.0
    ang_red_num = 0.0
    ang_red_den = 0.0
    for t in np.nonzero(any_enemy_vis)[0]:
        slots = np.nonzero(active_enemy[t])[0]
        if len(slots) == 0:
            continue
        b = vis_boxes[t, slots]  # (K, 4)
        cx = 0.5 * (b[:, 0] + b[:, 2])
        cy = 0.5 * (b[:, 1] + b[:, 3])
        dx = cx - 0.5
        dy = cy - 0.5
        dist = np.hypot(dx, dy)
        nearest = int(np.argmin(dist))
        # Target direction accuracy when enemy is at least 0.02 off-center
        if dist[nearest] >= 0.02:
            tdir_den += 1.0
            # Source engine: +yaw turns left (-x), +pitch looks down (+y)
            dot = (-float(pred_dy[t])) * float(dx[nearest]) + float(pred_dp[t]) * float(dy[nearest])
            if dot > 0.0:
                tdir_num += 1.0

        # Angle reduction rate when nearest visible enemy is > 1.0 deg off-center
        err_x_deg = float(dx[nearest]) * HFOV_DEG
        err_y_deg = float(dy[nearest]) * VFOV_DEG
        ang_before = math.hypot(err_x_deg, err_y_deg)
        if ang_before > 1.0:
            ang_red_den += 1.0
            # Crosshair moves by (-pred_dy, +pred_dp) in image degrees
            ang_after = math.hypot(err_x_deg + float(pred_dy[t]), err_y_deg - float(pred_dp[t]))
            if ang_after < ang_before - 1e-6:
                ang_red_num += 1.0

        # Aim-on-bbox after applying predicted (delta_yaw, delta_pitch) from center (0.5, 0.5)
        aob_den += 1.0
        new_x = 0.5 - float(pred_dy[t]) / HFOV_DEG
        new_y = 0.5 + float(pred_dp[t]) / VFOV_DEG
        inside = (b[:, 0] <= new_x) & (new_x <= b[:, 2]) & (b[:, 1] <= new_y) & (new_y <= b[:, 3])
        if inside.any():
            aob_num += 1.0

    # Time to first shot (from first enemy-visible frame in the window to first predicted fire at or after it)
    ttfs_sec: float | None = None
    had_vis_onset = False
    vis_idxs = np.nonzero(any_enemy_vis)[0]
    if len(vis_idxs) > 0:
        t_vis = int(vis_idxs[0])
        had_vis_onset = True
        fire_after = np.nonzero(fire_p[t_vis:] & v[t_vis:])[0]
        if len(fire_after) > 0:
            ttfs_sec = float(fire_after[0]) / float(fps)

    return {
        "valid_frames": v_cnt,
        "pitch_ae_sum": pitch_ae_sum,
        "yaw_ae_sum": yaw_ae_sum,
        "wasd_tp": wasd_tp,
        "wasd_fp": wasd_fp,
        "wasd_fn": wasd_fn,
        "mod_tp": mod_tp,
        "mod_fp": mod_fp,
        "mod_fn": mod_fn,
        "duel_fire_tp": df_tp,
        "duel_fire_fp": df_fp,
        "duel_fire_fn": df_fn,
        "fire_on_vis_num": fire_on_vis_num,
        "fire_on_vis_den": fire_on_vis_den,
        "tdir_num": tdir_num,
        "tdir_den": tdir_den,
        "ang_red_num": ang_red_num,
        "ang_red_den": ang_red_den,
        "aob_num": aob_num,
        "aob_den": aob_den,
        "had_vis_onset": had_vis_onset,
        "ttfs_sec": ttfs_sec,
        "abs_dy": np.abs(pred_dy[v]).tolist() if v_cnt > 0 else [],
        "abs_dp": np.abs(pred_dp[v]).tolist() if v_cnt > 0 else [],
    }


def _aggregate_scores(win_stats: list[dict[str, Any]]) -> dict[str, Any]:
    pitch_mae, pitch_mae_se, n_frames = _bootstrap_ratio_se(
        [w["pitch_ae_sum"] for w in win_stats], [w["valid_frames"] for w in win_stats], seed=1
    )
    yaw_mae, yaw_mae_se, _ = _bootstrap_ratio_se(
        [w["yaw_ae_sum"] for w in win_stats], [w["valid_frames"] for w in win_stats], seed=2
    )
    tdir, tdir_se, tdir_n = _bootstrap_ratio_se(
        [w["tdir_num"] for w in win_stats], [w["tdir_den"] for w in win_stats], seed=3
    )
    ang_red, ang_red_se, ang_red_n = _bootstrap_ratio_se(
        [w["ang_red_num"] for w in win_stats], [w["ang_red_den"] for w in win_stats], seed=9
    )
    aob, aob_se, aob_n = _bootstrap_ratio_se(
        [w["aob_num"] for w in win_stats], [w["aob_den"] for w in win_stats], seed=4
    )
    fov_rate, fov_se, fov_n = _bootstrap_ratio_se(
        [w["fire_on_vis_num"] for w in win_stats], [w["fire_on_vis_den"] for w in win_stats], seed=5
    )
    wasd = _bootstrap_f1_se(
        [w["wasd_tp"] for w in win_stats], [w["wasd_fp"] for w in win_stats], [w["wasd_fn"] for w in win_stats], seed=6
    )
    mod = _bootstrap_f1_se(
        [w["mod_tp"] for w in win_stats], [w["mod_fp"] for w in win_stats], [w["mod_fn"] for w in win_stats], seed=7
    )
    duel_fire = _bootstrap_f1_se(
        [w["duel_fire_tp"] for w in win_stats],
        [w["duel_fire_fp"] for w in win_stats],
        [w["duel_fire_fn"] for w in win_stats],
        seed=8,
    )
    ttfs_vals = [w["ttfs_sec"] for w in win_stats if w["ttfs_sec"] is not None]
    ttfs_mean, ttfs_se, ttfs_n = _mean_se(ttfs_vals)
    onset_n = sum(1 for w in win_stats if w["had_vis_onset"])

    all_dy = np.concatenate([np.asarray(w["abs_dy"], dtype=np.float64) for w in win_stats if w["abs_dy"]]) if any(w["abs_dy"] for w in win_stats) else np.zeros(0)
    all_dp = np.concatenate([np.asarray(w["abs_dp"], dtype=np.float64) for w in win_stats if w["abs_dp"]]) if any(w["abs_dp"] for w in win_stats) else np.zeros(0)
    quantiles = [10, 25, 50, 75, 90, 95, 99]

    return {
        "num_windows": len(win_stats),
        "valid_frames": int(round(n_frames)),
        "target_dir_acc": tdir,
        "target_dir_acc_se": tdir_se,
        "target_dir_n": int(round(tdir_n)),
        "angle_reduce_rate_gt1deg": ang_red,
        "angle_reduce_rate_gt1deg_se": ang_red_se,
        "angle_reduce_gt1deg_n": int(round(ang_red_n)),
        "aim_on_bbox": aob,
        "aim_on_bbox_se": aob_se,
        "aim_on_bbox_n": int(round(aob_n)),
        "pitch_mae_deg": pitch_mae,
        "pitch_mae_deg_se": pitch_mae_se,
        "yaw_mae_deg": yaw_mae,
        "yaw_mae_deg_se": yaw_mae_se,
        "duel_fire_precision": duel_fire["precision"],
        "duel_fire_recall": duel_fire["recall"],
        "duel_fire_f1": duel_fire["f1"],
        "duel_fire_f1_se": duel_fire["f1_se"],
        "fire_on_visible_enemy_rate": fov_rate,
        "fire_on_visible_enemy_se": fov_se,
        "fire_on_visible_enemy_n": int(round(fov_n)),
        "time_to_first_shot_sec": ttfs_mean,
        "time_to_first_shot_se": ttfs_se,
        "time_to_first_shot_n": ttfs_n,
        "duel_shot_rate": (ttfs_n / onset_n) if onset_n > 0 else None,
        "duel_onset_n": onset_n,
        "wasd_f1": wasd["f1"],
        "wasd_f1_se": wasd["f1_se"],
        "mod_f1": mod["f1"],
        "mod_f1_se": mod["f1_se"],
        "turn_speed_dist": {
            "abs_yaw_deg_per_step": {
                "mean": float(all_dy.mean()) if len(all_dy) else None,
                "std": float(all_dy.std()) if len(all_dy) else None,
                "quantiles": {f"p{q}": float(np.percentile(all_dy, q)) for q in quantiles} if len(all_dy) else {},
            },
            "abs_pitch_deg_per_step": {
                "mean": float(all_dp.mean()) if len(all_dp) else None,
                "std": float(all_dp.std()) if len(all_dp) else None,
                "quantiles": {f"p{q}": float(np.percentile(all_dp, q)) for q in quantiles} if len(all_dp) else {},
            },
        },
        "reaction_time_dist_sec": {
            "mean": ttfs_mean,
            "se": ttfs_se,
            "n": ttfs_n,
            "quantiles": {f"p{q}": float(np.percentile(ttfs_vals, q)) for q in [10, 25, 50, 75, 90]} if ttfs_vals else {},
        },
    }


def _amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def _forward_window_chunks(
    pol: Any,
    rgb: torch.Tensor,
    vf: np.ndarray,
    *,
    device: torch.device,
    chunk_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run policy over non-overlapping `chunk_steps` chunks of one window (batched when divisible)."""
    t_len = int(rgb.shape[0])
    use_amp = device.type == "cuda"
    amp_dtype = _amp_dtype(device)
    if t_len >= chunk_steps and t_len % chunk_steps == 0:
        n_chunks = t_len // chunk_steps
        rgb_b = rgb.view(n_chunks, chunk_steps, *rgb.shape[1:]).to(device=device, non_blocking=True)
        vf_b = torch.from_numpy(vf.reshape(n_chunks, chunk_steps)).to(device=device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else torch.no_grad():
            out = pol(rgb_b, prev_action=None, valid_frames=vf_b, return_aux=False)
        p_log = out["pitch_logits"].reshape(t_len, -1).float().cpu()
        y_log = out["yaw_logits"].reshape(t_len, -1).float().cpu()
        b_log = out["button_logits"].reshape(t_len, -1).float().cpu()
        return p_log, y_log, b_log

    p_parts, y_parts, b_parts = [], [], []
    for t0 in range(0, t_len, chunk_steps):
        t1 = min(t_len, t0 + chunk_steps)
        rgb_chunk = rgb[t0:t1].unsqueeze(0).to(device=device)
        vf_chunk = torch.from_numpy(vf[t0:t1]).unsqueeze(0).to(device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else torch.no_grad():
            out = pol(rgb_chunk, prev_action=None, valid_frames=vf_chunk, return_aux=False)
        p_parts.append(out["pitch_logits"][0].float().cpu())
        y_parts.append(out["yaw_logits"][0].float().cpu())
        b_parts.append(out["button_logits"][0].float().cpu())
    return torch.cat(p_parts, dim=0), torch.cat(y_parts, dim=0), torch.cat(b_parts, dim=0)


@torch.no_grad()
def _select_fire_threshold_on_val(
    pol: Any,
    val_ds: PackedShardDataset,
    *,
    device: torch.device,
    chunk_steps: int = 16,
    candidates: tuple[float, ...] = tuple(round(0.15 + 0.05 * i, 2) for i in range(15)),  # 0.15..0.85
) -> tuple[float, float]:
    """Sweep fire threshold on a separate validation shard set to maximize duel fire F1."""
    tp = np.zeros(len(candidates), dtype=np.float64)
    fp = np.zeros(len(candidates), dtype=np.float64)
    fn = np.zeros(len(candidates), dtype=np.float64)
    thr_arr = np.asarray(candidates, dtype=np.float32)

    for i in range(len(val_ds)):
        row = val_ds.manifest.iloc[i]
        is_duel = scenario_to_category(row.get("scenario")) == "combat_los"
        s = val_ds[i]
        rgb = s["rgb"][0]
        t_len = int(rgb.shape[0])
        vf = s["valid_frames"][0].numpy().astype(bool)
        gt_fire = s["actions"]["buttons"][0].numpy()[:, FIRE_IDX] >= 0.5
        vis = s.get("visibility") or {}
        if "boxes" in vis and "box_valid" in vis and "annotated" in vis:
            vb = vis["boxes"][0].numpy()
            vv = vis["box_valid"][0].numpy().astype(bool)
            ve = vis["enemy_visible"][0].numpy().astype(bool) if "enemy_visible" in vis else (vis["is_enemy"][0].numpy().astype(bool) & vv)
            va = vis["annotated"][0].numpy().astype(bool)
            any_vis = (vv & ve & (vb[..., 2] > vb[..., 0]) & (vb[..., 3] > vb[..., 1])).any(axis=-1) & va & vf
        else:
            any_vis = np.zeros(t_len, dtype=bool)
        duel_mask = vf & (any_vis | is_duel)
        if not duel_mask.any():
            continue

        _, _, b_log = _forward_window_chunks(pol, rgb, vf, device=device, chunk_steps=chunk_steps)
        fire_probs = torch.sigmoid(b_log[:, FIRE_IDX]).numpy()

        fp_m = fire_probs[duel_mask][:, None] >= thr_arr[None, :]
        gt_m = gt_fire[duel_mask][:, None]
        tp += (fp_m & gt_m).sum(axis=0)
        fp += (fp_m & ~gt_m).sum(axis=0)
        fn += (~fp_m & gt_m).sum(axis=0)

    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0.0, 2.0 * tp / np.maximum(denom, 1e-12), 0.0)
    best_idx = int(np.argmax(f1s))
    return float(candidates[best_idx]), float(f1s[best_idx])


@torch.no_grad()
def evaluate_yardstick(
    shards_dir: str | Path,
    *,
    val_shards_dir: str | Path | None = None,
    checkpoints: dict[str, str | Path] | None = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    chunk_steps: int = 16,
    max_windows: int | None = None,
    button_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate checkpoints plus persistence, unigram, and human reference on a fixed shard set."""
    ds = PackedShardDataset(shards_dir, cache_shards=2)
    n_total = len(ds) if max_windows is None else min(len(ds), int(max_windows))
    if n_total == 0:
        raise ValueError(f"Yardstick dataset at {shards_dir} is empty.")

    # Pre-load GT + metadata for baselines and unigram marginal prevalence.
    btn_sum = np.zeros(12, dtype=np.float64)
    btn_den = 0.0
    for i in range(n_total):
        s = ds[i]
        vf = s["valid_frames"][0].numpy().astype(bool)
        gb = s["actions"]["buttons"][0].numpy()
        btn_sum += gb[vf].sum(axis=0)
        btn_den += float(vf.sum())
    unigram_btn = (btn_sum / max(btn_den, 1.0) >= 0.5).astype(np.float32)

    dev = torch.device(device)
    val_ds = PackedShardDataset(val_shards_dir, cache_shards=2) if val_shards_dir is not None else None
    loaded: dict[str, tuple[Any, ActionSpace]] = {}
    val_selected_fire_thr: dict[str, dict[str, float]] = {}
    for name, path in (checkpoints or {}).items():
        pol, _ = load_policy_checkpoint(path, device=device)
        pol.eval()
        loaded[name] = (pol, ActionSpace(pol.cfg.action_space))
        if val_ds is not None:
            best_thr, best_f1 = _select_fire_threshold_on_val(pol, val_ds, device=dev, chunk_steps=chunk_steps)
            val_selected_fire_thr[name] = {"threshold": best_thr, "val_duel_fire_f1": best_f1}

    decoder_specs: tuple[tuple[str, str, float], ...] = (
        ("expected_f035", "expected", 0.35),
        ("argmax_f035", "argmax", 0.35),
        ("sample_t025_f035", "sample_t025", 0.35),
        ("expected_f020", "expected", 0.20),
        ("expected_f050", "expected", 0.50),
    )
    stats_by_model: dict[str, list[dict[str, Any]]] = {
        "human_gt": [],
        "persistence": [],
        "unigram": [],
    }
    for name in loaded:
        if name in val_selected_fire_thr:
            stats_by_model[f"{name}__expected_fval"] = []
        for suffix, _, _ in decoder_specs:
            stats_by_model[f"{name}__{suffix}"] = []

    use_amp = dev.type == "cuda"
    sample_rng = np.random.default_rng(12345)

    for i in range(n_total):
        row = ds.manifest.iloc[i]
        is_duel = scenario_to_category(row.get("scenario")) == "combat_los"
        s = ds[i]
        rgb = s["rgb"][0]  # (T, 3, H, W)
        t_len = int(rgb.shape[0])
        vf = s["valid_frames"][0].numpy().astype(bool)
        gt_dp = s["actions"]["delta_pitch"][0].numpy().astype(np.float32)
        gt_dy = s["actions"]["delta_yaw"][0].numpy().astype(np.float32)
        gt_btn = s["actions"]["buttons"][0].numpy().astype(np.float32)

        vis = s.get("visibility") or {}
        if "boxes" not in vis or "box_valid" not in vis or "annotated" not in vis:
            raise ValueError(f"Yardstick window {i} missing required visibility fields.")
        vis_boxes = vis["boxes"][0].numpy().astype(np.float32)
        vis_box_valid = vis["box_valid"][0].numpy().astype(bool)
        vis_enemy_visible = (
            vis["enemy_visible"][0].numpy().astype(bool)
            if "enemy_visible" in vis
            else (vis["is_enemy"][0].numpy().astype(bool) & vis_box_valid)
        )
        vis_annotated = vis["annotated"][0].numpy().astype(bool)

        common = dict(
            gt_dp=gt_dp,
            gt_dy=gt_dy,
            gt_btn=gt_btn,
            valid=vf,
            vis_boxes=vis_boxes,
            vis_box_valid=vis_box_valid,
            vis_enemy_visible=vis_enemy_visible,
            vis_annotated=vis_annotated,
            is_duel_scenario=is_duel,
            fps=float(row.get("fps", 16)),
        )

        # Human GT (reference turn-speed & reaction-time distributions)
        stats_by_model["human_gt"].append(
            _score_window(pred_dp=gt_dp, pred_dy=gt_dy, pred_btn=gt_btn, **common)
        )

        # Persistence baseline: a[t] = a[t-1] (0 at t=0)
        p_dp = np.concatenate([[0.0], gt_dp[:-1]]).astype(np.float32)
        p_dy = np.concatenate([[0.0], gt_dy[:-1]]).astype(np.float32)
        p_btn = np.concatenate([np.zeros((1, 12), dtype=np.float32), gt_btn[:-1]], axis=0)
        stats_by_model["persistence"].append(
            _score_window(pred_dp=p_dp, pred_dy=p_dy, pred_btn=p_btn, **common)
        )

        # Unigram baseline
        u_dp = np.zeros(t_len, dtype=np.float32)
        u_dy = np.zeros(t_len, dtype=np.float32)
        u_btn = np.broadcast_to(unigram_btn[None, :], (t_len, 12)).copy()
        stats_by_model["unigram"].append(
            _score_window(pred_dp=u_dp, pred_dy=u_dy, pred_btn=u_btn, **common)
        )

        # Policies (always prev_action=None, matching live deployment; single forward pass scored under all decoders)
        for name, (pol, action_space) in loaded.items():
            p_log, y_log, b_log = _forward_window_chunks(pol, rgb, vf, device=dev, chunk_steps=chunk_steps)
            p_probs = torch.softmax(p_log, dim=-1).numpy()
            y_probs = torch.softmax(y_log, dim=-1).numpy()
            p_probs_t = torch.softmax(p_log / 0.25, dim=-1).numpy()
            y_probs_t = torch.softmax(y_log / 0.25, dim=-1).numpy()
            b_probs_all = torch.sigmoid(b_log).numpy()

            dp_exp = (p_probs @ action_space.pitch_centers).astype(np.float32)
            dy_exp = (y_probs @ action_space.yaw_centers).astype(np.float32)
            dp_arg = action_space.pitch_centers[np.argmax(p_probs, axis=-1)].astype(np.float32)
            dy_arg = action_space.yaw_centers[np.argmax(y_probs, axis=-1)].astype(np.float32)
            dp_smp = np.zeros(t_len, dtype=np.float32)
            dy_smp = np.zeros(t_len, dtype=np.float32)
            for k in range(t_len):
                pp = p_probs_t[k] / max(float(p_probs_t[k].sum()), 1e-12)
                yp = y_probs_t[k] / max(float(y_probs_t[k].sum()), 1e-12)
                dp_smp[k] = action_space.pitch_centers[int(sample_rng.choice(len(pp), p=pp))]
                dy_smp[k] = action_space.yaw_centers[int(sample_rng.choice(len(yp), p=yp))]

            aim_map = {
                "expected": (dp_exp, dy_exp),
                "argmax": (dp_arg, dy_arg),
                "sample_t025": (dp_smp, dy_smp),
            }
            if name in val_selected_fire_thr:
                v_thr = val_selected_fire_thr[name]["threshold"]
                p_btn_val = (b_probs_all >= float(button_threshold)).astype(np.float32)
                p_btn_val[:, FIRE_IDX] = (b_probs_all[:, FIRE_IDX] >= float(v_thr)).astype(np.float32)
                stats_by_model[f"{name}__expected_fval"].append(
                    _score_window(pred_dp=dp_exp, pred_dy=dy_exp, pred_btn=p_btn_val, **common)
                )
            for suffix, aim_mode, fire_thr in decoder_specs:
                p_dp_dec, p_dy_dec = aim_map[aim_mode]
                p_btn_dec = (b_probs_all >= float(button_threshold)).astype(np.float32)
                p_btn_dec[:, FIRE_IDX] = (b_probs_all[:, FIRE_IDX] >= float(fire_thr)).astype(np.float32)
                stats_by_model[f"{name}__{suffix}"].append(
                    _score_window(pred_dp=p_dp_dec, pred_dy=p_dy_dec, pred_btn=p_btn_dec, **common)
                )

    return {
        "shards_dir": str(Path(shards_dir).resolve()),
        "val_shards_dir": str(Path(val_shards_dir).resolve()) if val_shards_dir is not None else None,
        "val_selected_fire_thresholds": val_selected_fire_thr,
        "num_windows": n_total,
        "chunk_steps": int(chunk_steps),
        "results": {k: _aggregate_scores(v) for k, v in stats_by_model.items()},
    }


def _fmt(val: float | None, se: float | None = None, *, pct: bool = False) -> str:
    if val is None:
        return "n/a"
    scale = 100.0 if pct else 1.0
    suffix = "%" if pct else ""
    if se is not None:
        return f"{val * scale:.2f} +/- {se * scale:.2f}{suffix}"
    return f"{val * scale:.2f}{suffix}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage 2 policies on a fixed held-out yardstick.")
    parser.add_argument("--shards-dir", required=True, help="Packed held-out shard directory")
    parser.add_argument(
        "--val-shards-dir",
        default=None,
        help="Optional disjoint validation shard directory for per-model fire threshold selection",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        help="Model spec as NAME=PATH (repeatable)",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--chunk-steps", type=int, default=16)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--out-json", required=True, help="Output JSON report path")
    args = parser.parse_args()

    ckpts: dict[str, str] = {}
    for spec in args.checkpoint:
        if "=" not in spec:
            raise ValueError(f"--checkpoint must be NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        ckpts[name.strip()] = path.strip()

    report = evaluate_yardstick(
        args.shards_dir,
        val_shards_dir=args.val_shards_dir,
        checkpoints=ckpts,
        device=args.device,
        chunk_steps=args.chunk_steps,
        max_windows=args.max_windows,
    )
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("| Model | ang_red(>1°) | target_dir_acc | aim_on_bbox | yaw_MAE | duel_fire_F1 | fire_on_vis | TTFS (s) | wasd_F1 | mod_F1 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in report["results"].items():
        print(
            f"| `{name}` | {_fmt(m['angle_reduce_rate_gt1deg'], m['angle_reduce_rate_gt1deg_se'], pct=True)} | "
            f"{_fmt(m['target_dir_acc'], m['target_dir_acc_se'], pct=True)} | "
            f"{_fmt(m['aim_on_bbox'], m['aim_on_bbox_se'], pct=True)} | "
            f"{_fmt(m['yaw_mae_deg'], m['yaw_mae_deg_se'])} | "
            f"{_fmt(m['duel_fire_f1'], m['duel_fire_f1_se'], pct=True)} | "
            f"{_fmt(m['fire_on_visible_enemy_rate'], m['fire_on_visible_enemy_se'], pct=True)} | "
            f"{_fmt(m['time_to_first_shot_sec'], m['time_to_first_shot_se'])} | "
            f"{_fmt(m['wasd_f1'], m['wasd_f1_se'], pct=True)} | "
            f"{_fmt(m['mod_f1'], m['mod_f1_se'], pct=True)} |"
        )
    h_rt = report["results"]["human_gt"]["reaction_time_dist_sec"].get("quantiles", {})
    if h_rt:
        print(
            f"\nHuman TTFS quantiles (s): p25={h_rt.get('p25', 0):.3f}, "
            f"p50={h_rt.get('p50', 0):.3f}, p75={h_rt.get('p75', 0):.3f}"
        )


if __name__ == "__main__":
    main()
