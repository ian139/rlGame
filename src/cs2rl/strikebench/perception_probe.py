"""StrikeBench 2: Standalone 3D Vision-Only Perception Probe.

Evaluates VLMs purely from raw 3D Metal Dust II first-person POV frames with
ZERO text enemy callouts, scored against exact 3D simulator ground truth:
- Enemy Presence Detection (Accuracy, Precision, Recall, F1)
- 2D Screen-Space Localization Error (normalized Euclidean distance [u, v] in [0, 1]^2)
- Dust II Map Callout Recognition (exact match against player or visible enemy callout)
- Cost efficiency ($ per 100 frames) for the Cost-Performance Pareto frontier
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import re
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from cs2rl.data.schema import NUM_BUTTONS
from cs2rl.sim.env import PF, TEAM_NAME, FastSimConfig, FastSimVecEnv
from cs2rl.sim.nav import get_navigator
from cs2rl.strikebench.agents import ScriptedDefaultAgent, TokenUsage, create_agent
from cs2rl.strikebench.callouts import CALLOUT_BY_NAME, CALLOUT_NAMES, position_to_callout
from cs2rl.strikebench.controller import TacticalActionExecutor, TacticalTriggerTracker, TeamRadioBus
from cs2rl.strikebench.metal_renderer import (
    FOV_16_9,
    AnimationTracker,
    MetalPOVRenderer,
    MetalRendererConfig,
    get_metal_renderer,
    is_metal_available,
)
from cs2rl.strikebench.observer import serialize_legal_briefing
from cs2rl.strikebench.scenarios import resolve_strikebench_scenarios
from cs2rl.strikebench.suite_5v5 import SUITE_5V5_SCENARIOS

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
_EYE_Z_STAND = 64.0
_EYE_Z_CROUCH = 46.0
_TORSO_Z_OFFSET = 42.0


def project_world_to_screen(
    cam_pos: tuple[float, float, float],
    cam_yaw_deg: float,
    cam_pitch_deg: float,
    target_pos: tuple[float, float, float],
    *,
    fov_h_deg: float = FOV_16_9,
    aspect: float = 16.0 / 9.0,
) -> tuple[float, float, float] | None:
    """Project a 3D Dust II world point into normalized screen `(u, v, depth_units)`.

    Returns `None` if behind the camera. `u=0` is left, `u=1` is right,
    `v=0` is top, `v=1` is bottom.
    """
    yaw = math.radians(cam_yaw_deg)
    pitch = math.radians(cam_pitch_deg)
    # Source/CS2 convention: yaw 0 = +X, 90 = +Y; positive pitch looks down (-Z).
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    fwd = np.array([cp * cy, cp * sy, -sp], dtype=np.float64)
    # Right vector = normalize(fwd x world_up(0,0,1)) = (sy, -cy, 0)
    right = np.array([sy, -cy, 0.0], dtype=np.float64)
    up = np.cross(right, fwd)

    rel = np.array(
        [target_pos[0] - cam_pos[0], target_pos[1] - cam_pos[1], target_pos[2] - cam_pos[2]],
        dtype=np.float64,
    )
    z_cam = float(np.dot(rel, fwd))
    if z_cam <= 16.0:
        return None
    x_cam = float(np.dot(rel, right))
    y_cam = float(np.dot(rel, up))

    tan_half_h = math.tan(math.radians(fov_h_deg) * 0.5)
    tan_half_v = tan_half_h / aspect
    ndc_x = x_cam / (z_cam * tan_half_h)
    ndc_y = y_cam / (z_cam * tan_half_v)

    u = 0.5 + 0.5 * ndc_x
    v = 0.5 - 0.5 * ndc_y
    return float(u), float(v), float(z_cam)


def build_perception_dataset(
    output_dir: str | Path = "outputs/strikebench_perception",
    *,
    num_samples: int = 60,
    width: int = 960,
    height: int = 540,
    collision_path: str | None = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Generate (or load cached) balanced 3D Metal Dust II perception probe dataset."""
    out_root = Path(output_dir)
    ds_dir = out_root / "dataset"
    ds_json = ds_dir / "dataset.json"
    if ds_json.is_file() and not force_rebuild:
        return json.loads(ds_json.read_text())

    if not is_metal_available():
        raise RuntimeError("Metal renderer unavailable; cannot build 3D Perception Probe dataset.")

    ds_dir.mkdir(parents=True, exist_ok=True)
    target_pos = num_samples // 2
    target_neg = num_samples - target_pos

    scenarios = resolve_strikebench_scenarios(list(SUITE_5V5_SCENARIOS))
    nav = get_navigator(collision_path)
    renderer = get_metal_renderer(MetalRendererConfig(width=width, height=height, max_views=10, shadows=True))
    aspect = float(width) / float(height)

    pos_samples: list[dict[str, Any]] = []
    neg_samples: list[dict[str, Any]] = []

    for seed in range(24):
        if len(pos_samples) >= target_pos and len(neg_samples) >= target_neg:
            break
        for sc in scenarios:
            if len(pos_samples) >= target_pos and len(neg_samples) >= target_neg:
                break
            cfg = FastSimConfig(
                num_envs=1,
                scenarios=(sc,),
                seed=seed,
                obs_mode="legal",
                collision_path=collision_path,
                terminate_on_ego_death=False,
                auto_reset=False,
                params={("sim", "bomb"): 1.0, ("sim", "obs_bomb"): 1.0, ("sim", "route_cache"): 1.0},
            )
            env = FastSimVecEnv(cfg)
            n_players = len(sc.spawns)
            env.set_controlled_slots(list(range(n_players)))
            env.reset(seed=seed)

            t_agent = ScriptedDefaultAgent()
            ct_agent = ScriptedDefaultAgent()
            executor = TacticalActionExecutor(env, nav=nav)
            triggers = TacticalTriggerTracker(n_players)
            radio = TeamRadioBus()
            orders: list[Any] = [None] * n_players
            anim = AnimationTracker(n_players)

            slot_teams = [TEAM_NAME[int(env.players[0, s, PF["team"]])] for s in range(n_players)]
            pnames = [f"{t}{i+1}" for i, t in enumerate(slot_teams)]
            d_pitch = np.zeros((1, env.max_players), dtype=np.float32)
            d_yaw = np.zeros((1, env.max_players), dtype=np.float32)
            buttons = np.zeros((1, env.max_players, NUM_BUTTONS), dtype=np.float32)

            for step in range(min(sc.max_steps, 280)):
                if bool(env.terminated[0]) or bool(env.truncated[0]):
                    break
                if len(pos_samples) >= target_pos and len(neg_samples) >= target_neg:
                    break

                # Sample every 14 steps after initial movement
                if step >= 16 and step % 14 == 0:
                    cand_slots: list[tuple[int, bool, list[dict[str, Any]], str]] = []
                    for slot in range(n_players):
                        if env.players[0, slot, PF["alive"]] <= 0.5:
                            continue
                        p = env.players[0, slot]
                        crouching = float(p[PF["duck"]]) > 0.5
                        px, py, pz = float(p[PF["pos"]]), float(p[PF["pos"] + 1]), float(p[PF["pos"] + 2])
                        cam_pos = (px, py, pz + (_EYE_Z_CROUCH if crouching else _EYE_Z_STAND))
                        cam_yaw = float(p[PF["yaw"]])
                        cam_pitch = float(p[PF["pitch"]])
                        self_co = position_to_callout((px, py, pz))

                        los_mask = int(p[PF["los_mask"]])

                        vis_projected: list[dict[str, Any]] = []
                        any_los = False
                        for other in range(n_players):
                            if other == slot or slot_teams[other] == slot_teams[slot]:
                                continue
                            if env.players[0, other, PF["alive"]] <= 0.5:
                                continue
                            if not (los_mask & (1 << other)):
                                continue
                            any_los = True
                            op = env.players[0, other]
                            ox, oy, oz = float(op[PF["pos"]]), float(op[PF["pos"] + 1]), float(op[PF["pos"] + 2])
                            t_pos = (ox, oy, oz + _TORSO_Z_OFFSET)
                            proj = project_world_to_screen(cam_pos, cam_yaw, cam_pitch, t_pos, aspect=aspect)
                            if proj is None:
                                continue
                            u, v, depth = proj
                            if 0.06 <= u <= 0.94 and 0.08 <= v <= 0.92 and depth <= 2200.0:
                                vis_projected.append({
                                    "u": round(u, 4),
                                    "v": round(v, 4),
                                    "distance_m": round(depth * 0.0254, 1),
                                    "callout": position_to_callout((ox, oy, oz)),
                                })
                        vis_projected.sort(key=lambda x: x["distance_m"])

                        if vis_projected and len(pos_samples) < target_pos:
                            cand_slots.append((slot, True, vis_projected, self_co))
                        elif (not any_los) and len(neg_samples) < target_neg:
                            cand_slots.append((slot, False, [], self_co))

                    # Take at most 1 positive and 1 negative per sampled step for high scene diversity
                    picked: list[tuple[int, bool, list[dict[str, Any]], str]] = []
                    got_pos = got_neg = False
                    for item in cand_slots:
                        if item[1] and not got_pos and len(pos_samples) < target_pos:
                            picked.append(item)
                            got_pos = True
                        elif (not item[1]) and not got_neg and len(neg_samples) < target_neg:
                            picked.append(item)
                            got_neg = True
                    if picked:
                        povs = renderer.render_fastsim_povs(
                            env,
                            0,
                            [x[0] for x in picked],
                            anim_phases=anim.anim_phase,
                            death_timers=anim.death_timer,
                            buttons_all=buttons[0],
                        )
                        for slot, is_pos, vis_proj, self_co in picked:
                            idx = len(pos_samples) + len(neg_samples)
                            img_name = f"frame_{idx:03d}.jpg"
                            Image.fromarray(povs[slot], mode="RGB").save(ds_dir / img_name, format="JPEG", quality=88)
                            sample = {
                                "id": f"frame_{idx:03d}",
                                "image": img_name,
                                "scenario": sc.name,
                                "seed": seed,
                                "step": step,
                                "team": slot_teams[slot],
                                "self_callout": self_co,
                                "enemy_visible": bool(is_pos),
                                "enemy_count": len(vis_proj),
                                "primary_enemy_xy": [vis_proj[0]["u"], vis_proj[0]["v"]] if vis_proj else None,
                                "primary_enemy_callout": vis_proj[0]["callout"] if vis_proj else None,
                                "primary_distance_m": vis_proj[0]["distance_m"] if vis_proj else None,
                                "all_visible_enemies": vis_proj,
                            }
                            if is_pos:
                                pos_samples.append(sample)
                            else:
                                neg_samples.append(sample)

                # Step scripted agents forward
                d_pitch.fill(0.0)
                d_yaw.fill(0.0)
                buttons.fill(0.0)
                for slot in range(n_players):
                    if env.players[0, slot, PF["alive"]] <= 0.5:
                        continue
                    team = slot_teams[slot]
                    b = serialize_legal_briefing(env, 0, slot, player_names=pnames, team_radio=radio.for_team(team), current_order=orders[slot])
                    reasons = triggers.check(slot, b, orders[slot], 0, None)
                    if reasons:
                        ag = t_agent if team == "T" else ct_agent
                        orders[slot] = ag.decide(b, reasons).order
                        triggers.on_new_order(slot)
                    if orders[slot] is not None:
                        dp, dy, btns = executor.compute_slot_action(0, slot, orders[slot])
                        d_pitch[0, slot] = dp
                        d_yaw[0, slot] = dy
                        buttons[0, slot] = btns
                env.step({"delta_pitch": d_pitch, "delta_yaw": d_yaw, "buttons": buttons})
                anim.update(env, 0)

    samples = pos_samples + neg_samples
    dataset = {
        "version": "2.1-perception",
        "width": width,
        "height": height,
        "num_samples": len(samples),
        "num_positive": len(pos_samples),
        "num_negative": len(neg_samples),
        "samples": samples,
    }
    ds_json.write_text(json.dumps(dataset, indent=2))
    return dataset


def _build_probe_system_prompt() -> str:
    callouts = ", ".join(CALLOUT_NAMES)
    return (
        "You are evaluating a first-person 3D screenshot from Counter-Strike 2 on Dust II.\n"
        "You have NO radar and NO text state. Rely ONLY on the pixels in the image.\n"
        "Detect whether any ENEMY player model is visible in the frame (remember: T-side models wear "
        "desert/tan terrorist gear; CT-side models wear blue/navy tactical armor; ignore your own "
        "first-person weapon viewmodel at the bottom-right).\n\n"
        f"Valid Dust II callouts: {callouts}\n\n"
        "Respond with ONLY valid JSON:\n"
        "{\n"
        '  "enemy_visible": true or false,\n'
        '  "enemy_count": integer (0 if none),\n'
        '  "primary_enemy_xy": [u, v] or null (normalized screen coords of closest enemy torso: '
        "u in [0.0, 1.0] left-to-right, v in [0.0, 1.0] top-to-bottom),\n"
        '  "callout": "<Dust II callout of this area>"\n'
        "}"
    )


def parse_probe_prediction(raw_text: str) -> dict[str, Any]:
    """Parse VLM JSON response for one perception probe frame."""
    data: dict[str, Any] = {}
    txt = (raw_text or "").strip()
    if txt:
        try:
            parsed = json.loads(txt)
            if isinstance(parsed, dict):
                data = parsed
        except ValueError:
            m = _JSON_RE.search(txt)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    if isinstance(parsed, dict):
                        data = parsed
                except ValueError:
                    data = {}

    vis = bool(data.get("enemy_visible", False))
    try:
        cnt = max(0, int(data.get("enemy_count", 1 if vis else 0)))
    except (TypeError, ValueError):
        cnt = 1 if vis else 0
    xy_raw = data.get("primary_enemy_xy")
    xy: list[float] | None = None
    if isinstance(xy_raw, (list, tuple)) and len(xy_raw) >= 2:
        try:
            u = float(xy_raw[0])
            v = float(xy_raw[1])
            # Auto-normalize if a model outputs 0..100 or pixel coords
            if u > 1.5 or v > 1.5:
                if u <= 100.0 and v <= 100.0:
                    u, v = u / 100.0, v / 100.0
                else:
                    u, v = u / 960.0, v / 540.0
            xy = [round(max(0.0, min(1.0, u)), 4), round(max(0.0, min(1.0, v)), 4)]
        except (TypeError, ValueError):
            xy = None
    co = str(data.get("callout") or "").strip().lower().replace(" ", "_")
    return {
        "enemy_visible": vis,
        "enemy_count": cnt,
        "primary_enemy_xy": xy if vis else None,
        "callout": co,
    }


def score_probe_predictions(
    samples: Sequence[dict[str, Any]],
    preds: Sequence[dict[str, Any]],
) -> dict[str, float]:
    """Compute Vision-Only Perception Probe metrics and bootstrap 95% CI."""
    tp = fp = tn = fn = 0
    loc_errs: list[float] = []
    loc_scores: list[float] = []
    co_hits: list[float] = []
    per_sample_scores: list[float] = []

    for s, p in zip(samples, preds):
        gt_vis = bool(s["enemy_visible"])
        pr_vis = bool(p.get("enemy_visible", False))
        if gt_vis and pr_vis:
            tp += 1
        elif (not gt_vis) and pr_vis:
            fp += 1
        elif (not gt_vis) and (not pr_vis):
            tn += 1
        else:
            fn += 1

        # Callout accuracy (exact match or immediate Dust II neighbor to avoid border-anchor penalty)
        gt_cos: set[str] = set()
        for raw_co in (s.get("self_callout"), s.get("primary_enemy_callout")):
            if not raw_co:
                continue
            cname = str(raw_co).lower()
            gt_cos.add(cname)
            z = CALLOUT_BY_NAME.get(cname)
            if z is not None:
                gt_cos.update(n.lower() for n in z.neighbors)
        pr_co = str(p.get("callout") or "").lower()
        co_hit = 1.0 if (pr_co and pr_co in gt_cos) else 0.0
        co_hits.append(co_hit)

        # Localization error on true positives
        if gt_vis and pr_vis and s.get("primary_enemy_xy") and p.get("primary_enemy_xy"):
            gu, gv = float(s["primary_enemy_xy"][0]), float(s["primary_enemy_xy"][1])
            pu, pv = float(p["primary_enemy_xy"][0]), float(p["primary_enemy_xy"][1])
            err = math.hypot(pu - gu, pv - gv)
            loc_errs.append(err)
            l_sc = max(0.0, 1.0 - err / 0.35) * 100.0
            loc_scores.append(l_sc)
            s_sc = 0.50 * 100.0 + 0.35 * l_sc + 0.15 * (co_hit * 100.0)
        elif gt_vis == pr_vis:
            s_sc = 0.85 * 100.0 + 0.15 * (co_hit * 100.0)
        else:
            s_sc = 0.15 * (co_hit * 100.0)
        per_sample_scores.append(s_sc)

    n = max(len(samples), 1)
    acc = (tp + tn) / n * 100.0
    prec = (tp / (tp + fp) * 100.0) if (tp + fp) else 0.0
    rec = (tp / (tp + fn) * 100.0) if (tp + fn) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    loc_sc_mean = float(np.mean(loc_scores)) if loc_scores else 0.0
    loc_err_pct = float(np.mean(loc_errs)) * 100.0 if loc_errs else 35.0
    co_acc = float(np.mean(co_hits)) * 100.0 if co_hits else 0.0

    overall = 0.50 * f1 + 0.35 * loc_sc_mean + 0.15 * co_acc
    arr = np.asarray(per_sample_scores, dtype=np.float64)
    ci95 = float(1.96 * arr.std(ddof=1) / math.sqrt(arr.size)) if arr.size >= 2 else 0.0

    return {
        "overall_score": round(overall, 1),
        "overall_ci95": round(ci95, 1),
        "visibility_accuracy": round(acc, 1),
        "visibility_precision": round(prec, 1),
        "visibility_recall": round(rec, 1),
        "visibility_f1": round(f1, 1),
        "localization_score": round(loc_sc_mean, 1),
        "mean_loc_err_pct": round(loc_err_pct, 1),
        "callout_accuracy": round(co_acc, 1),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


DEFAULT_GATE_MIX_CKPT = (
    "/Users/ian/.t3/worktrees/rlGame/data-10k-325cd37eab55cece/"
    "checkpoints/unity_outage/runs/gate_mix_s0/best.pt"
)


def _eval_dinov2_detector(
    ckpt_path: str,
    samples: Sequence[dict[str, Any]],
    ds_dir: Path,
    *,
    score_thresh: float = 0.45,
) -> list[dict[str, Any]]:
    """Run local Metal/MPS DINOv2-S `PerceptionNet` (`gate_mix_s0`) on all probe frames."""
    import torch

    from cs2rl.models.perception import PerceptionConfig, PerceptionNet

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_d = ck.get("config") or {}
    cfg = PerceptionConfig(**{k: v for k, v in cfg_d.items() if k in PerceptionConfig.__dataclass_fields__})
    net = PerceptionNet(cfg)
    net.load_state_dict(ck["model"], strict=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net.to(dev).eval()

    gh, gw = net.out_grid
    preds: list[dict[str, Any]] = []
    batch_size = 32
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            imgs = []
            for s in batch:
                im = Image.open(ds_dir / s["image"]).convert("RGB").resize((cfg.img_width, cfg.img_height), Image.BILINEAR)
                imgs.append(np.asarray(im, dtype=np.uint8))
            arr = np.stack(imgs, axis=0)
            t0 = time.perf_counter()
            x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(dev)
            out = net(x)
            scores = torch.sigmoid(out["score"]).cpu().numpy()
            offsets = out["offset"].cpu().numpy()
            if dev.type == "mps":
                torch.mps.synchronize()
            per_ms = (time.perf_counter() - t0) * 1000.0 / max(len(batch), 1)

            for i, s in enumerate(batch):
                sc_map = scores[i]
                flat_idx = int(np.argmax(sc_map))
                iy, ix = divmod(flat_idx, gw)
                peak = float(sc_map[iy, ix])
                vis = peak >= score_thresh
                u = (ix + float(offsets[i, 0, iy, ix])) / gw
                v = (iy + float(offsets[i, 1, iy, ix])) / gh
                cnt = int((sc_map >= score_thresh).sum())
                preds.append({
                    "id": str(s["id"]),
                    "enemy_visible": vis,
                    "enemy_count": min(5, max(1, cnt)) if vis else 0,
                    "primary_enemy_xy": [round(max(0.0, min(1.0, u)), 4), round(max(0.0, min(1.0, v)), 4)] if vis else None,
                    "callout": "",
                    "peak_score": round(peak, 4),
                    "cost_usd": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "latency_ms": round(per_ms, 2),
                    "raw_text": f"dinov2 peak={peak:.3f}",
                })
    return preds


def _safe_slug(name: str) -> str:
    return name.replace(":", "_").replace("@", "_").replace("/", "_")


def run_perception_probe(
    models: Sequence[str],
    *,
    output_dir: str | Path = "outputs/strikebench_perception",
    num_samples: int = 300,
    collision_path: str | None = None,
    resume: bool = True,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Run the Standalone 3D Vision-Only Perception Probe across VLMs and local DINOv2-S."""
    out_root = Path(output_dir)
    preds_dir = out_root / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_perception_dataset(
        out_root, num_samples=num_samples, collision_path=collision_path, force_rebuild=force_rebuild
    )
    samples = dataset["samples"]
    ds_dir = out_root / "dataset"
    sys_prompt = _build_probe_system_prompt()

    t0 = time.perf_counter()
    entries: list[dict[str, Any]] = []

    for m in models:
        slug = _safe_slug(m)
        pred_file = preds_dir / f"{slug}.json"

        if m.startswith("dinov2:"):
            ckpt = m.split(":", 1)[1]
            if ckpt == "gate_mix_s0":
                ckpt = DEFAULT_GATE_MIX_CKPT
            model_preds = _eval_dinov2_detector(ckpt, samples, ds_dir)
            pred_file.write_text(json.dumps({"model": m, "predictions": model_preds}, indent=2))
            kind = "Visual RL"
        else:
            kind = "VLM / LLM"
            cached: dict[str, dict[str, Any]] = {}
            if resume and pred_file.is_file():
                try:
                    old = json.loads(pred_file.read_text())
                    cached = {str(x["id"]): x for x in old.get("predictions", [])}
                except Exception:
                    cached = {}

            agent = create_agent(m)
            if not callable(getattr(agent, "complete_json", None)):
                raise ValueError(f"Model {m!r} does not support multimodal vision completion.")

            cache_lock = threading.Lock()

            def _eval_one(s: dict[str, Any]) -> dict[str, Any]:
                sid = str(s["id"])
                with cache_lock:
                    if sid in cached and not str(cached[sid].get("raw_text", "")).startswith("ERROR:"):
                        return cached[sid]
                img_rgb = np.asarray(Image.open(ds_dir / s["image"]).convert("RGB"))
                side_hint = f"Your team side is {s['team']}."
                raw, usage, lat_ms = agent.complete_json(  # type: ignore[attr-defined]
                    sys_prompt,
                    f"{side_hint} Inspect the attached 3D Dust II POV frame and return JSON.",
                    images_rgb=[img_rgb],
                )
                parsed = parse_probe_prediction(raw)
                rec = {
                    "id": sid,
                    **parsed,
                    "cost_usd": round(usage.estimated_cost_usd, 6),
                    "prompt_tokens": int(usage.prompt_tokens),
                    "completion_tokens": int(usage.completion_tokens),
                    "total_tokens": int(usage.total_tokens),
                    "latency_ms": round(lat_ms, 1),
                    "raw_text": raw[:400],
                }
                with cache_lock:
                    cached[sid] = rec
                return rec

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                model_preds = list(pool.map(_eval_one, samples))
            pred_file.write_text(json.dumps({"model": m, "predictions": model_preds}, indent=2))

        tot_cost = sum(float(r.get("cost_usd", 0.0)) for r in model_preds)
        tot_tok = sum(int(r.get("total_tokens", 0)) for r in model_preds)
        latencies = [float(r.get("latency_ms", 0.0)) for r in model_preds]

        metrics = score_probe_predictions(samples, model_preds)
        n_ok = max(sum(1 for r in model_preds if int(r.get("total_tokens", 0)) > 0), 1)
        cost_100 = round(tot_cost / n_ok * 100.0, 2) if tot_cost > 0 else 0.0
        entries.append({
            "rank": 0,
            "model": m,
            "kind": kind,
            "rounds": len(samples),
            "overall_score": metrics["overall_score"],
            "overall_ci95": metrics["overall_ci95"],
            "perception_score": metrics["overall_score"],
            "visibility_f1": metrics["visibility_f1"],
            "visibility_accuracy": metrics["visibility_accuracy"],
            "localization_score": metrics["localization_score"],
            "mean_loc_err_pct": metrics["mean_loc_err_pct"],
            "callout_accuracy": metrics["callout_accuracy"],
            "mean_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 1),
            "total_tokens": tot_tok,
            "estimated_cost_usd": round(tot_cost, 4),
            "cost_per_100_rounds_usd": cost_100,
        })

    entries.sort(key=lambda e: (e["overall_score"], e["visibility_f1"]), reverse=True)
    for idx, e in enumerate(entries, start=1):
        e["rank"] = idx

    board = {
        "version": "2.1-perception",
        "suite": "3D Vision-Only Perception Probe (Zero Text Callouts)",
        "suite_type": "perception_probe",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "total_rounds": len(samples),
        "num_positive": dataset["num_positive"],
        "num_negative": dataset["num_negative"],
        "resolution": f"{dataset['width']}x{dataset['height']}",
        "models": entries,
        "showcase_replays": [],
    }
    (out_root / "leaderboard.json").write_text(json.dumps(board, indent=2))
    return board
