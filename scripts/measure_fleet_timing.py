#!/usr/bin/env python3
"""Measure frame-vs-label timing on the live fleet before any training.

Runs a policy on the fast eval slice across all workers and records, per step and worker:
- `capture_to_snapshot_ms`: wall time between the RGB capture and the server snapshot that supplies
  that step's labels and rewards. A gap of a full step or more means labels describe a later game
  state than the frame the policy saw.
- `tick_delta`: server ticks between consecutive snapshots (expected 64 * host_timescale / wall Hz).
- the measured wall step interval, to convert both into steps.

Usage:
  PYTHONPATH=src python scripts/measure_fleet_timing.py --ckpt runs/live_dagger_v2/best.pt \
      --num-workers 10 --repeats 2 --output-json runs/fleet_timing/timing.json
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("measure_fleet_timing")


def _quantiles(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 3),
        "p05": round(float(np.percentile(a, 5)), 3),
        "p50": round(float(np.percentile(a, 50)), 3),
        "p90": round(float(np.percentile(a, 90)), 3),
        "p99": round(float(np.percentile(a, 99)), 3),
        "max": round(float(a.max()), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--num-workers", type=int, default=10)
    ap.add_argument("--base-bridge-port", type=int, default=27099)
    ap.add_argument("--base-display", type=int, default=10)
    ap.add_argument("--host-timescale", type=float, default=0.9)
    ap.add_argument("--bot-difficulty", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--eval-set", choices=["v2", "v2.1"], default="v2.1")
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    import torch

    from cs2rl.live.live_env import LiveCS2EnvConfig
    from cs2rl.live.ppo import OnlinePPOConfig, OnlinePPOTrainer
    from cs2rl.live.scenarios import (
        EVAL_SET_V2_1_SCENARIO_NAMES,
        EVAL_SET_V2_SCENARIO_NAMES,
        resolve_scenarios,
    )
    from cs2rl.live.vec_live_env import VectorizedLiveCS2Env, default_worker_specs
    from cs2rl.live.x11_bridge import X11BridgeConfig

    names = EVAL_SET_V2_1_SCENARIO_NAMES if args.eval_set == "v2.1" else EVAL_SET_V2_SCENARIO_NAMES
    scenarios = resolve_scenarios(list(names))
    specs = default_worker_specs(
        num_workers=args.num_workers,
        base_bridge_port=args.base_bridge_port,
        base_display_num=args.base_display,
    )
    # Same env settings as scripts/eval_ab.py so the numbers describe eval and DAgger conditions.
    env_cfg = LiveCS2EnvConfig(
        step_hz=16.0,
        host_timescale=float(args.host_timescale),
        freezetime=0,
        round_time_min=0.45,
        round_restart_delay=0.35,
        terminate_on_ego_death=True,
        use_combat_scenarios=True,
        bot_difficulty=int(args.bot_difficulty),
    )
    bridge_cfg = X11BridgeConfig(target_width=448, target_height=252, focus_window_on_reset=True)
    vec_env = VectorizedLiveCS2Env.from_worker_specs(
        specs, env_cfg_template=env_cfg, bridge_cfg_template=bridge_cfg
    )

    records: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    last_t: dict[int, float] = {}
    for w, env in enumerate(vec_env.envs):
        orig = env.observe_after_action

        def _observe(*a: Any, _w: int = w, _f: Any = orig, **k: Any) -> Any:
            out = _f(*a, **k)
            info = out[4]
            now = time.perf_counter()
            r = records[_w]
            r["capture_to_snapshot_ms"].append(float(info.get("capture_to_snapshot_ms", float("nan"))))
            step_idx = int(info.get("episode_step", 0))
            # tick_delta on an episode's first step spans the reset, not a step.
            if step_idx > 1:
                r["tick_delta"].append(float(info.get("tick_delta", 0)))
                if _w in last_t:
                    r["step_interval_ms"].append((now - last_t[_w]) * 1000.0)
            r["capture_ms"].append(float(info.get("capture_ms", float("nan"))))
            r["server_ms"].append(float(info.get("server_ms", float("nan"))))
            last_t[_w] = now
            if out[2] or out[3]:
                last_t.pop(_w, None)
            return out

        env.observe_after_action = _observe

    trainer = OnlinePPOTrainer(
        vec_env,
        OnlinePPOConfig(
            policy_checkpoint=args.ckpt,
            output_dir="runs/fleet_timing_tmp",
            freeze_backbone=True,
            compile_backbone=False,
            combat_action_mask=True,
            eval_aim_deterministic=True,
            eval_fire_threshold=0.35,
        ),
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    t0 = time.perf_counter()
    ev = trainer.evaluate_fast_slice(
        scenarios=scenarios,
        repeats=int(args.repeats),
        host_timescale=float(args.host_timescale),
        bot_difficulty=int(args.bot_difficulty),
    )
    elapsed = time.perf_counter() - t0

    ticks_per_sec = 64.0 * float(args.host_timescale)
    per_worker: dict[str, Any] = {}
    all_vals: dict[str, list[float]] = defaultdict(list)
    for w in sorted(records):
        r = records[w]
        for key, vals in r.items():
            all_vals[key].extend(vals)
        interval = float(np.median(r["step_interval_ms"])) if r["step_interval_ms"] else float("nan")
        lag_steps = np.asarray(r["capture_to_snapshot_ms"]) / interval if interval == interval else None
        per_worker[f"w{w}"] = {
            **{key: _quantiles(vals) for key, vals in r.items()},
            "tick_delta_hist": {
                str(int(k)): int(v)
                for k, v in zip(*np.unique(np.asarray(r["tick_delta"]), return_counts=True))
            },
            "frac_capture_to_snapshot_ge_1_step": (
                round(float(np.mean(lag_steps >= 1.0)), 4) if lag_steps is not None else None
            ),
        }
    interval_all = float(np.median(all_vals["step_interval_ms"]))
    c2s = np.asarray(all_vals["capture_to_snapshot_ms"])
    summary = {
        **{key: _quantiles(vals) for key, vals in all_vals.items()},
        "tick_delta_hist": {
            str(int(k)): int(v)
            for k, v in zip(*np.unique(np.asarray(all_vals["tick_delta"]), return_counts=True))
        },
        "median_step_interval_ms": round(interval_all, 2),
        "expected_ticks_per_step": round(ticks_per_sec * interval_all / 1000.0, 3),
        "capture_to_snapshot_ticks_p50": round(float(np.percentile(c2s, 50)) * ticks_per_sec / 1000.0, 3),
        "capture_to_snapshot_ticks_p99": round(float(np.percentile(c2s, 99)) * ticks_per_sec / 1000.0, 3),
        "frac_capture_to_snapshot_ge_1_step": round(float(np.mean(c2s / interval_all >= 1.0)), 4),
        "frac_capture_to_snapshot_ge_half_step": round(float(np.mean(c2s / interval_all >= 0.5)), 4),
    }
    report = {
        "ckpt": args.ckpt,
        "host_timescale": float(args.host_timescale),
        "num_workers": int(args.num_workers),
        "eval_set": args.eval_set,
        "episodes": int(ev["num_episodes"]),
        "dropped_episodes": int(ev.get("dropped_episodes", 0)),
        "elapsed_sec": round(elapsed, 1),
        "summary": summary,
        "per_worker": per_worker,
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    logger.info("summary: %s", json.dumps(summary))
    vec_env.close()


if __name__ == "__main__":
    main()
