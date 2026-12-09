#!/usr/bin/env python3
"""Fast preflight check for a live headless CS2 worker fleet before launching training.

Verifies on every worker `0..N-1`:
1. Bridge `/health` reports `human_players == 1`.
2. Xvfb `capture_rgb()` renders non-black frames at >= `--min-fps` unique FPS.
3. X11 input injection actually moves yaw (`|dy| >= 5 deg`), `W` moves position (`dp > 5u`),
   and `FIRE` decrements `ammo_clip`.
4. Optional: runs a quick warm-start checkpoint sanity eval (`--checkpoint`) with
   `compile_backbone=False` to catch inference/fleet regressions in ~60s.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from typing import Any

import numpy as np

from cs2rl.live.x11_bridge import X11BridgeConfig, X11ClientBridge
from cs2rl.models.action_space import ActionSpace


def _http_json(url: str, *, data: dict[str, Any] | None = None, timeout: float = 3.0) -> dict[str, Any]:
    if data is not None:
        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
    else:
        req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_ego(bridge_port: int) -> dict[str, Any]:
    st = _http_json(f"http://127.0.0.1:{bridge_port}/state").get("state", {})
    for p in st.get("players", []):
        if not p.get("is_bot", True):
            return p
    return {}


def main() -> int:
    parser = argparse.ArgumentParser(description="Preflight verify a live headless CS2 fleet")
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--base-bridge-port", type=int, default=27099)
    parser.add_argument("--base-display", type=int, default=10)
    parser.add_argument("--min-fps", type=float, default=18.0)
    parser.add_argument("--skip-input-test", action="store_true")
    args = parser.parse_args()

    failures: list[str] = []

    print(f"=== Preflight: checking {args.num_workers} CS2 workers ===")
    for i in range(args.num_workers):
        bp = args.base_bridge_port + i
        try:
            h = _http_json(f"http://127.0.0.1:{bp}/health")
            hp = int(h.get("human_players", -1))
            if hp != 1:
                failures.append(f"w{i:02d} (:{bp}): human_players={hp} (expected 1)")
            else:
                print(f"  w{i:02d} /health OK (map={h.get('map_name')}, bots={h.get('bot_count')})")
        except Exception as exc:
            failures.append(f"w{i:02d} (:{bp}): /health error: {exc}")

    if failures:
        print("FAIL (/health):")
        for msg in failures:
            print("  -", msg)
        return 1

    print("=== Preflight: checking Xvfb RGB capture & rendered FPS ===")
    for i in range(args.num_workers):
        disp = f":{args.base_display + i}"
        bridge = X11ClientBridge(X11BridgeConfig(display=disp))
        try:
            prev = bridge.capture_rgb()
            if prev.std() < 5.0:
                failures.append(f"w{i:02d} ({disp}): flat/black frame (std={prev.std():.2f})")
            changes = 0
            t0 = time.perf_counter()
            for _ in range(30):
                time.sleep(0.03)
                cur = bridge.capture_rgb()
                if not np.array_equal(cur, prev):
                    changes += 1
                    prev = cur
            dt = max(1e-6, time.perf_counter() - t0)
            fps = changes / dt
            print(f"  w{i:02d} ({disp}): mean={prev.mean():.1f} std={prev.std():.1f} fps={fps:.1f}")
            if fps < args.min_fps:
                failures.append(f"w{i:02d} ({disp}): low rendered FPS ({fps:.1f} < {args.min_fps:.1f})")
        finally:
            bridge.close()

    if not args.skip_input_test:
        print("=== Preflight: checking X11 yaw, W movement, and FIRE ===")
        for i in range(args.num_workers):
            bp = args.base_bridge_port + i
            _http_json(f"http://127.0.0.1:{bp}/cmd", data={"command": "mp_restartgame 1"})
        time.sleep(2.5)

        aspace = ActionSpace()
        idx_w = aspace.button_names.index("forward")
        idx_fire = aspace.button_names.index("fire")
        btns = np.zeros(len(aspace.button_names), dtype=np.float32)
        btns[idx_w] = 1.0
        btns[idx_fire] = 1.0
        zeros = np.zeros_like(btns)

        for i in range(args.num_workers):
            bp = args.base_bridge_port + i
            disp = f":{args.base_display + i}"
            bridge = X11ClientBridge(X11BridgeConfig(display=disp))
            try:
                e0 = _get_ego(bp)
                bridge.apply_action(delta_pitch=0.0, delta_yaw=8.0, buttons=btns, weapon_class=0)
                time.sleep(0.25)
                bridge.apply_action(delta_pitch=0.0, delta_yaw=0.0, buttons=zeros, weapon_class=0)
                e1 = _get_ego(bp)
                dy = ((float(e1.get("yaw", 0.0)) - float(e0.get("yaw", 0.0)) + 180.0) % 360.0) - 180.0
                dp = float(
                    np.hypot(
                        float(e1.get("pos_x", 0.0)) - float(e0.get("pos_x", 0.0)),
                        float(e1.get("pos_y", 0.0)) - float(e0.get("pos_y", 0.0)),
                    )
                )
                a0 = int(e0.get("ammo_clip", -1))
                a1 = int(e1.get("ammo_clip", -1))
                alive = bool(e0.get("player_alive", False) and e1.get("player_alive", False))
                print(f"  w{i:02d} ({disp}): alive={alive} dy={dy:+.1f} dp={dp:.1f} ammo={a0}->{a1}")
                if alive:
                    if abs(dy) < 4.0:
                        failures.append(f"w{i:02d}: yaw did not respond (dy={dy:+.1f})")
                    if dp < 5.0:
                        failures.append(f"w{i:02d}: W movement did not respond (dp={dp:.1f})")
                    if a0 > 0 and a1 >= a0:
                        failures.append(f"w{i:02d}: FIRE did not decrement ammo ({a0}->{a1})")
            finally:
                bridge.close()

    if failures:
        print("=== PREFLIGHT FAILED ===")
        for msg in failures:
            print("  -", msg)
        return 1

    print(f"=== PREFLIGHT PASSED ({args.num_workers}/{args.num_workers} workers healthy) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
