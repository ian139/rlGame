#!/usr/bin/env python3
"""Destroy a Vast instance at a hard deadline, whatever else is happening.

The account is on auto top-up, so Vast never stops a box when money runs low; this guard is what
enforces a session's budget. Start it on the Mac right after renting, detached from the agent's
shell so it outlives a stuck or ended turn:

  python3 scripts/vast_deadline_guard.py start --instance 12345678 --dph 1.48 --budget 9.0

`start` computes the deadline from the hourly price and budget (or takes `--minutes`), forks a
detached watcher that sleeps until then, runs `vastai destroy instance`, and keeps retrying until
`vastai show instances` no longer lists it. `status` prints the deadline and time left; `cancel`
stops the watcher (only when the box was already destroyed by hand). State and log live in
~/.config/cs2rl/vast_guard/.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

STATE_DIR = Path.home() / ".config" / "cs2rl" / "vast_guard"


def _log(msg: str, instance: int) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now(UTC).isoformat(timespec='seconds')} [{instance}] {msg}\n"
    with open(STATE_DIR / f"{instance}.log", "a", encoding="utf-8") as f:
        f.write(line)


def _instance_ids() -> set[int] | None:
    try:
        out = subprocess.run(
            ["vastai", "show", "instances", "--raw"], capture_output=True, text=True, timeout=60
        )
        return {int(i["id"]) for i in json.loads(out.stdout)}
    except Exception:
        return None


def _destroy_until_gone(instance: int) -> None:
    for attempt in range(1, 61):
        ids = _instance_ids()
        if ids is not None and instance not in ids:
            _log("confirmed gone from `vastai show instances`", instance)
            return
        _log(f"destroy attempt {attempt}", instance)
        try:
            res = subprocess.run(
                ["vastai", "destroy", "instance", str(instance)],
                input="y\n",
                capture_output=True,
                text=True,
                timeout=60,
            )
            _log(f"vastai: {(res.stdout + res.stderr).strip()[-200:]}", instance)
        except Exception as exc:  # keep trying: the point is that the box does not outlive the budget
            _log(f"destroy error: {exc}", instance)
        time.sleep(20)
    _log("GAVE UP after 60 attempts; destroy it by hand", instance)


def _watch(instance: int, deadline_ts: float) -> None:
    _log(f"watching; deadline {datetime.fromtimestamp(deadline_ts, UTC).isoformat()}", instance)
    while True:
        left = deadline_ts - time.time()
        if left <= 0:
            break
        time.sleep(min(left, 60.0))
        ids = _instance_ids()
        if ids is not None and instance not in ids:
            _log("instance already gone before the deadline; watcher exits", instance)
            return
    _log("DEADLINE reached; destroying", instance)
    _destroy_until_gone(instance)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("start")
    st.add_argument("--instance", type=int, required=True)
    st.add_argument("--dph", type=float, help="Instance $/hour (vastai dph_total)")
    st.add_argument("--budget", type=float, help="Dollars of box time from now, setup included")
    st.add_argument("--minutes", type=float, help="Deadline in minutes from now (instead of budget)")
    for name in ("status", "cancel"):
        sub.add_parser(name).add_argument("--instance", type=int, required=True)
    sub.add_parser("_watch").add_argument("--instance", type=int, required=True)
    args = ap.parse_args()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state_file = STATE_DIR / f"{args.instance}.json"

    if args.cmd == "start":
        if args.minutes is not None:
            minutes = float(args.minutes)
        elif args.dph and args.budget:
            minutes = 60.0 * float(args.budget) / float(args.dph)
        else:
            sys.exit("give --minutes, or --dph and --budget")
        deadline = time.time() + 60.0 * minutes
        state_file.write_text(json.dumps({"instance": args.instance, "deadline_ts": deadline}))
        proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "_watch", "--instance", str(args.instance)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,  # survives the agent shell and its process group
        )
        state_file.write_text(json.dumps({"instance": args.instance, "deadline_ts": deadline, "pid": proc.pid}))
        print(
            f"guard pid {proc.pid}: instance {args.instance} is destroyed at "
            f"{datetime.fromtimestamp(deadline, UTC).isoformat(timespec='seconds')} "
            f"({minutes:.0f} min from now); log {STATE_DIR / f'{args.instance}.log'}"
        )
    elif args.cmd == "_watch":
        _watch(args.instance, float(json.loads(state_file.read_text())["deadline_ts"]))
    elif args.cmd == "status":
        st_ = json.loads(state_file.read_text())
        left = (st_["deadline_ts"] - time.time()) / 60.0
        alive = True
        try:
            os.kill(int(st_["pid"]), 0)
        except OSError:
            alive = False
        print(f"instance {args.instance}: {left:.1f} min left, watcher pid {st_['pid']} alive={alive}")
    elif args.cmd == "cancel":
        st_ = json.loads(state_file.read_text())
        ids = _instance_ids()
        if ids is None or args.instance in ids:
            sys.exit("refusing to cancel: the instance still exists (or the listing failed)")
        os.kill(int(st_["pid"]), signal.SIGTERM)
        _log("cancelled by hand after the instance was destroyed", args.instance)
        print("cancelled")


if __name__ == "__main__":
    main()
