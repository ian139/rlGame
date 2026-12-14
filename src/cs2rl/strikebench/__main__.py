"""CLI entry point for StrikeBench v1 (`python -m cs2rl.strikebench`)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from cs2rl.strikebench.agents import BASELINE_AGENTS
from cs2rl.strikebench.controller import TriggerConfig
from cs2rl.strikebench.runner import run_benchmark, save_benchmark_report
from cs2rl.strikebench.scenarios import SCENARIO_NAMES


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="strikebench",
        description="StrikeBench v1: Tactical Brain + Aim Controller LLM benchmark on Dust II.",
    )
    p.add_argument(
        "--candidate",
        default="scripted_default",
        help=f"Candidate agent spec: {', '.join(BASELINE_AGENTS)}, openai:<model>, anthropic:<model>, gemini:<model>.",
    )
    p.add_argument(
        "--opponent",
        default="mock",
        help="Opponent agent spec (same format as --candidate).",
    )
    p.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        choices=list(SCENARIO_NAMES),
        help="Subset of scenarios to run (default: all 6).",
    )
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0],
        help="Random seeds per scenario (default: 0).",
    )
    p.add_argument(
        "--no-swap-sides",
        action="store_true",
        help="Do not swap T/CT sides; play only each scenario's default ego_team.",
    )
    p.add_argument(
        "--decision-interval",
        type=int,
        default=48,
        help="Periodic decision wakeup interval in 16 Hz steps (default: 48 = 3.0s).",
    )
    p.add_argument(
        "--replay-dir",
        default=None,
        help="Directory to export viewer-compatible JSON replays for each round.",
    )
    p.add_argument(
        "--report-json",
        default=None,
        help="Optional path to save the full JSON benchmark summary.",
    )
    p.add_argument(
        "--collision-path",
        default=None,
        help="Optional override path to Dust II collision mesh (.npz).",
    )
    p.add_argument(
        "--serve",
        action="store_true",
        help="Launch the interactive StrikeBench Web UI server instead of running a CLI batch.",
    )
    p.add_argument("--host", default="127.0.0.1", help="Host for --serve (default: 127.0.0.1).")
    p.add_argument("--port", type=int, default=8765, help="Port for --serve (default: 8765).")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.serve:
        from cs2rl.strikebench.server import serve_strikebench_ui

        serve_strikebench_ui(
            host=args.host,
            port=args.port,
            replay_dir=args.replay_dir or "outputs/strikebench_replays",
            collision_path=args.collision_path,
        )
        return 0
    summary = run_benchmark(
        candidate=args.candidate,
        opponent=args.opponent,
        scenario_names=args.scenarios,
        seeds=args.seeds,
        swap_sides=not args.no_swap_sides,
        trigger_cfg=TriggerConfig(decision_interval_steps=args.decision_interval),
        replay_dir=args.replay_dir,
        collision_path=args.collision_path,
    )
    print(summary.format_table())
    if args.report_json:
        out = save_benchmark_report(summary, args.report_json)
        print(f"\nSaved JSON report to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
