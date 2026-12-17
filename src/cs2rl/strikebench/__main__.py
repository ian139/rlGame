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
        description="StrikeBench v2: Real 3D Metal RL & VLM Battle Arena on Dust II.",
    )
    p.add_argument(
        "--candidate",
        default="scripted_default",
        help=(
            f"Candidate agent spec: {', '.join(BASELINE_AGENTS)}, rl_cs10k, rl_visual:<ckpt.pt>, "
            "openai:<model>, anthropic:<model>, gemini:<model>."
        ),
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
        "--render-3d",
        action="store_true",
        help="Render real 3D Metal first-person POV frames via libcs2.dylib (auto-enabled for Visual RL agents).",
    )
    p.add_argument(
        "--pov-stride",
        type=int,
        default=2,
        help="Record 3D Metal POV replay frames every N 16Hz steps (default: 2 = 8 FPS).",
    )
    p.add_argument(
        "--leaderboard",
        nargs="+",
        default=None,
        help="Run a round-robin multi-seed leaderboard benchmark over these model specs and generate 1080p MP4 showcase replays.",
    )
    p.add_argument(
        "--suite-5v5",
        nargs="+",
        default=None,
        help="Run the 5v5 Competitive Benchmark Suite (Team Building + Economy + Team Comms + 1080p replays).",
    )
    p.add_argument(
        "--output-dir",
        default="outputs/strikebench_v2",
        help="Output directory for --leaderboard (default: outputs/strikebench_v2).",
    )
    p.add_argument(
        "--serve",
        action="store_true",
        help="Launch the interactive StrikeBench Web UI server instead of running a CLI batch.",
    )
    p.add_argument("--host", default="127.0.0.1", help="Host for --serve (default: 127.0.0.1).")
    p.add_argument("--port", type=int, default=8765, help="Port for --serve (default: 8765).")
    p.add_argument(
        "--read-only",
        action="store_true",
        help="Disable POST /api/run and /api/jobs/* (required for public internet deployments).",
    )
    p.add_argument(
        "--allow-downloads",
        action="store_true",
        help="Enable serving files from outputs/downloads/ under /downloads/.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.suite_5v5:
        from cs2rl.strikebench.suite_5v5 import SUITE_5V5_SCENARIOS, run_5v5_suite

        out_dir = args.output_dir if args.output_dir != "outputs/strikebench_v2" else "outputs/strikebench_5v5"
        board = run_5v5_suite(
            args.suite_5v5,
            scenario_names=args.scenarios or SUITE_5V5_SCENARIOS,
            seeds=args.seeds,
            output_dir=out_dir,
            collision_path=args.collision_path,
        )
        print(f"=== StrikeBench 2: 5v5 Competitive Suite ({board['total_rounds']} rounds, {board['video_spec']}) ===")
        print(
            f"{'#':>2s} {'Model':20s} {'Overall':>11s} {'Perc':>6s} {'Aim':>6s} {'GS':>6s} "
            f"{'Comms':>6s} {'Trade%':>7s} {'Radio':>6s} {'Win%':>6s} {'N':>4s}"
        )
        for m in board["models"]:
            print(
                f"{m['rank']:2d} {m['model']:20s} {m['overall_score']:5.1f}±{m['overall_ci95']:4.1f} "
                f"{m['perception_score']:6.1f} {m['aim_score']:6.1f} {m['gamesense_score']:6.1f} "
                f"{m['teamwork_score']:6.1f} {m['trade_rate_pct']:6.1f}% {m['radio_per_round']:6.1f} "
                f"{m['win_rate']*100:5.1f}% {m['rounds']:4d}"
            )
        print(f"\nSaved 5v5 leaderboard + 1080p MP4 showcase replays to {out_dir}/leaderboard.json")
        return 0
    if args.leaderboard:
        from cs2rl.strikebench.leaderboard import DEFAULT_LEADERBOARD_SCENARIOS, run_leaderboard_benchmark

        board = run_leaderboard_benchmark(
            args.leaderboard,
            scenario_names=args.scenarios or DEFAULT_LEADERBOARD_SCENARIOS,
            seeds=args.seeds,
            output_dir=args.output_dir,
            collision_path=args.collision_path,
        )
        print(f"=== StrikeBench 2 Leaderboard ({board['total_rounds']} rounds, {board['video_spec']}) ===")
        print(f"{'#':>2s} {'Model':24s} {'Kind':17s} {'Overall':>11s} {'Perc':>6s} {'Aim':>6s} {'GS':>6s} {'Win%':>6s} {'Dmg':>6s} {'N':>4s}")
        for m in board["models"]:
            print(
                f"{m['rank']:2d} {m['model']:24s} {m['kind']:17s} "
                f"{m['overall_score']:5.1f}±{m['overall_ci95']:4.1f} "
                f"{m['perception_score']:6.1f} {m['aim_score']:6.1f} {m['gamesense_score']:6.1f} "
                f"{m['win_rate']*100:5.1f}% {m['mean_damage_diff']:+6.1f} {m['rounds']:4d}"
            )
        print(f"\nSaved leaderboard + 1080p MP4 showcase replays to {args.output_dir}/leaderboard.json")
        return 0
    if args.serve:
        from cs2rl.strikebench.server import serve_strikebench_ui

        serve_strikebench_ui(
            host=args.host,
            port=args.port,
            replay_dir=args.replay_dir or "outputs/strikebench_replays",
            collision_path=args.collision_path,
            read_only=args.read_only,
            allow_downloads=args.allow_downloads,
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
        render_3d=args.render_3d,
        pov_stride=args.pov_stride,
    )
    print(summary.format_table())
    if args.report_json:
        out = save_benchmark_report(summary, args.report_json)
        print(f"\nSaved JSON report to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
