"""CLI entrypoint for Stage 2 visual policy 4-slice evaluation and side-by-side MP4 visualization."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

from cs2rl.train.device import configure_mps_watermarks

# Configure MPS watermarks before importing torch or allocating Metal buffers.
configure_mps_watermarks(0.25, 0.15)

import torch  # noqa: E402

from cs2rl.data.hub import CounterStrikeHub  # noqa: E402
from cs2rl.data.parquet_trajectory import EvalRoundData  # noqa: E402
from cs2rl.eval.offline_action import (  # noqa: E402
    _atomic_write_text,
    _sanitize_for_json,
    build_round_observations,
    load_eval_stage1_config,
    write_eval_report,
)
from cs2rl.eval.policy_eval import (  # noqa: E402
    Stage2PolicyActionPredictor,
    evaluate_stage2_policy,
    load_eval_rounds_from_shards,
    make_lazy_rgb_obs_transform,
)
from cs2rl.eval.visualize import export_eval_round_overlay  # noqa: E402
from cs2rl.models.action_space import ActionSpace  # noqa: E402
from cs2rl.models.policy import build_policy_from_config  # noqa: E402
from cs2rl.train.train_critic import load_split_eval_rounds  # noqa: E402
from cs2rl.train.train_policy import load_policy_checkpoint  # noqa: E402

logger = logging.getLogger("eval_policy")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a Stage 2 VisualActionPolicy via 4-slice offline benchmark and export overlay videos."
    )
    parser.add_argument("--checkpoint", default=None, help="Path to Stage 2 policy checkpoint (.pt).")
    parser.add_argument(
        "--policy-config",
        default=None,
        help="Optional policy YAML config (used when --checkpoint is omitted for smoke eval).",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Force pretrained=False when loading from --policy-config.",
    )
    parser.add_argument("--eval-config", default="configs/eval_stage1.yaml")
    parser.add_argument("--shards-dir", default=None, help="Optional packed H.264/NPZ shards directory.")
    parser.add_argument(
        "--release",
        default=None,
        help="HF dataset release override (e.g. 'recon' or '1k'). When omitted with --shards-dir, runs offline.",
    )
    parser.add_argument("--split", default=None, choices=("train", "val", "test"))
    parser.add_argument(
        "--allow-test-eval",
        action="store_true",
        help="Explicit confirmation flag for test-split evaluation (accepted without blocking explicit --split test).",
    )
    parser.add_argument("--maps", nargs="+", default=None, help="Map filter(s), e.g. --maps de_dust2.")
    parser.add_argument("--map", dest="map_single", default=None, help="Single map filter alias.")
    parser.add_argument("--max-matches", type=int, default=None)
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--cache-dir", default=".cache/cs2")
    parser.add_argument("--hf-revision", default=None)
    parser.add_argument("--out-dir", default="runs/stage2/eval")
    parser.add_argument("--out-prefix", default="policy_eval_report")
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--context-len", type=int, default=None)
    parser.add_argument("--view-batch-size", type=int, default=None)
    parser.add_argument("--max-batch-views", type=int, default=None)
    parser.add_argument("--overlap", type=int, default=0)
    parser.add_argument("--button-threshold", type=float, default=None)
    parser.add_argument("--use-expected-aim", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--visualize",
        "--export-videos",
        dest="visualize",
        action="store_true",
        help="Export side-by-side GT vs predicted overlay MP4 videos.",
    )
    parser.add_argument(
        "--num-viz-rounds",
        "--num-videos",
        dest="num_viz_rounds",
        type=int,
        default=2,
        help="Maximum number of rounds to export as MP4 videos.",
    )
    parser.add_argument("--video-dir", default=None, help="Directory for exported MP4s (default: <out-dir>/videos).")
    parser.add_argument("--video-max-frames", type=int, default=128)
    parser.add_argument("--video-fps", type=int, default=16)
    return parser


def _parse_maps(maps_arg: list[str] | None, map_single: str | None) -> list[str] | None:
    parsed: list[str] = []
    if maps_arg:
        for item in maps_arg:
            for part in str(item).split(","):
                p = part.strip()
                if p and p not in parsed:
                    parsed.append(p)
    if map_single:
        for part in str(map_single).split(","):
            p = part.strip()
            if p and p not in parsed:
                parsed.append(p)
    return parsed or None


def _fmt_opt(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def _format_stage2_summary_md(summary: dict[str, dict[str, float | None]]) -> str:
    lines = [
        "",
        "## Stage 2 Key Metric Summary",
        "| Predictor | target_dir_acc | time_to_first_shot_sec | aim_on_bbox_rate | window_fire_recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for pname, metrics in summary.items():
        lines.append(
            f"| `{pname}` | {_fmt_opt(metrics.get('target_dir_acc'))} | "
            f"{_fmt_opt(metrics.get('time_to_first_shot_sec'))} | "
            f"{_fmt_opt(metrics.get('aim_on_bbox_rate'))} | "
            f"{_fmt_opt(metrics.get('window_fire_recall'))} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.checkpoint is None and args.policy_config is None:
        print("Either --checkpoint or --policy-config must be provided.", file=sys.stderr)
        return 2

    eval_cfg = load_eval_stage1_config(args.eval_config)
    configure_mps_watermarks(eval_cfg.mps.high_watermark_ratio, eval_cfg.mps.low_watermark_ratio)
    _ = torch.__version__

    if args.release is not None:
        eval_cfg = dataclasses.replace(eval_cfg, release=str(args.release))

    eff_split = args.split if args.split is not None else ("val" if args.shards_dir is None or args.release is not None else None)
    if eff_split == "test" and not args.allow_test_eval:
        logger.warning(
            "Evaluating explicit '--split test' (release=%s) without '--allow-test-eval'.",
            eval_cfg.release,
        )

    raw_eval_section: dict[str, Any] = {}
    ckpt_meta: dict[str, Any] = {}
    if args.checkpoint is not None:
        dev_arg = args.device if args.device is not None else "cpu"
        policy, ckpt_meta = load_policy_checkpoint(args.checkpoint, device=dev_arg)
        raw_cfg = ckpt_meta.get("config") or {}
        if isinstance(raw_cfg, dict) and isinstance(raw_cfg.get("eval"), dict):
            raw_eval_section = raw_cfg["eval"]
    else:
        with open(args.policy_config, encoding="utf-8") as fh:
            raw_cfg = yaml.safe_load(fh) or {}
        if args.no_pretrained:
            if isinstance(raw_cfg.get("model"), dict):
                raw_cfg["model"]["pretrained"] = False
            else:
                raw_cfg["pretrained"] = False
        policy, _ = build_policy_from_config(raw_cfg)
        if isinstance(raw_cfg.get("eval"), dict):
            raw_eval_section = raw_cfg["eval"]

    chunk_size = int(args.chunk_size if args.chunk_size is not None else raw_eval_section.get("chunk_size", 16))
    view_batch = (
        args.max_batch_views
        if args.max_batch_views is not None
        else (
            args.view_batch_size
            if args.view_batch_size is not None
            else int(raw_eval_section.get("max_batch_views", raw_eval_section.get("view_batch_size", 10)))
        )
    )
    button_threshold = float(
        args.button_threshold
        if args.button_threshold is not None
        else raw_eval_section.get("button_threshold", 0.5)
    )

    maps_list = _parse_maps(args.maps, args.map_single)
    offline_shards_only = (args.shards_dir is not None) and (args.release is None)

    eval_rounds: list[EvalRoundData] = []
    match_ids: list[str] = []
    hub: CounterStrikeHub | None = None

    if offline_shards_only:
        eval_rounds = load_eval_rounds_from_shards(
            args.shards_dir,
            split=eff_split,
            maps=maps_list,
            max_rounds=args.max_rounds,
            action_space=ActionSpace(policy.cfg.action_space),
        )
        seen_mids: list[str] = []
        for er in eval_rounds:
            if er.match_id not in seen_mids:
                seen_mids.append(er.match_id)
        match_ids = seen_mids
        obs_transform = make_lazy_rgb_obs_transform(
            shards_dir=args.shards_dir,
            width=int(policy.cfg.img_width),
            height=int(policy.cfg.img_height),
            target_fps=int(eval_cfg.sample_hz),
        )
    else:
        hub = CounterStrikeHub(
            release=eval_cfg.release,
            cache_dir=args.cache_dir,
            revision=args.hf_revision,
        )
        target_maps: list[str | None] = list(maps_list) if maps_list else [None]
        split_name = eff_split or "val"
        for mname in target_maps:
            m_ids, rounds = load_split_eval_rounds(
                hub,
                split_name,
                eval_config=eval_cfg,
                norm_stats=None,
                map_name=mname,
                max_matches=args.max_matches,
                allow_test=True,
            )
            for mid in m_ids:
                if mid not in match_ids:
                    match_ids.append(mid)
            eval_rounds.extend(rounds)
            if args.max_rounds is not None and len(eval_rounds) >= int(args.max_rounds):
                eval_rounds = eval_rounds[: int(args.max_rounds)]
                break
        if args.max_rounds is not None:
            eval_rounds = eval_rounds[: int(args.max_rounds)]

        obs_transform = make_lazy_rgb_obs_transform(
            hub=hub if args.shards_dir is None else None,
            shards_dir=args.shards_dir,
            width=int(policy.cfg.img_width),
            height=int(policy.cfg.img_height),
            target_fps=int(eval_cfg.sample_hz),
        )

    covered_frames = 0
    total_alive_frames = 0

    def _counting_obs_transform(er: EvalRoundData, obs: dict[str, Any]) -> dict[str, Any]:
        nonlocal covered_frames, total_alive_frames
        out_obs = obs_transform(er, obs)
        vf = out_obs.get("valid_frames")
        rv = out_obs.get("rgb_valid")
        if vf is not None:
            vf_b = vf.astype(bool)
            total_alive_frames += int(vf_b.sum())
            if rv is not None:
                covered_frames += int((vf_b & rv.astype(bool)).sum())
            else:
                covered_frames += int(vf_b.sum())
        return out_obs

    eval_res = evaluate_stage2_policy(
        eval_rounds,
        policy,
        eval_config=eval_cfg,
        obs_transform=_counting_obs_transform,
        device=args.device,
        chunk_size=chunk_size,
        context_len=args.context_len,
        view_batch_size=int(view_batch),
        overlap=int(args.overlap),
        button_threshold=button_threshold,
        use_expected_aim=bool(args.use_expected_aim),
        include_persistence=True,
        include_zero_prev_action=True,
    )

    rgb_coverage = (
        float(covered_frames / total_alive_frames) if total_alive_frames > 0 else None
    )
    logger.info(
        "Evaluated %d rounds across %d matches (alive RGB coverage: %d/%d = %s)",
        len(eval_rounds),
        len(match_ids),
        covered_frames,
        total_alive_frames,
        _fmt_opt(rgb_coverage),
    )

    video_paths: list[str] = []
    if args.visualize and eval_rounds and int(args.num_viz_rounds) > 0:
        vid_dir = Path(args.video_dir) if args.video_dir is not None else (Path(args.out_dir) / "videos")
        vid_dir.mkdir(parents=True, exist_ok=True)
        viz_pred = Stage2PolicyActionPredictor(
            policy,
            action_space=ActionSpace(policy.cfg.action_space),
            device=args.device,
            chunk_size=chunk_size,
            context_len=args.context_len,
            view_batch_size=int(view_batch),
            overlap=int(args.overlap),
            zero_prev_action=False,
            button_threshold=button_threshold,
            use_expected_aim=bool(args.use_expected_aim),
        )
        for idx, er in enumerate(eval_rounds[: int(args.num_viz_rounds)]):
            if len(er.ticks) == 0:
                continue
            obs = obs_transform(er, build_round_observations(er))
            pred = viz_pred.predict(obs)
            out_mp4 = vid_dir / f"round_{idx:02d}_{er.match_id}_r{er.round_idx}.mp4"
            export_eval_round_overlay(
                er,
                obs["rgb"],
                pred,
                out_mp4,
                max_frames=int(args.video_max_frames),
                fps=int(args.video_fps),
                button_threshold=button_threshold,
            )
            video_paths.append(str(out_mp4))

    report: dict[str, Any] = {
        "split": eff_split,
        "release": "shards" if offline_shards_only else eval_cfg.release,
        "maps": maps_list,
        "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
        "policy_config": str(args.policy_config) if args.policy_config is not None else None,
        "global_step": ckpt_meta.get("global_step"),
        "shards_dir": str(args.shards_dir) if args.shards_dir is not None else None,
        "n_matches": len(match_ids),
        "n_rounds": len(eval_rounds),
        "rgb_coverage": rgb_coverage,
        "chunking": {
            "chunk_size": chunk_size,
            "context_len": args.context_len,
            "view_batch_size": int(view_batch),
            "overlap": int(args.overlap),
        },
        "summary": eval_res["summary"],
        "predictors": eval_res["predictors"],
        "videos": video_paths,
    }

    json_path, md_path = write_eval_report(report, args.out_dir, prefix=args.out_prefix)
    sanitized_summary = _sanitize_for_json(eval_res["summary"])
    md_extra = _format_stage2_summary_md(sanitized_summary)
    _atomic_write_text(md_path, md_path.read_text(encoding="utf-8") + md_extra)

    print(
        json.dumps(
            _sanitize_for_json(
                {
                    "n_matches": len(match_ids),
                    "n_rounds": len(eval_rounds),
                    "rgb_coverage": rgb_coverage,
                    "json_report": str(json_path),
                    "md_report": str(md_path),
                    "videos": video_paths,
                    "summary": sanitized_summary,
                }
            ),
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
