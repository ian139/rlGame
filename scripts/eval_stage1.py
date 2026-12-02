"""CLI entrypoint for Stage 1 Parquet-only 4-slice and SetIQLCritic offline evaluation."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from cs2rl.train.device import configure_mps_watermarks

# Configure MPS watermarks before importing torch or allocating Metal buffers.
configure_mps_watermarks(0.25, 0.15)

import torch  # noqa: E402

from cs2rl.data.hub import CounterStrikeHub  # noqa: E402
from cs2rl.data.parquet_trajectory import (  # noqa: E402
    NormStats,
    TrajectoryBuildConfig,
    prepare_stage1_cache,
)
from cs2rl.eval.offline_action import (  # noqa: E402
    PersistenceActionPredictor,
    PriorActionPredictor,
    RandomActionPredictor,
    ZeroActionPredictor,
    _atomic_write_text,
    _sanitize_for_json,
    evaluate_4_slices,
    evaluate_critic,
    evaluate_critic_diagnostics,
    load_eval_stage1_config,
    write_eval_report,
)
from cs2rl.train.train_critic import (  # noqa: E402
    load_critic_checkpoint,
    load_split_eval_rounds,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stage 1 Parquet-only 4-slice offline benchmark and critic evaluation."
    )
    parser.add_argument("--config", default="configs/eval_stage1.yaml")
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument(
        "--allow-test-eval",
        action="store_true",
        help="Required explicit confirmation flag to run evaluation on the held-out test split.",
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--norm-stats", default=None)
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=["zero", "random", "prior", "persistence"],
        choices=("zero", "random", "prior", "persistence", "none"),
    )
    parser.add_argument("--out-dir", default="runs/stage1")
    parser.add_argument("--out-prefix", default=None)
    parser.add_argument("--cache-dir", default=".cache/cs2")
    parser.add_argument("--hf-revision", default=None)
    parser.add_argument("--traj-cache-dir", default=".cache/cs2/stage1_traj")
    parser.add_argument("--map", dest="map_name", default=None)
    parser.add_argument("--max-matches", type=int, default=None)
    parser.add_argument("--max-train-matches-for-prior", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--n-bootstrap", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Run Option 1 Gates A (shuffled-action control), B (5-bucket ROC-AUC), and C (MC calibration).",
    )
    parser.add_argument("--diagnostics-out", default=None)
    return parser


def _resolve_train_paths_for_prior(
    hub: CounterStrikeHub,
    *,
    traj_cache_dir: str | Path,
    tick_stride: int,
    map_name: str | None,
    max_matches: int | None,
) -> list[Path]:
    train_dir = Path(traj_cache_dir) / hub.release / "train"
    train_ids = hub.split_match_ids(split="train", map_name=map_name)
    if max_matches is not None:
        train_ids = train_ids[: int(max_matches)]
    expected_paths = [train_dir / f"{mid}.pt" for mid in train_ids]
    if expected_paths and all(p.exists() for p in expected_paths):
        return expected_paths
    return prepare_stage1_cache(
        hub,
        "train",
        traj_cache_dir=traj_cache_dir,
        config=TrajectoryBuildConfig(
            tick_stride=int(tick_stride),
            require_10_players=True,
            include_visibility=False,
        ),
        map_name=map_name,
        max_matches=max_matches,
        overwrite=False,
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.split == "test" and not args.allow_test_eval:
        print(
            "Refusing to evaluate '--split test' without explicit '--allow-test-eval' confirmation.",
            file=sys.stderr,
        )
        return 2

    eval_cfg = load_eval_stage1_config(args.config)
    configure_mps_watermarks(eval_cfg.mps.high_watermark_ratio, eval_cfg.mps.low_watermark_ratio)
    _ = torch.__version__

    loaded_ckpt = None
    norm_stats: NormStats | None = None
    if args.checkpoint is not None:
        loaded_ckpt = load_critic_checkpoint(
            args.checkpoint,
            device=args.device,
            mps_high=eval_cfg.mps.high_watermark_ratio,
            mps_low=eval_cfg.mps.low_watermark_ratio,
            fallback_norm_stats_path=args.norm_stats,
        )
        norm_stats = loaded_ckpt.norm_stats
    elif args.norm_stats is not None:
        norm_stats = NormStats.load_json(args.norm_stats)

    hub = CounterStrikeHub(
        release=eval_cfg.release,
        cache_dir=args.cache_dir,
        revision=args.hf_revision,
    )

    selected_baselines = [b for b in args.baselines if b != "none"]
    if "none" in args.baselines:
        selected_baselines = []

    prior_predictor: PriorActionPredictor | None = None
    if "prior" in selected_baselines:
        train_paths = _resolve_train_paths_for_prior(
            hub,
            traj_cache_dir=args.traj_cache_dir,
            tick_stride=eval_cfg.tick_stride,
            map_name=args.map_name,
            max_matches=args.max_train_matches_for_prior,
        )
        prior_predictor = PriorActionPredictor.from_trajectories(
            train_paths,
            require_train_split=True,
        )

    match_ids, eval_rounds = load_split_eval_rounds(
        hub,
        args.split,
        eval_config=eval_cfg,
        norm_stats=norm_stats,
        map_name=args.map_name,
        max_matches=args.max_matches,
        allow_test=bool(args.allow_test_eval),
    )

    critic_res: dict[str, Any] | None = None
    diag_res: dict[str, Any] | None = None
    diag_path: Path | None = None
    if loaded_ckpt is not None:
        if args.diagnostics:
            diag_full = evaluate_critic_diagnostics(
                loaded_ckpt.critic,
                eval_rounds,
                config=eval_cfg,
                device=args.device,
                batch_size=args.batch_size,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
                gamma=float(loaded_ckpt.critic.config.gamma),
                n_step=int(loaded_ckpt.critic.config.n_step),
            )
            critic_res = diag_full.pop("critic_eval")
            diag_res = diag_full
            diag_name = (
                args.diagnostics_out
                if args.diagnostics_out is not None
                else f"{args.split}_diagnostics_option1.json"
            )
            diag_path = (
                Path(diag_name)
                if (Path(diag_name).is_absolute() or Path(diag_name).parent != Path("."))
                else (Path(args.out_dir) / diag_name)
            )
            diag_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(
                diag_path,
                json.dumps(_sanitize_for_json(diag_res), indent=2, allow_nan=False) + "\n",
            )
        else:
            critic_res = evaluate_critic(
                loaded_ckpt.critic,
                eval_rounds,
                config=eval_cfg,
                device=args.device,
                batch_size=args.batch_size,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
                gamma=float(loaded_ckpt.critic.config.gamma),
            )

    seed = int(args.seed if args.seed is not None else eval_cfg.bootstrap.seed)
    predictors_res: dict[str, Any] = {}
    for bname in selected_baselines:
        if bname == "zero":
            pred = ZeroActionPredictor()
        elif bname == "random":
            pred = RandomActionPredictor(seed=seed)
        elif bname == "prior":
            assert prior_predictor is not None
            pred = prior_predictor
        elif bname == "persistence":
            pred = PersistenceActionPredictor()
        else:
            raise ValueError(f"Unknown baseline: {bname!r}")
        predictors_res[bname] = evaluate_4_slices(eval_rounds, pred, config=eval_cfg)

    split_heuristics: dict[str, Any] = {}
    if critic_res is not None and isinstance(critic_res.get("buckets"), dict):
        for bname in ("overall", "gt_0_5", "le_0_5", "le_0_25", "mid_0_25_to_0_5"):
            bstats = critic_res["buckets"].get(bname)
            if isinstance(bstats, dict):
                split_heuristics[bname] = bstats.get("auc_heuristic")

    reference_notes: dict[str, Any] = {
        "pre_stage1_recon_dust2_heuristic": {
            "note": "Pre-Stage-1 recon / Dust II probe heuristic (not 1k test)",
            "overall": 0.8308,
            "late": 0.9340,
        },
        "1k_val_heuristic": {
            "note": "1k val split heuristic (43 matches, 722 rounds)",
            "overall": 0.8214,
            "late_gt_0_5": 0.9255,
            "le_0_5": 0.6609,
        },
        f"1k_{args.split}_measured_heuristic": {
            "note": f"1k {args.split} measured heuristic ({len(match_ids)} matches, {len(eval_rounds)} rounds)",
            **split_heuristics,
        },
    }

    prefix = args.out_prefix or ("val_report" if args.split == "val" else "test_report")
    report: dict[str, Any] = {
        "split": args.split,
        "release": eval_cfg.release,
        "hf_revision": args.hf_revision,
        "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
        "n_matches": len(match_ids),
        "n_rounds": len(eval_rounds),
        "eval_config": asdict(eval_cfg),
        "critic": critic_res,
        "diagnostics": diag_res,
        "reference_notes": reference_notes,
        "predictors": predictors_res,
    }
    json_path, md_path = write_eval_report(report, args.out_dir, prefix=prefix)
    print(
        json.dumps(
            {
                "split": args.split,
                "n_matches": len(match_ids),
                "n_rounds": len(eval_rounds),
                "json_report": str(json_path),
                "md_report": str(md_path),
                "diagnostics_json": str(diag_path) if diag_path is not None else None,
                "all_gates_passed": diag_res.get("all_gates_passed") if diag_res is not None else None,
                "val_auc_le_0_5": critic_res.get("val_auc_le_0_5") if critic_res else None,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
