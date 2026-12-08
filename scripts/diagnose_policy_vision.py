#!/usr/bin/env python3
"""Diagnose visual sensitivity, `prev_action` copycat collapse, and heatmap localization."""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from cs2rl.live.ppo import _bernoulli_kl, _categorical_kl
from cs2rl.models.action_space import BUTTON_NAMES, ActionSpace
from cs2rl.models.policy import VisualActionPolicy, build_policy_from_config

_FIRE_BTN_INDEX = BUTTON_NAMES.index("fire")
_FWD_BTN_INDEX = BUTTON_NAMES.index("forward")


def load_policy_diagnostic(
    checkpoint_path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[VisualActionPolicy, dict[str, Any]]:
    """Load a `VisualActionPolicy` checkpoint with `strict=False` and exact key reporting."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg = dict(payload.get("config") or {}) if isinstance(payload, Mapping) else {}
    cfg_copy = copy.deepcopy(raw_cfg) if raw_cfg else {"model": {}}
    policy, _ = build_policy_from_config(
        cfg_copy,
        model_overrides={"pretrained": False, "freeze_backbone": True},
    )

    raw_sd = None
    if isinstance(payload, Mapping):
        for key in ("model", "model_state_dict", "state_dict"):
            if isinstance(payload.get(key), Mapping):
                raw_sd = payload[key]
                break
    if raw_sd is None:
        raise ValueError(f"Could not extract state_dict from checkpoint: {ckpt_path}")

    cleaned = {
        (k[len("module.") :] if k.startswith("module.") else k): v for k, v in raw_sd.items()
    }
    missing, unexpected = policy.load_state_dict(cleaned, strict=False)
    policy.to(torch.device(device))
    policy.eval()

    meta = {
        "checkpoint": str(ckpt_path),
        "update": payload.get("update") if isinstance(payload, Mapping) else None,
        "global_step": payload.get("global_step") if isinstance(payload, Mapping) else None,
        "epoch": payload.get("epoch") if isinstance(payload, Mapping) else None,
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
        "policy_config": {
            "backbone": policy.cfg.backbone,
            "d_model": int(policy.cfg.d_model),
            "n_layers": int(policy.cfg.n_layers),
            "n_heads": int(policy.cfg.n_heads),
            "img_height": int(policy.cfg.img_height),
            "img_width": int(policy.cfg.img_width),
            "use_aux_heads": bool(policy.cfg.use_aux_heads),
            "use_spatial_aim_readout": bool(policy.cfg.use_spatial_aim_readout),
            "use_prev_action_norm": bool(policy.cfg.use_prev_action_norm),
            "prev_action_scale": float(policy.cfg.prev_action_scale),
            "prev_action_dropout": float(policy.cfg.prev_action_dropout),
            "disable_prev_action": bool(policy.cfg.disable_prev_action),
        },
    }
    return policy, meta


def _kl_between_outputs(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]) -> float:
    kl = (
        _categorical_kl(a["pitch_logits"].float(), b["pitch_logits"].float())
        + _categorical_kl(a["yaw_logits"].float(), b["yaw_logits"].float())
        + _bernoulli_kl(a["button_logits"].float(), b["button_logits"].float()).sum(dim=-1)
        + _categorical_kl(a["weapon_logits"].float(), b["weapon_logits"].float())
    )
    return float(kl.mean().item())


def _extract_last_step(outputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v[:, -1] for k, v in outputs.items()}


def diagnose_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    seq_len: int = 4,
) -> dict[str, Any]:
    """Run synthetic RGB vs `prev_action`, `zero_prev_action`, and heatmap diagnostics."""
    dev = torch.device(device)
    policy, meta = load_policy_diagnostic(checkpoint_path, device=dev)
    h = int(policy.cfg.img_height or 252)
    w = int(policy.cfg.img_width or 448)
    t_len = max(1, int(seq_len))
    n_btn = int(policy.cfg.action_space.num_buttons)
    action_space = ActionSpace(policy.cfg.action_space)

    rgb_black = torch.zeros((1, t_len, 3, h, w), dtype=torch.uint8, device=dev)
    rgb_white = torch.full((1, t_len, 3, h, w), 255, dtype=torch.uint8, device=dev)

    rgb_patch_left = torch.zeros((1, t_len, 3, h, w), dtype=torch.uint8, device=dev)
    rgb_patch_left[
        ...,
        int(0.35 * h) : int(0.65 * h),
        int(0.14 * w) : int(0.32 * w),
    ] = 255

    rgb_patch_right = torch.zeros((1, t_len, 3, h, w), dtype=torch.uint8, device=dev)
    rgb_patch_right[
        ...,
        int(0.35 * h) : int(0.65 * h),
        int(0.68 * w) : int(0.86 * w),
    ] = 255

    btns_strong = torch.zeros((1, t_len, n_btn), dtype=torch.float32, device=dev)
    btns_strong[..., _FWD_BTN_INDEX] = 1.0
    btns_strong[..., _FIRE_BTN_INDEX] = 1.0
    strong_prev_action = {
        "valid": torch.ones((1, t_len), dtype=torch.bool, device=dev),
        "delta_pitch": torch.full((1, t_len), 5.0, dtype=torch.float32, device=dev),
        "delta_yaw": torch.full((1, t_len), -15.0, dtype=torch.float32, device=dev),
        "buttons": btns_strong,
        "weapon_class": torch.zeros((1, t_len), dtype=torch.long, device=dev),
    }

    with torch.inference_mode():
        out_black = _extract_last_step(
            policy(rgb_black, prev_action=None, return_aux=policy.cfg.use_aux_heads)
        )
        out_white = _extract_last_step(
            policy(rgb_white, prev_action=None, return_aux=policy.cfg.use_aux_heads)
        )
        out_left = _extract_last_step(
            policy(rgb_patch_left, prev_action=None, return_aux=policy.cfg.use_aux_heads)
        )
        out_right = _extract_last_step(
            policy(rgb_patch_right, prev_action=None, return_aux=policy.cfg.use_aux_heads)
        )
        out_strong_prev = _extract_last_step(
            policy(rgb_black, prev_action=strong_prev_action, return_aux=False)
        )

    vis_yaw_max_diff = float((out_white["yaw_logits"] - out_black["yaw_logits"]).abs().max().item())
    vis_pitch_max_diff = float(
        (out_white["pitch_logits"] - out_black["pitch_logits"]).abs().max().item()
    )
    vis_button_max_diff = float(
        (out_white["button_logits"] - out_black["button_logits"]).abs().max().item()
    )
    vis_kl = _kl_between_outputs(out_white, out_black)

    prev_yaw_max_diff = float(
        (out_strong_prev["yaw_logits"] - out_black["yaw_logits"]).abs().max().item()
    )
    prev_pitch_max_diff = float(
        (out_strong_prev["pitch_logits"] - out_black["pitch_logits"]).abs().max().item()
    )
    prev_button_max_diff = float(
        (out_strong_prev["button_logits"] - out_black["button_logits"]).abs().max().item()
    )
    prev_kl = _kl_between_outputs(out_strong_prev, out_black)

    prev_vs_vis_yaw_ratio = prev_yaw_max_diff / max(vis_yaw_max_diff, 1e-8)
    prev_vs_vis_kl_ratio = prev_kl / max(vis_kl, 1e-8)

    yaw_centers = torch.as_tensor(action_space.yaw_centers, dtype=torch.float32, device=dev)
    yaw_center_bin = int(action_space.config.yaw_bins // 2)

    probes = {
        "black": out_black,
        "white": out_white,
        "patch_left": out_left,
        "patch_right": out_right,
    }
    zero_prev_probes: dict[str, dict[str, Any]] = {}
    heatmap_probes: dict[str, dict[str, Any]] = {}

    for name, out in probes.items():
        y_probs = F.softmax(out["yaw_logits"].float(), dim=-1).squeeze(0)
        e_yaw = float((y_probs * yaw_centers).sum().item())
        p_yaw_zero = float(y_probs[yaw_center_bin].item())
        fire_p = float(torch.sigmoid(out["button_logits"][0, _FIRE_BTN_INDEX].float()).item())
        zero_prev_probes[name] = {
            "p_yaw_zero": p_yaw_zero,
            "abs_e_yaw": abs(e_yaw),
            "e_yaw": e_yaw,
            "fire_p": fire_p,
        }
        if "aux_enemy_heatmap_logits" in out:
            hm = out["aux_enemy_heatmap_logits"].float().squeeze(0)
            gh, gw = hm.shape
            hm_sig = torch.sigmoid(hm)
            hm_prob = F.softmax(hm.flatten(), dim=-1)
            hm_entropy = float(-(hm_prob * hm_prob.clamp_min(1e-12).log()).sum().item())
            hm_norm_entropy = hm_entropy / max(1e-8, math.log(hm.numel()))
            peak_idx = int(torch.argmax(hm_sig.flatten()).item())
            heatmap_probes[name] = {
                "hm_peak": float(hm_sig.max().item()),
                "hm_mean": float(hm_sig.mean().item()),
                "hm_entropy": hm_entropy,
                "hm_norm_entropy": hm_norm_entropy,
                "hm_peak_yx": [int(peak_idx // gw), int(peak_idx % gw)],
            }

    patch_yaw_left = zero_prev_probes["patch_left"]["e_yaw"]
    patch_yaw_right = zero_prev_probes["patch_right"]["e_yaw"]
    patch_yaw_diff = patch_yaw_left - patch_yaw_right

    p_yaw_zero_mean = sum(v["p_yaw_zero"] for v in zero_prev_probes.values()) / len(zero_prev_probes)
    abs_e_yaw_mean = sum(v["abs_e_yaw"] for v in zero_prev_probes.values()) / len(zero_prev_probes)
    fire_p_mean = sum(v["fire_p"] for v in zero_prev_probes.values()) / len(zero_prev_probes)

    heatmap_summary: dict[str, Any] | None = None
    if heatmap_probes:
        heatmap_summary = {
            "hm_peak_mean": sum(v["hm_peak"] for v in heatmap_probes.values()) / len(heatmap_probes),
            "hm_peak_max": max(v["hm_peak"] for v in heatmap_probes.values()),
            "hm_mean_avg": sum(v["hm_mean"] for v in heatmap_probes.values()) / len(heatmap_probes),
            "hm_entropy_mean": sum(v["hm_entropy"] for v in heatmap_probes.values())
            / len(heatmap_probes),
            "hm_norm_entropy_mean": sum(v["hm_norm_entropy"] for v in heatmap_probes.values())
            / len(heatmap_probes),
            "probes": heatmap_probes,
        }

    flags = {
        "copycat_collapse": prev_vs_vis_kl_ratio > 2.0,
        "yaw_zero_collapse": p_yaw_zero_mean > 0.70,
        "flat_heatmap": (heatmap_summary is not None and heatmap_summary["hm_peak_max"] < 0.15),
    }

    return {
        **meta,
        "sensitivity": {
            "vis_yaw_max_diff": vis_yaw_max_diff,
            "vis_pitch_max_diff": vis_pitch_max_diff,
            "vis_button_max_diff": vis_button_max_diff,
            "vis_kl": vis_kl,
            "prev_yaw_max_diff": prev_yaw_max_diff,
            "prev_pitch_max_diff": prev_pitch_max_diff,
            "prev_button_max_diff": prev_button_max_diff,
            "prev_kl": prev_kl,
            "prev_vs_vis_yaw_ratio": prev_vs_vis_yaw_ratio,
            "prev_vs_vis_kl_ratio": prev_vs_vis_kl_ratio,
        },
        "zero_prev_action": {
            "p_yaw_zero_mean": p_yaw_zero_mean,
            "abs_e_yaw_mean": abs_e_yaw_mean,
            "fire_p_mean": fire_p_mean,
            "patch_yaw_left": patch_yaw_left,
            "patch_yaw_right": patch_yaw_right,
            "patch_yaw_diff": patch_yaw_diff,
            "probes": zero_prev_probes,
        },
        "aux_heatmap": heatmap_summary,
        "flags": flags,
    }


def _print_report(rep: dict[str, Any]) -> None:
    sens = rep["sensitivity"]
    zp = rep["zero_prev_action"]
    hm = rep["aux_heatmap"]
    cfg = rep["policy_config"]
    print(f"=== Checkpoint: {rep['checkpoint']} ===")
    print(
        f"  meta: update={rep['update']} global_step={rep['global_step']} epoch={rep['epoch']} "
        f"missing={rep['missing_keys']} unexpected={rep['unexpected_keys']}"
    )
    print(
        f"  cfg: readout={cfg['use_spatial_aim_readout']} prev_norm={cfg['use_prev_action_norm']} "
        f"prev_scale={cfg['prev_action_scale']} prev_drop={cfg['prev_action_dropout']} "
        f"disable_prev={cfg['disable_prev_action']}"
    )
    print(
        f"  vis(black->white): yaw_diff={sens['vis_yaw_max_diff']:.4f} "
        f"pitch_diff={sens['vis_pitch_max_diff']:.4f} "
        f"btn_diff={sens['vis_button_max_diff']:.4f} kl_vis={sens['vis_kl']:.4f}"
    )
    print(
        f"  prev_action(none->strong): yaw_diff={sens['prev_yaw_max_diff']:.4f} "
        f"pitch_diff={sens['prev_pitch_max_diff']:.4f} "
        f"btn_diff={sens['prev_button_max_diff']:.4f} kl_prev={sens['prev_kl']:.4f}"
    )
    print(
        f"  ratios: prev_vs_vis_yaw_ratio={sens['prev_vs_vis_yaw_ratio']:.2f}x "
        f"prev_vs_vis_kl_ratio={sens['prev_vs_vis_kl_ratio']:.2f}x"
    )
    print(
        f"  zero_prev_action: P(yaw=0)_black={zp['probes']['black']['p_yaw_zero']:.4f} "
        f"P(yaw=0)_mean={zp['p_yaw_zero_mean']:.4f} "
        f"|E[yaw]|_black={zp['probes']['black']['abs_e_yaw']:.4f} "
        f"fire_p_black={zp['probes']['black']['fire_p']:.4f} "
        f"fire_p_white={zp['probes']['white']['fire_p']:.4f}"
    )
    print(
        f"  patch_yaw(+left/-right): left={zp['patch_yaw_left']:.4f} "
        f"right={zp['patch_yaw_right']:.4f} diff(L-R)={zp['patch_yaw_diff']:.4f}"
    )
    if hm is not None:
        pb = hm["probes"]
        print(
            f"  aux_heatmap: peak(black/left/right)={pb['black']['hm_peak']:.4f}/"
            f"{pb['patch_left']['hm_peak']:.4f}/{pb['patch_right']['hm_peak']:.4f} "
            f"mean_avg={hm['hm_mean_avg']:.4f} entropy={hm['hm_entropy_mean']:.3f} "
            f"norm_ent={hm['hm_norm_entropy_mean']:.4f} "
            f"peak_yx(L/R)={pb['patch_left']['hm_peak_yx']}/{pb['patch_right']['hm_peak_yx']}"
        )
    else:
        print("  aux_heatmap: disabled (use_aux_heads=False)")
    print(f"  flags: {rep['flags']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose CS2 visual policy sensitivity vs prev_action copycat behavior"
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=["runs/stage2b_awr/best.pt", "runs/online_ppo_combat_v8/update_0090.pt"],
        help="Checkpoint path(s) to evaluate",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seq-len", type=int, default=4)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    reports: list[dict[str, Any]] = []
    for ckpt in args.checkpoints:
        rep = diagnose_checkpoint(ckpt, device=args.device, seq_len=args.seq_len)
        reports.append(rep)
        _print_report(rep)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(reports, f, indent=2)


if __name__ == "__main__":
    main()
