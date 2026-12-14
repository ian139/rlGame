#!/usr/bin/env python3
"""Train and evaluate the enemy perception model (eyes + brain, stage 2).

Train on packed shards with `perception.npz` targets; evaluate on a held-out shard set (the
yardstick) with the stage-3 error-model metrics: per distance band recall, yaw/pitch error
(median, p90) and relative distance error; false positives per frame on no-enemy and teammate-only
frames; a confidence reliability table; forward time for a batch of 10 frames.

  python scripts/train_perception.py --shards-dir S --val-shards-dir Y --run-dir R \
      --init-policy runs/arm_b_123h_40k/best.pt --steps 20000
  python scripts/train_perception.py --eval-only R/best.pt --val-shards-dir Y --run-dir R
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cs2rl.data.pack import ShardGroupedSampler
from cs2rl.data.perception_dataset import PerceptionShardDataset
from cs2rl.models.perception import (
    PerceptionConfig,
    PerceptionNet,
    build_targets,
    decode,
    live_keep_mask,
    load_backbone_from_policy,
    negative_loss,
    perception_loss,
    uv_to_angles,
)
from cs2rl.train.checkpoint import PreemptionHandler
from cs2rl.train.train_policy import policy_collate_fn

BANDS = ((0, 500), (500, 1000), (1000, 2000), (2000, 1e9))


def _uv(yaw: torch.Tensor, pitch: torch.Tensor, p00: torch.Tensor, p11: torch.Tensor):
    u = 0.5 - torch.tan(torch.deg2rad(yaw)) * p00[..., None] / 2.0
    v = 0.5 + torch.tan(torch.deg2rad(pitch)) * p11[..., None] / 2.0
    return u, v


def _frames(batch: dict, device: torch.device):
    """Flatten (B, 1, T, ...) windows into frames that have usable targets."""
    rgb = batch["rgb"][:, 0]
    b, t = rgb.shape[:2]
    rgb = rgb.reshape(b * t, *rgb.shape[2:])
    per = {k: v.reshape(b * t, *v.shape[2:]) for k, v in batch["perception"].items()}
    per["win"] = torch.arange(b).repeat_interleave(t)  # window within the batch, and step within it
    per["t"] = torch.arange(t).repeat(b)
    keep = per["frame_ok"]
    return rgb[keep].to(device, non_blocking=True), {k: v[keep].to(device) for k, v in per.items()}


def _amp(device: torch.device):
    if device.type != "cuda":
        return None, None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, None
    return torch.float16, torch.amp.GradScaler("cuda")


@torch.no_grad()
def _runs(seq: list[bool]) -> tuple[list[int], list[int]]:
    """Lengths of consecutive True runs and False runs in a sequence."""
    on, off, n, cur = [], [], 0, None
    for x in seq:
        if x == cur:
            n += 1
        else:
            if cur is not None:
                (on if cur else off).append(n)
            cur, n = x, 1
    if cur is not None:
        (on if cur else off).append(n)
    return on, off


def _run_summary(lengths: list[int]) -> dict:
    a = np.array(lengths, dtype=np.float64)
    if not len(a):
        return {"n": 0}
    hist = {}
    for lo, hi in ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 10**9)):
        hist[f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10**9 else f"{lo}+")] = int(((a >= lo) & (a <= hi)).sum())
    return {"n": int(len(a)), "mean": float(a.mean()), "p50": float(np.median(a)), "p90": float(np.quantile(a, 0.9)), "hist": hist}


def temporal_stats(tracks: dict, fp_frames: dict, link_deg: float = 2.0) -> dict:
    """Miss/detection runs per true-enemy track and persistence of false positives over consecutive frames.

    `tracks[(window, slot)]` = [(t, detected)], `fp_frames[window]` = {t: [(yaw, pitch), ...]}.
    """
    miss_runs, hit_runs = [], []
    trans = np.zeros((2, 2))  # [prev detected][now detected]
    for seq in tracks.values():
        seq.sort()
        seg: list[bool] = []
        prev_t = None
        for t, hit in seq:
            if prev_t is not None and t == prev_t + 1:
                trans[int(seg[-1]), int(hit)] += 1
            else:
                if seg:
                    h, m = _runs(seg)
                    hit_runs += h
                    miss_runs += m
                seg = []
            seg.append(bool(hit))
            prev_t = t
        if seg:
            h, m = _runs(seg)
            hit_runs += h
            miss_runs += m
    chains = []
    for per_t in fp_frames.values():
        live: list[tuple[float, float, int]] = []  # (yaw, pitch, chain length so far)
        prev_t = None
        for t in sorted(per_t):
            if prev_t is None or t != prev_t + 1:  # a frame without false positives ends every chain
                chains += [n for (_, _, n) in live]
                live = []
            nxt = []
            for y, p in per_t[t]:
                n = next((pl + 1 for (py, pp, pl) in live if np.hypot(py - y, pp - p) <= link_deg), 1)
                nxt.append((y, p, n))
            chains += [pl for (py, pp, pl) in live if not any(np.hypot(py - y, pp - p) <= link_deg for y, p, _ in nxt)]
            live, prev_t = nxt, t
        chains += [n for (_, _, n) in live]
    p_miss_after_miss = trans[0, 0] / max(1.0, trans[0].sum())
    p_miss_after_hit = trans[1, 0] / max(1.0, trans[1].sum())
    return {
        "miss_runs": _run_summary(miss_runs),
        "detection_runs": _run_summary(hit_runs),
        "p_miss_given_prev_miss": float(p_miss_after_miss),
        "p_miss_given_prev_detected": float(p_miss_after_hit),
        "transitions": trans.tolist(),
        "fp_chain_lengths": _run_summary(chains),
    }


def evaluate(net: PerceptionNet, loader, device, *, match_deg: float = 4.0, thresholds=(0.2, 0.3, 0.4, 0.5, 0.6), max_frames: int | None = None, temporal_thr: float | None = None) -> dict:
    net.eval()
    tracks: dict = {}
    fp_frames: dict = {}
    win_base = 0
    amp_dtype, _ = _amp(device)
    recs: list[tuple] = []  # matched GT: (thr, band, yaw_err, pitch_err, dist_rel_err)
    gt_n = {thr: np.zeros(len(BANDS), int) for thr in thresholds}
    hit_n = {thr: np.zeros(len(BANDS), int) for thr in thresholds}
    fp_noenemy = {thr: [0, 0] for thr in thresholds}  # (fps, frames)
    fp_team = {thr: [0, 0] for thr in thresholds}
    fp_any = {thr: [0, 0] for thr in thresholds}
    calib: list[tuple[float, bool]] = []
    frames_seen = 0
    for batch in loader:
        rgb, per = _frames(batch, device)
        if len(rgb) == 0:
            continue
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = net(rgb)
        dets = decode(out, max_det=net.cfg.max_det, min_score=min(thresholds) * 0.5)
        p = {k: v.cpu().numpy() for k, v in per.items()}
        for i, d in enumerate(dets):
            dy, dp = uv_to_angles(d["u"], d["v"], p["p00"][i], p["p11"][i])
            gpos = np.nonzero(p["pos"][i])[0]
            gign = np.nonzero(p["ignore"][i])[0]
            gy, gp, gd = p["yaw"][i][gpos], p["pitch"][i][gpos], p["dist"][i][gpos]
            iy, ip = p["yaw"][i][gign], p["pitch"][i][gign]
            # Greedy match by angular distance, highest score first (dets are score-sorted).
            used = np.zeros(len(gpos), bool)
            matched = np.full(len(dy), -1)
            for j in range(len(dy)):
                if len(gpos):
                    e = np.hypot(gy - dy[j], gp - dp[j])
                    e[used] = np.inf
                    k = int(np.argmin(e))
                    if e[k] <= match_deg:
                        used[k] = True
                        matched[j] = k
            near_ignore = np.array([bool(len(gign)) and np.min(np.hypot(iy - dy[j], ip - dp[j])) <= match_deg for j in range(len(dy))], bool)
            for j in range(len(dy)):
                if matched[j] >= 0 or not near_ignore[j]:
                    calib.append((float(d["score"][j]), matched[j] >= 0))
            if temporal_thr is not None:
                keep_t = d["score"] >= temporal_thr
                w_id, t_id = win_base + int(p["win"][i]), int(p["t"][i])
                hit_t = set(matched[keep_t][matched[keep_t] >= 0].tolist())
                for k, slot in enumerate(gpos):
                    tracks.setdefault((w_id, int(slot)), []).append((t_id, k in hit_t))
                fps_t = [(float(dy[j]), float(dp[j])) for j in np.nonzero(keep_t)[0] if matched[j] < 0 and not near_ignore[j]]
                if fps_t:
                    fp_frames.setdefault(w_id, {})[t_id] = fps_t
            no_enemy = len(gpos) == 0 and len(gign) == 0
            team_only = no_enemy and bool(p["teammate_in_view"][i].any())
            for thr in thresholds:
                keep = d["score"] >= thr
                m = matched[keep]
                fps = int(((m < 0) & ~near_ignore[keep]).sum())
                fp_any[thr][0] += fps
                fp_any[thr][1] += 1
                if no_enemy:
                    fp_noenemy[thr][0] += fps
                    fp_noenemy[thr][1] += 1
                if team_only:
                    fp_team[thr][0] += fps
                    fp_team[thr][1] += 1
                hit = set(m[m >= 0].tolist())
                for k in range(len(gpos)):
                    band = next(bi for bi, (lo, hi) in enumerate(BANDS) if lo <= gd[k] < hi)
                    gt_n[thr][band] += 1
                    if k in hit:
                        hit_n[thr][band] += 1
                        j = int(np.nonzero(matched == k)[0][0])
                        recs.append((thr, band, dy[j] - gy[k], dp[j] - gp[k], (d["dist"][j] - gd[k]) / max(gd[k], 1.0)))
        frames_seen += len(rgb)
        win_base += int(batch["rgb"].shape[0])
        if max_frames is not None and frames_seen >= max_frames:
            break

    rep: dict = {"frames": frames_seen, "match_deg": match_deg, "by_threshold": {}}
    r = np.array(recs, dtype=np.float64) if recs else np.zeros((0, 5))
    for thr in thresholds:
        rt = r[r[:, 0] == thr] if len(r) else r
        bands = {}
        for bi, (lo, hi) in enumerate(BANDS):
            rb = rt[rt[:, 1] == bi] if len(rt) else rt
            n = int(gt_n[thr][bi])
            bands[f"{int(lo)}-{'inf' if hi > 1e8 else int(hi)}"] = {
                "gt": n,
                "recall": float(hit_n[thr][bi] / n) if n else None,
                "yaw_err_p50": float(np.median(np.abs(rb[:, 2]))) if len(rb) else None,
                "yaw_err_p90": float(np.quantile(np.abs(rb[:, 2]), 0.9)) if len(rb) else None,
                "pitch_err_p50": float(np.median(np.abs(rb[:, 3]))) if len(rb) else None,
                "pitch_err_p90": float(np.quantile(np.abs(rb[:, 3]), 0.9)) if len(rb) else None,
                "dist_rel_err_p50": float(np.median(np.abs(rb[:, 4]))) if len(rb) else None,
                "dist_rel_err_p90": float(np.quantile(np.abs(rb[:, 4]), 0.9)) if len(rb) else None,
            }
        tot = int(gt_n[thr].sum())
        rep["by_threshold"][str(thr)] = {
            "recall": float(hit_n[thr].sum() / tot) if tot else None,
            "gt_enemies": tot,
            "fp_per_frame_no_enemy": fp_noenemy[thr][0] / max(1, fp_noenemy[thr][1]),
            "no_enemy_frames": fp_noenemy[thr][1],
            "fp_per_frame_teammate_only": fp_team[thr][0] / max(1, fp_team[thr][1]),
            "teammate_only_frames": fp_team[thr][1],
            "fp_per_frame_all": fp_any[thr][0] / max(1, fp_any[thr][1]),
            "bands": bands,
        }
    c = np.array(calib, dtype=np.float64) if calib else np.zeros((0, 2))
    edges = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01])
    rep["reliability"] = [
        {"score_lo": float(lo), "score_hi": float(min(hi, 1.0)), "n": int(((c[:, 0] >= lo) & (c[:, 0] < hi)).sum()),
         "precision": float(c[(c[:, 0] >= lo) & (c[:, 0] < hi), 1].mean()) if ((c[:, 0] >= lo) & (c[:, 0] < hi)).any() else None}
        for lo, hi in zip(edges[:-1], edges[1:])
    ]
    if temporal_thr is not None:
        rep["temporal"] = {"threshold": temporal_thr, **temporal_stats(tracks, fp_frames)}
    net.train()
    return rep


@torch.no_grad()
def time_forward(net: PerceptionNet, device: torch.device, n_frames: int = 10, reps: int = 20) -> float:
    net.eval()
    amp_dtype, _ = _amp(device)
    x = torch.randint(0, 255, (n_frames, 3, net.cfg.img_height, net.cfg.img_width), dtype=torch.uint8, device=device)
    for _ in range(3):
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            decode(net(x))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            decode(net(x))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    net.train()
    return (time.perf_counter() - t0) / reps * 1000.0


class LiveNegatives:
    """Labelled frames of saved live chunks, held in memory, used only as negatives: the score map is
    pushed to 0 everywhere except near the teacher's enemy heatmap (and invalid frames are dropped)."""

    def __init__(self, dirs: list[str], out_grid: tuple[int, int], jpeg_prob: float, seed: int) -> None:
        frames, heat = [], []
        for d in dirs:
            for f in sorted(Path(d).glob("*.npz")):
                with np.load(f) as c:
                    ctx, n = int(c["ctx_len"]), int(c["aux_enemy_los"].shape[0])
                    ok = c["aux_valid"].astype(bool)
                    frames.append(c["rgb"][ctx : ctx + n][ok])
                    heat.append(c["aux_heatmap"][ok])
        self.frames = np.concatenate(frames)
        self.keep = live_keep_mask(np.concatenate(heat), out_grid)
        self.jpeg_prob = jpeg_prob
        self.rng = np.random.default_rng(seed)

    def sample(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        idx = self.rng.integers(0, len(self.frames), k)
        fr = self.frames[idx]
        if self.jpeg_prob > 0:
            import io

            from PIL import Image

            for j in np.flatnonzero(self.rng.random(k) < self.jpeg_prob):
                buf = io.BytesIO()
                Image.fromarray(fr[j]).save(buf, "JPEG", quality=int(self.rng.integers(30, 96)))
                buf.seek(0)
                fr[j] = np.asarray(Image.open(buf).convert("RGB"))
        return fr, self.keep[idx]


def merge_batches(a: dict, b: dict) -> dict:
    """Stack two collated batches along the window axis (only the keys training reads)."""
    return {"rgb": torch.cat([a["rgb"], b["rgb"]]),
            "perception": {k: torch.cat([a["perception"][k], b["perception"][k]]) for k in a["perception"]}}


def train_batches(args, epoch: int):
    """One epoch over the primary shards; with --synth-shards-dir each batch also gets
    --synth-windows extra windows from the synthetic set (cycled), on top of the primary ones."""
    real = _loader(args.shards_dir, train=True, args=args, seed=args.seed + epoch)
    real.sampler.set_epoch(epoch)
    if not args.synth_shards_dir:
        yield from real
        return
    synth = _loader(args.synth_shards_dir, train=True, args=args, seed=args.seed + 7919 + epoch, batch_windows=args.synth_windows)
    s_epoch = epoch
    synth.sampler.set_epoch(s_epoch)
    s_it = iter(synth)
    for batch in real:
        try:
            s = next(s_it)
        except StopIteration:
            s_epoch += 1000
            synth.sampler.set_epoch(s_epoch)
            s_it = iter(synth)
            s = next(s_it)
        yield merge_batches(batch, s)


def _loader(root: str, *, train: bool, args, seed: int = 0, batch_windows: int | None = None) -> DataLoader:
    bw = batch_windows or args.batch_windows
    ds = PerceptionShardDataset(
        root,
        cache_shards=4,
        crop_steps=args.crop if train or args.eval_crop is None else args.eval_crop,
        crop_mode="event_jitter" if train else "center",
        recompress_prob=args.recompress_prob if train else 0.0,
        enemy_crop_prob=args.enemy_crop_prob if train else 0.0,
        label_rule=args.label_rule,
    )
    if train:
        sampler = ShardGroupedSampler(ds.manifest, seed=seed, ring_shards=4, balanced=True)
        return DataLoader(ds, batch_size=bw, sampler=sampler, num_workers=args.workers,
                          collate_fn=policy_collate_fn, drop_last=True, persistent_workers=args.workers > 0)
    return DataLoader(ds, batch_size=bw, shuffle=False, num_workers=args.workers, collate_fn=policy_collate_fn)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shards-dir")
    ap.add_argument("--synth-shards-dir", default=None, help="extra (e.g. cs2.c) shards mixed into every batch")
    ap.add_argument("--synth-windows", type=int, default=2, help="windows per batch from --synth-shards-dir, added to --batch-windows")
    ap.add_argument("--live-neg-dir", action="append", default=None, help="saved live chunk dir(s) used as negatives (see LiveNegatives)")
    ap.add_argument("--live-neg-frames", type=int, default=16, help="live negative frames added to every batch")
    ap.add_argument("--live-neg-weight", type=float, default=1.0)
    ap.add_argument("--init-perception", default=None, help="start from this perception checkpoint's weights (fine-tune)")
    ap.add_argument("--val-shards-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--init-policy", default=None, help="VisualActionPolicy checkpoint for the backbone")
    ap.add_argument("--eval-only", default=None, help="perception checkpoint to evaluate")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-windows", type=int, default=4)
    ap.add_argument("--crop", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--backbone-lr-scale", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--recompress-prob", type=float, default=0.8)
    ap.add_argument("--enemy-crop-prob", type=float, default=0.8, help="train crops placed over an enemy in view")
    ap.add_argument("--label-rule", choices=("sim", "agree"), default="sim", help="positive definition (see PerceptionShardDataset)")
    ap.add_argument("--temporal-thr", type=float, default=None, help="eval-only: miss/FP run statistics at this score")
    ap.add_argument("--eval-crop", type=int, default=None, help="eval crop length (consecutive frames); default --crop")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every-seconds", type=float, default=600.0)
    ap.add_argument("--eval-frames", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    val_loader = _loader(args.val_shards_dir, train=False, args=args)

    if args.eval_only:
        ck = torch.load(args.eval_only, map_location="cpu", weights_only=False)
        net = PerceptionNet(PerceptionConfig(**ck["config"])).to(device)
        net.load_state_dict(ck["model"])
        rep = evaluate(net, val_loader, device, max_frames=args.eval_frames, temporal_thr=args.temporal_thr)
        rep["forward_ms_10_frames"] = time_forward(net, device)
        rep["gpu"] = torch.cuda.get_device_name(0) if device.type == "cuda" else device.type
        rep["checkpoint"] = args.eval_only
        rep["step"] = ck.get("step")
        (run / f"eval_{Path(args.eval_only).stem}.json").write_text(json.dumps(rep, indent=2) + "\n")
        print(json.dumps({k: rep[k] for k in ("frames", "forward_ms_10_frames", "gpu", "step")}))
        print(json.dumps(rep["by_threshold"], indent=1)[:4000])
        return 0

    cfg = PerceptionConfig(pretrained=args.init_policy is None)
    net = PerceptionNet(cfg).to(device)
    if args.init_policy:
        n_loaded = load_backbone_from_policy(net, args.init_policy)
        print(f"[perception] backbone from {args.init_policy}: {n_loaded} tensors", flush=True)
    if args.init_perception:
        net.load_state_dict(torch.load(args.init_perception, map_location="cpu", weights_only=False)["model"])
        print(f"[perception] weights from {args.init_perception}", flush=True)
    live = LiveNegatives(args.live_neg_dir, net.out_grid, args.recompress_prob, args.seed) if args.live_neg_dir else None
    if live is not None:
        print(f"[perception] live negatives: {len(live.frames)} frames, {live.keep.mean():.3f} of cells kept", flush=True)
    bb = [p for n, p in net.named_parameters() if n.startswith("backbone.")]
    hd = [p for n, p in net.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": args.lr * args.backbone_lr_scale}, {"params": hd, "lr": args.lr}], weight_decay=0.01)
    base_lrs = [g["lr"] for g in opt.param_groups]
    amp_dtype, scaler = _amp(device)

    step = 0
    best = -1.0
    latest = run / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = int(ck["step"]), float(ck.get("best", -1.0))
        print(f"[perception] resumed at step {step}", flush=True)

    def save(path: Path, extra: dict | None = None) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "step": step, "best": best,
                    "config": vars(cfg), "args": vars(args), **(extra or {})}, tmp)
        tmp.replace(path)

    print(f"[perception] device={device} gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'} amp={amp_dtype} steps={args.steps}", flush=True)
    log = (run / "metrics.jsonl").open("a")
    if step == 0:
        # Exercise the whole eval path (and record the untrained baseline) before hours of training.
        rep0 = evaluate(net, val_loader, device, max_frames=1000)
        b0 = rep0["by_threshold"]["0.4"]
        print(f"[perception] step 0 eval on {rep0['frames']} frames: recall@0.4 {b0['recall']} fp/no-enemy frame {b0['fp_per_frame_no_enemy']:.3f}; forward 10 frames {time_forward(net, device):.1f} ms", flush=True)
    epoch = step // 1000
    t_last = time.time()
    t_saved = time.time()
    with PreemptionHandler() as pre:
        while step < args.steps and not pre.should_stop:
            for batch in train_batches(args, epoch):
                rgb, per = _frames(batch, device)
                if len(rgb) == 0:
                    continue
                u, v = _uv(per["yaw"], per["pitch"], per["p00"], per["p11"])
                tg = build_targets(u, v, per["pos"], per["ignore"], per["dist"], per["height"], net.out_grid,
                                   cfg.gauss_sigma_cells, cfg.ignore_radius_cells)
                frac = min(1.0, (step + 1) / max(1, args.warmup)) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps)))
                for g, lr0 in zip(opt.param_groups, base_lrs):
                    g["lr"] = lr0 * frac
                n_main = len(rgb)
                if live is not None:
                    lf, lk = live.sample(args.live_neg_frames)
                    rgb = torch.cat([rgb, torch.from_numpy(lf).permute(0, 3, 1, 2).to(device, non_blocking=True)])
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    out = net(rgb)
                if live is not None:
                    live_logits = out["score"][n_main:]
                    out = {k: v[:n_main] for k, v in out.items()}
                losses = perception_loss(out, tg)
                if live is not None:
                    losses["live_neg"] = negative_loss(live_logits, torch.from_numpy(lk).to(device))
                    losses["loss"] = losses["loss"] + args.live_neg_weight * losses["live_neg"]
                opt.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(losses["loss"]).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    losses["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                step += 1
                if step % 50 == 0:
                    rec = {"step": step, **{k: float(v) for k, v in losses.items()}, "frames": len(rgb), "pos": int(per["pos"].sum()), "steps_per_s": 50 / (time.time() - t_last)}
                    t_last = time.time()
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                if step % args.eval_every == 0 or step >= args.steps:
                    rep = evaluate(net, val_loader, device, max_frames=args.eval_frames)
                    b = rep["by_threshold"]["0.4"]
                    key = (b["recall"] or 0.0) - 0.5 * b["fp_per_frame_no_enemy"]
                    log.write(json.dumps({"step": step, "eval": {"recall@0.4": b["recall"], "fp_no_enemy@0.4": b["fp_per_frame_no_enemy"], "bands@0.4": b["bands"]}}) + "\n")
                    log.flush()
                    (run / f"eval_step{step}.json").write_text(json.dumps(rep, indent=2) + "\n")
                    if key > best:
                        best = key
                        save(run / "best.pt")
                    save(latest)
                    print(f"[perception] step {step} recall@0.4 {b['recall']} fp/no-enemy frame {b['fp_per_frame_no_enemy']:.3f}", flush=True)
                if time.time() - t_saved >= args.save_every_seconds:
                    # Signal-time saves are unreliable on Unity (worker sockets vanish at teardown).
                    save(latest)
                    t_saved = time.time()
                if pre.should_stop or step >= args.steps:
                    break
            epoch += 1
        save(latest)
    print(f"[perception] stopped at step {step} (preempted={pre.should_stop})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
