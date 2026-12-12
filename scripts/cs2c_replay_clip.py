#!/usr/bin/env python3
"""Side-by-side cs2.c replay clip of two policies on the same mode-5 scenarios (no live box).

For each scenario, both policies play `--episodes` rounds from the same spawns (one cs2.c env each,
same bot skill; the bots' random draws differ). Frames are the policies' own 448x252 views, scaled
`--scale`x, left = policy A, right = policy B, each labelled with the model, scenario, round time and
at the end of the round its outcome (held for a moment). The eval decoder is used (greedy aim, fire
at 0.35), as in `scripts/cs2c_episode_eval.py`.

Usage (GPU node):
  PYTHONPATH=src python scripts/cs2c_replay_clip.py --lib $WS/cs2c_builds/p0003/sm86/libcs2.so \
      --map $WS/cs2c_assets/cache/de_dust2.cs2map --ckpt $WS/cs2c_rl/ckpt/v2_best.pt \
      --offsets $WS/cs2c_rl/state_offsets_p0003.json --b-state $WS/cs2c_rl/longrun_s0/update_00520.pt \
      --a-label v2 --b-label "PPO u520" --out $WS/cs2c_rl/replay/u520_vs_v2.mp4
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from cs2rl.cs2c.actions import ActionMapper
from cs2rl.cs2c.env import CS2CEnvConfig, CS2CVecEnv
from cs2rl.cs2c.episodes import CTX, parse_states
from cs2rl.live.ppo import decode_eval_action, load_stage2_actor
from cs2rl.live.scenarios import resolve_scenarios

SCENARIOS = [
    "dust2_a_long_duel_ct_v2",
    "dust2_mid_xbox_duel_ct_v2",
    "dust2_a_short_duel_ct",
    "dust2_a_retake_3v3_ct",
    "dust2_mid_doors_duel_ct",  # not in the training set (v2.1)
    "dust2_b_tunnels_duel_ct",  # not in the training set (v2.1)
]


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _panel(rgb: np.ndarray, scale: int, lines: list[str], banner: str | None, banner_rgb) -> Image.Image:
    img = Image.fromarray(rgb).resize((rgb.shape[1] * scale, rgb.shape[0] * scale), Image.BILINEAR)
    d = ImageDraw.Draw(img)
    f = _font(11 * scale)
    y = 6
    for t in lines:
        box = d.textbbox((0, 0), t, font=f)
        d.rectangle((6, y, 6 + box[2] - box[0] + 12, y + box[3] - box[1] + 10), fill=(0, 0, 0))
        d.text((12, y + 3), t, fill=(255, 255, 255), font=f)
        y += box[3] - box[1] + 14
    if banner:
        fb = _font(24 * scale)
        box = d.textbbox((0, 0), banner, font=fb)
        w, h = box[2] - box[0], box[3] - box[1]
        x0, y0 = (img.width - w) // 2, (img.height - h) // 2
        d.rectangle((x0 - 16, y0 - 12, x0 + w + 16, y0 + h + 20), fill=(0, 0, 0))
        d.text((x0, y0), banner, fill=banner_rgb, font=fb)
    return img


def _encode(policy, rgb, ring, valid):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        feat, _ = policy.encode_frames(rgb.permute(0, 3, 1, 2))
    ring = torch.roll(ring, -1, dims=1)
    valid = torch.roll(valid, -1, dims=1)
    ring[:, -1], valid[:, -1] = feat.float(), True
    outs = policy.forward_from_frame_features(ring, valid_frames=valid)
    last = {k: v[:, -1] for k, v in outs.items() if torch.is_tensor(v) and v.ndim >= 2}
    return decode_eval_action(last, aim_deterministic=True, fire_threshold=0.35), ring, valid


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lib", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--ckpt", required=True, help="base VisualActionPolicy checkpoint (v2)")
    ap.add_argument("--a-state", default=None, help="train_cs2c_ppo.py checkpoint for policy A (default: the base)")
    ap.add_argument("--b-state", required=True, help="train_cs2c_ppo.py checkpoint for policy B")
    ap.add_argument("--a-label", default="v2")
    ap.add_argument("--b-label", default="PPO")
    ap.add_argument("--offsets", required=True)
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--episodes", type=int, default=2, help="rounds per scenario")
    ap.add_argument("--skill", default="12:24:0.35:1:0", help="react_min:react_max:aim_gain:jitter_scale:grenades")
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--hold", type=int, default=12, help="frames the round's outcome stays on screen")
    ap.add_argument("--fps", type=int, default=16, help="16 = real time (one frame per agent step)")
    ap.add_argument("--backend", default="cuda_fast")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = torch.device("cuda")
    off = json.loads(Path(args.offsets).read_text())
    pols = []
    for state in (args.a_state, args.b_state):
        p, _ = load_stage2_actor(args.ckpt, device=dev, freeze_backbone=True)
        if state:
            p.load_state_dict(torch.load(state, map_location="cpu", weights_only=False)["policy"])
        pols.append(p.eval())
    labels = (args.a_label, args.b_label)
    env = CS2CVecEnv(CS2CEnvConfig(lib_path=args.lib, map_path=args.map, num_envs=2, mode=0, backend=args.backend,
                                   draw_players=True, draw_viewmodel=True), device=dev)  # fmt: skip
    mapper = ActionMapper(device=dev)
    rmin, rmax, gain, jit, gren = args.skill.split(":")
    skill = (int(rmin), int(rmax), float(gain), float(jit), bool(int(gren)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(out), mode="w")
    stream = None
    summary = []
    d_model = pols[0].cfg.d_model
    for si, name in enumerate(args.scenarios):
        sc = resolve_scenarios([name])[0]
        env.set_scenarios([sc], seed=args.seed + si, bot_skill=skill)
        for ep in range(args.episodes):
            obs = env.reset(seed=args.seed + 100 * si + ep)
            rings = [torch.zeros((1, CTX, d_model), device=dev) for _ in pols]
            valids = [torch.zeros((1, CTX), dtype=torch.bool, device=dev) for _ in pols]
            ended = [False, False]
            result: list[tuple[str, tuple] | None] = [None, None]
            last = [None, None]
            hold = 0
            for t in range(sc.max_steps + 8):
                frame = obs["rgb"].clone()
                acts = []
                for k, p in enumerate(pols):
                    a, rings[k], valids[k] = _encode(p, frame[k : k + 1], rings[k], valids[k])
                    acts.append(a)
                act = {key: torch.cat([acts[0][key], acts[1][key]]) for key in ("pitch_bin", "yaw_bin", "buttons")}
                imgs = frame.cpu().numpy()
                for k in range(2):
                    if not ended[k]:
                        last[k] = imgs[k]
                panels = []
                for k in range(2):
                    lines = [labels[k], f"{name}  round {ep + 1}", f"t = {t / 16:.2f} s"]
                    banner, col = result[k] if result[k] else (None, None)
                    panels.append(_panel(last[k], args.scale, lines, banner, col))
                canvas = Image.new("RGB", (panels[0].width * 2 + 8, panels[0].height), (40, 40, 40))
                canvas.paste(panels[0], (0, 0))
                canvas.paste(panels[1], (panels[0].width + 8, 0))
                if stream is None:
                    stream = container.add_stream("libx264", rate=args.fps)
                    stream.width, stream.height = canvas.width - canvas.width % 2, canvas.height - canvas.height % 2
                    stream.pix_fmt = "yuv420p"
                    stream.time_base = Fraction(1, args.fps)
                arr = np.asarray(canvas)[: stream.height, : stream.width]
                for pkt in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(arr), format="rgb24")):
                    container.mux(pkt)
                if all(ended):
                    hold += 1
                    if hold >= args.hold:
                        break
                    continue
                obs = env.step(mapper(act["pitch_bin"], act["yaw_bin"], act["buttons"]), auto_reset=False)
                done = obs["done"].bool().cpu().tolist()
                if any(d and not e for d, e in zip(done, ended)):
                    states = parse_states(env.read_states(), 2, off)
                    for k in range(2):
                        if done[k] and not ended[k]:
                            st = states[k]
                            win = st["winner"] == st["team"] + 1
                            txt = ("WIN" if win else "LOSS") + f"  {st['kills']}K {int(st['damage'])} dmg"
                            result[k] = (txt, (90, 230, 90) if win else (235, 80, 80))
                            summary.append({"scenario": name, "round": ep, "model": labels[k], "win": bool(win),
                                            "kills": int(st["kills"]), "damage": float(st["damage"]),
                                            "alive": bool(st["alive"]), "steps": t + 1})  # fmt: skip
                            ended[k] = True
                if t == sc.max_steps + 7:
                    break
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    env.close()
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
