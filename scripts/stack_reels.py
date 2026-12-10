#!/usr/bin/env python3
"""Stack two eval reels into one comparison clip, one above the other, each with a label.

Both inputs come from `scripts/record_eval_reel.py` (same scenarios and seed), so they share frame
size and rate. The output runs for the shorter input, capped at `--max-seconds`. Rounds do not line
up in time: each model plays its own episodes.

Usage:
  python scripts/stack_reels.py --top runs/replays/a.mp4 --top-label "DAgger fl1 (u120)" \
      --bottom runs/replays/b.mp4 --bottom-label "v2" --max-seconds 90 \
      --output runs/replays/2026-12-10_fl1_vs_v2.mp4
"""

from __future__ import annotations

import argparse
from fractions import Fraction

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _label(frame: np.ndarray, text: str) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
    except OSError:
        font = ImageFont.load_default()
    box = draw.textbbox((0, 0), text, font=font)
    w, h = box[2] - box[0], box[3] - box[1]
    draw.rectangle((8, 8, 8 + w + 20, 8 + h + 16), fill=(0, 0, 0))
    draw.text((18, 14), text, fill=(255, 255, 255), font=font)
    return np.asarray(img)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--top", required=True)
    ap.add_argument("--top-label", required=True)
    ap.add_argument("--bottom", required=True)
    ap.add_argument("--bottom-label", required=True)
    ap.add_argument("--max-seconds", type=float, default=90.0)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    top_c, bot_c = av.open(args.top), av.open(args.bottom)
    top_s, bot_s = top_c.streams.video[0], bot_c.streams.video[0]
    fps = Fraction(top_s.average_rate or 30)
    max_frames = int(float(fps) * float(args.max_seconds))

    out_c = av.open(args.output, mode="w")
    out_s = out_c.add_stream("libx264", rate=fps)
    out_s.width = int(top_s.codec_context.width)
    out_s.height = int(top_s.codec_context.height) + int(bot_s.codec_context.height)
    out_s.pix_fmt = "yuv420p"
    out_s.options = {"crf": "20", "movflags": "+faststart"}

    n = 0
    for f_top, f_bot in zip(top_c.decode(top_s), bot_c.decode(bot_s), strict=False):
        if n >= max_frames:
            break
        a = _label(f_top.to_ndarray(format="rgb24"), args.top_label)
        b = _label(f_bot.to_ndarray(format="rgb24"), args.bottom_label)
        if b.shape[1] != a.shape[1]:
            b = np.asarray(Image.fromarray(b).resize((a.shape[1], b.shape[0])))
        frame = av.VideoFrame.from_ndarray(np.concatenate([a, b], axis=0), format="rgb24")
        for pkt in out_s.encode(frame):
            out_c.mux(pkt)
        n += 1
    for pkt in out_s.encode():
        out_c.mux(pkt)
    out_c.close()
    top_c.close()
    bot_c.close()
    print(f"wrote {args.output}: {n} frames at {float(fps):g} fps ({n / float(fps):.1f} s)")


if __name__ == "__main__":
    main()
