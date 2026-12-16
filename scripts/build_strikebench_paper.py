"""Build the StrikeBench paper draft (HTML, then PDF via headless Chrome).

Inputs, all under docs/strikebench_paper/data/ unless noted:
  threads.json     index of the project's agent threads (title, model, dates, item count)
  summaries.json   per-thread summaries written from the threads themselves
  git_stats.json   commits and lines per day on main
  outputs/strikebench_{5v5,v2,perception}/leaderboard.json   benchmark results (repo outputs/)

Numbers quoted from TODO.md are constants below, each with the line it came from.

    python scripts/build_strikebench_paper.py            # writes paper.html and paper.pdf
"""

from __future__ import annotations

import collections
import html
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs" / "strikebench_paper"
DATA = PAPER / "data"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

INK, MID, SOFT, GRID, PAGE = "#121212", "#55524d", "#8b877f", "#eeebe6", "#f2f1ee"
BLUE, AMBER, GREY = "#0071e3", "#d97706", "#8a8378"
KIND = {"VLM / LLM": BLUE, "Visual RL": AMBER, "Tactical Baseline": GREY}
NAMES = {
    "rl_cs10k": "CounterStrike-10K RL",
    "scripted_default": "Scripted Tactical",
    "aggressive": "Aggressive Tactical",
    "cautious": "Cautious Tactical",
    "gemini:gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
    "gemini:gemini-4-neon@medium": "Gemini 4 Neon (Med)",
    "gemini:gemini-4-carbon@medium": "Gemini 4 Carbon (Med)",
    "gemini:gemini-4-hydrogen@medium": "Gemini 4 Hydrogen (Med)",
    "gemini:gemini-4-hydrogen@high": "Gemini 4 Hydrogen (High)",
    "muse:muse-spark-1.1": "Muse Spark 1.1",
}

# ---- Numbers taken from TODO.md on main (read 2026-12-15). Each tuple ends with its source. ----
RENTAL_USD = [  # "Compute cost policy" section
    ("Dec 8", 12.20, "Vast spend was $12.20 on Dec 8"),
    ("Dec 9", 14.44, "and $14.44 on Dec 9"),
    ("Dec 10", 9.49, "$9.49 for the day"),
    ("Dec 13", 0.77, "$0.77 spent, no result"),
    ("Dec 14", 0.54, "$0.54, no result"),
]
LIVE_DAMAGE = [  # "Audit 2026-12-08", findings 1 and 4
    ("Pretrained on human data, no fine-tuning", 5.6),
    ("After live imitation of a scripted teacher (v2)", 33.0),
    ("Latest imitation version (v6c)", 34.4),
]
PERCEPTION_RECALL = [  # "cs2.c pixel-RL track", stage 3; recall at score 0.3 on 407 held-out enemies
    ("v0, real frames, 20k steps", 0.33),
    ("v1, real frames (4 windows), 2 seeds", 0.387),
    ("v1, real frames (6 windows), 2 seeds", 0.453),
    ("v1, real + synthetic frames", 0.521),
    ("v2, more far synthetic, 60k steps", 0.521),
]
FPS = [  # frames per second the learner can get from each environment
    ("Live CS2 clients (rented fleet)", 300, "~300/s from the live fleet"),
    ("cs2.c on an L40S, PPO incl. updates", 770, "PPO incl. updates ~770 (128 envs)"),
    ("cs2.c on an L40S, render to policy", 1069, "v2 end to end 1,069 (cuda_fast, 256 envs)"),
    ("cs2.c-metal on the Mac, with DINOv2 encoder", 749, "runs end-to-end with DINOv2-S on MPS at 749 FPS"),
    ("cs2.c-metal on the Mac, render only, 448x252", 7300, "7,300-8,370 FPS at 448x252"),
]

PHASES = [
    # key, label, start, end (inclusive, day index from Nov 30 = 0), title keywords, one-paragraph account
    ("survey", "Which game? Survey of sandboxes", 0, 1,
     ["game sandbox", "gameautoresearch", "arxiv 2611"],
     "The project started as a survey of game environments that could host reinforcement learning research, "
     "including a headless build of the strategy game Unciv. Counter-Strike won because a large public dataset "
     "of professional play with per-frame labels already existed."),
    ("offline", "Learning from recorded human play", 1, 6,
     ["counterstrike rl game rebuild", "action vs world", "stage 1", "stage 2", "stage 3", "world model",
      "coordinate parallel", "replay & telemetry", "teamwork", "empirical plan", "sandbox 3d map", "telemetry head",
      "stale eval", "fast pytest"],
     "The first plan was fully offline: a critic that scores situations, a policy that copies human actions from "
     "pixels, and a world model that imagines future frames, all trained on recorded matches."),
    ("dream", "A dreamed game to train in", 3, 6,
     ["stage 4", "dream"],
     "Stage 4 wrapped the world model as a playable environment so a bot could practise inside generated frames. "
     "Rollouts drifted after a few seconds, which is the problem a real simulator later removed."),
    ("live", "Playing the real game", 6, 13,
     ["live rl", "copycat", "highlight reel", "dashboard", "replay hud", "time estimates"],
     "Next the policy was connected to real CS2 clients on a rented GPU box. The pretrained policy barely "
     "functioned live, and imitation of a scripted teacher lifted it only to a plateau."),
    ("audit", "Audits: why it was stuck", 7, 9,
     ["audit", "scout", "fetch ", "read hl-gauss", "fable review"],
     "Two audits compared the training recipe with the literature and with the code. They found that the "
     "pretrained policy had learned to repeat its previous action rather than look at the screen, and that the "
     "evaluation was too noisy to tell versions apart."),
    ("sim", "A fast simulator, and a teacher", 8, 12,
     ["fast headless", "fast-sim", "survey:", "design:", "impl:", "review:", "fix:", "judge", "extraction",
      "combat module", "human prior", "human bc", "scripted executor", "verifiers", "verify:", "research:",
      "synthesize-spec"],
     "Real reinforcement learning needed millions of steps, so a headless Rust simulator of CS2 movement, line of "
     "sight and combat was written and checked against live recordings."),
    ("data", "More human data, and a perception model", 9, 14,
     ["counterstrike-10k", "dataset card", "colab"],
     "Pretraining was scaled to the larger 10k dataset with a recipe that matches deployment. The same thread "
     "built the perception model that finds enemies in a frame, which later became the benchmark's hybrid baseline."),
    ("cs2c", "A renderer that is also a simulator", 11, 13,
     ["cs2.c asset", "cs2.c movement", "read x post"],
     "cs2.c, an open clean-room reimplementation of CS2 with a batched rendering API, appeared on Dec 11. "
     "It could render real Dust II frames thousands of times faster than the live game, so pixels and physics "
     "finally came from one place."),
    ("sb1", "StrikeBench v1: language models as the tactical brain", 13, 14,
     ["strikebench v1", "strikebench ux"],
     "With a simulator and legal observations in hand, the question changed from training one agent to measuring "
     "many: give a language model the same fog-of-war briefing a player has and let it issue orders."),
    ("metal", "Porting the engine to Apple Metal", 14, 15,
     ["cs2.c-metal", "cs2 replica"],
     "cs2.c needed NVIDIA hardware. A one-day port to Metal put the full engine on the Mac Studio, which removed "
     "the rented box from the loop."),
    ("sb2", "StrikeBench v2: real 3D, three suites", 14, 15,
     ["strikebench v2"],
     "The benchmark moved onto the Metal engine: real first-person frames, a perception probe, 1v1 duels and "
     "5v5 matches rated by Elo, and a public leaderboard site with replays."),
]

E = html.escape


def load(name: str):
    return json.loads((DATA / name).read_text())


def board(folder: str) -> dict:
    return json.loads((ROOT / "outputs" / folder / "leaderboard.json").read_text())


def nm(m: str) -> str:
    return NAMES.get(m, m)


# ------------------------------------------------------------------ SVG charts
def _wrap(label: str, n: int) -> list[str]:
    lines: list[str] = []
    for w in label.split(" "):
        if lines and len(lines[-1]) + 1 + len(w) <= n:
            lines[-1] += " " + w
        else:
            lines.append(w)
    return lines[:3]


def vbar(items, *, lo=0.0, hi=100.0, step=20.0, fmt="{:.0f}", ref=None, ref_label="", h=300, unit=""):
    """items: (label, value, color, ci_low|None, ci_high|None). Rounded data end, square baseline."""
    w, pl, pr, pt, pb = 720, 44, 10, 22, 62
    pw, ph = w - pl - pr, h - pt - pb
    y = lambda v: pt + ph - (max(lo, min(hi, v)) - lo) / (hi - lo) * ph
    out = []
    v = lo
    while v <= hi + 1e-6:
        out.append(f'<line x1="{pl}" y1="{y(v):.1f}" x2="{w - pr}" y2="{y(v):.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{pl - 6}" y="{y(v) + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="{SOFT}">{v:.0f}{unit}</text>')
        v += step
    band = pw / len(items)
    bw = min(54, band * 0.62)
    y0 = y(lo)
    for i, (label, val, col, cl, ch) in enumerate(items):
        cx = pl + band * (i + 0.5)
        x, yv = cx - bw / 2, y(val)
        r = min(3.5, max(0.0, y0 - yv))
        out.append(f'<path d="M{x:.1f} {y0:.1f}V{yv + r:.1f}Q{x:.1f} {yv:.1f} {x + r:.1f} {yv:.1f}H{x + bw - r:.1f}'
                   f'Q{x + bw:.1f} {yv:.1f} {x + bw:.1f} {yv + r:.1f}V{y0:.1f}Z" fill="{col}"/>')
        top = yv
        if cl is not None and ch is not None:
            yl, yh = y(cl), y(ch)
            out.append(f'<path d="M{cx:.1f} {yl:.1f}V{yh:.1f}M{cx - 4:.1f} {yh:.1f}H{cx + 4:.1f}M{cx - 4:.1f} {yl:.1f}H{cx + 4:.1f}" '
                       f'fill="none" stroke="{INK}" stroke-opacity=".55" stroke-width="1.1"/>')
            top = min(top, yh)
        out.append(f'<text x="{cx:.1f}" y="{max(10, top - 5):.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{INK}">{fmt.format(val)}</text>')
        for k, ln in enumerate(_wrap(label, 13)):
            out.append(f'<text x="{cx:.1f}" y="{pt + ph + 14 + k * 11}" text-anchor="middle" font-size="9" fill="{MID}">{E(ln)}</text>')
    out.append(f'<line x1="{pl}" y1="{y0:.1f}" x2="{w - pr}" y2="{y0:.1f}" stroke="#dcd8d1"/>')
    if ref is not None:
        out.append(f'<line x1="{pl}" y1="{y(ref):.1f}" x2="{w - pr}" y2="{y(ref):.1f}" stroke="{INK}" stroke-dasharray="4 4" opacity=".55"/>')
        out.append(f'<text x="{w - pr}" y="{y(ref) - 4:.1f}" text-anchor="end" font-size="9" fill="{MID}">{E(ref_label)}</text>')
    return f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">{"".join(out)}</svg>'


def hbar(items, *, hi=None, fmt="{:.0f}", log=False, label_w=250, color=BLUE):
    """items: (label, value[, color]). One measure, so one hue unless a colour is given per row."""
    w, row, pt = 720, 26, 6
    vals = [it[1] for it in items]
    hi = hi or max(vals) * 1.12
    pw = w - label_w - 70
    def x(v):
        if log:
            return math.log10(max(v, 1)) / math.log10(hi) * pw
        return v / hi * pw
    out = []
    for i, it in enumerate(items):
        label, val = it[0], it[1]
        col = it[2] if len(it) > 2 else color
        cy = pt + i * row + row / 2
        bw = max(2.0, x(val))
        out.append(f'<text x="{label_w - 10}" y="{cy + 3.5:.1f}" text-anchor="end" font-size="10" fill="{MID}">{E(label)}</text>')
        out.append(f'<path d="M{label_w} {cy - 7:.1f}H{label_w + bw - 3:.1f}Q{label_w + bw:.1f} {cy - 7:.1f} {label_w + bw:.1f} {cy - 4:.1f}'
                   f'V{cy + 4:.1f}Q{label_w + bw:.1f} {cy + 7:.1f} {label_w + bw - 3:.1f} {cy + 7:.1f}H{label_w}Z" fill="{col}"/>')
        out.append(f'<text x="{label_w + bw + 7:.1f}" y="{cy + 3.5:.1f}" font-size="10.5" font-weight="700" fill="{INK}">{fmt.format(val)}</text>')
    h = pt * 2 + row * len(items)
    return f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">{"".join(out)}</svg>'


def columns(days, values, *, fmt="{:.0f}", h=170, color=BLUE):
    w, pl, pr, pt, pb = 720, 10, 10, 18, 26
    pw, ph = w - pl - pr, h - pt - pb
    hi = max(values) * 1.1 or 1
    band = pw / len(days)
    out = [f'<line x1="{pl}" y1="{pt + ph}" x2="{w - pr}" y2="{pt + ph}" stroke="#dcd8d1"/>']
    for i, (d, v) in enumerate(zip(days, values)):
        cx = pl + band * (i + 0.5)
        bh = v / hi * ph
        if v:
            r = min(3, bh)
            x, yv, y0, bw = cx - band * 0.32, pt + ph - bh, pt + ph, band * 0.64
            out.append(f'<path d="M{x:.1f} {y0}V{yv + r:.1f}Q{x:.1f} {yv:.1f} {x + r:.1f} {yv:.1f}H{x + bw - r:.1f}'
                       f'Q{x + bw:.1f} {yv:.1f} {x + bw:.1f} {yv + r:.1f}V{y0}Z" fill="{color}"/>')
            out.append(f'<text x="{cx:.1f}" y="{yv - 4:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="{INK}">{fmt.format(v)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{h - 9}" text-anchor="middle" font-size="8.5" fill="{SOFT}">{E(d)}</text>')
    return f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">{"".join(out)}</svg>'


def scatter(points, *, ylo, yhi, ystep, xlabel, ylabel):
    """points: (label, x, y, color)."""
    w, h, pl, pr, pt, pb = 720, 300, 48, 20, 14, 40
    pw, ph = w - pl - pr, h - pt - pb
    xhi = max(p[1] for p in points) * 1.14 or 1
    X = lambda v: pl + v / xhi * pw
    Y = lambda v: pt + ph - (v - ylo) / (yhi - ylo) * ph
    out = []
    v = ylo
    while v <= yhi + 1e-6:
        out.append(f'<line x1="{pl}" y1="{Y(v):.1f}" x2="{pl + pw}" y2="{Y(v):.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{pl - 6}" y="{Y(v) + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="{SOFT}">{v:.0f}</text>')
        v += ystep
    for i in range(6):
        c = xhi * i / 5
        out.append(f'<text x="{X(c):.1f}" y="{pt + ph + 14}" text-anchor="middle" font-size="9.5" fill="{SOFT}">${c:.2f}</text>')
    out.append(f'<text x="{pl + pw / 2}" y="{h - 6}" text-anchor="middle" font-size="10" font-weight="600" fill="{MID}">{E(xlabel)}</text>')
    out.append(f'<text x="12" y="{pt + ph / 2}" text-anchor="middle" font-size="10" font-weight="600" fill="{MID}" transform="rotate(-90 12 {pt + ph / 2})">{E(ylabel)}</text>')
    front, best = [], -1e9
    for p in sorted(points, key=lambda p: (p[1], -p[2])):
        if p[2] > best + 1e-6:
            front.append(p)
            best = p[2]
    if len(front) > 1:
        d = " ".join(f'{"M" if i == 0 else "L"}{X(p[1]):.1f} {Y(p[2]):.1f}' for i, p in enumerate(front))
        out.append(f'<path d="{d}" fill="none" stroke="{INK}" stroke-dasharray="4 4" opacity=".5"/>')
    placed: list[tuple[float, float, float]] = []
    for label, x, yv, col in sorted(points, key=lambda p: -p[2]):
        cx, cy = X(x), Y(yv)
        right = cx > pl + pw - 150
        lx, ly, tw = (cx - 10 if right else cx + 10), cy + 3.5, len(label) * 5.6
        x0 = lx - tw if right else lx
        for qx0, qx1, qy in placed:
            if x0 < qx1 and x0 + tw > qx0 and abs(ly - qy) < 12:
                ly = qy + 12
        placed.append((x0, x0 + tw, ly))
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{col}" stroke="#fff" stroke-width="1.6"/>')
        out.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{"end" if right else "start"}" font-size="9.5" font-weight="600" fill="{INK}" '
                   f'paint-order="stroke" stroke="#fff" stroke-width="3">{E(label)}</text>')
    return f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">{"".join(out)}</svg>'


def gantt(rows, day_labels):
    """rows: (label, start, end, count)."""
    w, label_w, row, pt = 720, 250, 24, 22
    n = len(day_labels)
    pw = w - label_w - 40
    X = lambda d: label_w + d / n * pw
    out = []
    for i, d in enumerate(day_labels):
        out.append(f'<line x1="{X(i):.1f}" y1="{pt - 4}" x2="{X(i):.1f}" y2="{pt + row * len(rows)}" stroke="{GRID}"/>')
        if i % 2 == 0:
            out.append(f'<text x="{X(i + 0.5):.1f}" y="12" text-anchor="middle" font-size="8.5" fill="{SOFT}">{E(d)}</text>')
    for i, (label, s, e, cnt) in enumerate(rows):
        cy = pt + i * row + row / 2
        out.append(f'<text x="{label_w - 10}" y="{cy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="{MID}">{E(label)}</text>')
        out.append(f'<rect x="{X(s) + 1:.1f}" y="{cy - 7:.1f}" width="{X(e + 1) - X(s) - 2:.1f}" height="14" rx="7" fill="{BLUE}"/>')
        out.append(f'<text x="{X(e + 1) + 5:.1f}" y="{cy + 3.5:.1f}" font-size="9" font-weight="700" fill="{INK}">{cnt}</text>')
    h = pt + row * len(rows) + 6
    return f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">{"".join(out)}</svg>'


def fig(n: int, title: str, svg: str, note: str = "") -> str:
    return (f'<figure class="card"><figcaption><b>Figure {n}.</b> {E(title)}</figcaption>{svg}'
            + (f'<p class="note">{E(note)}</p>' if note else "") + "</figure>")


# ------------------------------------------------------------------ content
def phase_of(title: str) -> str:
    t = title.lower()
    for key, _label, _s, _e, kws, _txt in reversed(PHASES):  # later, more specific phases win
        if any(k in t for k in kws):
            return key
    return "other"


def build() -> str:
    threads = load("threads.json")
    git = load("git_stats.json")
    sums = load("summaries.json") if (DATA / "summaries.json").exists() else []
    by_title = {s["title"]: s for s in sums}
    b5, b1, bp = board("strikebench_5v5"), board("strikebench_v2"), board("strikebench_perception")

    day_labels = [f"Nov 30"] + [f"Dec {d}" for d in range(1, 16)]
    def didx(iso: str) -> int:
        mth, day = int(iso[5:7]), int(iso[8:10])
        return 0 if mth == 11 else day
    per_day = collections.Counter(didx(t["createdAt"]) for t in threads)
    per_phase = collections.Counter(phase_of(t["title"]) for t in threads)
    items_total = sum(t.get("itemCount") or 0 for t in threads)
    models = collections.Counter((t.get("model") or "unknown").split("/")[-1] for t in threads)
    gdays = git["days"]
    commits = [gdays.get(f"2026-11-30" if i == 0 else f"2026-12-{i:02d}", {}).get("commits", 0) for i in range(16)]
    lines = [gdays.get(f"2026-11-30" if i == 0 else f"2026-12-{i:02d}", {}).get("insertions", 0) / 1000 for i in range(16)]
    n_commits = sum(commits)
    api_cost = sum(m.get("estimated_cost_usd") or 0 for b in (b5, b1, bp) for m in b["models"])
    rental = sum(r[1] for r in RENTAL_USD)

    f = iter(range(1, 40))
    P: list[str] = []
    add = P.append

    # ---- cover
    top5, top1, topp = b5["models"][0], b1["models"][0], bp["models"][0]
    add(f"""<section class="cover">
      <div class="kicker">Working draft · {b5['generated_at'][:10]} · numbers will change as more rounds are played</div>
      <h1>StrikeBench: can a language model see, aim and think in a real 3D shooter?</h1>
      <p class="lede">A benchmark that puts language and vision models inside a faithful Counter-Strike 2 simulator on
      Dust II and scores three things separately: what they perceive from rendered frames, how precisely they aim,
      and how well they make tactical decisions. This draft describes the benchmark, the first results, and the
      sixteen days of failed and successful attempts that led to it.</p>
      <div class="stats">
        <div><b>{len(threads)}</b><span>agent threads</span></div>
        <div><b>{n_commits}</b><span>commits on main</span></div>
        <div><b>{b5['total_rounds'] + b1['total_rounds']}</b><span>scored rounds</span></div>
        <div><b>{len({m['model'] for b in (b5, b1, bp) for m in b['models']})}</b><span>agents ranked</span></div>
        <div><b>16</b><span>days, Nov 30 to Dec 15</span></div>
      </div>
    </section>""")

    # ---- abstract
    add(f"""<section><h2>Summary</h2>
    <p>Most game benchmarks for language models hand the model a text description of the world. StrikeBench renders
    the world instead. Each agent plays Dust II in a physics-accurate simulator that also produces the first-person
    frames, so scoring comes from the same simulation that produced the pixels and there is no separate world model
    to drift.</p>
    <p>Three suites run today. A <b>perception probe</b> shows a model {bp['total_rounds']} single frames
    ({bp['num_positive']} with an enemy, {bp['num_negative']} without) and asks whether an enemy is visible, where
    on screen, and at which map callout. <b>1v1 cover duels</b> ({b1['total_rounds']} rounds, {len(b1['models'])} agents)
    and <b>5v5 matches</b> ({b5['total_rounds']} rounds, {len(b5['models'])} agents) are rated with Bradley-Terry Elo
    against a scripted baseline fixed at 1000.</p>
    <p>First results: {nm(top1['model'])} leads the duels at {top1['elo']:.0f} Elo; in 5v5 {nm(top5['model'])} ties the
    scripted baseline at {top5['elo']:.0f} and every other model is below it; {nm(topp['model'])} leads perception at
    {topp['overall_score']:.1f} of 100. The confidence intervals are wide (about ±{top5['elo_ci95']:.0f} Elo in 5v5)
    because each model has played only {top5['rounds']} rounds there, so most orderings are not yet statistically
    separated. Section 6 lists what the benchmark does not yet measure.</p></section>""")

    # ---- 1 origin
    add(f"""<section><h2>1. How the idea came about</h2>
    <p>StrikeBench was not the plan. The project began on November 30 as an attempt to train a single agent that
    plays Counter-Strike 2 from pixels, the way a person does. The benchmark is what was left standing after four
    approaches to that goal each ran into a wall, and each wall produced a tool the benchmark now uses.</p>
    <ol class="arc">
      <li><b>Copying humans was not enough.</b> A policy pretrained on recorded professional play did
      {LIVE_DAMAGE[0][1]} damage per episode in the live game against {LIVE_DAMAGE[2][1]} for a version fine-tuned by
      imitation. An audit found it had learned to repeat its previous action instead of reading the screen.</li>
      <li><b>The live game was too slow and too expensive to learn in.</b> Real clients gave about 300 frames per
      second on a rented GPU box under a weekly budget of $15 to $20. Imitating a scripted teacher plateaued, and
      real reinforcement learning never had enough steps.</li>
      <li><b>A fast simulator had no pixels.</b> A Rust simulator of movement, line of sight and combat ran
      fast enough for reinforcement learning, but an agent trained there could not see. That forced an
      "eyes and brain" split: a perception model reads the screen, a simulator-trained agent decides.</li>
      <li><b>A renderer that was also a simulator closed the gap.</b> cs2.c rendered real Dust II frames from the
      same engine that ran the physics. Ported to Apple Metal, it ran on the Mac Studio with no rented hardware.</li>
    </ol>
    <p>The eyes-and-brain split is what made the benchmark idea obvious. If perception and decision are separate
    parts with a defined interface, the decision part can be anything, including a language model, and each part can
    be scored on its own. StrikeBench v1 (December 13) tested language models as the tactical brain in the text-only
    simulator. StrikeBench v2 (December 14) moved everything onto the Metal engine so that models are judged on real
    frames.</p></section>""")

    add(fig(next(f), "Damage per episode in the live game, 256 episodes per arm.",
            hbar([(a, b) for a, b in LIVE_DAMAGE], fmt="{:.1f}", label_w=300),
            "Source: TODO.md audit of 2026-12-08. The v2 figure is recorded there as about 33."))
    add(fig(next(f), "Frames per second available to a learner, by environment (log scale).",
            hbar([(a, b) for a, b, _ in FPS], fmt="{:,.0f}", log=True, hi=12000, label_w=300),
            "Sources: TODO.md (live fleet, cs2.c on L40S) and the cs2.c-metal thread reports (Mac). Not re-measured for this draft."))
    add(fig(next(f), "Enemy-detection recall of the perception model at each step (score threshold 0.3, 407 held-out enemies).",
            hbar([(a, b) for a, b in PERCEPTION_RECALL], fmt="{:.2f}", hi=0.62, label_w=300),
            "Adding synthetic cs2.c frames beat the compute-matched real-only control (0.52 vs 0.45). Two-seed rows show the mean."))

    # ---- 2 timeline
    rows = [(lab, s, e, per_phase.get(k, 0)) for k, lab, s, e, _kw, _t in PHASES]
    add(f"""<section class="break"><h2>2. Timeline</h2>
    <p>The work ran as {len(threads)} agent threads over sixteen days, {items_total:,} recorded messages and tool
    calls in total. Many threads are small helpers (a literature scout, a code review, one module of a larger
    build); the bars below group all of them into eleven phases, with the number of threads at the end of each bar.
    {per_phase.get('other', 0)} threads that fit no phase are counted as other.</p>
    <p class="note">How the thread notes below were made: for each of the {len(sums)} larger threads an agent read
    the opening request and the final messages (and sampled pages of the longest ones) and wrote a summary in which
    every number carries the sentence it was quoted from. A sample of those numbers was checked against the
    repository; the rest have not been independently re-verified, and long threads may have turning points the
    sampling missed.</p></section>""")
    add(fig(next(f), "Project phases and the number of agent threads in each.", gantt(rows, day_labels)))

    for key, label, s, e, _kw, text in PHASES:
        mine = sorted((t for t in threads if phase_of(t["title"]) == key), key=lambda t: t["createdAt"])
        span = day_labels[s] if s == e else f"{day_labels[s]} to {day_labels[e]}"
        blocks = []
        for t in mine:
            sm = by_title.get(t["title"])
            if not sm or not sm.get("bullets"):
                continue
            bl = "".join(f"<li>{E(b)}</li>" for b in sm["bullets"][:4])
            out = f'<p class="outcome"><b>Outcome.</b> {E(sm["outcome"])}</p>' if sm.get("outcome") else ""
            blocks.append(f'<div class="thread"><h4>{E(t["title"])}</h4>'
                          f'<div class="meta">{t["createdAt"][:10]} · {E((t.get("model") or "").split("/")[-1])} · {t.get("itemCount") or 0} items</div>'
                          f'<p class="goal">{E(sm.get("goal", ""))}</p><ul>{bl}</ul>{out}</div>')
        grp = by_title.get("cs2.c-metal port (group)")
        if key == "metal" and grp:
            blocks.insert(0, '<div class="thread"><h4>The port as a whole</h4><ul>'
                          + "".join(f"<li>{E(b)}</li>" for b in grp["bullets"][:5]) + "</ul></div>")
            helpers = len(mine) - len(blocks) + 1
        else:
            helpers = len(mine) - len(blocks)
        tail = (f'<p class="helpers">{helpers} further thread{"s" if helpers != 1 else ""} in this phase '
                f'(reviews, scouts, sub-tasks) are listed in the appendix.</p>') if helpers > 0 else ""
        add(f'<section class="phase"><div class="phase-head"><span class="pill">{E(span)}</span>'
            f'<span class="pill ghost">{len(mine)} threads</span></div><h3>{E(label)}</h3><p>{E(text)}</p>'
            f'{"".join(blocks)}{tail}</section>')

    # ---- 3 process metrics
    add(f"""<section class="break"><h2>3. Process metrics</h2>
    <p>These describe how the work was done rather than what it found. Thread counts come from the agent
    workspace's own index; commit counts from <code>git log</code> on main with automatic checkpoint commits
    removed. The repository holds {git['python_lines']:,} lines of Python, {git['rust_lines']:,} lines of Rust and
    {git['test_files']} test files.</p></section>""")
    add(fig(next(f), "Agent threads started per day.", columns(day_labels, [per_day.get(i, 0) for i in range(16)])))
    add(fig(next(f), "Commits to main per day.", columns(day_labels, commits)))
    add(fig(next(f), "Lines added to main per day, in thousands.", columns(day_labels, lines, fmt="{:.1f}"),
            "Dec 2 includes generated data and fixtures checked in with the offline stages."))
    add(fig(next(f), "Threads by the model that ran them.",
            hbar([(k, v) for k, v in models.most_common()], label_w=200),
            "Small scout and fetch threads account for most of the Haiku count."))
    add(fig(next(f), "Rented GPU spend by day, in US dollars, as logged.",
            vbar([(d, v, BLUE, None, None) for d, v, _ in RENTAL_USD], lo=0, hi=16, step=4, fmt="${:.2f}", h=230),
            f"Total logged: ${rental:.2f}. The Dec 11 session was approved at up to $10 but its final cost is not in the log, "
            "so it is not shown. The two December 13 and 14 rentals produced no result (Steam sign-in could not be completed in time)."))
    add(f"""<section><p>The whole benchmark so far cost about <b>${api_cost:.2f}</b> in model API calls
    (the sum of the per-model estimates in the three leaderboards) and nothing in rented hardware, since the Metal
    engine runs on the Mac Studio. That is the practical argument for the design: the earlier live-game work spent
    ${rental:.2f} on rentals in a week and was still starved of steps.</p></section>""")

    # ---- 4 design
    add("""<section class="break"><h2>4. Benchmark design</h2>
    <h3>Environment</h3>
    <p>One engine produces both the physics and the pixels: cs2.c, an open clean-room C reimplementation of CS2,
    ported here to Apple Metal. It loads real Dust II geometry and models, steps the game at 16 decisions per
    second, and renders each player's first-person view. Because the score is read from the simulator state, a
    model cannot gain by describing the world wrongly, and there is no learned world model whose errors could
    leak into the score.</p>
    <h3>What an agent receives</h3>
    <p>A briefing restricted to what a player could legally know: own state, teammates, enemies currently in line
    of sight or on the radar, bomb status, and the round clock, plus the rendered first-person frame. The agent
    returns a structured order (where to go, how fast, how to engage). A fixed controller turns orders into
    movement and aim, so tactical choices are compared on equal mechanical footing; the visual RL baseline acts on
    pixels directly instead.</p>
    <h3>Suites</h3>
    <table class="plain">
      <tr><th>Suite</th><th>What it isolates</th><th>How it is scored</th></tr>
      <tr><td>Perception probe</td><td>Reading a single frame with no text hints</td><td>Visibility F1, screen localisation, callout accuracy</td></tr>
      <tr><td>1v1 cover duels</td><td>Individual decisions at A Long, Mid and B Site, both sides</td><td>Bradley-Terry Elo; perception, aim and game-sense pillars</td></tr>
      <tr><td>5v5 matches</td><td>Running a whole team through executes, retakes and a full bomb round</td><td>Bradley-Terry Elo; the three pillars plus teamwork</td></tr>
    </table>
    <h3>Pillars</h3>
    <p><b>Perception</b> is how quickly and accurately a player turns toward an enemy that comes into view.
    <b>Aim</b> combines angular error, hit rate, the share of shots fired standing still, and smoothness.
    <b>Game-sense</b> combines side-swapped win rate, bomb plants and defuses, damage differential and survival.
    <b>Teamwork</b> (5v5 only) combines trade kills within four seconds, radio use, and buy decisions.</p>
    <h3>Rating</h3>
    <p>Head-to-head rounds are fitted with a Bradley-Terry model and reported on an Elo scale with the scripted
    baseline at 1000. Intervals are 95% bootstrap intervals from 400 resamples of the rounds.</p></section>""")

    # ---- 5 results
    def elo_items(b):
        return [(nm(m["model"]), m["elo"], KIND.get(m["kind"], GREY), m.get("elo_ci_low"), m.get("elo_ci_high")) for m in b["models"]]
    def dom(b):
        vals = [x for m in b["models"] for x in (m["elo"], m.get("elo_ci_low") or m["elo"], m.get("elo_ci_high") or m["elo"])]
        step = 200 if max(vals) - min(vals) > 900 else 100
        return math.floor((min(vals) - 20) / step) * step, math.ceil((max(vals) + 20) / step) * step, step
    add(f"""<section class="break"><h2>5. Results so far</h2>
    <p>Colour marks the kind of agent throughout: <span class="dot" style="background:{BLUE}"></span> language or
    vision model, <span class="dot" style="background:{AMBER}"></span> visual RL policy,
    <span class="dot" style="background:{GREY}"></span> scripted baseline. Whiskers are 95% intervals.</p></section>""")
    lo, hi, st = dom(b1)
    add(fig(next(f), f"1v1 cover duels: Elo after {b1['total_rounds']} rounds.",
            vbar(elo_items(b1), lo=lo, hi=hi, step=st, ref=1000, ref_label="scripted baseline 1000"),
            "The axis does not start at zero because Elo has no true zero. The pixel-trained RL policy is last by a wide margin."))
    lo, hi, st = dom(b5)
    add(fig(next(f), f"5v5 matches: Elo after {b5['total_rounds']} rounds.",
            vbar(elo_items(b5), lo=lo, hi=hi, step=st, ref=1000, ref_label="scripted baseline 1000", h=280),
            "No language model beats the scripted team yet; all intervals overlap."))
    pts = [(nm(m["model"]), m.get("cost_per_100_rounds_usd") or 0, m["elo"], KIND.get(m["kind"], GREY))
           for m in b1["models"] if m["kind"] != "Tactical Baseline"]
    ys = [p[2] for p in pts]
    add(fig(next(f), "1v1 duels: Elo against API cost per 100 rounds.",
            scatter(pts, ylo=math.floor(min(ys) / 100) * 100, yhi=math.ceil(max(ys) / 100) * 100 + 100, ystep=100,
                    xlabel="Estimated API cost, $ per 100 rounds (lower is better)", ylabel="Elo"),
            "The dashed line joins the agents that no other agent beats on both cost and Elo. Scripted baselines are left out."))
    add(fig(next(f), f"Perception probe: overall score on {bp['total_rounds']} frames.",
            vbar([(nm(m["model"]), m["overall_score"], BLUE, m["overall_score"] - m["overall_ci95"], m["overall_score"] + m["overall_ci95"])
                  for m in bp["models"]], fmt="{:.1f}", h=260)))
    add(fig(next(f), "Perception probe: callout accuracy, the weakest component for every model (percent).",
            hbar([(nm(m["model"]), m["callout_accuracy"]) for m in sorted(bp["models"], key=lambda m: -m["callout_accuracy"])],
                 fmt="{:.1f}%", hi=100, label_w=200),
            "Models locate an enemy on screen far better than they name the part of the map it is standing in."))
    for key, title in (("perception_score", "perception"), ("aim_score", "aim"), ("gamesense_score", "game-sense")):
        add(fig(next(f), f"1v1 duels: {title} pillar (0 to 100).",
                hbar([(nm(m["model"]), m[key], KIND.get(m["kind"], GREY)) for m in sorted(b1["models"], key=lambda m: -m[key])],
                     fmt="{:.1f}", hi=100, label_w=200)))
    add(fig(next(f), "Rounds played per agent in the 1v1 suite: why the intervals are wide.",
            hbar([(nm(m["model"]), m["rounds"], KIND.get(m["kind"], GREY)) for m in sorted(b1["models"], key=lambda m: -m["rounds"])],
                 label_w=200),
            "Interval width falls with the square root of rounds, so halving it needs about four times as many."))

    # ---- 6 limits
    add(f"""<section class="break"><h2>6. Limits of this draft</h2>
    <ul class="limits">
      <li><b>Small samples.</b> 5v5 has {b5['total_rounds']} rounds on a single seed. Every 5v5 interval overlaps, so
      the 5v5 ordering is provisional.</li>
      <li><b>One brain per team in 5v5.</b> To control cost, one model call commands all five players and writes one
      radio line that is fed back to its own next call. Players do not talk to each other, so the suite measures
      team command, not communication between agents.</li>
      <li><b>The teamwork score overstates radio.</b> Thirty percent of it rewards radio lines that mention map
      callouts. In the replay examined, no decision was triggered by a radio message.</li>
      <li><b>A shared controller does the aiming for language models.</b> Their aim pillar therefore reflects the
      controller and the orders given to it more than the model's own motor skill.</li>
      <li><b>One map.</b> Everything is Dust II.</li>
      <li><b>The RL baseline is weak.</b> The pixel policy sits near 500 Elo in duels; it was trained for a
      different setting and is included as a reference point, not a strong opponent.</li>
      <li><b>Costs are estimates</b> from token counts and list prices, not invoices.</li>
      <li><b>Engine fidelity.</b> Movement and recoil were compared with live recordings on an earlier build
      (held-out one-second position error median 0.51 units); the Metal port has not been re-validated against
      the live game.</li>
    </ul>
    <h2>7. Next steps</h2>
    <ol>
      <li>More rounds and more seeds, 5v5 first, until intervals separate adjacent models.</li>
      <li>A per-player 5v5 mode in which each player has its own model call, sees only its own view and the radio,
      and can answer, so that communication is actually measured.</li>
      <li>Direct control: let vision models aim through tool calls instead of the shared controller.</li>
      <li>Re-validate the Metal engine against live recordings, then add maps.</li>
      <li>A stronger RL baseline trained in this engine.</li>
    </ol></section>""")

    # ---- appendix
    rows_html = "".join(
        f'<tr><td>{t["createdAt"][:10]}</td><td>{E(t["title"][:78])}</td><td>{E((t.get("model") or "").split("/")[-1])}</td>'
        f'<td class="num">{t.get("itemCount") or 0}</td></tr>'
        for t in sorted(threads, key=lambda t: t["createdAt"]))
    add(f"""<section class="break"><h2>Appendix: all {len(threads)} threads</h2>
    <table class="plain small"><tr><th>Started</th><th>Thread</th><th>Model</th><th class="num">Items</th></tr>{rows_html}</table>
    </section>""")

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>StrikeBench: working draft</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap">
<style>
  @page {{ size: A4; margin: 15mm 14mm 16mm; }}
  * {{ box-sizing: border-box; }}
  html {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  body {{ margin: 0; font: 500 10.2pt/1.55 "Manrope", -apple-system, sans-serif; color: {INK}; background: #fff; }}
  h1, h2, h3, h4 {{ letter-spacing: -0.03em; margin: 0; }}
  h1 {{ font: 800 30pt/1.06 "Manrope"; max-width: 15cm; }}
  h2 {{ font: 800 17pt/1.2 "Manrope"; margin: 20pt 0 8pt; }}
  h3 {{ font: 800 12.5pt/1.25 "Manrope"; margin: 12pt 0 4pt; }}
  h4 {{ font: 700 10pt/1.3 "Manrope"; letter-spacing: -0.01em; }}
  p {{ margin: 0 0 8pt; color: #2a2927; }}
  code {{ font: 500 9pt ui-monospace, Menlo, monospace; background: {PAGE}; padding: 1px 4px; border-radius: 4px; }}
  section.break {{ break-before: page; }}
  .cover {{ background: {PAGE}; border-radius: 18px; padding: 30pt 26pt 24pt; margin-bottom: 14pt; }}
  .kicker {{ font: 700 8.5pt/1.3 "Manrope"; color: {MID}; margin-bottom: 14pt; }}
  .lede {{ font: 500 11.5pt/1.5 "Manrope"; color: {MID}; margin: 12pt 0 18pt; max-width: 15.5cm; }}
  .stats {{ display: flex; gap: 8pt; }}
  .stats div {{ flex: 1; background: #fff; border-radius: 12px; padding: 10pt 11pt; }}
  .stats b {{ display: block; font: 800 19pt/1.1 "Manrope"; letter-spacing: -0.04em; }}
  .stats span {{ font: 600 8pt/1.3 "Manrope"; color: {SOFT}; }}
  .arc li {{ margin-bottom: 6pt; }}
  figure.card {{ margin: 10pt 0; padding: 12pt 14pt 8pt; background: {PAGE}; border-radius: 14px; break-inside: avoid; }}
  figure.card svg {{ width: 100%; height: auto; display: block; background: #fff; border-radius: 10px; padding: 6pt; font-family: "Manrope", sans-serif; }}
  figcaption {{ font: 600 9.3pt/1.4 "Manrope"; margin-bottom: 8pt; }}
  .note {{ font: 500 8.3pt/1.4 "Manrope"; color: {SOFT}; margin: 6pt 2pt 2pt; }}
  .phase {{ break-inside: auto; margin-top: 14pt; padding-top: 10pt; border-top: 1px solid {GRID}; }}
  .phase-head {{ display: flex; gap: 6pt; margin-bottom: 5pt; }}
  .pill {{ font: 700 8pt/1 "Manrope"; background: {INK}; color: #fff; border-radius: 999px; padding: 4pt 8pt; }}
  .pill.ghost {{ background: {PAGE}; color: {MID}; }}
  .thread {{ background: {PAGE}; border-radius: 12px; padding: 9pt 12pt 7pt; margin: 7pt 0; break-inside: avoid; }}
  .thread .meta {{ font: 600 7.8pt/1.3 "Manrope"; color: {SOFT}; margin: 1pt 0 4pt; }}
  .thread .goal {{ font-size: 9.3pt; color: {MID}; margin-bottom: 3pt; }}
  .thread ul {{ margin: 0 0 4pt; padding-left: 14pt; font-size: 9.2pt; }}
  .thread li {{ margin-bottom: 1.5pt; }}
  .outcome {{ font-size: 9.2pt; margin: 0 0 2pt; }}
  .helpers {{ font-size: 8.6pt; color: {SOFT}; }}
  table.plain {{ width: 100%; border-collapse: collapse; font-size: 9.3pt; margin: 6pt 0 10pt; }}
  table.plain th {{ text-align: left; font: 700 8.5pt "Manrope"; color: {SOFT}; padding: 5pt 6pt; }}
  table.plain td {{ padding: 5pt 6pt; border-top: 1px solid {GRID}; vertical-align: top; }}
  table.small {{ font-size: 7.8pt; }} table.small td {{ padding: 2.5pt 6pt; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .dot {{ display: inline-block; width: 8pt; height: 8pt; border-radius: 50%; vertical-align: -0.5pt; }}
  .limits li {{ margin-bottom: 5pt; }}
</style></head><body>{"".join(P)}</body></html>"""


def main() -> None:
    PAPER.mkdir(parents=True, exist_ok=True)
    out_html = PAPER / "paper.html"
    out_html.write_text(build())
    print("wrote", out_html)
    if "--html-only" in sys.argv:
        return
    pdf = PAPER / "paper.pdf"
    subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=8000",
         f"--print-to-pdf={pdf}", out_html.as_uri()],
        check=True, capture_output=True,
    )
    print("wrote", pdf, pdf.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
