"""StrikeBench 2 web UI: one page per suite, laid out as a bento grid of cards.

Order on every suite page: ranking bar chart, cost-vs-performance (Pareto), replays,
per-pillar breakdown, full table, method. The page shell renders from `/api/suites` plus the
selected suite's leaderboard; replay JSON and video load only when the player nears the viewport.
"""

from __future__ import annotations


def render_strikebench_ui_html() -> str:
    return r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>StrikeBench 2 · Dust II 3D Benchmark &amp; Leaderboards</title>
<link rel="icon" type="image/png" href="/logo.png">
<link rel="apple-touch-icon" href="/logo.png">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Manrope:wght@500;600;700;800&display=swap">
<style>
  /* Bento layout on a warm grey page: white rounded cards, Manrope, black pills, one blue accent. */
  :root {
    --page: #f2f1ee;
    --card: #ffffff;
    --tint: #faf8f5;
    --ink: #121212;
    --ink-mid: #55524d;
    --ink-soft: #8b877f;
    --line: #ebe8e3;
    --accent: #0071e3;
    --accent-tint: #e6f0fd;
    --cream: #edf4fe;
    --sans: "Manrope", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    --r-card: 18px;
    --r-in: 12px;
    --pill: 999px;
    --gap: 10px;
    --ease: cubic-bezier(.4, 0, .2, 1);
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: var(--page); color: var(--ink); font-family: var(--sans); -webkit-font-smoothing: antialiased; }
  button, select, input { font-family: var(--sans); }
  .hidden { display: none !important; }
  h1, h2, h3 { margin: 0; letter-spacing: -0.035em; font-weight: 700; }

  .topnav {
    position: sticky; top: 0; z-index: 40; height: 54px;
    background: rgba(242, 241, 238, .86); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
    display: flex; align-items: center; justify-content: space-between; gap: 14px; padding: 0 22px;
  }
  .brand { display: flex; align-items: center; gap: 8px; font: 800 15px/18px var(--sans); letter-spacing: -0.03em; white-space: nowrap; }
  .brand-logo { width: 26px; height: 26px; display: block; }

  .tab-bar, .seg { display: inline-flex; gap: 2px; padding: 3px; border-radius: var(--pill); background: var(--card); }
  .seg { background: var(--page); }
  .tab-btn, .seg button {
    border: 0; background: transparent; cursor: pointer; white-space: nowrap;
    padding: 6px 13px; border-radius: var(--pill); font: 600 12.5px/16px var(--sans); color: var(--ink-mid);
    transition: background-color .15s var(--ease), color .15s var(--ease);
  }
  .tab-btn:hover, .seg button:hover { color: var(--ink); }
  .tab-btn.active, .seg button.active { background: var(--ink); color: #fff; }

  .nav-spacer { width: 120px; }
  @media (max-width: 760px) { .nav-spacer { display: none; } }

  .container { max-width: 1320px; margin: 0 auto; padding: 4px 14px 56px; display: flex; flex-direction: column; gap: var(--gap); }
  section[id^="sec-"] { scroll-margin-top: 64px; }
  .card, .viz-card, .chart-card, .method-card, .showcase-wrap, .match-rail, .table-wrap { background: var(--card); border-radius: var(--r-card); }
  .card-label { display: block; font: 700 13px/16px var(--sans); letter-spacing: -0.01em; color: var(--ink); }

  .stack { display: flex; flex-direction: column; gap: var(--gap); }
  .paper-head { padding: 26px 28px; display: flex; justify-content: space-between; align-items: center; gap: 18px; flex-wrap: wrap; }
  .paper-head h1 { font-size: clamp(24px, 3vw, 34px); line-height: 1.1; font-weight: 800; max-width: 720px; }
  .paper-head p { margin: 8px 0 0; font: 500 13.5px/20px var(--sans); color: var(--ink-mid); }
  .paper-frame { padding: 10px; }
  .paper-frame iframe { width: 100%; height: calc(100vh - 110px); min-height: 640px; border: 0; border-radius: var(--r-in); background: var(--page); display: block; }
  a.btn-dark { text-decoration: none; display: inline-block; white-space: nowrap; }

  /* Top row: hero + leader */
  .bento-top { display: grid; grid-template-columns: minmax(0, 1.7fr) minmax(0, 1fr); gap: var(--gap); }
  @media (max-width: 860px) { .bento-top { grid-template-columns: 1fr; } }
  .hero { padding: 34px 30px 28px; display: flex; flex-direction: column; justify-content: center; align-items: flex-start; min-height: 210px; }
  .hero h1 { font-size: clamp(30px, 4vw, 44px); line-height: 1.05; font-weight: 800; margin-bottom: 20px; }
    .btn-dark, .btn-play {
    border: 0; cursor: pointer; border-radius: var(--pill); background: var(--ink); color: #fff;
    padding: 10px 18px; font: 700 13px/16px var(--sans);
  }
  .btn-dark:hover, .btn-play:hover { background: #2b2b2b; }
  .leader { padding: 20px 22px 22px; position: relative; display: flex; flex-direction: column; overflow: hidden; }
  .ghost-num { position: absolute; top: 6px; right: 18px; font: 800 84px/1 var(--sans); letter-spacing: -0.05em; color: #efedea; font-variant-numeric: tabular-nums; }
  .ghost-num small { font: 600 13px/1 var(--sans); letter-spacing: 0; color: var(--ink-soft); margin-left: 4px; }
  .leader-name { margin-top: auto; padding-top: 70px; font: 800 26px/30px var(--sans); letter-spacing: -0.035em; }
  .leader-meta { margin-top: 8px; display: flex; gap: 14px; flex-wrap: wrap; font: 500 12.5px/16px var(--sans); color: var(--ink-soft); }
  .leader-meta b { color: var(--ink); font-weight: 700; font-variant-numeric: tabular-nums; }
  #stat-rounds-k { text-transform: lowercase; }

  /* Chart cards */
  .viz-card { padding: 20px 22px 12px; }
  .pareto-top { display: flex; justify-content: space-between; align-items: center; gap: 10px 16px; flex-wrap: wrap; margin-bottom: 10px; }
  .pareto-title { font: 700 13px/16px var(--sans); letter-spacing: -0.01em; }
  .pareto-sub { margin: 3px 0 0; font: 500 12px/16px var(--sans); color: var(--ink-soft); min-height: 16px; }
  .filter-group { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  .pareto-legend { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; font: 600 12px/16px var(--sans); color: var(--ink-mid); }
  .leg-item { display: inline-flex; align-items: center; gap: 6px; }
  .leg-dot { width: 9px; height: 9px; border-radius: 50%; }
  .check { display: inline-flex; align-items: center; gap: 6px; font: 600 12px/16px var(--sans); color: var(--ink-mid); cursor: pointer; }
  .check input { accent-color: var(--ink); margin: 0; }
  .viz-svg { width: 100%; height: auto; display: block; font-family: var(--sans); }
  .viz-svg .hit.can-watch { cursor: pointer; }
  .viz-svg .mark { transition: opacity .12s var(--ease); }
  .viz-svg.hovering .mark { opacity: .35; }
  .viz-svg.hovering .mark.hot { opacity: 1; }
  @media (max-width: 760px) { .viz-card { overflow-x: auto; padding: 16px 14px 10px; } .viz-svg { min-width: 720px; } .tab-btn { padding: 6px 9px; } .topnav { padding: 0 12px; } }

  .tip { position: fixed; z-index: 60; pointer-events: none; max-width: 280px; background: var(--ink); color: #fff; border-radius: 14px; padding: 11px 13px; font: 500 12px/17px var(--sans); box-shadow: 0 10px 28px rgba(0, 0, 0, .2); }
  .tip strong { display: block; font-weight: 700; font-size: 13px; margin-bottom: 4px; }
  .tip .tip-row { display: flex; justify-content: space-between; gap: 18px; font-variant-numeric: tabular-nums; }
  .tip .tip-row span:first-child { color: #a8a39a; }
  .tip .tip-cta { margin-top: 6px; color: #8cc0ff; font-weight: 700; }

  /* Replays */
  .replay-layout { display: grid; grid-template-columns: minmax(0, 1fr) 290px; gap: var(--gap); align-items: start; }
  @media (max-width: 1100px) { .replay-layout { grid-template-columns: 1fr; } }
  .showcase-wrap { padding: 16px; }
  .showcase-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; padding: 2px 4px 12px; }
  .showcase-title { font: 700 15px/20px var(--sans); letter-spacing: -0.02em; }
  .showcase-title small { display: block; font: 500 12px/16px var(--sans); letter-spacing: 0; color: var(--ink-soft); }
  .stage-grid { display: grid; grid-template-columns: 1fr 1fr; background: #0b0c0f; gap: 2px; position: relative; border-radius: var(--r-in); overflow: hidden; }
  .stage-grid.mode-radar { grid-template-columns: 1.5fr 1fr; }
  .stage-grid.mode-full { grid-template-columns: 1fr; }
  @media (max-width: 960px) { .stage-grid, .stage-grid.mode-radar { grid-template-columns: 1fr; } }
  .pov-pane { position: relative; background: #000; aspect-ratio: 16 / 9; width: 100%; overflow: hidden; }
  .pov-pane video { width: 100%; height: 100%; object-fit: contain; display: block; background: #000; }
  .pov-hud-top { position: absolute; top: 10px; left: 10px; right: 10px; z-index: 6; display: flex; justify-content: space-between; align-items: center; gap: 8px; pointer-events: none; }
  .hud-pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px; border-radius: var(--pill); background: rgba(12, 12, 14, .8); color: #fff; font: 700 12px/15px var(--sans); font-variant-numeric: tabular-nums; }
  .hp-wrap { display: inline-flex; align-items: center; gap: 7px; }
  .hp-track { width: 64px; height: 6px; border-radius: 3px; background: rgba(255, 255, 255, .2); overflow: hidden; }
  .hp-fill { height: 100%; background: #22c55e; transition: width .12s linear, background-color .15s linear; }
  .hp-fill.low { background: #ef4444; }
  .hp-fill.mid { background: #f59e0b; }
  .death-overlay { position: absolute; inset: 0; z-index: 8; pointer-events: none; background: radial-gradient(circle, rgba(153, 27, 27, .35) 0%, rgba(127, 29, 29, .74) 100%); display: flex; flex-direction: column; align-items: center; justify-content: center; opacity: 0; transition: opacity .2s ease; }
  .death-overlay.dead { opacity: 1; }
  .death-badge { padding: 8px 18px; border-radius: var(--pill); background: rgba(220, 38, 38, .92); color: #fff; font: 800 14px/18px var(--sans); letter-spacing: 0.06em; }
  .death-sub { margin-top: 6px; color: #fee2e2; font: 600 12px/16px var(--sans); }
  .kill-banner { position: absolute; top: 12px; left: 50%; transform: translateX(-50%); z-index: 12; padding: 6px 14px; border-radius: var(--pill); background: rgba(12, 12, 14, .9); color: #fff; font: 700 12px/16px var(--sans); pointer-events: none; white-space: nowrap; }
  .radar-pane { position: relative; background: #0f141c; min-height: 340px; }
  #radar { width: 100%; height: 100%; display: block; }
  .controls-bar { display: flex; align-items: center; gap: 12px; padding: 14px 4px 2px; flex-wrap: wrap; }
  .btn-play { padding: 8px 18px; min-width: 74px; }
  .controls-bar input[type="range"] { flex: 1; min-width: 160px; accent-color: var(--accent); cursor: pointer; }
  .time-lbl { font: 600 12px/16px var(--sans); color: var(--ink-mid); font-variant-numeric: tabular-nums; min-width: 86px; text-align: right; }
  .pill-btn { display: inline-flex; align-items: center; gap: 5px; border-radius: var(--pill); padding: 6px 12px; cursor: pointer; border: 0; background: var(--page); color: var(--ink); font: 700 12px/16px var(--sans); white-space: nowrap; }
  .pill-btn:hover { background: #e7e5e0; }
  .pill-btn.active { background: var(--ink); color: #fff; }
  .dot-t, .dot-ct { display: inline-block; width: 7px; height: 7px; border-radius: 50%; }
  .dot-t { background: #f59e0b; }
  .dot-ct { background: #38bdf8; }

  .match-rail { padding: 16px 8px 8px; display: flex; flex-direction: column; min-height: 0; }
  .match-rail .card-label { padding: 2px 10px 10px; }
  .match-cards { display: flex; flex-direction: column; gap: 2px; overflow-y: auto; max-height: 470px; }
  .match-card { text-align: left; width: 100%; border: 0; cursor: pointer; padding: 10px 10px; border-radius: var(--r-in); background: transparent; transition: background-color .15s var(--ease); }
  .match-card:hover { background: var(--tint); }
  .match-card.active { background: var(--cream); }
  .mc-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 4px; }
  .mc-sc { font: 700 11px/14px var(--sans); color: var(--accent); }
  .mc-dur { font: 500 11px/14px var(--sans); color: var(--ink-soft); font-variant-numeric: tabular-nums; }
  .mc-vs { font: 700 12.5px/17px var(--sans); letter-spacing: -0.01em; color: var(--ink); margin-bottom: 6px; }
  .mc-vs .dim { font-weight: 500; color: var(--ink-soft); }
  .mc-foot { display: flex; }
  .mc-win { padding: 2px 8px; border-radius: var(--pill); background: #dff5e6; color: #14693a; font: 700 11px/15px var(--sans); }
  @media (max-width: 1100px) { .match-cards { flex-direction: row; max-height: none; overflow-x: auto; } .match-card { min-width: 240px; } }

  /* Breakdown */
  .pillars-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: var(--gap); }
  @media (max-width: 900px) { .pillars-grid { grid-template-columns: 1fr; } }
  .chart-card { padding: 20px 22px; }
  .chart-head { font: 700 13px/16px var(--sans); letter-spacing: -0.01em; margin-bottom: 14px; }
  .bar-row { display: grid; grid-template-columns: 124px 1fr 66px; align-items: center; gap: 10px; margin-bottom: 9px; }
  .bar-row:last-child { margin-bottom: 0; }
  .bar-lbl { font: 600 12px/16px var(--sans); color: var(--ink-mid); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bar-track { height: 8px; background: var(--page); border-radius: 4px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 4px; transition: width .35s var(--ease); }
  .bar-val { font: 700 12px/16px var(--sans); text-align: right; font-variant-numeric: tabular-nums; }

  /* Table */
  .table-wrap { overflow-x: auto; padding: 8px 10px 10px; }
  table.lb { width: 100%; border-collapse: collapse; font: 500 13px/18px var(--sans); font-variant-numeric: tabular-nums; }
  table.lb th { text-align: left; padding: 12px 12px; font: 700 12px/14px var(--sans); color: var(--ink-soft); cursor: pointer; user-select: none; white-space: nowrap; }
  table.lb th:hover { color: var(--ink); }
  table.lb th.num, table.lb td.num { text-align: right; }
  table.lb td { padding: 11px 12px; border-top: 1px solid var(--line); vertical-align: middle; }
  table.lb tbody tr:hover { background: var(--tint); }
  .rank-num { display: inline-flex; align-items: center; justify-content: center; width: 24px; height: 24px; border-radius: 8px; font: 700 12px/14px var(--sans); background: var(--page); color: var(--ink-mid); }
  .rank-1 { background: var(--ink); color: #fff; }
  .model-name { font-weight: 700; white-space: nowrap; }
  .ci { font-weight: 500; color: var(--ink-soft); font-size: 11px; margin-left: 3px; }
  .score-strong { font-weight: 800; }
  .tag { display: inline-block; padding: 2px 9px; border-radius: var(--pill); font: 700 11px/15px var(--sans); white-space: nowrap; }
  .tag-vlm { background: var(--accent-tint); color: #0058b8; }
  .tag-rl { background: #fdf0dc; color: #9a5300; }
  .tag-base { background: var(--page); color: var(--ink-mid); }
  .empty-state { padding: 40px 20px; text-align: center; color: var(--ink-soft); font-size: 14px; }

  /* Method */
  .method-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: var(--gap); }
  @media (max-width: 960px) { .method-grid { grid-template-columns: repeat(2, 1fr); } }
  .method-card { padding: 18px 20px; font: 500 12.5px/18px var(--sans); color: var(--ink-mid); }
  .method-card strong { display: block; margin-bottom: 6px; color: var(--ink); font: 700 13px/16px var(--sans); }

  /* Team radio: live caption on each POV plus a click-to-seek log under the player */
  .pov-caption {
    position: absolute; left: 10px; bottom: 10px; z-index: 6; max-width: calc(100% - 20px); pointer-events: none;
    padding: 7px 11px; border-radius: 12px; background: rgba(12, 12, 14, .82); color: #fff;
    font: 600 12.5px/17px var(--sans); opacity: 0; transform: translateY(4px);
    transition: opacity .2s var(--ease), transform .2s var(--ease);
  }
  .pov-caption.on { opacity: 1; transform: none; }
  .pov-caption b { font-weight: 800; margin-right: 6px; }
  .radio { display: grid; grid-template-columns: 1fr 1fr; gap: var(--gap); margin-top: 14px; }
  @media (max-width: 760px) { .radio { grid-template-columns: 1fr; } }
  .radio-col { background: var(--tint); border-radius: var(--r-in); padding: 12px 6px 6px; min-width: 0; }
  .radio-col .card-label { display: flex; align-items: center; gap: 7px; padding: 0 8px 8px; }
  .radio-col .card-label small { font: 500 12px/16px var(--sans); color: var(--ink-soft); margin-left: auto; }
  .radio-list { max-height: 176px; overflow-y: auto; display: flex; flex-direction: column; gap: 2px; position: relative; }
  .radio-msg {
    display: grid; grid-template-columns: 34px 1fr; gap: 8px; text-align: left; width: 100%;
    border: 0; background: transparent; cursor: pointer; padding: 7px 8px; border-radius: 10px;
    font: 500 12.5px/17px var(--sans); color: var(--ink-mid);
    transition: background-color .15s var(--ease), opacity .15s var(--ease);
  }
  .radio-msg:hover { background: #f1eee9; }
  .radio-msg .rt { font: 600 11.5px/17px var(--sans); color: var(--ink-soft); font-variant-numeric: tabular-nums; }
  .radio-msg b { font-weight: 700; color: var(--ink); margin-right: 5px; }
  .radio-msg.future { opacity: .42; }
  .radio-msg.now { background: var(--card); color: var(--ink); box-shadow: 0 1px 3px rgba(0, 0, 0, .06); }
  .radio-empty { padding: 6px 8px 10px; font: 500 12.5px/17px var(--sans); color: var(--ink-soft); }
</style>
</head>
<body>

<header class="topnav">
  <div class="brand">
    <img class="brand-logo" src="/logo.png" alt="" width="26" height="26">
    StrikeBench 2
  </div>
  <nav class="tab-bar" id="suite-tabs" aria-label="Benchmark suite"></nav>
  <div class="nav-spacer"></div>
</header>

<div class="tip hidden" id="tip" role="tooltip"></div>

<main class="container">
  <div class="stack hidden" id="paper-view">
    <div class="card paper-head">
      <div>
        <h1>How StrikeBench came about</h1>
        <p>Working draft of the paper: the benchmark, first results, and a timeline of every thread behind it.</p>
      </div>
      <a class="btn-dark" href="/paper.pdf" download="strikebench-draft.pdf">Download PDF</a>
    </div>
    <div class="card paper-frame"><iframe id="paper-frame" title="StrikeBench paper draft"></iframe></div>
  </div>

  <div class="stack" id="suite-view">
  <section class="bento-top">
    <div class="card hero">
      <h1 id="suite-title">StrikeBench 2</h1>
      <button type="button" class="btn-dark" data-goto="sec-replays">Watch replays →</button>
    </div>
    <div class="card leader">
      <span class="card-label">Leader</span>
      <div class="ghost-num">01<small>/ <span id="stat-models">–</span></small></div>
      <div class="leader-name" id="stat-top">—</div>
      <div class="leader-meta">
        <span><b id="stat-rounds">—</b> <span id="stat-rounds-k">rounds</span></span>
        <span>Updated <b id="stat-updated">—</b></span>
      </div>
    </div>
  </section>

  <!-- 1. Ranking -->
  <section id="sec-rank" class="viz-card">
    <div class="pareto-top">
      <div>
        <h2 class="pareto-title" id="rank-title">Ranking</h2>
        <p class="pareto-sub" id="rank-sub"></p>
      </div>
      <div class="filter-group">
        <label class="check"><input type="checkbox" id="chk-baselines" checked>Scripted baselines</label>
        <div class="pareto-legend" id="kind-legend"></div>
        <div class="seg" id="metric-seg" role="group" aria-label="Metric"></div>
      </div>
    </div>
    <svg id="rank-svg" class="viz-svg" viewBox="0 0 1100 400" preserveAspectRatio="xMidYMid meet" role="img" aria-labelledby="rank-title"></svg>
  </section>

  <!-- 2. Cost vs performance -->
  <section id="sec-pareto" class="viz-card">
    <div class="pareto-top">
      <div>
        <h2 class="pareto-title" id="pareto-title">Cost vs performance</h2>
        <p class="pareto-sub" id="pareto-sub">Dashed line: best score at each cost. Scripted baselines left out.</p>
      </div>
      <div class="filter-group">
        <label class="check"><input type="checkbox" id="chk-pareto-local">Include local models in Pareto line</label>
      </div>
    </div>
    <svg id="pareto-svg" class="viz-svg" viewBox="0 0 1100 380" preserveAspectRatio="xMidYMid meet" role="img" aria-labelledby="pareto-title"></svg>
  </section>

  <!-- 3. Replays: the evidence behind the numbers -->
  <section id="sec-replays">
    <div class="replay-layout">
      <section class="showcase-wrap">
        <div class="showcase-head">
          <h3 class="showcase-title" id="replay-title">Pick a match</h3>
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
            <span style="display:flex;gap:6px" id="single-pov-switch" class="hidden">
              <button type="button" class="pill-btn active" data-focus-side="T"><span class="dot-t"></span>T</button>
              <button type="button" class="pill-btn" data-focus-side="CT"><span class="dot-ct"></span>CT</button>
            </span>
            <div class="seg" id="view-seg" role="group" aria-label="Replay view">
              <button type="button" data-view="split">Both POVs</button>
              <button type="button" data-view="radar">POV + radar</button>
              <button type="button" data-view="full">Single POV</button>
            </div>
          </div>
        </div>

        <div class="stage-grid" id="stage-grid">
          <div class="kill-banner hidden" id="kill-banner"></div>

          <div class="pov-pane" id="pane-t">
            <video id="vid-t" playsinline preload="metadata" muted></video>
            <div class="pov-hud-top">
              <div class="hud-pill" id="hud-t-name"><span class="dot-t"></span>T1</div>
              <div class="hud-pill">
                <span id="hud-t-wpn">AK-47</span>
                <span class="hp-wrap"><span class="hp-track"><span class="hp-fill" id="hp-t-fill" style="width:100%"></span></span><span id="hp-t-txt">100</span></span>
              </div>
            </div>
            <div class="pov-caption" id="cap-t"></div>
            <div class="death-overlay" id="dead-t">
              <div class="death-badge">ELIMINATED</div>
              <div class="death-sub" id="dead-t-sub"></div>
            </div>
          </div>

          <div class="pov-pane" id="pane-ct">
            <video id="vid-ct" playsinline preload="metadata" muted></video>
            <div class="pov-hud-top">
              <div class="hud-pill" id="hud-ct-name"><span class="dot-ct"></span>CT1</div>
              <div class="hud-pill">
                <span id="hud-ct-wpn">M4A4</span>
                <span class="hp-wrap"><span class="hp-track"><span class="hp-fill" id="hp-ct-fill" style="width:100%"></span></span><span id="hp-ct-txt">100</span></span>
              </div>
            </div>
            <div class="pov-caption" id="cap-ct"></div>
            <div class="death-overlay" id="dead-ct">
              <div class="death-badge">ELIMINATED</div>
              <div class="death-sub" id="dead-ct-sub"></div>
            </div>
          </div>

          <div class="radar-pane hidden" id="pane-radar">
            <canvas id="radar"></canvas>
          </div>
        </div>

        <div class="controls-bar">
          <button type="button" class="btn-play" id="btn-play">Play</button>
          <input type="range" id="scrubber" min="0" max="1000" value="0" aria-label="Seek">
          <div class="seg" id="speed-seg">
            <button type="button" data-speed="0.5">0.5×</button>
            <button type="button" class="active" data-speed="1">1×</button>
            <button type="button" data-speed="2">2×</button>
          </div>
          <span class="time-lbl" id="time-lbl">0.0s / 0.0s</span>
        </div>

        <div class="radio hidden" id="radio">
          <div class="radio-col">
            <span class="card-label"><span class="dot-t"></span>T radio<small id="radio-t-n"></small></span>
            <div class="radio-list" id="radio-t"></div>
          </div>
          <div class="radio-col">
            <span class="card-label"><span class="dot-ct"></span>CT radio<small id="radio-ct-n"></small></span>
            <div class="radio-list" id="radio-ct"></div>
          </div>
        </div>
      </section>

      <aside class="match-rail">
        <span class="card-label">Matches <small id="match-count" style="font-weight:500;color:var(--ink-soft)"></small></span>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:8px">
          <select id="filter-model" aria-label="Filter by model" style="font:500 11.5px/16px var(--sans);padding:5px 6px;border:1px solid var(--border);border-radius:6px;background:var(--bg);color:var(--ink);min-width:0"></select>
          <select id="filter-scenario" aria-label="Filter by map" style="font:500 11.5px/16px var(--sans);padding:5px 6px;border:1px solid var(--border);border-radius:6px;background:var(--bg);color:var(--ink);min-width:0"></select>
        </div>
        <div class="match-cards" id="match-cards"></div>
      </aside>
    </div>
  </section>

  <!-- 4. Per-pillar breakdown -->
  <section id="sec-pillars">
    <div class="pillars-grid">
      <div class="chart-card">
        <div class="chart-head" id="pillar-a-title">Perception</div>
        <div id="chart-a"></div>
      </div>
      <div class="chart-card">
        <div class="chart-head" id="pillar-b-title">Aim</div>
        <div id="chart-b"></div>
      </div>
      <div class="chart-card">
        <div class="chart-head" id="pillar-c-title">Game-Sense</div>
        <div id="chart-c"></div>
      </div>
    </div>
  </section>

  <!-- 5. Full table -->
  <section id="sec-table">
    <div class="table-wrap">
      <table class="lb">
        <thead id="lb-head"></thead>
        <tbody id="lb-body">
          <tr><td colspan="12" class="empty-state">Loading results…</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- 6. Method -->
  <section id="sec-method">
    <div class="method-grid">
      <div class="method-card"><strong>Perception</strong>Reaction time and facing toward enemies that come into view.</div>
      <div class="method-card"><strong>Aim</strong>Angular error, hit rate, standing-still shots, view smoothness.</div>
      <div class="method-card"><strong>Game-sense</strong>Side-swapped win rate, bomb plants and defuses, damage, survival.</div>
      <div class="method-card"><strong>Teamwork (5v5)</strong>Trade kills within 4 s, radio calls, buy decisions, damage per $1k.</div>
    </div>
  </section>
  </div>
</main>

<script>
(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' }[c]));

  const MODEL_NAMES = {
    rl_cs10k: 'CounterStrike-10K RL',
    'eyes_rl:dagger_latest': 'Eyes-RL V1 (DAgger)',
    'eyes_combat:v6_best': 'Eyes-Combat-RL (DINOv2-S + PPO)',
    'dinov2:gate_mix_s0': 'DINOv2-S Detector (Local)',
    scripted_default: 'Scripted Tactical',
    aggressive: 'Aggressive Tactical',
    cautious: 'Cautious Tactical',
    mock: 'Mock Baseline',
    'gemini:gemini-3.5-flash-lite': 'Gemini 3.5 Flash-Lite',
    'gemini:gemini-4-neon@medium': 'Gemini 4 Neon (Med)',
    'gemini:gemini-4-carbon@medium': 'Gemini 4 Carbon (Med)',
    'gemini:gemini-4-hydrogen@medium': 'Gemini 4 Hydrogen (Med)',
    'gemini:gemini-4-hydrogen@high': 'Gemini 4 Hydrogen (High)',
    'muse:muse-spark-1.1': 'Muse Spark 1.1',
    'local:Inkling-2-Mini-Uncensored': 'Inkling 2 Mini',
  };
  const displayModel = (m) => MODEL_NAMES[m] || m;
  const scLabel = (s) => String(s || '').replace(/^sb_/, '').replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
  const reasonLabel = (r) => ({ elimination: 'Elimination', bomb_exploded: 'Bomb Exploded', bomb_defused: 'Bomb Defused', time_expired: 'Time Expired' }[r] || String(r || ''));

  const SUITE_TABS = { '1v1': '1v1 Duels', '5v5': '5v5 Arena', perception: 'Perception' };  // tab order

  // Colour follows the model type, never the rank. Validated with the dataviz palette checker;
  // baselines are deliberately neutral grey.
  const BASELINE = 'Tactical Baseline';
  const KIND_COLOR = { 'VLM / LLM': '#0071e3', 'Visual RL': '#d97706', [BASELINE]: '#8a8378' };
  const colorOf = (k) => KIND_COLOR[k] || '#8a8378';

  const f1 = (v) => Number(v).toFixed(1);
  const score = (id, label, long, key, ciKey) => ({ id, label, long, get: (m) => m[key], ci: ciKey ? (m) => m[ciKey] : null, fmt: f1 });
  const ARENA_METRICS = [
    { id: 'elo', label: 'Elo', long: 'Bradley-Terry Elo', get: (m) => m.elo, lo: (m) => m.elo_ci_low, hi: (m) => m.elo_ci_high, anchored: true, fmt: (v) => String(Math.round(v)) },
    score('gamesense', 'Game-sense', 'Game-sense score (0–100)', 'gamesense_score', 'gamesense_ci95'),
    score('teamwork', 'Teamwork', '5v5 Teamwork & Comms (0–100)', 'teamwork_score', 'teamwork_ci95'),
    { id: 'winrate', label: 'Win rate', long: 'Win rate (%)', get: (m) => (m.win_rate == null ? null : m.win_rate * 100), ci: null, fmt: (v) => `${Math.round(v)}%` },
  ];
  const PROBE_METRICS = [
    score('overall', 'Perception score', 'Perception probe score (0–100)', 'overall_score', 'overall_ci95'),
    { ...score('vis_f1', 'Visibility F1', 'Enemy-visible F1 (%)', 'visibility_f1', null), fmt: (v) => `${f1(v)}%` },
    score('loc', 'Localisation', 'Screen localisation score (0–100)', 'localization_score', null),
    { ...score('callout', 'Callout accuracy', 'Callout accuracy (%)', 'callout_accuracy', null), fmt: (v) => `${f1(v)}%` },
  ];

  const state = {
    suite: null,
    suites: [],
    boards: {},
    meta: null,
    board: null,
    metric: null,
    showBaselines: true,
    paretoIncludeLocal: false,
    replayModelFilter: '',
    replayScenarioFilter: '',
    sortKey: 'elo',
    view: 'split',
    singleSide: 'T',
    speed: 1,
    currentReplayId: null,
    currentReplay: null,
    tSlot: 0,
    ctSlot: 1,
    durationSec: 1,
    scrubbing: false,
    tips: [],
  };

  async function api(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(await r.text());
    return r.json();
  }

  const isProbe = () => !!(state.board && state.board.suite_type === 'perception_probe');
  const unit = () => (isProbe() ? 'frames' : 'rounds');
  function metrics() {
    const models = (state.board && state.board.models) || [];
    return (isProbe() ? PROBE_METRICS : ARENA_METRICS).filter((mt) => models.some((m) => mt.get(m) != null));
  }
  const metric = () => metrics().find((mt) => mt.id === state.metric) || metrics()[0];
  function ciRange(mt, m) {
    const v = mt.get(m);
    if (mt.lo && mt.lo(m) != null && mt.hi(m) != null) return [mt.lo(m), mt.hi(m)];
    if (mt.ci && mt.ci(m) != null) return [v - mt.ci(m), v + mt.ci(m)];
    return null;
  }
  const costStr = (m) => (Number(m.cost_per_100_rounds_usd || 0) > 0 ? `$${Number(m.cost_per_100_rounds_usd).toFixed(2)}` : '$0 (local)');

  // ---- Navigation ----
  document.addEventListener('click', (e) => {
    const b = e.target.closest('button[data-goto]');
    if (b) $(b.dataset.goto).scrollIntoView({ behavior: 'smooth', block: 'start' });
  });
  $('suite-tabs').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-suite]');
    if (b) selectSuite(b.dataset.suite);
  });
  $('metric-seg').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-metric]');
    if (!b) return;
    state.metric = b.dataset.metric;
    renderCharts();
  });
  $('chk-baselines').addEventListener('change', (e) => { state.showBaselines = e.target.checked; renderRank(); });
  $('chk-pareto-local').addEventListener('change', (e) => { state.paretoIncludeLocal = e.target.checked; renderPareto(); });

  const boardP = {};
  function loadBoard(sid) {
    if (!boardP[sid]) boardP[sid] = api(`/api/leaderboard?suite=${encodeURIComponent(sid)}`).then((b) => (state.boards[sid] = b));
    return boardP[sid];
  }
  async function selectSuite(sid) {
    state.suite = sid;
    $('suite-tabs').querySelectorAll('button').forEach((b) => b.classList.toggle('active', b.dataset.suite === sid));
    const paper = sid === 'paper';
    $('paper-view').classList.toggle('hidden', !paper);
    $('suite-view').classList.toggle('hidden', paper);
    if (paper) {
      for (const v of [$('vid-t'), $('vid-ct')]) v.pause();
      if (!$('paper-frame').src) $('paper-frame').src = '/paper.pdf#view=FitH&navpanes=0';  // PDF loads on first open only
      document.title = 'StrikeBench 2 · Paper';
      try { history.replaceState(null, '', '#paper'); } catch (_) { /* sandboxed */ }
      return;
    }
    const board = await loadBoard(sid);
    if (state.suite !== sid) return;  // user switched again while loading
    state.board = board;
    try { history.replaceState(null, '', `#${sid}`); } catch (_) { /* file:// or sandboxed */ }
    $('suite-tabs').querySelectorAll('button').forEach((b) => b.classList.toggle('active', b.dataset.suite === sid));

    const models = board.models || [];
    state.metric = metrics()[0] ? metrics()[0].id : null;
    state.sortKey = models.some((m) => m.elo != null) ? 'elo' : 'overall_score';

    $('suite-title').textContent = { '5v5': 'Which model wins a 5v5 on Dust II', '1v1': 'Which model wins a 1v1 duel', perception: 'Which model sees the enemy' }[sid] || 'StrikeBench 2';
    document.title = `StrikeBench 2 · ${SUITE_TABS[sid] || sid}`;
    $('stat-top').textContent = models.length ? displayModel(models[0].model) : '—';
    $('stat-models').textContent = String(models.length);
    $('stat-rounds-k').textContent = isProbe() ? 'Frames' : 'Rounds';
    $('stat-rounds').textContent = String(board.total_rounds || 0);
    $('stat-updated').textContent = String(board.generated_at || '—').slice(0, 10);

    const kinds = [...new Set(models.map((m) => m.kind))];
    $('kind-legend').innerHTML = kinds.map((k) => `<span class="leg-item"><span class="leg-dot" style="background:${colorOf(k)}"></span>${esc(k)}</span>`).join('');
    const hasBaselines = kinds.includes(BASELINE);
    $('chk-baselines').closest('label').classList.toggle('hidden', !hasBaselines);

    renderCharts();
    renderLeaderboard();
    renderPillars();

    // Replays belong to the suite that produced them.
    const reps = board.showcase_replays || [];
    $('sec-replays').classList.toggle('hidden', !reps.length);
    document.querySelectorAll('[data-goto="sec-replays"]').forEach((b) => b.classList.toggle('hidden', !reps.length));
    // Replay data (several MB) and video are fetched only once the player is near the viewport.
    for (const v of [$('vid-t'), $('vid-ct')]) { v.pause(); v.removeAttribute('src'); v.load(); }
    $('btn-play').textContent = 'Play';
    state.currentReplay = null;
    state.currentReplayId = null;
    state.pendingReplay = reps.length ? reps[0].replay_id : null;
    $('replay-title').textContent = 'Pick a match';
    if (reps.length) {
      setView(sid === '5v5' ? 'radar' : 'split');
      populateReplayFilters();
      renderMatchCards();
      if (state.replayNear) loadPending();
    }
  }

  function renderCharts() {
    const cur = metric();
    $('metric-seg').innerHTML = metrics().map((mt) =>
      `<button type="button" data-metric="${mt.id}" class="${cur && mt.id === cur.id ? 'active' : ''}">${esc(mt.label)}</button>`).join('');
    renderRank();
    renderPareto();
  }

  // ---- Shared hover tooltip ----
  function tipHtml(m, mt) {
    const v = mt.get(m), r = ciRange(mt, m);
    const rows = [[mt.label, mt.fmt(v) + (r ? ` (${mt.fmt(r[0])} to ${mt.fmt(r[1])})` : '')]];
    if (m.win_rate != null && mt.id !== 'winrate') rows.push(['Win rate', `${Math.round(m.win_rate * 100)}%`]);
    rows.push([`Cost / 100 ${unit()}`, costStr(m)], [isProbe() ? 'Frames' : 'Rounds played', String(m.rounds)]);
    return `<strong>${esc(displayModel(m.model))}</strong>`
      + `<div class="tip-row"><span>Type</span><span>${esc(m.kind)}</span></div>`
      + rows.map(([k, val]) => `<div class="tip-row"><span>${esc(k)}</span><span>${esc(val)}</span></div>`).join('')
      + (m.featured_replay_id ? '<div class="tip-cta">Click to watch a round</div>' : '');
  }
  function addTip(m, mt) { state.tips.push({ html: tipHtml(m, mt), replay: m.featured_replay_id || null }); return state.tips.length - 1; }

  function wireChart(svg) {
    svg.addEventListener('mousemove', (e) => {
      const hit = e.target.closest('[data-tip]');
      const tip = $('tip');
      svg.querySelectorAll('.mark.hot').forEach((n) => n.classList.remove('hot'));
      if (!hit) { tip.classList.add('hidden'); svg.classList.remove('hovering'); return; }
      const mark = svg.querySelector(`.mark[data-mark="${hit.dataset.tip}"]`);
      if (mark) mark.classList.add('hot');
      svg.classList.add('hovering');
      tip.innerHTML = state.tips[Number(hit.dataset.tip)].html;
      tip.classList.remove('hidden');
      const tw = tip.offsetWidth, th = tip.offsetHeight;
      const x = Math.min(window.innerWidth - tw - 8, e.clientX + 14);
      const y = e.clientY + th + 22 > window.innerHeight ? e.clientY - th - 12 : e.clientY + 16;
      tip.style.left = `${Math.max(8, x)}px`; tip.style.top = `${Math.max(8, y)}px`;
    });
    svg.addEventListener('mouseleave', () => {
      $('tip').classList.add('hidden'); svg.classList.remove('hovering');
      svg.querySelectorAll('.mark.hot').forEach((n) => n.classList.remove('hot'));
    });
    svg.addEventListener('click', (e) => {
      const hit = e.target.closest('[data-tip]');
      const t = hit && state.tips[Number(hit.dataset.tip)];
      if (t && t.replay) watchReplay(t.replay);
    });
  }
  wireChart($('rank-svg'));
  wireChart($('pareto-svg'));

  // Y domain: 0-100 for scores; Elo gets a padded range around the data and its CIs.
  function yDomain(mt, models) {
    if (!mt.anchored) return [0, 100];
    const anchor = Number(state.board.elo_anchor_rating || 1000);
    const vals = [anchor];
    for (const m of models) { vals.push(mt.get(m)); const r = ciRange(mt, m); if (r) vals.push(r[0], r[1]); }
    const span = Math.max(...vals) - Math.min(...vals);
    const step = span > 900 ? 200 : 100;
    const lo = Math.floor((Math.min(...vals) - 20) / step) * step;
    const hi = Math.ceil((Math.max(...vals) + 20) / step) * step;
    return [lo, hi, step];
  }
  const yTicks = (lo, hi, step) => {
    const st = step || 20, out = [];
    for (let v = lo; v <= hi + 1e-6; v += st) out.push(v);
    return out;
  };
  function wrapLabel(label, maxChars) {
    const lines = [];
    for (const w of String(label).split(' ')) {
      const last = lines[lines.length - 1];
      if (last != null && (last + ' ' + w).length <= maxChars) lines[lines.length - 1] = last + ' ' + w;
      else lines.push(w);
    }
    return lines.slice(0, 3);
  }

  // ---- 1. Ranking bar chart ----
  function renderRank() {
    const svg = $('rank-svg');
    const mt = metric();
    if (!mt) { svg.innerHTML = ''; return; }
    state.tips = [];
    const models = ((state.board && state.board.models) || [])
      .filter((m) => mt.get(m) != null && (state.showBaselines || m.kind !== BASELINE))
      .sort((a, b) => mt.get(b) - mt.get(a));
    const anchor = mt.anchored ? Number(state.board.elo_anchor_rating || 1000) : null;
    $('rank-title').textContent = `${mt.label} ranking`;
    $('rank-sub').textContent = [anchor != null ? `Dashed line: scripted baseline (${anchor}).` : '', models.some((m) => ciRange(mt, m)) ? 'Whiskers: 95% CI.' : ''].join(' ').trim();
    if (!models.length) { svg.innerHTML = ''; return; }

    const W = 1100, H = 400, padL = 52, padR = 14, padT = 26, padB = 78;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const [lo, hi, step] = yDomain(mt, models);
    const toY = (v) => padT + plotH - ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * plotH;
    const band = plotW / models.length;
    const bw = Math.min(76, band * 0.6);

    let out = '';
    for (const v of yTicks(lo, hi, step)) {
      const gy = toY(v);
      out += `<line x1="${padL}" y1="${gy}" x2="${W - padR}" y2="${gy}" stroke="#eeebe6" stroke-width="1"/>`;
      out += `<text x="${padL - 8}" y="${gy + 4}" text-anchor="end" font-size="11" fill="#8b877f">${Math.round(v)}</text>`;
    }
    const y0 = toY(lo);
    models.forEach((m, i) => {
      const v = mt.get(m), yv = toY(v), cx = padL + band * (i + 0.5), x = cx - bw / 2;
      const id = addTip(m, mt);
      const up = yv <= y0, rr = Math.min(4, Math.abs(y0 - yv));
      // Rounded data end only; the baseline end stays square.
      const d = up
        ? `M ${x} ${y0} V ${yv + rr} Q ${x} ${yv} ${x + rr} ${yv} H ${x + bw - rr} Q ${x + bw} ${yv} ${x + bw} ${yv + rr} V ${y0} Z`
        : `M ${x} ${y0} V ${yv - rr} Q ${x} ${yv} ${x + rr} ${yv} H ${x + bw - rr} Q ${x + bw} ${yv} ${x + bw} ${yv - rr} V ${y0} Z`;
      const r = ciRange(mt, m);
      let labelY = up ? yv - 8 : y0 - 8;
      let g = `<path d="${d}" fill="${colorOf(m.kind)}"/>`;
      if (r) {
        const yl = toY(r[0]), yh = toY(r[1]);
        g += `<path d="M ${cx} ${yl} V ${yh} M ${cx - 5} ${yh} H ${cx + 5} M ${cx - 5} ${yl} H ${cx + 5}" fill="none" stroke="#121212" stroke-opacity=".55" stroke-width="1.4"/>`;
        labelY = Math.min(labelY, yh - 7);
      }
      g += `<text x="${cx}" y="${Math.max(12, labelY)}" text-anchor="middle" font-size="12.5" font-weight="${i === 0 ? 700 : 600}" fill="#121212">${esc(mt.fmt(v))}</text>`;
      const lines = wrapLabel(displayModel(m.model), 14);
      g += `<text text-anchor="middle" font-size="11" font-weight="${i === 0 ? 600 : 500}" fill="#55524d">`
        + lines.map((ln, k) => `<tspan x="${cx}" y="${padT + plotH + 18 + k * 13}">${esc(ln)}</tspan>`).join('') + '</text>';
      out += `<g class="mark" data-mark="${id}">${g}</g>`;
      out += `<rect class="hit ${m.featured_replay_id ? 'can-watch' : ''}" data-tip="${id}" x="${cx - band / 2}" y="${padT}" width="${band}" height="${H - padT}" fill="transparent"/>`;
    });
    out += `<line x1="${padL}" y1="${y0}" x2="${W - padR}" y2="${y0}" stroke="#dcd8d1" stroke-width="1.2" pointer-events="none"/>`;
    if (anchor != null) {
      const ya = toY(anchor);
      out += `<line x1="${padL}" y1="${ya}" x2="${W - padR}" y2="${ya}" stroke="#121212" stroke-width="1" stroke-dasharray="4 4" opacity=".6" pointer-events="none"/>`;
      out += `<text x="${W - padR}" y="${ya - 5}" text-anchor="end" font-size="10.5" fill="#55524d" paint-order="stroke" stroke="#fff" stroke-width="3" pointer-events="none">scripted baseline ${anchor}</text>`;
    }
    svg.innerHTML = out;
  }

  // ---- 2. Cost vs performance (x is always cost, lower is better) ----
  const isLocalModel = (m) => (
    m.kind === 'Visual RL'
    || String(m.model || '').startsWith('local:')
    || String(m.model || '').startsWith('dinov2:')
    || Number(m.cost_per_100_rounds_usd || 0) <= 0
  );

  function renderPareto() {
    const svg = $('pareto-svg');
    const mt = metric();
    const all = ((state.board && state.board.models) || []).filter((m) => mt && mt.get(m) != null);
    const nonBase = all.filter((m) => m.kind !== BASELINE);
    const models = nonBase.length ? nonBase : all;
    if (!models.length) { svg.innerHTML = ''; return; }
    $('pareto-title').textContent = `${mt.label} vs cost`;

    const hasLocal = models.some(isLocalModel);
    $('chk-pareto-local').closest('label').classList.toggle('hidden', !hasLocal);
    $('pareto-sub').textContent = hasLocal && !state.paretoIncludeLocal
      ? 'Dashed line: best API score at each cost (local models plotted, excluded from Pareto line).'
      : 'Dashed line: best score at each cost. Scripted baselines left out.';

    const pts = models.map((m) => ({ m, label: displayModel(m.model), cost: Number(m.cost_per_100_rounds_usd || 0), y: mt.get(m) }));
    const frontierPool = pts.filter((p) => state.paretoIncludeLocal || !isLocalModel(p.m));
    const frontier = [];
    let bestY = -Infinity;
    for (const p of [...frontierPool].sort((a, b) => a.cost - b.cost || b.y - a.y)) {
      if (p.y > bestY + 1e-6) { frontier.push(p); bestY = p.y; }
    }

    const W = 1100, H = 380, padL = 58, padR = 24, padT = 22, padB = 48;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const maxCost = Math.max(0.05, ...pts.map((p) => p.cost)) * 1.12;
    const [lo, hi, step] = mt.anchored ? yDomain({ ...mt, lo: null, hi: null, ci: null }, models) : [0, 100];
    const toX = (c) => padL + (Math.max(0, Math.min(maxCost, c)) / maxCost) * plotW;
    const toY = (v) => padT + plotH - ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * plotH;

    let out = '';
    for (const v of yTicks(lo, hi, step)) {
      const gy = toY(v);
      out += `<line x1="${padL}" y1="${gy}" x2="${padL + plotW}" y2="${gy}" stroke="#eeebe6"/>`;
      out += `<text x="${padL - 8}" y="${gy + 4}" text-anchor="end" font-size="11" fill="#8b877f">${Math.round(v)}</text>`;
    }
    for (let i = 0; i <= 5; i++) {
      const c = (maxCost * i) / 5, gx = toX(c);
      out += `<line x1="${gx}" y1="${padT}" x2="${gx}" y2="${padT + plotH}" stroke="#eeebe6"/>`;
      out += `<text x="${gx}" y="${padT + plotH + 18}" text-anchor="middle" font-size="11" fill="#8b877f">$${c.toFixed(2)}</text>`;
    }
    out += `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#dcd8d1" stroke-width="1.2"/>`;
    out += `<text x="${padL + plotW / 2}" y="${H - 8}" text-anchor="middle" font-size="12" font-weight="600" fill="#55524d">Estimated API cost, $ per 100 ${unit()} (lower is better)</text>`;
    out += `<text x="16" y="${padT + plotH / 2}" text-anchor="middle" font-size="12" font-weight="600" fill="#55524d" transform="rotate(-90 16 ${padT + plotH / 2})">${esc(mt.long)}</text>`;

    if (frontier.length >= 2) {
      const d = frontier.map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(p.cost).toFixed(1)} ${toY(p.y).toFixed(1)}`).join(' ');
      out += `<path d="${d}" fill="none" stroke="#121212" stroke-width="1.5" stroke-dasharray="5 5" opacity="0.5"/>`;
    }
    // Labels: nudge down any label that would sit on top of an earlier one.
    const placed = [];
    let marks = '';
    for (const p of [...pts].sort((a, b) => b.y - a.y)) {
      const cx = toX(p.cost), cy = toY(p.y), onFront = frontier.includes(p);
      const right = cx > padL + plotW - 190;
      const lx = right ? cx - 13 : cx + 13;
      let ly = cy + 4;
      const wEst = p.label.length * 7;
      const x0 = right ? lx - wEst : lx;
      for (const q of placed) {
        if (x0 < q.x1 && x0 + wEst > q.x0 && Math.abs(ly - q.y) < 15) ly = q.y + 15;
      }
      placed.push({ x0, x1: x0 + wEst, y: ly });
      const id = addTip(p.m, mt);
      marks += `<g class="mark" data-mark="${id}">`
        + `<circle cx="${cx}" cy="${cy}" r="${onFront ? 8 : 6.5}" fill="${colorOf(p.m.kind)}" stroke="#ffffff" stroke-width="2"/>`
        + `<text x="${lx}" y="${ly}" text-anchor="${right ? 'end' : 'start'}" font-size="12" font-weight="${onFront ? 600 : 500}" fill="#121212" paint-order="stroke" stroke="#fff" stroke-width="4">${esc(p.label)}</text></g>`
        + `<circle class="hit ${p.m.featured_replay_id ? 'can-watch' : ''}" data-tip="${id}" cx="${cx}" cy="${cy}" r="18" fill="transparent"/>`;
    }
    svg.innerHTML = out + marks;
  }

  // ---- 4. Per-pillar breakdown ----
  function renderPillars() {
    const models = (state.board && state.board.models) || [];
    const hasTw = models.some((m) => m.teamwork_score != null);
    const defs = isProbe()
      ? [['Visibility F1', 'Did the model correctly say whether an enemy is in frame', (m) => Number(m.visibility_f1 || 0), null],
         ['Localisation', 'How close the reported screen position is to the enemy', (m) => Number(m.localization_score || 0), null],
         ['Callout accuracy', 'Named the right Dust II callout (exact or neighbor)', (m) => Number(m.callout_accuracy || 0), null]]
      : hasTw
        ? [['Game-sense', 'Round wins, bomb plant/defuse, damage diff, survival', (m) => Number(m.gamesense_score || 0), 'gamesense_ci95'],
           ['5v5 Teamwork & Comms', 'Trade frag rate, radio callout utility, economy efficiency', (m) => Number(m.teamwork_score || 0), 'teamwork_ci95'],
           ['Win Rate (%)', 'Side-swapped T + CT round win percentage', (m) => Number(m.win_rate || 0) * 100, null]]
        : [['Game-sense', 'Round wins, bomb objective, damage differential, survival', (m) => Number(m.gamesense_score || 0), 'gamesense_ci95'],
           ['T-Side Win Rate (%)', 'Attacking side win percentage across cover duels', (m) => Number(m.t_win_rate || 0) * 100, null],
           ['CT-Side Win Rate (%)', 'Defending side win percentage across cover duels', (m) => Number(m.ct_win_rate || 0) * 100, null]];
    ['a', 'b', 'c'].forEach((slot, i) => {
      const [title, sub, getVal, ciKey] = defs[i];
      $(`pillar-${slot}-title`).textContent = title;
      const sorted = [...models].sort((x, y) => getVal(y) - getVal(x));
      $(`chart-${slot}`).innerHTML = sorted.map((m) => {
        const val = getVal(m);
        const ciHtml = ciKey && m[ciKey] != null ? `<span class="ci">±${Number(m[ciKey]).toFixed(1)}</span>` : '';
        return `
        <div class="bar-row">
          <span class="bar-lbl" title="${esc(displayModel(m.model))}">${esc(displayModel(m.model))}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.max(0, Math.min(100, val))}%;background:${colorOf(m.kind)}"></div></div>
          <span class="bar-val">${val.toFixed(1)}${ciHtml}</span>
        </div>`;
      }).join('');
    });
  }

  // ---- 5. Sortable table ----
  function renderLeaderboard() {
    const models = [...((state.board && state.board.models) || [])];
    const tagOf = (k) => (k === 'Visual RL' ? 'tag-rl' : (k === 'VLM / LLM' ? 'tag-vlm' : 'tag-base'));
    const rank = (idx) => `<td><span class="${idx === 0 ? 'rank-num rank-1' : 'rank-num'}">${idx + 1}</span></td>`;
    const wireSort = () => $('lb-head').querySelectorAll('th[data-sort]').forEach((th) => {
      th.addEventListener('click', () => { state.sortKey = th.dataset.sort; renderLeaderboard(); });
    });
    models.sort((a, b) => (b[state.sortKey] || 0) - (a[state.sortKey] || 0));

    if (isProbe()) {
      $('lb-head').innerHTML = `
        <tr>
          <th style="width:48px">#</th><th>Model</th><th>Type</th>
          <th class="num" data-sort="overall_score">Perception score</th>
          <th class="num" data-sort="visibility_f1">Vis F1</th>
          <th class="num" data-sort="visibility_accuracy">Vis acc</th>
          <th class="num" data-sort="localization_score">Loc score</th>
          <th class="num" data-sort="mean_loc_err_pct">Loc err</th>
          <th class="num" data-sort="callout_accuracy">Callout acc</th>
          <th class="num" data-sort="cost_per_100_rounds_usd">$/100 frames</th>
          <th class="num" data-sort="rounds">N</th>
        </tr>`;
      wireSort();
      $('lb-body').innerHTML = models.map((m, idx) => `
        <tr>
          ${rank(idx)}
          <td class="model-name">${esc(displayModel(m.model))}</td>
          <td><span class="tag ${tagOf(m.kind)}">${esc(m.kind)}</span></td>
          <td class="num"><span class="score-strong">${Number(m.overall_score || 0).toFixed(1)}</span><span class="ci">±${Number(m.overall_ci95 || 0).toFixed(1)}</span></td>
          <td class="num">${Number(m.visibility_f1 || 0).toFixed(1)}%</td>
          <td class="num">${Number(m.visibility_accuracy || 0).toFixed(1)}%</td>
          <td class="num">${Number(m.localization_score || 0).toFixed(1)}</td>
          <td class="num">${Number(m.mean_loc_err_pct || 0).toFixed(1)}%</td>
          <td class="num">${Number(m.callout_accuracy || 0).toFixed(1)}%</td>
          <td class="num">$${Number(m.cost_per_100_rounds_usd || 0).toFixed(2)}</td>
          <td class="num">${m.rounds}</td>
        </tr>`).join('') || '<tr><td colspan="11" class="empty-state">No results yet.</td></tr>';
      return;
    }

    const hasTw = models.some((m) => m.teamwork_score != null);
    const hasElo = models.some((m) => m.elo != null);
    $('lb-head').innerHTML = `
      <tr>
        <th style="width:48px">#</th><th>Model</th><th>Type</th>
        ${hasElo ? '<th class="num" data-sort="elo">Elo (±95% CI)</th>' : ''}
        <th class="num" data-sort="gamesense_score">Game-sense</th>
        ${hasTw ? '<th class="num" data-sort="teamwork_score">Teamwork</th><th class="num" data-sort="trade_rate_pct">Trade %</th>' : ''}
        <th class="num" data-sort="win_rate">Win rate (T/CT)</th>
        <th class="num" data-sort="mean_damage_diff">Dmg diff</th>
        <th class="num" data-sort="cost_per_100_rounds_usd">$/100 rds</th>
        <th class="num" data-sort="rounds">N</th>
        <th class="num">Replay</th>
      </tr>`;
    wireSort();
    if (!models.length) {
      $('lb-body').innerHTML = '<tr><td colspan="11" class="empty-state">No results yet.</td></tr>';
      return;
    }
    $('lb-body').innerHTML = models.map((m, idx) => {
      const watchBtn = m.featured_replay_id
        ? `<button type="button" class="pill-btn" data-watch="${esc(m.featured_replay_id)}">Watch</button>`
        : '<span class="ci">—</span>';
      const eloCol = hasElo
        ? `<td class="num"><span class="score-strong">${Math.round(Number(m.elo || 1000))}</span><span class="ci">±${Math.round(Number(m.elo_ci95 || 0))}</span></td>`
        : '';
      const twCols = hasTw
        ? `<td class="num">${Number(m.teamwork_score || 0).toFixed(1)}</td><td class="num">${Number(m.trade_rate_pct || 0).toFixed(1)}%</td>`
        : '';
      const costNum = Number(m.cost_per_100_rounds_usd || 0);
      const dmg = Number(m.mean_damage_diff || 0);
      return `
        <tr>
          ${rank(idx)}
          <td class="model-name">${esc(displayModel(m.model))}</td>
          <td><span class="tag ${tagOf(m.kind)}">${esc(m.kind)}</span></td>
          ${eloCol}
          <td class="num"><span class="score-strong">${m.gamesense_score.toFixed(1)}</span><span class="ci">±${m.gamesense_ci95.toFixed(1)}</span></td>
          ${twCols}
          <td class="num">${(m.win_rate * 100).toFixed(1)}% <span class="ci">(${(m.t_win_rate * 100).toFixed(0)}/${(m.ct_win_rate * 100).toFixed(0)})</span></td>
          <td class="num">${dmg >= 0 ? '+' : ''}${dmg.toFixed(1)}</td>
          <td class="num">${costNum > 0 ? `$${costNum.toFixed(2)}` : '<span class="ci">$0</span>'}</td>
          <td class="num">${m.rounds}</td>
          <td class="num">${watchBtn}</td>
        </tr>`;
    }).join('');
  }

  function loadPending() {
    const rid = state.pendingReplay;
    state.pendingReplay = null;
    if (rid) loadShowcaseReplay(rid);
  }
  new IntersectionObserver((entries) => {
    state.replayNear = entries[0].isIntersecting;
    if (state.replayNear) loadPending();
  }, { rootMargin: '500px 0px' }).observe($('sec-replays'));

  function watchReplay(rid) {
    $('sec-replays').scrollIntoView({ behavior: 'smooth', block: 'start' });
    loadShowcaseReplay(rid);
  }
  $('lb-body').addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-watch]');
    if (btn) watchReplay(btn.dataset.watch);
  });

  // ---- Overview Tab: Match Cards & Dual-POV 1080p Player ----
  function applyViewLayout() {
    const g = $('stage-grid');
    g.classList.remove('mode-radar', 'mode-full');
    $('pane-t').classList.remove('hidden');
    $('pane-ct').classList.remove('hidden');
    $('pane-radar').classList.add('hidden');
    $('single-pov-switch').classList.add('hidden');

    if (state.view === 'radar') {
      g.classList.add('mode-radar');
      $('pane-radar').classList.remove('hidden');
      $('single-pov-switch').classList.remove('hidden');
      $('pane-t').classList.toggle('hidden', state.singleSide !== 'T');
      $('pane-ct').classList.toggle('hidden', state.singleSide !== 'CT');
    } else if (state.view === 'full') {
      g.classList.add('mode-full');
      $('single-pov-switch').classList.remove('hidden');
      $('pane-t').classList.toggle('hidden', state.singleSide !== 'T');
      $('pane-ct').classList.toggle('hidden', state.singleSide !== 'CT');
    }
    syncHud();
  }

  function setView(v) {
    state.view = v;
    $('view-seg').querySelectorAll('button').forEach((x) => x.classList.toggle('active', x.dataset.view === v));
    applyViewLayout();
  }
  $('view-seg').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-view]');
    if (b) setView(b.dataset.view);
  });

  $('single-pov-switch').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-focus-side]');
    if (!b) return;
    state.singleSide = b.dataset.focusSide;
    $('single-pov-switch').querySelectorAll('button').forEach((x) => x.classList.toggle('active', x === b));
    applyViewLayout();
  });

  $('speed-seg').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-speed]');
    if (!b) return;
    state.speed = Number(b.dataset.speed) || 1;
    $('speed-seg').querySelectorAll('button').forEach((x) => x.classList.toggle('active', x === b));
    $('vid-t').playbackRate = state.speed;
    $('vid-ct').playbackRate = state.speed;
  });

  function populateReplayFilters() {
    const list = (state.board && state.board.showcase_replays) || [];
    const models = [...new Set(list.flatMap((r) => [r.t_model, r.ct_model]).filter(Boolean))].sort((a, b) => displayModel(a).localeCompare(displayModel(b)));
    const scenarios = [...new Set(list.map((r) => r.scenario).filter(Boolean))].sort();
    state.replayModelFilter = '';
    state.replayScenarioFilter = '';
    $('filter-model').innerHTML = '<option value="">All models</option>' + models.map((m) => `<option value="${esc(m)}">${esc(displayModel(m))}</option>`).join('');
    $('filter-scenario').innerHTML = '<option value="">All maps</option>' + scenarios.map((s) => `<option value="${esc(s)}">${esc(scLabel(s))}</option>`).join('');
  }
  $('filter-model').addEventListener('change', (e) => { state.replayModelFilter = e.target.value; renderMatchCards(); });
  $('filter-scenario').addEventListener('change', (e) => { state.replayScenarioFilter = e.target.value; renderMatchCards(); });

  function renderMatchCards() {
    const all = (state.board && state.board.showcase_replays) || [];
    const mf = state.replayModelFilter, sf = state.replayScenarioFilter;
    const list = all.filter((r) => (!mf || r.t_model === mf || r.ct_model === mf) && (!sf || r.scenario === sf));
    $('match-count').textContent = list.length === all.length ? `(${all.length})` : `(${list.length}/${all.length})`;
    if (!list.length) {
      $('match-cards').innerHTML = '<div style="padding:12px;font-size:12px;color:var(--ink-soft)">No matches for this filter.</div>';
      return;
    }
    $('match-cards').innerHTML = list.map((r) => {
      const tWon = r.winner === 'T', ctWon = r.winner === 'CT';
      const winText = r.winner_model ? `${r.winner} Wins · ${displayModel(r.winner_model)}` : `${r.winner || 'Draw'}`;
      return `
        <button type="button" class="match-card ${r.replay_id === (state.currentReplayId || state.pendingReplay) ? 'active' : ''}" data-rid="${esc(r.replay_id)}">
          <div class="mc-top">
            <span class="mc-sc">${esc(scLabel(r.scenario))}</span>
            <span class="mc-dur">${esc(reasonLabel(r.end_reason))} · ${Number(r.duration_sec || 0).toFixed(1)}s</span>
          </div>
          <div class="mc-vs">
            <span class="${tWon ? '' : 'dim'}">T ${esc(displayModel(r.t_model))}</span>
            <span class="dim"> vs </span>
            <span class="${ctWon ? '' : 'dim'}">CT ${esc(displayModel(r.ct_model))}</span>
          </div>
          <div class="mc-foot">
            <span class="mc-win">${esc(winText)}</span>
          </div>
        </button>
      `;
    }).join('');
  }

  $('match-cards').addEventListener('click', (e) => {
    const card = e.target.closest('button[data-rid]');
    if (card) loadShowcaseReplay(card.dataset.rid);
  });

  async function loadShowcaseReplay(rid) {
    if (!rid) return;
    state.pendingReplay = null;
    state.currentReplayId = rid;
    renderMatchCards();
    const data = await api(`/api/replays/${encodeURIComponent(rid)}`);
    if (state.currentReplayId !== rid) return;  // a newer pick won
    state.currentReplay = data;
    setupRadio(data);

    const sb = data.strikebench || {};
    const frames = data.replay.frames || [];
    const roster = data.replay.roster || [];
    const tPlayer = roster.find((r) => r.team === 'T') || { player_id: 0 };
    const ctPlayer = roster.find((r) => r.team === 'CT') || { player_id: 1 };
    state.tSlot = tPlayer.player_id;
    state.ctSlot = ctPlayer.player_id;
    state.durationSec = frames.length ? (frames[frames.length - 1].time_sec || 1) : 1;

    $('replay-title').innerHTML = `${esc(scLabel(sb.scenario || data.replay.scenario_name))} · T ${esc(displayModel(sb.t_agent))} vs CT ${esc(displayModel(sb.ct_agent))}`
      + `<small>Winner: ${esc((sb.summary && sb.summary.winner) || '—')} (${esc(reasonLabel(sb.summary && sb.summary.end_reason))})</small>`;

    const vt = $('vid-t'), vc = $('vid-ct');
    vt.pause(); vc.pause();
    $('btn-play').textContent = 'Play';
    vt.src = `/api/replays/${encodeURIComponent(rid)}/video/p${state.tSlot}.mp4`;
    vc.src = `/api/replays/${encodeURIComponent(rid)}/video/p${state.ctSlot}.mp4`;
    vt.playbackRate = state.speed; vc.playbackRate = state.speed;
    vt.currentTime = 0; vc.currentTime = 0;
    $('scrubber').value = '0';
    applyViewLayout();
  }

  // ---- Team radio ----
  const mmss = (sec) => `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, '0')}`;
  // Radio text uses raw callout ids (b_tunnels_exit); show the map names people actually say.
  function prettyRadio(text) {
    const names = {};
    for (const c of ((state.meta && state.meta.callouts) || [])) names[c.name] = c.display_name;
    return String(text || '').replace(/\b[a-z]+(?:_[a-z]+)+\b/g, (id) =>
      names[id] || id.replace(/_/g, ' ').replace(/\b(ct|t|a|b)\b/g, (x) => x.toUpperCase()));
  }
  function setupRadio(data) {
    const log = (data.strikebench && data.strikebench.radio_log) || [];
    state.radio = { t: log.filter((m) => m.team === 'T'), ct: log.filter((m) => m.team === 'CT') };
    state.radioIdx = { t: -2, ct: -2 };
    $('radio').classList.toggle('hidden', !log.length);
    for (const side of ['t', 'ct']) {
      const msgs = state.radio[side];
      $(`radio-${side}-n`).textContent = msgs.length ? `${msgs.length} calls` : '';
      $(`radio-${side}`).innerHTML = msgs.map((m) => `
        <button type="button" class="radio-msg future" data-seek="${Number(m.time_sec || 0)}">
          <span class="rt">${mmss(Number(m.time_sec || 0))}</span>
          <span><b>${esc(m.sender)}</b>${esc(prettyRadio(m.message))}</span>
        </button>`).join('') || '<div class="radio-empty">No radio calls this round.</div>';
      $(`cap-${side}`).classList.remove('on');
    }
    syncRadio(0);
  }
  function syncRadio(t) {
    if (!state.radio) return;
    for (const side of ['t', 'ct']) {
      const msgs = state.radio[side];
      let idx = -1;
      for (let i = 0; i < msgs.length; i++) { if (Number(msgs[i].time_sec || 0) <= t + 0.05) idx = i; else break; }
      const cap = $(`cap-${side}`);
      // The on-video caption fades 7 s after the call; the log keeps it highlighted until the next one.
      cap.classList.toggle('on', idx >= 0 && t - Number(msgs[idx].time_sec || 0) < 7);
      if (idx === state.radioIdx[side]) continue;
      state.radioIdx[side] = idx;
      const list = $(`radio-${side}`);
      list.querySelectorAll('.radio-msg').forEach((el, i) => {
        el.classList.toggle('now', i === idx);
        el.classList.toggle('future', i > idx);
      });
      if (idx >= 0) {
        cap.innerHTML = `<b>${esc(msgs[idx].sender)}</b>${esc(prettyRadio(msgs[idx].message))}`;
        const el = list.children[idx];
        if (el) list.scrollTop = Math.max(0, el.offsetTop - 40);
      }
    }
  }
  $('radio').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-seek]');
    if (!b) return;
    const t = Number(b.dataset.seek);
    $('vid-t').currentTime = t; $('vid-ct').currentTime = t;
  });

  function togglePlay() {
    const vt = $('vid-t'), vc = $('vid-ct');
    if (vt.paused) {
      if (vt.ended || vt.currentTime >= (vt.duration || 0) - 0.05) { vt.currentTime = 0; vc.currentTime = 0; }
      else { vc.currentTime = vt.currentTime; }
      vt.play().catch(() => {}); vc.play().catch(() => {});
      $('btn-play').textContent = 'Pause';
    } else {
      vt.pause(); vc.pause();
      $('btn-play').textContent = 'Play';
    }
  }
  $('btn-play').addEventListener('click', togglePlay);
  for (const ev of ['loadeddata', 'seeked', 'pause']) $('vid-t').addEventListener(ev, () => syncHud());
  $('vid-t').addEventListener('ended', () => { $('vid-ct').pause(); $('btn-play').textContent = 'Play'; });

  $('scrubber').addEventListener('input', (e) => {
    state.scrubbing = true;
    const vt = $('vid-t'), vc = $('vid-ct');
    const dur = vt.duration || state.durationSec || 1;
    const t = (Number(e.target.value) / 1000) * dur;
    vt.currentTime = t; vc.currentTime = t;
    syncHud();
  });
  $('scrubber').addEventListener('change', () => { state.scrubbing = false; });

  function updatePlayerHud(prefix, player, modelName, killEv) {
    if (!player) return;
    const hp = player.alive ? Math.max(0, Math.min(100, player.hp || 0)) : 0;
    const nameEl = $(`hud-${prefix}-name`);
    const nameHtml = `<span class="dot-${prefix}"></span>${esc(player.name)} · ${esc(displayModel(modelName))}`;
    if (nameEl._html !== nameHtml) { nameEl.innerHTML = nameHtml; nameEl._html = nameHtml; }
    $(`hud-${prefix}-wpn`).textContent = player.alive ? `${player.weapon || 'Rifle'} · ${prettyRadio(player.callout || '')}` : 'Eliminated';
    $(`hp-${prefix}-txt`).textContent = String(hp);
    const fill = $(`hp-${prefix}-fill`);
    fill.style.width = `${hp}%`;
    fill.classList.toggle('low', hp <= 30);
    fill.classList.toggle('mid', hp > 30 && hp <= 65);
    const ov = $(`dead-${prefix}`);
    ov.classList.toggle('dead', !player.alive);
    if (!player.alive) {
      $(`dead-${prefix}-sub`).textContent = killEv
        ? `Eliminated at ${Number(killEv.time_sec || 0).toFixed(1)}s${killEv.weapon ? ` (${killEv.weapon})` : ''}`
        : 'Eliminated';
    }
  }

  function syncHud() {
    const rep = state.currentReplay;
    if (!rep) return;
    const frames = rep.replay.frames || [];
    if (!frames.length) return;
    const vt = $('vid-t'), vc = $('vid-ct');
    if (!vt.paused && Math.abs((vc.currentTime || 0) - (vt.currentTime || 0)) > 0.08) vc.currentTime = vt.currentTime;

    const dur = vt.duration || state.durationSec || 1;
    const t = vt.currentTime || 0;
    syncRadio(t);
    if (!state.scrubbing) $('scrubber').value = String(Math.round((t / dur) * 1000));
    $('time-lbl').textContent = `${t.toFixed(1)}s / ${dur.toFixed(1)}s`;

    const idx = Math.max(0, Math.min(frames.length - 1, Math.round(t * (rep.replay.hz || 16))));
    const frame = frames[idx];
    const sb = rep.strikebench || {};
    const events = rep.replay.events || [];
    const deathEvs = events.filter((e) => e.event === 'player_death' && (e.step || 0) <= frame.step);

    const pT = (frame.players || []).find((p) => p.id === state.tSlot);
    const pCT = (frame.players || []).find((p) => p.id === state.ctSlot);
    const tDeath = deathEvs.find((e) => e.victim_slot === state.tSlot);
    const ctDeath = deathEvs.find((e) => e.victim_slot === state.ctSlot);

    updatePlayerHud('t', pT, sb.t_agent, tDeath);
    updatePlayerHud('ct', pCT, sb.ct_agent, ctDeath);

    const banner = $('kill-banner');
    if (frame.t_alive === 0 && frame.ct_alive > 0) {
      banner.textContent = `CT Wins · ${displayModel(sb.ct_agent)} eliminated T side`;
      banner.classList.remove('hidden');
    } else if (frame.ct_alive === 0 && frame.t_alive > 0) {
      banner.textContent = `T Wins · ${displayModel(sb.t_agent)} eliminated CT side`;
      banner.classList.remove('hidden');
    } else if (idx >= frames.length - 2 && sb.summary && sb.summary.winner) {
      banner.textContent = `${sb.summary.winner} Wins · ${reasonLabel(sb.summary.end_reason)}`;
      banner.classList.remove('hidden');
    } else {
      banner.classList.add('hidden');
    }

    if (state.view === 'radar') drawRadar(frame);
  }

  function drawRadar(frame) {
    const canvas = $('radar');
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#0f141c'; ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.04)'; ctx.lineWidth = 1;
    for (let gx = 40; gx < w; gx += 40) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke(); }
    for (let gy = 40; gy < h; gy += 40) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke(); }

    const b = { min_x: -2300, max_x: 1850, min_y: -1100, max_y: 3300 };
    const spanX = b.max_x - b.min_x, spanY = b.max_y - b.min_y, pad = 22;
    const scale = Math.min((w - pad * 2) / spanX, (h - pad * 2) / spanY);
    const ox = (w - spanX * scale) * 0.5, oy = (h - spanY * scale) * 0.5;
    const toX = (x) => ox + (x - b.min_x) * scale;
    const toY = (y) => h - (oy + (y - b.min_y) * scale);

    const nav = (state.meta && state.meta.nav_points) || [];
    const tileR = Math.max(4.5, 62 * scale);
    ctx.fillStyle = '#38465e';
    for (let i = 0; i < nav.length; i++) {
      const x = toX(nav[i][0]), y = toY(nav[i][1]);
      ctx.fillRect(x - tileR - 1, y - tileR - 1, (tileR + 1) * 2, (tileR + 1) * 2);
    }
    ctx.fillStyle = '#202938';
    for (let i = 0; i < nav.length; i++) {
      const x = toX(nav[i][0]), y = toY(nav[i][1]);
      ctx.fillRect(x - tileR, y - tileR, tileR * 2, tileR * 2);
    }

    const KEY = new Set(['a_site', 'b_site', 'a_long', 'mid_doors', 'catwalk', 'upper_tunnels', 't_spawn', 'ct_spawn', 'long_doors']);
    ctx.textAlign = 'center';
    for (const c of ((state.meta && state.meta.callouts) || [])) {
      if (!c.is_bomb_site && !KEY.has(c.name)) continue;
      const x = toX(c.anchor[0]), y = toY(c.anchor[1]);
      if (c.is_bomb_site) {
        ctx.fillStyle = 'rgba(239, 68, 68, 0.22)'; ctx.strokeStyle = 'rgba(239, 68, 68, 0.72)'; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(x, y, 16, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.fillStyle = '#fca5a5'; ctx.font = '700 11px Manrope, sans-serif';
        ctx.fillText(c.name === 'a_site' ? 'A' : 'B', x, y + 4);
      } else {
        ctx.fillStyle = 'rgba(203, 213, 225, 0.62)'; ctx.font = '600 9px Manrope, sans-serif';
        ctx.fillText(c.display_name.toUpperCase(), x, y + 3);
      }
    }

    const bomb = frame.bomb || {};
    if ((bomb.planted || bomb.state === 'dropped') && bomb.x != null && bomb.y != null) {
      const bx = toX(bomb.x), by = toY(bomb.y);
      ctx.fillStyle = bomb.planted ? '#ef4444' : '#facc15';
      ctx.beginPath(); ctx.arc(bx, by, 6, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.fillStyle = '#fff'; ctx.font = '700 9px Manrope, sans-serif'; ctx.fillText('C4', bx, by - 9);
    }

    for (const p of (frame.players || [])) {
      const x = toX(p.x), y = toY(p.y);
      if (!p.alive) {
        ctx.strokeStyle = '#ef4444'; ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.moveTo(x - 6, y - 6); ctx.lineTo(x + 6, y + 6);
        ctx.moveTo(x + 6, y - 6); ctx.lineTo(x - 6, y + 6); ctx.stroke();
        continue;
      }
      const rad = -(p.yaw * Math.PI) / 180;
      const col = p.team === 'T' ? '#f59e0b' : '#38bdf8';
      ctx.fillStyle = p.team === 'T' ? 'rgba(245, 158, 11, 0.24)' : 'rgba(56, 189, 248, 0.24)';
      ctx.beginPath(); ctx.moveTo(x, y); ctx.arc(x, y, 42, rad - 0.44, rad + 0.44); ctx.closePath(); ctx.fill();
      if (p.shot) {
        ctx.strokeStyle = '#fef08a'; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(x + Math.cos(rad) * 8, y + Math.sin(rad) * 8);
        ctx.lineTo(x + Math.cos(rad) * 56, y + Math.sin(rad) * 56); ctx.stroke();
      }
      ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(x + Math.cos(rad) * 8.5, y + Math.sin(rad) * 8.5, 2.6, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, y, 7.5, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.8; ctx.stroke();
      ctx.fillStyle = '#f8fafc'; ctx.font = '700 10px Manrope, sans-serif';
      ctx.fillText(`${p.name} (${p.hp})`, x, y - 12);
    }

    ctx.textAlign = 'left'; ctx.fillStyle = 'rgba(226, 232, 240, 0.55)'; ctx.font = '600 10px Manrope, sans-serif';
    ctx.fillText('DE_DUST2 · TACTICAL RADAR', 12, h - 10);
  }

  function rafLoop() {
    if (state.currentReplay && !$('vid-t').paused) syncHud();
    requestAnimationFrame(rafLoop);
  }

  window.addEventListener('keydown', (e) => {
    // Space plays/pauses only while the player is on screen, so it never hijacks page scrolling elsewhere.
    if (e.code !== 'Space' || ['BUTTON', 'INPUT', 'SELECT'].includes(e.target.tagName) || !state.currentReplay) return;
    const r = $('stage-grid').getBoundingClientRect();
    if (r.bottom > 0 && r.top < window.innerHeight) { e.preventDefault(); togglePlay(); }
  });

  async function init() {
    api('/api/meta').then((m) => { state.meta = m; });  // only the radar needs it
    const suitesResp = await api('/api/suites');
    const order = Object.keys(SUITE_TABS);
    const pos = (s) => (order.indexOf(s.id) < 0 ? order.length : order.indexOf(s.id));
    state.suites = (suitesResp.suites || []).sort((a, b) => pos(a) - pos(b));
    $('suite-tabs').innerHTML = state.suites.map((s) =>
      `<button type="button" class="tab-btn" data-suite="${esc(s.id)}">${esc(SUITE_TABS[s.id] || s.label || s.id)}</button>`).join('')
      + '<button type="button" class="tab-btn" data-suite="paper">Paper</button>';
    requestAnimationFrame(rafLoop);
    if (!state.suites.length) {
      $('suite-title').textContent = 'No benchmark results yet';
      $('sec-replays').classList.add('hidden');
      return;
    }
    const want = decodeURIComponent(location.hash.slice(1));
    await selectSuite(want === 'paper' || state.suites.some((s) => s.id === want) ? want : state.suites[0].id);
    setTimeout(() => state.suites.forEach((s) => loadBoard(s.id)), 300);  // warm the other tabs
  }

  init();
})();
</script>
</body>
</html>
"""
