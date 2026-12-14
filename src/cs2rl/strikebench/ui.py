"""StrikeBench v1 Web UI HTML/CSS/JS renderer.

Built directly from the extracted tastes in `taste/apple-com/` and `taste/artificialanalysis-ai/`:
- Apple: 44px translucent glass nav (`backdrop-filter: blur(20px)`), `#f5f5f7` product surfaces,
  `#1d1d1f` primary ink, `#0071e3` / `#0066cc` 980px pill actions, airy rhythm.
- Artificial Analysis: pure `#ffffff` ledger ground, `1px solid #e7e7e7` hairlines, `8px` cards,
  `4px` segmented toggles, `Instrument Serif` editorial titles paired with `Inter` tabular data,
  10px square category swatches, `#6c1bfd` violet and `#43003b` plum accents.
"""

from __future__ import annotations


def render_strikebench_ui_html() -> str:
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>StrikeBench · Tactical Brain Evaluation</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600;700&display=swap">
<style>
  :root {
    /* Extracted values from taste/apple-com and taste/artificialanalysis-ai */
    --ground: #ffffff;
    --surface: #f5f5f7;
    --surface-ledger: #fafafa;
    --surface-rail: #f1f2f4;
    --ink: #000000;
    --ink-apple: #1d1d1f;
    --ink-mid: #4d4d4d;
    --ink-soft: #737373;
    --ink-faint: #949494;
    --line: #e7e7e7;
    --line-strong: #d9d9d9;
    --accent-blue: #0071e3;
    --accent-link: #0066cc;
    --accent-violet: #6c1bfd;
    --accent-plum: #43003b;
    --accent-teal: #004c43;
    --t-color: #d97706;
    --ct-color: #0071e3;
    --bomb-red: #dc2626;
    --serif: "Instrument Serif", Georgia, serif;
    --sans: "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
    --radius: 8px;
    --radius-sm: 4px;
    --radius-pill: 980px;
    --ease: cubic-bezier(.4, 0, .2, 1);
    --ease-apple: cubic-bezier(.4, 0, .6, 1);
  }

  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: var(--ground); color: var(--ink); font-family: var(--sans); -webkit-font-smoothing: antialiased; }
  a { color: var(--accent-link); text-decoration: none; }
  button, select, input { font-family: var(--sans); }
  button:focus-visible, select:focus-visible, input:focus-visible, [tabindex]:focus-visible { outline: 2px solid var(--accent-blue); outline-offset: 2px; }

  /* 44px translucent global nav (apple.com) */
  .topnav {
    position: sticky; top: 0; z-index: 40; height: 44px;
    background: rgba(250, 250, 252, .84);
    backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
    border-bottom: 1px solid rgba(0, 0, 0, .08);
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 28px;
  }
  .brand { display: flex; align-items: center; gap: 9px; font: 600 13px/16px var(--sans); letter-spacing: -0.012em; color: var(--ink-apple); white-space: nowrap; }
  .brand-mark { width: 10px; height: 10px; border-radius: 2px; background: var(--accent-violet); }
  .nav-links { display: flex; align-items: center; gap: 24px; }
  .nav-links button {
    border: 0; background: transparent; padding: 4px 2px; cursor: pointer;
    font: 400 12px/16px var(--sans); letter-spacing: -0.010em;
    color: rgba(0, 0, 0, .68); transition: color .32s var(--ease-apple);
  }
  .nav-links button:hover, .nav-links button.active { color: #000; }
  .nav-status { display: flex; align-items: center; gap: 8px; font: 400 12px/16px var(--sans); color: var(--ink-soft); font-variant-numeric: tabular-nums; max-width: 38vw; }
  .nav-status span:last-child { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .status-dot { width: 7px; height: 7px; border-radius: 50%; background: #16a34a; flex: none; }
  .status-dot.busy { background: var(--accent-violet); animation: pulse 1.2s ease-in-out infinite; }
  .status-dot.err { background: var(--bomb-red); }
  @keyframes pulse { 50% { opacity: .35; } }
  @keyframes slide { from { transform: translateX(-100%); } to { transform: translateX(350%); } }

  .container { max-width: 1360px; margin: 0 auto; padding: 28px 28px 56px; }

  /* Editorial Hero (artificialanalysis.ai + apple.com pills) */
  .hero { display: flex; justify-content: space-between; align-items: flex-end; gap: 28px; padding-bottom: 24px; border-bottom: 1px solid var(--line); flex-wrap: wrap; }
  .hero h1 { margin: 0; font: 400 54px/54px var(--serif); letter-spacing: -0.01em; color: var(--ink); }
  .hero p { margin: 10px 0 0; max-width: 560px; font: 400 15px/22px var(--sans); color: var(--ink-mid); }
  .hero-actions { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }

  .pill {
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    border-radius: var(--radius-pill); padding: 9px 18px; cursor: pointer; white-space: nowrap;
    font: 400 14px/18px var(--sans); letter-spacing: -0.016em; user-select: none;
    transition: background-color .16s var(--ease), color .16s var(--ease), border-color .16s var(--ease), transform .16s var(--ease), opacity .16s var(--ease);
  }
  .pill:active:not(:disabled) { transform: scale(.97); }
  .pill:disabled { opacity: .42; cursor: not-allowed; }
  .pill-primary { background: var(--accent-blue); border: 1px solid var(--accent-blue); color: #fff; }
  .pill-primary:hover:not(:disabled) { background: #0077ed; border-color: #0077ed; }
  .pill-primary:active:not(:disabled) { background: #006edb; }
  .pill-outline { background: transparent; border: 1px solid var(--accent-link); color: var(--accent-link); }
  .pill-outline:hover:not(:disabled) { background: var(--accent-blue); border-color: var(--accent-blue); color: #fff; }
  .pill-sm { padding: 6px 14px; font-size: 12px; line-height: 16px; }
  .pill small { font-size: 11px; opacity: .7; }

  /* Segmented controls (artificialanalysis.ai) */
  .seg { display: inline-flex; background: var(--surface-ledger); border: 1px solid var(--line-strong); border-radius: var(--radius-sm); padding: 2px; gap: 2px; }
  .seg button {
    border: 0; background: transparent; padding: 5px 11px; border-radius: 3px; cursor: pointer; white-space: nowrap;
    font: 500 12px/16px var(--sans); color: var(--ink-soft); font-variant-numeric: tabular-nums;
    transition: color .15s var(--ease), background-color .15s var(--ease), box-shadow .15s var(--ease), transform .15s var(--ease);
  }
  .seg button:hover { color: var(--ink); background: rgba(0, 0, 0, .04); }
  .seg button:active { transform: scale(.96); }
  .seg button.active { background: #fff; color: var(--ink); box-shadow: 0 0 0 1px var(--line-strong), 0 1px 2px rgba(0, 0, 0, .06); }
  .select-sm {
    height: 30px; padding: 0 10px; border: 1px solid var(--line-strong); border-radius: var(--radius-sm); background: #fff;
    font: 500 12px/16px var(--sans); color: var(--ink); cursor: pointer; max-width: 260px;
    transition: border-color .15s var(--ease);
  }
  .select-sm:hover { border-color: var(--ink-faint); }

  /* Match Launcher (apple.com surface + crisp inputs) */
  .launcher { margin-top: 20px; border-radius: var(--radius); background: var(--surface); border: 1px solid var(--line); overflow: hidden; }
  .presets { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; padding: 14px 20px; border-bottom: 1px solid var(--line); }
  .eyebrow { font: 500 11px/14px var(--sans); color: var(--ink-soft); margin-right: 6px; }
  .presets .pill-outline { background: #fff; }
  .presets .pill-outline:hover:not(:disabled) { background: var(--accent-blue); }
  .fields { display: grid; grid-template-columns: 1.3fr 1.3fr 1.2fr 84px auto auto; gap: 12px; align-items: start; padding: 16px 20px; }
  .field > label, .field > .lbl { display: block; font: 500 11px/14px var(--sans); color: var(--ink-soft); margin-bottom: 5px; }
  .field select, .field input {
    width: 100%; height: 34px; padding: 0 10px; background: #fff;
    border: 1px solid var(--line-strong); border-radius: 6px; font: 400 13px/18px var(--sans); color: var(--ink);
    transition: border-color .15s var(--ease), box-shadow .15s var(--ease);
  }
  .field select { cursor: pointer; }
  .field select:hover, .field input:hover { border-color: var(--ink-faint); }
  .field select:focus, .field input:focus { outline: none; border-color: var(--accent-blue); box-shadow: 0 0 0 3px rgba(0, 113, 227, .16); }
  .field input.custom { margin-top: 6px; font-variant-ligatures: none; }
  .field input.invalid { border-color: var(--bomb-red); box-shadow: 0 0 0 3px rgba(220, 38, 38, .12); }
  .field .note { margin-top: 5px; font: 400 11px/15px var(--sans); color: var(--ink-soft); }
  .field .note.bad { color: #b91c1c; }
  .field .seg { height: 34px; background: #fff; }
  .field .seg button { padding: 0 12px; }
  .field-run { padding-top: 19px; }
  .field-run .pill { height: 34px; padding-top: 0; padding-bottom: 0; }
  .progress { display: flex; align-items: center; gap: 12px; padding: 0 20px; height: 0; overflow: hidden; border-top: 1px solid transparent; background: #fff; transition: height .24s var(--ease), border-color .24s var(--ease); }
  .progress.on { height: 40px; border-top-color: var(--line); }
  .progress-track { flex: 1; height: 4px; border-radius: 2px; background: var(--line); overflow: hidden; }
  .progress-fill { height: 100%; width: 0; border-radius: 2px; background: var(--accent-violet); transition: width .32s var(--ease), background-color .2s var(--ease); }
  .progress.indet .progress-fill { width: 28% !important; animation: slide 1.3s var(--ease) infinite; }
  .progress.done .progress-fill { background: #16a34a; }
  .progress.err .progress-fill { background: var(--bomb-red); width: 100% !important; }
  .progress-text { font: 500 12px/16px var(--sans); color: var(--ink-mid); font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 60%; }
  .progress.err .progress-text { color: #b91c1c; }

  /* 3-Column Benchmark Chart Cards (artificialanalysis.ai signature) */
  .section-bar { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin: 32px 0 14px; scroll-margin-top: 60px; }
  .section-bar h2 { margin: 0; font: 400 26px/30px var(--serif); }
  .section-tools { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .cards-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
  .chart-card { border: 1px solid var(--line); border-radius: var(--radius); padding: 18px 18px 16px; background: #fff; transition: border-color .15s var(--ease); }
  .chart-card:hover { border-color: var(--line-strong); }
  .chart-head { display: flex; align-items: center; gap: 8px; }
  .sq { width: 10px; height: 10px; border-radius: 1px; flex: none; display: inline-block; }
  .chart-card h3 { margin: 0; font: 400 22px/26px var(--serif); }
  .chart-sub { margin: 4px 0 14px; font: 400 11px/15px var(--sans); color: var(--ink-soft); }
  .bars {
    height: 152px; display: grid; gap: 8px; align-items: end; padding-top: 10px;
    /* dotted horizontal gridlines: white stripes cut the hairlines into dots */
    background:
      repeating-linear-gradient(to right, transparent 0, transparent 2px, #fff 2px, #fff 5px),
      repeating-linear-gradient(to bottom, transparent 0, transparent 34px, var(--line-strong) 34px, var(--line-strong) 35px);
  }
  .bars .empty { align-self: center; padding: 0; }
  .bar-col { display: flex; flex-direction: column; align-items: center; justify-content: flex-end; height: 100%; min-width: 0; cursor: default; border-radius: var(--radius-sm); transition: opacity .15s var(--ease); }
  .bars:hover .bar-col:not(:hover) { opacity: .5; }
  .bar-fill {
    width: 100%; min-height: 22px; border-radius: 8px 8px 0 0;
    display: flex; align-items: center; justify-content: center;
    color: #fff; font: 500 11px/1 var(--sans); font-variant-numeric: tabular-nums;
    transition: height .32s var(--ease);
  }
  .bar-lbl { margin-top: 7px; font: 400 10px/12px var(--sans); color: var(--ink-mid); text-align: center; height: 24px; overflow: hidden; max-width: 100%; background: #fff; width: 100%; }
  .tip {
    position: fixed; z-index: 60; pointer-events: none; min-width: 150px; max-width: 260px;
    background: #000; color: #fff; border-radius: var(--radius-sm); padding: 8px 10px;
    font: 400 11px/16px var(--sans); font-variant-numeric: tabular-nums;
    opacity: 0; transform: translateY(2px); transition: opacity .15s var(--ease), transform .15s var(--ease);
  }
  .tip.on { opacity: 1; transform: none; }
  .tip b { display: block; font-weight: 600; font-size: 12px; margin-bottom: 2px; }
  .tip .row { display: flex; justify-content: space-between; gap: 16px; color: rgba(255, 255, 255, .72); }
  .tip .row span:last-child { color: #fff; }
  .kpi-strip { display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; margin-top: 16px; }
  .kpi { border: 1px solid var(--line); border-radius: var(--radius); padding: 12px 14px; background: var(--surface-ledger); }
  .kpi .k { font: 500 11px/14px var(--sans); color: var(--ink-soft); }
  .kpi .v { margin-top: 4px; font: 600 20px/24px var(--sans); letter-spacing: -0.02em; font-variant-numeric: tabular-nums; color: var(--ink-apple); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .kpi .v small { font: 400 12px/16px var(--sans); color: var(--ink-soft); letter-spacing: 0; }

  /* Replay Inspector Workspace */
  .inspector { display: grid; grid-template-columns: 1.45fr 1fr; gap: 18px; align-items: start; }
  .panel { border: 1px solid var(--line); border-radius: var(--radius); background: #fff; overflow: hidden; }
  .panel-head {
    padding: 11px 16px; border-bottom: 1px solid var(--line); background: var(--surface-ledger);
    display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; min-height: 54px;
  }
  .panel-head h3 { margin: 0; font: 400 21px/24px var(--serif); min-width: 0; }
  .panel-head h3 small { display: block; font: 400 11px/15px var(--sans); color: var(--ink-soft); font-variant-numeric: tabular-nums; }
  .radar-wrap { position: relative; background: #0e1116; aspect-ratio: 16 / 11; width: 100%; overflow: hidden; }
  #radar, #map3d { width: 100%; height: 100%; display: block; }
  #radar.pickable { cursor: pointer; }
  #map3d { cursor: grab; touch-action: none; }
  #map3d:active { cursor: grabbing; }
  #map3d.pov { cursor: default; }
  .pov-xhair {
    position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%);
    width: 20px; height: 20px; pointer-events: none;
  }
  .pov-xhair::before, .pov-xhair::after { content: ""; position: absolute; background: rgba(74, 222, 128, .92); box-shadow: 0 0 2px rgba(0,0,0,.85); }
  .pov-xhair::before { left: 9px; top: 2px; width: 2px; height: 16px; }
  .pov-xhair::after { top: 9px; left: 2px; width: 16px; height: 2px; }
  .radar-hud { position: absolute; left: 12px; right: 12px; display: flex; justify-content: space-between; align-items: center; gap: 8px; pointer-events: none; }
  .radar-hud.top { top: 12px; }
  .radar-hud.bottom { bottom: 12px; }
  .hud-chip {
    background: rgba(16, 18, 24, .9);
    border: 1px solid rgba(255, 255, 255, .14); border-radius: var(--radius-pill);
    padding: 5px 12px; color: #f5f5f7; font: 500 12px/16px var(--sans); font-variant-numeric: tabular-nums;
    display: inline-flex; align-items: center; gap: 8px; white-space: nowrap;
    transition: border-color .2s var(--ease), color .2s var(--ease);
  }
  .hud-chip.quiet { color: rgba(245, 245, 247, .74); font-weight: 400; font-size: 11px; padding: 4px 10px; }
  .hud-chip.bomb-live { border-color: rgba(220, 38, 38, .8); color: #fecaca; }
  .hud-chip .sep { opacity: .35; }
  .t-dot, .ct-dot { width: 8px; height: 8px; border-radius: 50%; flex: none; }
  .t-dot { background: #f59e0b; }
  .ct-dot { background: #2997ff; }
  .stage-empty {
    position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center;
    gap: 6px; padding: 24px; text-align: center; background: rgba(14, 17, 22, .74); color: #f5f5f7;
  }
  .stage-empty h4 { margin: 0; font: 400 30px/34px var(--serif); }
  .stage-empty p { margin: 0 0 14px; max-width: 380px; font: 400 13px/19px var(--sans); color: rgba(245, 245, 247, .7); }

  .scrubber { padding: 10px 16px 12px; border-top: 1px solid var(--line); background: var(--surface-ledger); display: flex; align-items: flex-end; gap: 12px; }
  .scrubber .pill { min-width: 68px; }
  .track { flex: 1; min-width: 120px; }
  .ticks { position: relative; height: 12px; margin: 0 8px; }
  .tick { position: absolute; bottom: 1px; width: 2px; margin-left: -1px; height: 5px; padding: 0; border: 0; border-radius: 1px; background: var(--accent-violet); opacity: .5; cursor: pointer; transform-origin: bottom; transition: transform .15s var(--ease), opacity .15s var(--ease); }
  .tick:hover { transform: scaleY(1.5); opacity: 1; }
  .tick.k-kill { background: var(--ink); height: 8px; opacity: .85; }
  .tick.k-bomb { background: var(--bomb-red); height: 11px; width: 3px; opacity: 1; }
  .track input[type="range"] { -webkit-appearance: none; appearance: none; display: block; width: 100%; height: 16px; margin: 0; background: transparent; cursor: pointer; }
  .track input[type="range"]::-webkit-slider-runnable-track { height: 4px; border-radius: 2px; background: linear-gradient(to right, var(--accent-blue) var(--pct, 0%), var(--line-strong) var(--pct, 0%)); }
  .track input[type="range"]::-moz-range-track { height: 4px; border-radius: 2px; background: var(--line-strong); }
  .track input[type="range"]::-moz-range-progress { height: 4px; border-radius: 2px; background: var(--accent-blue); }
  .track input[type="range"]::-webkit-slider-thumb { -webkit-appearance: none; width: 16px; height: 16px; margin-top: -6px; border-radius: 50%; background: #fff; border: 1px solid var(--line-strong); box-shadow: 0 1px 3px rgba(0, 0, 0, .18); transition: transform .16s var(--ease), border-color .16s var(--ease); }
  .track input[type="range"]::-moz-range-thumb { width: 14px; height: 14px; border-radius: 50%; background: #fff; border: 1px solid var(--line-strong); box-shadow: 0 1px 3px rgba(0, 0, 0, .18); }
  .track input[type="range"]:hover::-webkit-slider-thumb { border-color: var(--accent-blue); }
  .track input[type="range"]:active::-webkit-slider-thumb { transform: scale(1.18); border-color: var(--accent-blue); }
  .track input[type="range"]:disabled { cursor: default; opacity: .5; }
  .time-readout { font: 500 12px/16px var(--sans); color: var(--ink-mid); font-variant-numeric: tabular-nums; min-width: 104px; text-align: right; }
  .keys { display: flex; justify-content: space-between; align-items: center; gap: 12px 18px; flex-wrap: wrap; padding: 8px 16px; border-top: 1px solid var(--line); font: 400 11px/16px var(--sans); color: var(--ink-soft); }
  .keys > div { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
  .keys span { display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; }
  kbd { display: inline-block; min-width: 18px; padding: 0 5px; text-align: center; border: 1px solid var(--line-strong); border-radius: var(--radius-sm); background: var(--surface-ledger); font: 500 10px/16px var(--sans); color: var(--ink-mid); }

  /* Right rail: Active Orders + Decision / Radio Ledger */
  .orders-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; padding: 12px; border-bottom: 1px solid var(--line); background: #fff; }
  .order-card {
    display: block; width: 100%; text-align: left; border: 1px solid var(--line); border-radius: 6px; padding: 9px 10px 8px; background: var(--surface-ledger); cursor: pointer;
    transition: border-color .15s var(--ease), background-color .15s var(--ease), transform .15s var(--ease), opacity .2s var(--ease);
  }
  .order-card:hover { background: var(--surface); border-color: var(--line-strong); }
  .order-card:active { transform: scale(.985); }
  .order-card.focused { border-color: var(--accent-blue); background: #f0f7ff; }
  .order-card.dead { opacity: .45; }
  .order-top { display: flex; justify-content: space-between; align-items: center; font: 600 12px/16px var(--sans); font-variant-numeric: tabular-nums; color: var(--ink-apple); }
  .order-team-T { color: var(--t-color); }
  .order-team-CT { color: var(--ct-color); }
  .hp { height: 2px; margin-top: 6px; background: var(--line); border-radius: 1px; overflow: hidden; }
  .hp i { display: block; height: 100%; width: 100%; background: #16a34a; transition: width .2s var(--ease), background-color .2s var(--ease); }
  .hp i.low { background: var(--bomb-red); }
  .order-verb { margin-top: 6px; font: 500 12px/16px var(--sans); color: var(--ink); word-break: break-word; }
  .order-meta { margin-top: 2px; font: 400 11px/14px var(--sans); color: var(--ink-soft); font-variant-numeric: tabular-nums; }

  .feed { position: relative; max-height: 380px; overflow-y: auto; padding: 14px 16px; }
  .timeline { display: grid; gap: 6px; border-left: 1px solid var(--line-strong); padding-left: 14px; margin-left: 4px; }
  .tl-item { position: relative; cursor: pointer; padding: 6px 8px; border-radius: 6px; border: 1px solid transparent; transition: background-color .15s var(--ease), border-color .15s var(--ease), opacity .2s var(--ease); }
  .tl-item:hover { background: var(--surface-ledger); }
  .tl-item.future { opacity: .5; }
  .tl-item.future:hover { opacity: 1; }
  .tl-item.active { background: var(--surface-rail); border-color: var(--line-strong); opacity: 1; }
  .tl-item::before { content: ""; position: absolute; left: -19px; top: 12px; width: 7px; height: 7px; border-radius: 50%; background: var(--accent-plum); box-shadow: 0 0 0 2px #fff; transition: transform .15s var(--ease); }
  .tl-item.active::before { transform: scale(1.4); }
  .tl-item.kind-decision::before { background: var(--accent-violet); }
  .tl-item.kind-kill::before { background: var(--ink); }
  .tl-item.kind-bomb::before { background: var(--bomb-red); }
  .tl-meta { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font: 400 11px/16px var(--sans); color: var(--ink-faint); font-variant-numeric: tabular-nums; }
  .tl-time { min-width: 38px; color: var(--ink-soft); }
  .tag { display: inline-block; padding: 0 5px; border: 1px solid var(--line-strong); border-radius: var(--radius-sm); background: #fff; font: 500 10px/14px var(--sans); color: var(--ink-mid); }
  .tag.kind { border-color: transparent; background: transparent; padding: 0; color: var(--ink-faint); letter-spacing: .04em; }
  .tl-body { margin-top: 3px; font: 500 12px/17px var(--sans); color: var(--ink); word-break: break-word; }
  .tl-body.say { font-weight: 400; color: var(--ink-mid); }

  /* Rounds Ledger Table */
  .table-wrap { border: 1px solid var(--line); border-radius: var(--radius); overflow-x: auto; background: #fff; }
  table { width: 100%; border-collapse: collapse; font: 400 13px/18px var(--sans); font-variant-numeric: tabular-nums; }
  th { text-align: left; padding: 11px 14px; font-weight: 500; font-size: 12px; color: var(--ink-soft); background: var(--surface-ledger); border-bottom: 1px solid var(--line); white-space: nowrap; }
  td { padding: 10px 14px; border-bottom: 1px solid var(--line); color: var(--ink-apple); white-space: nowrap; }
  th.num, td.num { text-align: right; }
  tr:last-child td { border-bottom: 0; }
  tbody tr.row { cursor: pointer; transition: background-color .15s var(--ease); }
  tbody tr.row:hover { background: var(--surface-ledger); }
  tbody tr.row:active { background: var(--surface-rail); }
  tbody tr.row.current { background: #f0f7ff; }
  tbody tr.row .watch { color: var(--accent-link); opacity: 0; transition: opacity .15s var(--ease); }
  tbody tr.row:hover .watch, tbody tr.row:focus-visible .watch, tbody tr.row.current .watch { opacity: 1; }
  td .pos { color: #166534; }
  td .neg { color: #991b1b; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: var(--radius-pill); font: 500 11px/15px var(--sans); white-space: nowrap; }
  .badge-win { background: #dcfce7; color: #166534; }
  .badge-loss { background: #fee2e2; color: #991b1b; }
  .badge-t { background: #fef3c7; color: #92400e; }
  .badge-ct { background: #dbeafe; color: #1e40af; }

  .empty { padding: 36px 20px; text-align: center; color: var(--ink-soft); font: 400 13px/20px var(--sans); }
  .hidden { display: none !important; }

  @media (max-width: 1020px) {
    .cards-3 { grid-template-columns: 1fr; }
    .inspector { grid-template-columns: 1fr; }
    .fields { grid-template-columns: 1fr 1fr; }
    .kpi-strip { grid-template-columns: repeat(3, 1fr); }
    .nav-links { display: none; }
    .hero h1 { font-size: 42px; line-height: 44px; }
  }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { transition: none !important; animation: none !important; scroll-behavior: auto !important; }
  }
</style>
</head>
<body>

<header class="topnav">
  <div class="brand"><span class="brand-mark"></span>StrikeBench <span style="font-weight:400;color:var(--ink-soft)">v1 · Dust II</span></div>
  <nav class="nav-links" aria-label="Primary">
    <button type="button" class="active" data-scroll="top">Overview</button>
    <button type="button" data-scroll="replay-sec">Replay Inspector</button>
    <button type="button" data-scroll="rounds-sec">Round Ledger</button>
  </nav>
  <div class="nav-status" role="status" aria-live="polite">
    <span class="status-dot" id="status-dot"></span>
    <span id="status-text">Ready</span>
  </div>
</header>

<main class="container" id="top">
  <section class="hero">
    <div>
      <h1>Tactical Brain Evaluation</h1>
      <p>Event-driven LLM strategy over a 16 Hz Dust II aim and movement controller. Fog-of-war legal observations, structured tactical orders, and team radio coordination.</p>
    </div>
    <div class="hero-actions">
      <button type="button" class="pill pill-primary" id="btn-run-round" data-run>Run Single Round</button>
      <button type="button" class="pill pill-outline" id="btn-run-suite" data-run>Run Full Suite</button>
    </div>
  </section>

  <!-- Match Launcher -->
  <section class="launcher" aria-label="Match launcher">
    <div class="presets">
      <span class="eyebrow">One-click start</span>
      <button type="button" class="pill pill-outline pill-sm" data-run data-preset="quick">Quick 2v2 Execute <small>1 round</small></button>
      <button type="button" class="pill pill-outline pill-sm" data-run data-preset="retake">3v3 A Retake <small>both sides</small></button>
      <button type="button" class="pill pill-outline pill-sm" data-run data-preset="bomb">3v3 Full Bomb <small>both sides</small></button>
      <button type="button" class="pill pill-outline pill-sm" data-run data-preset="suite" id="preset-suite">Full 12-Round Suite</button>
    </div>
    <div class="fields">
      <div class="field">
        <label for="sel-candidate">Candidate brain</label>
        <select id="sel-candidate"></select>
        <input id="inp-candidate" class="custom hidden" type="text" spellcheck="false" autocomplete="off" placeholder="anthropic:model-name" aria-label="Custom candidate LLM spec">
        <div class="note hidden" id="note-candidate"></div>
      </div>
      <div class="field">
        <label for="sel-opponent">Opponent brain</label>
        <select id="sel-opponent"></select>
        <input id="inp-opponent" class="custom hidden" type="text" spellcheck="false" autocomplete="off" placeholder="openai:model-name" aria-label="Custom opponent LLM spec">
        <div class="note hidden" id="note-opponent"></div>
      </div>
      <div class="field">
        <label for="sel-scenario">Scenario</label>
        <select id="sel-scenario"></select>
      </div>
      <div class="field">
        <label for="inp-seed">Seed</label>
        <input id="inp-seed" type="number" value="0" min="0" max="9999">
      </div>
      <div class="field">
        <span class="lbl" id="lbl-sides">Sides played</span>
        <div class="seg" id="swap-seg" role="group" aria-labelledby="lbl-sides">
          <button type="button" class="active" data-swap="1" title="Candidate plays the round once as T and once as CT">T &amp; CT</button>
          <button type="button" data-swap="0" title="Candidate plays only the scenario's default side">Default side</button>
        </div>
      </div>
      <div class="field field-run">
        <button type="button" class="pill pill-primary" id="btn-run-config" data-run>Run round</button>
      </div>
    </div>
    <div class="progress" id="progress" aria-hidden="true">
      <div class="progress-track"><div class="progress-fill" id="progress-fill"></div></div>
      <div class="progress-text" id="progress-text"></div>
    </div>
  </section>

  <!-- Benchmark Ledger Charts -->
  <div class="section-bar">
    <h2>Benchmark Index</h2>
    <div class="seg" id="side-filter" role="group" aria-label="Filter side">
      <button type="button" class="active" data-side="all">All Sides</button>
      <button type="button" data-side="T">T Side</button>
      <button type="button" data-side="CT">CT Side</button>
    </div>
  </div>

  <section class="cards-3" id="bench-charts">
    <div class="chart-card">
      <div class="chart-head"><span class="sq" style="background:#6c1bfd"></span><h3>Win Rate by Scenario</h3></div>
      <div class="chart-sub">Candidate round win % · Higher is better</div>
      <div class="bars" id="chart-winrate"><div class="empty">Run a match to populate</div></div>
    </div>
    <div class="chart-card">
      <div class="chart-head"><span class="sq" style="background:#f5c518"></span><h3>Damage Differential</h3></div>
      <div class="chart-sub">Mean (dealt − taken) per round · Higher is better</div>
      <div class="bars" id="chart-dmg"><div class="empty">Run a match to populate</div></div>
    </div>
    <div class="chart-card">
      <div class="chart-head"><span class="sq" style="background:#ff6b1a"></span><h3>Decisions per Round</h3></div>
      <div class="chart-sub">Event-driven brain wakeups · Efficiency metric</div>
      <div class="bars" id="chart-dec"><div class="empty">Run a match to populate</div></div>
    </div>
  </section>

  <section class="kpi-strip" id="kpi-strip">
    <div class="kpi"><div class="k">Win Rate</div><div class="v" id="kpi-wr">—</div></div>
    <div class="kpi"><div class="k">Rounds Played</div><div class="v" id="kpi-rounds">0</div></div>
    <div class="kpi"><div class="k">Bomb Plants / Defuses</div><div class="v" id="kpi-bomb">0 / 0</div></div>
    <div class="kpi"><div class="k">Mean Dmg Diff</div><div class="v" id="kpi-dmg">—</div></div>
    <div class="kpi"><div class="k">Survival Rate</div><div class="v" id="kpi-surv">—</div></div>
    <div class="kpi"><div class="k">Tokens / Est. Cost</div><div class="v" id="kpi-cost">0 · $0.00</div></div>
  </section>

  <!-- Replay Inspector -->
  <div class="section-bar" id="replay-sec">
    <h2>Dust II Tactical Replay Inspector</h2>
    <div class="section-tools">
      <div class="seg" id="view-mode-seg" role="group" aria-label="View mode">
        <button type="button" class="active" data-view="2d" title="2D Radar (1)">2D Radar</button>
        <button type="button" data-view="orbit" title="3D Orbit (2)">3D Orbit</button>
        <button type="button" data-view="pov" title="3D POV (3)">3D POV</button>
      </div>
      <select id="sel-focus-player" class="select-sm" aria-label="Focused player" title="Focused player ([ and ])">
        <option value="0">Focus: T1</option>
      </select>
      <div class="seg" id="overlay-toggle" role="group" aria-label="Radar overlays">
        <button type="button" class="active" data-ov="callouts">Callouts</button>
        <button type="button" class="active" data-ov="orders">Order Vectors</button>
        <button type="button" class="active" data-ov="fov">View Cones</button>
      </div>
    </div>
  </div>

  <section class="inspector">
    <div class="panel">
      <div class="panel-head">
        <h3 id="replay-title">No replay loaded</h3>
        <div class="section-tools">
          <select id="sel-replay" class="select-sm" aria-label="Loaded replay"><option value="">No replays yet</option></select>
          <div class="seg" id="speed-seg" role="group" aria-label="Playback speed">
            <button type="button" data-speed="0.5">0.5×</button>
            <button type="button" class="active" data-speed="1">1×</button>
            <button type="button" data-speed="2">2×</button>
            <button type="button" data-speed="4">4×</button>
          </div>
        </div>
      </div>
      <div class="radar-wrap" id="stage">
        <canvas id="radar"></canvas>
        <canvas id="map3d" class="hidden"></canvas>
        <div class="pov-xhair hidden" id="pov-xhair"></div>
        <div class="radar-hud top" id="hud-top">
          <div class="hud-chip">
            <span class="t-dot"></span><span id="hud-t">T 0</span>
            <span class="sep">|</span>
            <span class="ct-dot"></span><span id="hud-ct">CT 0</span>
          </div>
          <div class="hud-chip" id="hud-bomb">Bomb: —</div>
          <div class="hud-chip" id="hud-clock">0.0s</div>
        </div>
        <div class="radar-hud bottom" id="hud-bottom">
          <div class="hud-chip quiet" id="map3d-hint">Click a player to focus</div>
          <div class="hud-chip" id="hud-focus"></div>
        </div>
        <div class="stage-empty" id="stage-empty">
          <h4 id="empty-title">Watch a round unfold</h4>
          <p id="empty-body">No replay is loaded yet. Run a short 2v2 A execute with the built-in scripted brains and it will start playing here in a few seconds.</p>
          <button type="button" class="pill pill-primary" data-run data-preset="quick" id="btn-demo">Run a demo round</button>
        </div>
      </div>
      <div class="scrubber">
        <button type="button" class="pill pill-primary pill-sm" id="btn-play" disabled aria-label="Play or pause (Space)">Play</button>
        <div class="track">
          <div class="ticks" id="ticks" aria-hidden="true"></div>
          <input type="range" id="frame-slider" min="0" max="0" value="0" disabled aria-label="Replay position">
        </div>
        <span class="time-readout" id="frame-readout">0.0s / 0.0s</span>
      </div>
      <div class="keys" aria-label="Keyboard shortcuts">
        <div>
          <span><kbd>Space</kbd> Play / pause</span>
          <span><kbd>←</kbd><kbd>→</kbd> Step frame</span>
          <span><kbd>1</kbd><kbd>2</kbd><kbd>3</kbd> View</span>
          <span><kbd>[</kbd><kbd>]</kbd> Player</span>
        </div>
        <div>
          <span><i class="sq" style="background:var(--accent-violet)"></i> Order</span>
          <span><i class="sq" style="background:var(--ink)"></i> Kill</span>
          <span><i class="sq" style="background:var(--bomb-red)"></i> Bomb</span>
        </div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <h3>Tactical Brain &amp; Radio</h3>
        <div class="seg" id="feed-tabs" role="group" aria-label="Feed filter">
          <button type="button" class="active" data-tab="all">All</button>
          <button type="button" data-tab="radio">Radio</button>
          <button type="button" data-tab="decisions">Orders</button>
          <button type="button" data-tab="events">Events</button>
        </div>
      </div>
      <div class="orders-grid" id="orders-grid">
        <div class="empty" style="grid-column:1/-1;padding:18px">Each player's standing order appears here once a replay is loaded.</div>
      </div>
      <div class="feed" id="feed">
        <div class="timeline" id="timeline"><div class="empty" style="padding:14px">Orders, radio calls and kills will follow playback here.</div></div>
      </div>
    </div>
  </section>

  <!-- Round Ledger Table -->
  <div class="section-bar" id="rounds-sec">
    <h2>Round Ledger</h2>
  </div>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Scenario</th>
          <th class="num">Seed</th>
          <th>Side</th>
          <th>Result</th>
          <th>Reason</th>
          <th class="num">Duration</th>
          <th class="num">Dmg Diff</th>
          <th class="num">Decisions</th>
          <th class="num">Radio</th>
          <th></th>
        </tr>
      </thead>
      <tbody id="rounds-tbody">
        <tr><td colspan="10" class="empty">No rounds recorded yet. Pick a one-click start above to run your first match.</td></tr>
      </tbody>
    </table>
  </div>
</main>
<div class="tip" id="tip" role="tooltip"></div>

<script>
(() => {
  const state = {
    meta: null,
    replays: [],
    currentReplay: null,
    summaries: [],
    frameIdx: 0,
    playing: false,
    speed: 1,
    lastTickMs: 0,
    sideFilter: 'all',
    feedTab: 'all',
    viewMode: '2d', // '2d' | 'orbit' | 'pov'
    focusSlot: 0,
    overlays: { callouts: true, orders: true, fov: true },
    swapSides: true,
    busy: false,
    feedItems: [],
    feedActive: -2,
    radarProj: null,
  };

  const $ = (id) => document.getElementById(id);
  const REDUCED = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const SCROLL = REDUCED ? 'auto' : 'smooth';
  const ESC = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ESC[c]);
  const cap = (w) => (w ? w[0].toUpperCase() + w.slice(1) : w);
  const signed = (v, digits = 0) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(digits)}`;

  // sb_2v2_a_execute -> "2v2 A Execute"
  function scLabel(name) {
    return String(name || '').replace(/^sb_/, '').split('_')
      .map((p) => (/^[0-9]v[0-9]$/.test(p) ? p : cap(p))).join(' ');
  }
  // sb_2v2_a_execute_seed0_T -> "2v2 A Execute · seed 0 · T"
  function replayLabel(label) {
    const m = /^(.*)_seed([0-9]+)_(T|CT)$/.exec(label || '');
    return m ? `${scLabel(m[1])} · seed ${m[2]} · ${m[3]}` : scLabel(label);
  }
  const agentLabel = (a) => String(a).split('_').map(cap).join(' ');
  function calloutLabel(name) {
    if (!name) return '';
    const c = state.calloutByName && state.calloutByName[name];
    return (c && c.display_name) || String(name).split('_').map(cap).join(' ');
  }
  function orderLabel(o) {
    if (!o) return 'No order yet';
    const tgt = o.callout ? calloutLabel(o.callout) : (o.site ? `Site ${o.site}` : '');
    const verb = cap(String(o.verb || 'order').split('_').join(' '));
    return `${verb}${tgt ? ` → ${tgt}` : ''}${o.watch_callout ? ` · watch ${calloutLabel(o.watch_callout)}` : ''}`;
  }

  // Navigation scroll
  document.querySelectorAll('.nav-links button').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.nav-links button').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const target = $(btn.dataset.scroll);
      if (target) target.scrollIntoView({ behavior: SCROLL, block: 'start' });
    });
  });

  // Mouse clicks should not leave focus on a button, or Space would re-press it instead of play/pause.
  document.addEventListener('click', (e) => {
    const b = e.detail > 0 && e.target.closest && e.target.closest('button');
    if (b) b.blur();
  });

  function setStatus(text, busy = false, isErr = false) {
    $('status-text').textContent = text;
    $('status-text').title = text;
    $('status-dot').classList.toggle('busy', busy);
    $('status-dot').classList.toggle('err', isErr);
  }

  async function api(path, opts) {
    const res = await fetch(path, opts);
    if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
    return res.json();
  }

  // Segmented control helper: single-select by default, independent toggles when `multi`.
  function bindSeg(id, onPick, multi = false) {
    const seg = $(id);
    const sync = () => seg.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.classList.contains('active'))));
    seg.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b) return;
      if (multi) b.classList.toggle('active');
      else seg.querySelectorAll('button').forEach((x) => x.classList.toggle('active', x === b));
      sync();
      onPick(b);
    });
    sync();
    return (pred) => { seg.querySelectorAll('button').forEach((x) => x.classList.toggle('active', pred(x))); sync(); };
  }

  async function init() {
    setStatus('Loading Dust II navmesh…', true);
    state.meta = await api('/api/meta');
    state.calloutByName = {};
    for (const c of (state.meta.callouts || [])) state.calloutByName[c.name] = c;
    populateSelectors();
    await refreshLists();
    setStatus('Ready', false);
    renderFrame();
    requestAnimationFrame(loop);
  }

  // ---- Match launcher ----
  const CUSTOM = '__custom';
  const SPEC_RE = /^(openai|anthropic|gemini):.+$/i;

  function populateSelectors() {
    const agents = state.meta.agents;
    const opts = `<optgroup label="Built-in baselines">${agents.map((a) => `<option value="${esc(a)}">${esc(agentLabel(a))}</option>`).join('')}</optgroup>`
      + `<optgroup label="Language model"><option value="${CUSTOM}">Custom LLM…</option></optgroup>`;
    for (const who of ['candidate', 'opponent']) {
      const sel = $(`sel-${who}`);
      sel.innerHTML = opts;
      sel.value = who === 'candidate' ? 'scripted_default' : 'aggressive';
      sel.addEventListener('change', () => {
        const custom = sel.value === CUSTOM;
        $(`inp-${who}`).classList.toggle('hidden', !custom);
        if (custom) $(`inp-${who}`).focus();
        validateSpec(who, false);
      });
      $(`inp-${who}`).addEventListener('input', () => validateSpec(who, false));
    }
    const sc = $('sel-scenario');
    sc.innerHTML = state.meta.scenarios.map((s) => `<option value="${esc(s.name)}">${esc(scLabel(s.name))}</option>`).join('');
    $('preset-suite').textContent = `Full ${state.meta.scenarios.length * 2}-Round Suite`;
    updateRunLabel();
  }

  // Returns the agent spec string, or null when a custom spec is missing or malformed.
  function validateSpec(who, strict) {
    const sel = $(`sel-${who}`), inp = $(`inp-${who}`), note = $(`note-${who}`);
    if (sel.value !== CUSTOM) { note.classList.add('hidden'); inp.classList.remove('invalid'); return sel.value; }
    const v = inp.value.trim();
    const ok = SPEC_RE.test(v);
    const showBad = !ok && (strict || v.length > 0);
    inp.classList.toggle('invalid', showBad);
    note.classList.remove('hidden');
    note.classList.toggle('bad', showBad);
    note.textContent = showBad
      ? 'Use provider:model with openai, anthropic or gemini.'
      : 'provider:model, e.g. openai:…, anthropic:… or gemini:…. The API key is read from the server environment.';
    return ok ? v : null;
  }

  function updateRunLabel() {
    $('btn-run-config').textContent = state.swapSides ? 'Run 2 rounds' : 'Run round';
    $('btn-run-round').textContent = state.swapSides ? 'Run Scenario' : 'Run Single Round';
  }
  bindSeg('swap-seg', (b) => { state.swapSides = b.dataset.swap === '1'; updateRunLabel(); });

  const PRESETS = {
    quick: { mode: 'single', scenario: 'sb_2v2_a_execute', swap: false },
    retake: { mode: 'single', scenario: 'sb_3v3_a_retake', swap: true },
    bomb: { mode: 'single', scenario: 'sb_3v3_full_bomb', swap: true },
    suite: { mode: 'suite', swap: true },
  };

  function setBusy(busy) {
    state.busy = busy;
    document.querySelectorAll('[data-run]').forEach((b) => { b.disabled = busy; });
    $('empty-title').textContent = busy ? 'Running the round…' : 'Watch a round unfold';
  }

  function setProgress(kind, text, frac) {
    const p = $('progress');
    p.className = `progress on ${kind}`;
    p.setAttribute('aria-hidden', 'false');
    $('progress-text').textContent = text;
    $('progress-text').title = text;
    if (frac != null) $('progress-fill').style.width = `${Math.round(frac * 100)}%`;
  }

  async function launchJob(mode, preset) {
    if (state.busy) return;
    if (preset) {
      if (preset.scenario) $('sel-scenario').value = preset.scenario;
      state.swapSides = preset.swap;
      setSwapSeg((x) => (x.dataset.swap === '1') === preset.swap);
      updateRunLabel();
    }
    const candidate = validateSpec('candidate', true);
    const opponent = validateSpec('opponent', true);
    if (!candidate || !opponent) {
      $(`inp-${candidate ? 'opponent' : 'candidate'}`).focus();
      setStatus('Enter a valid LLM spec to run', false, true);
      return;
    }
    const body = {
      mode,
      candidate,
      opponent,
      scenarios: mode === 'single' ? [$('sel-scenario').value] : null,
      seeds: [Number($('inp-seed').value) || 0],
      swap_sides: state.swapSides,
    };
    const what = mode === 'single' ? scLabel(body.scenarios[0]) : 'full suite';
    const t0 = performance.now();
    const secs = () => `${((performance.now() - t0) / 1000).toFixed(0)}s`;
    setBusy(true);
    setStatus(`Running ${what}…`, true);
    setProgress('indet', `Starting ${what}…`, 0);
    try {
      const { job_id } = await api('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      while (true) {
        await new Promise((r) => setTimeout(r, 400));
        const job = await api(`/api/jobs/${job_id}`);
        if (job.status === 'done') {
          const n = job.rounds_completed;
          await refreshLists(job.latest_replay_id || null);
          const msg = `Completed ${n} round${n === 1 ? '' : 's'} in ${secs()}`;
          setStatus(msg, false);
          setProgress('done', msg, 1);
          if (mode === 'single' && state.currentReplay) {
            $('replay-sec').scrollIntoView({ behavior: SCROLL, block: 'start' });
            setPlaying(true);
          }
          setTimeout(() => { if (!state.busy) { $('progress').className = 'progress'; $('progress').setAttribute('aria-hidden', 'true'); } }, 4000);
          break;
        }
        if (job.status === 'error') throw new Error(job.error || 'job failed');
        const total = job.rounds_total || 0, done = job.rounds_completed || 0;
        if (total > 0) {
          const cur = job.current ? ` · ${scLabel(job.current)}` : '';
          setProgress('', `Round ${Math.min(done + 1, total)} of ${total}${cur} · ${secs()}`, done / total);
          setStatus(`Running ${what} · ${done}/${total}`, true);
        } else {
          setProgress('indet', `Running ${what} · ${secs()}`, null);
        }
      }
    } catch (err) {
      setStatus(`Error: ${err.message}`, false, true);
      setProgress('err', `Run failed: ${err.message}`, 1);
    } finally {
      setBusy(false);
    }
  }
  const setSwapSeg = (pred) => { $('swap-seg').querySelectorAll('button').forEach((x) => { x.classList.toggle('active', pred(x)); x.setAttribute('aria-pressed', String(pred(x))); }); };

  $('btn-run-round').addEventListener('click', () => launchJob('single'));
  $('btn-run-config').addEventListener('click', () => launchJob('single'));
  $('btn-run-suite').addEventListener('click', () => launchJob('suite'));
  document.querySelectorAll('[data-preset]').forEach((b) => {
    b.addEventListener('click', () => { const p = PRESETS[b.dataset.preset]; launchJob(p.mode, p); });
  });

  // ---- Replays ----
  async function refreshLists(selectReplayId = null) {
    const [repRes, benchRes] = await Promise.all([api('/api/replays'), api('/api/benchmarks')]);
    state.replays = repRes.replays || [];
    state.summaries = benchRes.summaries || [];

    const sel = $('sel-replay');
    if (state.replays.length === 0) {
      sel.innerHTML = '<option value="">No replays yet</option>';
    } else {
      sel.innerHTML = state.replays.map((r) => `<option value="${esc(r.id)}">${esc(replayLabel(r.label))}</option>`).join('');
      const targetId = selectReplayId || (state.currentReplay ? state.currentReplay._id : state.replays[0].id);
      if (targetId) {
        sel.value = targetId;
        await loadReplay(targetId);
      }
    }
    renderBenchmarks();
  }

  function frameIdxForStep(step) {
    const frames = state.currentReplay.replay.frames || [];
    let lo = 0, hi = frames.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (frames[mid].step >= step) hi = mid; else lo = mid + 1;
    }
    return lo;
  }

  async function loadReplay(id) {
    if (!id) return;
    const data = await api(`/api/replays/${encodeURIComponent(id)}`);
    data._id = id;
    state.currentReplay = data;
    state.frameIdx = 0;
    setPlaying(false);
    const frames = data.replay.frames || [];
    const slider = $('frame-slider');
    slider.max = Math.max(0, frames.length - 1);
    slider.value = 0;
    slider.disabled = frames.length < 2;
    $('btn-play').disabled = frames.length < 2;
    $('stage-empty').classList.add('hidden');
    const sb = data.strikebench || {};
    $('replay-title').innerHTML = `${esc(scLabel(sb.scenario || data.replay.scenario_name))}`
      + `<small>T ${esc(sb.t_agent || '?')} vs CT ${esc(sb.ct_agent || '?')} · seed ${esc(sb.seed == null ? '?' : sb.seed)}</small>`;
    const roster = (data.replay.roster || []);
    state.rosterById = {};
    for (const r of roster) state.rosterById[r.player_id] = r;
    const fp = $('sel-focus-player');
    if (roster.length) {
      fp.innerHTML = roster.map((r) => `<option value="${r.player_id}">Focus: ${esc(r.name)} (${esc(r.team)})</option>`).join('');
      if (!state.rosterById[state.focusSlot]) state.focusSlot = roster[0].player_id;
      fp.value = String(state.focusSlot);
    }
    $('orders-grid').innerHTML = '';
    renderFeed();
    renderTicks();
    renderFrame();
    document.querySelectorAll('#rounds-tbody tr.row').forEach((tr) => tr.classList.toggle('current', tr.dataset.replay === id));
  }

  function seek(idx) {
    const rep = state.currentReplay;
    if (!rep) return;
    const n = (rep.replay.frames || []).length;
    state.frameIdx = Math.max(0, Math.min(n - 1, idx));
    $('frame-slider').value = state.frameIdx;
    renderFrame();
  }

  function setPlaying(on) {
    state.playing = on;
    $('btn-play').textContent = on ? 'Pause' : 'Play';
  }

  function togglePlay() {
    if (!state.currentReplay) return;
    const frames = state.currentReplay.replay.frames || [];
    if (!state.playing && state.frameIdx >= frames.length - 1) seek(0);
    setPlaying(!state.playing);
  }

  function setFocus(slot) {
    state.focusSlot = slot;
    $('sel-focus-player').value = String(slot);
    renderFrame();
  }

  function cycleFocus(dir) {
    const roster = (state.currentReplay && state.currentReplay.replay.roster) || [];
    if (!roster.length) return;
    const i = Math.max(0, roster.findIndex((r) => r.player_id === state.focusSlot));
    setFocus(roster[(i + dir + roster.length) % roster.length].player_id);
  }

  // ---- Benchmarks ----
  function allRounds() {
    const out = [];
    for (const s of state.summaries) {
      for (const r of (s.rounds || [])) out.push(r);
    }
    return out;
  }

  const CHARTS = ['chart-winrate', 'chart-dmg', 'chart-dec'];

  function drawBars(elId, values, fmt, maxVal) {
    const palette = ['#c26d4f', '#1f1f1f', '#2d9d57', '#1184ff', '#ff6b1a', '#7c6ee6'];
    const el = $(elId);
    el.style.gridTemplateColumns = `repeat(${Math.max(1, values.length)}, 1fr)`;
    el.innerHTML = values.map((v, i) => {
      const pct = Math.max(12, Math.min(100, (Math.abs(v.val) / Math.max(maxVal, 1e-6)) * 100));
      const color = v.val < 0 ? '#dc2626' : palette[i % palette.length];
      const lbl = esc(scLabel(v.label));
      return `<div class="bar-col" tabindex="0" data-t="${lbl}" data-k="${esc(v.metric)}" data-v="${esc(v.exact)}" data-n="${esc(v.detail)}">
        <div class="bar-fill" data-h="${pct}" style="height:${REDUCED ? pct : 0}%;background:${color}">${fmt(v.val)}</div>
        <div class="bar-lbl">${lbl}</div>
      </div>`;
    }).join('');
    if (!REDUCED) {
      requestAnimationFrame(() => requestAnimationFrame(() => {
        el.querySelectorAll('.bar-fill').forEach((b) => { b.style.height = `${b.dataset.h}%`; });
      }));
    }
  }

  function renderBenchmarks() {
    const every = allRounds();
    const rounds = every.filter((r) => state.sideFilter === 'all' || r.candidate_team === state.sideFilter);
    const tbody = $('rounds-tbody');
    if (rounds.length === 0) {
      const msg = every.length
        ? `No ${state.sideFilter}-side rounds yet. Switch the filter back to All Sides or run with “T &amp; CT”.`
        : 'No rounds recorded yet. Pick a one-click start above to run your first match.';
      tbody.innerHTML = `<tr><td colspan="10" class="empty">${msg}</td></tr>`;
      for (const id of CHARTS) {
        $(id).style.gridTemplateColumns = '1fr';
        $(id).innerHTML = `<div class="empty">${every.length ? 'No rounds for this side' : 'Run a match to populate'}</div>`;
      }
      $('kpi-wr').textContent = '—'; $('kpi-rounds').textContent = '0'; $('kpi-bomb').textContent = '0 / 0';
      $('kpi-dmg').textContent = '—'; $('kpi-surv').textContent = '—'; $('kpi-cost').textContent = '0 · $0.00';
      return;
    }

    const wins = rounds.filter((r) => r.candidate_won).length;
    const plants = rounds.filter((r) => r.bomb_planted).length;
    const defuses = rounds.filter((r) => r.bomb_defused).length;
    const dmgDiff = rounds.reduce((a, r) => a + r.candidate_damage_diff, 0) / rounds.length;
    const surv = rounds.reduce((a, r) => a + r.candidate_survivors, 0);
    const slots = Math.max(1, rounds.reduce((a, r) => a + r.candidate_team_size, 0));
    const tokens = rounds.reduce((a, r) => a + ((r.candidate_usage && r.candidate_usage.total_tokens) || 0), 0);
    const cost = rounds.reduce((a, r) => a + ((r.candidate_usage && r.candidate_usage.estimated_cost_usd) || 0), 0);

    $('kpi-wr').innerHTML = `${((wins / rounds.length) * 100).toFixed(1)}% <small>${wins}/${rounds.length}</small>`;
    $('kpi-rounds').textContent = String(rounds.length);
    $('kpi-bomb').textContent = `${plants} / ${defuses}`;
    $('kpi-dmg').textContent = signed(dmgDiff, 1);
    $('kpi-surv').textContent = `${((surv / slots) * 100).toFixed(1)}%`;
    $('kpi-cost').textContent = `${tokens.toLocaleString()} · $${cost.toFixed(cost > 0 && cost < 0.01 ? 4 : 2)}`;

    // Aggregate by scenario
    const bySc = new Map();
    for (const r of rounds) {
      if (!bySc.has(r.scenario)) bySc.set(r.scenario, []);
      bySc.get(r.scenario).push(r);
    }
    const scList = [...bySc.entries()];
    const nRounds = (arr) => `${arr.length} round${arr.length === 1 ? '' : 's'}`;
    const mean = (arr, key) => arr.reduce((a, r) => a + r[key], 0) / arr.length;

    drawBars('chart-winrate', scList.map(([k, arr]) => {
      const w = arr.filter((r) => r.candidate_won).length;
      const val = (w / arr.length) * 100;
      return { label: k, val, metric: 'Win rate', exact: `${val.toFixed(1)}%`, detail: `${w} won of ${nRounds(arr)}` };
    }), (v) => `${Math.round(v)}%`, 100);

    const dmgVals = scList.map(([k, arr]) => {
      const val = mean(arr, 'candidate_damage_diff');
      return { label: k, val, metric: 'Mean damage diff', exact: signed(val, 1), detail: nRounds(arr) };
    });
    drawBars('chart-dmg', dmgVals, (v) => signed(v), Math.max(100, ...dmgVals.map((x) => Math.abs(x.val))));

    const decVals = scList.map(([k, arr]) => {
      const val = mean(arr, 'candidate_decisions');
      return { label: k, val, metric: 'Decisions / round', exact: val.toFixed(1), detail: nRounds(arr) };
    });
    drawBars('chart-dec', decVals, (v) => `${v.toFixed(0)}`, Math.max(20, ...decVals.map((x) => x.val)));

    const curId = state.currentReplay ? state.currentReplay._id : '';
    tbody.innerHTML = rounds.map((r) => {
      const rid = r.replay_id || '';
      return `
      <tr class="${rid ? 'row' : ''}${rid && rid === curId ? ' current' : ''}" data-replay="${esc(rid)}"${rid ? ' tabindex="0"' : ''}>
        <td><strong>${esc(scLabel(r.scenario))}</strong></td>
        <td class="num">${r.seed}</td>
        <td><span class="badge ${r.candidate_team === 'T' ? 'badge-t' : 'badge-ct'}">${esc(r.candidate_team)}</span></td>
        <td><span class="badge ${r.candidate_won ? 'badge-win' : 'badge-loss'}">${r.candidate_won ? 'WIN' : 'LOSS'}</span></td>
        <td>${esc(String(r.end_reason).split('_').join(' '))}</td>
        <td class="num">${r.duration_sec.toFixed(1)}s</td>
        <td class="num"><span class="${r.candidate_damage_diff >= 0 ? 'pos' : 'neg'}">${signed(r.candidate_damage_diff)}</span></td>
        <td class="num">${r.candidate_decisions}</td>
        <td class="num">${r.radio_messages}</td>
        <td class="num">${rid ? '<span class="watch">Watch replay ›</span>' : ''}</td>
      </tr>`;
    }).join('');
  }

  function openRow(tr) {
    const rid = tr && tr.dataset.replay;
    if (!rid) return;
    $('sel-replay').value = rid;
    loadReplay(rid);
    $('replay-sec').scrollIntoView({ behavior: SCROLL, block: 'start' });
  }
  $('rounds-tbody').addEventListener('click', (e) => openRow(e.target.closest('tr.row')));
  $('rounds-tbody').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && e.target.matches('tr.row')) openRow(e.target);
  });

  // Chart tooltip (one shared element, follows the pointer or sits above a focused bar)
  const tip = $('tip');
  function showTip(col, x, y) {
    tip.innerHTML = `<b>${esc(col.dataset.t)}</b><div class="row"><span>${esc(col.dataset.k)}</span><span>${esc(col.dataset.v)}</span></div><div class="row"><span>Sample</span><span>${esc(col.dataset.n)}</span></div>`;
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    tip.style.left = `${Math.max(8, Math.min(window.innerWidth - tw - 8, x - tw / 2))}px`;
    tip.style.top = `${Math.max(52, y - th - 12)}px`;
    tip.classList.add('on');
  }
  const hideTip = () => tip.classList.remove('on');
  const charts = $('bench-charts');
  charts.addEventListener('mousemove', (e) => {
    const col = e.target.closest('.bar-col');
    if (col) showTip(col, e.clientX, e.clientY); else hideTip();
  });
  charts.addEventListener('mouseleave', hideTip);
  charts.addEventListener('focusin', (e) => {
    const col = e.target.closest('.bar-col');
    if (!col) return;
    const r = col.querySelector('.bar-fill').getBoundingClientRect();
    showTip(col, r.left + r.width / 2, r.top);
  });
  charts.addEventListener('focusout', hideTip);
  window.addEventListener('scroll', hideTip, { passive: true });

  // ---- Decision & radio timeline ----
  const teamPill = (team, name) => `<span class="badge ${team === 'T' ? 'badge-t' : 'badge-ct'}">${esc(name)}</span>`;
  function slotPill(slot) {
    const r = (state.rosterById || {})[slot];
    return r ? teamPill(r.team, r.name) : `<span class="tag">#${esc(slot)}</span>`;
  }

  function renderFeed() {
    const rep = state.currentReplay;
    const tl = $('timeline');
    state.feedItems = [];
    state.feedActive = -2;
    if (!rep) return;
    const sb = rep.strikebench || {};
    const tab = state.feedTab;
    const items = [];
    const time = (t) => `<span class="tl-time">${(t || 0).toFixed(1)}s</span>`;
    if (tab === 'all' || tab === 'radio') {
      for (const m of (sb.radio_log || [])) {
        items.push({
          step: m.step, kind: 'radio',
          meta: `${time(m.time_sec)}${teamPill(m.team, m.sender)}<span>at ${esc(calloutLabel(m.callout))}</span><span class="tag kind">RADIO</span>`,
          body: `“${esc(m.message)}”`, say: true,
        });
      }
    }
    if (tab === 'all' || tab === 'decisions') {
      for (const d of (sb.decisions || [])) {
        const trig = (d.triggers || []).map((t) => `<span class="tag">${esc(String(t).split('_').join(' '))}</span>`).join('');
        items.push({
          step: d.step, kind: 'decision',
          meta: `${time(d.time_sec)}${teamPill(d.team, d.player)}${trig}`,
          body: esc(orderLabel(d.order)),
        });
      }
    }
    if (tab === 'all' || tab === 'events') {
      for (const ev of (rep.replay.events || [])) {
        if (ev.event === 'player_death') {
          items.push({
            step: ev.step || 0, kind: 'kill',
            meta: `${time(ev.time_sec)}<span class="tag kind">KILL</span>`,
            body: `${slotPill(ev.attacker_slot)} eliminated ${slotPill(ev.player_slot)}${ev.headshot ? ' · headshot' : ''}`,
          });
        } else if (['bomb_planted', 'bomb_defused', 'bomb_exploded'].includes(ev.event)) {
          items.push({
            step: ev.step || 0, kind: 'bomb',
            meta: `${time(ev.time_sec)}<span class="tag kind">BOMB</span>`,
            body: esc(cap(ev.event.split('_').join(' '))),
          });
        }
      }
    }
    items.sort((a, b) => a.step - b.step);
    tl.innerHTML = items.length ? items.map((it, i) => `
      <div class="tl-item kind-${it.kind}" data-i="${i}">
        <div class="tl-meta">${it.meta}</div>
        <div class="tl-body${it.say ? ' say' : ''}">${it.body}</div>
      </div>
    `).join('') : '<div class="empty" style="padding:14px">Nothing of this kind happened in this round.</div>';
    const els = tl.querySelectorAll('.tl-item');
    items.forEach((it, i) => { it.el = els[i]; });
    state.feedItems = items;
  }

  $('timeline').addEventListener('click', (e) => {
    const el = e.target.closest('.tl-item');
    if (!el || !state.currentReplay) return;
    seek(frameIdxForStep(state.feedItems[Number(el.dataset.i)].step));
  });

  // Highlight the most recent item at the playhead and keep it in view inside the feed.
  function syncFeed(step) {
    const items = state.feedItems;
    let idx = -1;
    for (let i = 0; i < items.length && items[i].step <= step; i++) idx = i;
    if (idx === state.feedActive) return;
    state.feedActive = idx;
    items.forEach((it, i) => {
      it.el.classList.toggle('active', i === idx);
      it.el.classList.toggle('future', i > idx);
    });
    const feed = $('feed');
    const top = idx < 0 ? 0 : items[idx].el.offsetTop - (feed.clientHeight - items[idx].el.offsetHeight) / 2;
    feed.scrollTo({ top: Math.max(0, top), behavior: state.playing && state.speed > 2 ? 'auto' : SCROLL });
  }

  // Tick markers above the scrubber: decisions, kills, bomb events.
  function renderTicks() {
    const rep = state.currentReplay;
    const frames = rep.replay.frames || [];
    const last = Math.max(1, frames.length - 1);
    const marks = new Map();
    const rank = { order: 0, kill: 1, bomb: 2 };
    const add = (step, kind, label) => {
      const idx = frameIdxForStep(step);
      const prev = marks.get(idx);
      if (!prev) marks.set(idx, { kind, labels: [label] });
      else { prev.labels.push(label); if (rank[kind] > rank[prev.kind]) prev.kind = kind; }
    };
    for (const d of ((rep.strikebench || {}).decisions || [])) add(d.step, 'order', `${d.player}: ${orderLabel(d.order)}`);
    for (const ev of (rep.replay.events || [])) {
      const who = (s) => ((state.rosterById[s] || {}).name || `#${s}`);
      if (ev.event === 'player_death') add(ev.step || 0, 'kill', `${who(ev.attacker_slot)} eliminated ${who(ev.player_slot)}`);
      else if (['bomb_planted', 'bomb_defused', 'bomb_exploded'].includes(ev.event)) add(ev.step || 0, 'bomb', cap(ev.event.split('_').join(' ')));
    }
    $('ticks').innerHTML = [...marks.entries()].map(([idx, m]) => {
      const t = (frames[idx] ? frames[idx].time_sec : 0).toFixed(1);
      return `<button type="button" tabindex="-1" class="tick k-${m.kind}" data-idx="${idx}" style="left:${(idx / last) * 100}%" title="${esc(`${t}s · ${m.labels.slice(0, 4).join(' · ')}${m.labels.length > 4 ? ' …' : ''}`)}"></button>`;
    }).join('');
  }
  $('ticks').addEventListener('click', (e) => {
    const t = e.target.closest('.tick');
    if (t) seek(Number(t.dataset.idx));
  });

  function activeOrdersAtStep(step) {
    const map = new Map();
    const decs = (state.currentReplay && state.currentReplay.strikebench && state.currentReplay.strikebench.decisions) || [];
    for (const d of decs) {
      if (d.step <= step) map.set(d.slot, d);
    }
    return map;
  }

  // Order cards are built once per replay and patched per frame, so hover and clicks survive playback.
  function renderOrders(frame, orderMap) {
    const og = $('orders-grid');
    const players = frame.players || [];
    if (og.querySelectorAll('.order-card').length !== players.length) {
      og.innerHTML = players.map((pl) => `<button type="button" class="order-card" data-slot="${pl.id}">
        <div class="order-top"><span class="order-team-${esc(pl.team)}">${esc(pl.name)}</span><span class="o-hp"></span></div>
        <div class="hp"><i></i></div>
        <div class="order-verb"></div>
        <div class="order-meta"></div>
      </button>`).join('');
    }
    const cards = og.querySelectorAll('.order-card');
    players.forEach((pl, i) => {
      const card = cards[i];
      const dec = orderMap.get(pl.id);
      card.dataset.slot = pl.id;
      card.classList.toggle('dead', !pl.alive);
      card.classList.toggle('focused', pl.id === state.focusSlot);
      card.setAttribute('aria-pressed', String(pl.id === state.focusSlot));
      const set = (sel, text) => { const el = card.querySelector(sel); if (el.textContent !== text) el.textContent = text; };
      set('.o-hp', pl.alive ? `${pl.hp} HP` : 'DEAD');
      set('.order-verb', orderLabel(dec ? dec.order : null));
      set('.order-meta', `${calloutLabel(pl.callout) || '—'}${pl.weapon ? ` · ${pl.weapon}` : ''}${pl.has_bomb ? ' · C4' : ''}`);
      const bar = card.querySelector('.hp i');
      bar.style.width = `${pl.alive ? Math.max(0, Math.min(100, pl.hp)) : 0}%`;
      bar.classList.toggle('low', pl.hp <= 35);
    });
  }
  $('orders-grid').addEventListener('click', (e) => {
    const card = e.target.closest('.order-card');
    if (card) setFocus(Number(card.dataset.slot));
  });

  const HINTS = {
    '2d': 'Click a player to focus',
    orbit: 'Drag to orbit · Scroll to zoom',
    pov: 'First-person view · [ ] switches player',
  };

  function renderFrame() {
    const rep = state.currentReplay;
    const frames = rep ? (rep.replay.frames || []) : [];
    const has = frames.length > 0;
    $('hud-top').classList.toggle('hidden', !has);
    $('hud-bottom').classList.toggle('hidden', !has);
    $('radar').classList.toggle('pickable', has);
    if (!has) {
      // Empty state: still draw the Dust II footprint behind the invitation.
      if (state.viewMode === '2d') drawRadar({ players: [] }, new Map());
      return;
    }
    const frame = frames[Math.min(state.frameIdx, frames.length - 1)];
    const lastT = frames[frames.length - 1].time_sec;

    $('frame-readout').textContent = `${frame.time_sec.toFixed(1)}s / ${lastT.toFixed(1)}s`;
    $('frame-readout').title = `Frame ${state.frameIdx} of ${frames.length - 1}`;
    $('frame-slider').style.setProperty('--pct', `${(state.frameIdx / Math.max(1, frames.length - 1)) * 100}%`);
    $('hud-t').textContent = `T ${frame.t_alive}`;
    $('hud-ct').textContent = `CT ${frame.ct_alive}`;
    $('hud-clock').textContent = `${frame.time_sec.toFixed(1)}s`;
    const b = frame.bomb || {};
    const bombEl = $('hud-bomb');
    if (b.planted) {
      bombEl.textContent = `C4 planted${b.site ? ` · ${b.site}` : ''} · ${(b.time_remaining_sec || 0).toFixed(1)}s`;
      bombEl.classList.add('bomb-live');
    } else {
      const carrier = b.carrier_id != null ? (state.rosterById[b.carrier_id] || {}).name : null;
      bombEl.textContent = `C4 ${b.state || 'carried'}${carrier ? ` · ${carrier}` : ''}`;
      bombEl.classList.remove('bomb-live');
    }
    const foc = (frame.players || []).find((p) => p.id === state.focusSlot);
    $('hud-focus').innerHTML = foc
      ? `<span class="${foc.team === 'T' ? 't-dot' : 'ct-dot'}"></span>${esc(foc.name)}<span class="sep">|</span>${foc.alive ? `${foc.hp} HP` : 'Dead'}${foc.alive && foc.weapon ? `<span class="sep">|</span>${esc(foc.weapon)}` : ''}`
      : '';
    $('hud-focus').classList.toggle('hidden', !foc);
    $('map3d-hint').textContent = (state.viewMode !== '2d' && gl3d.unsupported)
      ? 'This browser has no WebGL2. Press 1 for the 2D radar'
      : HINTS[state.viewMode];

    const orderMap = activeOrdersAtStep(frame.step);
    renderOrders(frame, orderMap);
    syncFeed(frame.step);

    if (state.viewMode === '2d') {
      drawRadar(frame, orderMap);
    } else {
      draw3D(frame, orderMap);
    }
  }

  function drawRadar(frame, orderMap) {
    const canvas = $('radar');
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#0e1116';
    ctx.fillRect(0, 0, w, h);

    // Fixed Dust II map bounds so the radar stays rock-steady
    const minX = -2300, maxX = 1850, minY = -1050, maxY = 3250;
    const pad = 28;
    const scale = Math.min((w - pad * 2) / (maxX - minX), (h - pad * 2) / (maxY - minY));
    const ox = (w - (maxX - minX) * scale) * 0.5;
    const oy = (h - (maxY - minY) * scale) * 0.5;
    const toX = (x) => ox + (x - minX) * scale;
    const toY = (y) => h - (oy + (y - minY) * scale);
    state.radarProj = { toX, toY };

    // Navmesh floor footprint
    const pts = (state.meta && state.meta.nav_points) || [];
    ctx.fillStyle = 'rgba(255, 255, 255, 0.09)';
    for (let i = 0; i < pts.length; i++) {
      ctx.fillRect(toX(pts[i][0]) - 2, toY(pts[i][1]) - 2, 4, 4);
    }

    // Callouts
    const callouts = (state.meta && state.meta.callouts) || [];
    const calloutByName = state.calloutByName || {};

    if (state.overlays.callouts) {
      ctx.font = '500 10px Inter, sans-serif';
      ctx.textAlign = 'center';
      for (const c of callouts) {
        const cx = toX(c.anchor[0]), cy = toY(c.anchor[1]);
        if (c.is_bomb_site) {
          ctx.strokeStyle = 'rgba(220, 38, 38, .6)';
          ctx.lineWidth = 1.2;
          ctx.strokeRect(cx - 14, cy - 14, 28, 28);
          ctx.fillStyle = 'rgba(254, 202, 202, .95)';
          ctx.fillText(`SITE ${c.is_bomb_site}`, cx, cy - 18);
        } else {
          ctx.fillStyle = 'rgba(255, 255, 255, .46)';
          ctx.fillText(c.name, cx, cy + 3);
        }
      }
    }

    // Order target vectors
    if (state.overlays.orders) {
      for (const pl of (frame.players || [])) {
        if (!pl.alive) continue;
        const dec = orderMap.get(pl.id);
        const co = dec && dec.order && dec.order.callout ? calloutByName[dec.order.callout] : null;
        if (!co) continue;
        const focused = pl.id === state.focusSlot;
        const tx = toX(co.anchor[0]), ty = toY(co.anchor[1]);
        ctx.beginPath();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = pl.team === 'T' ? `rgba(245, 158, 11, ${focused ? .95 : .5})` : `rgba(41, 151, 255, ${focused ? .95 : .55})`;
        ctx.lineWidth = focused ? 2 : 1.5;
        ctx.moveTo(toX(pl.x), toY(pl.y));
        ctx.lineTo(tx, ty);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.arc(tx, ty, focused ? 4 : 3, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    // Bomb marker
    const b = frame.bomb || {};
    if (b.x != null && b.y != null) {
      const bx = toX(b.x), by = toY(b.y);
      ctx.beginPath();
      ctx.arc(bx, by, b.planted ? 7 : 5, 0, Math.PI * 2);
      ctx.fillStyle = b.planted ? '#ef4444' : '#f59e0b';
      ctx.fill();
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = '#fecaca';
      ctx.font = '600 10px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('C4', bx, by + 19);
    }

    // Players
    for (const pl of (frame.players || [])) {
      const px = toX(pl.x), py = toY(pl.y);
      const focused = pl.id === state.focusSlot;
      if (!pl.alive) {
        ctx.strokeStyle = 'rgba(255,255,255,.4)';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(px - 4, py - 4); ctx.lineTo(px + 4, py + 4);
        ctx.moveTo(px + 4, py - 4); ctx.lineTo(px - 4, py + 4);
        ctx.stroke();
        continue;
      }
      const rad = (pl.yaw || 0) * Math.PI / 180;
      if (state.overlays.fov) {
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.arc(px, py, focused ? 34 : 26, -rad - 0.5, -rad + 0.5);
        ctx.closePath();
        ctx.fillStyle = pl.team === 'T' ? `rgba(245, 158, 11, ${focused ? .3 : .18})` : `rgba(41, 151, 255, ${focused ? .32 : .2})`;
        ctx.fill();
      }
      ctx.beginPath();
      ctx.arc(px, py, 7, 0, Math.PI * 2);
      ctx.fillStyle = pl.team === 'T' ? '#f59e0b' : '#2997ff';
      ctx.fill();
      ctx.strokeStyle = pl.shot ? '#ffffff' : 'rgba(0,0,0,.6)';
      ctx.lineWidth = pl.shot ? 2.5 : 1.5;
      ctx.stroke();
      // Health ring; the focused player gets a brighter, wider one.
      ctx.beginPath();
      ctx.arc(px, py, focused ? 12 : 10, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * Math.max(0, Math.min(1, pl.hp / 100)));
      ctx.strokeStyle = focused ? '#ffffff' : 'rgba(255,255,255,.45)';
      ctx.lineWidth = focused ? 2 : 1;
      ctx.stroke();
      if (pl.has_bomb) {
        ctx.fillStyle = '#ef4444';
        ctx.fillRect(px + 7, py + 5, 5, 5);
      }

      const label = focused ? `${pl.name} · ${pl.hp}` : pl.name;
      ctx.font = `600 ${focused ? 11 : 10}px Inter, sans-serif`;
      ctx.textAlign = 'center';
      ctx.lineWidth = 3;
      ctx.strokeStyle = 'rgba(14, 17, 22, .9)';
      ctx.strokeText(label, px, py - 16);
      ctx.fillStyle = '#f5f5f7';
      ctx.fillText(label, px, py - 16);
    }
  }

  // Click the radar to focus the nearest player.
  $('radar').addEventListener('click', (e) => {
    const rep = state.currentReplay, proj = state.radarProj;
    if (!rep || !proj) return;
    const frame = (rep.replay.frames || [])[state.frameIdx];
    if (!frame) return;
    const r = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = null, bestD = 22;
    for (const pl of (frame.players || [])) {
      const d = Math.hypot(proj.toX(pl.x) - mx, proj.toY(pl.y) - my);
      if (d < bestD) { bestD = d; best = pl; }
    }
    if (best) setFocus(best.id);
  });

  // ---- WebGL2 3D Dust II View (Orbit + First-Person POV) ----
  const gl3d = {
    gl: null, prog: null, loc: {}, meshVao: null, meshVerts: 0, meshState: 'idle',
    cubeVao: null, lineVao: null, lineBuf: null,
    orbitYaw: -2.2, orbitPitch: 0.72, orbitDist: 1450,
    dragging: false, lastX: 0, lastY: 0,
  };

  function m4Persp(fovy, aspect, near, far) {
    const t = 1 / Math.tan(fovy / 2);
    const m = new Float32Array(16);
    m[0] = t / aspect; m[5] = t; m[10] = (far + near) / (near - far);
    m[11] = -1; m[14] = (2 * far * near) / (near - far);
    return m;
  }
  function m4LookAt(eye, tgt, up) {
    let fx = tgt[0] - eye[0], fy = tgt[1] - eye[1], fz = tgt[2] - eye[2];
    const fl = Math.hypot(fx, fy, fz) || 1; fx /= fl; fy /= fl; fz /= fl;
    let sx = fy * up[2] - fz * up[1], sy = fz * up[0] - fx * up[2], sz = fx * up[1] - fy * up[0];
    const sl = Math.hypot(sx, sy, sz) || 1; sx /= sl; sy /= sl; sz /= sl;
    const ux = sy * fz - sz * fy, uy = sz * fx - sx * fz, uz = sx * fy - sy * fx;
    const m = new Float32Array(16);
    m[0] = sx; m[1] = ux; m[2] = -fx;
    m[4] = sy; m[5] = uy; m[6] = -fy;
    m[8] = sz; m[9] = uz; m[10] = -fz;
    m[12] = -(sx * eye[0] + sy * eye[1] + sz * eye[2]);
    m[13] = -(ux * eye[0] + uy * eye[1] + uz * eye[2]);
    m[14] = fx * eye[0] + fy * eye[1] + fz * eye[2];
    m[15] = 1;
    return m;
  }
  function m4Mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      o[c * 4 + r] = s;
    }
    return o;
  }
  function m4Box(x, y, z, sx, sy, sz, yawRad) {
    const c = Math.cos(yawRad), s = Math.sin(yawRad);
    const m = new Float32Array(16);
    m[0] = sx * c; m[1] = sx * s; m[4] = -sy * s; m[5] = sy * c; m[10] = sz;
    m[12] = x; m[13] = y; m[14] = z; m[15] = 1;
    return m;
  }
  const M4_ID = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);

  function initGL() {
    if (gl3d.gl) return true;
    const canvas = $('map3d');
    const gl = canvas.getContext('webgl2', { antialias: true, alpha: false });
    if (!gl) return false;
    const vsSrc = `#version 300 es
      layout(location=0) in vec3 aPos;
      uniform mat4 uVP;
      uniform mat4 uModel;
      out vec3 vPos;
      void main() {
        vec4 w = uModel * vec4(aPos, 1.0);
        vPos = w.xyz;
        gl_Position = uVP * w;
      }`;
    const fsSrc = `#version 300 es
      precision highp float;
      in vec3 vPos;
      uniform int uMode;
      uniform vec4 uColor;
      uniform float uCutZ;
      out vec4 oColor;
      void main() {
        if (uMode == 0 && uCutZ < 9000.0 && vPos.z > uCutZ) discard;
        if (uMode == 2) { oColor = uColor; return; }
        vec3 n = normalize(cross(dFdx(vPos), dFdy(vPos)));
        vec3 lightDir = normalize(vec3(0.42, -0.35, 0.84));
        float diff = 0.55 + 0.45 * abs(dot(n, lightDir));
        if (uMode == 0) {
          float isFloor = smoothstep(0.55, 0.85, abs(n.z));
          vec3 wallCol = vec3(0.76, 0.69, 0.58);
          vec3 floorCol = vec3(0.46, 0.44, 0.41);
          vec3 base = mix(wallCol, floorCol, isFloor);
          float hTint = clamp((vPos.z + 200.0) / 520.0, 0.0, 1.0);
          base *= (0.78 + 0.28 * hTint);
          oColor = vec4(base * diff, 1.0);
        } else {
          oColor = vec4(uColor.rgb * (0.62 + 0.38 * diff), uColor.a);
        }
      }`;
    function compile(type, src) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      return sh;
    }
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(prog);
    gl3d.gl = gl; gl3d.prog = prog;
    gl3d.loc = {
      uVP: gl.getUniformLocation(prog, 'uVP'),
      uModel: gl.getUniformLocation(prog, 'uModel'),
      uMode: gl.getUniformLocation(prog, 'uMode'),
      uColor: gl.getUniformLocation(prog, 'uColor'),
      uCutZ: gl.getUniformLocation(prog, 'uCutZ'),
    };
    // Unit cube [x,y in -0.5..0.5, z in 0..1]
    const C = [
      -.5,-.5,0, .5,-.5,0, .5,.5,0,  -.5,-.5,0, .5,.5,0, -.5,.5,0,
      -.5,-.5,1, .5,.5,1, .5,-.5,1,  -.5,-.5,1, -.5,.5,1, .5,.5,1,
      -.5,-.5,0, .5,-.5,1, .5,-.5,0, -.5,-.5,0, -.5,-.5,1, .5,-.5,1,
      -.5,.5,0, .5,.5,0, .5,.5,1,    -.5,.5,0, .5,.5,1, -.5,.5,1,
      -.5,-.5,0, -.5,.5,1, -.5,.5,0, -.5,-.5,0, -.5,-.5,1, -.5,.5,1,
      .5,-.5,0, .5,.5,0, .5,.5,1,    .5,-.5,0, .5,.5,1, .5,-.5,1,
    ];
    gl3d.cubeVao = gl.createVertexArray();
    gl.bindVertexArray(gl3d.cubeVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(C), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    gl3d.lineVao = gl.createVertexArray();
    gl.bindVertexArray(gl3d.lineVao);
    gl3d.lineBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, gl3d.lineBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    return true;
  }

  async function ensureMesh3D() {
    if (gl3d.meshState !== 'idle') return;
    gl3d.meshState = 'loading';
    setStatus('Loading Dust II 3D geometry…', true);
    try {
      const resp = await fetch('/api/mesh');
      const buf = await resp.arrayBuffer();
      const verts = new Float32Array(buf);
      const gl = gl3d.gl;
      gl3d.meshVao = gl.createVertexArray();
      gl.bindVertexArray(gl3d.meshVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
      gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);
      gl3d.meshVerts = verts.length / 3;
      gl3d.meshState = 'ready';
      setStatus('3D Dust II ready', false);
      renderFrame();
    } catch (e) {
      gl3d.meshState = 'error';
      setStatus(`3D mesh error: ${e.message}`, false);
    }
  }

  function draw3D(frame, orderMap) {
    if (!initGL()) {
      gl3d.unsupported = true;
      $('map3d-hint').textContent = 'This browser has no WebGL2. Press 1 for the 2D radar';
      return;
    }
    if (gl3d.meshState === 'idle') ensureMesh3D();
    const canvas = $('map3d');
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const gl = gl3d.gl;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(0.06, 0.08, 0.11, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(gl3d.prog);

    const players = frame.players || [];
    const focused = players.find((p) => p.id === state.focusSlot) || players.find((p) => p.alive) || players[0];
    let eye, tgt, fovy, cutZ = 99999.0;

    if (state.viewMode === 'pov' && focused) {
      const eyeZ = focused.z + 64 - 18 * (focused.duck || 0);
      const yr = (focused.yaw || 0) * Math.PI / 180;
      const pr = -(focused.pitch || 0) * Math.PI / 180;
      const dx = Math.cos(pr) * Math.cos(yr);
      const dy = Math.cos(pr) * Math.sin(yr);
      const dz = Math.sin(pr);
      eye = [focused.x, focused.y, eyeZ];
      tgt = [focused.x + dx * 200, focused.y + dy * 200, eyeZ + dz * 200];
      fovy = 74 * Math.PI / 180;
    } else {
      const cx = focused ? focused.x : 0;
      const cy = focused ? focused.y : 1200;
      const cz = focused ? focused.z + 40 : 0;
      tgt = [cx, cy, cz];
      const cp = Math.cos(gl3d.orbitPitch);
      eye = [
        cx + gl3d.orbitDist * cp * Math.cos(gl3d.orbitYaw),
        cy + gl3d.orbitDist * cp * Math.sin(gl3d.orbitYaw),
        cz + gl3d.orbitDist * Math.sin(gl3d.orbitPitch),
      ];
      fovy = 52 * Math.PI / 180;
      cutZ = cz + 210;
    }

    const vp = m4Mul(m4Persp(fovy, w / h, 6, 12000), m4LookAt(eye, tgt, [0, 0, 1]));
    gl.uniformMatrix4fv(gl3d.loc.uVP, false, vp);
    gl.uniform1f(gl3d.loc.uCutZ, cutZ);

    // 1. Dust II map geometry
    if (gl3d.meshState === 'ready' && gl3d.meshVao) {
      gl.uniformMatrix4fv(gl3d.loc.uModel, false, M4_ID);
      gl.uniform1i(gl3d.loc.uMode, 0);
      gl.bindVertexArray(gl3d.meshVao);
      gl.drawArrays(gl.TRIANGLES, 0, gl3d.meshVerts);
    }

    // 2. Players & view rays
    gl.uniform1f(gl3d.loc.uCutZ, 99999.0);
    const lines = [];
    const callouts = (state.meta && state.meta.callouts) || [];
    const calloutByName = {};
    for (const c of callouts) calloutByName[c.name] = c;

    for (const pl of players) {
      if (!pl.alive) continue;
      if (state.viewMode === 'pov' && focused && pl.id === focused.id) continue;
      const col = pl.team === 'T' ? [0.96, 0.62, 0.04, 1.0] : [0.16, 0.59, 1.0, 1.0];
      const hPl = 72 - 18 * (pl.duck || 0);
      const yr = (pl.yaw || 0) * Math.PI / 180;
      gl.uniform1i(gl3d.loc.uMode, 1);
      gl.uniform4f(gl3d.loc.uColor, pl.shot ? 1.0 : col[0], pl.shot ? 1.0 : col[1], pl.shot ? 1.0 : col[2], 1.0);
      gl.uniformMatrix4fv(gl3d.loc.uModel, false, m4Box(pl.x, pl.y, pl.z, 30, 30, hPl, yr));
      gl.bindVertexArray(gl3d.cubeVao);
      gl.drawArrays(gl.TRIANGLES, 0, 36);

      // View ray
      const pr = -(pl.pitch || 0) * Math.PI / 180;
      const ez = pl.z + hPl - 8;
      const len = pl.shot ? 420 : 120;
      lines.push(pl.x, pl.y, ez, pl.x + Math.cos(pr) * Math.cos(yr) * len, pl.y + Math.cos(pr) * Math.sin(yr) * len, ez + Math.sin(pr) * len);

      // Tactical order line in 3D Orbit
      if (state.viewMode === 'orbit' && state.overlays.orders) {
        const dec = orderMap.get(pl.id);
        const co = dec && dec.order && dec.order.callout ? calloutByName[dec.order.callout] : null;
        if (co) {
          lines.push(pl.x, pl.y, pl.z + 24, co.anchor[0], co.anchor[1], co.anchor[2] + 24);
        }
      }
    }

    // 3. Bomb cube
    const b = frame.bomb || {};
    if (b.x != null && b.y != null && b.z != null) {
      gl.uniform1i(gl3d.loc.uMode, 1);
      gl.uniform4f(gl3d.loc.uColor, b.planted ? 0.94 : 0.96, b.planted ? 0.22 : 0.65, 0.18, 1.0);
      gl.uniformMatrix4fv(gl3d.loc.uModel, false, m4Box(b.x, b.y, b.z, 18, 18, 14, 0));
      gl.bindVertexArray(gl3d.cubeVao);
      gl.drawArrays(gl.TRIANGLES, 0, 36);
    }

    // 4. Lines (view rays + order vectors)
    if (lines.length) {
      gl.uniformMatrix4fv(gl3d.loc.uModel, false, M4_ID);
      gl.uniform1i(gl3d.loc.uMode, 2);
      gl.uniform4f(gl3d.loc.uColor, 1.0, 1.0, 1.0, 0.85);
      gl.bindVertexArray(gl3d.lineVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, gl3d.lineBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lines), gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.LINES, 0, lines.length / 3);
    }
    gl.bindVertexArray(null);
  }

  // 3D Orbit pointer controls
  const map3dEl = $('map3d');
  map3dEl.addEventListener('pointerdown', (e) => {
    if (state.viewMode !== 'orbit') return;
    gl3d.dragging = true; gl3d.lastX = e.clientX; gl3d.lastY = e.clientY;
    map3dEl.setPointerCapture(e.pointerId);
  });
  map3dEl.addEventListener('pointermove', (e) => {
    if (!gl3d.dragging) return;
    const dx = e.clientX - gl3d.lastX, dy = e.clientY - gl3d.lastY;
    gl3d.lastX = e.clientX; gl3d.lastY = e.clientY;
    gl3d.orbitYaw -= dx * 0.008;
    gl3d.orbitPitch = Math.max(0.08, Math.min(1.48, gl3d.orbitPitch + dy * 0.007));
    renderFrame();
  });
  const endDrag = () => { gl3d.dragging = false; };
  map3dEl.addEventListener('pointerup', endDrag);
  map3dEl.addEventListener('pointercancel', endDrag);
  map3dEl.addEventListener('wheel', (e) => {
    if (state.viewMode !== 'orbit') return;
    e.preventDefault();
    gl3d.orbitDist = Math.max(220, Math.min(4200, gl3d.orbitDist * (1 + e.deltaY * 0.0012)));
    renderFrame();
  }, { passive: false });

  function setView(mode) {
    state.viewMode = mode;
    setViewSeg((x) => x.dataset.view === mode);
    const is2d = mode === '2d';
    $('radar').classList.toggle('hidden', !is2d);
    $('map3d').classList.toggle('hidden', is2d);
    $('map3d').classList.toggle('pov', mode === 'pov');
    $('pov-xhair').classList.toggle('hidden', mode !== 'pov');
    renderFrame();
  }
  const setViewSeg = bindSeg('view-mode-seg', (b) => setView(b.dataset.view));

  $('sel-focus-player').addEventListener('change', (e) => setFocus(Number(e.target.value)));

  function loop(ts) {
    if (state.playing && state.currentReplay) {
      const frames = state.currentReplay.replay.frames || [];
      const stepMs = (1000 / 16) / state.speed;
      if (ts - state.lastTickMs >= stepMs) {
        state.lastTickMs = ts;
        if (state.frameIdx < frames.length - 1) {
          seek(state.frameIdx + 1);
        } else {
          setPlaying(false);
        }
      }
    }
    requestAnimationFrame(loop);
  }

  // Controls
  $('btn-play').addEventListener('click', togglePlay);
  $('frame-slider').addEventListener('input', (e) => seek(Number(e.target.value)));
  $('sel-replay').addEventListener('change', (e) => loadReplay(e.target.value));

  bindSeg('speed-seg', (b) => { state.speed = Number(b.dataset.speed); });
  bindSeg('side-filter', (b) => { state.sideFilter = b.dataset.side; renderBenchmarks(); });
  bindSeg('feed-tabs', (b) => {
    state.feedTab = b.dataset.tab;
    renderFeed();
    renderFrame();
  });
  bindSeg('overlay-toggle', (b) => {
    state.overlays[b.dataset.ov] = b.classList.contains('active');
    renderFrame();
  }, true);

  // Keyboard shortcuts for the inspector. Typing in a field or pressing a focused button keeps its native meaning.
  document.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const t = e.target;
    const tag = t && t.tagName;
    const isRange = tag === 'INPUT' && t.type === 'range';
    if ((tag === 'INPUT' && !isRange) || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if (e.key === ' ' || e.code === 'Space') {
      if (tag === 'BUTTON' || tag === 'A') return;
      if (!state.currentReplay) return;
      e.preventDefault();
      togglePlay();
      return;
    }
    if (e.key === '1') { setView('2d'); return; }
    if (e.key === '2') { setView('orbit'); return; }
    if (e.key === '3') { setView('pov'); return; }
    if (!state.currentReplay) return;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      if (isRange) return; // the slider already steps natively
      e.preventDefault();
      setPlaying(false);
      seek(state.frameIdx + (e.key === 'ArrowLeft' ? -1 : 1) * (e.shiftKey ? 16 : 1));
    } else if (e.key === '[') {
      cycleFocus(-1);
    } else if (e.key === ']') {
      cycleFocus(1);
    }
  });

  window.addEventListener('resize', () => renderFrame());
  init().catch((e) => setStatus(`Init failed: ${e.message}`, false, true));
})();
</script>
</body>
</html>
"""
