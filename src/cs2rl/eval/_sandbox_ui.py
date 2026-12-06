"""Self-contained HTML/CSS/JS frontend for the Stage 1.5 Interactive Replay & Telemetry Inspector.

Frontend state is organized around pluggable `OverlayRenderers` and `RolloutControllers`
registries on `window.CS2Sandbox`. The Stage 2b policy overlay and the dreamed-rollout
branch playback ("Branch Here") both attach through them.
"""

from __future__ import annotations

from cs2rl.eval._sandbox_map3d import MAP3D_JS

_MAP3D_MARKER = "<!--__MAP3D_SCRIPT__-->"


def render_sandbox_html() -> str:
    """Return the complete single-page web UI HTML string."""
    return _SANDBOX_HTML.replace(_MAP3D_MARKER, f"<script>{MAP3D_JS}</script>")


_SANDBOX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>CS2RL Sandbox — Stage 1.5 Replay & Telemetry Inspector</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<!-- Non-blocking: offline or firewalled clients render immediately with fallback fonts. -->
<link rel="stylesheet" media="print" onload="this.media='all'" href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&family=Saira+Condensed:wght@500;600;700;800&family=Saira+Semi+Condensed:wght@400;500;600;700&family=Saira+Stencil+One&display=swap" />
<style>
  /* CS2's UI face is Valve's proprietary Stratum2: used when installed locally, else the
     open Saira family (closest squared-condensed match) carries the same HUD feel. */
  :root {
    --bg: #050608;
    --panel: #0a0c0f;
    --panel-alt: #0e1115;
    --inset: #07090b;
    --line: #1a1f26;
    --line-strong: #2a313b;
    --tick: #56606d;
    --text: #ece9e2;
    --muted: #9ba3ae;
    --dim: #6b7380;
    --ct: #5e9bea;
    --ct-bg: rgba(94, 155, 234, 0.12);
    --t: #e8a93c;
    --t-bg: rgba(232, 169, 60, 0.12);
    --pos: #4fd17a;
    --neg: #ff4d4d;
    --warn: #ffc23d;
    --cyan: #4fd6e0;
    --hurt: #ff8a3d;
    --dream: #b98cff;
    --dream-bg: rgba(185, 140, 255, 0.12);
    --xhair: #39ff14;
    --font-display: "Stratum2", "Saira Condensed", "Barlow Condensed", "Arial Narrow", sans-serif;
    --font-sans: "Stratum2", "Saira Semi Condensed", "Saira", system-ui, sans-serif;
    --font-stencil: "Saira Stencil One", "Stratum2", "Saira Condensed", sans-serif;
    --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
    --ease: cubic-bezier(0.2, 0.7, 0.2, 1);
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--font-sans);
    font-size: 13px;
    line-height: 1.4;
    overflow-x: hidden;
    -webkit-font-smoothing: antialiased;
  }
  /* Dot-grid field with faint CT (left) / T (right) glow behind everything. */
  body::before,
  body::after {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
  }
  body::before {
    background-image: radial-gradient(rgba(255, 255, 255, 0.07) 1px, transparent 1.3px);
    background-size: 22px 22px;
    -webkit-mask-image: radial-gradient(ellipse 85% 70% at 50% 20%, #000 25%, transparent 80%);
    mask-image: radial-gradient(ellipse 85% 70% at 50% 20%, #000 25%, transparent 80%);
  }
  body::after {
    background:
      radial-gradient(900px 520px at -5% -10%, rgba(94, 155, 234, 0.09), transparent 60%),
      radial-gradient(900px 520px at 105% -10%, rgba(232, 169, 60, 0.07), transparent 60%);
  }
  ::selection { background: var(--t); color: #000; }
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--line-strong); }

  button, select {
    font-family: var(--font-display);
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text);
    background: var(--panel-alt);
    border: 1px solid var(--line-strong);
    border-radius: 0;
    padding: 6px 12px;
    cursor: pointer;
    outline: none;
    transition: border-color 0.15s var(--ease), background 0.15s var(--ease), color 0.15s var(--ease);
  }
  select {
    -webkit-appearance: none;
    appearance: none;
    font-family: var(--font-mono);
    font-weight: 500;
    font-size: 11.5px;
    letter-spacing: 0.02em;
    text-transform: none;
    padding-right: 26px;
    max-width: 340px;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='8' height='5'%3E%3Cpath d='M0 0l4 5 4-5z' fill='%237c838d'/%3E%3C/svg%3E");
    background-repeat: no-repeat;
    background-position: right 9px center;
  }
  select option { background: var(--panel); color: var(--text); }
  button:hover, select:hover { border-color: var(--muted); }
  button:focus-visible, select:focus-visible { outline: 1px solid var(--text); outline-offset: 2px; }
  button.primary {
    background: var(--text);
    border-color: var(--text);
    color: var(--bg);
  }
  button.primary:hover { background: #fff; border-color: #fff; }
  button.active { border-color: var(--text); color: #fff; }
  button:disabled { opacity: 0.4; cursor: not-allowed; }

  .app {
    position: relative;
    z-index: 1;
    display: flex;
    flex-direction: column;
    min-height: 100vh;
    padding: 0 16px 18px;
    gap: 12px;
    max-width: 1720px;
    margin: 0 auto;
  }

  /* Top control bar */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 20;
    display: flex;
    flex-wrap: wrap;
    align-items: stretch;
    margin: 0 -16px;
    background: rgba(5, 6, 8, 0.82);
    -webkit-backdrop-filter: blur(10px);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--line);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 10px 20px 10px 18px;
    border-right: 1px solid var(--line);
  }
  .brand-mark { width: 26px; height: 26px; color: var(--t); flex-shrink: 0; }
  .brand-word {
    font-family: var(--font-stencil);
    font-size: 24px;
    line-height: 1;
    letter-spacing: 0.03em;
  }
  .brand-word em { font-style: normal; color: var(--t); }
  .picker-group {
    display: flex;
    align-items: stretch;
    flex-wrap: wrap;
  }
  .field {
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 2px;
    padding: 6px 14px;
    border-right: 1px solid var(--line);
  }
  .field label {
    font-family: var(--font-mono);
    font-size: 9px;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--muted);
  }
  .field select {
    border-color: transparent;
    background-color: transparent;
    padding: 1px 20px 1px 0;
    background-position: right 3px center;
  }
  .field select:hover { border-color: transparent; color: #fff; }
  .topbar-right {
    margin-left: auto;
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 0 16px;
  }
  .status-wrap { display: inline-flex; align-items: center; gap: 8px; }
  /* Status light: amber pulsing while loading, green when the critic is live,
     grey for replay-only (no critic), red on errors. */
  .live-dot {
    width: 7px;
    height: 7px;
    background: var(--warn);
    box-shadow: 0 0 8px var(--warn);
    animation: blink 1s infinite;
  }
  .live-dot[data-state="ok"] { background: var(--pos); box-shadow: 0 0 8px var(--pos); animation: none; }
  .live-dot[data-state="idle"] { background: var(--dim); box-shadow: none; animation: none; }
  .live-dot[data-state="error"] { background: var(--neg); box-shadow: 0 0 8px var(--neg); animation: none; }
  @keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }
  .status-text {
    color: var(--muted);
    font-family: var(--font-mono);
    font-size: 12px;
    letter-spacing: 0.02em;
  }

  .badge {
    font-family: var(--font-mono);
    font-size: 10.5px;
    font-weight: 500;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 2px 7px;
    border: 1px solid var(--line-strong);
    color: var(--muted);
    white-space: nowrap;
  }
  .badge.ct { background: var(--ct-bg); border-color: rgba(94, 155, 234, 0.5); color: var(--ct); }
  .badge.t { background: var(--t-bg); border-color: rgba(232, 169, 60, 0.5); color: var(--t); }
  .badge.ok { background: rgba(79, 209, 122, 0.1); border-color: rgba(79, 209, 122, 0.45); color: var(--pos); }
  .badge.warn { background: rgba(255, 194, 61, 0.1); border-color: rgba(255, 194, 61, 0.45); color: var(--warn); }

  /* Branch Here: controller + horizon pickers beside the button. */
  .branch-ctl {
    display: inline-flex;
    align-items: stretch;
    border: 1px solid var(--line-strong);
  }
  .branch-ctl select {
    border: 0;
    border-right: 1px solid var(--line);
    background-color: transparent;
    padding: 5px 22px 5px 8px;
    background-position: right 7px center;
  }
  .branch-ctl select:last-child { border-right: 0; }
  .branch-ctl select:disabled { opacity: 0.4; }
  #branchBtn { white-space: nowrap; }
  #branchBtn.primary { background: var(--dream); border-color: var(--dream); color: #0b0614; }
  #branchBtn.primary:hover { background: #d0b4ff; border-color: #d0b4ff; }
  #branchBtn.busy { opacity: 1; color: var(--dream); border-color: var(--dream); animation: blink 1.2s infinite; }

  /* Main content grid */
  .main-grid {
    display: grid;
    grid-template-columns: minmax(420px, 1.05fr) minmax(380px, 0.95fr);
    gap: 12px;
    align-items: stretch;
  }
  @media (max-width: 1060px) {
    .main-grid { grid-template-columns: 1fr; }
  }

  .card {
    position: relative;
    background: linear-gradient(180deg, rgba(14, 17, 21, 0.94), rgba(8, 10, 12, 0.94));
    border: 1px solid var(--line);
    display: flex;
    flex-direction: column;
  }
  /* Registration brackets on opposite corners. */
  .card::before,
  .card::after {
    content: "";
    position: absolute;
    width: 10px;
    height: 10px;
    border: 0 solid var(--tick);
    pointer-events: none;
  }
  .card::before { top: -1px; left: -1px; border-top-width: 1px; border-left-width: 1px; }
  .card::after { bottom: -1px; right: -1px; border-bottom-width: 1px; border-right-width: 1px; }
  .toggle-chip {
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.08em;
    padding: 3px 8px;
    border: 1px solid var(--line);
    background: transparent;
    color: var(--dim);
  }
  .toggle-chip::before {
    content: "";
    display: inline-block;
    width: 5px;
    height: 5px;
    margin-right: 6px;
    vertical-align: 1px;
    background: var(--line-strong);
    transition: background 0.15s var(--ease), box-shadow 0.15s var(--ease);
  }
  .toggle-chip.on {
    color: var(--text);
    border-color: var(--line-strong);
    background: rgba(255, 255, 255, 0.03);
  }
  .toggle-chip.on::before { background: var(--xhair); box-shadow: 0 0 6px rgba(57, 255, 20, 0.6); }

  /* Radar panel */
  .radar-wrap {
    position: relative;
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    flex: 1;
  }
  /* CS2-style top HUD: team blocks flank the round clock. */
  .score-banner {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: stretch;
    background: var(--inset);
    border: 1px solid var(--line);
  }
  .score-side {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 6px 14px;
  }
  .score-side.left {
    background: linear-gradient(90deg, rgba(94, 155, 234, 0.18), transparent 85%);
    box-shadow: inset 3px 0 0 var(--ct);
  }
  .score-side.right {
    justify-content: flex-end;
    background: linear-gradient(270deg, rgba(232, 169, 60, 0.18), transparent 85%);
    box-shadow: inset -3px 0 0 var(--t);
  }
  .team-tag {
    font-family: var(--font-display);
    font-weight: 800;
    font-size: 13px;
    letter-spacing: 0.16em;
  }
  .team-tag.ct { color: var(--ct); }
  .team-tag.t { color: var(--t); }
  .score-num {
    font-family: var(--font-display);
    font-size: 32px;
    font-weight: 800;
    line-height: 1;
    font-variant-numeric: tabular-nums;
  }
  .score-num.ct { color: var(--ct); }
  .score-num.t { color: var(--t); }
  .pips { display: flex; gap: 3px; }
  .pip { width: 6px; height: 16px; background: #262c35; transform: skewX(-14deg); }
  .pip.ct.alive { background: var(--ct); box-shadow: 0 0 6px rgba(94, 155, 234, 0.5); }
  .pip.t.alive { background: var(--t); box-shadow: 0 0 6px rgba(232, 169, 60, 0.5); }
  .clock-box {
    position: relative;
    text-align: center;
    min-width: 160px;
    padding: 6px 20px;
    background: #0d1014;
    border-left: 1px solid var(--line);
    border-right: 1px solid var(--line);
    cursor: pointer;
    user-select: none;
    transition: background 0.15s var(--ease);
  }
  .clock-box:hover { background: #151a21; }
  /* Count direction marker; click the clock to flip it. */
  .clock-mode { position: absolute; top: 5px; right: 7px; font-size: 9px; color: var(--dim); }
  .clock-box:hover .clock-mode { color: var(--text); }
  .clock-time {
    display: flex;
    align-items: center;
    justify-content: center;
    height: 30px;
    font-family: var(--font-display);
    font-size: 28px;
    font-weight: 700;
    line-height: 1;
    letter-spacing: 0.04em;
    font-variant-numeric: tabular-nums;
  }
  .clock-sub {
    font-family: var(--font-mono);
    font-size: 9.5px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted);
    margin-top: 4px;
  }
  /* Round clock states (data-bomb on .clock-box). The timer keeps its slot; the bomb shows as
     an icon on the line below, blinking through the last 10 s (faster in the last 5 s). */
  .clock-box.low #roundClock,
  .clock-box[data-bomb="planted"] #roundClock,
  .clock-box[data-bomb="critical"] #roundClock,
  .clock-box[data-bomb="exploded"] #roundClock { color: var(--neg); }
  .clock-box[data-bomb="defused"] #roundClock { color: var(--cyan); }
  .clock-sub { display: flex; align-items: center; justify-content: center; gap: 6px; min-height: 16px; }
  .c4-icon, .boom-icon { display: none; height: 15px; width: auto; flex-shrink: 0; }
  .clock-sub.planted .c4-icon,
  .clock-sub.critical .c4-icon { display: block; color: var(--neg); }
  .clock-sub.defused .c4-icon { display: block; color: var(--cyan); }
  .clock-sub.critical .c4-icon {
    filter: drop-shadow(0 0 4px var(--neg));
    animation: c4-blink var(--c4-blink, 0.6s) steps(1, end) infinite;
  }
  @keyframes c4-blink { 0% { opacity: 1; } 50% { opacity: 0.12; } }
  .clock-box[data-bomb="exploded"] { animation: boom-flash 0.8s ease-out; }
  .clock-sub.exploded .boom-icon {
    display: block;
    height: 18px;
    color: var(--warn);
    animation: boom-pop 0.6s var(--ease) both, boom-glow 1.4s ease-in-out 0.6s infinite;
  }
  @keyframes boom-pop {
    0% { transform: scale(0.3) rotate(-25deg); opacity: 0; }
    60% { transform: scale(1.4); opacity: 1; }
    100% { transform: scale(1); }
  }
  @keyframes boom-glow {
    0%, 100% { filter: drop-shadow(0 0 2px var(--warn)); }
    50% { filter: drop-shadow(0 0 7px var(--neg)); }
  }
  @keyframes boom-flash { 0% { background: rgba(255, 194, 61, 0.45); } 100% { background: #0d1014; } }
  .clock-sub.planted, .clock-sub.critical { color: var(--neg); font-weight: 700; }
  .clock-sub.defused { color: var(--cyan); font-weight: 700; }
  .clock-sub.exploded { color: var(--warn); font-weight: 700; }

  .radar-canvas-box {
    position: relative;
    width: 100%;
    aspect-ratio: 1 / 1;
    max-height: 560px;
    background: var(--inset);
    border: 1px solid var(--line);
    overflow: hidden;
    margin: 0 auto;
  }
  /* Vignette + faint scanlines, then corner reticle brackets, above the canvases. */
  .radar-canvas-box::after {
    content: "";
    position: absolute;
    inset: 0;
    pointer-events: none;
    z-index: 2;
    background:
      radial-gradient(ellipse at center, transparent 58%, rgba(0, 0, 0, 0.5)),
      repeating-linear-gradient(0deg, rgba(255, 255, 255, 0.018) 0 1px, transparent 1px 3px);
  }
  .radar-canvas-box::before {
    content: "";
    position: absolute;
    inset: 10px;
    pointer-events: none;
    z-index: 3;
    opacity: 0.7;
    background:
      linear-gradient(var(--tick), var(--tick)) left top / 16px 1px no-repeat,
      linear-gradient(var(--tick), var(--tick)) left top / 1px 16px no-repeat,
      linear-gradient(var(--tick), var(--tick)) right top / 16px 1px no-repeat,
      linear-gradient(var(--tick), var(--tick)) right top / 1px 16px no-repeat,
      linear-gradient(var(--tick), var(--tick)) left bottom / 16px 1px no-repeat,
      linear-gradient(var(--tick), var(--tick)) left bottom / 1px 16px no-repeat,
      linear-gradient(var(--tick), var(--tick)) right bottom / 16px 1px no-repeat,
      linear-gradient(var(--tick), var(--tick)) right bottom / 1px 16px no-repeat;
  }
  #radarCanvas {
    width: 100%;
    height: 100%;
    display: block;
    cursor: crosshair;
  }
  .radar-canvas-box.zoomed #radarCanvas { cursor: grab; }
  #radarCanvas.panning { cursor: grabbing; }
  /* 2D zoom controls, bottom-left (the killfeed owns the top-right). */
  .zoom-ctl {
    position: absolute;
    left: 12px;
    bottom: 12px;
    z-index: 5;
    display: flex;
    border: 1px solid var(--line-strong);
    background: rgba(5, 6, 8, 0.78);
    -webkit-backdrop-filter: blur(4px);
    backdrop-filter: blur(4px);
  }
  .zoom-ctl button {
    font-family: var(--font-mono);
    font-size: 12px;
    font-weight: 500;
    letter-spacing: 0;
    text-transform: none;
    padding: 3px 9px;
    border: 0;
    border-right: 1px solid var(--line);
    background: transparent;
    color: var(--text);
  }
  .zoom-ctl button:last-child { border-right: 0; }
  .zoom-ctl button:hover { background: rgba(255, 255, 255, 0.07); }
  .zoom-ctl #zoomLevel { min-width: 52px; color: var(--muted); }
  .zoom-ctl #zoomFollow.on { background: var(--text); color: var(--bg); }
  #map3dCanvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: none;
    cursor: grab;
    touch-action: none;
  }
  #map3dLabels {
    position: absolute;
    inset: 0;
    z-index: 4;
    display: none;
    pointer-events: none;
    overflow: hidden;
  }
  .map3d-label {
    position: absolute;
    transform: translate(-50%, -100%);
    font-family: var(--font-mono);
    font-size: 10px;
    font-weight: 700;
    padding: 0 5px;
    background: rgba(5, 6, 8, 0.78);
    border-left: 2px solid currentColor;
    white-space: nowrap;
  }
  .map3d-label.ct { color: var(--ct); }
  .map3d-label.t { color: var(--t); }
  .map3d-label.focus { color: #fff; outline: 1px solid rgba(255, 255, 255, 0.55); }
  #povCrosshair {
    position: absolute;
    inset: 0;
    z-index: 4;
    display: none;
    pointer-events: none;
    align-items: center;
    justify-content: center;
  }
  #povCrosshair .xhair-normal {
    position: relative;
    width: 22px;
    height: 22px;
  }
  #povCrosshair .xhair-normal { transition: transform 0.06s ease-out; }
  #povCrosshair .xhair-arm {
    position: absolute;
    background: var(--xhair);
    box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.85);
  }
  /* Recoil kick on the POV crosshair while the focused player is firing. */
  #povCrosshair.firing .xhair-normal { transform: scale(1.6); }
  #povCrosshair.firing .xhair-arm { background: #fff; box-shadow: 0 0 6px var(--warn), 0 0 0 1px rgba(0, 0, 0, 0.85); }
  #povCrosshair .xhair-arm.top    { left: 10px; top: 0; width: 2px; height: 7px; }
  #povCrosshair .xhair-arm.bottom { left: 10px; bottom: 0; width: 2px; height: 7px; }
  #povCrosshair .xhair-arm.left   { top: 10px; left: 0; width: 7px; height: 2px; }
  #povCrosshair .xhair-arm.right  { top: 10px; right: 0; width: 7px; height: 2px; }
  #povCrosshair .xhair-scope {
    display: none;
    position: absolute;
    inset: 0;
    background: radial-gradient(circle, transparent 42%, rgba(0, 0, 0, 0.82) 52%);
  }
  #povCrosshair .xhair-scope::before,
  #povCrosshair .xhair-scope::after {
    content: "";
    position: absolute;
    background: rgba(0, 0, 0, 0.85);
  }
  #povCrosshair .xhair-scope::before { left: 0; right: 0; top: 50%; height: 1px; }
  #povCrosshair .xhair-scope::after  { top: 0; bottom: 0; left: 50%; width: 1px; }
  #povCrosshair.scoped .xhair-normal { display: none; }
  #povCrosshair.scoped .xhair-scope  { display: block; }
  /* Where the Stage 2b bot would aim next, relative to the human crosshair. */
  #povBotXhair {
    display: none;
    position: absolute;
    left: 50%;
    top: 50%;
    width: 14px;
    height: 14px;
    margin: -7px 0 0 -7px;
    border: 1.5px dashed var(--cyan);
    border-radius: 50%;
    box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.6);
  }
  .view-bar {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .view-bar .group { display: inline-flex; gap: 4px; align-items: center; }
  .view-status {
    margin-left: auto;
    font-family: var(--font-mono);
    font-size: 10px;
    color: var(--muted);
  }

  /* Telemetry HUD panel */
  .hud-body {
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    flex: 1;
  }
  /* Team header rows inside the single roster table, so CT and T columns stay aligned. */
  .roster-table .team-head th {
    padding: 2px 8px 4px;
    border-bottom: 0;
    font-family: var(--font-display);
    font-size: 15px;
    font-weight: 800;
    letter-spacing: 0.14em;
  }
  .roster-table .team-head.t th { padding-top: 12px; }
  .roster-table .team-head .alive { font-family: var(--font-mono); font-size: 12px; font-weight: 500; letter-spacing: 0.12em; }
  .roster-table .team-head.ct th { color: var(--ct); }
  .roster-table .team-head.t th { color: var(--t); }

  .roster-table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--font-mono);
    font-size: 13px;
  }
  .roster-table th {
    text-align: left;
    color: var(--muted);
    font-weight: 500;
    font-size: 10.5px;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    padding: 5px 8px;
    border-bottom: 1px solid var(--line);
  }
  .roster-table td {
    padding: 6px 8px;
    border-bottom: 1px solid rgba(26, 31, 38, 0.8);
    white-space: nowrap;
  }
  .roster-table td:nth-child(4) {
    font-family: var(--font-display);
    font-size: 14px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }
  .roster-table .num { text-align: right; font-variant-numeric: tabular-nums; }
  .roster-table .sub { color: var(--dim); }
  .flag {
    display: inline-block;
    margin-right: 3px;
    padding: 0 4px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.06em;
    border: 1px solid var(--line-strong);
    color: var(--text);
  }
  .flag.c4 { color: var(--warn); border-color: rgba(255, 194, 61, 0.55); }
  .flag.kit { color: var(--cyan); border-color: rgba(79, 214, 224, 0.55); }
  .flag.flash { background: var(--text); color: var(--bg); border-color: var(--text); }
  #ctRosterBody .roster-row td:first-child { box-shadow: inset 2px 0 0 var(--ct); }
  #tRosterBody .roster-row td:first-child { box-shadow: inset 2px 0 0 var(--t); }
  .roster-row {
    cursor: pointer;
    transition: background 0.1s;
  }
  .roster-row:hover { background: rgba(255, 255, 255, 0.035); }
  .roster-row.selected {
    background: rgba(255, 255, 255, 0.07);
    outline: 1px solid var(--text);
    outline-offset: -1px;
  }
  .roster-row.dead { opacity: 0.36; }
  .roster-row.dead td:first-child strong { text-decoration: line-through; }

  .hp-bar-wrap {
    width: 76px;
    height: 16px;
    background: #14181e;
    overflow: hidden;
    position: relative;
    display: inline-block;
    vertical-align: middle;
  }
  .hp-bar-fill {
    display: block;
    height: 100%;
    transition: width 0.08s linear;
  }
  .hp-bar-text {
    position: absolute;
    inset: 0;
    padding-left: 5px;
    font-family: var(--font-display);
    font-size: 13px;
    line-height: 16px;
    font-weight: 700;
    color: #fff;
    text-shadow: 0 1px 2px #000;
  }

  .adv-pill {
    display: inline-block;
    padding: 1px 6px;
    font-size: 12px;
    min-width: 66px;
    text-align: right;
    border-left: 2px solid transparent;
  }
  .adv-pill.pos { background: rgba(79, 209, 122, 0.12); border-left-color: var(--pos); color: var(--pos); }
  .adv-pill.neg { background: rgba(255, 77, 77, 0.12); border-left-color: var(--neg); color: var(--neg); }
  .adv-pill.neu { background: rgba(124, 131, 141, 0.1); border-left-color: var(--dim); color: var(--muted); }

  /* Focused player card */
  .focus-box {
    background: var(--inset);
    border: 1px solid var(--line);
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .focus-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 4px 10px;
  }
  #focusTitle {
    font-family: var(--font-display);
    font-size: 19px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }
  .focus-metrics {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 1px;
    background: var(--line);
    border: 1px solid var(--line);
  }
  .metric-tile {
    background: var(--panel);
    padding: 7px 10px;
  }
  .metric-tile .k {
    font-family: var(--font-mono);
    font-size: 10.5px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted);
  }
  .metric-tile .v {
    font-family: var(--font-display);
    font-size: 24px;
    font-weight: 700;
    line-height: 1.1;
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
  }
  /* Button state rendered as keycaps. */
  .btn-flags {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    font-family: var(--font-mono);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }
  .btn-flag {
    padding: 3px 6px;
    border: 1px solid var(--line-strong);
    border-bottom-width: 2px;
    color: var(--dim);
    background: var(--panel);
  }
  .btn-flag.on {
    background: var(--text);
    border-color: var(--text);
    border-bottom-color: #9a978f;
    color: var(--bg);
    font-weight: 700;
  }
  .spike-row {
    display: flex;
    flex-wrap: nowrap;
    gap: 4px;
    align-items: center;
    min-width: 0;
    overflow: hidden;
  }
  .spike-btn {
    white-space: nowrap;
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0;
    text-transform: none;
    padding: 1px 6px;
    background: transparent;
  }
  .spike-btn.pos { border-color: rgba(79, 209, 122, 0.4); color: var(--pos); }
  .spike-btn.neg { border-color: rgba(255, 77, 77, 0.4); color: var(--neg); }
  .spike-btn.pos:hover { background: rgba(79, 209, 122, 0.1); }
  .spike-btn.neg:hover { background: rgba(255, 77, 77, 0.1); }

  /* Killfeed overlay: only the last few seconds of events, top-right of the radar like CS2. */
  .killfeed {
    position: absolute;
    top: 14px;
    right: 14px;
    z-index: 5;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 3px;
    max-width: 64%;
    pointer-events: none;
  }
  .event-item {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 2px 3px 2px 8px;
    background: rgba(5, 6, 8, 0.72);
    white-space: nowrap;
    cursor: pointer;
    pointer-events: auto;
  }
  .event-item:hover { background: rgba(22, 26, 32, 0.92); }
  .ev-time { font-family: var(--font-mono); font-size: 12px; color: var(--muted); }
  .kf {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 1px 8px;
    background: rgba(0, 0, 0, 0.55);
    border: 1px solid transparent;
    font-family: var(--font-display);
    font-size: 14.5px;
    font-weight: 600;
    letter-spacing: 0.04em;
  }
  .event-item.kill .kf { border-color: rgba(255, 77, 77, 0.6); }
  .event-item.plant .kf, .event-item.explode .kf { border-color: rgba(255, 194, 61, 0.45); }
  .event-item.defuse .kf { border-color: rgba(79, 214, 224, 0.45); }
  .kf-id.ct { color: var(--ct); }
  .kf-id.t { color: var(--t); }
  .kf-wpn { color: var(--muted); font-size: 12.5px; text-transform: uppercase; letter-spacing: 0.08em; }
  .kf-hs {
    font-family: var(--font-mono);
    font-size: 10px;
    font-weight: 700;
    color: var(--neg);
    border: 1px solid rgba(255, 77, 77, 0.6);
    padding: 0 3px;
  }
  .kf-dmg { color: var(--hurt); font-family: var(--font-mono); font-size: 12px; }
  .kf-note { color: var(--text); text-transform: uppercase; letter-spacing: 0.08em; font-size: 13px; }
  .kf-swing { font-family: var(--font-mono); font-size: 11px; font-weight: 700; padding: 0 4px; }
  .kf-swing.ct { color: var(--ct); background: rgba(94, 155, 234, 0.14); }
  .kf-swing.t { color: var(--t); background: rgba(232, 169, 60, 0.14); }

  /* Timeline + Charts panel */
  .timeline-card {
    padding: 12px 14px 14px;
    gap: 12px;
  }
  .transport-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }
  #playBtn { min-width: 84px; }
  .scrubber-wrap {
    position: relative;
    flex: 1;
    min-width: 240px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    padding: 0 6px;
  }
  #timelineSlider {
    --pct: 0%;
    -webkit-appearance: none;
    appearance: none;
    width: 100%;
    height: 18px;
    margin: 0;
    background: transparent;
    cursor: pointer;
  }
  #timelineSlider::-webkit-slider-runnable-track {
    height: 2px;
    background: linear-gradient(90deg, var(--text) var(--pct), var(--line-strong) var(--pct));
  }
  #timelineSlider::-moz-range-track {
    height: 2px;
    background: linear-gradient(90deg, var(--text) var(--pct), var(--line-strong) var(--pct));
  }
  #timelineSlider::-webkit-slider-thumb {
    -webkit-appearance: none;
    width: 10px;
    height: 18px;
    margin-top: -8px;
    background: var(--text);
    border: 0;
    box-shadow: 0 0 0 3px rgba(5, 6, 8, 0.9), 0 0 14px rgba(255, 255, 255, 0.35);
  }
  #timelineSlider::-moz-range-thumb {
    width: 10px;
    height: 18px;
    background: var(--text);
    border: 0;
    border-radius: 0;
    box-shadow: 0 0 0 3px rgba(5, 6, 8, 0.9), 0 0 14px rgba(255, 255, 255, 0.35);
  }
  .marker-track {
    position: relative;
    height: 14px;
    background:
      repeating-linear-gradient(90deg, rgba(255, 255, 255, 0.05) 0 1px, transparent 1px 10%),
      var(--inset);
    border: 1px solid var(--line);
    overflow: hidden;
    cursor: pointer;
  }
  .marker-tick {
    position: absolute;
    top: 1px;
    bottom: 1px;
    width: 3px;
    transform: translateX(-50%);
  }
  .marker-tick.kill { background: var(--neg); z-index: 3; width: 3px; }
  .marker-tick.hurt { background: rgba(255, 138, 61, 0.6); z-index: 1; width: 1px; }
  .marker-tick.plant { background: var(--warn); z-index: 4; width: 5px; }
  .marker-tick.defuse { background: var(--cyan); z-index: 4; width: 5px; }
  .marker-tick.explode { background: var(--neg); z-index: 4; width: 5px; box-shadow: 0 0 6px var(--neg); }
  .marker-track .branch-span {
    position: absolute;
    top: 0;
    bottom: 0;
    z-index: 0;
    background: rgba(185, 140, 255, 0.24);
    border-left: 2px solid var(--dream);
    pointer-events: none;
  }

  /* Dream HUD over the top-left of the radar / 3D view while a branch is active. */
  .dream-hud {
    position: absolute;
    top: 12px;
    left: 12px;
    z-index: 6;
    display: none;
    flex-direction: column;
    gap: 6px;
    width: 236px;
    padding: 8px 10px 9px;
    background: rgba(5, 6, 8, 0.86);
    border: 1px solid rgba(185, 140, 255, 0.55);
    box-shadow: 0 0 18px rgba(185, 140, 255, 0.14);
    font-family: var(--font-mono);
    font-size: 11px;
  }
  .dream-hud.on { display: flex; }
  .dream-head { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; }
  .dream-badge {
    font-family: var(--font-display);
    font-size: 16px;
    font-weight: 800;
    letter-spacing: 0.16em;
    color: var(--dream);
    white-space: nowrap;
  }
  .dream-ctrl { color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .dream-mode { display: flex; gap: 0; }
  .dream-mode .toggle-chip { flex: 1; padding: 3px 4px; }
  .dream-mode .toggle-chip.on::before { background: var(--dream); box-shadow: 0 0 6px var(--dream); }
  .dream-read { display: flex; justify-content: space-between; gap: 6px; color: var(--muted); }
  .dream-read b { color: var(--text); font-weight: 500; }
  .dream-read b.pos { color: var(--pos); }
  .dream-read b.neg { color: var(--neg); }
  .dream-read b.warn { color: var(--warn); }
  .dream-spark { display: block; width: 100%; height: 34px; }
  .dream-legend { display: flex; justify-content: space-between; color: var(--dim); font-size: 10px; }
  .dream-legend .d { color: var(--dream); }
  .dream-legend .r { color: var(--pos); }
  .dream-exit { padding: 4px 8px; font-size: 11px; }
  #stepReadout { min-width: 170px; text-align: right; }
  .kbd-hint {
    display: flex;
    align-items: center;
    gap: 4px;
    white-space: nowrap;
    font-family: var(--font-mono);
    font-size: 10.5px;
    color: var(--muted);
  }
  .kbd-hint kbd {
    font-family: var(--font-mono);
    font-size: 10px;
    padding: 0 4px;
    border: 1px solid var(--line-strong);
    border-bottom-width: 2px;
    background: var(--panel);
    color: var(--text);
  }
  .kbd-hint .sep { color: var(--dim); margin: 0 2px; }
  @media (max-width: 1365px) { .kbd-hint { display: none; } }

  .chart-box {
    background: var(--inset);
    border: 1px solid var(--line);
    padding: 8px 10px 4px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .chart-title {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    min-height: 22px;
    font-family: var(--font-display);
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
  }
  .chart-title > span:first-child { white-space: nowrap; }
  .chart-title.track-head { margin-top: 4px; padding-top: 6px; border-top: 1px solid var(--line); }
  /* Two tracks share one time axis; --chart-h is their combined height. */
  .chart-canvas {
    width: 100%;
    display: block;
    cursor: ew-resize;
  }
  .chart-canvas.track-v { height: calc(var(--chart-h, 260px) * 0.56); }
  .chart-canvas.track-a { height: calc(var(--chart-h, 260px) * 0.44); }
  /* Stage 2b bot track under the critic tracks: shown only while the policy overlay is ready.
     It scales with --chart-h (fitLayout budgets BOT_TRACK_SHARE of it) and shares their x-axis. */
  .bot-box { display: none; }
  .bot-box.on { display: block; }
  .chart-canvas.track-b { height: calc(var(--chart-h, 260px) * 0.55); }
  #botReadout { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  #botReadout b { color: var(--cyan); font-weight: 600; }
  .bot-head { justify-content: flex-start; gap: 8px; }
  .bot-head #botReadout { margin-left: auto; }
  .bot-head .toggle-chip { padding: 0 6px; font-size: 10px; line-height: 16px; }

  .toast {
    position: fixed;
    bottom: 18px;
    right: 18px;
    background: var(--panel-alt);
    border: 1px solid var(--line-strong);
    border-left: 3px solid var(--t);
    color: var(--text);
    padding: 9px 14px;
    font-family: var(--font-mono);
    font-size: 11.5px;
    max-width: 420px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.6);
    display: none;
    z-index: 50;
  }

  /* One-screen desktop layout: nothing scrolls; fitLayout() in JS sets --radar and --chart-h
     from the space left over. Smaller windows keep the stacked, scrolling layout. */
  @media (min-width: 1280px) and (min-height: 800px) {
    html, body { height: 100%; overflow: hidden; }
    .app { height: 100vh; display: grid; grid-template-columns: minmax(0, 1fr); grid-template-rows: auto minmax(0, 1fr) auto; gap: 10px; padding-bottom: 10px; }
    .topbar, .picker-group { flex-wrap: nowrap; }
    .topbar-right { min-width: 0; }
    .status-wrap { min-width: 0; }
    #providerStatus { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .main-grid { min-height: 0; grid-template-columns: max-content minmax(460px, 1fr); gap: 10px; }
    .main-grid > .card { min-height: 0; }
    .radar-wrap { width: calc(var(--radar, 480px) + 16px); padding: 8px; gap: 6px; }
    .radar-canvas-box { width: var(--radar, 480px); height: var(--radar, 480px); max-height: none; aspect-ratio: auto; }
    .score-side { padding: 4px 12px; }
    .score-num { font-size: 26px; }
    .clock-time { font-size: 24px; }
    .hud-body { overflow-y: auto; gap: 10px; padding: 8px 12px 10px; }
    .roster-table td { padding: 3px 8px; }
    .roster-table .team-head.t th { padding-top: 8px; }
    .btn-flags { gap: 3px; font-size: 10px; }
    .btn-flag { padding: 2px 5px; }
    .focus-box { gap: 7px; padding: 8px 12px; }
    /* Bot rounds: tighter roster rows make room for the bot track. */
    .hud-body.has-bot .roster-table td, .hud-body.has-bot .roster-table th { padding-top: 1px; padding-bottom: 1px; line-height: 15px; }
    .hud-body.has-bot .roster-table .team-head.t th { padding-top: 4px; }
    .hud-body.has-bot .hp-bar-wrap { height: 14px; }
    .hud-body.has-bot .focus-box { gap: 5px; padding: 6px 12px; }
    .hud-body.has-bot { gap: 6px; }
    .hud-body.has-bot .metric-tile { padding: 4px 10px; }
    .hud-body.has-bot .metric-tile .v { font-size: 20px; }
    .lower-row { margin-top: auto; }
    .timeline-card { padding: 8px 12px; }
  }
  @media (min-width: 1280px) and (min-height: 1000px) {
    .roster-table td { padding: 6px 8px; }
  }
  @keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
  .card { animation: rise 0.7s var(--ease) both; }
  .main-grid > .card:nth-child(1) { animation-delay: 0.1s; }
  .main-grid > .card:nth-child(2) { animation-delay: 0.17s; }
  .timeline-card { animation-delay: 0.24s; }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation: none !important; transition: none !important; }
  }
</style>
</head>
<body>
<div class="app">
  <!-- Top Bar -->
  <header class="topbar">
    <div class="brand">
      <svg class="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
        <circle cx="16" cy="16" r="10.5" fill="none" stroke="currentColor" stroke-width="2" />
        <path d="M16 1v9M16 22v9M1 16h9M22 16h9" stroke="currentColor" stroke-width="2" />
        <rect x="14.5" y="14.5" width="3" height="3" fill="currentColor" />
      </svg>
      <div>
        <div class="brand-word">CS2<em>RL</em></div>
      </div>
    </div>
    <div class="picker-group">
      <div class="field"><label for="splitSelect">Split</label><select id="splitSelect"></select></div>
      <div class="field"><label for="mapSelect">Map</label><select id="mapSelect"></select></div>
      <div class="field"><label for="matchSelect">Match</label><select id="matchSelect"></select></div>
      <div class="field"><label for="roundSelect">Round</label><select id="roundSelect"></select></div>
    </div>
    <div class="topbar-right">
      <span id="winnerBadge" class="badge">--</span>
      <span class="status-wrap"><span id="liveDot" class="live-dot" data-state="loading"></span><span id="providerStatus" class="status-text">Loading...</span></span>
      <span class="branch-ctl" id="branchCtl">
        <select id="branchController" title="Controller that drives the selected player in the dream" aria-label="Branch controller" disabled></select>
        <select id="branchHorizon" title="Dream length in engine steps at 8 Hz" aria-label="Branch horizon" disabled></select>
      </span>
      <button id="branchBtn" disabled title="No branching rollout provider is available">Branch Here</button>
    </div>
  </header>

  <section class="main-grid">
    <!-- Left: radar / 3D view with killfeed overlay -->
    <div class="card">
      <div class="radar-wrap">
        <div class="score-banner">
          <div class="score-side left">
            <span class="team-tag ct">CT</span>
            <span id="ctScore" class="score-num ct">0</span>
            <div id="ctPips" class="pips"></div>
          </div>
          <div id="clockBox" class="clock-box" data-bomb="none" title="Click to switch between counting down and counting up">
            <span id="clockModeGlyph" class="clock-mode" aria-hidden="true">&#9660;</span>
            <div class="clock-time"><span id="roundClock">1:55</span></div>
            <div id="bombLine" class="clock-sub">
              <svg class="c4-icon" viewBox="0 0 48 32" aria-label="C4">
                <path d="M11 6V2M19 6V1M27 6V2" stroke="currentColor" stroke-width="2" />
                <rect x="3" y="6" width="42" height="23" rx="3" fill="currentColor" fill-opacity="0.18" stroke="currentColor" stroke-width="2" />
                <rect x="8" y="11" width="18" height="9" rx="1" fill="currentColor" />
                <circle cx="32" cy="14" r="2.3" fill="currentColor" />
                <circle cx="39" cy="14" r="2.3" fill="currentColor" />
                <circle cx="32" cy="22" r="2.3" fill="currentColor" />
                <circle cx="39" cy="22" r="2.3" fill="currentColor" />
              </svg>
              <svg class="boom-icon" viewBox="0 0 48 48" aria-label="C4 exploded">
                <path d="M24 2l5 14 15-6-10 12 12 8-15 1 3 15-10-11-10 11 3-15-15-1 12-8L4 10l15 6z" fill="currentColor" />
                <circle cx="24" cy="25" r="6" fill="#fff" />
              </svg>
              <span id="bombStatus">&nbsp;</span>
            </div>
          </div>
          <div class="score-side right">
            <div id="tPips" class="pips"></div>
            <span id="tScore" class="score-num t">0</span>
            <span class="team-tag t">T</span>
          </div>
        </div>
        <div class="view-bar" id="viewBar">
          <span class="group">
            <button class="toggle-chip on" data-view="2d">2D Radar</button>
            <button class="toggle-chip" data-view="3d">3D Map</button>
            <button class="toggle-chip" id="radarLevelChip" style="display:none;">Level: auto</button>
          </span>
          <span class="group" id="map3dControls" style="display:none;">
            <button class="toggle-chip on" data-cam="orbit">Orbit</button>
            <button class="toggle-chip" data-cam="pov">Player POV</button>
            <button class="toggle-chip on" data-opt="cut">Cut roof: all</button>
            <button class="toggle-chip on" data-opt="xray">X-ray</button>
            <button class="toggle-chip on" data-opt="follow">Follow</button>
          </span>
          <span class="group" id="radarToggles">
            <button class="toggle-chip on" data-layer="map">Map</button>
            <button class="toggle-chip on" data-layer="utility">Utility</button>
            <button class="toggle-chip on" data-layer="cones">Cones</button>
            <button class="toggle-chip on" data-layer="los" id="losChip">LOS</button>
            <button class="toggle-chip on" data-layer="trails">Trails</button>
            <button class="toggle-chip on" data-layer="labels">IDs</button>
            <button class="toggle-chip on" data-layer="shots">Shots</button>
          </span>
          <span id="map3dStatus" class="view-status"></span>
        </div>
        <div class="radar-canvas-box">
          <canvas id="radarCanvas"></canvas>
          <canvas id="map3dCanvas"></canvas>
          <div id="map3dLabels"></div>
          <div id="povCrosshair" aria-hidden="true">
            <div class="xhair-normal">
              <span class="xhair-arm top"></span>
              <span class="xhair-arm bottom"></span>
              <span class="xhair-arm left"></span>
              <span class="xhair-arm right"></span>
            </div>
            <div class="xhair-scope"></div>
            <div id="povBotXhair"></div>
          </div>
          <div id="dreamHud" class="dream-hud" aria-live="polite">
            <div class="dream-head"><span id="dreamBadge" class="dream-badge">DREAM</span><span id="dreamCtrl" class="dream-ctrl"></span></div>
            <div class="dream-mode" role="group" aria-label="Branch view">
              <button type="button" class="toggle-chip" data-bmode="replay" title="Show the original human replay">Replay</button>
              <button type="button" class="toggle-chip" data-bmode="dream" title="Show only the dreamed continuation">Dream</button>
              <button type="button" class="toggle-chip" data-bmode="both" title="Replay players plus dreamed ghosts">Both</button>
            </div>
            <div class="dream-read"><span>k <b id="dreamK">--</b></span><span>reward <b id="dreamReward">--</b></span><span>drift <b id="dreamDrift">--</b></span></div>
            <canvas id="dreamSpark" class="dream-spark"></canvas>
            <div class="dream-legend"><span class="d">&#9644; drift</span><span class="r">&#9644; cum. reward</span><span id="dreamSecs"></span></div>
            <button type="button" id="branchExit" class="dream-exit" title="Clear the branch and return to the replay">Exit branch</button>
          </div>
          <div id="eventFeed" class="killfeed"></div>
          <div id="radarZoomCtl" class="zoom-ctl" title="Scroll or pinch to zoom, drag to pan, double-click to reset">
            <button type="button" data-zoom="out" aria-label="Zoom out">&minus;</button>
            <button type="button" data-zoom="reset" id="zoomLevel" aria-label="Reset zoom">1.0&times;</button>
            <button type="button" data-zoom="in" aria-label="Zoom in">+</button>
            <button type="button" data-zoom="follow" id="zoomFollow" title="Keep the focused player centred">Follow</button>
          </div>
        </div>
      </div>
    </div>

    <!-- Right: rosters, focused player, critic charts -->
    <div class="card">
      <div class="hud-body">
        <table class="roster-table">
          <thead>
            <tr class="team-head ct"><th colspan="10">Counter-Terrorists</th><th id="ctAliveText" class="num alive">5 alive</th></tr>
            <tr>
              <th>ID</th><th>HP</th><th class="num">Arm</th><th>Weapon</th><th class="num">Ammo</th><th class="num">K</th>
              <th class="num" title="Damage dealt to enemies this round, each hit capped at the victim's remaining HP">Dmg</th>
              <th class="num">Money</th><th>Flags</th>
              <th class="num" title="Crosshair placement: angle from the crosshair to the nearest on-screen enemy's head. Blank when no enemy is in view">Aim</th>
              <th class="num" title="Advantage (A_ego) of this frame's action. Green / red: top / bottom 10% of this round">Adv</th>
            </tr>
          </thead>
          <tbody id="ctRosterBody"></tbody>
          <tbody><tr class="team-head t"><th colspan="10">Terrorists</th><th id="tAliveText" class="num alive">5 alive</th></tr></tbody>
          <tbody id="tRosterBody"></tbody>
        </table>

        <div class="focus-box">
          <div class="focus-header">
            <span id="focusTitle">--</span>
            <span id="focusSub" class="status-text"></span>
          </div>
          <div class="focus-metrics">
            <div class="metric-tile" title="V_team: chance CT wins the round from this frame"><div class="k">CT win</div><div id="mVteam" class="v">--</div></div>
            <div class="metric-tile" title="V_ego: points this player is expected to earn from here with typical play"><div class="k">Player value</div><div id="mVego" class="v">--</div></div>
            <div class="metric-tile" title="Q_ego: expected points given the action this player actually took"><div class="k">Action value</div><div id="mQego" class="v">--</div></div>
            <div class="metric-tile" title="A_ego = Q_ego - V_ego: was this action better (+) or worse (-) than typical"><div class="k">Advantage</div><div id="mAego" class="v">--</div></div>
            <div class="metric-tile" title="Angle from the crosshair to the nearest on-screen enemy's head; the label shows this player's median over the round while an enemy was in view"><div id="mAimK" class="k">Aim error</div><div id="mAim" class="v">--</div></div>
          </div>
          <div id="btnFlags" class="btn-flags"></div>
        </div>

        <div class="lower-row">
          <div class="chart-box">
            <div class="chart-title">
              <span>CT win probability</span>
              <span id="vChartReadout" class="status-text">--</span>
            </div>
            <canvas id="vTeamCanvas" class="chart-canvas track-v"></canvas>
            <div class="chart-title track-head">
              <span id="aChartTitle">Advantage</span>
              <div id="spikeRow" class="spike-row"></div>
            </div>
            <canvas id="aEgoCanvas" class="chart-canvas track-a"></canvas>
            <div class="bot-box" id="botBox">
              <div class="chart-title track-head bot-head">
                <span id="botChartTitle">Bot vs human</span>
                <button class="toggle-chip on" id="botChip" title="Show the bot's predicted aim on the radar and in POV">Bot aim</button>
                <span id="botReadout" class="status-text">--</span>
              </div>
              <canvas id="botCanvas" class="chart-canvas track-b"></canvas>
            </div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- Bottom: transport + scrubber -->
  <section class="card timeline-card">
    <div class="transport-bar">
      <button id="playBtn" class="primary" title="Play / pause (Space)">Play</button>
      <button id="stepBackBtn" title="Step back 1 frame (Left Arrow)">&minus;1</button>
      <button id="stepFwdBtn" title="Step forward 1 frame (Right Arrow)">+1</button>
      <select id="speedSelect" title="Playback speed">
        <option value="0.25">0.25x</option>
        <option value="0.5">0.5x</option>
        <option value="1" selected>1.0x (16 Hz)</option>
        <option value="2">2.0x</option>
      </select>
      <div class="scrubber-wrap">
        <input id="timelineSlider" type="range" min="0" max="0" value="0" />
        <div id="markerTrack" class="marker-track" title="Event markers: Red=Kill, Orange=Hurt, Yellow=Plant, Cyan=Defuse"></div>
      </div>
      <div id="stepReadout" class="status-text">Step 0 / 0 (0.00s)</div>
      <div class="kbd-hint">
        <kbd>Space</kbd> play<span class="sep">&middot;</span>
        <kbd>&larr;</kbd><kbd>&rarr;</kbd> frame<span class="sep">&middot;</span>
        <kbd>&#8679;</kbd> 1s<span class="sep">&middot;</span>
        <kbd>&uarr;</kbd><kbd>&darr;</kbd> event<span class="sep">&middot;</span>
        <kbd>0</kbd>&ndash;<kbd>9</kbd> player<span class="sep">&middot;</span>
        <kbd>+</kbd><kbd>&minus;</kbd> zoom
      </div>
    </div>
  </section>
</div>

<div id="toast" class="toast"></div>

<script>
(() => {
  const CLOCK_MODE_KEY = "cs2rl.clockMode";

  // Pluggable sandbox state and provider registries (policy overlays and rollout controllers).
  const Sandbox = {
    state: {
      capabilities: null,
      allMatches: [],
      filteredMatches: [],
      rounds: [],
      replay: null,
      overlays: {},
      rollout: null,
      // Active dreamed branch (the /api/rollout/branch "ready" payload) and how to show it.
      branch: null,
      branchMode: "dream",
      step: 0,
      playing: false,
      speed: 1.0,
      selectedPlayerId: null,
      layers: { map: true, utility: true, cones: true, los: true, trails: true, labels: true, shots: true, bot: true },
      mapInfo: null,
      radarLevelMode: "auto",
      // Round clock direction: "down" (CS2 style) or "up" (time elapsed); remembered per browser.
      clockMode: (() => {
        try {
          return localStorage.getItem(CLOCK_MODE_KEY) === "up" ? "up" : "down";
        } catch {
          return "down";
        }
      })(),
      frac: 0,
    },
    overlayRenderers: {},
    rolloutControllers: {},
    renderHooks: [],
    registerOverlayRenderer(id, renderer) { this.overlayRenderers[id] = renderer; },
    registerRolloutController(id, controller) { this.rolloutControllers[id] = controller; },
  };
  window.CS2Sandbox = Sandbox;

  const $ = (id) => document.getElementById(id);
  // Canvas palette mirrors the CSS custom properties so radar and charts track the theme.
  const rootCss = getComputedStyle(document.documentElement);
  const cssVar = (name) => rootCss.getPropertyValue(name).trim();
  const THEME = {
    inset: cssVar("--inset"),
    text: cssVar("--text"),
    muted: cssVar("--muted"),
    ct: cssVar("--ct"),
    t: cssVar("--t"),
    pos: cssVar("--pos"),
    neg: cssVar("--neg"),
    warn: cssVar("--warn"),
    cyan: cssVar("--cyan"),
    dream: cssVar("--dream"),
    mono: cssVar("--font-mono"),
  };
  Sandbox.theme = THEME;
  function rgba(hex, a) {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
  }
  function hexToRgb(hex) {
    const n = parseInt(hex.slice(1), 16);
    return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
  }
  const monoFont = (px, weight = 400) => `${weight} ${px}px ${THEME.mono}`;

  const els = {
    splitSelect: $("splitSelect"),
    mapSelect: $("mapSelect"),
    matchSelect: $("matchSelect"),
    roundSelect: $("roundSelect"),
    providerStatus: $("providerStatus"),
    branchBtn: $("branchBtn"),
    liveDot: $("liveDot"),
    losChip: $("losChip"),
    winnerBadge: $("winnerBadge"),
    ctScore: $("ctScore"),
    tScore: $("tScore"),
    ctPips: $("ctPips"),
    tPips: $("tPips"),
    clockBox: $("clockBox"),
    roundClock: $("roundClock"),
    bombStatus: $("bombStatus"),
    bombLine: $("bombLine"),
    clockModeGlyph: $("clockModeGlyph"),
    zoomLevel: $("zoomLevel"),
    zoomFollow: $("zoomFollow"),
    radarCanvas: $("radarCanvas"),
    radarLevelChip: $("radarLevelChip"),
    ctAliveText: $("ctAliveText"),
    tAliveText: $("tAliveText"),
    ctRosterBody: $("ctRosterBody"),
    tRosterBody: $("tRosterBody"),
    focusTitle: $("focusTitle"),
    focusSub: $("focusSub"),
    mVteam: $("mVteam"),
    mVego: $("mVego"),
    mQego: $("mQego"),
    mAego: $("mAego"),
    mAim: $("mAim"),
    mAimK: $("mAimK"),
    btnFlags: $("btnFlags"),
    spikeRow: $("spikeRow"),
    eventFeed: $("eventFeed"),
    playBtn: $("playBtn"),
    stepBackBtn: $("stepBackBtn"),
    stepFwdBtn: $("stepFwdBtn"),
    speedSelect: $("speedSelect"),
    timelineSlider: $("timelineSlider"),
    markerTrack: $("markerTrack"),
    stepReadout: $("stepReadout"),
    vTeamCanvas: $("vTeamCanvas"),
    aEgoCanvas: $("aEgoCanvas"),
    vChartReadout: $("vChartReadout"),
    aChartTitle: $("aChartTitle"),
    botBox: $("botBox"),
    botCanvas: $("botCanvas"),
    botChartTitle: $("botChartTitle"),
    botReadout: $("botReadout"),
    botChip: $("botChip"),
    toast: $("toast"),
    branchController: $("branchController"),
    branchHorizon: $("branchHorizon"),
    dreamHud: $("dreamHud"),
    dreamBadge: $("dreamBadge"),
    dreamCtrl: $("dreamCtrl"),
    dreamK: $("dreamK"),
    dreamReward: $("dreamReward"),
    dreamDrift: $("dreamDrift"),
    dreamSpark: $("dreamSpark"),
    dreamSecs: $("dreamSecs"),
    branchExit: $("branchExit"),
  };

  let toastTimer = null;
  function showToast(msg, ms = 3800) {
    els.toast.textContent = msg;
    els.toast.style.display = "block";
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { els.toast.style.display = "none"; }, ms);
  }

  function setStatus(text, state) {
    els.providerStatus.textContent = text;
    els.liveDot.dataset.state = state;
  }

  function fmtTime(sec) {
    const s = Math.max(0, Number(sec || 0));
    const m = Math.floor(s / 60);
    const r = (s - m * 60).toFixed(1).padStart(4, "0");
    return `${m}:${r}`;
  }

  function fmtNum(v, digits = 3, signed = false) {
    if (v === null || v === undefined || !Number.isFinite(v)) return "--";
    const s = v.toFixed(digits);
    return signed && v > 0 ? `+${s}` : s;
  }

  // Every request is bounded so a stalled server surfaces as an error instead of hanging.
  const REQUEST_TIMEOUT_MS = 30000;
  async function apiGet(url) {
    try {
      const res = await fetch(url, { signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      return data;
    } catch (err) {
      if (err.name === "TimeoutError") throw new Error(`timed out after ${REQUEST_TIMEOUT_MS / 1000}s`);
      throw err;
    }
  }

  // --- Branch Here: dreamed rollouts from the world engine ---
  const BRANCH_TIMEOUT_MS = 150000;
  const CONTROLLER_LABELS = { stage2_bot: "Stage 2 Bot", random: "Random", noop: "Noop" };
  const controllerLabel = (c) => CONTROLLER_LABELS[c] || c;
  let branchProvider = null;
  let branchBusy = false;

  function setupBranchProvider(caps) {
    branchProvider = (caps.rollout_providers || []).find((p) => p.supports_branching) || null;
    const ctrls = (branchProvider && branchProvider.controllers) || [];
    els.branchController.innerHTML = ctrls.map((c) => `<option value="${c}">${controllerLabel(c)}</option>`).join("");
    if (branchProvider && ctrls.includes(branchProvider.default_controller)) {
      els.branchController.value = branchProvider.default_controller;
    }
    const hz = (branchProvider && branchProvider.step_hz) || 8;
    const hor = (branchProvider && branchProvider.horizon) || { min: 8, max: 160, default: 80 };
    const opts = new Set();
    for (let s = hor.min; s <= hor.max; s += 8) opts.add(s);
    opts.add(hor.max);
    opts.add(hor.default);
    els.branchHorizon.innerHTML = [...opts].sort((a, b) => a - b)
      .map((s) => `<option value="${s}">${s} steps \u00b7 ${(s / hz).toFixed(1)}s</option>`).join("");
    els.branchHorizon.value = String(hor.default);
    syncBranchControls();
  }

  function syncBranchControls() {
    const btn = els.branchBtn;
    const pid = Sandbox.state.selectedPlayerId;
    const ctrls = (branchProvider && branchProvider.controllers) || [];
    els.branchController.disabled = !ctrls.length || branchBusy;
    els.branchHorizon.disabled = !branchProvider || branchBusy;
    btn.classList.toggle("busy", branchBusy);
    if (branchBusy) {
      btn.disabled = true;
      btn.classList.remove("primary");
      btn.textContent = "Dreaming\u2026";
      btn.title = "The world engine is dreaming this branch";
      return;
    }
    const fp = Sandbox.state.replay && Sandbox.state.replay.frames[Sandbox.state.step]
      ? Sandbox.state.replay.frames[Sandbox.state.step].players.find((p) => p.id === pid)
      : null;
    let why = null;
    if (!branchProvider) why = "No branching rollout provider is available";
    else if (!ctrls.length) why = "No controller can run right now";
    else if (!Sandbox.state.replay) why = "Load a round first";
    else if (pid === null || pid === undefined) why = "Select a player to take over (click one on the radar or roster)";
    else if (fp && !fp.alive) why = `Player #${pid} is dead at this step (select an alive player or scrub earlier)`;
    btn.disabled = Boolean(why);
    btn.classList.toggle("primary", !why);
    btn.textContent = "Branch Here";
    btn.title = why || `Dream from step ${Sandbox.state.step} with #${pid} driven by ${controllerLabel(els.branchController.value)}`;
  }

  function dreamEndStep() {
    const b = Sandbox.state.branch;
    const rep = Sandbox.state.replay;
    if (!b || !rep || Sandbox.state.branchMode !== "dream") return null;
    return Math.min(rep.n_steps - 1, b.start_step + (b.frames.length - 1) * (b.replay_step_stride || 2));
  }

  function setBranch(data) {
    // Precompute the cumulative reward so the sparkline and readout stay cheap per frame.
    let cum = 0;
    data.cumReward = data.frames.map((f) => (cum += Number(f.reward) || 0));
    data.maxDrift = Math.max(1, ...data.frames.map((f) => (Number.isFinite(f.drift) ? f.drift : 1)));
    Sandbox.state.branch = data;
    Sandbox.state.overlays[BRANCH_ID] = data;
    Sandbox.state.branchMode = "dream";
    renderEventListAndMarkers();
    setStep(data.start_step);
    setPlaying(true);
  }

  function clearBranch() {
    if (!Sandbox.state.branch) return;
    Sandbox.state.branch = null;
    delete Sandbox.state.overlays[BRANCH_ID];
    renderEventListAndMarkers();
    renderAll();
  }

  // The single choke point both the radar and the 3D view use to draw a branch. Returns null
  // when the replay should show as-is (no branch, Replay mode, or before the branch point).
  // Replay step s maps to dream frame k = floor((s - start_step) / replay_step_stride).
  function branchView(step, frac = 0) {
    const b = Sandbox.state.branch;
    const rep = Sandbox.state.replay;
    if (!b || !rep || Sandbox.state.branchMode === "replay" || step < b.start_step) return null;
    const n = b.frames.length;
    const stride = b.replay_step_stride || 2;
    const pos = Math.max(0, Math.min(n - 1, (step + (frac || 0) - b.start_step) / stride));
    const k = Math.floor(pos);
    const sub = k < n - 1 ? pos - k : 0;
    const cur = b.frames[k];
    const next = sub > 0 ? new Map(b.frames[k + 1].players.map((p) => [p.player_id, p])) : null;
    const lerpYaw = (a, c, t) => a + ((((c - a + 540) % 360) - 180) * t);
    const players = cur.players.map((a) => {
      const c = next && next.get(a.player_id);
      const t = c && a.alive && c.alive ? sub : 0;
      return {
        id: a.player_id,
        team: a.team,
        x: t ? a.x + (c.x - a.x) * t : a.x,
        y: t ? a.y + (c.y - a.y) * t : a.y,
        z: t ? a.z + (c.z - a.z) * t : a.z,
        yaw: t ? lerpYaw(a.yaw, c.yaw, t) : a.yaw,
        pitch: t ? a.pitch + (c.pitch - a.pitch) * t : a.pitch,
        hp: Math.max(0, Math.round(a.hp)),
        alive: Boolean(a.alive),
        controlled: Boolean(a.controlled),
        dream: true,
        weapon: "",
      };
    });
    const bm = cur.bomb || {};
    const bomb = bm.planted
      ? { x: bm.x, y: bm.y, z: bm.z, planted: true, carrier_id: null, site: "C4" }
      : { x: null, y: null, z: null, planted: false, carrier_id: null };
    const trail = (pid, len = 12) => {
      const pts = [];
      for (let i = Math.max(0, k - len); i <= k; i++) {
        const p = b.frames[i].players.find((q) => q.player_id === pid);
        if (p && p.alive) pts.push([p.x, p.y, p.z]);
      }
      const head = players.find((q) => q.id === pid);
      if (head && head.alive) pts.push([head.x, head.y, head.z]);
      return pts;
    };
    return {
      mode: Sandbox.state.branchMode,
      k,
      branch: b,
      frame: cur,
      players,
      bomb,
      trail,
      asFrame: { ...rep.frames[step], players, los_links: [], bomb },
    };
  }
  Sandbox.branchView = branchView;

  const BRANCH_ID = "dreamed_rollout";
  Sandbox.registerRolloutController(BRANCH_ID, {
    async triggerBranch() {
      const rep = Sandbox.state.replay;
      const pid = Sandbox.state.selectedPlayerId;
      if (!rep || !branchProvider || branchBusy) return;
      if (pid === null || pid === undefined) {
        showToast("Select a player to take over first (click one on the radar or roster)");
        return;
      }
      const seq = loadSeq;
      setPlaying(false);
      branchBusy = true;
      syncBranchControls();
      try {
        const res = await fetch("/api/rollout/branch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: AbortSignal.timeout(BRANCH_TIMEOUT_MS),
          body: JSON.stringify({
            match_id: rep.match_id,
            round_idx: rep.round_idx,
            step: Sandbox.state.step,
            player_id: pid,
            controller: els.branchController.value,
            horizon_steps: Number(els.branchHorizon.value),
            provider_id: branchProvider.provider_id,
          }),
        });
        const data = await res.json();
        // The round changed while the engine was dreaming: drop the stale result.
        if (seq !== loadSeq) return;
        if (!res.ok) throw new Error(data.error || data.message || `HTTP ${res.status}`);
        const hasFrames = Array.isArray(data.frames) && data.frames.length > 0;
        if (data.status === "ready" && hasFrames) {
          setBranch(data);
          const took = data.summary && Number.isFinite(data.summary.seconds) ? ` \u00b7 computed in ${data.summary.seconds.toFixed(1)}s` : "";
          showToast(`Dream ready: ${data.n_steps} frames \u00b7 ${((data.n_steps - 1) / (data.step_hz || 8)).toFixed(1)}s${took}`);
        } else if (data.status === "error" && hasFrames) {
          // A failed rollout (timeout / non-finite latents) still plays back the frames it produced.
          setBranch(data);
          showToast(`Dream stopped early (${data.frames.length} frames): ${data.message || "error"}`, 7000);
        } else {
          showToast(data.message || `Branch ${data.status}`, 7000);
        }
      } catch (err) {
        const msg = err.name === "TimeoutError" ? `timed out after ${BRANCH_TIMEOUT_MS / 1000}s` : err.message;
        showToast(`Branch failed: ${msg}`, 7000);
      } finally {
        branchBusy = false;
        syncBranchControls();
      }
    },
  });

  // Dream HUD: badge, controller, per-frame reward / drift readout and a sparkline.
  function updateDreamHud() {
    const b = Sandbox.state.branch;
    els.dreamHud.classList.toggle("on", Boolean(b));
    if (!b) return;
    const backend = String(b.backend || (b.summary && b.summary.backend) || "").toUpperCase();
    els.dreamBadge.textContent = `DREAM \u00b7 ${backend}`;
    els.dreamCtrl.textContent = `${controllerLabel(b.controller)} \u00b7 #${b.player_id}`;
    els.dreamCtrl.title = b.message || "";
    for (const btn of els.dreamHud.querySelectorAll("[data-bmode]")) {
      btn.classList.toggle("on", btn.dataset.bmode === Sandbox.state.branchMode);
    }
    const step = Sandbox.state.step;
    const n = b.frames.length;
    const before = step < b.start_step;
    const k = before ? null : Math.max(0, Math.min(n - 1, Math.floor((step - b.start_step) / (b.replay_step_stride || 2))));
    const f = k === null ? null : b.frames[k];
    els.dreamK.textContent = k === null ? "pre" : `${k}/${n - 1}`;
    els.dreamK.title = before ? "Before the branch point: showing the replay" : `Dream frame ${k}`;
    const rew = f ? f.reward : null;
    els.dreamReward.textContent = f ? `${fmtNum(rew, 2, true)} (\u03a3${fmtNum(b.cumReward[k], 2, true)})` : "--";
    els.dreamReward.className = !f || !rew ? "" : rew > 0 ? "pos" : "neg";
    els.dreamDrift.textContent = f ? `${fmtNum(f.drift, 2)}\u00d7` : "--";
    els.dreamDrift.className = f && (!f.is_finite || f.drift > 2) ? "neg" : f && f.drift > 1.4 ? "warn" : "";
    els.dreamSecs.textContent = f ? `t+${fmtNum(f.t_sec - b.frames[0].t_sec, 1)}s` : "";
    drawDreamSpark(b, k);
  }

  function drawDreamSpark(b, k) {
    const canvas = els.dreamSpark;
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(40, Math.round(rect.width));
    const h = Math.max(16, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "rgba(255, 255, 255, 0.03)";
    ctx.fillRect(0, 0, w, h);
    const n = b.frames.length;
    const xOf = (i) => (n > 1 ? (i / (n - 1)) * (w - 2) + 1 : w / 2);
    const line = (vals, lo, hi, color) => {
      const span = Math.max(1e-6, hi - lo);
      ctx.beginPath();
      vals.forEach((v, i) => {
        const y = h - 2 - ((Number.isFinite(v) ? v : lo) - lo) / span * (h - 4);
        if (i) ctx.lineTo(xOf(i), y); else ctx.moveTo(xOf(i), y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.4;
      ctx.stroke();
    };
    const cr = b.cumReward;
    const rLo = Math.min(0, ...cr);
    const rHi = Math.max(0, ...cr);
    line(b.frames.map((f) => f.drift), 0, b.maxDrift, THEME.dream);
    line(cr, rLo, rHi, rgba(THEME.pos, 0.85));
    if (k !== null) {
      ctx.fillStyle = THEME.text;
      ctx.fillRect(Math.round(xOf(k)) - 0.5, 0, 1, h);
    }
  }

  // Dreamed players on the radar and in 3D. In "dream" mode the regular player drawing uses
  // branchView().asFrame; this overlay adds trails and the controlled-player marker, and in
  // "both" mode draws the dreamed players as ghosts over the replay.
  Sandbox.registerOverlayRenderer(BRANCH_ID, {
    drawRadar(ctx, { step, toRadar }) {
      const bv = branchView(step);
      if (!bv) return;
      const both = bv.mode === "both";
      const teamColor = (p) => (p.team === "CT" ? THEME.ct : THEME.t);
      if (Sandbox.state.layers.trails) {
        for (const p of bv.players) {
          const pts = bv.trail(p.id);
          if (pts.length < 2) continue;
          ctx.beginPath();
          pts.forEach(([x, y], i) => {
            const [rx, ry] = toRadar(x, y);
            if (i) ctx.lineTo(rx, ry); else ctx.moveTo(rx, ry);
          });
          ctx.setLineDash([3, 3]);
          ctx.strokeStyle = rgba(p.controlled ? THEME.dream : teamColor(p), p.controlled ? 0.95 : 0.6);
          ctx.lineWidth = p.controlled ? 2.2 : 1.4;
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }
      for (const p of bv.players) {
        if (!p.alive) continue;
        const [rx, ry] = toRadar(p.x, p.y);
        if (both) {
          // Ghost: hollow dashed ring in team colour with a facing tick.
          const rad = (-p.yaw * Math.PI) / 180;
          ctx.beginPath();
          ctx.arc(rx, ry, 7, 0, Math.PI * 2);
          ctx.fillStyle = rgba(THEME.dream, 0.18);
          ctx.fill();
          ctx.setLineDash([2.5, 2]);
          ctx.strokeStyle = teamColor(p);
          ctx.lineWidth = 1.8;
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.moveTo(rx + Math.cos(rad) * 7, ry + Math.sin(rad) * 7);
          ctx.lineTo(rx + Math.cos(rad) * 14, ry + Math.sin(rad) * 14);
          ctx.strokeStyle = rgba(teamColor(p), 0.9);
          ctx.lineWidth = 1.6;
          ctx.stroke();
          if (Sandbox.state.layers.labels) {
            ctx.fillStyle = THEME.dream;
            ctx.font = monoFont(9, 700);
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(String(p.id), rx, ry + 0.5);
          }
        }
        if (p.controlled) {
          // The taken-over player: a violet diamond around the marker.
          ctx.beginPath();
          ctx.moveTo(rx, ry - 16); ctx.lineTo(rx + 16, ry); ctx.lineTo(rx, ry + 16); ctx.lineTo(rx - 16, ry);
          ctx.closePath();
          ctx.strokeStyle = THEME.dream;
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      }
      if (bv.bomb.planted && bv.bomb.x !== null && bv.bomb.y !== null) {
        const [bx, by] = toRadar(bv.bomb.x, bv.bomb.y);
        ctx.beginPath();
        ctx.arc(bx, by, 9, 0, Math.PI * 2);
        ctx.fillStyle = rgba(THEME.neg, 0.85);
        ctx.fill();
        ctx.strokeStyle = THEME.dream;
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.fillStyle = "#fff";
        ctx.font = monoFont(8, 700);
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("C4", bx, by + 0.5);
      }
    },
    draw3d({ gl, step, boxModel, drawBox, drawLines, heightOf, viewDir, eyeZ, teamRgb, playerWidth }) {
      const bv = branchView(step, Sandbox.state.frac || 0);
      if (!bv) return;
      const dream = hexToRgb(THEME.dream);
      if (Sandbox.state.layers.trails) {
        for (const p of bv.players) {
          const pts = bv.trail(p.id);
          const seg = [];
          for (let i = 1; i < pts.length; i++) {
            const [a, c2] = [pts[i - 1], pts[i]];
            seg.push(a[0], a[1], a[2] + 4, c2[0], c2[1], c2[2] + 4);
          }
          const c = p.controlled ? dream : teamRgb[p.team] || dream;
          drawLines(seg, [c[0], c[1], c[2], 0.9]);
        }
      }
      gl.depthMask(false);
      for (const p of bv.players) {
        if (!p.alive) continue;
        if (bv.mode === "both") {
          const c = teamRgb[p.team] || dream;
          const yaw = (p.yaw * Math.PI) / 180;
          drawBox(boxModel(p.x, p.y, p.z, playerWidth + 6, playerWidth + 6, heightOf(p) + 6, yaw), 2,
            [(c[0] + dream[0]) / 2, (c[1] + dream[1]) / 2, (c[2] + dream[2]) / 2, 0.38]);
          const d = viewDir(p);
          const ez = eyeZ(p);
          drawLines([p.x, p.y, ez, p.x + d[0] * 220, p.y + d[1] * 220, ez + d[2] * 220], [dream[0], dream[1], dream[2], 0.9]);
        }
        if (p.controlled) {
          drawBox(boxModel(p.x, p.y, p.z + 2, 76, 76, 2, Math.PI / 4), 2, [dream[0], dream[1], dream[2], 0.8]);
        }
      }
      gl.depthMask(true);
    },
  });

  // --- Map assets: radar underlay images and 3D mesh metadata ---
  const radarImageCache = new Map();
  function loadRadarImage(url) {
    if (radarImageCache.has(url)) return;
    const img = new Image();
    img.onload = () => drawRadar();
    img.src = url;
    radarImageCache.set(url, img);
  }

  const mapInfoCache = new Map();
  async function fetchMapInfo(mapName) {
    const caps = Sandbox.state.capabilities;
    if (!caps || !caps.map_assets || !caps.map_assets.available) return null;
    if (mapInfoCache.has(mapName)) return mapInfoCache.get(mapName);
    try {
      const info = await apiGet(`/api/maps/${encodeURIComponent(mapName)}`);
      if (info.radar) for (const lv of info.radar.levels) loadRadarImage(lv.url);
      mapInfoCache.set(mapName, info);
      return info;
    } catch (err) {
      console.warn(`No map assets for ${mapName}: ${err.message}`);
      return null;
    }
  }

  // Multi-level maps (e.g. de_nuke) ship one radar image per altitude band.
  function radarLevelFor(radar, z) {
    if (z !== null && z !== undefined) {
      for (const lv of radar.levels) {
        if (lv.z_min !== null && lv.z_max !== null && z >= lv.z_min && z < lv.z_max) return lv;
      }
    }
    return radar.levels.find((lv) => lv.name === "default") || radar.levels[0];
  }

  // --- Coordinate transform for 2D radar ---
  // The view zooms about a centre (cx, cy) in normalised map coordinates (y down). Positions
  // and world-sized things (map image, utility, tracers) scale; markers keep their pixel size.
  const RADAR_ZOOM_MAX = 8;
  const RADAR_ZOOM_STEP = 1.5;
  const radarView = { zoom: 1, cx: 0.5, cy: 0.5, follow: false };
  let radarSide = 0;
  function worldToRadar(x, y, bounds, w, h) {
    const nx = (x - bounds.min_x) / Math.max(1, bounds.max_x - bounds.min_x);
    const ny = (y - bounds.min_y) / Math.max(1, bounds.max_y - bounds.min_y);
    const z = radarView.zoom;
    return [(nx - radarView.cx) * z * w + w / 2, (1 - ny - radarView.cy) * z * h + h / 2];
  }
  function clampRadarView() {
    const half = 0.5 / radarView.zoom;
    radarView.cx = Math.min(1 - half, Math.max(half, radarView.cx));
    radarView.cy = Math.min(1 - half, Math.max(half, radarView.cy));
  }

  // Track last rendered player radar positions for click-to-focus.
  let lastRadarHitTargets = [];
  let radarOffset = [0, 0];
  let lastRadarLevel = null;

  function drawRadar() {
    // The 2D canvas is hidden while the 3D view is showing.
    if (Sandbox.map3d && Sandbox.map3d.mode === "3d") return;
    const rep = Sandbox.state.replay;
    const canvas = els.radarCanvas;
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    let w = Math.max(200, Math.round(rect.width));
    let h = Math.max(200, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    // Subtle tactical grid
    ctx.fillStyle = THEME.inset;
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.035)";
    ctx.lineWidth = 1;
    const gridN = 8;
    for (let i = 1; i < gridN; i++) {
      const gx = (w / gridN) * i;
      const gy = (h / gridN) * i;
      ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
    }

    if (!rep || !rep.frames.length) return;
    const step = Sandbox.state.step;
    // Branch playback goes through branchView(); in "dream" mode it supplies the players.
    const bv = branchView(step);
    const dreamOnly = Boolean(bv && bv.mode === "dream");
    const frame = dreamOnly ? bv.asFrame : rep.frames[step];
    const bounds = rep.bounds;
    const focusId = Sandbox.state.selectedPlayerId;

    // Draw in a centred square so the map keeps its 1:1 aspect ratio and cone angles stay true.
    const side = Math.min(w, h);
    radarOffset = [(w - side) / 2, (h - side) / 2];
    radarSide = side;
    ctx.save();
    ctx.translate(radarOffset[0], radarOffset[1]);
    ctx.beginPath();
    ctx.rect(0, 0, side, side);
    ctx.clip();
    w = side;
    h = side;

    // Follow: keep the focused player centred while zoomed in.
    if (radarView.follow && radarView.zoom > 1) {
      const fp = frame.players.find((p) => p.id === focusId);
      if (fp && fp.alive) {
        radarView.cx = (fp.x - bounds.min_x) / Math.max(1, bounds.max_x - bounds.min_x);
        radarView.cy = 1 - (fp.y - bounds.min_y) / Math.max(1, bounds.max_y - bounds.min_y);
        clampRadarView();
      }
    }

    const radarInfo = Sandbox.state.mapInfo && Sandbox.state.mapInfo.radar;
    // On multi-level maps, the level whose image is showing; players elsewhere are dimmed.
    let shownLevel = null;
    if (!radarInfo || radarInfo.levels.length < 2) els.radarLevelChip.style.display = "none";
    const levelOffset = (z) => {
      if (!shownLevel || shownLevel.z_min === null || shownLevel.z_max === null) return 0;
      if (z >= shownLevel.z_max) return 1;
      return z < shownLevel.z_min ? -1 : 0;
    };
    if (radarInfo && Sandbox.state.layers.map) {
      const fp = frame.players.find((p) => p.id === focusId);
      // Manual level wins; in auto, follow the focused player and keep the last level when
      // they die instead of snapping back to the top.
      const mode = Sandbox.state.radarLevelMode;
      let lv = mode !== "auto" ? radarInfo.levels.find((l) => l.name === mode) : null;
      if (!lv && fp && fp.alive) lv = radarLevelFor(radarInfo, fp.z);
      if (!lv) lv = radarInfo.levels.find((l) => l.name === lastRadarLevel) || radarLevelFor(radarInfo, null);
      lastRadarLevel = lv.name;
      if (radarInfo.levels.length > 1) shownLevel = lv;
      els.radarLevelChip.style.display = radarInfo.levels.length > 1 ? "" : "none";
      els.radarLevelChip.textContent = mode === "auto" ? `Level: auto (${lv.name})` : `Level: ${lv.name}`;
      els.radarLevelChip.classList.toggle("on", mode !== "auto");
      const img = lv && radarImageCache.get(lv.url);
      if (img && img.complete && img.naturalWidth) {
        // Cool, desaturated underlay so team colors and utility read first.
        ctx.globalAlpha = 0.9;
        ctx.filter = "saturate(0.35) brightness(0.8) contrast(1.15)";
        const z = radarView.zoom;
        ctx.drawImage(img, -radarView.cx * z * w + w / 2, -radarView.cy * z * h + h / 2, w * z, h * z);
        ctx.filter = "none";
        ctx.globalAlpha = 1;
      }
    }

    const pById = new Map();
    for (const p of frame.players) pById.set(p.id, p);

    // 0. Smokes, fires and grenade detonations active at this step
    if (Sandbox.state.layers.utility && !dreamOnly) {
      const unitsToPx = (w / Math.max(1, bounds.max_x - bounds.min_x)) * radarView.zoom;
      const style = {
        smoke: [144, "rgba(190, 198, 210, 0.42)", "rgba(220, 226, 235, 0.7)"],
        fire: [120, "rgba(245, 120, 40, 0.38)", "rgba(255, 160, 70, 0.8)"],
        he: [110, "rgba(248, 81, 73, 0.30)", "rgba(248, 81, 73, 0.9)"],
        flash: [90, "rgba(255, 255, 255, 0.28)", "rgba(255, 255, 255, 0.9)"],
      };
      for (const u of rep.utility || []) {
        if (step < u.start_step || step > u.end_step || !style[u.kind]) continue;
        const [radius, fill, stroke] = style[u.kind];
        const [ux, uy] = worldToRadar(u.x, u.y, bounds, w, h);
        ctx.beginPath();
        ctx.arc(ux, uy, Math.max(3, radius * unitsToPx), 0, Math.PI * 2);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }

    // 1. Short motion trails (last 24 steps = 1.5s)
    if (Sandbox.state.layers.trails && !dreamOnly) {
      const tStart = Math.max(0, step - 24);
      for (const r of rep.roster) {
        const pid = r.player_id;
        const isFocus = pid === focusId;
        ctx.beginPath();
        let started = false;
        for (let k = tStart; k <= step; k++) {
          const fp = rep.frames[k].players.find((x) => x.id === pid);
          if (!fp || !fp.alive) { started = false; continue; }
          const [rx, ry] = worldToRadar(fp.x, fp.y, bounds, w, h);
          if (!started) { ctx.moveTo(rx, ry); started = true; } else { ctx.lineTo(rx, ry); }
        }
        ctx.strokeStyle = r.team === "CT"
          ? rgba(THEME.ct, isFocus ? 0.72 : 0.25)
          : rgba(THEME.t, isFocus ? 0.72 : 0.25);
        ctx.lineWidth = isFocus ? 2.2 : 1.3;
        ctx.stroke();
      }
    }

    // 2. Unoccluded Line-of-Sight links
    if (Sandbox.state.layers.los && frame.los_links && frame.los_links.length) {
      for (const [srcId, dstId] of frame.los_links) {
        const a = pById.get(srcId);
        const b = pById.get(dstId);
        if (!a || !b || !a.alive || !b.alive) continue;
        const [ax, ay] = worldToRadar(a.x, a.y, bounds, w, h);
        const [bx, by] = worldToRadar(b.x, b.y, bounds, w, h);
        const involvesFocus = srcId === focusId || dstId === focusId;
        ctx.save();
        ctx.beginPath();
        ctx.setLineDash(involvesFocus ? [] : [5, 4]);
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.strokeStyle = rgba(THEME.neg, involvesFocus ? 0.92 : 0.42);
        ctx.lineWidth = involvesFocus ? 2.2 : 1.2;
        ctx.stroke();
        ctx.restore();
      }
    }

    // 3. Facing cones
    if (Sandbox.state.layers.cones) {
      for (const p of frame.players) {
        if (!p.alive) continue;
        const [rx, ry] = worldToRadar(p.x, p.y, bounds, w, h);
        // CS2 yaw: 0 deg = +x (east), 90 deg = +y (north -> -y in canvas)
        const rad = (-p.yaw * Math.PI) / 180;
        const fov = (p.scoped ? 18 : 54) * (Math.PI / 180);
        const coneLen = p.id === focusId ? 44 : 30;
        ctx.beginPath();
        ctx.moveTo(rx, ry);
        ctx.arc(rx, ry, coneLen, rad - fov / 2, rad + fov / 2);
        ctx.closePath();
        const isCt = p.team === "CT";
        ctx.fillStyle = isCt
          ? rgba(THEME.ct, p.id === focusId ? 0.28 : 0.13)
          : rgba(THEME.t, p.id === focusId ? 0.28 : 0.13);
        ctx.fill();
      }
    }

    // 3b. Stage 2b bot: where the focused player's policy would look next (dashed cyan ray).
    const botFocus = frame.players.find((p) => p.id === focusId && p.alive);
    const botAim = botFocus && !dreamOnly ? botAimDelta(focusId, Sandbox.state.step) : null;
    if (botAim) {
      const [rx, ry] = worldToRadar(botFocus.x, botFocus.y, bounds, w, h);
      const rad = (-(botFocus.yaw + botAim.yaw) * Math.PI) / 180;
      const half = 5 * (Math.PI / 180);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(rx, ry);
      ctx.arc(rx, ry, 58, rad - half, rad + half);
      ctx.closePath();
      ctx.fillStyle = rgba(THEME.cyan, 0.16);
      ctx.fill();
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(rx, ry);
      ctx.lineTo(rx + Math.cos(rad) * 64, ry + Math.sin(rad) * 64);
      ctx.strokeStyle = rgba(THEME.cyan, 0.95);
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.restore();
    }

    // 4. Players (dead markers first, then alive markers)
    lastRadarHitTargets = [];
    for (const p of frame.players) {
      if (p.alive) continue;
      if (p.x === 0 && p.y === 0) continue;
      const [rx, ry] = worldToRadar(p.x, p.y, bounds, w, h);
      ctx.strokeStyle = rgba(p.team === "CT" ? THEME.ct : THEME.t, 0.45);
      ctx.lineWidth = 2;
      const r = 5;
      ctx.beginPath();
      ctx.moveTo(rx - r, ry - r); ctx.lineTo(rx + r, ry + r);
      ctx.moveTo(rx + r, ry - r); ctx.lineTo(rx - r, ry + r);
      ctx.stroke();
      lastRadarHitTargets.push({ id: p.id, x: rx, y: ry, r: 10 });
    }

    for (const p of frame.players) {
      if (!p.alive) continue;
      const [rx, ry] = worldToRadar(p.x, p.y, bounds, w, h);
      const isFocus = p.id === focusId;
      const age = Sandbox.state.layers.shots ? shotAge(rep, step, p.id) : -1;
      const radius = isFocus ? 10 : 8;
      const offLevel = levelOffset(p.z);
      if (offLevel !== 0) {
        // Player is on a floor above or below the one shown.
        ctx.globalAlpha = 1;
        ctx.fillStyle = THEME.text;
        ctx.font = monoFont(10, 700);
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(offLevel > 0 ? "\u25B2" : "\u25BC", rx + radius + 7, ry);
      }
      ctx.globalAlpha = offLevel !== 0 ? 0.4 : 1;

      // Gunshot: a short tracer along the facing direction and a muzzle flash, fading over
      // SHOT_FADE_STEPS samples. The tracer stops at the aimed-at enemy's range when the
      // crosshair is within 10 degrees of them; it is not a hit indicator.
      if (age >= 0) {
        const fade = 1 - age / SHOT_FADE_STEPS;
        const rad = (-p.yaw * Math.PI) / 180;
        const dx = Math.cos(rad);
        const dy = Math.sin(rad);
        const mx = rx + dx * (radius + 2);
        const my = ry + dy * (radius + 2);
        const pxPerUnit = (w / Math.max(1, bounds.max_x - bounds.min_x)) * radarView.zoom;
        const tgt = p.aim_err != null && p.aim_err <= 10 ? pById.get(p.aim_target) : null;
        const range = tgt ? Math.hypot(tgt.x - p.x, tgt.y - p.y) : TRACER_UNITS;
        const len = Math.max(0, range * pxPerUnit - radius - 2);
        const tracer = ctx.createLinearGradient(mx, my, mx + dx * len, my + dy * len);
        tracer.addColorStop(0, rgba(THEME.warn, 0.95 * fade));
        tracer.addColorStop(1, rgba(THEME.warn, 0));
        ctx.strokeStyle = tracer;
        ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(mx + dx * len, my + dy * len); ctx.stroke();
        const flash = ctx.createRadialGradient(mx, my, 0, mx, my, 9);
        flash.addColorStop(0, `rgba(255, 255, 255, ${0.95 * fade})`);
        flash.addColorStop(0.4, rgba(THEME.warn, 0.8 * fade));
        flash.addColorStop(1, rgba(THEME.warn, 0));
        ctx.fillStyle = flash;
        ctx.beginPath(); ctx.arc(mx, my, 9, 0, Math.PI * 2); ctx.fill();
      }

      // Focus halo
      if (isFocus) {
        ctx.beginPath();
        ctx.arc(rx, ry, radius + 3.5, 0, Math.PI * 2);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      // Player body circle
      ctx.beginPath();
      ctx.arc(rx, ry, radius, 0, Math.PI * 2);
      ctx.fillStyle = p.team === "CT" ? THEME.ct : THEME.t;
      ctx.fill();
      ctx.strokeStyle = THEME.inset;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // HP ring around player
      const hpFrac = Math.max(0, Math.min(1, p.hp / 100));
      if (hpFrac < 1) {
        ctx.beginPath();
        ctx.arc(rx, ry, radius + 1.5, -Math.PI / 2, -Math.PI / 2 + hpFrac * Math.PI * 2);
        ctx.strokeStyle = hpFrac > 0.4 ? THEME.pos : THEME.neg;
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      // ID label
      if (Sandbox.state.layers.labels) {
        ctx.fillStyle = "#050608";
        ctx.font = monoFont(10, 700);
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(p.id), rx, ry + 0.5);
      }

      lastRadarHitTargets.push({ id: p.id, x: rx, y: ry, r: radius + 6 });
    }

    ctx.globalAlpha = 1;

    // 5. Bomb: carried / dropped square; planted (red) or defused (cyan) disc; blast once exploded.
    const b = frame.bomb;
    const phase = bombPhase(frame, step);
    const bombPos = b && b.x !== null && b.y !== null ? b : phase !== "none" ? round.plantPos : null;
    if (bombPos && !dreamOnly) {
      const [bx, by] = worldToRadar(bombPos.x, bombPos.y, bounds, w, h);
      if (phase === "exploded") {
        drawBlast(ctx, bx, by);
      } else if (phase !== "none") {
        const color = phase === "defused" ? THEME.cyan : THEME.neg;
        ctx.beginPath();
        ctx.arc(bx, by, 13, 0, Math.PI * 2);
        ctx.fillStyle = rgba(color, 0.25);
        ctx.fill();
        ctx.beginPath();
        ctx.arc(bx, by, 7, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.fillStyle = "#fff";
        ctx.font = monoFont(9, 700);
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(b.site || "C4", bx, by + 0.5);
      } else {
        ctx.fillStyle = b.carrier_id !== null ? THEME.warn : THEME.neg;
        ctx.fillRect(bx + 7, by - 11, 7, 7);
        ctx.strokeStyle = THEME.inset;
        ctx.lineWidth = 1;
        ctx.strokeRect(bx + 7, by - 11, 7, 7);
      }
    }

    // Call any additional registered radar overlay renderers (Stage 2 policy, dreamed branch).
    for (const [oid, renderer] of Object.entries(Sandbox.overlayRenderers)) {
      if (renderer.drawRadar && Sandbox.state.overlays[oid]) {
        // `toRadar` applies the current zoom/pan, so overlays line up with the radar.
        const toRadar = (x, y) => worldToRadar(x, y, bounds, w, h);
        renderer.drawRadar(ctx, { w, h, frame, step, bounds, toRadar, overlay: Sandbox.state.overlays[oid] });
      }
    }
    ctx.restore();
  }

  // --- Synchronized Critic Charts ---
  function setupChartCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(200, Math.round(rect.width));
    const h = Math.max(40, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  // Both tracks share this horizontal frame so time, events and the playhead line up.
  const CHART_PAD = { l: 44, r: 10 };
  const chartX = (rep, w) => {
    const pw = w - CHART_PAD.l - CHART_PAD.r;
    const n = rep.n_steps;
    return (k) => CHART_PAD.l + (n > 1 ? (k / (n - 1)) * pw : 0);
  };

  // Round-clock ticks (0:10, 0:20, ...) at a spacing that gives about 4-7 labels.
  function timeTicks(rep) {
    const hz = rep.sample_hz || 16;
    const t0 = rep.frames[0].time_sec;
    const t1 = rep.frames[rep.n_steps - 1].time_sec;
    const every = [5, 10, 15, 20, 30, 60].find((s) => (t1 - t0) / s <= 7) || 60;
    const ticks = [];
    for (let t = Math.max(0, Math.ceil(t0 / every) * every); t <= t1; t += every) {
      ticks.push({ step: Math.round((t - t0) * hz), label: `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}` });
    }
    return ticks;
  }

  function drawTimeGrid(ctx, rep, xOf, top, bottom) {
    ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
    ctx.lineWidth = 1;
    for (const tk of timeTicks(rep)) {
      const x = Math.round(xOf(tk.step)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke();
    }
  }

  // Kills in the killer's team colour; plant / defuse / explode in objective colours.
  function drawEventLines(ctx, rep, xOf, top, bottom, strength) {
    for (const ev of rep.events) {
      if (ev.type === "hurt") continue;
      const color = ev.type === "kill" ? (round.teamById.get(ev.attacker_id) === "CT" ? THEME.ct : THEME.t)
        : ev.type === "plant" ? THEME.warn
        : ev.type === "defuse" ? THEME.cyan
        : THEME.neg;
      ctx.strokeStyle = rgba(color, (ev.type === "kill" ? 0.5 : 0.85) * strength);
      ctx.lineWidth = ev.type === "kill" ? 1 : 1.5;
      const x = Math.round(xOf(ev.step)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke();
    }
  }

  function drawPlayhead(ctx, x, top, bottom) {
    ctx.strokeStyle = THEME.text;
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke();
  }

  function drawVTeamChart() {
    const { ctx, w, h } = setupChartCanvas(els.vTeamCanvas);
    const rep = Sandbox.state.replay;
    const critic = Sandbox.state.overlays.stage1_critic;
    const top = 6;
    const bottom = h - 4;
    const ph = bottom - top;
    const yOf = (v) => top + (1 - Math.max(0, Math.min(1, v))) * ph;

    ctx.fillStyle = "rgba(255, 255, 255, 0.015)";
    ctx.fillRect(CHART_PAD.l, top, w - CHART_PAD.l - CHART_PAD.r, ph);
    ctx.font = monoFont(10);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const [val, lbl] of [[1.0, "100%"], [0.5, "50%"], [0.0, "0%"]]) {
      const y = Math.round(yOf(val)) + 0.5;
      ctx.strokeStyle = val === 0.5 ? "rgba(255, 255, 255, 0.2)" : "rgba(255, 255, 255, 0.06)";
      ctx.setLineDash(val === 0.5 ? [4, 4] : []);
      ctx.beginPath(); ctx.moveTo(CHART_PAD.l, y); ctx.lineTo(w - CHART_PAD.r, y); ctx.stroke();
      ctx.fillStyle = THEME.muted;
      ctx.fillText(lbl, CHART_PAD.l - 6, Math.min(bottom - 5, Math.max(top + 5, y)));
    }
    ctx.setLineDash([]);

    if (!rep || !rep.n_steps) return;
    const xOf = chartX(rep, w);
    drawTimeGrid(ctx, rep, xOf, top, bottom);
    drawEventLines(ctx, rep, xOf, top, bottom, 1);

    if (critic && critic.v_team && critic.v_team.length) {
      const arr = critic.v_team;
      // T-side tint across the plot; the CT win share fills up from the bottom.
      ctx.fillStyle = rgba(THEME.t, 0.06);
      ctx.fillRect(CHART_PAD.l, top, w - CHART_PAD.l - CHART_PAD.r, ph);
      const trace = (withFloor) => {
        ctx.beginPath();
        let started = false;
        for (let k = 0; k < arr.length; k++) {
          const v = arr[k];
          if (v === null || v === undefined) continue;
          if (!started) {
            if (withFloor) ctx.moveTo(xOf(k), bottom);
            started = true;
            withFloor ? ctx.lineTo(xOf(k), yOf(v)) : ctx.moveTo(xOf(k), yOf(v));
          } else {
            ctx.lineTo(xOf(k), yOf(v));
          }
        }
        return started;
      };
      if (trace(true)) {
        ctx.lineTo(xOf(arr.length - 1), bottom);
        ctx.closePath();
        const grad = ctx.createLinearGradient(0, top, 0, bottom);
        grad.addColorStop(0, rgba(THEME.ct, 0.34));
        grad.addColorStop(1, rgba(THEME.ct, 0.03));
        ctx.fillStyle = grad;
        ctx.fill();
      }
      trace(false);
      ctx.strokeStyle = THEME.ct;
      ctx.lineWidth = 2;
      ctx.stroke();

      const curV = arr[Sandbox.state.step];
      els.vChartReadout.textContent = curV !== null && curV !== undefined
        ? `CT ${(curV * 100).toFixed(1)}% \u00b7 T ${((1 - curV) * 100).toFixed(1)}%`
        : "--";
    } else {
      ctx.fillStyle = THEME.muted;
      ctx.textAlign = "center";
      ctx.fillText("No Stage 1 critic checkpoint loaded", w / 2, top + ph / 2);
      els.vChartReadout.textContent = "Critic offline";
    }
    drawPlayhead(ctx, xOf(Sandbox.state.step), top, bottom);
  }

  function drawAEgoChart() {
    const { ctx, w, h } = setupChartCanvas(els.aEgoCanvas);
    const rep = Sandbox.state.replay;
    const critic = Sandbox.state.overlays.stage1_critic;
    const pid = Sandbox.state.selectedPlayerId;
    const top = 4;
    const bottom = h - 18;
    const ph = bottom - top;
    const pw = w - CHART_PAD.l - CHART_PAD.r;

    ctx.fillStyle = "rgba(255, 255, 255, 0.015)";
    ctx.fillRect(CHART_PAD.l, top, pw, ph);
    if (!rep || !rep.n_steps) return;
    const n = rep.n_steps;
    const xOf = chartX(rep, w);

    // Shared round-clock axis under the bottom track.
    drawTimeGrid(ctx, rep, xOf, top, bottom);
    ctx.font = monoFont(10);
    ctx.fillStyle = THEME.muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const tk of timeTicks(rep)) ctx.fillText(tk.label, xOf(tk.step), bottom + 4);

    const pData = critic && critic.players && pid !== null ? critic.players[String(pid)] : null;
    if (!pData || !pData.a_ego) {
      ctx.textBaseline = "middle";
      ctx.fillText("Select a player with critic data", CHART_PAD.l + pw / 2, top + ph / 2);
      els.aChartTitle.textContent = "Advantage";
      return;
    }

    const aArr = pData.a_ego;
    // Scale to this player's 98th-percentile |A| so typical bars are visible; rarer spikes
    // clip at the edge (the spike chips above list their exact values).
    const absVals = aArr.filter((v) => v !== null && v !== undefined && Number.isFinite(v)).map(Math.abs).sort((x, y) => x - y);
    const p98 = absVals.length ? absVals[Math.floor(0.98 * (absVals.length - 1))] : 0;
    const maxAbs = Math.max(0.02, Math.ceil(p98 * 1.25 * 100) / 100);
    const yOf = (val) => top + (0.5 - val / (2 * maxAbs)) * ph;
    const yZero = yOf(0);

    // Dead shading
    ctx.fillStyle = "rgba(255, 255, 255, 0.03)";
    for (let k = 0; k < n; k++) {
      if (aArr[k] === null || aArr[k] === undefined) {
        const x0 = xOf(k);
        const x1 = k + 1 < n ? xOf(k + 1) : CHART_PAD.l + pw;
        ctx.fillRect(x0, top, Math.max(1, x1 - x0), ph);
      }
    }

    // This round's typical band (10th-90th percentile); bars outside it are coloured.
    if (Number.isFinite(round.advLo) && Number.isFinite(round.advHi)) {
      ctx.fillStyle = "rgba(255, 255, 255, 0.05)";
      ctx.fillRect(CHART_PAD.l, yOf(round.advHi), pw, Math.max(1, yOf(round.advLo) - yOf(round.advHi)));
    }

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const val of [maxAbs, 0, -maxAbs]) {
      const y = Math.round(yOf(val)) + 0.5;
      ctx.strokeStyle = val === 0 ? "rgba(255, 255, 255, 0.25)" : "rgba(255, 255, 255, 0.06)";
      ctx.beginPath(); ctx.moveTo(CHART_PAD.l, y); ctx.lineTo(CHART_PAD.l + pw, y); ctx.stroke();
      ctx.fillStyle = THEME.muted;
      ctx.fillText(fmtNum(val, 2, true), CHART_PAD.l - 6, Math.min(bottom - 5, Math.max(top + 5, y)));
    }
    drawEventLines(ctx, rep, xOf, top, bottom, 0.5);

    const barW = Math.max(1.2, pw / Math.max(1, n));
    for (let k = 0; k < n; k++) {
      const v = aArr[k];
      if (v === null || v === undefined) continue;
      const cls = advClass(v);
      ctx.fillStyle = cls === "pos" ? rgba(THEME.pos, 0.9) : cls === "neg" ? rgba(THEME.neg, 0.9) : "rgba(155, 163, 174, 0.45)";
      const y = yOf(Math.max(-maxAbs, Math.min(maxAbs, v)));
      ctx.fillRect(xOf(k) - barW * 0.5, Math.min(y, yZero), barW, Math.max(1, Math.abs(y - yZero)));
    }
    drawPlayhead(ctx, xOf(Sandbox.state.step), top, bottom);
    els.aChartTitle.textContent = `#${pid} advantage`;
  }

  // --- Stage 2b policy overlay (bot vs human) ---
  const BOT_ID = "stage2_policy";
  // Duck/Jump are optional: dropped when the strip is too short to give every row BOT_MIN_ROW_H px.
  const BOT_STRIP = [["fire", "Fire"], ["forward", "W"], ["left", "A"], ["back", "S"], ["right", "D"], ["duck", "Duck", true], ["jump", "Jump", true]];
  const BOT_MIN_ROW_H = 9;
  const BOT_WASD = [["forward", "W"], ["left", "A"], ["back", "S"], ["right", "D"]];
  const botOverlay = () => {
    const o = Sandbox.state.overlays[BOT_ID];
    return o && o.status === "ready" && o.players ? o : null;
  };
  const botPlayer = (pid) => {
    const o = botOverlay();
    return o && pid !== null && pid !== undefined ? o.players[String(pid)] || null : null;
  };
  // Signs that map the overlay's deltas onto CS2 angles (yaw + = turn left / counter-clockwise,
  // pitch + = look down), so `angle + delta` is where the bot would look next.
  function botSigns(o) {
    const conv = String((o && o.delta_convention) || "");
    return { yaw: /yaw[^,;]*\bright\b/i.test(conv) ? -1 : 1, pitch: /pitch[^,;]*\bup\b/i.test(conv) ? -1 : 1 };
  }
  // Bot and human aim deltas for one player and step, in CS2 sign convention; null when hidden or missing.
  function botAimDelta(pid, step) {
    if (!Sandbox.state.layers.bot) return null;
    const d = botPlayer(pid);
    const yaw = d && d.yaw ? d.yaw[step] : null;
    if (yaw === null || yaw === undefined) return null;
    const s = botSigns(botOverlay());
    const at = (arr) => (arr && arr[step] !== null && arr[step] !== undefined ? arr[step] : null);
    const hy = at(d.human_yaw);
    const hp = at(d.human_pitch);
    return {
      yaw: s.yaw * yaw,
      pitch: s.pitch * (at(d.pitch) ?? 0),
      humanYaw: hy === null ? null : s.yaw * hy,
      humanPitch: hp === null ? null : s.pitch * hp,
    };
  }
  Sandbox.botAimDelta = botAimDelta;

  // Human button presses per step for one player, decoded from the replay bitmask (cached per round).
  const humanBtnCache = { rep: null, map: new Map() };
  function humanPresses(rep, pid, name) {
    if (humanBtnCache.rep !== rep) { humanBtnCache.rep = rep; humanBtnCache.map = new Map(); }
    const key = `${pid}:${name}`;
    if (humanBtnCache.map.has(key)) return humanBtnCache.map.get(key);
    const bit = (rep.button_names || []).indexOf(name);
    const out = new Uint8Array(rep.frames.length);
    if (bit >= 0) {
      for (let k = 0; k < rep.frames.length; k++) {
        const p = rep.frames[k].players.find((x) => x.id === pid);
        out[k] = p && p.alive && (p.buttons & (1 << bit)) !== 0 ? 1 : 0;
      }
    }
    humanBtnCache.map.set(key, out);
    return out;
  }

  const fmtDeg = (v) => (v === null || v === undefined ? "--" : `${v >= 0 ? "+" : ""}${v.toFixed(1)}\u00b0`);
  const fmtPct = (v) => (v === null || v === undefined ? "--" : `${Math.round(v * 100)}%`);

  function drawBotChart() {
    if (!botOverlay()) return;
    const { ctx, w, h } = setupChartCanvas(els.botCanvas);
    const rep = Sandbox.state.replay;
    const pid = Sandbox.state.selectedPlayerId;
    const step = Sandbox.state.step;
    const pw = w - CHART_PAD.l - CHART_PAD.r;
    const top = 4;
    const bottom = h - 2;
    ctx.fillStyle = "rgba(255, 255, 255, 0.015)";
    ctx.fillRect(CHART_PAD.l, top, pw, bottom - top);
    if (!rep || !rep.n_steps) return;
    const xOf = chartX(rep, w);
    const d = botPlayer(pid);
    ctx.font = monoFont(10);
    if (!d || !d.yaw || !d.yaw.some((v) => v !== null && v !== undefined)) {
      ctx.fillStyle = THEME.muted;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("No bot data for this player", CHART_PAD.l + pw / 2, (top + bottom) / 2);
      els.botChartTitle.textContent = "Bot vs human";
      els.botReadout.textContent = "--";
      return;
    }
    const s = botSigns(botOverlay());
    const names = botOverlay().button_names || [];
    const stripH = (bottom - top) * 0.6;
    let rows = BOT_STRIP.filter(([nm]) => d.buttons && d.buttons[nm] && names.includes(nm));
    if (stripH / Math.max(1, rows.length) < BOT_MIN_ROW_H) rows = rows.filter((r) => !r[2]);
    const rowH = Math.max(6, Math.min(11, Math.floor(stripH / Math.max(1, rows.length))));
    const stripTop = bottom - rowH * rows.length;
    const yawBottom = stripTop - 4;
    const yawPh = yawBottom - top;
    drawTimeGrid(ctx, rep, xOf, top, bottom);

    // Yaw-delta track: bot expectation vs what the human did, scaled to the round's 98th percentile.
    const vals = [];
    for (const arr of [d.yaw, d.human_yaw]) {
      for (const v of arr || []) if (v !== null && v !== undefined && Number.isFinite(v)) vals.push(Math.abs(v));
    }
    vals.sort((a, b) => a - b);
    const maxAbs = Math.max(2, Math.ceil((vals.length ? vals[Math.floor(0.98 * (vals.length - 1))] : 0) * 1.15));
    const yOf = (v) => top + (0.5 - Math.max(-maxAbs, Math.min(maxAbs, v)) / (2 * maxAbs)) * yawPh;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const val of [maxAbs, 0, -maxAbs]) {
      const y = Math.round(yOf(val)) + 0.5;
      ctx.strokeStyle = val === 0 ? "rgba(255, 255, 255, 0.25)" : "rgba(255, 255, 255, 0.06)";
      ctx.beginPath(); ctx.moveTo(CHART_PAD.l, y); ctx.lineTo(CHART_PAD.l + pw, y); ctx.stroke();
      ctx.fillStyle = THEME.muted;
      ctx.fillText(val === 0 ? "0\u00b0" : `${val > 0 ? "+" : "\u2212"}${maxAbs}\u00b0`, CHART_PAD.l - 6, Math.min(yawBottom - 5, Math.max(top + 5, y)));
    }
    drawEventLines(ctx, rep, xOf, top, bottom, 0.4);
    const line = (arr, color, width) => {
      if (!arr) return;
      ctx.beginPath();
      let pen = false;
      for (let k = 0; k < arr.length; k++) {
        const v = arr[k];
        if (v === null || v === undefined) { pen = false; continue; }
        const y = yOf(s.yaw * v);
        pen ? ctx.lineTo(xOf(k), y) : ctx.moveTo(xOf(k), y);
        pen = true;
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
    };
    line(d.human_yaw, "rgba(236, 233, 226, 0.55)", 1);
    line(d.yaw, THEME.cyan, 1.4);

    // Button strip: bot probability as a cyan intensity band, human presses as ticks under it.
    const n = rep.n_steps;
    const cellW = Math.max(1, pw / Math.max(1, n));
    ctx.textAlign = "right";
    ctx.font = monoFont(Math.min(9, rowH));
    rows.forEach(([nm, label], i) => {
      const y0 = stripTop + i * rowH;
      ctx.fillStyle = "rgba(255, 255, 255, 0.03)";
      ctx.fillRect(CHART_PAD.l, y0, pw, rowH - 1);
      const probs = d.buttons[nm];
      for (let k = 0; k < n && k < probs.length; k++) {
        const pr = probs[k];
        if (pr === null || pr === undefined || pr < 0.04) continue;
        ctx.fillStyle = rgba(THEME.cyan, Math.min(0.9, pr * 0.9));
        ctx.fillRect(xOf(k), y0, cellW + 0.5, rowH - 3);
      }
      const pressed = humanPresses(rep, pid, nm);
      ctx.fillStyle = "rgba(236, 233, 226, 0.85)";
      for (let k = 0; k < n; k++) if (pressed[k]) ctx.fillRect(xOf(k), y0 + rowH - 3, cellW + 0.5, 2);
      ctx.fillStyle = THEME.muted;
      ctx.fillText(label, CHART_PAD.l - 6, y0 + (rowH - 1) / 2);
    });
    drawPlayhead(ctx, xOf(step), top, bottom);

    els.botChartTitle.textContent = `#${pid} bot vs human`;
    const at = (arr) => (arr && arr[step] !== null && arr[step] !== undefined ? arr[step] : null);
    const fire = d.buttons ? at(d.buttons.fire) : null;
    let wasd = null;
    for (const [nm, label] of BOT_WASD) {
      const pr = d.buttons ? at(d.buttons[nm]) : null;
      if (pr !== null && (!wasd || pr > wasd.pr)) wasd = { label, pr };
    }
    const by = at(d.yaw);
    const hy = at(d.human_yaw);
    els.botReadout.innerHTML = by === null
      ? "dead"
      : `fire <b>${fmtPct(fire)}</b> \u00b7 ${wasd ? `${wasd.label} <b>${fmtPct(wasd.pr)}</b> \u00b7 ` : ""}`
        + `yaw <b>${fmtDeg(s.yaw * by)}</b> vs ${fmtDeg(hy === null ? null : s.yaw * hy)}`;
  }

  // Provider status line: round info plus the Stage 2b overlay state.
  let baseStatus = ["", "idle"];
  function botStatusText() {
    const o = Sandbox.state.overlays[BOT_ID];
    if (!o) return "";
    if (o.status === "pending") {
      const pr = o.progress || {};
      return `Stage 2b policy: scoring ${pr.done ?? 0}/${pr.total ?? "?"} POVs\u2026`;
    }
    if (o.status === "ready") {
      const sm = o.summary || {};
      const parts = [sm.global_step != null ? `step ${sm.global_step}` : null, sm.device || null,
        sm.seconds != null ? `${Math.round(sm.seconds)} s` : null].filter(Boolean);
      return `Stage 2b policy: ready${parts.length ? ` (${parts.join(", ")})` : ""}`;
    }
    return `Stage 2b policy: ${o.message || o.status}`;
  }
  function renderStatus() {
    const bot = botStatusText();
    const text = bot ? `${baseStatus[0]} \u00b7 ${bot}` : baseStatus[0];
    const st = Sandbox.state.overlays[BOT_ID];
    setStatus(text, st && st.status === "error" ? "error" : st && st.status === "pending" ? "loading" : baseStatus[1]);
    els.providerStatus.title = text;
  }

  // Sync the Bot chip and chart track with the overlay state, then redraw.
  let botWasReady = false;
  function applyBotState() {
    const ready = Boolean(botOverlay());
    if (ready && !botWasReady) Sandbox.state.layers.bot = true;
    els.botChip.classList.toggle("on", ready && Sandbox.state.layers.bot);
    const changed = els.botBox.classList.contains("on") !== ready;
    els.botBox.classList.toggle("on", ready);
    hudBody.classList.toggle("has-bot", ready);
    botWasReady = ready;
    if (baseStatus[0]) renderStatus();
    if (changed) fitLayout();
  }

  // Poll a pending overlay until it settles, the round changes, or 10 minutes pass.
  const BOT_POLL_MS = 2000;
  const BOT_POLL_MAX_MS = 10 * 60 * 1000;
  let botPollTimer = null;
  function stopBotPoll() {
    if (botPollTimer !== null) clearTimeout(botPollTimer);
    botPollTimer = null;
  }
  function startBotPoll(matchId, roundIdx, seq) {
    stopBotPoll();
    const started = Date.now();
    const url = `/api/matches/${encodeURIComponent(matchId)}/rounds/${roundIdx}/overlays/${BOT_ID}`;
    const tick = async () => {
      botPollTimer = null;
      if (seq !== loadSeq) return;
      if (Date.now() - started > BOT_POLL_MAX_MS) {
        Sandbox.state.overlays[BOT_ID] = { status: "error", message: "timed out waiting for scores" };
        renderAll();
        return;
      }
      let next = BOT_POLL_MS;
      try {
        const o = await apiGet(url);
        if (seq !== loadSeq) return;
        Sandbox.state.overlays[BOT_ID] = o;
        renderAll();
        if (o.status !== "pending") return;
      } catch (err) {
        if (seq !== loadSeq) return;
        next = BOT_POLL_MS * 2;
      }
      botPollTimer = setTimeout(tick, next);
    };
    botPollTimer = setTimeout(tick, BOT_POLL_MS);
  }

  // --- Telemetry HUD rendering ---
  function renderHud() {
    const rep = Sandbox.state.replay;
    if (!rep || !rep.frames.length) return;
    const step = Sandbox.state.step;
    const frame = rep.frames[step];
    const critic = Sandbox.state.overlays.stage1_critic;

    // Score banner & clock
    els.ctScore.textContent = String(frame.ct_score);
    els.tScore.textContent = String(frame.t_score);
    els.ctAliveText.textContent = `${frame.ct_alive} alive`;
    els.tAliveText.textContent = `${frame.t_alive} alive`;

    els.ctPips.innerHTML = Array.from({ length: 5 }, (_, i) =>
      `<span class="pip ct ${i < frame.ct_alive ? "alive" : ""}"></span>`
    ).join("");
    els.tPips.innerHTML = Array.from({ length: 5 }, (_, i) =>
      `<span class="pip t ${i < frame.t_alive ? "alive" : ""}"></span>`
    ).join("");

    // Round clock. Counting down (CS2 style) shows the round time left, then the bomb's 40 s
    // once planted (frozen at the defuse, 0:00 on explosion); counting up shows time elapsed.
    const phase = bombPhase(frame, step);
    const bomb = frame.bomb;
    const rem = bomb.time_remaining_sec;
    const countUp = Sandbox.state.clockMode === "up";
    const roundLeft = Math.max(0, ROUND_TIME_SEC - frame.time_sec);
    if (countUp) {
      els.roundClock.textContent = fmtTime(frame.time_sec);
    } else {
      const left = phase === "planted" || phase === "critical" ? rem ?? 0
        : phase === "defused" ? round.defuseLeft ?? 0
        : phase === "exploded" ? 0
        : roundLeft;
      const secs = Math.ceil(left);
      els.roundClock.textContent = `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, "0")}`;
    }
    els.clockModeGlyph.textContent = countUp ? "\u25B2" : "\u25BC";
    els.clockBox.classList.toggle("low", !countUp && phase === "none" && roundLeft < C4_WARN_SEC);
    els.clockBox.dataset.bomb = phase;
    els.clockBox.style.setProperty("--c4-blink", rem !== null && rem <= 5 ? "0.3s" : "0.6s");
    els.bombLine.className = `clock-sub ${phase}`;
    const site = bomb.site || round.plantSite || "";
    if (phase === "planted" || phase === "critical") {
      // Counting up, the bomb seconds have no other home, so they ride along with the icon.
      els.bombStatus.textContent = countUp && rem !== null ? `${site} \u00b7 ${rem.toFixed(1)}s`.trim() : site || "\u00a0";
    } else if (phase === "defused") {
      els.bombStatus.textContent = "Defused";
    } else if (phase === "exploded") {
      els.bombStatus.textContent = "Exploded";
    } else if (bomb.carrier_id !== null) {
      els.bombStatus.textContent = `C4 carried by #${bomb.carrier_id}`;
    } else {
      els.bombStatus.textContent = bomb.x !== null ? "C4 dropped" : "\u00a0";
    }

    // Roster rows
    // Damage dealt so far this round (see computeRoundStats).
    const dmgSoFar = new Map();
    for (const hit of round.dmgHits) {
      if (hit.step <= step) dmgSoFar.set(hit.pid, (dmgSoFar.get(hit.pid) || 0) + hit.dmg);
    }

    const makeRows = (team) => {
      const rows = frame.players
        .filter((p) => p.team === team)
        .sort((a, b) => a.slot - b.slot);
      return rows.map((p) => {
        const selected = p.id === Sandbox.state.selectedPlayerId ? "selected" : "";
        const dead = p.alive ? "" : "dead";
        const hpColor = p.hp > 50 ? THEME.pos : (p.hp > 20 ? THEME.warn : THEME.neg);
        const ammo = p.ammo_reserve !== null
          ? `<b>${p.ammo_clip}</b><span class="sub">/${p.ammo_reserve}</span>`
          : `<b>${p.ammo_clip}</b>`;
        const flags = [
          [p.has_bomb, "C4", "c4"],
          [p.defuser, "KIT", "kit"],
          [p.scoped, "SCOPE", ""],
          [p.reloading, "RELOAD", ""],
          [p.flash > 0.1, "FLASHED", "flash"],
        ].filter(([on]) => on).map(([, label, cls]) => `<span class="flag ${cls}">${label}</span>`).join("");

        const pCrit = critic && critic.players ? critic.players[String(p.id)] : null;
        const aVal = pCrit && pCrit.a_ego ? pCrit.a_ego[step] : null;

        return `<tr class="roster-row ${selected} ${dead}" data-pid="${p.id}">
          <td><strong>#${p.id}</strong></td>
          <td><span class="hp-bar-wrap"><span class="hp-bar-fill" style="width:${p.hp}%;background:${hpColor}"></span><span class="hp-bar-text">${p.hp}</span></span></td>
          <td class="num">${p.armor}${p.helmet ? '<span class="sub">+H</span>' : ""}</td>
          <td>${p.weapon}</td>
          <td class="num">${ammo}</td>
          <td class="num">${p.kills}</td>
          <td class="num">${dmgSoFar.get(p.id) || 0}</td>
          <td class="num"><span class="sub">$</span>${p.balance}</td>
          <td>${flags}</td>
          <td class="num">${aimCell(p.aim_err)}</td>
          <td class="num"><span class="adv-pill ${advClass(aVal)}">${fmtNum(aVal, 3, true)}</span></td>
        </tr>`;
      }).join("");
    };
    els.ctRosterBody.innerHTML = makeRows("CT");
    els.tRosterBody.innerHTML = makeRows("T");

    // Focused player inspector
    const focusP = frame.players.find((p) => p.id === Sandbox.state.selectedPlayerId) || frame.players[0];
    if (focusP) {
      if (Sandbox.state.selectedPlayerId === null) Sandbox.state.selectedPlayerId = focusP.id;
      els.focusTitle.textContent = `#${focusP.id} ${focusP.team} \u00b7 ${focusP.alive ? focusP.weapon : "DEAD"}`;
      const prevP = rep.frames[Math.max(0, step - 1)].players.find((p) => p.id === focusP.id);
      const dt = frame.time_sec - rep.frames[Math.max(0, step - 1)].time_sec;
      const speed = focusP.alive && prevP && dt > 0 ? Math.round(Math.hypot(focusP.x - prevP.x, focusP.y - prevP.y) / dt) : null;
      const seen = (frame.los_links || []).filter(([src]) => src === focusP.id).map(([, dst]) => `#${dst}`);
      els.focusSub.textContent = [
        speed !== null ? `${speed} u/s` : null,
        rep.has_visibility && focusP.alive ? `sees ${seen.length ? seen.join(" ") : "no one"}` : null,
        focusP.aim_err != null ? `aiming ${focusP.aim_err.toFixed(1)}\u00b0 off #${focusP.aim_target}` : null,
      ].filter(Boolean).join(" \u00b7 ");

      const vTeam = critic && critic.v_team ? critic.v_team[step] : null;
      const pCrit = critic && critic.players ? critic.players[String(focusP.id)] : null;
      const vEgo = pCrit && pCrit.v_ego ? pCrit.v_ego[step] : null;
      const qEgo = pCrit && pCrit.q_ego ? pCrit.q_ego[step] : null;
      const aEgo = pCrit && pCrit.a_ego ? pCrit.a_ego[step] : null;

      els.mVteam.textContent = vTeam !== null && vTeam !== undefined ? `${(vTeam * 100).toFixed(1)}%` : "--";
      els.mVego.textContent = fmtNum(vEgo, 3, true);
      els.mQego.textContent = fmtNum(qEgo, 3, true);
      els.mAego.textContent = fmtNum(aEgo, 4, true);
      const aCls = advClass(aEgo);
      els.mAego.style.color = aCls === "pos" ? "var(--pos)" : aCls === "neg" ? "var(--neg)" : "var(--text)";
      els.mAim.textContent = focusP.aim_err != null ? `${focusP.aim_err.toFixed(1)}\u00b0` : "--";
      els.mAim.style.color = focusP.aim_err != null && focusP.aim_err <= AIM_ON_TARGET_DEG ? "var(--pos)" : "var(--text)";
      const med = round.aimMedian.get(focusP.id);
      els.mAimK.textContent = med !== undefined ? `Aim \u00b7 med ${med.toFixed(1)}\u00b0` : "Aim error";

      const bNames = rep.button_names || [];
      els.btnFlags.innerHTML = bNames.map((nm, idx) => {
        const on = (focusP.buttons & (1 << idx)) !== 0;
        return `<span class="btn-flag ${on ? "on" : ""}">${nm}</span>`;
      }).join("");

      if (pCrit) {
        const posBtns = (pCrit.top_pos_spikes || []).slice(0, 2).map((sp) =>
          `<button class="spike-btn pos" data-step="${sp.step}">+${sp.a_ego.toFixed(3)} @ ${Number(sp.time_sec).toFixed(1)}s</button>`
        ).join("");
        const negBtns = (pCrit.top_neg_spikes || []).slice(0, 2).map((sp) =>
          `<button class="spike-btn neg" data-step="${sp.step}">${sp.a_ego.toFixed(3)} @ ${Number(sp.time_sec).toFixed(1)}s</button>`
        ).join("");
        els.spikeRow.innerHTML = `${posBtns}${negBtns}`;
      } else {
        els.spikeRow.innerHTML = "";
      }
    }

    // Killfeed: events from the last few seconds, fading with age like the in-game feed.
    const windowSteps = KILLFEED_SECONDS * (rep.sample_hz || 16);
    els.eventFeed.innerHTML = killfeedItems
      .filter((it) => it.step <= step && step - it.step < windowSteps)
      .slice(-KILLFEED_MAX)
      .map((it) => {
        const opacity = (1 - 0.7 * ((step - it.step) / windowSteps)).toFixed(2);
        return `<div class="event-item ${it.type}" data-step="${it.step}" style="opacity:${opacity}">
          <span class="ev-time">${it.time}</span><span class="kf">${it.body}${it.swing}</span>
        </div>`;
      })
      .join("");

    // Timeline readout
    els.timelineSlider.value = String(step);
    els.stepReadout.textContent = `Step ${step} / ${Math.max(0, rep.n_steps - 1)} (${frame.time_sec.toFixed(2)}s)`;
    els.timelineSlider.style.setProperty("--pct", `${(100 * step) / Math.max(1, rep.n_steps - 1)}%`);
  }

  // Killfeed entries for the loaded round; renderHud shows the recent window.
  const KILLFEED_SECONDS = 5;
  const KILLFEED_MAX = 5;
  let killfeedItems = [];

  // Per-round derived telemetry, rebuilt on every round load.
  const round = {
    teamById: new Map(),
    dmgHits: [],
    advLo: -Infinity,
    advHi: Infinity,
    aimMedian: new Map(),
    plantPos: null,
    defuseStep: null,
    explodeStep: null,
    defuseLeft: null,
    plantSite: null,
  };
  function computeRoundStats() {
    const rep = Sandbox.state.replay;
    const critic = Sandbox.state.overlays.stage1_critic;
    round.teamById = new Map((rep.roster || []).map((r) => [r.player_id, r.team]));
    // Damage to enemies, each hit capped at the victim's HP before it (overkill does not count).
    round.dmgHits = [];
    for (const ev of rep.events || []) {
      if (ev.type !== "hurt" || ev.attacker_id == null || ev.attacker_id === ev.player_id) continue;
      if (round.teamById.get(ev.attacker_id) === round.teamById.get(ev.player_id)) continue;
      const victim = rep.frames[Math.max(0, ev.step - 1)].players.find((p) => p.id === ev.player_id);
      round.dmgHits.push({ step: ev.step, pid: ev.attacker_id, dmg: Math.min(ev.dmg_health || 0, victim ? victim.hp : 100) });
    }
    // The critic's typical advantage sits below zero, so colour by this round's 10th/90th
    // percentile instead of by sign: green / red mark unusually good / bad actions.
    const all = [];
    for (const pc of Object.values((critic && critic.players) || {})) {
      for (const a of pc.a_ego || []) if (a !== null && Number.isFinite(a)) all.push(a);
    }
    all.sort((x, y) => x - y);
    round.advLo = all.length ? all[Math.floor(0.1 * (all.length - 1))] : -Infinity;
    round.advHi = all.length ? all[Math.ceil(0.9 * (all.length - 1))] : Infinity;
    // Median crosshair-placement error per player over frames with an enemy in view.
    const aimVals = new Map();
    for (const f of rep.frames) {
      for (const p of f.players) {
        if (p.aim_err == null) continue;
        if (!aimVals.has(p.id)) aimVals.set(p.id, []);
        aimVals.get(p.id).push(p.aim_err);
      }
    }
    round.aimMedian = new Map([...aimVals].map(([pid, vals]) => {
      vals.sort((x, y) => x - y);
      return [pid, vals[Math.floor(vals.length / 2)]];
    }));
    // Bomb milestones for the clock and radar.
    const firstEvent = (type) => (rep.events || []).find((ev) => ev.type === type) || null;
    const plant = firstEvent("plant");
    const defuse = firstEvent("defuse");
    const explode = firstEvent("explode");
    round.plantPos = plant && plant.x != null && plant.y != null ? { x: plant.x, y: plant.y } : null;
    round.defuseStep = defuse ? defuse.step : null;
    round.explodeStep = explode ? explode.step : null;
    round.plantSite = plant && plant.site ? plant.site : null;
    // Bomb time left when the defuse completed; the countdown clock freezes on it.
    round.defuseLeft = defuse ? rep.frames[Math.max(0, defuse.step - 1)].bomb.time_remaining_sec : null;
  }
  // Green marks tight crosshair placement. A display cut-off, not a hitbox test: a head spans
  // well under 1 degree beyond ~1000 units.
  const AIM_ON_TARGET_DEG = 3;
  const aimCell = (err) => (err == null ? '<span class="sub">\u2013</span>'
    : `<span style="color:${err <= AIM_ON_TARGET_DEG ? "var(--pos)" : "var(--text)"}">${err.toFixed(1)}\u00b0</span>`);
  function advClass(a) {
    if (a === null || a === undefined) return "neu";
    return a >= round.advHi ? "pos" : a <= round.advLo ? "neg" : "neu";
  }

  // Competitive CS2 round time (mp_roundtime_defuse 1:55) and the bomb's final warning window.
  const ROUND_TIME_SEC = 115;
  const C4_WARN_SEC = 10;

  // Samples since `pid` last fired a gun (0 = this sample), or -1 outside the fade window.
  // Shared with the 3D view through Sandbox.shotAge.
  const SHOT_FADE_STEPS = 3;
  const TRACER_UNITS = 600;
  function shotAge(rep, step, pid) {
    const br = Sandbox.state.branch;
    if (br && Sandbox.state.branchMode === "dream" && step >= br.start_step) {
      const shotKs = br.shots && br.shots[String(pid)];
      if (!Array.isArray(shotKs) || !shotKs.length) return -1;
      const stride = br.replay_step_stride || 2;
      for (let age = 0; age < SHOT_FADE_STEPS && step - age >= br.start_step; age++) {
        const k = Math.floor((step - age - br.start_step) / stride);
        if (shotKs.includes(k)) return age;
      }
      return -1;
    }
    for (let age = 0; age < SHOT_FADE_STEPS && step - age >= 0; age++) {
      const p = rep.frames[step - age].players.find((x) => x.id === pid);
      if (p && p.shot) return age;
    }
    return -1;
  }
  Sandbox.shotAge = shotAge;
  Sandbox.SHOT_FADE_STEPS = SHOT_FADE_STEPS;
  Sandbox.TRACER_UNITS = TRACER_UNITS;

  function bombPhase(frame, step) {
    if (round.explodeStep !== null && step >= round.explodeStep) return "exploded";
    if (round.defuseStep !== null && step >= round.defuseStep) return "defused";
    const b = frame.bomb;
    if (!b.planted) return "none";
    const rem = b.time_remaining_sec;
    if (rem !== null && rem <= 0) return "exploded";
    return rem !== null && rem <= C4_WARN_SEC ? "critical" : "planted";
  }

  // Blast marker drawn at the bomb site once the C4 has exploded.
  function drawBlast(ctx, x, y) {
    const glow = ctx.createRadialGradient(x, y, 0, x, y, 34);
    glow.addColorStop(0, "rgba(255, 255, 255, 0.95)");
    glow.addColorStop(0.25, rgba(THEME.warn, 0.9));
    glow.addColorStop(0.6, rgba(THEME.neg, 0.45));
    glow.addColorStop(1, rgba(THEME.neg, 0));
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(x, y, 34, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    for (let i = 0; i < 16; i++) {
      const a = (i / 16) * Math.PI * 2;
      const r = i % 2 ? 7 : 17;
      ctx.lineTo(x + Math.cos(a) * r, y + Math.sin(a) * r);
    }
    ctx.closePath();
    ctx.fillStyle = THEME.warn;
    ctx.fill();
  }

  function activeEvents(rep) {
    const base = rep.events || [];
    const br = Sandbox.state.branch;
    if (!br || Sandbox.state.branchMode !== "dream") return base;
    const stride = br.replay_step_stride || 2;
    const hz = br.step_hz || 8;
    const t0 = rep.frames[br.start_step] ? rep.frames[br.start_step].time_sec : 0;
    const dreamEvs = (br.events || []).map((ev) => ({
      ...ev,
      step: ev.step !== undefined ? ev.step : Math.min(rep.n_steps - 1, br.start_step + (ev.k || 0) * stride),
      time_sec: ev.time_sec !== undefined ? ev.time_sec : Number((t0 + (ev.k || 0) / hz).toFixed(2)),
    }));
    return [...base.filter((ev) => ev.step < br.start_step), ...dreamEvs];
  }

  function renderEventListAndMarkers() {
    const rep = Sandbox.state.replay;
    if (!rep) return;
    const n = Math.max(1, rep.n_steps - 1);
    const events = activeEvents(rep);

    // Marker track
    els.markerTrack.innerHTML = events.map((ev) => {
      const pct = (ev.step / n) * 100;
      const label = ev.type === "kill"
        ? `Kill: #${ev.attacker_id} -> #${ev.player_id} (${ev.weapon_name || ""}${ev.headshot ? " HS" : ""}) @ ${ev.time_sec}s`
        : ev.type === "hurt"
        ? `Hurt: #${ev.attacker_id} -> #${ev.player_id} (-${ev.dmg_health} HP) @ ${ev.time_sec}s`
        : `${ev.type.toUpperCase()}${ev.site ? " Site " + ev.site : ""} @ ${ev.time_sec}s`;
      return `<div class="marker-tick ${ev.type}" style="left:${pct.toFixed(2)}%" data-step="${ev.step}" title="${label}"></div>`;
    }).join("");
    // Branch span: from the branch point to the last replay step the dream covers.
    const br = Sandbox.state.branch;
    if (br) {
      const endStep = Math.min(n, br.start_step + (br.frames.length - 1) * (br.replay_step_stride || 2));
      const left = (br.start_step / n) * 100;
      const width = Math.max(0.4, ((endStep - br.start_step) / n) * 100);
      els.markerTrack.insertAdjacentHTML("afterbegin",
        `<div class="branch-span" style="left:${left.toFixed(2)}%;width:${width.toFixed(2)}%"></div>`);
    }

    // Killfeed entries: kills and bomb objectives (damage stays on the marker track).
    const teamOf = new Map((rep.roster || []).map((r) => [r.player_id, r.team === "CT" ? "ct" : "t"]));
    const who = (pid) => `<span class="kf-id ${teamOf.get(pid) || ""}">#${pid ?? "?"}</span>`;
    const site = (ev) => (ev.site ? ` at ${ev.site}` : "");
    // Win-probability swing across each event: median CT share over the 0.5 s after vs. the
    // 0.5 s before, so one-sample spikes in the critic's output do not dominate.
    const vt = Sandbox.state.overlays.stage1_critic && Sandbox.state.overlays.stage1_critic.v_team;
    const median = (vals) => {
      const s = vals.filter((v) => v !== null && v !== undefined).sort((x, y) => x - y);
      return s.length ? s[Math.floor(s.length / 2)] : null;
    };
    const swingAt = (s) => {
      if (!vt) return null;
      const before = median(vt.slice(Math.max(0, s - 9), Math.max(0, s - 1)));
      const after = median(vt.slice(Math.min(vt.length, s + 2), Math.min(vt.length, s + 10)));
      return before === null || after === null ? null : after - before;
    };
    killfeedItems = events.filter((ev) => ev.type !== "hurt").map((ev) => {
      let body = "";
      if (ev.type === "kill") {
        body = `${who(ev.attacker_id)}<span class="kf-wpn">${ev.weapon_name || "?"}</span>${ev.headshot ? '<span class="kf-hs">HS</span>' : ""}${who(ev.player_id)}`;
      } else if (ev.type === "plant") {
        body = `${who(ev.player_id)}<span class="kf-note">planted C4${site(ev)}</span>`;
      } else if (ev.type === "defuse") {
        body = `${who(ev.player_id)}<span class="kf-note">defused C4${site(ev)}</span>`;
      } else {
        body = `<span class="kf-note">C4 exploded${site(ev)}</span>`;
      }
      const d = swingAt(ev.step);
      const swing = d !== null && Math.abs(d) >= 0.01
        ? `<span class="kf-swing ${d > 0 ? "ct" : "t"}" title="Change in win probability">${d > 0 ? "CT" : "T"} +${Math.round(Math.abs(d) * 100)}%</span>`
        : "";
      return { step: ev.step, type: ev.type, time: fmtTime(ev.time_sec), body, swing };
    });
  }

  // --- One-screen desktop layout ---
  // Sizes the radar square and the charts to the space left over; the CSS fit block uses them.
  const fitQuery = window.matchMedia("(min-width: 1280px) and (min-height: 800px)");
  const mainGrid = document.querySelector(".main-grid");
  const radarWrap = document.querySelector(".radar-wrap");
  const radarBox = document.querySelector(".radar-canvas-box");
  const hudBody = document.querySelector(".hud-body");
  const lowerRow = document.querySelector(".lower-row");
  const MIN_HUD_WIDTH = 460;
  const CHART_H_MIN = 150;
  const CHART_H_MAX = 380;
  const BOT_TRACK_SHARE = 0.55;
  function fitLayout() {
    const rootStyle = document.documentElement.style;
    if (!fitQuery.matches) {
      rootStyle.removeProperty("--radar");
      rootStyle.removeProperty("--chart-h");
      return;
    }
    const grid = mainGrid.getBoundingClientRect();
    const wrapCss = getComputedStyle(radarWrap);
    const sideChrome = parseFloat(wrapCss.paddingLeft) + parseFloat(wrapCss.paddingRight) + 2;
    const byWidth = Math.max(240, Math.floor(grid.width - parseFloat(getComputedStyle(mainGrid).columnGap) - MIN_HUD_WIDTH - sideChrome));
    // The view bar above the radar wraps when the column is narrow, which moves the radar down.
    // Start from the widest radar and shrink until it fits, so the size never depends on the previous one.
    let radar = byWidth;
    for (let pass = 0; pass < 3; pass++) {
      rootStyle.setProperty("--radar", `${radar}px`);
      const byHeight = Math.floor(grid.bottom - radarBox.getBoundingClientRect().top - parseFloat(wrapCss.paddingBottom) - 1);
      const next = Math.max(240, Math.min(byHeight, byWidth));
      if (next >= radar) break;
      radar = next;
    }
    rootStyle.setProperty("--radar", `${radar}px`);

    // The lower row is pinned to the bottom (margin-top: auto), so measure from the card above it.
    rootStyle.setProperty("--chart-h", `${CHART_H_MIN}px`);
    const hudBottom = hudBody.getBoundingClientRect().bottom - parseFloat(getComputedStyle(hudBody).paddingBottom);
    const rowTop = lowerRow.previousElementSibling.getBoundingClientRect().bottom + parseFloat(getComputedStyle(hudBody).rowGap);
    const spare = hudBottom - rowTop - lowerRow.getBoundingClientRect().height;
    // The bot track (when shown) is BOT_TRACK_SHARE x --chart-h tall, so spare height is split with it.
    const grow = els.botBox.classList.contains("on") ? 1 + BOT_TRACK_SHARE : 1;
    const chartH = Math.max(CHART_H_MIN, Math.min(CHART_H_MAX, Math.floor(CHART_H_MIN + spare / grow)));
    rootStyle.setProperty("--chart-h", `${chartH}px`);
  }

  function renderAll() {
    applyBotState();
    renderHud();
    drawRadar();
    drawVTeamChart();
    drawAEgoChart();
    drawBotChart();
    updateDreamHud();
    syncBranchControls();
    for (const hook of Sandbox.renderHooks) hook();
  }
  Sandbox.requestRender = renderAll;

  function setStep(nextStep) {
    const rep = Sandbox.state.replay;
    if (!rep || !rep.n_steps) return;
    Sandbox.state.step = Math.max(0, Math.min(rep.n_steps - 1, Math.round(nextStep)));
    if (!Sandbox.state.playing) Sandbox.state.frac = 0;
    renderAll();
  }

  function setPlaying(flag) {
    Sandbox.state.playing = Boolean(flag);
    if (!Sandbox.state.playing) { Sandbox.state.frac = 0; accumSec = 0; }
    els.playBtn.textContent = Sandbox.state.playing ? "Pause" : "Play";
  }

  // Smooth 16 Hz playback loop
  let lastFrameTs = null;
  let accumSec = 0;
  function tickLoop(ts) {
    if (lastFrameTs !== null && Sandbox.state.playing && Sandbox.state.replay) {
      const dt = Math.min(0.25, (ts - lastFrameTs) / 1000);
      const hz = Sandbox.state.replay.sample_hz || 16;
      accumSec += dt * Sandbox.state.speed;
      const stepDur = 1 / hz;
      if (accumSec >= stepDur) {
        const advance = Math.floor(accumSec / stepDur);
        accumSec -= advance * stepDur;
        const dEnd = dreamEndStep();
        const maxStep = dEnd !== null ? dEnd : Sandbox.state.replay.n_steps - 1;
        if (Sandbox.state.step + advance >= maxStep) {
          setStep(maxStep);
          setPlaying(false);
        } else {
          setStep(Sandbox.state.step + advance);
        }
      }
      // Fraction of the way to the next 16 Hz sample; the 3D view interpolates with it.
      Sandbox.state.frac = Sandbox.state.playing ? Math.min(1, accumSec / stepDur) : 0;
      if (Sandbox.map3d && Sandbox.map3d.mode === "3d") {
        for (const hook of Sandbox.renderHooks) hook();
      }
    }
    lastFrameTs = ts;
    requestAnimationFrame(tickLoop);
  }
  requestAnimationFrame(tickLoop);

  // Optional deep-link parameters: ?map=de_nuke&step=400&view=3d&cam=pov
  const urlParams = new URLSearchParams(window.location.search);
  let pendingStep = urlParams.has("step") ? Number(urlParams.get("step")) : null;
  if (!Number.isFinite(pendingStep)) pendingStep = null;

  // --- Data loading & pickers ---
  let loadSeq = 0;
  async function loadRound(matchId, roundIdx) {
    setPlaying(false);
    const seq = ++loadSeq;
    stopBotPoll();
    Sandbox.state.branch = null;
    baseStatus = ["", "idle"];
    setStatus(`Loading ${matchId} R${roundIdx}...`, "loading");
    try {
      const data = await apiGet(`/api/matches/${encodeURIComponent(matchId)}/rounds/${roundIdx}`);
      const mapInfo = await fetchMapInfo(data.replay.map);
      // A newer selection superseded this request while it was loading.
      if (seq !== loadSeq) return;
      Sandbox.state.mapInfo = mapInfo;
      if (!Sandbox.state.replay || Sandbox.state.replay.map !== data.replay.map) resetRadarView();
      Sandbox.state.radarLevelMode = "auto";
      const radarCal = mapInfo && mapInfo.radar;
      // With a calibrated radar image, show the whole map instead of the auto-fit box.
      if (radarCal) data.replay.bounds = radarCal.bounds;
      Sandbox.state.replay = data.replay;
      Sandbox.state.overlays = data.overlays || {};
      Sandbox.state.rollout = data.rollout || null;
      Sandbox.state.step = 0;
      if (pendingStep !== null) {
        Sandbox.state.step = Math.max(0, Math.min(data.replay.n_steps - 1, Math.round(pendingStep)));
        pendingStep = null;
      }

      const roster = data.replay.roster || [];
      const stillPresent = roster.some((r) => r.player_id === Sandbox.state.selectedPlayerId);
      if (!stillPresent) {
        Sandbox.state.selectedPlayerId = roster.length ? roster[0].player_id : null;
      }

      els.timelineSlider.max = String(Math.max(0, data.replay.n_steps - 1));
      els.losChip.style.display = data.replay.has_visibility ? "" : "none";
      els.winnerBadge.textContent = `${data.replay.winner} win \u00b7 ${String(data.replay.reason).replace(/_/g, " ")}`;
      els.winnerBadge.className = `badge ${data.replay.winner === "CT" ? "ct" : "t"}`;

      const crit = Sandbox.state.overlays.stage1_critic;
      baseStatus = crit && crit.summary
        ? [`critic ${crit.summary.device} \u00b7 ${data.replay.n_steps} steps \u00b7 ${data.replay.sample_hz} Hz`, "ok"]
        : [`no critic \u00b7 ${data.replay.n_steps} steps \u00b7 ${data.replay.sample_hz} Hz`, "idle"];
      const bot = Sandbox.state.overlays[BOT_ID];
      if (bot && bot.status === "pending") startBotPoll(matchId, roundIdx, seq);

      computeRoundStats();
      renderEventListAndMarkers();
      fitLayout();
      renderAll();
    } catch (err) {
      if (seq !== loadSeq) return;
      setStatus(`Error: ${err.message}`, "error");
      showToast(`Failed to load round: ${err.message}`);
    }
  }

  let roundsSeq = 0;
  async function loadMatchRounds(matchId) {
    const seq = ++roundsSeq;
    // Invalidate any in-flight round load from the previous match selection.
    loadSeq++;
    clearBranch();
    try {
      const data = await apiGet(`/api/matches/${encodeURIComponent(matchId)}/rounds`);
      if (seq !== roundsSeq) return;
      Sandbox.state.rounds = data.rounds || [];
      els.roundSelect.innerHTML = Sandbox.state.rounds.map((r) =>
        `<option value="${r.round_idx}">R${r.round_idx} — ${r.winner} (${r.duration_sec}s)</option>`
      ).join("");
      if (Sandbox.state.rounds.length) {
        await loadRound(matchId, Sandbox.state.rounds[0].round_idx);
      }
    } catch (err) {
      if (seq !== roundsSeq) return;
      setStatus(`Error: ${err.message}`, "error");
      showToast(`Failed to load rounds: ${err.message}`);
    }
  }

  function applyMatchFilters() {
    const sp = els.splitSelect.value;
    const mp = els.mapSelect.value;
    const filtered = Sandbox.state.allMatches.filter((m) =>
      (sp === "all" || m.split === sp) && (mp === "all" || m.map === mp)
    );
    Sandbox.state.filteredMatches = filtered;
    els.matchSelect.innerHTML = filtered.map((m) =>
      `<option value="${m.match_id}">${m.match_id} \u00b7 ${m.map}</option>`
    ).join("");
    if (filtered.length) {
      loadMatchRounds(filtered[0].match_id);
    } else {
      els.roundSelect.innerHTML = "";
    }
  }

  async function bootstrap() {
    try {
      const [caps, mData] = await Promise.all([
        apiGet("/api/capabilities"),
        apiGet("/api/matches"),
      ]);
      Sandbox.state.capabilities = caps;
      Sandbox.state.allMatches = mData.matches || [];

      const splits = ["all", ...(caps.splits || [])];
      els.splitSelect.innerHTML = splits.map((s) => `<option value="${s}">${s}</option>`).join("");
      // A map deep link searches every split, since a map may have no cached val matches.
      if (splits.includes("val") && !urlParams.get("map")) els.splitSelect.value = "val";

      const maps = ["all", ...(caps.maps || [])];
      els.mapSelect.innerHTML = maps.map((m) => `<option value="${m}">${m}</option>`).join("");
      if (maps.includes(urlParams.get("map"))) els.mapSelect.value = urlParams.get("map");

      setupBranchProvider(caps);

      applyMatchFilters();
    } catch (err) {
      setStatus(`Init failed: ${err.message}`, "error");
      showToast(`Bootstrap error: ${err.message}`);
    }
  }

  // --- Event bindings ---
  els.splitSelect.addEventListener("change", applyMatchFilters);
  els.mapSelect.addEventListener("change", applyMatchFilters);
  els.matchSelect.addEventListener("change", () => loadMatchRounds(els.matchSelect.value));
  els.roundSelect.addEventListener("change", () =>
    loadRound(els.matchSelect.value, Number(els.roundSelect.value))
  );

  els.playBtn.addEventListener("click", () => {
    const dEnd = dreamEndStep();
    if (!Sandbox.state.playing && dEnd !== null && Sandbox.state.step >= dEnd) {
      setStep(Sandbox.state.branch.start_step);
    } else if (Sandbox.state.replay && Sandbox.state.step >= Sandbox.state.replay.n_steps - 1) {
      setStep(0);
    }
    setPlaying(!Sandbox.state.playing);
  });
  els.stepBackBtn.addEventListener("click", () => { setPlaying(false); setStep(Sandbox.state.step - 1); });
  els.stepFwdBtn.addEventListener("click", () => { setPlaying(false); setStep(Sandbox.state.step + 1); });
  els.speedSelect.addEventListener("change", () => { Sandbox.state.speed = Number(els.speedSelect.value); });
  els.timelineSlider.addEventListener("input", () => {
    setPlaying(false);
    setStep(Number(els.timelineSlider.value));
  });

  els.markerTrack.addEventListener("click", (ev) => {
    const rep = Sandbox.state.replay;
    if (!rep || !rep.n_steps) return;
    const t = ev.target.closest(".marker-tick");
    setPlaying(false);
    if (t && t.dataset.step !== undefined) {
      setStep(Number(t.dataset.step));
      return;
    }
    const rect = els.markerTrack.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
    setStep(frac * (rep.n_steps - 1));
  });

  // Click-to-focus on rosters
  for (const tbody of [els.ctRosterBody, els.tRosterBody]) {
    tbody.addEventListener("click", (ev) => {
      const row = ev.target.closest(".roster-row");
      if (!row) return;
      Sandbox.state.selectedPlayerId = Number(row.dataset.pid);
      renderAll();
    });
  }

  // Click the round clock to flip between counting down and counting up.
  els.clockBox.addEventListener("click", () => {
    Sandbox.state.clockMode = Sandbox.state.clockMode === "up" ? "down" : "up";
    try {
      localStorage.setItem(CLOCK_MODE_KEY, Sandbox.state.clockMode);
    } catch {
      // Storage blocked (private mode); the choice lasts for this page only.
    }
    renderHud();
  });

  // --- 2D radar zoom & pan: wheel / pinch zooms at the cursor, drag pans, double-click resets.
  function radarPoint(ev) {
    const rect = els.radarCanvas.getBoundingClientRect();
    return [ev.clientX - rect.left - radarOffset[0], ev.clientY - rect.top - radarOffset[1]];
  }
  function updateZoomUi() {
    els.zoomLevel.textContent = `${radarView.zoom.toFixed(1)}\u00d7`;
    els.zoomFollow.classList.toggle("on", radarView.follow);
    document.querySelector(".radar-canvas-box").classList.toggle("zoomed", radarView.zoom > 1);
  }
  function resetRadarView() {
    Object.assign(radarView, { zoom: 1, cx: 0.5, cy: 0.5, follow: false });
    updateZoomUi();
  }
  // Zoom by `factor`, keeping the map point under (sx, sy) (radar-square pixels) fixed.
  function zoomRadarAt(factor, sx, sy) {
    if (!radarSide) return;
    const z0 = radarView.zoom;
    const z1 = Math.min(RADAR_ZOOM_MAX, Math.max(1, z0 * factor));
    if (z1 === z0) return;
    const ox = (sx - radarSide / 2) / radarSide;
    const oy = (sy - radarSide / 2) / radarSide;
    radarView.cx += ox / z0 - ox / z1;
    radarView.cy += oy / z0 - oy / z1;
    radarView.zoom = z1;
    clampRadarView();
    updateZoomUi();
    drawRadar();
  }
  els.radarCanvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    const [sx, sy] = radarPoint(ev);
    // Trackpad pinch arrives as ctrl+wheel with small deltas, so it gets a stronger gain.
    zoomRadarAt(Math.exp(-ev.deltaY * (ev.ctrlKey ? 0.01 : 0.0015)), sx, sy);
  }, { passive: false });
  let radarDrag = null;
  let suppressRadarClick = false;
  els.radarCanvas.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0) return;
    radarDrag = { x: ev.clientX, y: ev.clientY, cx: radarView.cx, cy: radarView.cy, moved: false };
  });
  window.addEventListener("pointermove", (ev) => {
    if (!radarDrag || radarView.zoom <= 1) return;
    const dx = ev.clientX - radarDrag.x;
    const dy = ev.clientY - radarDrag.y;
    // A few pixels of slack so a click on a player still focuses them.
    if (!radarDrag.moved && Math.hypot(dx, dy) < 4) return;
    radarDrag.moved = true;
    radarView.follow = false;
    radarView.cx = radarDrag.cx - dx / (radarView.zoom * radarSide);
    radarView.cy = radarDrag.cy - dy / (radarView.zoom * radarSide);
    clampRadarView();
    els.radarCanvas.classList.add("panning");
    updateZoomUi();
    drawRadar();
  });
  window.addEventListener("pointerup", () => {
    if (!radarDrag) return;
    suppressRadarClick = radarDrag.moved;
    radarDrag = null;
    els.radarCanvas.classList.remove("panning");
  });
  els.radarCanvas.addEventListener("dblclick", () => {
    resetRadarView();
    drawRadar();
  });
  $("radarZoomCtl").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button");
    if (!btn) return;
    const mid = radarSide / 2;
    if (btn.dataset.zoom === "in") zoomRadarAt(RADAR_ZOOM_STEP, mid, mid);
    else if (btn.dataset.zoom === "out") zoomRadarAt(1 / RADAR_ZOOM_STEP, mid, mid);
    else if (btn.dataset.zoom === "reset") { resetRadarView(); drawRadar(); }
    else if (btn.dataset.zoom === "follow") {
      radarView.follow = !radarView.follow;
      // Following at full view would do nothing visible, so step in as well.
      if (radarView.follow && radarView.zoom < 2.5) radarView.zoom = 2.5;
      updateZoomUi();
      drawRadar();
    }
  });

  // Click-to-focus on radar (ignored at the end of a pan).
  els.radarCanvas.addEventListener("click", (ev) => {
    if (suppressRadarClick) {
      suppressRadarClick = false;
      return;
    }
    const [mx, my] = radarPoint(ev);
    let best = null;
    let bestD = Infinity;
    for (const t of lastRadarHitTargets) {
      const d = Math.hypot(mx - t.x, my - t.y);
      if (d <= t.r + 6 && d < bestD) { best = t.id; bestD = d; }
    }
    if (best !== null) {
      Sandbox.state.selectedPlayerId = best;
      renderAll();
    }
  });

  // Click-to-jump on spike buttons and event feed
  els.spikeRow.addEventListener("click", (ev) => {
    const btn = ev.target.closest(".spike-btn");
    if (!btn) return;
    setPlaying(false);
    setStep(Number(btn.dataset.step));
  });
  els.eventFeed.addEventListener("click", (ev) => {
    const item = ev.target.closest(".event-item");
    if (!item || item.dataset.step === undefined) return;
    setPlaying(false);
    setStep(Number(item.dataset.step));
  });

  // Cycle the 2D radar level on multi-level maps: auto -> each level -> auto.
  els.radarLevelChip.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const radar = Sandbox.state.mapInfo && Sandbox.state.mapInfo.radar;
    if (!radar) return;
    const order = ["auto", ...radar.levels.map((l) => l.name)];
    const next = order[(order.indexOf(Sandbox.state.radarLevelMode) + 1) % order.length];
    Sandbox.state.radarLevelMode = next;
    drawRadar();
  });

  // Layer toggle chips
  $("radarToggles").addEventListener("click", (ev) => {
    const btn = ev.target.closest(".toggle-chip");
    if (!btn) return;
    const key = btn.dataset.layer;
    Sandbox.state.layers[key] = !Sandbox.state.layers[key];
    btn.classList.toggle("on", Sandbox.state.layers[key]);
    renderAll();
  });
  els.botChip.addEventListener("click", () => {
    Sandbox.state.layers.bot = !Sandbox.state.layers.bot;
    els.botChip.classList.toggle("on", Sandbox.state.layers.bot);
    renderAll();
  });

  // Click/drag scrub on both charts
  function bindChartScrub(canvas, padLeft, padRight) {
    let dragging = false;
    const seek = (ev) => {
      const rep = Sandbox.state.replay;
      if (!rep || !rep.n_steps) return;
      const rect = canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left - padLeft;
      const pw = Math.max(1, rect.width - padLeft - padRight);
      const frac = Math.max(0, Math.min(1, x / pw));
      setPlaying(false);
      setStep(frac * (rep.n_steps - 1));
    };
    canvas.addEventListener("mousedown", (ev) => { dragging = true; seek(ev); });
    window.addEventListener("mousemove", (ev) => { if (dragging) seek(ev); });
    window.addEventListener("mouseup", () => { dragging = false; });
  }
  bindChartScrub(els.vTeamCanvas, CHART_PAD.l, CHART_PAD.r);
  bindChartScrub(els.aEgoCanvas, CHART_PAD.l, CHART_PAD.r);

  // Branch Here dispatches to the branching provider's RolloutController.
  els.branchBtn.addEventListener("click", () => {
    const ctrl = branchProvider && Sandbox.rolloutControllers[branchProvider.provider_id];
    if (ctrl && ctrl.triggerBranch) ctrl.triggerBranch();
    else showToast("No rollout controller for this provider");
  });
  els.branchController.addEventListener("change", syncBranchControls);
  els.dreamHud.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-bmode]");
    if (!btn) return;
    Sandbox.state.branchMode = btn.dataset.bmode;
    renderEventListAndMarkers();
    renderAll();
  });
  els.branchExit.addEventListener("click", clearBranch);

  // Keyboard: playback keys win wherever focus is (pickers, buttons, the scrubber), so a click
  // never steals arrow/space control. Cmd/Ctrl/Alt combinations stay with the browser.
  const PLAYBACK_CODES = new Set(["Space", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"]);
  const hasModifier = (ev) => ev.metaKey || ev.ctrlKey || ev.altKey;
  function jumpToEvent(dir) {
    const rep = Sandbox.state.replay;
    if (!rep) return;
    const steps = rep.events.filter((ev) => ev.type !== "hurt").map((ev) => ev.step).sort((a, b) => a - b);
    const cur = Sandbox.state.step;
    const target = dir > 0 ? steps.find((s) => s > cur) : steps.reverse().find((s) => s < cur);
    if (target !== undefined) {
      setPlaying(false);
      setStep(target);
    }
  }
  window.addEventListener("keydown", (ev) => {
    if (hasModifier(ev)) return;
    const rep = Sandbox.state.replay;
    const isDigit = ev.key >= "0" && ev.key <= "9" && ev.key.length === 1;
    // +/- zoom the 2D radar about its centre (Cmd/Ctrl +/- stays browser zoom).
    const zoomFactor = ev.key === "+" || ev.key === "=" ? RADAR_ZOOM_STEP
      : ev.key === "-" || ev.key === "_" ? 1 / RADAR_ZOOM_STEP
      : 0;
    if (zoomFactor) {
      ev.preventDefault();
      if (!(Sandbox.map3d && Sandbox.map3d.mode === "3d")) zoomRadarAt(zoomFactor, radarSide / 2, radarSide / 2);
      return;
    }
    if (!PLAYBACK_CODES.has(ev.code) && !isDigit) return;
    // Capture phase + preventDefault stops selects, buttons and the slider from also reacting.
    ev.preventDefault();
    ev.stopPropagation();
    if (!rep) return;
    if (ev.code === "Space") {
      if (!ev.repeat) els.playBtn.click();
    } else if (ev.code === "ArrowLeft" || ev.code === "ArrowRight") {
      setPlaying(false);
      setStep(Sandbox.state.step + (ev.code === "ArrowRight" ? 1 : -1) * (ev.shiftKey ? rep.sample_hz || 16 : 1));
    } else if (ev.code === "ArrowDown" || ev.code === "ArrowUp") {
      jumpToEvent(ev.code === "ArrowDown" ? 1 : -1);
    } else if (ev.code === "Home" || ev.code === "End") {
      setPlaying(false);
      setStep(ev.code === "Home" ? 0 : rep.n_steps - 1);
    } else if (isDigit) {
      const pid = Number(ev.key);
      if (rep.roster.some((r) => r.player_id === pid)) {
        Sandbox.state.selectedPlayerId = pid;
        renderAll();
      }
    }
  }, true);
  // A focused button activates on Space keyup; block that so Space only toggles playback once.
  window.addEventListener("keyup", (ev) => {
    if (ev.code === "Space" && !hasModifier(ev)) ev.preventDefault();
  }, true);

  // Re-fit on window resizes and when the view bar re-wraps (e.g. 3D controls appear).
  let relayoutQueued = false;
  function relayout() {
    if (relayoutQueued) return;
    relayoutQueued = true;
    requestAnimationFrame(() => {
      relayoutQueued = false;
      fitLayout();
      renderAll();
    });
  }
  window.addEventListener("resize", relayout);
  new ResizeObserver(relayout).observe($("viewBar"));
  bootstrap();
  // Canvas text is drawn with web fonts; repaint once they finish loading.
  document.fonts.ready.then(renderAll);
})();
</script>
<!--__MAP3D_SCRIPT__-->
</body>
</html>
"""
