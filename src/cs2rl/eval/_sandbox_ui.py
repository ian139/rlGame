"""Self-contained HTML/CSS/JS frontend for the Stage 1.5 Interactive Replay & Telemetry Inspector.

Frontend state is organized around pluggable `OverlayRenderers` and `RolloutControllers`
registries on `window.CS2Sandbox` so Stage 2 (POV video + crosshair/boxes/buttons) and
Stage 3c ("Take Over / Branch Here" neural rollouts) attach without rewriting the UI.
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
<style>
  :root {
    --bg: #0c1017;
    --panel: #141a23;
    --panel-alt: #1a2230;
    --border: #283244;
    --text: #e6edf3;
    --muted: #8b98ac;
    --ct: #4aa3ff;
    --ct-bg: rgba(74, 163, 255, 0.14);
    --t: #f5a623;
    --t-bg: rgba(245, 166, 35, 0.14);
    --pos: #3fb950;
    --neg: #f85149;
    --warn: #e3b341;
    --cyan: #56d4dd;
    --accent: #7c9cff;
    --radius: 8px;
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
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
  }
  button, select {
    font-family: inherit;
    font-size: 12px;
    color: var(--text);
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 9px;
    cursor: pointer;
    outline: none;
  }
  button:hover, select:hover { border-color: #465775; }
  button.primary {
    background: #1f4b8f;
    border-color: #3b76d4;
    color: #fff;
    font-weight: 600;
  }
  button.primary:hover { background: #295cab; }
  button.active {
    background: rgba(124, 156, 255, 0.22);
    border-color: var(--accent);
    color: #fff;
  }
  button:disabled { opacity: 0.45; cursor: not-allowed; }

  .app {
    display: flex;
    flex-direction: column;
    min-height: 100vh;
    padding: 10px 12px 14px;
    gap: 10px;
    max-width: 1680px;
    margin: 0 auto;
  }

  /* Top control bar */
  .topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 8px 12px;
  }
  .brand {
    font-weight: 700;
    font-size: 14px;
    letter-spacing: 0.3px;
    margin-right: 6px;
    display: flex;
    align-items: center;
    gap: 7px;
  }
  .badge {
    font-family: var(--font-mono);
    font-size: 10px;
    padding: 2px 6px;
    border-radius: 999px;
    background: rgba(124, 156, 255, 0.16);
    border: 1px solid rgba(124, 156, 255, 0.4);
    color: #b7c8ff;
  }
  .badge.ct { background: var(--ct-bg); border-color: var(--ct); color: var(--ct); }
  .badge.t { background: var(--t-bg); border-color: var(--t); color: var(--t); }
  .badge.ok { background: rgba(63,185,80,0.16); border-color: var(--pos); color: var(--pos); }
  .badge.warn { background: rgba(227,179,65,0.16); border-color: var(--warn); color: var(--warn); }

  .picker-group {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .picker-group label {
    color: var(--muted);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.4px;
  }
  .topbar-right {
    margin-left: auto;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .status-text {
    color: var(--muted);
    font-family: var(--font-mono);
    font-size: 11px;
  }

  /* Main content grid */
  .main-grid {
    display: grid;
    grid-template-columns: minmax(420px, 1.05fr) minmax(380px, 0.95fr);
    gap: 10px;
    align-items: stretch;
  }
  @media (max-width: 1060px) {
    .main-grid { grid-template-columns: 1fr; }
  }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 7px 11px;
    background: var(--panel-alt);
    border-bottom: 1px solid var(--border);
    font-weight: 600;
    font-size: 12px;
  }
  .card-header .controls {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .toggle-chip {
    font-size: 11px;
    padding: 2px 7px;
    border-radius: 5px;
    border: 1px solid var(--border);
    background: transparent;
    color: var(--muted);
  }
  .toggle-chip.on {
    color: var(--text);
    border-color: var(--accent);
    background: rgba(124, 156, 255, 0.16);
  }

  /* Radar panel */
  .radar-wrap {
    position: relative;
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    flex: 1;
  }
  .score-banner {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: center;
    background: #10151e;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 12px;
    font-family: var(--font-mono);
  }
  .score-side { display: flex; align-items: center; gap: 10px; }
  .score-side.right { justify-content: flex-end; }
  .score-num { font-size: 18px; font-weight: 700; }
  .score-num.ct { color: var(--ct); }
  .score-num.t { color: var(--t); }
  .pips { display: flex; gap: 4px; }
  .pip { width: 8px; height: 8px; border-radius: 2px; background: #263144; }
  .pip.ct.alive { background: var(--ct); }
  .pip.t.alive { background: var(--t); }
  .clock-box {
    text-align: center;
    padding: 0 12px;
  }
  .clock-time { font-size: 16px; font-weight: 700; }
  .clock-sub { font-size: 10px; color: var(--muted); }
  .bomb-alert {
    color: var(--neg);
    font-weight: 700;
    animation: pulse 1s infinite;
  }
  @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.45; } }

  .radar-canvas-box {
    position: relative;
    width: 100%;
    aspect-ratio: 1 / 1;
    max-height: 540px;
    background: #0a0e14;
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow: hidden;
    margin: 0 auto;
  }
  #radarCanvas {
    width: 100%;
    height: 100%;
    display: block;
    cursor: crosshair;
  }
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
    display: none;
    pointer-events: none;
    overflow: hidden;
  }
  .map3d-label {
    position: absolute;
    transform: translate(-50%, -100%);
    font-family: var(--font-mono);
    font-size: 10px;
    padding: 0 4px;
    border-radius: 3px;
    background: rgba(10, 14, 20, 0.72);
    white-space: nowrap;
  }
  .map3d-label.ct { color: var(--ct); }
  .map3d-label.t { color: var(--t); }
  .map3d-label.focus { color: #fff; outline: 1px solid rgba(255, 255, 255, 0.55); }
  .view-bar {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .view-bar .group { display: inline-flex; gap: 6px; align-items: center; }
  .view-status {
    margin-left: auto;
    font-family: var(--font-mono);
    font-size: 10px;
    color: var(--muted);
  }

  /* Telemetry HUD panel */
  .hud-body {
    padding: 8px 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    flex: 1;
  }
  .team-table-title {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    margin-bottom: 4px;
    display: flex;
    justify-content: space-between;
  }
  .team-table-title.ct { color: var(--ct); }
  .team-table-title.t { color: var(--t); }

  .roster-table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--font-mono);
    font-size: 11.5px;
  }
  .roster-table th {
    text-align: left;
    color: var(--muted);
    font-weight: 500;
    font-size: 10px;
    padding: 3px 5px;
    border-bottom: 1px solid var(--border);
  }
  .roster-table td {
    padding: 4px 5px;
    border-bottom: 1px solid rgba(40, 50, 68, 0.5);
    white-space: nowrap;
  }
  .roster-row {
    cursor: pointer;
    transition: background 0.08s;
  }
  .roster-row:hover { background: rgba(255, 255, 255, 0.04); }
  .roster-row.selected {
    background: rgba(124, 156, 255, 0.18);
    outline: 1px solid var(--accent);
  }
  .roster-row.dead { opacity: 0.42; }

  .hp-bar-wrap {
    width: 58px;
    height: 12px;
    background: #1d2635;
    border-radius: 3px;
    overflow: hidden;
    position: relative;
    display: inline-block;
    vertical-align: middle;
  }
  .hp-bar-fill {
    height: 100%;
    transition: width 0.05s linear;
  }
  .hp-bar-text {
    position: absolute;
    inset: 0;
    text-align: center;
    font-size: 10px;
    line-height: 12px;
    font-weight: 700;
    color: #fff;
    text-shadow: 0 1px 2px #000;
  }

  .adv-pill {
    display: inline-block;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 10.5px;
    min-width: 54px;
    text-align: right;
  }
  .adv-pill.pos { background: rgba(63, 185, 80, 0.18); color: var(--pos); }
  .adv-pill.neg { background: rgba(248, 81, 73, 0.18); color: var(--neg); }
  .adv-pill.neu { background: rgba(139, 152, 172, 0.12); color: var(--muted); }

  /* Focused player card */
  .focus-box {
    background: #10151e;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .focus-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-weight: 600;
  }
  .focus-metrics {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
    font-family: var(--font-mono);
  }
  .metric-tile {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 5px 7px;
  }
  .metric-tile .k { font-size: 10px; color: var(--muted); }
  .metric-tile .v { font-size: 13px; font-weight: 700; margin-top: 1px; }
  .btn-flags {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    font-family: var(--font-mono);
    font-size: 10px;
  }
  .btn-flag {
    padding: 2px 5px;
    border-radius: 4px;
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .btn-flag.on {
    background: rgba(124, 156, 255, 0.24);
    border-color: var(--accent);
    color: #fff;
    font-weight: 600;
  }
  .spike-row {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    align-items: center;
    font-size: 11px;
  }
  .spike-btn {
    font-family: var(--font-mono);
    font-size: 10.5px;
    padding: 2px 6px;
  }
  .spike-btn.pos { border-color: rgba(63,185,80,0.45); color: var(--pos); }
  .spike-btn.neg { border-color: rgba(248,81,73,0.45); color: var(--neg); }

  /* Event feed */
  .event-feed {
    background: #10151e;
    border: 1px solid var(--border);
    border-radius: 6px;
    max-height: 128px;
    overflow-y: auto;
    font-family: var(--font-mono);
    font-size: 11px;
  }
  .event-item {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 4px 8px;
    border-bottom: 1px solid rgba(40,50,68,0.45);
    cursor: pointer;
  }
  .event-item:hover { background: rgba(255,255,255,0.04); }
  .event-item.near { background: rgba(124,156,255,0.16); }
  .ev-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
  .ev-dot.kill { background: var(--neg); }
  .ev-dot.hurt { background: #f0883e; }
  .ev-dot.plant { background: var(--warn); }
  .ev-dot.defuse { background: var(--cyan); }
  .ev-dot.explode { background: #ff4444; }

  /* Timeline + Charts panel */
  .timeline-card {
    padding: 10px 12px;
    gap: 10px;
  }
  .transport-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .scrubber-wrap {
    position: relative;
    flex: 1;
    min-width: 240px;
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  #timelineSlider {
    width: 100%;
    margin: 0;
    accent-color: var(--accent);
    cursor: pointer;
  }
  .marker-track {
    position: relative;
    height: 12px;
    background: #0d121a;
    border: 1px solid var(--border);
    border-radius: 4px;
    overflow: hidden;
    cursor: pointer;
  }
  .marker-tick {
    position: absolute;
    top: 1px;
    bottom: 1px;
    width: 3px;
    border-radius: 1px;
    transform: translateX(-50%);
  }
  .marker-tick.kill { background: var(--neg); z-index: 3; width: 4px; }
  .marker-tick.hurt { background: rgba(240, 136, 62, 0.72); z-index: 1; width: 2px; }
  .marker-tick.plant { background: var(--warn); z-index: 4; width: 5px; }
  .marker-tick.defuse { background: var(--cyan); z-index: 4; width: 5px; }
  .marker-tick.explode { background: #ff4444; z-index: 4; width: 5px; }

  .charts-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }
  @media (max-width: 960px) {
    .charts-grid { grid-template-columns: 1fr; }
  }
  .chart-box {
    background: #0f141d;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 8px 4px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .chart-title {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 11.5px;
    font-weight: 600;
  }
  .chart-canvas {
    width: 100%;
    height: 150px;
    display: block;
    cursor: ew-resize;
  }

  .toast {
    position: fixed;
    bottom: 16px;
    right: 16px;
    background: #1a2333;
    border: 1px solid var(--accent);
    color: var(--text);
    padding: 8px 12px;
    border-radius: 6px;
    font-size: 12px;
    max-width: 420px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    display: none;
    z-index: 50;
  }
</style>
</head>
<body>
<div class="app">
  <!-- Top Bar -->
  <header class="topbar">
    <div class="brand">
      <span>CS2RL Sandbox</span>
      <span class="badge">Stage 1.5</span>
    </div>
    <div class="picker-group">
      <label for="splitSelect">Split</label>
      <select id="splitSelect"></select>
      <label for="mapSelect">Map</label>
      <select id="mapSelect"></select>
      <label for="matchSelect">Match</label>
      <select id="matchSelect"></select>
      <label for="roundSelect">Round</label>
      <select id="roundSelect"></select>
    </div>
    <div class="topbar-right">
      <span id="providerStatus" class="status-text">Loading...</span>
      <button id="branchBtn" title="Stage 3c Take Over / Branch Here hook">Branch Here</button>
    </div>
  </header>

  <!-- Main 2-Column Layout -->
  <section class="main-grid">
    <!-- Left: 2D Radar -->
    <div class="card">
      <div class="card-header">
        <div>
          <span>2D Tactical Radar</span>
          <span id="mapBadge" class="badge" style="margin-left:6px;">--</span>
          <span id="visBadge" class="badge" style="margin-left:4px;">LOS: --</span>
        </div>
        <div class="controls" id="radarToggles">
          <button class="toggle-chip on" data-layer="map">Map</button>
          <button class="toggle-chip on" data-layer="utility">Utility</button>
          <button class="toggle-chip on" data-layer="cones">Cones</button>
          <button class="toggle-chip on" data-layer="los">LOS Links</button>
          <button class="toggle-chip on" data-layer="trails">Trails</button>
          <button class="toggle-chip on" data-layer="labels">HP/ID</button>
        </div>
      </div>
      <div class="radar-wrap">
        <div class="score-banner">
          <div class="score-side">
            <span class="badge ct">CT</span>
            <span id="ctScore" class="score-num ct">0</span>
            <div id="ctPips" class="pips"></div>
          </div>
          <div class="clock-box">
            <div id="roundClock" class="clock-time">0:00.0</div>
            <div id="bombStatus" class="clock-sub">Live Round</div>
          </div>
          <div class="score-side right">
            <div id="tPips" class="pips"></div>
            <span id="tScore" class="score-num t">0</span>
            <span class="badge t">T</span>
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
          <span id="map3dStatus" class="view-status"></span>
        </div>
        <div class="radar-canvas-box">
          <canvas id="radarCanvas"></canvas>
          <canvas id="map3dCanvas"></canvas>
          <div id="map3dLabels"></div>
        </div>
      </div>
    </div>

    <!-- Right: Telemetry HUD + Focused Player + Event Feed -->
    <div class="card">
      <div class="card-header">
        <span>Telemetry HUD &amp; Player Inspector</span>
        <span id="winnerBadge" class="badge">--</span>
      </div>
      <div class="hud-body">
        <div>
          <div class="team-table-title ct">
            <span>Counter-Terrorists (Click row or radar to focus)</span>
            <span id="ctAliveText">5 alive</span>
          </div>
          <table class="roster-table">
            <thead>
              <tr>
                <th>ID</th><th>HP</th><th>ARM</th><th>Weapon</th><th>Ammo</th><th>K</th><th>Flags</th><th style="text-align:right">A_ego</th>
              </tr>
            </thead>
            <tbody id="ctRosterBody"></tbody>
          </table>
        </div>

        <div>
          <div class="team-table-title t">
            <span>Terrorists</span>
            <span id="tAliveText">5 alive</span>
          </div>
          <table class="roster-table">
            <thead>
              <tr>
                <th>ID</th><th>HP</th><th>ARM</th><th>Weapon</th><th>Ammo</th><th>K</th><th>Flags</th><th style="text-align:right">A_ego</th>
              </tr>
            </thead>
            <tbody id="tRosterBody"></tbody>
          </table>
        </div>

        <div class="focus-box">
          <div class="focus-header">
            <span id="focusTitle">Focused Player: --</span>
            <span id="focusSub" class="status-text"></span>
          </div>
          <div class="focus-metrics">
            <div class="metric-tile"><div class="k">V_team (CT)</div><div id="mVteam" class="v">--</div></div>
            <div class="metric-tile"><div class="k">V_ego</div><div id="mVego" class="v">--</div></div>
            <div class="metric-tile"><div class="k">Q_ego</div><div id="mQego" class="v">--</div></div>
            <div class="metric-tile"><div class="k">A_ego = Q-V</div><div id="mAego" class="v">--</div></div>
          </div>
          <div id="btnFlags" class="btn-flags"></div>
          <div id="spikeRow" class="spike-row"></div>
        </div>

        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
            <span style="font-size:11px;color:var(--muted);text-transform:uppercase;font-weight:600;">Round Events (Click to jump)</span>
            <span id="eventCount" class="status-text">0 events</span>
          </div>
          <div id="eventFeed" class="event-feed"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- Bottom: Timeline + Critic Charts -->
  <section class="card timeline-card">
    <div class="transport-bar">
      <button id="playBtn" class="primary">Play</button>
      <button id="stepBackBtn" title="Step back 1 frame (Left Arrow)">-1</button>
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
      <div id="stepReadout" class="status-text" style="min-width:165px;text-align:right;">Step 0 / 0 (0.00s)</div>
    </div>

    <div class="charts-grid">
      <div class="chart-box">
        <div class="chart-title">
          <span>Stage 1 Critic: CT Win Probability V_team(t)</span>
          <span id="vChartReadout" class="status-text">--</span>
        </div>
        <canvas id="vTeamCanvas" class="chart-canvas"></canvas>
      </div>
      <div class="chart-box">
        <div class="chart-title">
          <span id="aChartTitle">Selected Player Advantage A_ego(t) = Q_ego - V_ego</span>
          <span id="aChartReadout" class="status-text">--</span>
        </div>
        <canvas id="aEgoCanvas" class="chart-canvas"></canvas>
      </div>
    </div>
  </section>
</div>

<div id="toast" class="toast"></div>

<script>
(() => {
  // Pluggable sandbox state and provider registries (Stage 2 & Stage 3c attach here).
  const Sandbox = {
    state: {
      capabilities: null,
      allMatches: [],
      filteredMatches: [],
      rounds: [],
      replay: null,
      overlays: {},
      rollout: null,
      step: 0,
      playing: false,
      speed: 1.0,
      selectedPlayerId: null,
      layers: { map: true, utility: true, cones: true, los: true, trails: true, labels: true },
      mapInfo: null,
      radarLevelMode: "auto",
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
  const els = {
    splitSelect: $("splitSelect"),
    mapSelect: $("mapSelect"),
    matchSelect: $("matchSelect"),
    roundSelect: $("roundSelect"),
    providerStatus: $("providerStatus"),
    branchBtn: $("branchBtn"),
    mapBadge: $("mapBadge"),
    visBadge: $("visBadge"),
    winnerBadge: $("winnerBadge"),
    ctScore: $("ctScore"),
    tScore: $("tScore"),
    ctPips: $("ctPips"),
    tPips: $("tPips"),
    roundClock: $("roundClock"),
    bombStatus: $("bombStatus"),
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
    btnFlags: $("btnFlags"),
    spikeRow: $("spikeRow"),
    eventCount: $("eventCount"),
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
    aChartReadout: $("aChartReadout"),
    toast: $("toast"),
  };

  let toastTimer = null;
  function showToast(msg, ms = 3800) {
    els.toast.textContent = msg;
    els.toast.style.display = "block";
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { els.toast.style.display = "none"; }, ms);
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

  async function apiGet(url) {
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  // Register default Stage 3c placeholder controller.
  Sandbox.registerRolloutController("recorded_replay", {
    async triggerBranch() {
      const rep = Sandbox.state.replay;
      if (!rep) return;
      try {
        const res = await fetch("/api/rollout/branch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            match_id: rep.match_id,
            round_idx: rep.round_idx,
            step: Sandbox.state.step,
            player_id: Sandbox.state.selectedPlayerId,
            controller: "replay",
          }),
        });
        const data = await res.json();
        showToast(data.message || `Rollout response: ${data.status}`);
      } catch (err) {
        showToast(`Branch request failed: ${err.message}`);
      }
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
  function worldToRadar(x, y, bounds, w, h) {
    const nx = (x - bounds.min_x) / Math.max(1, bounds.max_x - bounds.min_x);
    const ny = (y - bounds.min_y) / Math.max(1, bounds.max_y - bounds.min_y);
    return [nx * w, (1 - ny) * h];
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
    ctx.fillStyle = "#0a0e14";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(139, 152, 172, 0.10)";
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
    const frame = rep.frames[step];
    const bounds = rep.bounds;
    const focusId = Sandbox.state.selectedPlayerId;

    // Draw in a centred square so the map keeps its 1:1 aspect ratio and cone angles stay true.
    const side = Math.min(w, h);
    radarOffset = [(w - side) / 2, (h - side) / 2];
    ctx.translate(radarOffset[0], radarOffset[1]);
    w = side;
    h = side;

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
        ctx.globalAlpha = 0.92;
        ctx.drawImage(img, 0, 0, w, h);
        ctx.globalAlpha = 1;
      }
    }

    const pById = new Map();
    for (const p of frame.players) pById.set(p.id, p);

    // 0. Smokes, fires and grenade detonations active at this step
    if (Sandbox.state.layers.utility) {
      const unitsToPx = w / Math.max(1, bounds.max_x - bounds.min_x);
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
    if (Sandbox.state.layers.trails) {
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
          ? (isFocus ? "rgba(74, 163, 255, 0.72)" : "rgba(74, 163, 255, 0.25)")
          : (isFocus ? "rgba(245, 166, 35, 0.72)" : "rgba(245, 166, 35, 0.25)");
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
        ctx.strokeStyle = involvesFocus ? "rgba(255, 92, 92, 0.92)" : "rgba(255, 118, 118, 0.42)";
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
          ? (p.id === focusId ? "rgba(74, 163, 255, 0.28)" : "rgba(74, 163, 255, 0.13)")
          : (p.id === focusId ? "rgba(245, 166, 35, 0.28)" : "rgba(245, 166, 35, 0.13)");
        ctx.fill();
      }
    }

    // 4. Players (dead markers first, then alive markers)
    lastRadarHitTargets = [];
    for (const p of frame.players) {
      if (p.alive) continue;
      if (p.x === 0 && p.y === 0) continue;
      const [rx, ry] = worldToRadar(p.x, p.y, bounds, w, h);
      ctx.strokeStyle = p.team === "CT" ? "rgba(74,163,255,0.45)" : "rgba(245,166,35,0.45)";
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
      const isFiring = (p.buttons & (1 << 7)) !== 0;
      const radius = isFocus ? 10 : 8;
      const offLevel = levelOffset(p.z);
      if (offLevel !== 0) {
        // Player is on a floor above or below the one shown.
        ctx.globalAlpha = 1;
        ctx.fillStyle = "#e6edf3";
        ctx.font = "bold 10px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(offLevel > 0 ? "\u25B2" : "\u25BC", rx + radius + 7, ry);
      }
      ctx.globalAlpha = offLevel !== 0 ? 0.4 : 1;

      // Firing pulse
      if (isFiring) {
        ctx.beginPath();
        ctx.arc(rx, ry, radius + 6, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(255, 224, 102, 0.35)";
        ctx.fill();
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
      ctx.fillStyle = p.team === "CT" ? "#4aa3ff" : "#f5a623";
      ctx.fill();
      ctx.strokeStyle = "#0a0e14";
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // HP ring around player
      const hpFrac = Math.max(0, Math.min(1, p.hp / 100));
      if (hpFrac < 1) {
        ctx.beginPath();
        ctx.arc(rx, ry, radius + 1.5, -Math.PI / 2, -Math.PI / 2 + hpFrac * Math.PI * 2);
        ctx.strokeStyle = hpFrac > 0.4 ? "#3fb950" : "#f85149";
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      // ID label
      if (Sandbox.state.layers.labels) {
        ctx.fillStyle = "#070b10";
        ctx.font = "bold 10px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(p.id), rx, ry + 0.5);
      }

      lastRadarHitTargets.push({ id: p.id, x: rx, y: ry, r: radius + 6 });
    }

    ctx.globalAlpha = 1;

    // 5. Bomb icon
    const b = frame.bomb;
    if (b && b.x !== null && b.y !== null) {
      const [bx, by] = worldToRadar(b.x, b.y, bounds, w, h);
      if (b.planted) {
        ctx.beginPath();
        ctx.arc(bx, by, 13, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(248, 81, 73, 0.25)";
        ctx.fill();
        ctx.beginPath();
        ctx.arc(bx, by, 7, 0, Math.PI * 2);
        ctx.fillStyle = "#f85149";
        ctx.fill();
        ctx.fillStyle = "#fff";
        ctx.font = "bold 9px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(b.site || "C4", bx, by + 0.5);
      } else {
        // Carried or dropped C4 square
        ctx.fillStyle = b.carrier_id !== null ? "#ffdf6b" : "#f85149";
        ctx.fillRect(bx + 7, by - 11, 7, 7);
        ctx.strokeStyle = "#0a0e14";
        ctx.lineWidth = 1;
        ctx.strokeRect(bx + 7, by - 11, 7, 7);
      }
    }

    // Call any additional registered radar overlay renderers (Stage 2 / Stage 3c).
    for (const [oid, renderer] of Object.entries(Sandbox.overlayRenderers)) {
      if (renderer.drawRadar && Sandbox.state.overlays[oid]) {
        renderer.drawRadar(ctx, { w, h, frame, step, bounds, overlay: Sandbox.state.overlays[oid] });
      }
    }
  }

  // --- Synchronized Critic Charts ---
  function setupChartCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(200, Math.round(rect.width));
    const h = Math.max(110, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function drawVTeamChart() {
    const { ctx, w, h } = setupChartCanvas(els.vTeamCanvas);
    const rep = Sandbox.state.replay;
    const critic = Sandbox.state.overlays.stage1_critic;
    const pad = { l: 38, r: 10, t: 10, b: 20 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    ctx.fillStyle = "#0c1119";
    ctx.fillRect(pad.l, pad.t, pw, ph);

    // Horizontal guides (0, 0.5, 1.0)
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const [val, lbl] of [[1.0, "100%"], [0.5, "50%"], [0.0, "0%"]]) {
      const y = pad.t + (1 - val) * ph;
      ctx.strokeStyle = val === 0.5 ? "rgba(139,152,172,0.35)" : "rgba(139,152,172,0.14)";
      ctx.setLineDash(val === 0.5 ? [4, 4] : []);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
      ctx.fillStyle = "#8b98ac";
      ctx.fillText(lbl, pad.l - 5, y);
    }
    ctx.setLineDash([]);

    if (!rep || !rep.n_steps) return;
    const n = rep.n_steps;
    const xOf = (k) => pad.l + (n > 1 ? (k / (n - 1)) * pw : 0);

    // Event vertical lines
    for (const ev of rep.events) {
      if (ev.type === "hurt") continue;
      const ex = xOf(ev.step);
      ctx.strokeStyle = ev.type === "kill" ? "rgba(248,81,73,0.35)"
        : ev.type === "plant" ? "rgba(227,179,65,0.65)"
        : "rgba(86,212,221,0.65)";
      ctx.lineWidth = ev.type === "kill" ? 1 : 1.5;
      ctx.beginPath(); ctx.moveTo(ex, pad.t); ctx.lineTo(ex, pad.t + ph); ctx.stroke();
    }

    if (critic && critic.v_team && critic.v_team.length) {
      const arr = critic.v_team;
      // Fill area under curve
      ctx.beginPath();
      let started = false;
      for (let k = 0; k < arr.length; k++) {
        const v = arr[k];
        if (v === null || v === undefined) continue;
        const x = xOf(k);
        const y = pad.t + (1 - Math.max(0, Math.min(1, v))) * ph;
        if (!started) { ctx.moveTo(x, pad.t + ph); ctx.lineTo(x, y); started = true; }
        else { ctx.lineTo(x, y); }
      }
      if (started) {
        ctx.lineTo(xOf(arr.length - 1), pad.t + ph);
        ctx.closePath();
        ctx.fillStyle = "rgba(74, 163, 255, 0.16)";
        ctx.fill();
      }
      // Line
      ctx.beginPath();
      started = false;
      for (let k = 0; k < arr.length; k++) {
        const v = arr[k];
        if (v === null || v === undefined) continue;
        const x = xOf(k);
        const y = pad.t + (1 - Math.max(0, Math.min(1, v))) * ph;
        if (!started) { ctx.moveTo(x, y); started = true; } else { ctx.lineTo(x, y); }
      }
      ctx.strokeStyle = "#4aa3ff";
      ctx.lineWidth = 2;
      ctx.stroke();

      const curV = arr[Sandbox.state.step];
      els.vChartReadout.textContent = curV !== null && curV !== undefined
        ? `CT ${(curV * 100).toFixed(1)}% | T ${((1 - curV) * 100).toFixed(1)}%`
        : "--";
    } else {
      ctx.fillStyle = "#8b98ac";
      ctx.textAlign = "center";
      ctx.fillText("No Stage 1 critic checkpoint loaded", pad.l + pw / 2, pad.t + ph / 2);
      els.vChartReadout.textContent = "Critic offline";
    }

    // Playhead cursor
    const cx = xOf(Sandbox.state.step);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(cx, pad.t); ctx.lineTo(cx, pad.t + ph); ctx.stroke();
  }

  function drawAEgoChart() {
    const { ctx, w, h } = setupChartCanvas(els.aEgoCanvas);
    const rep = Sandbox.state.replay;
    const critic = Sandbox.state.overlays.stage1_critic;
    const pid = Sandbox.state.selectedPlayerId;
    const pad = { l: 42, r: 10, t: 10, b: 20 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    ctx.fillStyle = "#0c1119";
    ctx.fillRect(pad.l, pad.t, pw, ph);

    if (!rep || !rep.n_steps || pid === null) return;
    const n = rep.n_steps;
    const xOf = (k) => pad.l + (n > 1 ? (k / (n - 1)) * pw : 0);

    const pData = critic && critic.players ? critic.players[String(pid)] : null;
    if (!pData || !pData.a_ego) {
      ctx.fillStyle = "#8b98ac";
      ctx.font = "11px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillText("Select an active player with critic data", pad.l + pw / 2, pad.t + ph / 2);
      els.aChartReadout.textContent = "--";
      return;
    }

    const aArr = pData.a_ego;
    let maxAbs = 0.05;
    for (const v of aArr) {
      if (v !== null && v !== undefined && Number.isFinite(v)) {
        maxAbs = Math.max(maxAbs, Math.abs(v));
      }
    }
    maxAbs = Math.ceil(maxAbs * 1.15 * 100) / 100;

    const yOf = (val) => pad.t + (0.5 - val / (2 * maxAbs)) * ph;
    const yZero = yOf(0);

    // Dead shading
    ctx.fillStyle = "rgba(139, 152, 172, 0.08)";
    for (let k = 0; k < n; k++) {
      if (aArr[k] === null || aArr[k] === undefined) {
        const x0 = xOf(k);
        const x1 = k + 1 < n ? xOf(k + 1) : pad.l + pw;
        ctx.fillRect(x0, pad.t, Math.max(1, x1 - x0), ph);
      }
    }

    // Y axis labels
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const val of [maxAbs, 0, -maxAbs]) {
      const y = yOf(val);
      ctx.strokeStyle = val === 0 ? "rgba(255,255,255,0.28)" : "rgba(139,152,172,0.14)";
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
      ctx.fillStyle = "#8b98ac";
      ctx.fillText(fmtNum(val, 2, true), pad.l - 5, y);
    }

    // Bars/stems for positive (green) and negative (red) A_ego
    const barW = Math.max(1.2, pw / Math.max(1, n));
    for (let k = 0; k < n; k++) {
      const v = aArr[k];
      if (v === null || v === undefined) continue;
      const x = xOf(k);
      const y = yOf(v);
      ctx.fillStyle = v >= 0 ? "rgba(63, 185, 80, 0.78)" : "rgba(248, 81, 73, 0.78)";
      ctx.fillRect(x - barW * 0.5, Math.min(y, yZero), barW, Math.max(1, Math.abs(y - yZero)));
    }

    // Playhead cursor
    const cx = xOf(Sandbox.state.step);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(cx, pad.t); ctx.lineTo(cx, pad.t + ph); ctx.stroke();

    const curA = aArr[Sandbox.state.step];
    els.aChartTitle.textContent = `Player #${pid} Advantage A_ego(t) = Q_ego - V_ego`;
    els.aChartReadout.textContent = `Now: ${fmtNum(curA, 4, true)} | Mean: ${fmtNum(pData.mean_a_ego, 4, true)}`;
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

    els.roundClock.textContent = fmtTime(frame.time_sec);
    if (frame.bomb.planted) {
      const rem = frame.bomb.time_remaining_sec !== null ? frame.bomb.time_remaining_sec.toFixed(1) : "--";
      els.bombStatus.innerHTML = `<span class="bomb-alert">C4 PLANTED${frame.bomb.site ? " (" + frame.bomb.site + ")" : ""} • ${rem}s</span>`;
    } else if (frame.bomb.carrier_id !== null) {
      els.bombStatus.textContent = `C4 carried by #${frame.bomb.carrier_id}`;
    } else {
      els.bombStatus.textContent = `Tick ${frame.tick}`;
    }

    // Roster rows
    const makeRows = (team) => {
      const rows = frame.players
        .filter((p) => p.team === team)
        .sort((a, b) => a.slot - b.slot);
      return rows.map((p) => {
        const selected = p.id === Sandbox.state.selectedPlayerId ? "selected" : "";
        const dead = p.alive ? "" : "dead";
        const hpColor = p.hp > 50 ? "#3fb950" : (p.hp > 20 ? "#e3b341" : "#f85149");
        const ammo = p.ammo_reserve !== null ? `${p.ammo_clip}/${p.ammo_reserve}` : `${p.ammo_clip}`;
        const flags = [
          p.has_bomb ? "C4" : "",
          p.defuser ? "KIT" : "",
          p.scoped ? "SCP" : "",
          p.reloading ? "RLD" : "",
          p.flash > 0.1 ? "FLS" : "",
        ].filter(Boolean).join(" ");

        const pCrit = critic && critic.players ? critic.players[String(p.id)] : null;
        const aVal = pCrit && pCrit.a_ego ? pCrit.a_ego[step] : null;
        const aCls = aVal === null || aVal === undefined ? "neu" : (aVal > 0.005 ? "pos" : (aVal < -0.005 ? "neg" : "neu"));

        return `<tr class="roster-row ${selected} ${dead}" data-pid="${p.id}">
          <td><strong>#${p.id}</strong></td>
          <td><span class="hp-bar-wrap"><span class="hp-bar-fill" style="width:${p.hp}%;background:${hpColor}"></span><span class="hp-bar-text">${p.hp}</span></span></td>
          <td>${p.armor}${p.helmet ? "+H" : ""}</td>
          <td>${p.weapon}</td>
          <td>${ammo}</td>
          <td>${p.kills}</td>
          <td>${flags || "-"}</td>
          <td style="text-align:right"><span class="adv-pill ${aCls}">${fmtNum(aVal, 3, true)}</span></td>
        </tr>`;
      }).join("");
    };
    els.ctRosterBody.innerHTML = makeRows("CT");
    els.tRosterBody.innerHTML = makeRows("T");

    // Focused player inspector
    const focusP = frame.players.find((p) => p.id === Sandbox.state.selectedPlayerId) || frame.players[0];
    if (focusP) {
      if (Sandbox.state.selectedPlayerId === null) Sandbox.state.selectedPlayerId = focusP.id;
      els.focusTitle.textContent = `Player #${focusP.id} (${focusP.team}) — ${focusP.alive ? focusP.weapon : "DEAD"}`;
      els.focusSub.textContent = `$${focusP.balance} | pos (${focusP.x}, ${focusP.y}) | yaw ${focusP.yaw}°`;

      const vTeam = critic && critic.v_team ? critic.v_team[step] : null;
      const pCrit = critic && critic.players ? critic.players[String(focusP.id)] : null;
      const vEgo = pCrit && pCrit.v_ego ? pCrit.v_ego[step] : null;
      const qEgo = pCrit && pCrit.q_ego ? pCrit.q_ego[step] : null;
      const aEgo = pCrit && pCrit.a_ego ? pCrit.a_ego[step] : null;

      els.mVteam.textContent = vTeam !== null && vTeam !== undefined ? `${(vTeam * 100).toFixed(1)}%` : "--";
      els.mVego.textContent = fmtNum(vEgo, 3, true);
      els.mQego.textContent = fmtNum(qEgo, 3, true);
      els.mAego.textContent = fmtNum(aEgo, 4, true);
      els.mAego.style.color = aEgo === null || aEgo === undefined ? "var(--text)"
        : (aEgo >= 0 ? "var(--pos)" : "var(--neg)");

      const bNames = rep.button_names || [];
      els.btnFlags.innerHTML = bNames.map((nm, idx) => {
        const on = (focusP.buttons & (1 << idx)) !== 0;
        return `<span class="btn-flag ${on ? "on" : ""}">${nm}</span>`;
      }).join("");

      if (pCrit) {
        const posBtns = (pCrit.top_pos_spikes || []).slice(0, 3).map((sp) =>
          `<button class="spike-btn pos" data-step="${sp.step}">+${sp.a_ego.toFixed(3)} @ ${sp.time_sec}s</button>`
        ).join("");
        const negBtns = (pCrit.top_neg_spikes || []).slice(0, 3).map((sp) =>
          `<button class="spike-btn neg" data-step="${sp.step}">${sp.a_ego.toFixed(3)} @ ${sp.time_sec}s</button>`
        ).join("");
        els.spikeRow.innerHTML = `<span style="color:var(--muted)">Spikes:</span> ${posBtns} ${negBtns}`;
      } else {
        els.spikeRow.innerHTML = "";
      }
    }

    // Highlight nearest events in feed
    const evNodes = els.eventFeed.querySelectorAll(".event-item");
    for (const node of evNodes) {
      const es = Number(node.dataset.step);
      node.classList.toggle("near", Math.abs(es - step) <= 4);
    }

    // Timeline readout
    els.timelineSlider.value = String(step);
    els.stepReadout.textContent = `Step ${step} / ${Math.max(0, rep.n_steps - 1)} (${frame.time_sec.toFixed(2)}s)`;
  }

  function renderEventListAndMarkers() {
    const rep = Sandbox.state.replay;
    if (!rep) return;
    const n = Math.max(1, rep.n_steps - 1);
    const events = rep.events || [];
    els.eventCount.textContent = `${events.length} events`;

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

    // Scrollable event feed (show kills, plants, defuses, explodes, and major hurts >= 25 dmg)
    const feedEvents = events.filter((ev) => ev.type !== "hurt" || (ev.dmg_health || 0) >= 25);
    els.eventFeed.innerHTML = feedEvents.map((ev) => {
      let text = "";
      if (ev.type === "kill") {
        text = `#${ev.attacker_id ?? "?"} killed #${ev.player_id ?? "?"} (${ev.weapon_name || "?"}${ev.headshot ? " HS" : ""})`;
      } else if (ev.type === "hurt") {
        text = `#${ev.attacker_id ?? "?"} hit #${ev.player_id ?? "?"} for -${ev.dmg_health} HP (${ev.weapon_name || "?"})`;
      } else if (ev.type === "plant") {
        text = `#${ev.player_id ?? "?"} planted C4${ev.site ? " at Site " + ev.site : ""}`;
      } else if (ev.type === "defuse") {
        text = `#${ev.player_id ?? "?"} defused C4${ev.site ? " at Site " + ev.site : ""}`;
      } else {
        text = `C4 exploded${ev.site ? " at Site " + ev.site : ""}`;
      }
      return `<div class="event-item" data-step="${ev.step}">
        <span class="ev-dot ${ev.type}"></span>
        <span style="color:var(--muted);min-width:44px">${fmtTime(ev.time_sec)}</span>
        <span>${text}</span>
      </div>`;
    }).join("") || `<div class="event-item" style="color:var(--muted)">No major events recorded.</div>`;
  }

  function renderAll() {
    renderHud();
    drawRadar();
    drawVTeamChart();
    drawAEgoChart();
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
        const maxStep = Sandbox.state.replay.n_steps - 1;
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
    els.providerStatus.textContent = `Loading ${matchId} R${roundIdx}...`;
    try {
      const data = await apiGet(`/api/matches/${encodeURIComponent(matchId)}/rounds/${roundIdx}`);
      const mapInfo = await fetchMapInfo(data.replay.map);
      // A newer selection superseded this request while it was loading.
      if (seq !== loadSeq) return;
      Sandbox.state.mapInfo = mapInfo;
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
      els.mapBadge.textContent = data.replay.map;
      els.visBadge.textContent = data.replay.has_visibility ? "LOS: ON" : "LOS: N/A";
      els.visBadge.className = `badge ${data.replay.has_visibility ? "ok" : "warn"}`;
      els.winnerBadge.textContent = `${data.replay.winner} win (${data.replay.reason})`;
      els.winnerBadge.className = `badge ${data.replay.winner === "CT" ? "ct" : "t"}`;

      const crit = Sandbox.state.overlays.stage1_critic;
      els.providerStatus.textContent = crit && crit.summary
        ? `Critic (${crit.summary.device}) | ${data.replay.n_steps} steps @ ${data.replay.sample_hz} Hz`
        : `${data.replay.n_steps} steps @ ${data.replay.sample_hz} Hz`;

      renderEventListAndMarkers();
      renderAll();
    } catch (err) {
      if (seq !== loadSeq) return;
      els.providerStatus.textContent = `Error: ${err.message}`;
      showToast(`Failed to load round: ${err.message}`);
    }
  }

  async function loadMatchRounds(matchId) {
    const data = await apiGet(`/api/matches/${encodeURIComponent(matchId)}/rounds`);
    Sandbox.state.rounds = data.rounds || [];
    els.roundSelect.innerHTML = Sandbox.state.rounds.map((r) =>
      `<option value="${r.round_idx}">R${r.round_idx} — ${r.winner} (${r.duration_sec}s)</option>`
    ).join("");
    if (Sandbox.state.rounds.length) {
      await loadRound(matchId, Sandbox.state.rounds[0].round_idx);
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
      `<option value="${m.match_id}">${m.match_id} (${m.map} • ${m.split}${m.has_visibility ? " • LOS" : ""})</option>`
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

      const roll = (caps.rollout_providers || [])[0];
      if (roll && roll.supports_branching) {
        els.branchBtn.classList.add("primary");
        els.branchBtn.textContent = "Take Over / Branch";
      }

      applyMatchFilters();
    } catch (err) {
      els.providerStatus.textContent = `Init failed: ${err.message}`;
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
    if (Sandbox.state.replay && Sandbox.state.step >= Sandbox.state.replay.n_steps - 1) {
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

  // Click-to-focus on radar
  els.radarCanvas.addEventListener("click", (ev) => {
    const rect = els.radarCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left - radarOffset[0];
    const my = ev.clientY - rect.top - radarOffset[1];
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
  bindChartScrub(els.vTeamCanvas, 38, 10);
  bindChartScrub(els.aEgoCanvas, 42, 10);

  // Branch Here button dispatches to active RolloutController
  els.branchBtn.addEventListener("click", () => {
    const activeId = (Sandbox.state.rollout && Sandbox.state.rollout.active_provider) || "recorded_replay";
    const ctrl = Sandbox.rolloutControllers[activeId] || Sandbox.rolloutControllers.recorded_replay;
    if (ctrl && ctrl.triggerBranch) ctrl.triggerBranch();
  });

  // Keyboard shortcuts
  window.addEventListener("keydown", (ev) => {
    if (ev.target && ["INPUT", "SELECT", "TEXTAREA"].includes(ev.target.tagName)) return;
    if (ev.code === "Space") { ev.preventDefault(); els.playBtn.click(); }
    else if (ev.code === "ArrowLeft") { ev.preventDefault(); setPlaying(false); setStep(Sandbox.state.step - (ev.shiftKey ? 16 : 1)); }
    else if (ev.code === "ArrowRight") { ev.preventDefault(); setPlaying(false); setStep(Sandbox.state.step + (ev.shiftKey ? 16 : 1)); }
    else if (ev.key >= "0" && ev.key <= "9") {
      const pid = Number(ev.key);
      if (Sandbox.state.replay && Sandbox.state.replay.roster.some((r) => r.player_id === pid)) {
        Sandbox.state.selectedPlayerId = pid;
        renderAll();
      }
    }
  });

  window.addEventListener("resize", renderAll);
  bootstrap();
})();
</script>
<!--__MAP3D_SCRIPT__-->
</body>
</html>
"""
