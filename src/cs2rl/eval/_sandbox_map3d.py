"""WebGL2 3D map view for the sandbox viewer.

Renders the map's collision mesh (real walls and floors) with the ten players placed from
telemetry. Two cameras: an orbit camera that can follow the focused player, and a first-person
camera at the focused player's eye. The script attaches to `window.CS2Sandbox` and redraws through
its render hooks, so it needs no changes to the replay payload.
"""

from __future__ import annotations

MAP3D_JS = r"""
(() => {
  const Sandbox = window.CS2Sandbox;
  const canvas = document.getElementById("map3dCanvas");
  const radarCanvas = document.getElementById("radarCanvas");
  const labelsEl = document.getElementById("map3dLabels");
  const crosshairEl = document.getElementById("povCrosshair");
  const botXhairEl = document.getElementById("povBotXhair");
  const statusEl = document.getElementById("map3dStatus");
  const controlsEl = document.getElementById("map3dControls");
  const viewBar = document.getElementById("viewBar");
  if (!Sandbox || !canvas || !viewBar) return;

  const EYE_HEIGHT = 64;
  const PLAYER_HEIGHT = 72;
  const CROUCH_DROP = 18;
  // Vertical field of view in first-person: unscoped, then by scope zoom level.
  const POV_FOV_DEG = 74;
  const SCOPED_FOV_DEG = { 0: 45, 1: 33, 2: 10 };
  const PLAYER_WIDTH = 32;
  const CUT_MARGIN = 130;
  const CUT_MODES = ["all", "focus", "off"];
  const hexRgb = (hex) => {
    const n = parseInt(hex.slice(1), 16);
    return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
  };
  const TEAM_RGB = { CT: hexRgb(Sandbox.theme.ct), T: hexRgb(Sandbox.theme.t) };
  const BG = hexRgb(Sandbox.theme.inset);

  const view = {
    mode: "2d",
    cam: "orbit",
    cut: "focus",
    xray: true,
    follow: true,
    yaw: -2.1,
    pitch: 0.95,
    dist: 1700,
    target: [0, 0, 0],
    targetReady: false,
  };
  Sandbox.map3d = view;

  let gl = null;
  let glFailed = false;
  let prog = null;
  const loc = {};
  let cubeVao = null;
  let lineVao = null;
  let lineBuf = null;
  const meshes = new Map();
  let zRangeFor = null;
  let zRange = [0, 1];
  let projected = [];
  let scheduled = false;
  let lastMap = null;

  // --- Small column-major 4x4 matrix helpers ---
  function perspective(fovy, aspect, near, far) {
    const t = 1 / Math.tan(fovy / 2);
    const m = new Float32Array(16);
    m[0] = t / aspect;
    m[5] = t;
    m[10] = (far + near) / (near - far);
    m[11] = -1;
    m[14] = (2 * far * near) / (near - far);
    return m;
  }
  function normalize(v) {
    const n = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / n, v[1] / n, v[2] / n];
  }
  function cross(a, b) {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function lookAt(eye, target, up) {
    const f = normalize([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    const s = normalize(cross(f, up));
    const u = cross(s, f);
    const m = new Float32Array(16);
    m[0] = s[0]; m[1] = u[0]; m[2] = -f[0];
    m[4] = s[1]; m[5] = u[1]; m[6] = -f[1];
    m[8] = s[2]; m[9] = u[2]; m[10] = -f[2];
    m[12] = -dot(s, eye); m[13] = -dot(u, eye); m[14] = dot(f, eye); m[15] = 1;
    return m;
  }
  function multiply(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        let sum = 0;
        for (let k = 0; k < 4; k++) sum += a[k * 4 + r] * b[c * 4 + k];
        out[c * 4 + r] = sum;
      }
    }
    return out;
  }
  // Box model matrix: scale, rotate about z by `yawRad`, then translate.
  function boxModel(x, y, z, sx, sy, sz, yawRad) {
    const c = Math.cos(yawRad);
    const s = Math.sin(yawRad);
    const m = new Float32Array(16);
    m[0] = sx * c; m[1] = sx * s;
    m[4] = -sy * s; m[5] = sy * c;
    m[10] = sz;
    m[12] = x; m[13] = y; m[14] = z; m[15] = 1;
    return m;
  }
  const IDENTITY = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

  const duckOf = (p) => (typeof p.duck === "number" ? p.duck : 0);
  const eyeZ = (p) => p.z + EYE_HEIGHT - CROUCH_DROP * duckOf(p);
  const heightOf = (p) => PLAYER_HEIGHT - CROUCH_DROP * duckOf(p);

  function lerpAngle(a, b, t) {
    const d = ((b - a + 540) % 360) - 180;
    return a + d * t;
  }
  // Players blended between this 16 Hz sample and the next, so playback moves smoothly.
  function interpolatedPlayers(rep, step, frac) {
    const cur = rep.frames[step].players;
    if (!(frac > 0) || step + 1 >= rep.frames.length) return cur;
    const next = new Map(rep.frames[step + 1].players.map((p) => [p.id, p]));
    return cur.map((a) => {
      const b = next.get(a.id);
      // Skip teleports (respawn, death) rather than sliding across the map.
      if (!b || !a.alive || !b.alive || Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z) > 120) return a;
      return {
        ...a,
        x: a.x + (b.x - a.x) * frac,
        y: a.y + (b.y - a.y) * frac,
        z: a.z + (b.z - a.z) * frac,
        yaw: lerpAngle(a.yaw, b.yaw, frac),
        pitch: a.pitch + (b.pitch - a.pitch) * frac,
        duck: duckOf(a) + (duckOf(b) - duckOf(a)) * frac,
      };
    });
  }

  // CS2 angles: yaw 0 = +x, 90 = +y; positive pitch looks down.
  function viewDir(p) {
    const yaw = (p.yaw * Math.PI) / 180;
    const pitch = (p.pitch * Math.PI) / 180;
    return [Math.cos(pitch) * Math.cos(yaw), Math.cos(pitch) * Math.sin(yaw), -Math.sin(pitch)];
  }

  const VS = `#version 300 es
in vec3 aPos;
uniform mat4 uVP;
uniform mat4 uModel;
out vec3 vWorld;
void main() {
  vec4 w = uModel * vec4(aPos, 1.0);
  vWorld = w.xyz;
  gl_Position = uVP * w;
}`;

  const FS = `#version 300 es
precision highp float;
in vec3 vWorld;
uniform int uMode;      // 0 = map, 1 = lit solid, 2 = unlit
uniform vec4 uColor;
uniform vec3 uEye;
uniform float uCutZ;
uniform bool uCut;
uniform bool uUseXY;
uniform vec4 uXYBounds;   // min_x, min_y, max_x, max_y of the playable area
uniform vec2 uZRange;
uniform vec3 uFog;
uniform float uFogDist;
out vec4 outColor;
void main() {
  if (uMode == 2) { outColor = uColor; return; }
  // Degenerate triangles give a zero cross product; fall back to "up" instead of NaN.
  vec3 rawN = cross(dFdx(vWorld), dFdy(vWorld));
  float nLen = length(rawN);
  vec3 n = nLen > 1e-8 ? rawN / nLen : vec3(0.0, 0.0, 1.0);
  if (dot(n, uEye - vWorld) < 0.0) n = -n;
  vec3 L = normalize(vec3(0.35, 0.25, 0.9));
  float light = 0.42 + 0.58 * max(dot(n, L), 0.0) + 0.12 * max(dot(n, -L), 0.0);
  vec3 base = uColor.rgb;
  if (uMode == 0) {
    if (uCut && vWorld.z > uCutZ) discard;
    float h = clamp((vWorld.z - uZRange.x) / max(1.0, uZRange.y - uZRange.x), 0.0, 1.0);
    vec3 floorC = mix(vec3(0.46, 0.43, 0.37), vec3(0.76, 0.72, 0.62), h);
    vec3 wallC = mix(vec3(0.27, 0.30, 0.37), vec3(0.50, 0.53, 0.61), h);
    base = mix(wallC, floorC, smoothstep(0.55, 0.8, n.z));
    if (uUseXY) {
      // Dim exterior terrain slabs that lie outside the radar's playable area.
      vec2 d = max(uXYBounds.xy - vWorld.xy, vWorld.xy - uXYBounds.zw);
      base *= mix(1.0, 0.3, smoothstep(0.0, 400.0, max(d.x, d.y)));
    }
    if (uCut) {
      float cap = smoothstep(uCutZ - 5.0, uCutZ, vWorld.z);
      base = mix(base, vec3(0.86, 0.88, 0.93), cap * 0.6);
    }
  }
  vec3 c = base * light;
  float fog = clamp(distance(uEye, vWorld) / uFogDist, 0.0, 1.0);
  fog = fog * fog * (uMode == 0 ? 0.55 : 0.15);
  outColor = vec4(mix(c, uFog, fog), uMode == 0 ? 1.0 : uColor.a);
}`;

  function compile(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(sh) || "shader compile failed");
    }
    return sh;
  }

  function initGl() {
    if (gl || glFailed) return Boolean(gl);
    try {
      gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
      if (!gl) throw new Error("WebGL2 is not available in this browser");
      prog = gl.createProgram();
      gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
      gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
      gl.bindAttribLocation(prog, 0, "aPos");
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        throw new Error(gl.getProgramInfoLog(prog) || "program link failed");
      }
      for (const name of ["uVP", "uModel", "uMode", "uColor", "uEye", "uCutZ", "uCut", "uUseXY", "uXYBounds", "uZRange", "uFog", "uFogDist"]) {
        loc[name] = gl.getUniformLocation(prog, name);
      }

      // Unit box: x,y in [-0.5, 0.5], z in [0, 1].
      const q = [
        [-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0],
        [-0.5, -0.5, 1], [0.5, -0.5, 1], [0.5, 0.5, 1], [-0.5, 0.5, 1],
      ];
      const faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]];
      const cube = new Float32Array(faces.flat().flatMap((i) => q[i]));
      cubeVao = gl.createVertexArray();
      gl.bindVertexArray(cubeVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
      gl.bufferData(gl.ARRAY_BUFFER, cube, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

      lineVao = gl.createVertexArray();
      gl.bindVertexArray(lineVao);
      lineBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);
      return true;
    } catch (err) {
      glFailed = true;
      gl = null;
      setStatus(`3D view unavailable: ${err.message}`);
      return false;
    }
  }

  function setStatus(text) { if (statusEl) statusEl.textContent = text; }

  async function ensureMesh(mapName, info) {
    if (meshes.has(mapName)) return;
    const entry = { state: "loading", vao: null, count: 0, triangles: 0 };
    meshes.set(mapName, entry);
    try {
      const resp = await fetch(info.url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const buf = await resp.arrayBuffer();
      const dv = new DataView(buf);
      const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
      if (magic !== "AWMH") throw new Error("unexpected mesh format");
      if (dv.getUint32(4, true) !== 1) throw new Error("unsupported mesh version");
      const nVerts = dv.getUint32(8, true);
      const nTris = dv.getUint32(12, true);
      if (buf.byteLength !== 16 + 12 * nVerts + 12 * nTris) throw new Error("truncated mesh");
      const verts = new Float32Array(buf, 16, nVerts * 3);
      const idx = new Uint32Array(buf, 16 + nVerts * 12, nTris * 3);
      entry.vao = gl.createVertexArray();
      gl.bindVertexArray(entry.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
      gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
      gl.bindVertexArray(null);
      entry.count = nTris * 3;
      entry.triangles = nTris;
      entry.state = "ready";
    } catch (err) {
      entry.state = "error";
      entry.error = err.message;
      // Allow a retry later instead of caching the failure for the whole session.
      setTimeout(() => { if (meshes.get(mapName) === entry) meshes.delete(mapName); }, 5000);
    }
    schedule();
  }

  function playerZRange(rep) {
    if (zRangeFor === rep) return zRange;
    let lo = Infinity;
    let hi = -Infinity;
    for (let k = 0; k < rep.frames.length; k += 8) {
      for (const p of rep.frames[k].players) {
        if (!p.alive) continue;
        if (p.z < lo) lo = p.z;
        if (p.z > hi) hi = p.z;
      }
    }
    if (!Number.isFinite(lo)) { lo = 0; hi = 1; }
    zRangeFor = rep;
    zRange = [lo - 150, hi + 250];
    return zRange;
  }

  function drawBox(model, mode, color) {
    gl.uniformMatrix4fv(loc.uModel, false, model);
    gl.uniform1i(loc.uMode, mode);
    gl.uniform4f(loc.uColor, color[0], color[1], color[2], color[3]);
    gl.bindVertexArray(cubeVao);
    gl.drawArrays(gl.TRIANGLES, 0, 36);
  }

  function drawLines(points, color) {
    if (!points.length) return;
    gl.uniformMatrix4fv(loc.uModel, false, IDENTITY);
    gl.uniform1i(loc.uMode, 2);
    gl.uniform4f(loc.uColor, color[0], color[1], color[2], color[3]);
    gl.bindVertexArray(lineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(points), gl.DYNAMIC_DRAW);
    gl.drawArrays(gl.LINES, 0, points.length / 3);
  }

  function render() {
    scheduled = false;
    if (view.mode !== "3d") return;
    if (!initGl()) return;

    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(200, Math.round(rect.width));
    const h = Math.max(200, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(BG[0], BG[1], BG[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    projected = [];

    const rep = Sandbox.state.replay;
    const info = Sandbox.state.mapInfo;
    if (!rep || !rep.frames.length) { setStatus("No round loaded"); renderLabels(w, h); return; }
    // Branch playback: in "dream" mode the dreamed players replace the replay ones.
    const bv = Sandbox.branchView ? Sandbox.branchView(Sandbox.state.step, Sandbox.state.frac || 0) : null;
    const dreamOnly = Boolean(bv && bv.mode === "dream");
    const frame = dreamOnly ? bv.asFrame : rep.frames[Sandbox.state.step];
    const players = dreamOnly ? bv.players : interpolatedPlayers(rep, Sandbox.state.step, Sandbox.state.frac || 0);
    const focusId = Sandbox.state.selectedPlayerId;
    const focus = players.find((p) => p.id === focusId) || null;
    const alive = players.filter((p) => p.alive);
    const focusPlaced = Boolean(focus && (focus.alive || focus.x !== 0 || focus.y !== 0));
    if (rep.map !== lastMap) {
      // Each map lives at different coordinates, so re-centre the camera on a map change.
      lastMap = rep.map;
      view.targetReady = false;
    }

    let mesh = null;
    if (info && info.mesh) {
      ensureMesh(rep.map, info.mesh);
      mesh = meshes.get(rep.map);
    }

    // Camera
    const pov = view.cam === "pov" && focus && focus.alive;
    if (crosshairEl) {
      crosshairEl.style.display = pov ? "flex" : "none";
      crosshairEl.classList.toggle("scoped", Boolean(pov && focus.scoped));
    }
    let eye;
    let viewM;
    let proj;
    if (pov) {
      eye = [focus.x, focus.y, eyeZ(focus)];
      const d = viewDir(focus);
      viewM = lookAt(eye, [eye[0] + d[0], eye[1] + d[1], eye[2] + d[2]], [0, 0, 1]);
      const fovDeg = focus.scoped ? (SCOPED_FOV_DEG[focus.zoom] || SCOPED_FOV_DEG[0]) : POV_FOV_DEG;
      proj = perspective((fovDeg * Math.PI) / 180, w / h, 4, 30000);
      // Stage 2b ghost crosshair: the bot's predicted aim delta projected onto the screen
      // (yaw + turns left, so it moves the ghost left; pitch + looks down).
      const bot = !dreamOnly && Sandbox.botAimDelta ? Sandbox.botAimDelta(focusId, Sandbox.state.step) : null;
      if (botXhairEl) {
        botXhairEl.style.display = bot ? "block" : "none";
        if (bot) {
          const f = h / 2 / Math.tan((fovDeg * Math.PI) / 360);
          const clampTo = (v, lim) => Math.max(-lim, Math.min(lim, v));
          const dx = clampTo(-f * Math.tan((bot.yaw * Math.PI) / 180), w / 2 - 10);
          const dy = clampTo(f * Math.tan((bot.pitch * Math.PI) / 180), h / 2 - 10);
          botXhairEl.style.transform = `translate(${dx.toFixed(1)}px, ${dy.toFixed(1)}px)`;
        }
      }
    } else {
      if (view.follow && focusPlaced) {
        view.target = [focus.x, focus.y, focus.z + 40];
        view.targetReady = true;
      } else if (!view.targetReady && alive.length) {
        const c = [0, 0, 0];
        for (const p of alive) { c[0] += p.x; c[1] += p.y; c[2] += p.z; }
        view.target = c.map((v) => v / alive.length);
        view.targetReady = true;
      }
      const cp = Math.cos(view.pitch);
      eye = [
        view.target[0] + view.dist * cp * Math.cos(view.yaw),
        view.target[1] + view.dist * cp * Math.sin(view.yaw),
        view.target[2] + view.dist * Math.sin(view.pitch),
      ];
      viewM = lookAt(eye, view.target, [0, 0, 1]);
      proj = perspective((50 * Math.PI) / 180, w / h, 8, 40000);
    }
    const vp = multiply(proj, viewM);

    let cutZ = 0;
    let cutOn = false;
    if (!pov && view.cut !== "off") {
      if (view.cut === "focus" && focusPlaced) {
        cutZ = focus.z + CUT_MARGIN;
        cutOn = true;
      } else if (alive.length) {
        cutZ = Math.max(...alive.map((p) => p.z)) + CUT_MARGIN;
        cutOn = true;
      }
    }

    gl.useProgram(prog);
    gl.uniformMatrix4fv(loc.uVP, false, vp);
    gl.uniform3f(loc.uEye, eye[0], eye[1], eye[2]);
    gl.uniform1f(loc.uCutZ, cutZ);
    gl.uniform1i(loc.uCut, cutOn ? 1 : 0);
    const xy = info && info.radar ? info.radar.bounds : null;
    gl.uniform1i(loc.uUseXY, xy ? 1 : 0);
    if (xy) gl.uniform4f(loc.uXYBounds, xy.min_x, xy.min_y, xy.max_x, xy.max_y);
    const zr = playerZRange(rep);
    gl.uniform2f(loc.uZRange, zr[0], zr[1]);
    gl.uniform3f(loc.uFog, BG[0], BG[1], BG[2]);
    gl.uniform1f(loc.uFogDist, pov ? 6000 : Math.max(6000, view.dist * 4));
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.disable(gl.BLEND);

    // 1. Map geometry
    if (mesh && mesh.state === "ready") {
      gl.uniformMatrix4fv(loc.uModel, false, IDENTITY);
      gl.uniform1i(loc.uMode, 0);
      gl.uniform4f(loc.uColor, 1, 1, 1, 1);
      gl.bindVertexArray(mesh.vao);
      gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_INT, 0);
    }

    const drawn = alive.filter((p) => !(pov && p.id === focusId));
    const bodyModel = (p, pad) => boxModel(
      p.x, p.y, p.z, PLAYER_WIDTH + pad, PLAYER_WIDTH + pad, heightOf(p) + pad,
      (p.yaw * Math.PI) / 180,
    );

    // 2. X-ray silhouettes so players stay visible behind walls
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    // Cull back faces on translucent boxes so each one blends once, not twice.
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    if (view.xray) {
      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      for (const p of drawn) {
        const c = TEAM_RGB[p.team] || [1, 1, 1];
        drawBox(bodyModel(p, 0), 2, [c[0], c[1], c[2], 0.22]);
      }
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(true);
    }
    gl.disable(gl.CULL_FACE);

    // 3. Dead markers, bomb beam, focus ring
    for (const p of players) {
      if (p.alive || (p.x === 0 && p.y === 0)) continue;
      const c = TEAM_RGB[p.team] || [1, 1, 1];
      drawBox(boxModel(p.x, p.y, p.z + 1, 30, 30, 4, 0), 1, [c[0] * 0.5, c[1] * 0.5, c[2] * 0.5, 1]);
    }

    // 4. Player bodies with a nose block showing facing
    for (const p of drawn) {
      const c = TEAM_RGB[p.team] || [1, 1, 1];
      const k = p.id === focusId ? 1.25 : 1.0;
      const col = [Math.min(1, c[0] * k), Math.min(1, c[1] * k), Math.min(1, c[2] * k), 1];
      const yaw = (p.yaw * Math.PI) / 180;
      drawBox(bodyModel(p, 0), 1, col);
      drawBox(
        boxModel(p.x + Math.cos(yaw) * 20, p.y + Math.sin(yaw) * 20, eyeZ(p) - 10, 18, 10, 10, yaw),
        1,
        [1, 1, 1, 1],
      );
    }

    // Translucent passes come after the opaque bodies and do not write depth.
    gl.depthMask(false);
    gl.enable(gl.CULL_FACE);
    if (focus && focus.alive && !pov) {
      drawBox(boxModel(focus.x, focus.y, focus.z + 1.5, 64, 64, 2, 0), 2, [1, 1, 1, 0.75]);
    }
    if (Sandbox.state.layers.utility !== false && !dreamOnly) {
      const utilStyle = {
        smoke: [288, 150, [0.78, 0.8, 0.84, 0.5]],
        fire: [240, 26, [0.98, 0.5, 0.15, 0.55]],
        he: [200, 120, [0.97, 0.32, 0.29, 0.45]],
        flash: [140, 140, [1, 1, 1, 0.45]],
      };
      const step = Sandbox.state.step;
      for (const u of rep.utility || []) {
        if (step < u.start_step || step > u.end_step || u.z === null || !utilStyle[u.kind]) continue;
        const [width, height, color] = utilStyle[u.kind];
        drawBox(boxModel(u.x, u.y, u.z, width, width, height, 0), 2, color);
      }
    }
    gl.depthMask(true);
    gl.disable(gl.CULL_FACE);

    // Movement trails over the last 1.5 s
    if (Sandbox.state.layers.trails && !dreamOnly) {
      const step = Sandbox.state.step;
      const start = Math.max(0, step - 24);
      for (const team of ["CT", "T"]) {
        const pts = [];
        for (const r of rep.roster) {
          if (r.team !== team) continue;
          let prev = null;
          for (let k = start; k <= step; k++) {
            const fp = rep.frames[k].players.find((x) => x.id === r.player_id);
            if (!fp || !fp.alive) { prev = null; continue; }
            if (prev) pts.push(prev.x, prev.y, prev.z + 4, fp.x, fp.y, fp.z + 4);
            prev = fp;
          }
        }
        const c = TEAM_RGB[team];
        drawLines(pts, [c[0], c[1], c[2], 0.55]);
      }
    }

    // 5. View rays and line-of-sight links
    const byId = new Map(players.map((p) => [p.id, p]));
    for (const team of ["CT", "T"]) {
      const pts = [];
      for (const p of drawn) {
        if (p.team !== team) continue;
        const d = viewDir(p);
        const len = p.id === focusId ? 520 : 260;
        const ez = eyeZ(p);
        pts.push(p.x, p.y, ez, p.x + d[0] * len, p.y + d[1] * len, ez + d[2] * len);
      }
      const c = TEAM_RGB[team];
      drawLines(pts, [c[0], c[1], c[2], 0.9]);
    }
    // Gunshots: a fading tracer from the muzzle along the view direction and a muzzle flash.
    // The POV player is skipped (it would sit on the camera); their crosshair kicks instead.
    const shotsOn = !dreamOnly && Boolean(Sandbox.shotAge) && Sandbox.state.layers.shots !== false;
    if (shotsOn) {
      for (const p of drawn) {
        const age = Sandbox.shotAge(rep, Sandbox.state.step, p.id);
        if (age < 0) continue;
        const fade = 1 - age / Sandbox.SHOT_FADE_STEPS;
        const d = viewDir(p);
        const tgt = p.aim_err != null && p.aim_err <= 10 ? byId.get(p.aim_target) : null;
        const range = tgt
          ? Math.hypot(tgt.x - p.x, tgt.y - p.y, eyeZ(tgt) - eyeZ(p))
          : Sandbox.TRACER_UNITS;
        const mz = eyeZ(p) - 6;
        const m = [p.x + d[0] * 30, p.y + d[1] * 30, mz + d[2] * 30];
        drawLines(
          [m[0], m[1], m[2], m[0] + d[0] * range, m[1] + d[1] * range, m[2] + d[2] * range],
          // Near-white so tracers stand apart from the faint yellow line-of-sight links.
          [1.0, 0.98, 0.88, fade],
        );
        const s = 6 + 10 * fade;
        drawBox(boxModel(m[0], m[1], m[2] - s / 2, s, s, s, 0), 2, [1.0, 0.92, 0.6, 0.85 * fade]);
      }
    }
    if (crosshairEl) {
      crosshairEl.classList.toggle(
        "firing",
        Boolean(pov && shotsOn && Sandbox.shotAge(rep, Sandbox.state.step, focusId) === 0),
      );
    }
    if (Sandbox.state.layers.los && frame.los_links) {
      const pts = [];
      for (const [a, b] of frame.los_links) {
        const pa = byId.get(a);
        const pb = byId.get(b);
        if (!pa || !pb) continue;
        pts.push(pa.x, pa.y, eyeZ(pa), pb.x, pb.y, eyeZ(pb));
      }
      gl.disable(gl.DEPTH_TEST);
      drawLines(pts, [1.0, 0.92, 0.45, 0.35]);
      gl.enable(gl.DEPTH_TEST);
    }

    // 6. Bomb: a block at its position with a short marker beam above it. If the height is
    // unknown, fall back to a full-height beam.
    const bomb = frame.bomb;
    if (bomb && bomb.x !== null && bomb.y !== null && bomb.carrier_id === null) {
      const color = bomb.planted ? [0.97, 0.32, 0.29] : [1.0, 0.87, 0.42];
      const hasZ = bomb.z !== null && bomb.z !== undefined;
      if (hasZ) drawBox(boxModel(bomb.x, bomb.y, bomb.z, 16, 16, 10, 0), 1, [...color, 1]);
      const z0 = hasZ ? bomb.z + 10 : zr[0];
      const beam = hasZ ? 220 : zr[1] - zr[0];
      gl.depthMask(false);
      gl.enable(gl.CULL_FACE);
      drawBox(boxModel(bomb.x, bomb.y, z0, 8, 8, beam, 0), 2, [...color, 0.55]);
      gl.disable(gl.CULL_FACE);
      gl.depthMask(true);
    }
    gl.disable(gl.BLEND);
    gl.bindVertexArray(null);

    // Labels: project head positions to screen
    const project = (x, y, z) => {
      const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
      if (cw <= 0.01) return null;
      const cx = (vp[0] * x + vp[4] * y + vp[8] * z + vp[12]) / cw;
      const cy = (vp[1] * x + vp[5] * y + vp[9] * z + vp[13]) / cw;
      const cz = (vp[2] * x + vp[6] * y + vp[10] * z + vp[14]) / cw;
      if (Math.abs(cx) > 1.05 || Math.abs(cy) > 1.05 || Math.abs(cz) > 1) return null;
      return [(cx * 0.5 + 0.5) * w, (1 - (cy * 0.5 + 0.5)) * h];
    };
    for (const p of drawn) {
      const head = project(p.x, p.y, p.z + heightOf(p) + 14);
      const body = project(p.x, p.y, p.z + heightOf(p) / 2);
      if (!head) continue;
      projected.push({ p, sx: head[0], sy: head[1], bx: body ? body[0] : head[0], by: body ? body[1] : head[1] });
    }
    renderLabels(w, h);

    // Extra 3D overlays (e.g. Stage 2 predicted aim) registered on the sandbox.
    for (const [oid, renderer] of Object.entries(Sandbox.overlayRenderers)) {
      if (!renderer.draw3d || !Sandbox.state.overlays[oid]) continue;
      gl.useProgram(prog);
      gl.enable(gl.BLEND);
      renderer.draw3d({
        gl, vp, eye, frame, players, step: Sandbox.state.step, overlay: Sandbox.state.overlays[oid],
        project, boxModel, drawBox, drawLines, eyeZ, heightOf, viewDir, teamRgb: TEAM_RGB, playerWidth: PLAYER_WIDTH,
      });
      gl.disable(gl.BLEND);
      gl.bindVertexArray(null);
    }

    if (!info || !info.mesh) {
      setStatus("No map mesh for this map (players only)");
    } else if (mesh && mesh.state === "loading") {
      setStatus("Loading map mesh...");
    } else if (mesh && mesh.state === "error") {
      setStatus(`Map mesh failed to load: ${mesh.error}`);
    } else if (mesh) {
      let camText = pov ? `POV #${focusId}` : "orbit";
      if (view.cam === "pov" && !pov) camText = "orbit (focused player is dead)";
      setStatus(`${mesh.triangles.toLocaleString()} tris | ${camText}`);
    }
  }

  // Reuse label nodes between frames instead of rebuilding the DOM on every redraw.
  const labelPool = [];
  function renderLabels(w, h) {
    if (!labelsEl) return;
    const show = Sandbox.state.layers.labels !== false;
    const focusId = Sandbox.state.selectedPlayerId;
    const items = show ? projected : [];
    while (labelPool.length < items.length) {
      const span = document.createElement("span");
      labelsEl.appendChild(span);
      labelPool.push(span);
    }
    for (let i = 0; i < labelPool.length; i++) {
      const span = labelPool[i];
      if (i >= items.length) { span.style.display = "none"; continue; }
      const { p, sx, sy } = items[i];
      span.className = `map3d-label ${p.team === "CT" ? "ct" : "t"}${p.id === focusId ? " focus" : ""}`;
      span.style.display = "";
      span.style.left = `${sx.toFixed(1)}px`;
      span.style.top = `${sy.toFixed(1)}px`;
      span.textContent = `#${p.id} ${p.hp}`;
    }
  }

  function schedule() {
    if (scheduled || view.mode !== "3d") return;
    scheduled = true;
    requestAnimationFrame(render);
  }

  function syncControls() {
    for (const btn of viewBar.querySelectorAll("[data-view]")) {
      btn.classList.toggle("on", btn.dataset.view === view.mode);
    }
    for (const btn of viewBar.querySelectorAll("[data-cam]")) {
      btn.classList.toggle("on", btn.dataset.cam === view.cam);
    }
    const cutBtn = viewBar.querySelector('[data-opt="cut"]');
    if (cutBtn) {
      cutBtn.textContent = `Cut roof: ${view.cut}`;
      cutBtn.classList.toggle("on", view.cut !== "off");
    }
    const xrayBtn = viewBar.querySelector('[data-opt="xray"]');
    if (xrayBtn) xrayBtn.classList.toggle("on", view.xray);
    const followBtn = viewBar.querySelector('[data-opt="follow"]');
    if (followBtn) followBtn.classList.toggle("on", view.follow);
    const is3d = view.mode === "3d";
    canvas.style.display = is3d ? "block" : "none";
    if (labelsEl) labelsEl.style.display = is3d ? "block" : "none";
    if (crosshairEl && !is3d) crosshairEl.style.display = "none";
    if (radarCanvas) radarCanvas.style.display = is3d ? "none" : "block";
    const zoomCtl = document.getElementById("radarZoomCtl");
    if (zoomCtl) zoomCtl.style.display = is3d ? "none" : "";
    if (controlsEl) controlsEl.style.display = is3d ? "inline-flex" : "none";
    if (!is3d) setStatus("");
  }

  function setMode(mode) {
    view.mode = mode === "3d" ? "3d" : "2d";
    syncControls();
    if (view.mode === "3d") schedule();
    else if (Sandbox.requestRender) Sandbox.requestRender();
  }

  viewBar.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button");
    if (!btn) return;
    if (btn.dataset.view) { setMode(btn.dataset.view); return; }
    if (btn.dataset.cam) view.cam = btn.dataset.cam;
    else if (btn.dataset.opt === "cut") {
      view.cut = CUT_MODES[(CUT_MODES.indexOf(view.cut) + 1) % CUT_MODES.length];
    } else if (btn.dataset.opt === "xray") view.xray = !view.xray;
    else if (btn.dataset.opt === "follow") view.follow = !view.follow;
    syncControls();
    schedule();
  });

  // Orbit controls: drag to rotate, shift-drag or right-drag to pan (add Alt/Ctrl to move the
  // target up and down), wheel to zoom.
  let drag = null;
  canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());
  canvas.addEventListener("pointerdown", (ev) => {
    drag = { x: ev.clientX, y: ev.clientY, moved: 0, pan: ev.shiftKey || ev.button === 2 };
    canvas.setPointerCapture(ev.pointerId);
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (!drag) return;
    const dx = ev.clientX - drag.x;
    const dy = ev.clientY - drag.y;
    drag.x = ev.clientX;
    drag.y = ev.clientY;
    drag.moved += Math.abs(dx) + Math.abs(dy);
    if (view.cam === "pov") return;
    if (drag.pan && (ev.altKey || ev.ctrlKey)) {
      // Alt- or Ctrl-drag while panning raises or lowers the camera target.
      view.target = [view.target[0], view.target[1], view.target[2] + dy * view.dist * 0.0016];
      if (view.follow) { view.follow = false; syncControls(); }
    } else if (drag.pan) {
      const k = view.dist * 0.0016;
      const sx = -Math.sin(view.yaw);
      const sy = Math.cos(view.yaw);
      view.target = [
        view.target[0] - sx * dx * k - Math.cos(view.yaw) * dy * k,
        view.target[1] - sy * dx * k - Math.sin(view.yaw) * dy * k,
        view.target[2],
      ];
      if (view.follow) { view.follow = false; syncControls(); }
    } else {
      view.yaw -= dx * 0.006;
      view.pitch = Math.max(0.12, Math.min(1.55, view.pitch + dy * 0.006));
    }
    schedule();
  });
  canvas.addEventListener("pointerup", (ev) => {
    const wasClick = drag && drag.moved < 5;
    drag = null;
    if (!wasClick) return;
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    let best = null;
    let bestD = 28;
    for (const t of projected) {
      const d = Math.min(Math.hypot(mx - t.bx, my - t.by), Math.hypot(mx - t.sx, my - (t.sy - 6)));
      if (d < bestD) { best = t.p.id; bestD = d; }
    }
    if (best !== null) {
      Sandbox.state.selectedPlayerId = best;
      if (Sandbox.requestRender) Sandbox.requestRender();
    }
  });
  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    if (view.cam === "pov") return;
    view.dist = Math.max(200, Math.min(14000, view.dist * Math.exp(ev.deltaY * 0.0012)));
    schedule();
  }, { passive: false });

  Sandbox.renderHooks.push(schedule);
  window.addEventListener("resize", schedule);

  const qp = new URLSearchParams(window.location.search);
  if (qp.get("cam") === "pov") view.cam = "pov";
  if (CUT_MODES.includes(qp.get("cut"))) view.cut = qp.get("cut");
  setMode(qp.get("view") === "3d" ? "3d" : "2d");
})();
"""

__all__ = ["MAP3D_JS"]
